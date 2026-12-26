//! OpenAI-compatible HTTP Vision LLM client with:
//! 1. True SSE token streaming (`stream_fast_actions`) that dispatches lines immediately.
//! 2. Structured post-action JSON reflection (`reflect_after_action`).

use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use futures_util::StreamExt;
use reqwest::Client;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::config::LlmConfig;
use crate::memory::MemoryTurn;
use crate::parser::LineActionParser;
use crate::prompts::{
    FAST_OUTPUT_HINT, REFLECT_PROMPT, build_system_prompt_for_model, uses_norm1000_coords,
};
use crate::types::{ActionCommand, ReflectionDecision, ScreenFrame};

/// One step returned by the Slow Planner tool loop (`run_bash` / `recall_history` / final decision).
#[derive(Debug, Clone)]
pub enum SlowToolStep {
    RunBash {
        call_id: String,
        command: String,
        assistant_msg: Option<Value>,
    },
    RecallHistory {
        call_id: String,
        query: Option<String>,
        start_line: Option<usize>,
        end_line: Option<usize>,
        assistant_msg: Option<Value>,
    },
    Final(ReflectionDecision),
}

fn format_reqwest_err(prefix: &str, e: &reqwest::Error) -> String {
    use std::error::Error as _;
    let mut msg = format!("{prefix}: {e}");
    let mut src = e.source();
    while let Some(s) = src {
        msg.push_str(&format!(" -> {s}"));
        src = s.source();
    }
    msg
}
#[derive(Clone)]
pub struct HttpVlmClient {
    http: Client,
    http_local: Client,
}

impl HttpVlmClient {
    pub fn new(timeout_s: f64) -> Result<Self, String> {
        let timeout = Duration::from_secs_f64(timeout_s.max(5.0));
        let http = Client::builder()
            .http1_only()
            .tcp_nodelay(true)
            .tcp_keepalive(Duration::from_secs(20))
            .pool_idle_timeout(Duration::from_secs(90))
            .connect_timeout(Duration::from_secs(8))
            .timeout(timeout)
            .build()
            .map_err(|e| format!("failed to build HTTP client: {e}"))?;
        let http_local = Client::builder()
            .http1_only()
            .no_proxy()
            .tcp_nodelay(true)
            .connect_timeout(Duration::from_secs(5))
            .timeout(timeout)
            .build()
            .map_err(|e| format!("failed to build local HTTP client: {e}"))?;
        Ok(Self { http, http_local })
    }

    fn client_for(&self, url: &str) -> &Client {
        let lower = url.to_ascii_lowercase();
        // Bypass overseas system proxy for loopback and direct mainland China API endpoints
        // so DashScope / DeepSeek / Volcengine never suffer a slow proxy detour.
        if lower.starts_with("http://127.0.0.1")
            || lower.starts_with("http://localhost")
            || lower.starts_with("http://[::1]")
            || lower.contains("dashscope.aliyuncs.com")
            || lower.contains("api.deepseek.com")
            || lower.contains("ark.cn-beijing.volces.com")
            || lower.contains("api.siliconflow.cn")
            || lower.contains("open.bigmodel.cn")
        {
            &self.http_local
        } else {
            &self.http
        }
    }

    /// Streams fast no-CoT actions line-by-line via Server-Sent Events (`stream: true`).
    ///
    /// Every completed command line is sent over `tx` immediately while the LLM is still
    /// generating subsequent tokens, minimizing time-to-first-action.
    pub async fn stream_fast_actions(
        &self,
        cfg: &LlmConfig,
        history: &[MemoryTurn],
        instruction: &str,
        latest_frame: Option<&ScreenFrame>,
        tx: mpsc::UnboundedSender<(String, ActionCommand)>,
    ) -> Result<String, String> {
        let messages = build_messages(
            &cfg.model,
            history,
            &format!("{instruction}\n{FAST_OUTPUT_HINT}"),
            latest_frame,
        );
        let url = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
        let is_dashscope = url.to_ascii_lowercase().contains("dashscope.aliyuncs.com");
        let mut body = json!({
            "model": cfg.model,
            "messages": messages,
            "max_tokens": cfg.action_max_tokens.min(384),
            "temperature": 0.1,
            "stream": true,
        });
        if is_dashscope {
            body["enable_thinking"] = json!(false);
        } else {
            body["reasoning_effort"] = json!("none");
            body["thinking"] = json!({ "type": "disabled" });
        }

        let mut req = self
            .client_for(&url)
            .post(&url)
            .header("Accept", "text/event-stream")
            .header("Accept-Encoding", "identity")
            .json(&body);
        if let Some(tok) = cfg.resolve_api_token() {
            req = req.bearer_auth(tok);
        }
        let started = std::time::Instant::now();
        let resp = match req.send().await {
            Ok(r) => {
                tracing::info!(
                    status = %r.status(),
                    ttfb_ms = started.elapsed().as_millis() as u64,
                    "HTTP VLM SSE connected"
                );
                r
            }
            Err(e) => {
                tracing::warn!(
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    "SSE send failed ({e:?}); retrying non-streaming"
                );
                return self
                    .fetch_fast_actions_non_stream(cfg, &messages, &url, tx)
                    .await;
            }
        };
        if !resp.status().is_success() {
            let status = resp.status();
            let err_body = resp.text().await.unwrap_or_default();
            return Err(format!("HTTP VLM returned {status}: {err_body}"));
        }

        let mut parser = LineActionParser::new();
        let mut full_text = String::new();
        let mut sse_buf = String::new();
        let mut stream = resp.bytes_stream();
        let mut stream_err: Option<String> = None;

        while let Some(chunk) = stream.next().await {
            let bytes = match chunk {
                Ok(b) => b,
                Err(e) => {
                    stream_err = Some(format!("SSE stream read error: {e}"));
                    break;
                }
            };
            sse_buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(pos) = sse_buf.find('\n') {
                let line = sse_buf[..pos].trim().to_string();
                sse_buf.drain(..=pos);
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data == "[DONE]" || data.is_empty() {
                    continue;
                }
                if let Ok(val) = serde_json::from_str::<Value>(data)
                    && let Some(delta) = val
                        .pointer("/choices/0/delta/content")
                        .and_then(Value::as_str)
                {
                    full_text.push_str(delta);
                    for item in parser.push_delta(delta) {
                        let _ = tx.send(item);
                    }
                }
            }
        }
        for last in parser.finish() {
            let _ = tx.send(last);
        }
        if !full_text.is_empty() {
            return Ok(full_text);
        }
        if let Some(err) = stream_err {
            tracing::warn!("{err}; falling back to non-streaming /chat/completions");
            return self
                .fetch_fast_actions_non_stream(cfg, &messages, &url, tx)
                .await;
        }
        Ok(full_text)
    }

    async fn fetch_fast_actions_non_stream(
        &self,
        cfg: &LlmConfig,
        messages: &[Value],
        url: &str,
        tx: mpsc::UnboundedSender<(String, ActionCommand)>,
    ) -> Result<String, String> {
        let is_dashscope = url.to_ascii_lowercase().contains("dashscope.aliyuncs.com");
        let mut body = json!({
            "model": cfg.model,
            "messages": messages,
            "max_tokens": cfg.action_max_tokens.min(384),
            "temperature": 0.1,
            "stream": false,
        });
        if is_dashscope {
            body["enable_thinking"] = json!(false);
        } else {
            body["reasoning_effort"] = json!("none");
            body["thinking"] = json!({ "type": "disabled" });
        }
        let mut req = self
            .client_for(url)
            .post(url)
            .header("Accept-Encoding", "identity")
            .json(&body);
        if let Some(tok) = cfg.resolve_api_token() {
            req = req.bearer_auth(tok);
        }
        let started = std::time::Instant::now();
        let resp = req
            .send()
            .await
            .map_err(|e| format_reqwest_err("HTTP VLM fallback request failed", &e))?;
        tracing::info!(
            status = %resp.status(),
            elapsed_ms = started.elapsed().as_millis() as u64,
            "HTTP VLM fallback responded"
        );
        if !resp.status().is_success() {
            let status = resp.status();
            let err_body = resp.text().await.unwrap_or_default();
            return Err(format!("HTTP VLM returned {status}: {err_body}"));
        }
        let payload: Value = resp
            .json()
            .await
            .map_err(|e| format!("invalid VLM JSON response: {e}"))?;
        let content = payload
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mut parser = LineActionParser::new();
        for item in parser.push_delta(&content) {
            let _ = tx.send(item);
        }
        for last in parser.finish() {
            let _ = tx.send(last);
        }
        Ok(content)
    }

    /// Performs post-action low-thinking verification returning a strict [`ReflectionDecision`].
    pub async fn reflect_after_action(
        &self,
        cfg: &LlmConfig,
        history: &[MemoryTurn],
        latest_frame: Option<&ScreenFrame>,
    ) -> Result<ReflectionDecision, String> {
        self.reflect_after_action_with_context(cfg, history, "", latest_frame)
            .await
    }

    /// Performs post-action verification with structured task context (original goal, step log,
    /// and any stuck/no-change alerts) for reliable multi-step complex task orchestration.
    pub async fn reflect_after_action_with_context(
        &self,
        cfg: &LlmConfig,
        history: &[MemoryTurn],
        task_context: &str,
        latest_frame: Option<&ScreenFrame>,
    ) -> Result<ReflectionDecision, String> {
        let prompt = if task_context.trim().is_empty() {
            REFLECT_PROMPT.to_string()
        } else {
            format!("{task_context}\n\n{REFLECT_PROMPT}")
        };
        let messages = build_messages(&cfg.model, history, &prompt, latest_frame);
        let url = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
        let max_tokens = cfg.reflect_max_tokens.max(512);

        for use_json_mode in [true, false] {
            let mut body = json!({
                "model": cfg.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0.0,
            });
            if use_json_mode {
                body["response_format"] = json!({ "type": "json_object" });
            }

            let mut req = self.client_for(&url).post(&url).json(&body);
            if let Some(tok) = cfg.resolve_api_token() {
                req = req.bearer_auth(tok);
            }
            let resp = req
                .send()
                .await
                .map_err(|e| format!("HTTP VLM reflection request failed: {e}"))?;
            if !resp.status().is_success() {
                let status = resp.status();
                let err_body = resp.text().await.unwrap_or_default();
                if use_json_mode {
                    tracing::warn!(%status, "reflection json_object mode failed; retrying plain");
                    continue;
                }
                return Err(format!("HTTP VLM reflection returned {status}: {err_body}"));
            }
            let payload: Value = resp
                .json()
                .await
                .map_err(|e| format!("invalid reflection JSON response: {e}"))?;
            let content = payload
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if !content.is_empty() {
                if let Ok(parsed) = parse_reflection_json(content) {
                    return Ok(parsed);
                }
                if !use_json_mode {
                    return parse_reflection_json(content);
                }
            }
            let reasoning = payload
                .pointer("/choices/0/message/reasoning_content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if !reasoning.is_empty()
                && let Ok(parsed) = parse_reflection_json(reasoning)
            {
                return Ok(parsed);
            }
            if use_json_mode {
                tracing::warn!(
                    "reflection returned empty content; retrying without response_format"
                );
            }
        }
        Err("HTTP VLM reflection returned empty response".to_string())
    }

    /// Runs one Slow Planner tool-calling step supporting `run_bash` and `recall_history`
    /// (works both via OpenAI `tools`/`tool_calls` AND JSON fallback for non-tool proxies).
    pub async fn slow_plan_step(
        &self,
        cfg: &LlmConfig,
        history: &[MemoryTurn],
        tool_transcript: &[Value],
        task_context: &str,
        latest_frame: Option<&ScreenFrame>,
        allow_bash: bool,
    ) -> Result<SlowToolStep, String> {
        let shell_note = if cfg!(windows) {
            "On Windows, `run_bash` runs via `cmd /C`: use Windows cmd syntax (`dir`, `type`, `where`, `git`, `python`, `powershell -NoProfile -Command ...`)."
        } else {
            "Runs via `sh -c` on Unix/macOS."
        };
        let prompt = format!(
            "{task_context}\n\n[MODE: SLOW_TOOL_PLANNER]\n\
You are the Slow Planner with tools to inspect local files/commands or archived session history.\n\
{shell_note}\n\
Either call a tool (`run_bash` if enabled, or `recall_history`), OR return strictly valid JSON ONLY:\n\
{{\"task_completed\": bool, \"should_continue\": bool, \"next_action_plan\": \"string\", \"reason\": \"string\"}}\n\
If a proxy ignores function calling, you may also emit JSON:\n\
{{\"tool\": \"run_bash\", \"command\": \"...\"}} or {{\"tool\": \"recall_history\", \"query\": \"...\", \"start_line\": 1, \"end_line\": 50}}"
        );
        let mut messages = build_messages(&cfg.model, history, &prompt, latest_frame);
        messages.extend(tool_transcript.iter().cloned());

        let mut tools = vec![json!({
            "type": "function",
            "function": {
                "name": "recall_history",
                "description": "Search or inspect archived session history lines (`history.txt`) beyond the active context window.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Optional keyword to filter history lines" },
                        "start_line": { "type": "integer", "description": "Optional 1-based start line number" },
                        "end_line": { "type": "integer", "description": "Optional 1-based end line number" }
                    }
                }
            }
        })];
        if allow_bash {
            tools.insert(
                0,
                json!({
                    "type": "function",
                    "function": {
                        "name": "run_bash",
                        "description": "Execute a safe, bounded, non-interactive shell command on the local machine to inspect files, git repos, logs, system info, or run quick scripts.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "command": { "type": "string", "description": "The shell command to run" }
                            },
                            "required": ["command"]
                        }
                    }
                }),
            );
        }

        let url = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
        let is_dashscope = url.to_ascii_lowercase().contains("dashscope.aliyuncs.com");
        let mut body = json!({
            "model": cfg.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": cfg.reflect_max_tokens.max(1024),
            "temperature": 0.0,
        });
        if is_dashscope {
            body["enable_thinking"] = json!(false);
        }

        let mut req = self.client_for(&url).post(&url).json(&body);
        if let Some(tok) = cfg.resolve_api_token() {
            req = req.bearer_auth(tok);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("Slow Planner request failed: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let err_body = resp.text().await.unwrap_or_default();
            return Err(format!("Slow Planner returned {status}: {err_body}"));
        }
        let payload: Value = resp
            .json()
            .await
            .map_err(|e| format!("invalid Slow Planner JSON: {e}"))?;
        let msg = payload
            .pointer("/choices/0/message")
            .cloned()
            .unwrap_or(Value::Null);

        if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array)
            && let Some(first) = calls.first()
        {
            let call_id = first
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("call_1")
                .to_string();
            let name = first
                .pointer("/function/name")
                .and_then(Value::as_str)
                .unwrap_or("");
            let args_raw = first
                .pointer("/function/arguments")
                .and_then(Value::as_str)
                .unwrap_or("{}");
            let args: Value = serde_json::from_str(args_raw).unwrap_or(Value::Null);
            if name == "run_bash"
                && let Some(command) = args.get("command").and_then(Value::as_str)
            {
                return Ok(SlowToolStep::RunBash {
                    call_id,
                    command: command.to_string(),
                    assistant_msg: Some(msg),
                });
            }
            if name == "recall_history" {
                return Ok(SlowToolStep::RecallHistory {
                    call_id,
                    query: args.get("query").and_then(Value::as_str).map(String::from),
                    start_line: args
                        .get("start_line")
                        .and_then(Value::as_u64)
                        .map(|v| v as usize),
                    end_line: args
                        .get("end_line")
                        .and_then(Value::as_u64)
                        .map(|v| v as usize),
                    assistant_msg: Some(msg),
                });
            }
        }

        let content = msg
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let fallback_text = if !content.is_empty() {
            content
        } else {
            msg.get("reasoning_content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
        };
        if let (Some(s), Some(e)) = (fallback_text.find('{'), fallback_text.rfind('}'))
            && let Ok(val) = serde_json::from_str::<Value>(&fallback_text[s..=e])
            && let Some(tool) = val.get("tool").and_then(Value::as_str)
        {
            if tool == "run_bash"
                && let Some(command) = val.get("command").and_then(Value::as_str)
            {
                return Ok(SlowToolStep::RunBash {
                    call_id: "json_call".to_string(),
                    command: command.to_string(),
                    assistant_msg: None,
                });
            }
            if tool == "recall_history" {
                return Ok(SlowToolStep::RecallHistory {
                    call_id: "json_call".to_string(),
                    query: val.get("query").and_then(Value::as_str).map(String::from),
                    start_line: val
                        .get("start_line")
                        .and_then(Value::as_u64)
                        .map(|v| v as usize),
                    end_line: val
                        .get("end_line")
                        .and_then(Value::as_u64)
                        .map(|v| v as usize),
                    assistant_msg: None,
                });
            }
        }
        let decision = parse_reflection_json(fallback_text).unwrap_or(ReflectionDecision {
            task_completed: true,
            should_continue: false,
            next_action_plan: String::new(),
            reason: fallback_text.to_string(),
            recall_range: None,
        });
        Ok(SlowToolStep::Final(decision))
    }
}

fn frame_data_url(bytes: &[u8]) -> String {
    let mime = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else {
        "image/jpeg"
    };
    format!("data:{mime};base64,{}", B64.encode(bytes))
}

fn build_messages(
    model: &str,
    history: &[MemoryTurn],
    current_user_text: &str,
    latest_frame: Option<&ScreenFrame>,
) -> Vec<Value> {
    let norm1000 = uses_norm1000_coords(model);
    let mut messages = vec![json!({
        "role": "system",
        "content": build_system_prompt_for_model(model),
    })];
    // Keep ALL text turns for full chronological planning context, but attach base64 images only
    // for the 1 most recent visual history turn (+ `latest_frame` = max 2 screenshots/request)
    // so every step stays fast (~33% less image payload/tokens) while preserving before/after diff.
    let img_indices: Vec<usize> = history
        .iter()
        .enumerate()
        .filter_map(|(idx, t)| t.frame.as_ref().map(|_| idx))
        .collect();
    let keep_from = img_indices
        .len()
        .checked_sub(1)
        .and_then(|pos| img_indices.get(pos).copied())
        .unwrap_or(0);

    let tag_for = |frame: &ScreenFrame, text: &str| {
        if norm1000 {
            format!("[Coords 0..1000]\n{text}")
        } else {
            format!(
                "[Screen {}x{}]\n{text}",
                frame.image_width.max(1),
                frame.image_height.max(1)
            )
        }
    };

    for (idx, turn) in history.iter().enumerate() {
        if let Some(frame) = &turn.frame
            && idx >= keep_from
        {
            let text_with_dim = tag_for(frame, &turn.text);
            messages.push(json!({
                "role": turn.role,
                "content": [
                    { "type": "text", "text": text_with_dim },
                    { "type": "image_url", "image_url": { "url": frame_data_url(&frame.jpeg) } }
                ]
            }));
        } else {
            messages.push(json!({
                "role": turn.role,
                "content": turn.text,
            }));
        }
    }
    if let Some(frame) = latest_frame {
        let text_with_dim = tag_for(frame, current_user_text);
        messages.push(json!({
            "role": "user",
            "content": [
                { "type": "text", "text": text_with_dim },
                { "type": "image_url", "image_url": { "url": frame_data_url(&frame.jpeg) } }
            ]
        }));
    } else {
        messages.push(json!({
            "role": "user",
            "content": current_user_text,
        }));
    }
    messages
}

/// Extracts a [`ReflectionDecision`] from raw model output (tolerating markdown fences).
pub fn parse_reflection_json(raw: &str) -> Result<ReflectionDecision, String> {
    let trimmed = raw.trim();
    let json_slice = if let (Some(s), Some(e)) = (trimmed.find('{'), trimmed.rfind('}')) {
        &trimmed[s..=e]
    } else {
        trimmed
    };
    serde_json::from_str::<ReflectionDecision>(json_slice)
        .map_err(|e| format!("failed to parse ReflectionDecision JSON: {e} (raw: {trimmed})"))
}
