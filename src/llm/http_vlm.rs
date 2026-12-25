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
use crate::prompts::{FAST_OUTPUT_HINT, REFLECT_PROMPT, build_system_prompt};
use crate::types::{ActionCommand, ReflectionDecision, ScreenFrame};

/// HTTP Vision LLM client supporting both no-CoT SSE streaming and low-thinking JSON reflection.
#[derive(Clone)]
pub struct HttpVlmClient {
    http: Client,
    http_local: Client,
}

impl HttpVlmClient {
    pub fn new(timeout_s: f64) -> Result<Self, String> {
        let timeout = Duration::from_secs_f64(timeout_s.max(5.0));
        let http = Client::builder()
            .timeout(timeout)
            .build()
            .map_err(|e| format!("failed to build HTTP client: {e}"))?;
        let http_local = Client::builder()
            .no_proxy()
            .timeout(timeout)
            .build()
            .map_err(|e| format!("failed to build local HTTP client: {e}"))?;
        Ok(Self { http, http_local })
    }

    fn client_for(&self, url: &str) -> &Client {
        let lower = url.to_ascii_lowercase();
        if lower.starts_with("http://127.0.0.1")
            || lower.starts_with("http://localhost")
            || lower.starts_with("http://[::1]")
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
            history,
            &format!("{instruction}\n{FAST_OUTPUT_HINT}"),
            latest_frame,
        );
        let url = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
        let body = json!({
            "model": cfg.model,
            "messages": messages,
            "max_tokens": cfg.action_max_tokens,
            "temperature": 0.1,
            "stream": true,
        });

        let mut req = self.client_for(&url).post(&url).json(&body);
        if let Some(tok) = cfg.resolve_api_token() {
            req = req.bearer_auth(tok);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("HTTP VLM stream request failed: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let err_body = resp.text().await.unwrap_or_default();
            return Err(format!("HTTP VLM returned {status}: {err_body}"));
        }

        let mut parser = LineActionParser::new();
        let mut full_text = String::new();
        let mut sse_buf = String::new();
        let mut stream = resp.bytes_stream();

        while let Some(chunk) = stream.next().await {
            let bytes = chunk.map_err(|e| format!("SSE stream read error: {e}"))?;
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
        if let Some(last) = parser.finish() {
            let _ = tx.send(last);
        }
        Ok(full_text)
    }

    /// Performs post-action low-thinking verification returning a strict [`ReflectionDecision`].
    pub async fn reflect_after_action(
        &self,
        cfg: &LlmConfig,
        history: &[MemoryTurn],
        latest_frame: Option<&ScreenFrame>,
    ) -> Result<ReflectionDecision, String> {
        let messages = build_messages(history, REFLECT_PROMPT, latest_frame);
        let url = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
        let body = json!({
            "model": cfg.model,
            "messages": messages,
            "max_tokens": cfg.reflect_max_tokens,
            "temperature": 0.0,
            "response_format": { "type": "json_object" },
        });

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
            return Err(format!("HTTP VLM reflection returned {status}: {err_body}"));
        }
        let payload: Value = resp
            .json()
            .await
            .map_err(|e| format!("invalid reflection JSON response: {e}"))?;
        let raw_content = payload
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .unwrap_or("{}");
        parse_reflection_json(raw_content)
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
    history: &[MemoryTurn],
    current_user_text: &str,
    latest_frame: Option<&ScreenFrame>,
) -> Vec<Value> {
    let mut messages = vec![json!({
        "role": "system",
        "content": build_system_prompt(),
    })];
    for turn in history {
        if let Some(frame) = &turn.frame {
            messages.push(json!({
                "role": turn.role,
                "content": [
                    { "type": "text", "text": turn.text },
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
        messages.push(json!({
            "role": "user",
            "content": [
                { "type": "text", "text": current_user_text },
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
