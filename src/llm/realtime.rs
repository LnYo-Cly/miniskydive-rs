//! Full-duplex WebSocket bridge for:
//! - OpenAI Realtime API (`/v1/realtime`, 24 kHz PCM16 + JPEG frames + streaming text deltas)
//! - Google Gemini Live API (`BidiGenerateContent`, 16 kHz PCM16 + live JPEG video frames +
//!   `contextWindowCompression` + `sessionResumption`)

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

use crate::config::{LlmConfig, LlmDialect};
use crate::parser::LineActionParser;
use crate::prompts::build_realtime_system_prompt;
use crate::types::{ActionCommand, ScreenFrame};

/// Session startup mode for [`RealtimeBridge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RealtimeSessionMode {
    /// Live full-duplex microphone voice session (`server_vad` enabled).
    Voice,
    /// Text + screen-frame turn-based session (`turn_detection: null` so Bailian commits images cleanly).
    Text,
}

/// Inbound messages sent from the runtime into a live full-duplex WebSocket session.
#[derive(Debug, Clone)]
pub enum RealtimeInbound {
    /// Raw PCM16 mono audio chunk (24kHz for OpenAI Realtime, 16kHz for Bailian/Gemini Live).
    AudioPcm16(Vec<u8>),
    /// Live JPEG screen frame (streamed during active speech).
    ScreenJpeg(ScreenFrame),
    /// Direct text instruction without a fresh screen commit.
    UserText(String),
    /// Atomic multimodal turn (fresh screen frame + text prompt) with verified Bailian image-commit.
    TurnWithFrame { frame: ScreenFrame, text: String },
    /// Interrupts any in-flight model response immediately.
    Interrupt,
    /// Gracefully closes the WebSocket session.
    Close,
}

/// Outbound events emitted by a live full-duplex WebSocket session.
#[derive(Debug, Clone)]
pub enum RealtimeOutbound {
    ActionLine(String, ActionCommand),
    AudioDelta { pcm16: Vec<u8>, sample_rate: u32 },
    PartialTranscript(String),
    Transcript(String),
    SpeechStarted,
    SpeechStopped,
    TurnDone,
    Closed(String),
    Error(String),
}

/// Handle to a running background OpenAI Realtime or Gemini Live WebSocket session.
#[derive(Clone)]
pub struct RealtimeBridge {
    tx: mpsc::UnboundedSender<RealtimeInbound>,
}

impl RealtimeBridge {
    /// Connects to Realtime WS in full-duplex voice mode (`server_vad` enabled).
    pub async fn connect(
        cfg: &LlmConfig,
    ) -> Result<(Self, mpsc::UnboundedReceiver<RealtimeOutbound>), String> {
        Self::connect_with_mode(cfg, RealtimeSessionMode::Voice).await
    }

    /// Connects to OpenAI Realtime, Alibaba Bailian Qwen-Omni-Realtime, or Google Gemini Live
    /// in the requested [`RealtimeSessionMode`].
    pub async fn connect_with_mode(
        cfg: &LlmConfig,
        mode: RealtimeSessionMode,
    ) -> Result<(Self, mpsc::UnboundedReceiver<RealtimeOutbound>), String> {
        let token = cfg
            .resolve_api_token()
            .ok_or_else(|| format!("missing API token in env `{}`", cfg.api_key_env))?;
        let dialect = cfg.dialect;
        let ws_url = build_ws_url(cfg, &token)?;

        let mut req = ws_url
            .into_client_request()
            .map_err(|e| format!("invalid Realtime WS URL: {e}"))?;
        if matches!(
            dialect,
            LlmDialect::OpenaiRealtime | LlmDialect::QwenOmniRealtime
        ) {
            req.headers_mut().insert(
                "Authorization",
                format!("Bearer {token}")
                    .parse()
                    .map_err(|e| format!("invalid auth header: {e}"))?,
            );
            if dialect == LlmDialect::OpenaiRealtime {
                req.headers_mut().insert(
                    "OpenAI-Beta",
                    "realtime=v1"
                        .parse()
                        .map_err(|e| format!("invalid beta header: {e}"))?,
                );
            }
        }

        let (ws_stream, _) = connect_async(req)
            .await
            .map_err(|e| format!("Realtime WebSocket handshake failed: {e}"))?;
        let (mut write, mut read) = ws_stream.split();

        let modalities = if cfg.realtime_audio_out && mode == RealtimeSessionMode::Voice {
            json!(["text", "audio"])
        } else {
            json!(["text"])
        };
        let voice_turn_detection = json!({
            "type": "server_vad",
            "threshold": 0.4,
            "prefix_padding_ms": 200,
            "silence_duration_ms": 350,
            "create_response": true,
            "interrupt_response": true,
        });
        let initial_td = if mode == RealtimeSessionMode::Voice {
            voice_turn_detection.clone()
        } else {
            Value::Null
        };

        // Send initial session configuration frame.
        let setup_msg = match dialect {
            LlmDialect::OpenaiRealtime => json!({
                "type": "session.update",
                "session": {
                    "instructions": build_realtime_system_prompt(),
                    "modalities": modalities,
                    "input_audio_format": "pcm16",
                    "input_audio_transcription": { "model": "gpt-4o-mini-transcribe" },
                    "turn_detection": if mode == RealtimeSessionMode::Voice {
                        json!({
                            "type": "server_vad",
                            "threshold": 0.45,
                            "prefix_padding_ms": 200,
                            "silence_duration_ms": 380,
                            "create_response": true,
                            "interrupt_response": true,
                        })
                    } else {
                        Value::Null
                    },
                }
            }),
            LlmDialect::QwenOmniRealtime => json!({
                "event_id": format!("ev_{}", uuid::Uuid::new_v4().simple()),
                "type": "session.update",
                "session": {
                    "instructions": build_realtime_system_prompt(),
                    "modalities": modalities,
                    "input_audio_format": "pcm16",
                    "input_audio_transcription": {
                        "model": "qwen3-asr-flash-realtime",
                    },
                    "turn_detection": initial_td,
                }
            }),
            LlmDialect::GeminiLive => {
                let model_name = if cfg.model.starts_with("models/") {
                    cfg.model.clone()
                } else {
                    format!("models/{}", cfg.model)
                };
                let resp_mods = if cfg.realtime_audio_out && mode == RealtimeSessionMode::Voice {
                    json!(["TEXT", "AUDIO"])
                } else {
                    json!(["TEXT"])
                };
                json!({
                    "setup": {
                        "model": model_name,
                        "generationConfig": { "responseModalities": resp_mods },
                        "systemInstruction": {
                            "parts": [{ "text": build_realtime_system_prompt() }]
                        },
                        "contextWindowCompression": { "slidingWindow": {} },
                        "sessionResumption": {},
                    }
                })
            }
            LlmDialect::Deepseek => {
                return Err(
                    "RealtimeBridge requires dialect `openai_realtime`, `qwen_omni_realtime`, or `gemini_live`"
                        .to_string(),
                );
            }
        };
        write
            .send(Message::Text(setup_msg.to_string().into()))
            .await
            .map_err(|e| format!("failed to send Realtime setup frame: {e}"))?;

        let (in_tx, mut in_rx) = mpsc::unbounded_channel::<RealtimeInbound>();
        let (out_tx, out_rx) = mpsc::unbounded_channel::<RealtimeOutbound>();
        let resp_modalities = modalities.clone();
        let sys_instructions = build_realtime_system_prompt();

        tokio::spawn(async move {
            let mut parser = LineActionParser::new();
            let mut qwen_audio_primed = false;
            let mut qwen_vad_active = mode == RealtimeSessionMode::Voice;
            let mut restore_qwen_vad = false;
            let mut partial_buf = String::new();
            let mut close_reason = "closed".to_string();
            loop {
                tokio::select! {
                    inbound = in_rx.recv() => {
                        let Some(msg) = inbound else { break; };
                        match msg {
                            RealtimeInbound::Close => {
                                let _ = write.close().await;
                                close_reason = "client_close".to_string();
                                break;
                            }
                            RealtimeInbound::Interrupt => {
                                if matches!(
                                    dialect,
                                    LlmDialect::OpenaiRealtime | LlmDialect::QwenOmniRealtime
                                ) {
                                    let _ = send_json(&mut write, &json!({ "type": "response.cancel" })).await;
                                    let _ = send_json(&mut write, &json!({ "type": "input_audio_buffer.clear" })).await;
                                }
                            }
                            RealtimeInbound::AudioPcm16(pcm) => {
                                // Never pollute the manual audio buffer while a Bailian TurnWithFrame
                                // continuation is temporarily running with `turn_detection: null`.
                                if dialect == LlmDialect::QwenOmniRealtime && restore_qwen_vad {
                                    continue;
                                }
                                qwen_audio_primed = true;
                                let b64 = B64.encode(&pcm);
                                let payload = match dialect {
                                    LlmDialect::OpenaiRealtime | LlmDialect::QwenOmniRealtime => json!({
                                        "type": "input_audio_buffer.append",
                                        "audio": b64,
                                    }),
                                    LlmDialect::GeminiLive => json!({
                                        "realtimeInput": {
                                            "mediaChunks": [{
                                                "mimeType": "audio/pcm;rate=16000",
                                                "data": b64,
                                            }]
                                        }
                                    }),
                                    LlmDialect::Deepseek => continue,
                                };
                                if let Err(e) = send_json(&mut write, &payload).await {
                                    close_reason = e;
                                    break;
                                }
                            }
                            RealtimeInbound::ScreenJpeg(frame) => {
                                if dialect == LlmDialect::QwenOmniRealtime && !qwen_audio_primed {
                                    // Bailian requires at least one audio append before appending images.
                                    let silence_b64 = B64.encode(vec![0u8; 3200]);
                                    let _ = send_json(
                                        &mut write,
                                        &json!({
                                            "type": "input_audio_buffer.append",
                                            "audio": silence_b64,
                                        }),
                                    )
                                    .await;
                                    qwen_audio_primed = true;
                                }
                                let b64 = B64.encode(&frame.jpeg);
                                let payload = match dialect {
                                    LlmDialect::OpenaiRealtime => json!({
                                        "type": "conversation.item.create",
                                        "item": {
                                            "type": "message",
                                            "role": "user",
                                            "content": [{
                                                "type": "input_image",
                                                "image_url": format!("data:image/jpeg;base64,{b64}")
                                            }]
                                        }
                                    }),
                                    LlmDialect::QwenOmniRealtime => json!({
                                        "type": "input_image_buffer.append",
                                        "image": b64,
                                    }),
                                    LlmDialect::GeminiLive => json!({
                                        "realtimeInput": {
                                            "mediaChunks": [{
                                                "mimeType": "image/jpeg",
                                                "data": b64,
                                            }]
                                        }
                                    }),
                                    LlmDialect::Deepseek => continue,
                                };
                                let _ = send_json(&mut write, &payload).await;
                            }
                            RealtimeInbound::UserText(text) => {
                                match dialect {
                                    LlmDialect::OpenaiRealtime | LlmDialect::QwenOmniRealtime => {
                                        let _ = send_json(&mut write, &json!({
                                            "type": "conversation.item.create",
                                            "item": {
                                                "type": "message",
                                                "role": "user",
                                                "content": [{ "type": "input_text", "text": text }]
                                            }
                                        })).await;
                                        let _ = send_json(&mut write, &json!({
                                            "type": "response.create",
                                            "response": { "modalities": resp_modalities }
                                        })).await;
                                    }
                                    LlmDialect::GeminiLive => {
                                        let _ = send_json(&mut write, &json!({
                                            "clientContent": {
                                                "turns": [{
                                                    "role": "user",
                                                    "parts": [{ "text": text }]
                                                }],
                                                "turnComplete": true
                                            }
                                        })).await;
                                    }
                                    LlmDialect::Deepseek => {}
                                }
                            }
                            RealtimeInbound::TurnWithFrame { frame, text } => {
                                let img_b64 = B64.encode(&frame.jpeg);
                                match dialect {
                                    LlmDialect::QwenOmniRealtime => {
                                        // Verified against Bailian: committing 300ms silence + image with
                                        // `turn_detection: null` guarantees real `video_tokens > 0` on
                                        // text and multi-step continuation turns.
                                        if qwen_vad_active {
                                            let _ = send_json(&mut write, &json!({
                                                "type": "input_audio_buffer.clear",
                                            })).await;
                                            let _ = send_json(&mut write, &json!({
                                                "event_id": format!("ev_{}", uuid::Uuid::new_v4().simple()),
                                                "type": "session.update",
                                                "session": {
                                                    "instructions": sys_instructions,
                                                    "modalities": resp_modalities,
                                                    "input_audio_format": "pcm16",
                                                    "turn_detection": Value::Null,
                                                }
                                            })).await;
                                            qwen_vad_active = false;
                                            restore_qwen_vad = true;
                                        }
                                        let sil_b64 = B64.encode(vec![0u8; 9600]);
                                        let _ = send_json(&mut write, &json!({
                                            "type": "input_audio_buffer.append",
                                            "audio": sil_b64,
                                        })).await;
                                        let _ = send_json(&mut write, &json!({
                                            "type": "input_image_buffer.append",
                                            "image": img_b64,
                                        })).await;
                                        let _ = send_json(&mut write, &json!({
                                            "type": "input_audio_buffer.commit",
                                        })).await;
                                        let _ = send_json(&mut write, &json!({
                                            "type": "conversation.item.create",
                                            "item": {
                                                "type": "message",
                                                "role": "user",
                                                "content": [{ "type": "input_text", "text": text }]
                                            }
                                        })).await;
                                        let _ = send_json(&mut write, &json!({
                                            "type": "response.create",
                                            "response": { "modalities": resp_modalities }
                                        })).await;
                                        qwen_audio_primed = false;
                                    }
                                    LlmDialect::OpenaiRealtime => {
                                        let _ = send_json(&mut write, &json!({
                                            "type": "conversation.item.create",
                                            "item": {
                                                "type": "message",
                                                "role": "user",
                                                "content": [
                                                    {
                                                        "type": "input_image",
                                                        "image_url": format!("data:image/jpeg;base64,{img_b64}")
                                                    },
                                                    { "type": "input_text", "text": text }
                                                ]
                                            }
                                        })).await;
                                        let _ = send_json(&mut write, &json!({
                                            "type": "response.create",
                                            "response": { "modalities": resp_modalities }
                                        })).await;
                                    }
                                    LlmDialect::GeminiLive => {
                                        let _ = send_json(&mut write, &json!({
                                            "realtimeInput": {
                                                "mediaChunks": [{
                                                    "mimeType": "image/jpeg",
                                                    "data": img_b64,
                                                }]
                                            }
                                        })).await;
                                        let _ = send_json(&mut write, &json!({
                                            "clientContent": {
                                                "turns": [{
                                                    "role": "user",
                                                    "parts": [{ "text": text }]
                                                }],
                                                "turnComplete": true
                                            }
                                        })).await;
                                    }
                                    LlmDialect::Deepseek => {}
                                }
                            }
                        }
                    }
                    incoming = read.next() => {
                        let Some(Ok(frame)) = incoming else { break; };
                        let text = match frame {
                            Message::Text(t) => t.to_string(),
                            Message::Binary(b) => String::from_utf8_lossy(&b).into_owned(),
                            Message::Close(_) => break,
                            _ => continue,
                        };
                        let Ok(val) = serde_json::from_str::<Value>(&text) else {
                            continue;
                        };
                        let etype = val
                            .get("type")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("");
                        tracing::debug!(
                            dialect = ?dialect,
                            event_type = etype,
                            raw = %text,
                            "realtime ws rx"
                        );
                        if matches!(
                            etype,
                            "input_audio_buffer.committed"
                                | "input_audio_buffer.cleared"
                                | "input_audio_buffer.speech_stopped"
                                | "response.done"
                        ) {
                            qwen_audio_primed = false;
                        }
                        if dialect == LlmDialect::QwenOmniRealtime
                            && (etype == "error" || val.get("code").is_some())
                        {
                            let err_msg = val
                                .pointer("/error/message")
                                .or_else(|| val.get("message"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            if err_msg.contains("append image before append audio") {
                                qwen_audio_primed = false;
                                tracing::debug!("ignoring benign bailian image-before-audio race");
                                continue;
                            }
                        }
                        if matches!(etype, "response.done" | "error" | "response.cancelled")
                            && dialect == LlmDialect::QwenOmniRealtime
                            && restore_qwen_vad
                        {
                            restore_qwen_vad = false;
                            qwen_vad_active = true;
                            let _ = send_json(&mut write, &json!({
                                "type": "input_audio_buffer.clear",
                            })).await;
                            let _ = send_json(&mut write, &json!({
                                "event_id": format!("ev_{}", uuid::Uuid::new_v4().simple()),
                                "type": "session.update",
                                "session": {
                                    "instructions": sys_instructions,
                                    "modalities": resp_modalities,
                                    "input_audio_format": "pcm16",
                                    "input_audio_transcription": {
                                        "model": "qwen3-asr-flash-realtime",
                                    },
                                    "turn_detection": voice_turn_detection,
                                }
                            })).await;
                        }
                        handle_server_frame(dialect, &val, &mut parser, &mut partial_buf, &out_tx);
                    }
                }
            }
            if close_reason != "client_close" {
                let _ = out_tx.send(RealtimeOutbound::Closed(close_reason));
            }
        });

        Ok((Self { tx: in_tx }, out_rx))
    }

    pub fn send(&self, msg: RealtimeInbound) -> Result<(), String> {
        self.tx
            .send(msg)
            .map_err(|_| "Realtime WebSocket session is closed".to_string())
    }
}

async fn send_json<S>(sink: &mut S, val: &Value) -> Result<(), String>
where
    S: SinkExt<Message> + Unpin,
    S::Error: std::fmt::Display,
{
    sink.send(Message::Text(val.to_string().into()))
        .await
        .map_err(|e| format!("WS send error: {e}"))
}

fn handle_server_frame(
    dialect: LlmDialect,
    val: &Value,
    parser: &mut LineActionParser,
    partial_buf: &mut String,
    out_tx: &mpsc::UnboundedSender<RealtimeOutbound>,
) {
    match dialect {
        LlmDialect::OpenaiRealtime | LlmDialect::QwenOmniRealtime => {
            if let Some(code) = val.get("code").and_then(Value::as_str) {
                let msg = val
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown Realtime API error");
                let _ = out_tx.send(RealtimeOutbound::Error(format!("{code}: {msg}")));
                return;
            }
            let etype = val.get("type").and_then(Value::as_str).unwrap_or("");
            match etype {
                "input_audio_buffer.speech_started" => {
                    partial_buf.clear();
                    let _ = out_tx.send(RealtimeOutbound::SpeechStarted);
                }
                "input_audio_buffer.speech_stopped" => {
                    let _ = out_tx.send(RealtimeOutbound::SpeechStopped);
                }
                "conversation.item.input_audio_transcription.text" => {
                    let confirmed = val.get("text").and_then(Value::as_str).unwrap_or("");
                    let stash = val.get("stash").and_then(Value::as_str).unwrap_or("");
                    let combined = format!("{confirmed}{stash}");
                    if !combined.trim().is_empty() {
                        *partial_buf = combined.clone();
                        let _ = out_tx.send(RealtimeOutbound::PartialTranscript(combined));
                    }
                }
                "conversation.item.input_audio_transcription.delta" => {
                    if let Some(delta) = val.get("delta").and_then(Value::as_str)
                        && !delta.is_empty()
                    {
                        partial_buf.push_str(delta);
                        let _ =
                            out_tx.send(RealtimeOutbound::PartialTranscript(partial_buf.clone()));
                    }
                }
                "conversation.item.input_audio_transcription.completed" => {
                    partial_buf.clear();
                    if let Some(t) = val.get("transcript").and_then(Value::as_str)
                        && !t.trim().is_empty()
                    {
                        let _ = out_tx.send(RealtimeOutbound::Transcript(t.to_string()));
                    }
                }
                "response.text.delta"
                | "response.output_text.delta"
                | "response.audio_transcript.delta" => {
                    if let Some(delta) = val.get("delta").and_then(Value::as_str) {
                        for (raw, cmd) in parser.push_delta(delta) {
                            let _ = out_tx.send(RealtimeOutbound::ActionLine(raw, cmd));
                        }
                    }
                }
                "response.audio.delta" | "response.output_audio.delta" => {
                    if let Some(b64) = val.get("delta").and_then(Value::as_str)
                        && let Ok(pcm16) = B64.decode(b64)
                        && !pcm16.is_empty()
                    {
                        let _ = out_tx.send(RealtimeOutbound::AudioDelta {
                            pcm16,
                            sample_rate: 24_000,
                        });
                    }
                }
                "response.done" => {
                    for (raw, cmd) in parser.finish() {
                        let _ = out_tx.send(RealtimeOutbound::ActionLine(raw, cmd));
                    }
                    let _ = out_tx.send(RealtimeOutbound::TurnDone);
                }
                "error" => {
                    let msg = val
                        .pointer("/error/message")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown OpenAI Realtime error");
                    let _ = out_tx.send(RealtimeOutbound::Error(msg.to_string()));
                }
                _ => {}
            }
        }
        LlmDialect::GeminiLive => {
            if let Some(parts) = val
                .pointer("/serverContent/modelTurn/parts")
                .and_then(Value::as_array)
            {
                for part in parts {
                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        for (raw, cmd) in parser.push_delta(text) {
                            let _ = out_tx.send(RealtimeOutbound::ActionLine(raw, cmd));
                        }
                    }
                    if let Some(inline) = part.get("inlineData")
                        && let Some(mime) = inline.get("mimeType").and_then(Value::as_str)
                        && mime.starts_with("audio/pcm")
                        && let Some(b64) = inline.get("data").and_then(Value::as_str)
                        && let Ok(pcm16) = B64.decode(b64)
                        && !pcm16.is_empty()
                    {
                        let _ = out_tx.send(RealtimeOutbound::AudioDelta {
                            pcm16,
                            sample_rate: 24_000,
                        });
                    }
                }
            }
            if val
                .pointer("/serverContent/turnComplete")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                for (raw, cmd) in parser.finish() {
                    let _ = out_tx.send(RealtimeOutbound::ActionLine(raw, cmd));
                }
                let _ = out_tx.send(RealtimeOutbound::TurnDone);
            }
        }
        LlmDialect::Deepseek => {}
    }
}

fn build_ws_url(cfg: &LlmConfig, token: &str) -> Result<String, String> {
    let base = cfg.base_url.trim().trim_end_matches('/');
    match cfg.dialect {
        LlmDialect::OpenaiRealtime => {
            let ws_base = base
                .replacen("https://", "wss://", 1)
                .replacen("http://", "ws://", 1);
            if ws_base.contains("model=") {
                Ok(ws_base)
            } else if ws_base.ends_with("/realtime") {
                Ok(format!("{ws_base}?model={}", cfg.model))
            } else {
                Ok(format!("{ws_base}/realtime?model={}", cfg.model))
            }
        }
        LlmDialect::QwenOmniRealtime => {
            let ws_base = if base.is_empty() || base.contains("openai.com") {
                "wss://dashscope.aliyuncs.com/api-ws/v1/realtime".to_string()
            } else {
                base.replacen("https://", "wss://", 1)
                    .replacen("http://", "ws://", 1)
            };
            if ws_base.contains("model=") {
                Ok(ws_base)
            } else {
                Ok(format!("{ws_base}?model={}", cfg.model))
            }
        }
        LlmDialect::GeminiLive => {
            if base.contains("BidiGenerateContent") {
                if base.contains("key=") {
                    Ok(base.to_string())
                } else {
                    Ok(format!("{base}?key={token}"))
                }
            } else {
                Ok(format!(
                    "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key={token}"
                ))
            }
        }
        LlmDialect::Deepseek => {
            Err("build_ws_url requires openai_realtime or gemini_live".to_string())
        }
    }
}
