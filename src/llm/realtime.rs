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
use crate::prompts::build_system_prompt;
use crate::types::{ActionCommand, ScreenFrame};

/// Inbound messages sent from the runtime into a live full-duplex WebSocket session.
#[derive(Debug, Clone)]
pub enum RealtimeInbound {
    /// Raw PCM16 mono audio chunk (24kHz for OpenAI Realtime, 16kHz for Gemini Live).
    AudioPcm16(Vec<u8>),
    /// Live JPEG screen frame.
    ScreenJpeg(ScreenFrame),
    /// Direct text instruction.
    UserText(String),
    /// Interrupts any in-flight model response immediately.
    Interrupt,
    /// Gracefully closes the WebSocket session.
    Close,
}

/// Outbound events emitted by a live full-duplex WebSocket session.
#[derive(Debug, Clone)]
pub enum RealtimeOutbound {
    ActionLine(String, ActionCommand),
    Transcript(String),
    SpeechStarted,
    TurnDone,
    Error(String),
}

/// Handle to a running background OpenAI Realtime or Gemini Live WebSocket session.
pub struct RealtimeBridge {
    tx: mpsc::UnboundedSender<RealtimeInbound>,
}

impl RealtimeBridge {
    /// Connects to either OpenAI Realtime or Google Gemini Live based on `cfg.dialect`
    /// and returns `(bridge_handle, outbound_receiver)`.
    pub async fn connect(
        cfg: &LlmConfig,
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

        // Send initial session configuration frame.
        let setup_msg = match dialect {
            LlmDialect::OpenaiRealtime => json!({
                "type": "session.update",
                "session": {
                    "instructions": build_system_prompt(),
                    "modalities": ["text"],
                    "input_audio_format": "pcm16",
                    "turn_detection": { "type": "server_vad" },
                }
            }),
            LlmDialect::QwenOmniRealtime => json!({
                "event_id": format!("ev_{}", uuid::Uuid::new_v4().simple()),
                "type": "session.update",
                "session": {
                    "instructions": build_system_prompt(),
                    "modalities": ["text"],
                    "input_audio_format": "pcm16",
                    "turn_detection": { "type": "server_vad" },
                }
            }),
            LlmDialect::GeminiLive => {
                let model_name = if cfg.model.starts_with("models/") {
                    cfg.model.clone()
                } else {
                    format!("models/{}", cfg.model)
                };
                json!({
                    "setup": {
                        "model": model_name,
                        "generationConfig": { "responseModalities": ["TEXT"] },
                        "systemInstruction": {
                            "parts": [{ "text": build_system_prompt() }]
                        },
                        "contextWindowCompression": { "slidingWindow": {} },
                        "sessionResumption": {},
                    }
                })
            }
            LlmDialect::Deepseek => {
                return Err(
                    "RealtimeBridge requires dialect `openai_realtime` or `gemini_live`"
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

        tokio::spawn(async move {
            let mut parser = LineActionParser::new();
            loop {
                tokio::select! {
                    inbound = in_rx.recv() => {
                        let Some(msg) = inbound else { break; };
                        match msg {
                            RealtimeInbound::Close => {
                                let _ = write.close().await;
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
                                let _ = send_json(&mut write, &payload).await;
                            }
                            RealtimeInbound::ScreenJpeg(frame) => {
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
                                            "response": { "modalities": ["text"] }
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
                        handle_server_frame(dialect, &val, &mut parser, &out_tx);
                    }
                }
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
    out_tx: &mpsc::UnboundedSender<RealtimeOutbound>,
) {
    match dialect {
        LlmDialect::OpenaiRealtime | LlmDialect::QwenOmniRealtime => {
            let etype = val.get("type").and_then(Value::as_str).unwrap_or("");
            match etype {
                "input_audio_buffer.speech_started" => {
                    let _ = out_tx.send(RealtimeOutbound::SpeechStarted);
                }
                "conversation.item.input_audio_transcription.completed" => {
                    if let Some(t) = val.get("transcript").and_then(Value::as_str) {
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
                "response.done" => {
                    if let Some((raw, cmd)) = parser.finish() {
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
                }
            }
            if val
                .pointer("/serverContent/turnComplete")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                if let Some((raw, cmd)) = parser.finish() {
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
