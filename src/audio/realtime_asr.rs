//! Dedicated pure streaming ASR WebSocket ear (`qwen3-asr-flash-realtime`) for decoupled
//! MiniSkydive Dual-Mode operation (crisp Chinese/English live partial transcripts + server VAD
//! barge-in feeding directly into `DeepSeek-V4.1-Flash` or any HTTP Vision LLM).

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

/// Events emitted by the dedicated streaming ASR WebSocket ear.
#[derive(Debug, Clone)]
pub enum RealtimeAsrEvent {
    SpeechStarted,
    Partial(String),
    Completed(String),
    Closed(String),
    Error(String),
}

/// Handle streaming 16 kHz mono PCM16 microphone chunks into `qwen3-asr-flash-realtime`.
#[derive(Clone)]
pub struct RealtimeAsrBridge {
    tx: mpsc::UnboundedSender<Option<Vec<u8>>>,
}

impl RealtimeAsrBridge {
    /// Connects to Alibaba Bailian's dedicated `qwen3-asr-flash-realtime` streaming ASR endpoint.
    pub async fn connect_bailian(
        token: &str,
        language: &str,
    ) -> Result<(Self, mpsc::UnboundedReceiver<RealtimeAsrEvent>), String> {
        let ws_url =
            "wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model=qwen3-asr-flash-realtime";
        let mut req = ws_url
            .into_client_request()
            .map_err(|e| format!("invalid Bailian ASR WS URL: {e}"))?;
        req.headers_mut().insert(
            "Authorization",
            format!("Bearer {}", token.trim())
                .parse()
                .map_err(|e| format!("invalid ASR auth header: {e}"))?,
        );
        req.headers_mut().insert(
            "OpenAI-Beta",
            "realtime=v1"
                .parse()
                .map_err(|e| format!("invalid ASR beta header: {e}"))?,
        );

        let (ws_stream, _) = connect_async(req)
            .await
            .map_err(|e| format!("Bailian streaming ASR handshake failed: {e}"))?;
        let (mut write, mut read) = ws_stream.split();

        let mut transcription = serde_json::Map::new();
        let lang = language.trim();
        if !lang.is_empty() {
            transcription.insert("language".to_string(), json!(lang));
        }
        let setup = json!({
            "event_id": format!("asr_{}", uuid::Uuid::new_v4().simple()),
            "type": "session.update",
            "session": {
                "modalities": ["text"],
                "input_audio_format": "pcm",
                "sample_rate": 16000,
                "input_audio_transcription": Value::Object(transcription),
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": 0.25,
                    "silence_duration_ms": 550,
                }
            }
        });
        write
            .send(Message::Text(setup.to_string().into()))
            .await
            .map_err(|e| format!("failed to send Bailian ASR setup: {e}"))?;

        let (in_tx, mut in_rx) = mpsc::unbounded_channel::<Option<Vec<u8>>>();
        let (out_tx, out_rx) = mpsc::unbounded_channel::<RealtimeAsrEvent>();

        tokio::spawn(async move {
            let mut partial_buf = String::new();
            let mut close_reason = "closed".to_string();
            let mut ping_interval = tokio::time::interval(std::time::Duration::from_secs(25));
            ping_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            // Skip the immediate first tick so we ping every 25s while idle.
            ping_interval.tick().await;
            loop {
                tokio::select! {
                    _ = ping_interval.tick() => {
                        if let Err(e) = write.send(Message::Ping(Vec::new().into())).await {
                            close_reason = format!("ws keepalive ping failed: {e}");
                            break;
                        }
                    }
                    inbound = in_rx.recv() => {
                        match inbound {
                            Some(Some(pcm)) => {
                                let payload = json!({
                                    "event_id": format!("pcm_{}", uuid::Uuid::new_v4().simple()),
                                    "type": "input_audio_buffer.append",
                                    "audio": B64.encode(&pcm),
                                });
                                if let Err(e) = write.send(Message::Text(payload.to_string().into())).await {
                                    close_reason = format!("ws send failed: {e}");
                                    break;
                                }
                            }
                            Some(None) | None => {
                                let _ = write.close().await;
                                close_reason = "client_close".to_string();
                                break;
                            }
                        }
                    }
                    incoming = read.next() => {
                        let Some(Ok(frame)) = incoming else { break; };
                        let raw = match frame {
                            Message::Text(t) => t.to_string(),
                            Message::Binary(b) => String::from_utf8_lossy(&b).into_owned(),
                            Message::Close(_) => break,
                            _ => continue,
                        };
                        let Ok(val) = serde_json::from_str::<Value>(&raw) else {
                            continue;
                        };
                        if let Some(code) = val.get("code").and_then(Value::as_str) {
                            let msg = val.get("message").and_then(Value::as_str).unwrap_or("ASR error");
                            let _ = out_tx.send(RealtimeAsrEvent::Error(format!("{code}: {msg}")));
                            continue;
                        }
                        let etype = val.get("type").and_then(Value::as_str).unwrap_or("");
                        match etype {
                            "input_audio_buffer.speech_started" => {
                                partial_buf.clear();
                                let _ = out_tx.send(RealtimeAsrEvent::SpeechStarted);
                            }
                            "conversation.item.input_audio_transcription.text" => {
                                let confirmed = val.get("text").and_then(Value::as_str).unwrap_or("");
                                let stash = val.get("stash").and_then(Value::as_str).unwrap_or("");
                                let combined = format!("{confirmed}{stash}");
                                if !combined.trim().is_empty() {
                                    partial_buf = combined.clone();
                                    let _ = out_tx.send(RealtimeAsrEvent::Partial(combined));
                                }
                            }
                            "conversation.item.input_audio_transcription.delta" => {
                                if let Some(delta) = val.get("delta").and_then(Value::as_str)
                                    && !delta.is_empty()
                                {
                                    partial_buf.push_str(delta);
                                    let _ = out_tx.send(RealtimeAsrEvent::Partial(partial_buf.clone()));
                                }
                            }
                            "conversation.item.input_audio_transcription.completed" => {
                                partial_buf.clear();
                                if let Some(t) = val.get("transcript").and_then(Value::as_str)
                                    && !t.trim().is_empty()
                                {
                                    let _ = out_tx.send(RealtimeAsrEvent::Completed(t.trim().to_string()));
                                }
                            }
                            "error" => {
                                let msg = val
                                    .pointer("/error/message")
                                    .and_then(Value::as_str)
                                    .unwrap_or("unknown streaming ASR error");
                                let _ = out_tx.send(RealtimeAsrEvent::Error(msg.to_string()));
                            }
                            _ => {}
                        }
                    }
                }
            }
            if close_reason != "client_close" {
                let _ = out_tx.send(RealtimeAsrEvent::Closed(close_reason));
            }
        });

        Ok((Self { tx: in_tx }, out_rx))
    }

    /// Sends one 16 kHz mono PCM16 byte chunk to the streaming ASR session.
    pub fn send_pcm16(&self, pcm_bytes: Vec<u8>) -> Result<(), String> {
        self.tx
            .send(Some(pcm_bytes))
            .map_err(|_| "streaming ASR WebSocket closed".to_string())
    }

    /// Gracefully closes the streaming ASR session.
    pub fn close(&self) {
        let _ = self.tx.send(None);
    }
}
