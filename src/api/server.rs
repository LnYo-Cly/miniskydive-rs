//! Loopback HTTP + WebSocket server compatible with MiniSkydive Protocol v1 (`/v1/session`),
//! live event stream (`/v1/stream`), hot configuration (`/v1/config`), and REST controls.

use std::sync::Arc;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{Html, IntoResponse, Redirect, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::api::security::validate_local_request;
use crate::config::ConfigPatch;
use crate::runtime::SkyDiveRuntime;
use crate::types::{ScreenFrame, now_ms};

/// MiniSkydive Protocol v1 binary media header size (`>BdI` = 1 + 8 + 4 = 13 bytes).
pub const MEDIA_HEADER_LEN: usize = 13;

/// Parses a MiniSkydive binary media frame (`>BdI`: kind u8, ts f64 BE, seq u32 BE).
pub fn decode_media_frame(raw: &[u8]) -> Option<(u8, f64, u32, &[u8])> {
    if raw.len() < MEDIA_HEADER_LEN {
        return None;
    }
    let kind = raw[0];
    let ts = f64::from_be_bytes(raw[1..9].try_into().ok()?);
    let seq = u32::from_be_bytes(raw[9..13].try_into().ok()?);
    Some((kind, ts, seq, &raw[MEDIA_HEADER_LEN..]))
}

/// Builds the Axum router with all MiniSkydive-compatible HTTP & WebSocket endpoints.
pub fn build_router(runtime: Arc<SkyDiveRuntime>) -> Router {
    Router::new()
        .route("/", get(|| async { Redirect::temporary("/console") }))
        .route("/console", get(console_page))
        .route("/health", get(health))
        .route("/v1/config", get(get_config).post(update_config))
        .route("/v1/context", get(get_context))
        .route("/v1/context/clear", post(clear_context))
        .route("/v1/history", get(get_history))
        .route("/v1/input/frame", post(input_frame))
        .route("/v1/input/text", post(input_text))
        .route("/v1/input/audio", post(input_audio))
        .route("/v1/control/stop", post(control_stop))
        .route("/v1/stream", get(stream_ws))
        .route("/v1/session", get(skydive_session_ws))
        .with_state(runtime)
}

async fn check_security(headers: &HeaderMap, rt: &SkyDiveRuntime) -> Result<(), Response> {
    let cfg = rt.cfg.read().await;
    if let Err(msg) = validate_local_request(headers, &cfg.server) {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({ "ok": false, "error": msg })),
        )
            .into_response());
    }
    Ok(())
}

async fn console_page(headers: HeaderMap, State(rt): State<Arc<SkyDiveRuntime>>) -> Response {
    if let Err(resp) = check_security(&headers, &rt).await {
        return resp;
    }
    Html(crate::api::console::CONSOLE_HTML).into_response()
}

async fn health(headers: HeaderMap, State(rt): State<Arc<SkyDiveRuntime>>) -> Response {
    if let Err(resp) = check_security(&headers, &rt).await {
        return resp;
    }
    let cfg = rt.cfg.read().await;
    Json(json!({
        "ok": true,
        "engine": "miniskydive-rs",
        "dialect": cfg.llm.dialect,
        "model": cfg.llm.model,
        "dry_run": cfg.agent.dry_run,
    }))
    .into_response()
}

async fn get_config(headers: HeaderMap, State(rt): State<Arc<SkyDiveRuntime>>) -> Response {
    if let Err(resp) = check_security(&headers, &rt).await {
        return resp;
    }
    let cfg = rt.cfg.read().await.redacted();
    Json(json!({ "ok": true, "config": cfg })).into_response()
}

async fn update_config(
    headers: HeaderMap,
    State(rt): State<Arc<SkyDiveRuntime>>,
    Json(patch): Json<ConfigPatch>,
) -> Response {
    if let Err(resp) = check_security(&headers, &rt).await {
        return resp;
    }
    let mut cfg = rt.cfg.write().await;
    match cfg.apply_patch(patch) {
        Ok(()) => Json(json!({ "ok": true, "config": cfg.redacted() })).into_response(),
        Err(msg) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": msg })),
        )
            .into_response(),
    }
}

async fn get_context(headers: HeaderMap, State(rt): State<Arc<SkyDiveRuntime>>) -> Response {
    if let Err(resp) = check_security(&headers, &rt).await {
        return resp;
    }
    let stats = rt.context_stats().await;
    Json(json!({ "ok": true, "context": stats })).into_response()
}

async fn clear_context(headers: HeaderMap, State(rt): State<Arc<SkyDiveRuntime>>) -> Response {
    if let Err(resp) = check_security(&headers, &rt).await {
        return resp;
    }
    rt.clear_context().await;
    Json(json!({ "ok": true })).into_response()
}

#[derive(Debug, Deserialize)]
struct HistoryQuery {
    lines: Option<usize>,
}

async fn get_history(
    headers: HeaderMap,
    Query(q): Query<HistoryQuery>,
    State(rt): State<Arc<SkyDiveRuntime>>,
) -> Response {
    if let Err(resp) = check_security(&headers, &rt).await {
        return resp;
    }
    let text = rt.history_tail(q.lines.unwrap_or(100)).await;
    (StatusCode::OK, text).into_response()
}

#[derive(Debug, Deserialize)]
struct FrameInputBody {
    jpeg_b64: String,
    width: u32,
    height: u32,
    seq: Option<u64>,
}

async fn input_frame(
    headers: HeaderMap,
    State(rt): State<Arc<SkyDiveRuntime>>,
    Json(body): Json<FrameInputBody>,
) -> Response {
    if let Err(resp) = check_security(&headers, &rt).await {
        return resp;
    }
    let Ok(jpeg) = B64.decode(&body.jpeg_b64) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "invalid base64 in jpeg_b64" })),
        )
            .into_response();
    };
    let seq = body.seq.unwrap_or_else(now_ms);
    rt.ingest_frame(ScreenFrame {
        seq,
        width: body.width,
        height: body.height,
        image_width: body.width,
        image_height: body.height,
        jpeg,
        captured_at_ms: now_ms(),
        masked: true,
    })
    .await;
    Json(json!({ "ok": true, "seq": seq })).into_response()
}

#[derive(Debug, Deserialize)]
struct TextInputBody {
    text: String,
}

async fn input_text(
    headers: HeaderMap,
    State(rt): State<Arc<SkyDiveRuntime>>,
    Json(body): Json<TextInputBody>,
) -> Response {
    if let Err(resp) = check_security(&headers, &rt).await {
        return resp;
    }
    let text = body.text.trim().to_string();
    if text.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "text must not be empty" })),
        )
            .into_response();
    }
    let rt_bg = Arc::clone(&rt);
    tokio::spawn(async move {
        let _ = rt_bg.run_instruction(&text).await;
    });
    Json(json!({ "ok": true, "accepted": true })).into_response()
}

#[derive(Debug, Deserialize)]
struct AudioInputBody {
    pcm16_b64: String,
    sample_rate: Option<u32>,
}

async fn input_audio(
    headers: HeaderMap,
    State(rt): State<Arc<SkyDiveRuntime>>,
    Json(body): Json<AudioInputBody>,
) -> Response {
    if let Err(resp) = check_security(&headers, &rt).await {
        return resp;
    }
    let Ok(raw) = B64.decode(&body.pcm16_b64) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "invalid base64 in pcm16_b64" })),
        )
            .into_response();
    };
    let samples = crate::audio::pcm16_bytes_to_samples(&raw);
    let sr = body.sample_rate.unwrap_or(16_000);
    match rt.ingest_audio_utterance(&samples, sr).await {
        Ok(transcript) => Json(json!({ "ok": true, "transcript": transcript })).into_response(),
        Err(msg) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "ok": false, "error": msg })),
        )
            .into_response(),
    }
}

async fn control_stop(headers: HeaderMap, State(rt): State<Arc<SkyDiveRuntime>>) -> Response {
    if let Err(resp) = check_security(&headers, &rt).await {
        return resp;
    }
    rt.stop_current_task("api_control_stop").await;
    Json(json!({ "ok": true, "stopped": true })).into_response()
}

async fn stream_ws(
    headers: HeaderMap,
    ws: WebSocketUpgrade,
    State(rt): State<Arc<SkyDiveRuntime>>,
) -> Response {
    if let Err(resp) = check_security(&headers, &rt).await {
        return resp;
    }
    ws.on_upgrade(move |socket| handle_event_stream(socket, rt))
}

async fn handle_event_stream(mut socket: WebSocket, rt: Arc<SkyDiveRuntime>) {
    let mut rx = rt.subscribe();
    while let Ok(ev) = rx.recv().await {
        if let Ok(payload) = serde_json::to_string(&ev)
            && socket.send(Message::Text(payload.into())).await.is_err()
        {
            break;
        }
    }
}

async fn skydive_session_ws(
    headers: HeaderMap,
    ws: WebSocketUpgrade,
    State(rt): State<Arc<SkyDiveRuntime>>,
) -> Response {
    if let Err(resp) = check_security(&headers, &rt).await {
        return resp;
    }
    ws.on_upgrade(move |socket| handle_skydive_session(socket, rt))
}

/// MiniSkydive Protocol v1 WebSocket handler (`/v1/session`) compatible with MiniSkydive.app
/// and custom thin native/Tauri clients.
async fn handle_skydive_session(socket: WebSocket, rt: Arc<SkyDiveRuntime>) {
    let session_id = format!("s_{}", &Uuid::new_v4().simple().to_string()[..12]);
    let (mut ws_tx, mut ws_rx) = socket.split();
    let mut ev_rx = rt.subscribe();
    let mut last_frame_size = (1920u32, 1080u32);
    let vad_cfg = rt.cfg.read().await.vad.clone();
    let target_rate = vad_cfg.sample_rate;
    let mut vad = crate::audio::vad::StreamingVad::new(vad_cfg);

    let forward_task = tokio::spawn(async move {
        while let Ok(ev) = ev_rx.recv().await {
            if let Ok(payload) = serde_json::to_string(&ev)
                && ws_tx.send(Message::Text(payload.into())).await.is_err()
            {
                break;
            }
        }
    });

    while let Some(Ok(msg)) = ws_rx.next().await {
        match msg {
            Message::Binary(bin) => {
                // Binary media header `>BdI`: kind=1 -> JPEG screen frame, kind=2 -> 24kHz PCM16 audio
                if let Some((kind, _ts, seq, payload)) = decode_media_frame(&bin) {
                    if kind == 1 {
                        rt.ingest_frame(ScreenFrame {
                            seq: u64::from(seq),
                            width: last_frame_size.0,
                            height: last_frame_size.1,
                            image_width: last_frame_size.0,
                            image_height: last_frame_size.1,
                            jpeg: payload.to_vec(),
                            captured_at_ms: now_ms(),
                            masked: true,
                        })
                        .await;
                    } else if kind == 2 {
                        let pcm_24k = crate::audio::pcm16_bytes_to_samples(payload);
                        let pcm_target =
                            crate::audio::resample_pcm16(&pcm_24k, 24_000, target_rate);
                        for ev in vad.push_samples(&pcm_target) {
                            match ev {
                                crate::audio::vad::VadEvent::SpeechStart => {
                                    rt.stop_current_task("session_voice_barge_in").await;
                                }
                                crate::audio::vad::VadEvent::SpeechEnd(utterance) => {
                                    let rt_bg = Arc::clone(&rt);
                                    tokio::spawn(async move {
                                        let _ = rt_bg
                                            .ingest_audio_utterance(&utterance, target_rate)
                                            .await;
                                    });
                                }
                                crate::audio::vad::VadEvent::Partial(_) => {}
                            }
                        }
                    }
                }
            }
            Message::Text(raw) => {
                let Ok(val) = serde_json::from_str::<Value>(&raw) else {
                    continue;
                };
                let etype = val.get("type").and_then(Value::as_str).unwrap_or("");
                match etype {
                    "session.create" => {
                        let _ = rt.events.send(crate::types::EngineEvent::Say {
                            text: format!("MiniSkydive-rs session {session_id} ready"),
                        });
                    }
                    "media.frame.meta" => {
                        let w = val.get("width").and_then(Value::as_u64).unwrap_or(1920) as u32;
                        let h = val.get("height").and_then(Value::as_u64).unwrap_or(1080) as u32;
                        last_frame_size = (w.max(1), h.max(1));
                    }
                    "input.text.append" => {
                        if let Some(text) = val.get("text").and_then(Value::as_str) {
                            let text = text.trim().to_string();
                            if !text.is_empty() {
                                let rt_bg = Arc::clone(&rt);
                                tokio::spawn(async move {
                                    let _ = rt_bg.run_instruction(&text).await;
                                });
                            }
                        }
                    }
                    "input.audio.end" => {
                        if let Some(crate::audio::vad::VadEvent::SpeechEnd(utterance)) = vad.flush()
                        {
                            let rt_bg = Arc::clone(&rt);
                            tokio::spawn(async move {
                                let _ = rt_bg.ingest_audio_utterance(&utterance, target_rate).await;
                            });
                        }
                    }
                    "live.stop" => {
                        rt.stop_current_task("session_live_stop").await;
                    }
                    _ => {}
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }

    forward_task.abort();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_miniskydive_binary_media_header() {
        let mut raw = Vec::new();
        raw.push(1u8); // JPEG video frame kind
        raw.extend_from_slice(&1700000000.5f64.to_be_bytes());
        raw.extend_from_slice(&42u32.to_be_bytes());
        raw.extend_from_slice(&[0xff, 0xd8, 0xff, 0xd9]);

        let (kind, ts, seq, payload) = decode_media_frame(&raw).expect("valid header");
        assert_eq!(kind, 1);
        assert!((ts - 1700000000.5).abs() < 1e-6);
        assert_eq!(seq, 42);
        assert_eq!(payload, &[0xff, 0xd8, 0xff, 0xd9]);
        assert!(decode_media_frame(&[1, 2, 3]).is_none());
    }
}
