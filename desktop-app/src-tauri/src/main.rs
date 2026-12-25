//! Native Tauri v2 desktop companion app embedding `miniskydive_rs::runtime::SkyDiveRuntime`
//! in-process (zero IPC latency) with a frameless Floating Bar + click-through HUD Overlay.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use miniskydive_rs::api::server::build_router;
use miniskydive_rs::audio::mic::MicStreamHandle;
use miniskydive_rs::config::{AppConfig, ConfigPatch};
use miniskydive_rs::esc_monitor::EscMonitorHandle;
use miniskydive_rs::runtime::SkyDiveRuntime;
use serde_json::{Value, json};
use tauri::{Emitter, Manager, State};

struct AppState {
    runtime: Arc<SkyDiveRuntime>,
    mic: Mutex<Option<MicStreamHandle>>,
    _esc: Mutex<Option<EscMonitorHandle>>,
}

#[tauri::command]
async fn get_config(state: State<'_, AppState>) -> Result<Value, String> {
    let cfg = state.runtime.cfg.read().await.clone();
    let mic_active = state.mic.lock().map(|g| g.is_some()).unwrap_or(false);
    Ok(json!({
        "config": cfg,
        "mic_active": mic_active,
        "has_token": cfg.llm.resolve_api_token().is_some(),
    }))
}

#[tauri::command]
async fn update_config(state: State<'_, AppState>, patch: ConfigPatch) -> Result<Value, String> {
    let mut cfg = state.runtime.cfg.write().await;
    cfg.apply_patch(patch)?;
    Ok(json!({ "ok": true, "config": cfg.clone() }))
}

#[tauri::command]
async fn send_instruction(state: State<'_, AppState>, text: String) -> Result<Value, String> {
    let trimmed = text.trim().to_string();
    if trimmed.is_empty() {
        return Err("instruction must not be empty".to_string());
    }
    let rt = Arc::clone(&state.runtime);
    tokio::spawn(async move {
        let _ = rt.run_instruction(&trimmed).await;
    });
    Ok(json!({ "ok": true }))
}

#[tauri::command]
async fn stop_task(state: State<'_, AppState>) -> Result<Value, String> {
    state.runtime.stop_current_task("ui_stop_button").await;
    Ok(json!({ "ok": true }))
}

#[tauri::command]
async fn toggle_mic(state: State<'_, AppState>) -> Result<Value, String> {
    let currently_on = state.mic.lock().map(|g| g.is_some()).unwrap_or(false);
    if currently_on {
        if let Ok(mut g) = state.mic.lock() {
            *g = None;
        }
        return Ok(json!({ "mic_active": false }));
    }
    let handle = state.runtime.spawn_mic_loop().await?;
    if let Ok(mut g) = state.mic.lock() {
        *g = Some(handle);
    }
    Ok(json!({ "mic_active": true }))
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "miniskydive_rs=info,info".into()),
        )
        .init();

    let cfg_path = PathBuf::from("config.toml");
    let cfg = AppConfig::load(Some(&cfg_path)).unwrap_or_default();
    let bind_addr: SocketAddr = format!("{}:{}", cfg.server.host, cfg.server.port)
        .parse()
        .unwrap_or_else(|_| SocketAddr::from(([127, 0, 0, 1], 8790)));

    let runtime = match SkyDiveRuntime::new(cfg) {
        Ok(rt) => rt,
        Err(err) => {
            tracing::error!("failed to initialize SkyDiveRuntime: {err}");
            return;
        }
    };

    let rt_for_setup = Arc::clone(&runtime);
    tauri::Builder::default()
        .manage(AppState {
            runtime: Arc::clone(&runtime),
            mic: Mutex::new(None),
            _esc: Mutex::new(None),
        })
        .setup(move |app| {
            // Make the fullscreen overlay click-through so mouse clicks reach underlying apps.
            if let Some(overlay) = app.get_webview_window("overlay") {
                let _ = overlay.set_ignore_cursor_events(true);
            }

            let app_handle = app.handle().clone();
            let rt_bg = Arc::clone(&rt_for_setup);
            let esc_handle = tauri::async_runtime::spawn(async move {
                rt_bg.spawn_screen_watcher();
                let esc = rt_bg.spawn_esc_guard();

                // Forward live EngineEvents to Floating Bar & Overlay webviews.
                let mut rx = rt_bg.subscribe();
                let ah = app_handle.clone();
                tokio::spawn(async move {
                    while let Ok(ev) = rx.recv().await {
                        let _ = ah.emit("skydive-event", &ev);
                    }
                });

                // Start loopback HTTP/WS server (`/console`, `/v1/session`, `/v1/config`).
                let router = build_router(Arc::clone(&rt_bg));
                if let Ok(listener) = tokio::net::TcpListener::bind(bind_addr).await {
                    tracing::info!(
                        "miniskydive-desktop API listening on http://{bind_addr}/console"
                    );
                    let _ = axum::serve(listener, router).await;
                }
                drop(esc);
            });
            let _ = esc_handle;
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_config,
            update_config,
            send_instruction,
            stop_task,
            toggle_mic
        ])
        .run(tauri::generate_context!())
        .unwrap_or_else(|err| {
            tracing::error!("error running MiniSkydive-rs desktop app: {err}");
        });
}
