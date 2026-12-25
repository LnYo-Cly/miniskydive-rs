//! Native Tauri v2 desktop companion app embedding `miniskydive_rs::runtime::SkyDiveRuntime`
//! in-process (zero IPC latency) with a frameless Floating Bar + on-demand click-through Overlay.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use miniskydive_rs::api::server::build_router;
use miniskydive_rs::audio::mic::MicStreamHandle;
use miniskydive_rs::config::{AppConfig, ConfigPatch};
use miniskydive_rs::esc_monitor::EscMonitorHandle;
use miniskydive_rs::runtime::SkyDiveRuntime;
use miniskydive_rs::types::EngineEvent;
use serde_json::{Value, json};
use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, PhysicalSize, State};

struct AppState {
    runtime: Arc<SkyDiveRuntime>,
    config_file: PathBuf,
    mic: Mutex<Option<MicStreamHandle>>,
    _esc: Mutex<Option<EscMonitorHandle>>,
}

fn user_config_path() -> PathBuf {
    if let Ok(appdata) = std::env::var("APPDATA")
        && !appdata.trim().is_empty()
    {
        return PathBuf::from(appdata)
            .join("MiniSkydive-rs")
            .join("config.toml");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home)
            .join(".config")
            .join("miniskydive-rs")
            .join("config.toml");
    }
    PathBuf::from("config.toml")
}

fn save_user_config(path: &PathBuf, cfg: &AppConfig) {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(raw) = toml::to_string_pretty(cfg) {
        let _ = fs::write(path, raw);
    }
}

#[tauri::command]
async fn get_config(state: State<'_, AppState>) -> Result<Value, String> {
    let cfg = state.runtime.cfg.read().await.clone();
    let mic_active = state.mic.lock().map(|g| g.is_some()).unwrap_or(false);
    Ok(json!({
        "config": cfg,
        "mic_active": mic_active,
        "has_token": cfg.llm.resolve_api_token().is_some(),
        "config_path": state.config_file.display().to_string(),
    }))
}

#[tauri::command]
async fn update_config(state: State<'_, AppState>, patch: ConfigPatch) -> Result<Value, String> {
    let mut cfg = state.runtime.cfg.write().await;
    cfg.apply_patch(patch)?;
    save_user_config(&state.config_file, &cfg);
    Ok(json!({
        "ok": true,
        "config": cfg.clone(),
        "has_token": cfg.llm.resolve_api_token().is_some(),
    }))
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

#[tauri::command]
async fn quit_app(app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    state.runtime.stop_current_task("app_quit").await;
    if let Ok(mut g) = state.mic.lock() {
        *g = None;
    }
    app.exit(0);
    Ok(())
}

fn fit_overlay_to_primary_monitor(app: &AppHandle) {
    let Some(overlay) = app.get_webview_window("overlay") else {
        return;
    };
    let _ = overlay.set_ignore_cursor_events(true);
    if let Ok(Some(mon)) = overlay.primary_monitor() {
        let pos = *mon.position();
        let size = *mon.size();
        let _ = overlay.set_position(PhysicalPosition::new(pos.x, pos.y));
        let _ = overlay.set_size(PhysicalSize::new(size.width, size.height));
    }
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "miniskydive_rs=info,info".into()),
        )
        .init();

    let cfg_path = user_config_path();
    let cfg = if cfg_path.exists() {
        AppConfig::load(Some(&cfg_path)).unwrap_or_default()
    } else {
        AppConfig::load(Some(&PathBuf::from("config.toml"))).unwrap_or_default()
    };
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
            config_file: cfg_path,
            mic: Mutex::new(None),
            _esc: Mutex::new(None),
        })
        .setup(move |app| {
            // Keep overlay hidden at startup so it never covers browser tabs or title bars.
            if let Some(overlay) = app.get_webview_window("overlay") {
                let _ = overlay.set_ignore_cursor_events(true);
                let _ = overlay.hide();
            }

            let app_handle = app.handle().clone();
            let rt_bg = Arc::clone(&rt_for_setup);
            let _bg = tauri::async_runtime::spawn(async move {
                rt_bg.spawn_screen_watcher();
                let esc = rt_bg.spawn_esc_guard();

                // Forward live EngineEvents to Floating Bar & show Overlay only when active.
                let mut rx = rt_bg.subscribe();
                let ah = app_handle.clone();
                tokio::spawn(async move {
                    while let Ok(ev) = rx.recv().await {
                        match &ev {
                            EngineEvent::Say { .. }
                            | EngineEvent::ActionEmit { .. }
                            | EngineEvent::InkDraw { .. } => {
                                fit_overlay_to_primary_monitor(&ah);
                                if let Some(ov) = ah.get_webview_window("overlay") {
                                    let _ = ov.show();
                                }
                            }
                            EngineEvent::TaskCompleted { .. }
                            | EngineEvent::TaskStopped { .. }
                            | EngineEvent::Error { .. } => {
                                let ah_hide = ah.clone();
                                tokio::spawn(async move {
                                    tokio::time::sleep(std::time::Duration::from_secs(4)).await;
                                    if let Some(ov) = ah_hide.get_webview_window("overlay") {
                                        let _ = ov.hide();
                                    }
                                });
                            }
                            _ => {}
                        }
                        let _ = ah.emit("skydive-event", &ev);
                    }
                });

                let router = build_router(Arc::clone(&rt_bg));
                if let Ok(listener) = tokio::net::TcpListener::bind(bind_addr).await {
                    tracing::info!(
                        "miniskydive-desktop API listening on http://{bind_addr}/console"
                    );
                    let _ = axum::serve(listener, router).await;
                }
                drop(esc);
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_config,
            update_config,
            send_instruction,
            stop_task,
            toggle_mic,
            quit_app
        ])
        .run(tauri::generate_context!())
        .unwrap_or_else(|err| {
            tracing::error!("error running MiniSkydive-rs desktop app: {err}");
        });
}
