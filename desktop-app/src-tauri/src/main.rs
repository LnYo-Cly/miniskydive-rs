//! Native Tauri v2 desktop companion app embedding `miniskydive_rs::runtime::SkyDiveRuntime`
//! in-process (zero IPC latency) with:
//! - Frameless Floating Bar (hideable to native System Tray)
//! - Configurable global wake shortcut (default `Ctrl+Shift+Space` / `Cmd+Shift+Space`)
//! - Persistent user config & protocol presets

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
use serde_json::{Value, json};
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};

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

fn stop_mic_in_state(app: &AppHandle) {
    let state = app.state::<AppState>();
    if let Ok(mut g) = state.mic.lock() {
        *g = None;
    }
    let _ = app.emit("skydive-mic-state", false);
}

fn start_mic_if_auto(app: &AppHandle) {
    let ah = app.clone();
    tauri::async_runtime::spawn(async move {
        let state = ah.state::<AppState>();
        let auto_mic = state.runtime.cfg.read().await.agent.wake_auto_mic;
        if !auto_mic {
            return;
        }
        let already_on = state.mic.lock().map(|g| g.is_some()).unwrap_or(false);
        if already_on {
            let _ = ah.emit("skydive-mic-state", true);
            return;
        }
        match state.runtime.spawn_mic_loop().await {
            Ok(handle) => {
                if let Ok(mut g) = state.mic.lock() {
                    *g = Some(handle);
                }
                let _ = ah.emit("skydive-mic-state", true);
            }
            Err(err) => {
                tracing::warn!("auto-mic on wake unavailable: {err}");
            }
        }
    });
}

fn toggle_floating_bar(app: &AppHandle) {
    let Some(win) = app.get_webview_window("main") else {
        return;
    };
    let visible = win.is_visible().unwrap_or(false);
    if visible {
        let _ = win.hide();
        stop_mic_in_state(app);
    } else {
        let _ = win.show();
        let _ = win.unminimize();
        let _ = win.set_focus();
        let _ = app.emit("skydive-wake", true);
        start_mic_if_auto(app);
    }
}

fn register_wake_shortcut(app: &AppHandle, shortcut: &str) -> Result<(), String> {
    let normalized = shortcut.trim();
    if normalized.is_empty() {
        return Err("wake shortcut must not be empty".to_string());
    }
    let gs = app.global_shortcut();
    let _ = gs.unregister_all();
    gs.on_shortcut(normalized, move |app_handle, _shortcut, event| {
        if event.state == ShortcutState::Pressed {
            toggle_floating_bar(app_handle);
        }
    })
    .map_err(|e| format!("failed to register global shortcut `{normalized}`: {e}"))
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
async fn update_config(
    app: AppHandle,
    state: State<'_, AppState>,
    patch: ConfigPatch,
) -> Result<Value, String> {
    let prev_shortcut = state.runtime.cfg.read().await.agent.wake_shortcut.clone();
    let next_shortcut = patch.wake_shortcut.clone();

    if let Some(ref sc) = next_shortcut
        && !sc.trim().is_empty()
        && sc.trim() != prev_shortcut
    {
        register_wake_shortcut(&app, sc.trim())?;
    }

    let mut cfg = state.runtime.cfg.write().await;
    cfg.apply_patch(patch)?;
    save_user_config(&state.config_file, &cfg);
    let out = json!({
        "ok": true,
        "config": cfg.clone(),
        "has_token": cfg.llm.resolve_api_token().is_some(),
    });
    drop(cfg);

    // If the microphone is currently listening, restart it so the new dialect/model/token
    // takes effect immediately instead of continuing with the previous session.
    let was_listening = state.mic.lock().map(|g| g.is_some()).unwrap_or(false);
    if was_listening {
        if let Ok(mut g) = state.mic.lock() {
            *g = None;
        }
        match state.runtime.spawn_mic_loop().await {
            Ok(handle) => {
                if let Ok(mut g) = state.mic.lock() {
                    *g = Some(handle);
                }
                let _ = app.emit("skydive-mic-state", true);
            }
            Err(err) => {
                let _ = app.emit("skydive-mic-state", false);
                tracing::warn!("failed to restart mic after config update: {err}");
            }
        }
    }
    Ok(out)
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
async fn toggle_mic(app: AppHandle, state: State<'_, AppState>) -> Result<Value, String> {
    let currently_on = state.mic.lock().map(|g| g.is_some()).unwrap_or(false);
    if currently_on {
        if let Ok(mut g) = state.mic.lock() {
            *g = None;
        }
        let _ = app.emit("skydive-mic-state", false);
        return Ok(json!({ "mic_active": false }));
    }
    let handle = state.runtime.spawn_mic_loop().await?;
    if let Ok(mut g) = state.mic.lock() {
        *g = Some(handle);
    }
    let _ = app.emit("skydive-mic-state", true);
    Ok(json!({ "mic_active": true }))
}

#[tauri::command]
async fn hide_bar(app: AppHandle) -> Result<(), String> {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.hide();
    }
    stop_mic_in_state(&app);
    Ok(())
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

fn setup_tray(app: &AppHandle, shortcut: &str) -> tauri::Result<()> {
    let toggle_label = format!("Show / Hide Floating Bar ({shortcut})");
    let item_toggle = MenuItem::with_id(app, "toggle", &toggle_label, true, None::<&str>)?;
    let item_stop = MenuItem::with_id(app, "stop", "Stop Current Task (Esc)", true, None::<&str>)?;
    let sep = PredefinedMenuItem::separator(app)?;
    let item_quit = MenuItem::with_id(app, "quit", "Quit MiniSkydive-rs", true, None::<&str>)?;

    let menu = Menu::with_items(app, &[&item_toggle, &item_stop, &sep, &item_quit])?;

    let mut builder = TrayIconBuilder::new()
        .menu(&menu)
        .tooltip(format!("MiniSkydive-rs ({shortcut})"))
        .show_menu_on_left_click(false)
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                toggle_floating_bar(tray.app_handle());
            }
        })
        .on_menu_event(|app, event| match event.id().as_ref() {
            "toggle" => toggle_floating_bar(app),
            "stop" => {
                let state = app.state::<AppState>();
                let rt = Arc::clone(&state.runtime);
                tauri::async_runtime::spawn(async move {
                    rt.stop_current_task("tray_stop").await;
                });
            }
            "quit" => {
                let state = app.state::<AppState>();
                let rt = Arc::clone(&state.runtime);
                tauri::async_runtime::spawn(async move {
                    rt.stop_current_task("tray_quit").await;
                });
                app.exit(0);
            }
            _ => {}
        });

    if let Some(icon) = app.default_window_icon().cloned() {
        builder = builder.icon(icon);
    }
    let _ = builder.build(app)?;
    Ok(())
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
    let wake_shortcut = cfg.agent.wake_shortcut.clone();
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
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .manage(AppState {
            runtime: Arc::clone(&runtime),
            config_file: cfg_path,
            mic: Mutex::new(None),
            _esc: Mutex::new(None),
        })
        .setup(move |app| {
            let app_handle = app.handle().clone();
            if let Err(err) = setup_tray(&app_handle, &wake_shortcut) {
                tracing::warn!("failed to create system tray icon: {err}");
            }
            if let Err(err) = register_wake_shortcut(&app_handle, &wake_shortcut) {
                tracing::warn!("failed to bind default wake shortcut: {err}");
            }

            let rt_bg = Arc::clone(&rt_for_setup);
            let _bg = tauri::async_runtime::spawn(async move {
                rt_bg.spawn_screen_watcher();
                let esc = rt_bg.spawn_esc_guard();

                let mut rx = rt_bg.subscribe();
                let ah = app_handle.clone();
                tokio::spawn(async move {
                    while let Ok(ev) = rx.recv().await {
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
            hide_bar,
            quit_app
        ])
        .run(tauri::generate_context!())
        .unwrap_or_else(|err| {
            tracing::error!("error running MiniSkydive-rs desktop app: {err}");
        });
}
