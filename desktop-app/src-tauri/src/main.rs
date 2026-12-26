//! Native Tauri v2 desktop companion app embedding `miniskydive_rs::runtime::SkyDiveRuntime`
//! in-process (zero IPC latency) with:
//! - Frameless Floating Bar (hideable to native System Tray)
//! - Configurable global wake shortcut (default `Ctrl+Shift+Space` / `Cmd+Shift+Space`)
//! - Persistent user config & protocol presets

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use miniskydive_rs::api::server::build_router;
use miniskydive_rs::audio::mic::MicStreamHandle;
use miniskydive_rs::config::{AppConfig, ConfigPatch};
use miniskydive_rs::esc_monitor::EscMonitorHandle;
use miniskydive_rs::runtime::SkyDiveRuntime;
use miniskydive_rs::types::EngineEvent;
use serde_json::{Value, json};
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{
    AppHandle, Emitter, Manager, PhysicalPosition, PhysicalSize, Position, Size, State,
};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};

struct AppState {
    runtime: Arc<SkyDiveRuntime>,
    config_file: PathBuf,
    mic: Mutex<Option<MicStreamHandle>>,
    _esc: Mutex<Option<EscMonitorHandle>>,
}

fn user_data_dir() -> PathBuf {
    if let Ok(appdata) = std::env::var("APPDATA")
        && !appdata.trim().is_empty()
    {
        return PathBuf::from(appdata).join("MiniSkydive-rs");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home).join(".config").join("miniskydive-rs");
    }
    PathBuf::from(".")
}

fn user_config_path() -> PathBuf {
    user_data_dir().join("config.toml")
}

#[derive(Clone)]
struct FileLogWriter {
    file: Arc<Mutex<fs::File>>,
}

impl Write for FileLogWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if let Ok(mut f) = self.file.lock() {
            let _ = f.write_all(buf);
            let _ = f.flush();
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if let Ok(mut f) = self.file.lock() {
            let _ = f.flush();
        }
        Ok(())
    }
}

fn init_logging(data_dir: &Path) {
    let _ = fs::create_dir_all(data_dir);
    let log_path = data_dir.join("skydive.log");
    // Truncate on startup if the log grew past 2 MB so it stays fast and readable.
    if let Ok(meta) = fs::metadata(&log_path)
        && meta.len() > 2 * 1024 * 1024
    {
        let _ = fs::write(&log_path, b"");
    }
    let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| "miniskydive_rs=info,miniskydive_desktop=info,info".into());
    if let Ok(file) = OpenOptions::new().create(true).append(true).open(&log_path) {
        let shared = Arc::new(Mutex::new(file));
        let _ = tracing_subscriber::fmt()
            .with_env_filter(env_filter)
            .with_ansi(false)
            .with_writer(move || FileLogWriter {
                file: Arc::clone(&shared),
            })
            .try_init();
    } else {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(env_filter)
            .try_init();
    }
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
        "config": cfg.redacted(),
        "mic_active": mic_active,
        "has_token": cfg.llm.resolve_api_token().is_some(),
        "token_hint": cfg.llm.masked_token_hint(),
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
    state.runtime.executor.set_mask_inputs(cfg.agent.mask_inputs);
    save_user_config(&state.config_file, &cfg);
    let out = json!({
        "ok": true,
        "config": cfg.redacted(),
        "has_token": cfg.llm.resolve_api_token().is_some(),
        "token_hint": cfg.llm.masked_token_hint(),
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
async fn resize_bar(app: AppHandle, height: u32) -> Result<(), String> {
    let Some(win) = app.get_webview_window("main") else {
        return Ok(());
    };
    let clamped_h = height.clamp(48, 460);
    let scale = win.scale_factor().unwrap_or(1.0).max(1.0);
    let prev_pos = win.outer_position().ok();
    let prev_size = win.outer_size().ok();
    let new_phys_h = (f64::from(clamped_h) * scale).round() as i32;
    let _ = win.set_size(tauri::Size::Logical(tauri::LogicalSize::new(
        580.0,
        f64::from(clamped_h),
    )));
    // Keep the bottom edge anchored above the taskbar so opening the HUD/drawer expands upward!
    if let (Some(pos), Some(size)) = (prev_pos, prev_size) {
        let old_bottom = pos.y + size.height as i32;
        let new_y = (old_bottom - new_phys_h).max(12);
        let _ = win.set_position(Position::Physical(PhysicalPosition::new(pos.x, new_y)));
    }
    Ok(())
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
async fn hide_callout(app: AppHandle) -> Result<(), String> {
    if let Some(win) = app.get_webview_window("callout") {
        let _ = win.hide();
    }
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
    let data_dir = user_data_dir();
    init_logging(&data_dir);

    let cfg_path = user_config_path();
    let mut cfg = if cfg_path.exists() {
        AppConfig::load(Some(&cfg_path)).unwrap_or_default()
    } else {
        AppConfig::load(Some(&PathBuf::from("config.toml"))).unwrap_or_default()
    };
    if cfg.context.runs_dir.trim().is_empty() || cfg.context.runs_dir.trim() == "runs" {
        cfg.context.runs_dir = data_dir.join("runs").to_string_lossy().into_owned();
    }
    tracing::info!(
        config_path = %cfg_path.display(),
        runs_dir = %cfg.context.runs_dir,
        dialect = ?cfg.llm.dialect,
        model = %cfg.llm.model,
        "MiniSkydive-rs desktop starting"
    );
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
            if let Some(main_win) = app.get_webview_window("main") {
                // Exclude Floating Bar from OS screen capture (Windows WDA_EXCLUDEFROMCAPTURE /
                // macOS NSWindowSharingNone) so the VLM always sees the unobstructed apps beneath.
                let _ = main_win.set_content_protected(true);
                // Dock Floating Bar at bottom-center right above the taskbar (like MiG-NJU/MiniSkydive),
                // keeping browser tabs, address bars, and app toolbars completely clear.
                if let Ok(Some(mon)) = main_win.primary_monitor() {
                    let mon_size = mon.size();
                    let mon_pos = mon.position();
                    let scale = mon.scale_factor().max(1.0);
                    let bar_w = (580.0 * scale).round() as i32;
                    let bar_h = (58.0 * scale).round() as i32;
                    let margin_bottom = (64.0 * scale).round() as i32;
                    let x = mon_pos.x + ((mon_size.width as i32) - bar_w) / 2;
                    let y = mon_pos.y + (mon_size.height as i32) - bar_h - margin_bottom;
                    let _ = main_win.set_position(Position::Physical(PhysicalPosition::new(
                        x.max(0),
                        y.max(0),
                    )));
                }
            }
            if let Some(ink_win) = app.get_webview_window("ink") {
                let _ = ink_win.set_content_protected(true);
                let _ = ink_win.set_ignore_cursor_events(true);
                let _ = ink_win.hide();
            }
            if let Some(callout_win) = app.get_webview_window("callout") {
                let _ = callout_win.set_content_protected(true);
                let _ = callout_win.hide();
            }
            if let Some(hl_win) = app.get_webview_window("highlight") {
                let _ = hl_win.set_content_protected(true);
                let _ = hl_win.set_ignore_cursor_events(true);
                let _ = hl_win.hide();
            }
            if let Some(canvas_win) = app.get_webview_window("canvas") {
                let _ = canvas_win.set_content_protected(true);
                let _ = canvas_win.set_ignore_cursor_events(true);
                if let Ok(Some(mon)) = canvas_win.primary_monitor() {
                    let pos = mon.position();
                    let sz = mon.size();
                    // 1px shy of full height prevents Windows DWM maximize/fullscreen titlebar heuristics.
                    let _ = canvas_win.set_position(Position::Physical(PhysicalPosition::new(
                        pos.x, pos.y,
                    )));
                    let _ = canvas_win.set_size(Size::Physical(PhysicalSize::new(
                        sz.width.max(320),
                        sz.height.saturating_sub(1).max(240),
                    )));
                }
                let _ = canvas_win.hide();
            }
            if let Some(cur_win) = app.get_webview_window("cursor") {
                let _ = cur_win.set_content_protected(true);
                let _ = cur_win.set_ignore_cursor_events(true);
                let _ = cur_win.hide();
            }
            // Register synchronous pointer guard: whenever a mouse click/drag overlaps the
            // Floating Bar or Callout card (+40px safety margin), flip it click-through
            // (`WS_EX_TRANSPARENT`) before the mouse event fires and restore right after,
            // guaranteeing our agent NEVER accidentally clicks its own UI!
            {
                let ah_guard = app_handle.clone();
                let bar_passthrough = Arc::new(std::sync::atomic::AtomicBool::new(false));
                let callout_passthrough = Arc::new(std::sync::atomic::AtomicBool::new(false));
                rt_for_setup.executor.set_pointer_guard(Arc::new(move |rect| {
                    let guard_one =
                        |label: &str, flag: &std::sync::atomic::AtomicBool| -> bool {
                            let Some(win) = ah_guard.get_webview_window(label) else {
                                return false;
                            };
                            match rect {
                                Some((min_x, min_y, max_x, max_y)) => {
                                    if !win.is_visible().unwrap_or(false) {
                                        return false;
                                    }
                                    if let (Ok(pos), Ok(size)) =
                                        (win.outer_position(), win.outer_size())
                                    {
                                        let pad = 40i32;
                                        let bx1 = pos.x - pad;
                                        let by1 = pos.y - pad;
                                        let bx2 = pos.x + size.width as i32 + pad;
                                        let by2 = pos.y + size.height as i32 + pad;
                                        let overlaps = max_x >= bx1
                                            && min_x <= bx2
                                            && max_y >= by1
                                            && min_y <= by2;
                                        if overlaps {
                                            let _ = win.set_ignore_cursor_events(true);
                                            flag.store(true, std::sync::atomic::Ordering::Release);
                                            return true;
                                        }
                                    }
                                    false
                                }
                                None => {
                                    if flag.swap(false, std::sync::atomic::Ordering::AcqRel) {
                                        let _ = win.set_ignore_cursor_events(false);
                                    }
                                    false
                                }
                            }
                        };
                    let hit_bar = guard_one("main", &bar_passthrough);
                    let hit_callout = guard_one("callout", &callout_passthrough);
                    if hit_bar || hit_callout {
                        std::thread::sleep(std::time::Duration::from_millis(25));
                    }
                }));
            }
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
                let ink_seq = Arc::new(AtomicU64::new(0));
                let callout_seq = Arc::new(AtomicU64::new(0));
                let highlight_seq = Arc::new(AtomicU64::new(0));
                let canvas_seq = Arc::new(AtomicU64::new(0));
                let cursor_seq = Arc::new(AtomicU64::new(0));
                tokio::spawn(async move {
                    while let Ok(ev) = rx.recv().await {
                        if let EngineEvent::InkDraw {
                            ref kind,
                            ref payload,
                        } = ev
                        {
                            match kind.as_str() {
                                "clear" => {
                                    let _ = ah.emit("skydive-canvas-clear", true);
                                    for lbl in ["ink", "callout", "highlight", "canvas", "cursor"] {
                                        if let Some(w) = ah.get_webview_window(lbl) {
                                            let _ = w.hide();
                                        }
                                    }
                                }
                                "cursor" => {
                                    if let Some(cw) = ah.get_webview_window("cursor")
                                        && let (Some(x), Some(y)) = (
                                            payload.get("x").and_then(Value::as_i64),
                                            payload.get("y").and_then(Value::as_i64),
                                        )
                                    {
                                        let px = (x as i32).saturating_sub(4).max(0);
                                        let py = (y as i32).saturating_sub(3).max(0);
                                        let _ = cw.set_ignore_cursor_events(true);
                                        let _ = cw.set_position(Position::Physical(
                                            PhysicalPosition::new(px, py),
                                        ));
                                        let _ = cw.show();
                                        let label = payload
                                            .get("label")
                                            .and_then(Value::as_str)
                                            .unwrap_or("");
                                        let _ = ah.emit(
                                            "skydive-cursor",
                                            json!({ "label": label }),
                                        );
                                        let my_seq =
                                            cursor_seq.fetch_add(1, Ordering::AcqRel) + 1;
                                        let ah_hide = ah.clone();
                                        let seq_hide = Arc::clone(&cursor_seq);
                                        tokio::spawn(async move {
                                            tokio::time::sleep(std::time::Duration::from_millis(
                                                1400,
                                            ))
                                            .await;
                                            if seq_hide.load(Ordering::Acquire) == my_seq
                                                && let Some(w) =
                                                    ah_hide.get_webview_window("cursor")
                                            {
                                                let _ = w.hide();
                                            }
                                        });
                                    }
                                }
                                "pen" | "marker" | "circle" | "ellipse" => {
                                    if let Some(cv) = ah.get_webview_window("canvas") {
                                        let ttl_ms = payload
                                            .get("ttl_ms")
                                            .and_then(Value::as_u64)
                                            .unwrap_or(5500)
                                            .clamp(1000, 30_000);
                                        let mut out = payload.clone();
                                        if let Some(obj) = out.as_object_mut() {
                                            obj.insert("kind".to_string(), json!(kind));
                                        }
                                        let _ = cv.set_ignore_cursor_events(true);
                                        let _ = cv.show();
                                        let _ = ah.emit("skydive-canvas", out);
                                        let my_seq =
                                            canvas_seq.fetch_add(1, Ordering::AcqRel) + 1;
                                        let ah_hide = ah.clone();
                                        let seq_hide = Arc::clone(&canvas_seq);
                                        tokio::spawn(async move {
                                            tokio::time::sleep(std::time::Duration::from_millis(
                                                ttl_ms + 350,
                                            ))
                                            .await;
                                            if seq_hide.load(Ordering::Acquire) == my_seq
                                                && let Some(w) =
                                                    ah_hide.get_webview_window("canvas")
                                            {
                                                let _ = w.hide();
                                            }
                                        });
                                    }
                                }
                                "callout" => {
                                    if let Some(cw) = ah.get_webview_window("callout")
                                        && let Some(text) =
                                            payload.get("text").and_then(Value::as_str)
                                        && !text.trim().is_empty()
                                    {
                                        let title = payload
                                            .get("title")
                                            .and_then(Value::as_str)
                                            .unwrap_or("MiniSkydive");
                                        let duration_ms = payload
                                            .get("duration_ms")
                                            .and_then(Value::as_u64)
                                            .unwrap_or(11_000)
                                            .clamp(3_000, 30_000);
                                        let scale = cw.scale_factor().unwrap_or(1.0).max(1.0);
                                        let chars = text.chars().count();
                                        let lines = ((chars / 20) + text.lines().count()).clamp(2, 9);
                                        let logical_w = 340.0_f64;
                                        let logical_h = (74.0 + (lines as f64) * 20.0).clamp(112.0, 240.0);
                                        let phys_w = (logical_w * scale).round() as i32;
                                        let phys_h = (logical_h * scale).round() as i32;
                                        let (mon_x, mon_y, mon_w, mon_h) = cw
                                            .primary_monitor()
                                            .ok()
                                            .flatten()
                                            .map(|m| {
                                                let p = m.position();
                                                let s = m.size();
                                                (p.x, p.y, s.width as i32, s.height as i32)
                                            })
                                            .unwrap_or((0, 0, 1920, 1080));
                                        let ax = payload
                                            .get("x")
                                            .and_then(Value::as_i64)
                                            .map(|v| v as i32)
                                            .unwrap_or(mon_x + mon_w - phys_w - 36);
                                        let ay = payload
                                            .get("y")
                                            .and_then(Value::as_i64)
                                            .map(|v| v as i32)
                                            .unwrap_or(mon_y + mon_h - phys_h - 120);
                                        let mut px = ax + (18.0 * scale).round() as i32;
                                        let mut py = ay + (18.0 * scale).round() as i32;
                                        if px + phys_w > mon_x + mon_w - 16 {
                                            px = (ax - phys_w - (18.0 * scale).round() as i32)
                                                .max(mon_x + 16);
                                        }
                                        if py + phys_h > mon_y + mon_h - 86 {
                                            py = (ay - phys_h - (18.0 * scale).round() as i32)
                                                .max(mon_y + 16);
                                        }
                                        let _ = cw.set_size(Size::Logical(
                                            tauri::LogicalSize::new(logical_w, logical_h),
                                        ));
                                        let _ = cw.set_position(Position::Physical(
                                            PhysicalPosition::new(px, py),
                                        ));
                                        let _ = cw.set_ignore_cursor_events(false);
                                        let _ = cw.show();
                                        let _ = ah.emit(
                                            "skydive-callout",
                                            json!({ "title": title, "text": text }),
                                        );
                                        let my_seq =
                                            callout_seq.fetch_add(1, Ordering::AcqRel) + 1;
                                        let ah_hide = ah.clone();
                                        let seq_hide = Arc::clone(&callout_seq);
                                        tokio::spawn(async move {
                                            tokio::time::sleep(std::time::Duration::from_millis(
                                                duration_ms,
                                            ))
                                            .await;
                                            if seq_hide.load(Ordering::Acquire) == my_seq
                                                && let Some(w) =
                                                    ah_hide.get_webview_window("callout")
                                            {
                                                let _ = w.hide();
                                            }
                                        });
                                    }
                                }
                                "highlight" => {
                                    if let Some(hw) = ah.get_webview_window("highlight")
                                        && let (Some(x1), Some(y1), Some(x2), Some(y2)) = (
                                            payload.get("x1").and_then(Value::as_i64),
                                            payload.get("y1").and_then(Value::as_i64),
                                            payload.get("x2").and_then(Value::as_i64),
                                            payload.get("y2").and_then(Value::as_i64),
                                        )
                                    {
                                        let scale = hw.scale_factor().unwrap_or(1.0).max(1.0);
                                        let pad_x = (12.0 * scale).round() as i32;
                                        let pad_top = (32.0 * scale).round() as i32;
                                        let pad_bot = (12.0 * scale).round() as i32;
                                        let (mon_x, mon_y, mon_w, mon_h) = hw
                                            .primary_monitor()
                                            .ok()
                                            .flatten()
                                            .map(|m| {
                                                let p = m.position();
                                                let s = m.size();
                                                (p.x, p.y, s.width as i32, s.height as i32)
                                            })
                                            .unwrap_or((0, 0, 1920, 1080));
                                        let left = ((x1 as i32).min(x2 as i32) - pad_x)
                                            .max(mon_x + 4);
                                        let top = ((y1 as i32).min(y2 as i32) - pad_top)
                                            .max(mon_y + 4);
                                        let box_w = (((x2 - x1).abs() as i32) + pad_x * 2)
                                            .clamp(80, (mon_w - 32).max(120));
                                        let box_h = (((y2 - y1).abs() as i32) + pad_top + pad_bot)
                                            .clamp(72, (mon_h - 64).max(120));
                                        let _ = hw.set_ignore_cursor_events(true);
                                        let _ = hw.set_size(Size::Physical(PhysicalSize::new(
                                            box_w as u32,
                                            box_h as u32,
                                        )));
                                        let _ = hw.set_position(Position::Physical(
                                            PhysicalPosition::new(left, top),
                                        ));
                                        let _ = hw.show();
                                        let label = payload
                                            .get("label")
                                            .and_then(Value::as_str)
                                            .unwrap_or("");
                                        let color = payload
                                            .get("color")
                                            .and_then(Value::as_str)
                                            .unwrap_or("#38bdf8");
                                        let _ = ah.emit(
                                            "skydive-highlight",
                                            json!({ "label": label, "color": color }),
                                        );
                                        let my_seq =
                                            highlight_seq.fetch_add(1, Ordering::AcqRel) + 1;
                                        let ah_hide = ah.clone();
                                        let seq_hide = Arc::clone(&highlight_seq);
                                        tokio::spawn(async move {
                                            tokio::time::sleep(std::time::Duration::from_millis(
                                                4500,
                                            ))
                                            .await;
                                            if seq_hide.load(Ordering::Acquire) == my_seq
                                                && let Some(w) =
                                                    ah_hide.get_webview_window("highlight")
                                            {
                                                let _ = w.hide();
                                            }
                                        });
                                    }
                                }
                                _ => {
                                    if let Some(ink_win) = ah.get_webview_window("ink")
                                        && let (Some(x), Some(y)) = (
                                            payload.get("x").and_then(Value::as_i64),
                                            payload.get("y").and_then(Value::as_i64),
                                        )
                                    {
                                        let px = (x as i32).saturating_sub(80).max(0);
                                        let py = (y as i32).saturating_sub(80).max(0);
                                        let _ = ink_win.set_ignore_cursor_events(true);
                                        let _ = ink_win.set_position(Position::Physical(
                                            PhysicalPosition::new(px, py),
                                        ));
                                        let _ = ink_win.show();
                                        let label = payload
                                            .get("label")
                                            .and_then(Value::as_str)
                                            .unwrap_or(kind.as_str());
                                        let _ = ah.emit(
                                            "skydive-ink",
                                            json!({ "kind": kind, "label": label }),
                                        );
                                        let my_seq = ink_seq.fetch_add(1, Ordering::AcqRel) + 1;
                                        let ah_hide = ah.clone();
                                        let seq_hide = Arc::clone(&ink_seq);
                                        tokio::spawn(async move {
                                            tokio::time::sleep(std::time::Duration::from_millis(
                                                880,
                                            ))
                                            .await;
                                            if seq_hide.load(Ordering::Acquire) == my_seq
                                                && let Some(w) = ah_hide.get_webview_window("ink")
                                            {
                                                let _ = w.hide();
                                            }
                                        });
                                    }
                                }
                            }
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
            resize_bar,
            hide_bar,
            hide_callout,
            quit_app
        ])
        .run(tauri::generate_context!())
        .unwrap_or_else(|err| {
            tracing::error!("error running MiniSkydive-rs desktop app: {err}");
        });
}
