//! Cross-platform desktop executor backed by `do_anything::sdk::DirectDesktop`.
//!
//! Translates `0..1000` normalized model coordinates into physical screen pixels,
//! runs blocking OS calls on Tokio's blocking pool without disk locking, propagates
//! cooperative `CancelToken` interruptions in milliseconds, and captures memory-resident
//! JPEG frames with visual diff gating.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use do_anything::core::runner::CancelToken;
use do_anything::sdk::{DirectDesktop, DragButton, FrameBuffer, FrameDiffOptions};
use serde_json::json;

use crate::types::{ActionCommand, ActionResult, CoordMode, ScreenFrame, now_ms};

/// Optional synchronous hook called right before and right after a pointer action
/// (`click`, `drag`, `move`, `stroke`, `scroll`) with its physical screen bounding box
/// `(min_x, min_y, max_x, max_y)`. Used by the desktop companion shell to make the Floating Bar
/// click-through whenever a pointer action overlaps it so the mouse NEVER clicks our own UI.
pub type PointerGuardHook = Arc<dyn Fn(Option<(i32, i32, i32, i32)>) + Send + Sync>;

/// Real cross-platform executor powered by `do_anything::sdk::DirectDesktop`.
///
/// Uses two independent `DirectDesktop` handles (`input_handle` and `capture_handle`) so
/// background screen capture NEVER blocks mouse/keyboard/clipboard input dispatch.
pub struct DoAnythingExecutor {
    input_handle: Arc<Mutex<DirectDesktop>>,
    capture_handle: Arc<Mutex<DirectDesktop>>,
    cancel_token: Mutex<CancelToken>,
    last_rgba: Mutex<Option<FrameBuffer>>,
    last_cursor: Mutex<Option<(i32, i32)>>,
    pointer_guard: Mutex<Option<PointerGuardHook>>,
    frame_seq: AtomicU64,
    dry_run: bool,
}

impl DoAnythingExecutor {
    /// Attaches to the full root desktop screen via `DirectDesktop::attach_screen`.
    pub fn attach_screen(mask_inputs: bool, dry_run: bool) -> Result<Self, String> {
        let (input_handle, _) = DirectDesktop::attach_screen(false)
            .map_err(|e| format!("DirectDesktop::attach_screen(input) failed: {e:?}"))?;
        let (capture_handle, _) = DirectDesktop::attach_screen(mask_inputs)
            .map_err(|e| format!("DirectDesktop::attach_screen(capture) failed: {e:?}"))?;
        let token = input_handle.cancel_token();
        Ok(Self {
            input_handle: Arc::new(Mutex::new(input_handle)),
            capture_handle: Arc::new(Mutex::new(capture_handle)),
            cancel_token: Mutex::new(token),
            last_rgba: Mutex::new(None),
            last_cursor: Mutex::new(None),
            pointer_guard: Mutex::new(None),
            frame_seq: AtomicU64::new(1),
            dry_run,
        })
    }

    /// Creates a dry-run executor that never touches OS input or display APIs.
    pub fn dry_run() -> Result<Self, String> {
        let input_handle =
            DirectDesktop::new().map_err(|e| format!("DirectDesktop::new failed: {e:?}"))?;
        let capture_handle =
            DirectDesktop::new().map_err(|e| format!("DirectDesktop::new failed: {e:?}"))?;
        let token = input_handle.cancel_token();
        Ok(Self {
            input_handle: Arc::new(Mutex::new(input_handle)),
            capture_handle: Arc::new(Mutex::new(capture_handle)),
            cancel_token: Mutex::new(token),
            last_rgba: Mutex::new(None),
            last_cursor: Mutex::new(None),
            pointer_guard: Mutex::new(None),
            frame_seq: AtomicU64::new(1),
            dry_run: true,
        })
    }

    /// Registers a synchronous pointer-guard hook invoked with `Some((min_x, min_y, max_x, max_y))`
    /// right before a pointer gesture and `None` right after it finishes.
    pub fn set_pointer_guard(&self, hook: PointerGuardHook) {
        if let Ok(mut slot) = self.pointer_guard.lock() {
            *slot = Some(hook);
        }
    }

    fn notify_pointer_guard(&self, rect: Option<(i32, i32, i32, i32)>) {
        if let Ok(slot) = self.pointer_guard.lock()
            && let Some(hook) = slot.as_ref()
        {
            hook(rect);
        }
    }

    /// Updates `mask_inputs` live on the dedicated capture handle.
    pub fn set_mask_inputs(&self, mask_inputs: bool) {
        if let Ok(mut h) = self.capture_handle.lock() {
            let _ = h.set_mask_inputs(mask_inputs);
        }
    }

    /// Reads the live OS cursor position (Windows `GetCursorPos`), falling back to the
    /// last tracked position or screen center so glides never teleport from center.
    fn current_cursor_pos(&self, frame_size: (u32, u32)) -> (i32, i32) {
        #[cfg(windows)]
        {
            if let Ok(pt) = winsafe::GetCursorPos() {
                return (pt.x, pt.y);
            }
        }
        self.last_cursor
            .lock()
            .ok()
            .and_then(|g| *g)
            .unwrap_or(((frame_size.0 / 2) as i32, (frame_size.1 / 2) as i32))
    }

    /// Glides the mouse cursor along a humanized cubic-Bezier arc with Minimum-Jerk
    /// (S-curve ease-in-out) pacing and Fitts's Law distance-adaptive duration.
    fn glide_cursor_to(
        &self,
        desk: &mut DirectDesktop,
        target: (i32, i32),
        frame_size: (u32, u32),
    ) {
        let start = self.current_cursor_pos(frame_size);
        let (path, duration_ms) = humanized_cursor_path(start, target, frame_size);
        if path.len() >= 2 {
            // Waypoints are already densely sampled with Minimum-Jerk timing, so
            // `steps_per_segment = 1` + `smooth = false` preserves exact ease-in-out speed.
            let _ = desk.move_path(&path, 1, duration_ms, false);
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        if let Ok(mut g) = self.last_cursor.lock() {
            *g = Some(target);
        }
    }

    /// Executes natural ease-out inertial wheel scrolling in small cancellable impulses
    /// after smoothly gliding the cursor onto `(target_x, target_y)`.
    fn execute_smooth_scroll(
        &self,
        desk: &mut DirectDesktop,
        target: (i32, i32),
        delta_x: f64,
        delta_y: f64,
        frame_size: (u32, u32),
    ) -> Result<serde_json::Value, do_anything::sdk::SdkError> {
        self.glide_cursor_to(desk, target, frame_size);
        let chunks = inertial_scroll_steps(delta_x, delta_y);
        let token = self.cancel_token();
        let mut last_val = json!({ "scrolled": true, "steps": chunks.len() });
        for (idx, (sx, sy)) in chunks.iter().enumerate() {
            if token.is_cancelled() {
                return Err(do_anything::sdk::SdkError::InvalidCase(
                    "scroll interrupted by cancellation".to_string(),
                ));
            }
            let pos = if idx == 0 { Some(target) } else { None };
            last_val = desk.scroll(
                pos,
                if sx.abs() > 0.01 { Some(*sx) } else { None },
                if sy.abs() > 0.01 { Some(*sy) } else { None },
            )?;
            if idx + 1 < chunks.len() {
                let pause_ms = 16 + ((idx as u64) * 2).min(16);
                std::thread::sleep(std::time::Duration::from_millis(pause_ms));
            }
        }
        Ok(last_val)
    }

    /// Returns a clone of the cooperative `CancelToken` bound to `DirectDesktop`.
    pub fn cancel_token(&self) -> CancelToken {
        self.cancel_token
            .lock()
            .map(|t| t.clone())
            .unwrap_or_else(|_| CancelToken::new())
    }

    /// Resets the cancellation token for the next task.
    pub fn reset_cancel(&self) {
        if let Ok(mut h) = self.input_handle.lock() {
            let new_tok = h.reset_cancel();
            if let Ok(mut slot) = self.cancel_token.lock() {
                *slot = new_tok;
            }
        }
    }

    /// Captures a fresh JPEG frame directly in memory via `DirectDesktop::capture_frame_rgba`.
    pub fn capture_jpeg(&self, quality: u8) -> Result<ScreenFrame, String> {
        self.capture_jpeg_with_crosshair(quality, None)
    }

    /// Captures a fresh 1280px-max-edge JPEG frame and optionally paints a crisp white-bordered
    /// red crosshair at physical screen pixel `(px, py)` for MiniSkydive visual self-calibration.
    pub fn capture_jpeg_with_crosshair(
        &self,
        quality: u8,
        crosshair_screen_px: Option<(i32, i32)>,
    ) -> Result<ScreenFrame, String> {
        self.capture_jpeg_with_crosshair_and_diff(quality, crosshair_screen_px)
            .map(|(f, _)| f)
    }

    /// Captures a fresh 1280px JPEG frame (with optional red crosshair) AND returns the visual
    /// `changed_ratio` (`0.0..=1.0`) compared to the previous captured RGBA frame.
    pub fn capture_jpeg_with_crosshair_and_diff(
        &self,
        quality: u8,
        crosshair_screen_px: Option<(i32, i32)>,
    ) -> Result<(ScreenFrame, f64), String> {
        if self.dry_run {
            let seq = self.frame_seq.fetch_add(1, Ordering::Relaxed);
            let fb = FrameBuffer::new(16, 16, vec![32u8; 16 * 16 * 4], true)?;
            let jpeg = fb.encode_jpeg(quality)?;
            return Ok((
                ScreenFrame {
                    seq,
                    width: 16,
                    height: 16,
                    image_width: 16,
                    image_height: 16,
                    jpeg,
                    captured_at_ms: now_ms(),
                    masked: true,
                },
                1.0,
            ));
        }
        let started = Instant::now();
        let mut h = self
            .capture_handle
            .lock()
            .map_err(|_| "DirectDesktop capture mutex poisoned".to_string())?;
        let rgba = h
            .capture_frame_rgba()
            .map_err(|e| format!("capture_frame_rgba failed: {e:?}"))?;
        let changed_ratio = self
            .last_rgba
            .lock()
            .ok()
            .and_then(|g| {
                g.as_ref()
                    .and_then(|prev| prev.diff(&rgba, FrameDiffOptions::default()).ok())
            })
            .map(|d| d.changed_ratio)
            .unwrap_or(1.0);
        let orig_w = rgba.width;
        let orig_h = rgba.height;
        let mut scaled = downscale_frame_max_edge(&rgba, 1280)?;
        let img_w = scaled.width;
        let img_h = scaled.height;
        if let Some((sx, sy)) = crosshair_screen_px
            && orig_w > 0
            && orig_h > 0
        {
            let ix = ((f64::from(sx.max(0)) / f64::from(orig_w)) * f64::from(img_w)).round() as i32;
            let iy = ((f64::from(sy.max(0)) / f64::from(orig_h)) * f64::from(img_h)).round() as i32;
            draw_red_crosshair(&mut scaled, ix, iy);
        }
        let jpeg = scaled.encode_jpeg(quality)?;
        let seq = self.frame_seq.fetch_add(1, Ordering::Relaxed);
        let frame = ScreenFrame {
            seq,
            width: orig_w,
            height: orig_h,
            image_width: img_w,
            image_height: img_h,
            jpeg,
            captured_at_ms: rgba.captured_at_ms,
            masked: rgba.masked,
        };
        if let Ok(mut slot) = self.last_rgba.lock() {
            *slot = Some(rgba);
        }
        tracing::debug!(
            seq,
            orig_w,
            orig_h,
            img_w,
            img_h,
            jpeg_bytes = frame.jpeg.len(),
            changed_ratio,
            crosshair = ?crosshair_screen_px,
            elapsed_ms = started.elapsed().as_millis() as u64,
            "captured screen frame"
        );
        Ok((frame, changed_ratio))
    }

    /// Captures a frame only when visual change exceeds `min_change_ratio`.
    pub fn capture_if_changed(
        &self,
        quality: u8,
        min_change_ratio: f64,
    ) -> Result<Option<(ScreenFrame, f64)>, String> {
        if self.dry_run {
            return Ok(None);
        }
        let mut h = self
            .capture_handle
            .lock()
            .map_err(|_| "DirectDesktop capture mutex poisoned".to_string())?;
        let prev = self.last_rgba.lock().ok().and_then(|g| g.clone());
        let opts = FrameDiffOptions {
            change_threshold: min_change_ratio,
            ..Default::default()
        };
        let Some((rgba, diff_opt)) = h
            .capture_frame_if_changed(prev.as_ref(), opts)
            .map_err(|e| format!("capture_frame_if_changed failed: {e:?}"))?
        else {
            return Ok(None);
        };
        let ratio = diff_opt.map(|d| d.changed_ratio).unwrap_or(1.0);
        let orig_w = rgba.width;
        let orig_h = rgba.height;
        let scaled = downscale_frame_max_edge(&rgba, 1280)?;
        let img_w = scaled.width;
        let img_h = scaled.height;
        let jpeg = scaled.encode_jpeg(quality)?;
        let seq = self.frame_seq.fetch_add(1, Ordering::Relaxed);
        let frame = ScreenFrame {
            seq,
            width: orig_w,
            height: orig_h,
            image_width: img_w,
            image_height: img_h,
            jpeg,
            captured_at_ms: rgba.captured_at_ms,
            masked: rgba.masked,
        };
        if let Ok(mut slot) = self.last_rgba.lock() {
            *slot = Some(rgba);
        }
        Ok(Some((frame, ratio)))
    }

    /// Returns the last physical cursor target `(x, y)` touched by pointer actions.
    pub fn last_cursor_px(&self) -> Option<(i32, i32)> {
        self.last_cursor.lock().ok().and_then(|g| *g)
    }

    /// Returns `(window_title, is_maximized)` for the current OS foreground window (<0.2ms on Windows),
    /// skipping MiniSkydive-rs itself so the true underlying target window is always reported.
    pub fn foreground_window_info(&self) -> Option<(String, bool)> {
        if self.dry_run {
            return None;
        }
        #[cfg(windows)]
        {
            let hwnd = active_target_window_windows()?;
            let title = hwnd.GetWindowText().unwrap_or_default();
            let maximized = hwnd.IsZoomed();
            Some((title, maximized))
        }
        #[cfg(not(windows))]
        {
            None
        }
    }

    /// Dispatches one parsed [`ActionCommand`] using `0..1000` normalized coordinates.
    pub fn execute_sync(&self, cmd: &ActionCommand, frame_size: (u32, u32)) -> ActionResult {
        self.execute_sync_with_mode(cmd, frame_size, CoordMode::Norm1000)
    }

    /// Dispatches one parsed [`ActionCommand`] synchronously through `DirectDesktop`
    /// using either screenshot pixel coordinates or normalized `0..1000` coordinates.
    pub fn execute_sync_with_mode(
        &self,
        cmd: &ActionCommand,
        frame_size: (u32, u32),
        coord_mode: CoordMode,
    ) -> ActionResult {
        let started = Instant::now();
        if self.dry_run
            || matches!(
                cmd,
                ActionCommand::Say { .. }
                    | ActionCommand::Callout { .. }
                    | ActionCommand::Highlight { .. }
                    | ActionCommand::ClearInk
                    | ActionCommand::Escalate { .. }
                    | ActionCommand::Overlay { .. }
                    | ActionCommand::Done { .. }
                    | ActionCommand::Noop
            )
        {
            return ActionResult {
                command: cmd.clone(),
                ok: true,
                elapsed_ms: started.elapsed().as_millis() as u64,
                simulated: self.dry_run,
                detail: None,
            };
        }

        let (w, h) = frame_size;
        let guard_rect = pointer_action_bounds_px(cmd, (w, h), coord_mode);
        if let Some(rect) = guard_rect {
            self.notify_pointer_guard(Some(rect));
        }
        let res = match cmd {
            ActionCommand::Wait { ms } => {
                let token = self.cancel_token();
                let deadline = Instant::now() + std::time::Duration::from_millis(*ms);
                while Instant::now() < deadline {
                    if token.is_cancelled() {
                        return ActionResult {
                            command: cmd.clone(),
                            ok: false,
                            elapsed_ms: started.elapsed().as_millis() as u64,
                            simulated: false,
                            detail: Some("wait interrupted by cancellation".to_string()),
                        };
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Ok(json!({ "waited_ms": ms }))
            }
            _ => {
                let Ok(mut desk) = self.input_handle.lock() else {
                    return ActionResult {
                        command: cmd.clone(),
                        ok: false,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                        simulated: false,
                        detail: Some("DirectDesktop input mutex poisoned".to_string()),
                    };
                };
                match cmd {
                    ActionCommand::Click { x, y } => {
                        let target = (coord_mode.map_x(*x, w), coord_mode.map_y(*y, h));
                        self.glide_cursor_to(&mut desk, target, (w, h));
                        desk.click_at(target.0, target.1)
                    }
                    ActionCommand::DoubleClick { x, y } => {
                        let target = (coord_mode.map_x(*x, w), coord_mode.map_y(*y, h));
                        self.glide_cursor_to(&mut desk, target, (w, h));
                        desk.step(
                            "desktop.click",
                            json!({
                                "at": { "x": target.0, "y": target.1 },
                                "button": "double"
                            }),
                        )
                    }
                    ActionCommand::RightClick { x, y } => {
                        let target = (coord_mode.map_x(*x, w), coord_mode.map_y(*y, h));
                        self.glide_cursor_to(&mut desk, target, (w, h));
                        desk.step(
                            "desktop.click",
                            json!({
                                "at": { "x": target.0, "y": target.1 },
                                "button": "right"
                            }),
                        )
                    }
                    ActionCommand::Move { x, y } => {
                        let target = (coord_mode.map_x(*x, w), coord_mode.map_y(*y, h));
                        self.glide_cursor_to(&mut desk, target, (w, h));
                        desk.hover_at(target.0, target.1)
                    }
                    ActionCommand::Drag { x1, y1, x2, y2 } => {
                        let p1 = (coord_mode.map_x(*x1, w), coord_mode.map_y(*y1, h));
                        let p2 = (coord_mode.map_x(*x2, w), coord_mode.map_y(*y2, h));
                        self.glide_cursor_to(&mut desk, p1, (w, h));
                        if let Ok(mut g) = self.last_cursor.lock() {
                            *g = Some(p2);
                        }
                        let dist = (((p2.0 - p1.0) as f64).hypot((p2.1 - p1.1) as f64)).max(1.0);
                        let dur_ms = (180.0 + dist * 0.45).clamp(220.0, 520.0) as u64;
                        desk.drag(p1, p2, 18, dur_ms)
                    }
                    ActionCommand::MouseDown { x, y, button } => {
                        let at = x
                            .zip(*y)
                            .map(|(px, py)| (coord_mode.map_x(px, w), coord_mode.map_y(py, h)));
                        if let Some(pt) = at
                            && let Ok(mut g) = self.last_cursor.lock()
                        {
                            *g = Some(pt);
                        }
                        desk.mouse_down(at, parse_drag_button(button))
                    }
                    ActionCommand::MouseUp { x, y, button } => {
                        let at = x
                            .zip(*y)
                            .map(|(px, py)| (coord_mode.map_x(px, w), coord_mode.map_y(py, h)));
                        if let Some(pt) = at
                            && let Ok(mut g) = self.last_cursor.lock()
                        {
                            *g = Some(pt);
                        }
                        desk.mouse_up(at, parse_drag_button(button))
                    }
                    ActionCommand::MovePath {
                        points,
                        duration_ms,
                        smooth,
                    } => {
                        let pts: Vec<(i32, i32)> = points
                            .iter()
                            .map(|(px, py)| (coord_mode.map_x(*px, w), coord_mode.map_y(*py, h)))
                            .collect();
                        if let Some(&last) = pts.last()
                            && let Ok(mut g) = self.last_cursor.lock()
                        {
                            *g = Some(last);
                        }
                        desk.move_path(&pts, 8, *duration_ms, *smooth)
                    }
                    ActionCommand::Stroke { points } => {
                        let pts: Vec<(i32, i32)> = points
                            .iter()
                            .map(|(px, py)| (coord_mode.map_x(*px, w), coord_mode.map_y(*py, h)))
                            .collect();
                        if let Some(&first) = pts.first() {
                            self.glide_cursor_to(&mut desk, first, (w, h));
                        }
                        execute_mouse_stroke(&mut desk, &self.last_cursor, &pts)
                    }
                    ActionCommand::Circle {
                        cx,
                        cy,
                        r,
                        segments,
                    } => {
                        let pcx = coord_mode.map_x(*cx, w);
                        let pcy = coord_mode.map_y(*cy, h);
                        let pr = coord_mode.map_radius(*r, w, h);
                        let segs = (*segments).clamp(12, 72);
                        let pts: Vec<(i32, i32)> = (0..=segs)
                            .map(|i| {
                                let theta =
                                    2.0 * std::f64::consts::PI * f64::from(i) / f64::from(segs);
                                (
                                    (f64::from(pcx) + f64::from(pr) * theta.cos()).round() as i32,
                                    (f64::from(pcy) + f64::from(pr) * theta.sin()).round() as i32,
                                )
                            })
                            .collect();
                        execute_mouse_stroke(&mut desk, &self.last_cursor, &pts)
                    }
                    ActionCommand::Ellipse {
                        cx,
                        cy,
                        rx,
                        ry,
                        angle_deg,
                        segments,
                    } => {
                        let pcx = coord_mode.map_x(*cx, w);
                        let pcy = coord_mode.map_y(*cy, h);
                        let prx = coord_mode.map_x(*cx + *rx, w) - pcx;
                        let pry = coord_mode.map_y(*cy + *ry, h) - pcy;
                        let rad = angle_deg.to_radians();
                        let (sn, cs) = (rad.sin(), rad.cos());
                        let segs = (*segments).clamp(12, 72);
                        let pts: Vec<(i32, i32)> = (0..=segs)
                            .map(|i| {
                                let theta =
                                    2.0 * std::f64::consts::PI * f64::from(i) / f64::from(segs);
                                let lx = f64::from(prx.abs().max(2)) * theta.cos();
                                let ly = f64::from(pry.abs().max(2)) * theta.sin();
                                (
                                    (f64::from(pcx) + lx * cs - ly * sn).round() as i32,
                                    (f64::from(pcy) + lx * sn + ly * cs).round() as i32,
                                )
                            })
                            .collect();
                        execute_mouse_stroke(&mut desk, &self.last_cursor, &pts)
                    }
                    ActionCommand::Scroll {
                        x,
                        y,
                        delta_x,
                        delta_y,
                    } => {
                        let target = (coord_mode.map_x(*x, w), coord_mode.map_y(*y, h));
                        self.execute_smooth_scroll(&mut desk, target, *delta_x, *delta_y, (w, h))
                    }
                    ActionCommand::Type { text } => desk
                        .step("desktop.set_clipboard", json!({ "text": text }))
                        .and_then(|_| {
                            std::thread::sleep(std::time::Duration::from_millis(45));
                            #[cfg(windows)]
                            {
                                // Hardware SendInput Ctrl+V bypasses Chinese IME interception cleanly.
                                desk.key_down("Ctrl")?;
                                std::thread::sleep(std::time::Duration::from_millis(15));
                                let r = desk.key_down("v").and_then(|_| desk.key_up("v"));
                                std::thread::sleep(std::time::Duration::from_millis(15));
                                let up = desk.key_up("Ctrl");
                                r.and(up)
                            }
                            #[cfg(target_os = "macos")]
                            {
                                desk.press("Cmd+V")
                            }
                            #[cfg(all(not(windows), not(target_os = "macos")))]
                            {
                                desk.press("Ctrl+V")
                            }
                        }),
                    ActionCommand::Hotkey { keys } => desk.press(keys),
                    ActionCommand::KeyDown { key } => desk.key_down(key),
                    ActionCommand::KeyUp { key } => desk.key_up(key),
                    ActionCommand::OpenApp { name } => {
                        #[cfg(windows)]
                        let r = launch_or_focus_windows_app(name);
                        #[cfg(target_os = "macos")]
                        let r = std::process::Command::new("open")
                            .args(["-a", name])
                            .spawn()
                            .map(|_| json!({ "launched": name }))
                            .map_err(|e| {
                                do_anything::sdk::SdkError::InvalidCase(format!(
                                    "failed to launch `{name}`: {e}"
                                ))
                            });
                        #[cfg(target_os = "linux")]
                        let r = desk.step("desktop.launch", json!({ "command": name }));
                        r
                    }
                    ActionCommand::OpenUrl { url } => {
                        #[cfg(windows)]
                        let r = open_or_focus_windows_url(url);
                        #[cfg(target_os = "macos")]
                        let r = desk.step(
                            "desktop.launch",
                            json!({ "command": "open", "args": [url] }),
                        );
                        #[cfg(target_os = "linux")]
                        let r = desk.step(
                            "desktop.launch",
                            json!({ "command": "xdg-open", "args": [url] }),
                        );
                        r
                    }
                    ActionCommand::MaximizeWindow => {
                        #[cfg(windows)]
                        let r = window_state_windows("maximize");
                        #[cfg(target_os = "macos")]
                        let r = desk.press("Ctrl+Cmd+F");
                        #[cfg(target_os = "linux")]
                        let r = desk.press("Alt+F10");
                        r
                    }
                    ActionCommand::MinimizeWindow => {
                        #[cfg(windows)]
                        let r = window_state_windows("minimize");
                        #[cfg(target_os = "macos")]
                        let r = desk.press("Cmd+M");
                        #[cfg(target_os = "linux")]
                        let r = desk.press("Alt+F9");
                        r
                    }
                    ActionCommand::RestoreWindow => {
                        #[cfg(windows)]
                        let r = window_state_windows("restore");
                        #[cfg(target_os = "macos")]
                        let r = desk.press("Escape");
                        #[cfg(target_os = "linux")]
                        let r = desk.press("Alt+F5");
                        r
                    }
                    _ => Ok(json!({ "ok": true })),
                }
                .map_err(|e| format!("{e:?}"))
            }
        };

        if guard_rect.is_some() {
            self.notify_pointer_guard(None);
        }

        match res {
            Ok(_) => {
                let elapsed_ms = started.elapsed().as_millis() as u64;
                tracing::info!(cmd = ?cmd, elapsed_ms, "executor action ok");
                ActionResult {
                    command: cmd.clone(),
                    ok: true,
                    elapsed_ms,
                    simulated: false,
                    detail: None,
                }
            }
            Err(msg) => {
                let elapsed_ms = started.elapsed().as_millis() as u64;
                tracing::warn!(cmd = ?cmd, elapsed_ms, error = %msg, "executor action failed");
                ActionResult {
                    command: cmd.clone(),
                    ok: false,
                    elapsed_ms,
                    simulated: false,
                    detail: Some(msg),
                }
            }
        }
    }
}

fn parse_drag_button(raw: &str) -> DragButton {
    match raw.trim().to_ascii_lowercase().as_str() {
        "right" => DragButton::Right,
        "middle" => DragButton::Middle,
        _ => DragButton::Left,
    }
}

/// Computes the physical screen bounding box `(min_x, min_y, max_x, max_y)` touched by any
/// pointer command so the Floating Bar can turn click-through whenever overlapped.
fn pointer_action_bounds_px(
    cmd: &ActionCommand,
    frame_size: (u32, u32),
    coord_mode: CoordMode,
) -> Option<(i32, i32, i32, i32)> {
    let (w, h) = frame_size;
    let pt = |x: i32, y: i32| {
        let px = coord_mode.map_x(x, w);
        let py = coord_mode.map_y(y, h);
        (px, py, px, py)
    };
    match cmd {
        ActionCommand::Click { x, y }
        | ActionCommand::DoubleClick { x, y }
        | ActionCommand::RightClick { x, y }
        | ActionCommand::Move { x, y }
        | ActionCommand::Scroll { x, y, .. } => Some(pt(*x, *y)),
        ActionCommand::Drag { x1, y1, x2, y2 } => {
            let (ax, ay) = (coord_mode.map_x(*x1, w), coord_mode.map_y(*y1, h));
            let (bx, by) = (coord_mode.map_x(*x2, w), coord_mode.map_y(*y2, h));
            Some((ax.min(bx), ay.min(by), ax.max(bx), ay.max(by)))
        }
        ActionCommand::MouseDown {
            x: Some(x),
            y: Some(y),
            ..
        }
        | ActionCommand::MouseUp {
            x: Some(x),
            y: Some(y),
            ..
        } => Some(pt(*x, *y)),
        ActionCommand::MovePath { points, .. } | ActionCommand::Stroke { points } => {
            let mut iter = points
                .iter()
                .map(|(x, y)| (coord_mode.map_x(*x, w), coord_mode.map_y(*y, h)));
            let first = iter.next()?;
            let mut b = (first.0, first.1, first.0, first.1);
            for (x, y) in iter {
                b.0 = b.0.min(x);
                b.1 = b.1.min(y);
                b.2 = b.2.max(x);
                b.3 = b.3.max(y);
            }
            Some(b)
        }
        ActionCommand::Circle { cx, cy, r, .. } => {
            let pcx = coord_mode.map_x(*cx, w);
            let pcy = coord_mode.map_y(*cy, h);
            let pr = coord_mode.map_radius(*r, w, h);
            Some((pcx - pr, pcy - pr, pcx + pr, pcy + pr))
        }
        ActionCommand::Ellipse { cx, cy, rx, ry, .. } => {
            let pcx = coord_mode.map_x(*cx, w);
            let pcy = coord_mode.map_y(*cy, h);
            let prx = (coord_mode.map_x(*cx + *rx, w) - pcx).abs();
            let pry = (coord_mode.map_y(*cy + *ry, h) - pcy).abs();
            Some((pcx - prx, pcy - pry, pcx + prx, pcy + pry))
        }
        _ => None,
    }
}

/// Draws a continuous multi-point stroke inside Paint/whiteboards via `hover` -> `mouse_down` ->
/// piecewise-linear `move_path` -> `mouse_up`, keeping 90° geometric corners sharp and always
/// releasing the mouse button even if interrupted.
fn execute_mouse_stroke(
    desk: &mut DirectDesktop,
    last_cursor: &Mutex<Option<(i32, i32)>>,
    pts: &[(i32, i32)],
) -> Result<serde_json::Value, do_anything::sdk::SdkError> {
    if pts.len() < 2 {
        return Ok(json!({ "skipped": true }));
    }
    let start = pts[0];
    let end = *pts.last().unwrap_or(&start);
    let segments = (pts.len() - 1) as u64;
    let duration_ms = (segments * 110).clamp(220, 1200);
    let _ = desk.hover_at(start.0, start.1);
    std::thread::sleep(std::time::Duration::from_millis(12));
    desk.mouse_down(Some(start), DragButton::Left)?;
    std::thread::sleep(std::time::Duration::from_millis(20));
    let move_res = desk.move_path(pts, 12, duration_ms, false);
    std::thread::sleep(std::time::Duration::from_millis(20));
    let up_res = desk.mouse_up(Some(end), DragButton::Left);
    if let Ok(mut g) = last_cursor.lock() {
        *g = Some(end);
    }
    move_res.and(up_res)
}

/// Paints a crisp white-bordered red crosshair + 14px target ring directly onto an RGBA
/// screenshot buffer at `(cx, cy)` so the VLM visually self-calibrates on the very next turn.
fn draw_red_crosshair(frame: &mut FrameBuffer, cx: i32, cy: i32) {
    let w = frame.width as i32;
    let h = frame.height as i32;
    if w <= 0 || h <= 0 {
        return;
    }
    let mut set_px = |x: i32, y: i32, rgba: [u8; 4]| {
        if x >= 0 && x < w && y >= 0 && y < h {
            let idx = ((y as usize) * (w as usize) + (x as usize)) * 4;
            if idx + 4 <= frame.rgba.len() {
                frame.rgba[idx..idx + 4].copy_from_slice(&rgba);
            }
        }
    };
    let white = [255, 255, 255, 255];
    let red = [239, 48, 48, 255];
    let arm = 18;
    let r: i32 = 13;

    // White outline halo for contrast on dark backgrounds
    for d in -arm..=arm {
        for o in -2..=2 {
            set_px(cx + d, cy + o, white);
            set_px(cx + o, cy + d, white);
        }
    }
    for deg in 0..180 {
        let theta = f64::from(deg) * std::f64::consts::TAU / 180.0;
        for dr in (r - 1)..=(r + 2) {
            let px = cx + (f64::from(dr) * theta.cos()).round() as i32;
            let py = cy + (f64::from(dr) * theta.sin()).round() as i32;
            set_px(px, py, white);
        }
    }
    // Crisp bright red crosshair + ring
    for d in -arm..=arm {
        for o in -1..=1 {
            set_px(cx + d, cy + o, red);
            set_px(cx + o, cy + d, red);
        }
    }
    for deg in 0..180 {
        let theta = f64::from(deg) * std::f64::consts::TAU / 180.0;
        for dr in r..=(r + 1) {
            let px = cx + (f64::from(dr) * theta.cos()).round() as i32;
            let py = cy + (f64::from(dr) * theta.sin()).round() as i32;
            set_px(px, py, red);
        }
    }
}

/// Downscales an RGBA [`FrameBuffer`] so its longest edge is at most `max_edge` pixels,
/// keeping JPEG encoding fast and payloads compact (~40-100 KB) for low-latency VLM calls.
fn downscale_frame_max_edge(frame: &FrameBuffer, max_edge: u32) -> Result<FrameBuffer, String> {
    let max_dim = frame.width.max(frame.height);
    if max_dim <= max_edge || max_edge == 0 {
        return Ok(frame.clone());
    }
    let scale = f64::from(max_edge) / f64::from(max_dim);
    let dst_w = ((f64::from(frame.width) * scale).round() as u32).max(1);
    let dst_h = ((f64::from(frame.height) * scale).round() as u32).max(1);
    let mut dst = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];
    let src_w = frame.width as usize;
    let src_h = frame.height as usize;

    for y in 0..(dst_h as usize) {
        let sy = ((y * src_h) / (dst_h as usize)).min(src_h - 1);
        let src_row = sy * src_w * 4;
        let dst_row = y * (dst_w as usize) * 4;
        for x in 0..(dst_w as usize) {
            let sx = ((x * src_w) / (dst_w as usize)).min(src_w - 1);
            let s_idx = src_row + sx * 4;
            let d_idx = dst_row + x * 4;
            dst[d_idx..d_idx + 4].copy_from_slice(&frame.rgba[s_idx..s_idx + 4]);
        }
    }
    FrameBuffer::new(dst_w, dst_h, dst, frame.masked)
}

#[cfg(windows)]
fn map_windows_app_alias(raw: &str) -> &str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "word" | "microsoft word" | "ms word" | "winword" => "winword",
        "excel" | "microsoft excel" => "excel",
        "powerpoint" | "ppt" | "microsoft powerpoint" => "powerpnt",
        "notepad" | "记事本" | "备忘录" => "notepad",
        "paint" | "mspaint" | "画图" | "画图工具" => "mspaint",
        "calculator" | "calc" | "计算器" => "calc",
        "chrome" | "google chrome" | "谷歌浏览器" => "chrome",
        "edge" | "microsoft edge" | "浏览器" => "msedge",
        "firefox" | "火狐" => "firefox",
        "explorer" | "文件资源管理器" | "资源管理器" => "explorer",
        "terminal" | "wt" | "终端" => "wt",
        "vscode" | "visual studio code" | "code" => "code",
        "wechat" | "微信" => "WeChat",
        "feishu" | "lark" | "飞书" => "Feishu",
        "dingtalk" | "钉钉" => "DingTalk",
        _ => raw.trim(),
    }
}

#[cfg(windows)]
fn app_title_keywords(raw: &str, alias: &str) -> Vec<String> {
    let mut keys = vec![raw.trim().to_ascii_lowercase(), alias.to_ascii_lowercase()];
    match alias.to_ascii_lowercase().as_str() {
        "chrome" => keys.push("google chrome".to_string()),
        "msedge" => keys.push("edge".to_string()),
        "notepad" => keys.push("记事本".to_string()),
        "mspaint" => keys.push("画图".to_string()),
        "winword" => keys.push("word".to_string()),
        "powerpnt" => keys.push("powerpoint".to_string()),
        "code" => keys.push("visual studio code".to_string()),
        "wechat" => keys.push("微信".to_string()),
        "feishu" => keys.push("飞书".to_string()),
        _ => {}
    }
    keys.retain(|k| k.len() >= 2);
    keys.sort();
    keys.dedup();
    keys
}

/// Searches Windows Start Menu & Desktop `.lnk` files for apps not on `PATH` (e.g. WeChat, Feishu).
#[cfg(windows)]
fn find_windows_shortcut(query: &str) -> Option<std::path::PathBuf> {
    let target_low = query.trim().to_ascii_lowercase();
    if target_low.is_empty() {
        return None;
    }
    let mut roots = Vec::new();
    if let Ok(appdata) = std::env::var("APPDATA") {
        roots.push(
            std::path::PathBuf::from(appdata)
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs"),
        );
    }
    if let Ok(progdata) = std::env::var("PROGRAMDATA") {
        roots.push(
            std::path::PathBuf::from(progdata)
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs"),
        );
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        roots.push(std::path::PathBuf::from(profile).join("Desktop"));
    }
    let mut best_partial: Option<std::path::PathBuf> = None;
    let mut stack = roots;
    let mut visited = 0usize;
    while let Some(dir) = stack.pop() {
        if visited > 400 {
            break;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            visited += 1;
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("lnk"))
                && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
            {
                let stem_low = stem.to_ascii_lowercase();
                if stem_low == target_low {
                    return Some(path);
                }
                if best_partial.is_none() && stem_low.contains(&target_low) {
                    best_partial = Some(path);
                }
            }
        }
    }
    best_partial
}

#[cfg(windows)]
fn active_target_window_windows() -> Option<winsafe::HWND> {
    use winsafe::HWND;

    if let Some(hwnd) = HWND::GetForegroundWindow() {
        let title = hwnd.GetWindowText().unwrap_or_default();
        if !title.trim().is_empty()
            && !title.contains("MiniSkydive-rs")
            && title != "Program Manager"
        {
            return Some(hwnd);
        }
    }
    let mut found: Option<HWND> = None;
    let _ = winsafe::EnumWindows(|hwnd| {
        if !hwnd.IsWindowVisible() {
            return true;
        }
        let title = hwnd.GetWindowText().unwrap_or_default();
        if title.trim().is_empty() || title.contains("MiniSkydive-rs") || title == "Program Manager"
        {
            return true;
        }
        found = Some(hwnd);
        false
    });
    found
}

/// Idempotently maximizes, minimizes, or restores the current foreground Windows window
/// (excluding MiniSkydive-rs itself). NEVER toggles an already-maximized window back to small!
#[cfg(windows)]
fn window_state_windows(op: &str) -> Result<serde_json::Value, do_anything::sdk::SdkError> {
    use winsafe::co;

    let Some(hwnd) = active_target_window_windows() else {
        return Err(do_anything::sdk::SdkError::InvalidCase(
            "no target desktop window found".to_string(),
        ));
    };
    let title = hwnd.GetWindowText().unwrap_or_default();
    match op {
        "maximize" => {
            if hwnd.IsZoomed() {
                return Ok(json!({ "title": title, "already_maximized": true }));
            }
            let _ = hwnd.ShowWindow(co::SW::SHOWMAXIMIZED);
            let _ = hwnd.SetForegroundWindow();
            Ok(json!({ "title": title, "maximized": true }))
        }
        "minimize" => {
            let _ = hwnd.ShowWindow(co::SW::MINIMIZE);
            Ok(json!({ "title": title, "minimized": true }))
        }
        _ => {
            let _ = hwnd.ShowWindow(co::SW::RESTORE);
            let _ = hwnd.SetForegroundWindow();
            Ok(json!({ "title": title, "restored": true }))
        }
    }
}

/// Switches cleanly to an already-open top-level window matching `name` (zero duplicate windows),
/// or launches via Windows alias / Start Menu `.lnk` shortcut with zero CMD window flash.
#[cfg(windows)]
fn launch_or_focus_windows_app(
    name: &str,
) -> Result<serde_json::Value, do_anything::sdk::SdkError> {
    use std::os::windows::process::CommandExt;
    use winsafe::{HWND, co};

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let alias = map_windows_app_alias(name);
    let keywords = app_title_keywords(name, alias);

    // 1. Fast non-blocking Win32 EnumWindows check: switch directly if already open!
    let mut matched_hwnd: Option<(HWND, String)> = None;
    let _ = winsafe::EnumWindows(|hwnd| {
        if !hwnd.IsWindowVisible() {
            return true;
        }
        let title = hwnd.GetWindowText().unwrap_or_default();
        if title.trim().is_empty() || title.contains("MiniSkydive-rs") {
            return true;
        }
        let title_low = title.to_ascii_lowercase();
        if keywords.iter().any(|k| title_low.contains(k.as_str())) {
            matched_hwnd = Some((hwnd, title));
            return false;
        }
        true
    });
    if let Some((hwnd, title)) = matched_hwnd {
        if hwnd.IsIconic() {
            let _ = hwnd.ShowWindow(co::SW::RESTORE);
        } else {
            let _ = hwnd.ShowWindow(co::SW::SHOW);
        }
        let _ = hwnd.SetForegroundWindow();
        return Ok(json!({ "focused_existing": title }));
    }

    // 2. Fall back to Start Menu `.lnk` search or alias/shell launch.
    let lnk = find_windows_shortcut(name).or_else(|| find_windows_shortcut(alias));
    let launch_target = lnk
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| alias.to_string());
    std::process::Command::new("cmd")
        .args(["/C", "start", "", &launch_target])
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map(|_| json!({ "launched": launch_target }))
        .map_err(|e| {
            do_anything::sdk::SdkError::InvalidCase(format!(
                "failed to launch `{launch_target}`: {e}"
            ))
        })
}

/// Opens `url` in the default browser, or focuses an already-open browser window displaying
/// the same site (avoiding spawning duplicate tabs for Douyin, Bilibili, Zhihu, Baidu, GitHub).
#[cfg(windows)]
fn open_or_focus_windows_url(url: &str) -> Result<serde_json::Value, do_anything::sdk::SdkError> {
    use std::os::windows::process::CommandExt;
    use winsafe::{HWND, co};

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let url_low = url.to_ascii_lowercase();
    let site_keywords: &[&str] = if url_low.contains("douyin.com") {
        &["抖音", "douyin"]
    } else if url_low.contains("bilibili.com") {
        &["哔哩哔哩", "bilibili"]
    } else if url_low.contains("zhihu.com") {
        &["知乎", "zhihu"]
    } else if url_low.contains("baidu.com") {
        &["百度", "baidu"]
    } else if url_low.contains("github.com") {
        &["github"]
    } else {
        &[]
    };
    if !site_keywords.is_empty()
        && !url_low.contains('?')
        && url_low.trim_end_matches('/').matches('/').count() <= 2
    {
        let mut matched: Option<(HWND, String)> = None;
        let _ = winsafe::EnumWindows(|hwnd| {
            if !hwnd.IsWindowVisible() {
                return true;
            }
            let title = hwnd.GetWindowText().unwrap_or_default();
            if title.trim().is_empty() || title.contains("MiniSkydive-rs") {
                return true;
            }
            let low = title.to_ascii_lowercase();
            if site_keywords.iter().any(|k| low.contains(k)) {
                matched = Some((hwnd, title));
                return false;
            }
            true
        });
        if let Some((hwnd, title)) = matched {
            if hwnd.IsIconic() {
                let _ = hwnd.ShowWindow(co::SW::RESTORE);
            } else {
                let _ = hwnd.ShowWindow(co::SW::SHOW);
            }
            let _ = hwnd.SetForegroundWindow();
            return Ok(json!({ "focused_existing_tab": title, "url": url }));
        }
    }
    std::process::Command::new("cmd")
        .args(["/C", "start", "", url])
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map(|_| json!({ "opened_url": url }))
        .map_err(|e| {
            do_anything::sdk::SdkError::InvalidCase(format!("failed to open URL `{url}`: {e}"))
        })
}

/// Generates a humanized cubic-Bezier mouse trajectory with Minimum-Jerk S-curve pacing
/// (`10t³ - 15t⁴ + 6t⁵`) and Fitts's Law distance-adaptive duration.
pub(crate) fn humanized_cursor_path(
    start: (i32, i32),
    target: (i32, i32),
    frame_size: (u32, u32),
) -> (Vec<(i32, i32)>, u64) {
    let dx = f64::from(target.0 - start.0);
    let dy = f64::from(target.1 - start.1);
    let dist = dx.hypot(dy);
    if dist < 6.0 {
        return (vec![target], 0);
    }
    let max_x = frame_size.0.saturating_sub(1) as i32;
    let max_y = frame_size.1.saturating_sub(1) as i32;

    // Subtle natural wrist arc perpendicular to travel direction (deterministic sign).
    let nx = -dy / dist;
    let ny = dx / dist;
    let parity = ((start.0 ^ target.0 ^ start.1 ^ target.1) & 1) == 0;
    let sign = if parity { 1.0 } else { -1.0 };
    let arc = (dist * 0.075).clamp(8.0, 44.0) * sign;

    let p0x = f64::from(start.0);
    let p0y = f64::from(start.1);
    let p3x = f64::from(target.0);
    let p3y = f64::from(target.1);
    let c1x = p0x + dx * 0.28 + nx * arc * 0.90;
    let c1y = p0y + dy * 0.28 + ny * arc * 0.90;
    let c2x = p0x + dx * 0.72 + nx * arc * 0.42;
    let c2y = p0y + dy * 0.72 + ny * arc * 0.42;

    let duration_ms = (145.0 + dist.sqrt() * 8.5).clamp(175.0, 430.0).round() as u64;
    let steps = ((duration_ms / 14) as usize).clamp(12, 30);
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = (i as f64) / (steps as f64);
        // Minimum-Jerk S-curve: zero velocity & zero acceleration at endpoints.
        let s = t * t * t * (10.0 + t * (-15.0 + 6.0 * t));
        let inv = 1.0 - s;
        let x = inv * inv * inv * p0x
            + 3.0 * inv * inv * s * c1x
            + 3.0 * inv * s * s * c2x
            + s * s * s * p3x;
        let y = inv * inv * inv * p0y
            + 3.0 * inv * inv * s * c1y
            + 3.0 * inv * s * s * c2y
            + s * s * s * p3y;
        let px = (x.round() as i32).clamp(0, max_x.max(0));
        let py = (y.round() as i32).clamp(0, max_y.max(0));
        if pts.last() != Some(&(px, py)) {
            pts.push((px, py));
        }
    }
    if pts.last() != Some(&target) {
        pts.push(target);
    }
    (pts, duration_ms)
}

/// Splits a coarse scroll delta into smooth ease-out inertial wheel impulses whose sum
/// matches `(delta_x, delta_y)` exactly.
pub(crate) fn inertial_scroll_steps(delta_x: f64, delta_y: f64) -> Vec<(f64, f64)> {
    let mag = delta_x.abs().max(delta_y.abs());
    if mag < 60.0 {
        return vec![(delta_x, delta_y)];
    }
    let count = ((mag / 48.0).round() as usize).clamp(5, 13);
    let weights: Vec<f64> = (0..count)
        .map(|i| {
            let frac = (i as f64) / (count as f64);
            // Smooth ease-out inertia: brisk start tapering gently to rest.
            (1.0 - frac * 0.62).max(0.25)
        })
        .collect();
    let w_sum: f64 = weights.iter().sum();
    let mut rem_x = delta_x;
    let mut rem_y = delta_y;
    let mut out = Vec::with_capacity(count);
    for (idx, w) in weights.iter().enumerate() {
        if idx + 1 == count {
            out.push((rem_x, rem_y));
        } else {
            let sx = (delta_x * (w / w_sum)).round();
            let sy = (delta_y * (w / w_sum)).round();
            rem_x -= sx;
            rem_y -= sy;
            out.push((sx, sy));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn humanized_cursor_path_arcs_smoothly_and_hits_exact_target() {
        let (pts, dur) = humanized_cursor_path((100, 100), (900, 500), (1920, 1080));
        assert!(pts.len() >= 12);
        assert!((175..=430).contains(&dur));
        assert_eq!(pts.first(), Some(&(100, 100)));
        assert_eq!(pts.last(), Some(&(900, 500)));
        // Midpoint should deviate gently from the strict straight line (natural wrist arc).
        let mid = pts[pts.len() / 2];
        let straight_y = 100.0 + (f64::from(mid.0 - 100) / 800.0) * 400.0;
        assert!((f64::from(mid.1) - straight_y).abs() >= 3.0);
    }

    #[test]
    fn inertial_scroll_steps_conserves_exact_total_delta() {
        let steps = inertial_scroll_steps(0.0, 480.0);
        assert!(steps.len() >= 8);
        let total_y: f64 = steps.iter().map(|(_, y)| *y).sum();
        assert!((total_y - 480.0).abs() < 1e-6);
        assert!(steps[0].1 > steps[steps.len() - 1].1);
    }
}
