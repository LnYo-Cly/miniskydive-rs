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

use crate::types::{ActionCommand, ActionResult, ScreenFrame, norm_to_pixel, now_ms};

/// Real cross-platform executor powered by `do_anything::sdk::DirectDesktop`.
pub struct DoAnythingExecutor {
    handle: Arc<Mutex<DirectDesktop>>,
    last_rgba: Mutex<Option<FrameBuffer>>,
    frame_seq: AtomicU64,
    dry_run: bool,
}

impl DoAnythingExecutor {
    /// Attaches to the full root desktop screen via `DirectDesktop::attach_screen`.
    pub fn attach_screen(mask_inputs: bool, dry_run: bool) -> Result<Self, String> {
        let (handle, _) = DirectDesktop::attach_screen(mask_inputs)
            .map_err(|e| format!("DirectDesktop::attach_screen failed: {e:?}"))?;
        Ok(Self {
            handle: Arc::new(Mutex::new(handle)),
            last_rgba: Mutex::new(None),
            frame_seq: AtomicU64::new(1),
            dry_run,
        })
    }

    /// Creates a dry-run executor that never touches OS input or display APIs.
    pub fn dry_run() -> Result<Self, String> {
        let handle =
            DirectDesktop::new().map_err(|e| format!("DirectDesktop::new failed: {e:?}"))?;
        Ok(Self {
            handle: Arc::new(Mutex::new(handle)),
            last_rgba: Mutex::new(None),
            frame_seq: AtomicU64::new(1),
            dry_run: true,
        })
    }

    /// Returns a clone of the cooperative `CancelToken` bound to `DirectDesktop`.
    pub fn cancel_token(&self) -> CancelToken {
        self.handle
            .lock()
            .map(|h| h.cancel_token())
            .unwrap_or_else(|_| CancelToken::new())
    }

    /// Resets the cancellation token for the next task.
    pub fn reset_cancel(&self) {
        if let Ok(mut h) = self.handle.lock() {
            let _ = h.reset_cancel();
        }
    }

    /// Captures a fresh JPEG frame directly in memory via `DirectDesktop::capture_frame_jpeg`.
    pub fn capture_jpeg(&self, quality: u8) -> Result<ScreenFrame, String> {
        if self.dry_run {
            let seq = self.frame_seq.fetch_add(1, Ordering::Relaxed);
            let fb = FrameBuffer::new(16, 16, vec![32u8; 16 * 16 * 4], true)?;
            let jpeg = fb.encode_jpeg(quality)?;
            return Ok(ScreenFrame {
                seq,
                width: 16,
                height: 16,
                jpeg,
                captured_at_ms: now_ms(),
                masked: true,
            });
        }
        let mut h = self
            .handle
            .lock()
            .map_err(|_| "DirectDesktop mutex poisoned".to_string())?;
        let rgba = h
            .capture_frame_rgba()
            .map_err(|e| format!("capture_frame_rgba failed: {e:?}"))?;
        let orig_w = rgba.width;
        let orig_h = rgba.height;
        let scaled = downscale_frame_max_edge(&rgba, 1024)?;
        let jpeg = scaled.encode_jpeg(quality)?;
        let seq = self.frame_seq.fetch_add(1, Ordering::Relaxed);
        let frame = ScreenFrame {
            seq,
            width: orig_w,
            height: orig_h,
            jpeg,
            captured_at_ms: rgba.captured_at_ms,
            masked: rgba.masked,
        };
        if let Ok(mut slot) = self.last_rgba.lock() {
            *slot = Some(rgba);
        }
        Ok(frame)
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
            .handle
            .lock()
            .map_err(|_| "DirectDesktop mutex poisoned".to_string())?;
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
        let scaled = downscale_frame_max_edge(&rgba, 1024)?;
        let jpeg = scaled.encode_jpeg(quality)?;
        let seq = self.frame_seq.fetch_add(1, Ordering::Relaxed);
        let frame = ScreenFrame {
            seq,
            width: orig_w,
            height: orig_h,
            jpeg,
            captured_at_ms: rgba.captured_at_ms,
            masked: rgba.masked,
        };
        if let Ok(mut slot) = self.last_rgba.lock() {
            *slot = Some(rgba);
        }
        Ok(Some((frame, ratio)))
    }

    /// Dispatches one parsed [`ActionCommand`] synchronously through `DirectDesktop`.
    pub fn execute_sync(&self, cmd: &ActionCommand, frame_size: (u32, u32)) -> ActionResult {
        let started = Instant::now();
        if self.dry_run
            || matches!(
                cmd,
                ActionCommand::Say { .. }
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
                let Ok(mut desk) = self.handle.lock() else {
                    return ActionResult {
                        command: cmd.clone(),
                        ok: false,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                        simulated: false,
                        detail: Some("DirectDesktop mutex poisoned".to_string()),
                    };
                };
                match cmd {
                    ActionCommand::Click { x, y } => {
                        desk.click_at(norm_to_pixel(*x, w), norm_to_pixel(*y, h))
                    }
                    ActionCommand::DoubleClick { x, y } => desk.step(
                        "desktop.click",
                        json!({
                            "at": { "x": norm_to_pixel(*x, w), "y": norm_to_pixel(*y, h) },
                            "button": "double"
                        }),
                    ),
                    ActionCommand::RightClick { x, y } => desk.step(
                        "desktop.click",
                        json!({
                            "at": { "x": norm_to_pixel(*x, w), "y": norm_to_pixel(*y, h) },
                            "button": "right"
                        }),
                    ),
                    ActionCommand::Move { x, y } => {
                        desk.hover_at(norm_to_pixel(*x, w), norm_to_pixel(*y, h))
                    }
                    ActionCommand::Drag { x1, y1, x2, y2 } => desk.drag(
                        (norm_to_pixel(*x1, w), norm_to_pixel(*y1, h)),
                        (norm_to_pixel(*x2, w), norm_to_pixel(*y2, h)),
                        12,
                        220,
                    ),
                    ActionCommand::MouseDown { x, y, button } => {
                        let at = x
                            .zip(*y)
                            .map(|(px, py)| (norm_to_pixel(px, w), norm_to_pixel(py, h)));
                        desk.mouse_down(at, parse_drag_button(button))
                    }
                    ActionCommand::MouseUp { x, y, button } => {
                        let at = x
                            .zip(*y)
                            .map(|(px, py)| (norm_to_pixel(px, w), norm_to_pixel(py, h)));
                        desk.mouse_up(at, parse_drag_button(button))
                    }
                    ActionCommand::MovePath {
                        points,
                        duration_ms,
                        smooth,
                    } => {
                        let pts: Vec<(i32, i32)> = points
                            .iter()
                            .map(|(px, py)| (norm_to_pixel(*px, w), norm_to_pixel(*py, h)))
                            .collect();
                        desk.move_path(&pts, 8, *duration_ms, *smooth)
                    }
                    ActionCommand::Scroll {
                        x,
                        y,
                        delta_x,
                        delta_y,
                    } => desk.scroll(
                        Some((norm_to_pixel(*x, w), norm_to_pixel(*y, h))),
                        Some(*delta_x),
                        Some(*delta_y),
                    ),
                    ActionCommand::Type { text } => {
                        desk.step("desktop.type", json!({ "text": text }))
                    }
                    ActionCommand::Hotkey { keys } => desk.press(keys),
                    ActionCommand::KeyDown { key } => desk.key_down(key),
                    ActionCommand::KeyUp { key } => desk.key_up(key),
                    ActionCommand::OpenApp { name } => {
                        #[cfg(windows)]
                        let r = {
                            let target = map_windows_app_alias(name);
                            std::process::Command::new("cmd")
                                .args(["/C", "start", "", target])
                                .spawn()
                                .map(|_| json!({ "launched": target }))
                                .map_err(|e| {
                                    do_anything::sdk::SdkError::InvalidCase(format!(
                                        "failed to launch `{target}`: {e}"
                                    ))
                                })
                        };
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
                        let r = desk.step(
                            "desktop.launch",
                            json!({ "command": "cmd", "args": ["/C", "start", "", url] }),
                        );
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
                    _ => Ok(json!({ "ok": true })),
                }
                .map_err(|e| format!("{e:?}"))
            }
        };

        match res {
            Ok(_) => ActionResult {
                command: cmd.clone(),
                ok: true,
                elapsed_ms: started.elapsed().as_millis() as u64,
                simulated: false,
                detail: None,
            },
            Err(msg) => ActionResult {
                command: cmd.clone(),
                ok: false,
                elapsed_ms: started.elapsed().as_millis() as u64,
                simulated: false,
                detail: Some(msg),
            },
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
        "notepad" | "记事本" => "notepad",
        "calculator" | "calc" | "计算器" => "calc",
        "chrome" | "google chrome" => "chrome",
        "edge" | "microsoft edge" => "msedge",
        "explorer" | "文件资源管理器" => "explorer",
        "terminal" | "wt" | "终端" => "wt",
        _ => raw.trim(),
    }
}
