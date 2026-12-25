//! Zero-unsafe global `Esc` emergency-stop monitor.
//!
//! - Single `Esc` press: cancels any active agent task and `DirectDesktop` gesture immediately.
//! - Double `Esc` within 450 ms: toggles 7x24 listening/watching pause state.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Event emitted by the global `Esc` hotkey monitor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EscSignal {
    /// Single press: stop active task immediately.
    StopTask,
    /// Double press within 450 ms: toggle background listening pause.
    TogglePause,
}

/// Handle stopping the background Esc monitor thread cleanly on drop.
pub struct EscMonitorHandle {
    stop: Arc<AtomicBool>,
}

impl Drop for EscMonitorHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
    }
}

/// Pure edge-detection state machine mapping polled key state to [`EscSignal`].
#[derive(Debug, Default)]
pub struct EscDetector {
    was_down: bool,
    last_press: Option<Instant>,
}

impl EscDetector {
    pub fn poll(&mut self, is_down: bool, now: Instant) -> Option<EscSignal> {
        let rising = is_down && !self.was_down;
        self.was_down = is_down;
        if !rising {
            return None;
        }
        if let Some(prev) = self.last_press
            && now.duration_since(prev) <= Duration::from_millis(450)
        {
            self.last_press = None;
            return Some(EscSignal::TogglePause);
        }
        self.last_press = Some(now);
        Some(EscSignal::StopTask)
    }
}

/// Starts a background polling monitor (20 ms cadence) that invokes `on_signal` on `Esc` presses.
pub fn spawn_esc_monitor<F>(mut on_signal: F) -> EscMonitorHandle
where
    F: FnMut(EscSignal) + Send + 'static,
{
    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);

    let _ = std::thread::Builder::new()
        .name("miniskydive-esc".to_string())
        .spawn(move || {
            let mut detector = EscDetector::default();
            #[cfg(target_os = "linux")]
            let x11_conn = x11rb::connect(None).ok();

            while !stop_flag.load(Ordering::Acquire) {
                #[cfg(windows)]
                let pressed = is_windows_esc_down();
                #[cfg(target_os = "linux")]
                let pressed = x11_conn
                    .as_ref()
                    .is_some_and(|(conn, _)| is_linux_esc_down(conn));
                #[cfg(not(any(windows, target_os = "linux")))]
                let pressed = false;

                if let Some(sig) = detector.poll(pressed, Instant::now()) {
                    on_signal(sig);
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        });

    EscMonitorHandle { stop }
}

#[cfg(windows)]
fn is_windows_esc_down() -> bool {
    winsafe::GetAsyncKeyState(winsafe::co::VK::ESCAPE)
}

#[cfg(target_os = "linux")]
fn is_linux_esc_down(conn: &impl x11rb::protocol::xproto::ConnectionExt) -> bool {
    // Standard X11 Escape keycode is 9 (byte 1, bit 1).
    let Ok(cookie) = conn.query_keymap() else {
        return false;
    };
    let Ok(reply) = cookie.reply() else {
        return false;
    };
    (reply.keys[1] & (1 << 1)) != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_single_and_double_esc_presses() {
        let mut d = EscDetector::default();
        let t0 = Instant::now();
        assert_eq!(d.poll(false, t0), None);
        assert_eq!(
            d.poll(true, t0 + Duration::from_millis(10)),
            Some(EscSignal::StopTask)
        );
        // Holding key down does not retrigger.
        assert_eq!(d.poll(true, t0 + Duration::from_millis(30)), None);
        assert_eq!(d.poll(false, t0 + Duration::from_millis(50)), None);
        // Second press within 450 ms triggers TogglePause.
        assert_eq!(
            d.poll(true, t0 + Duration::from_millis(200)),
            Some(EscSignal::TogglePause)
        );
    }
}
