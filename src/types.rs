//! Core data types shared across parser, executor, memory, LLM bridges, and `/v1/session`.

use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Returns current Unix epoch time in milliseconds.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis().min(u128::from(u64::MAX)) as u64)
        .unwrap_or(0)
}

/// Maps a normalized `0..=1000` model coordinate to a pixel coordinate in `0..size`.
pub fn norm_to_pixel(coord_1000: i32, size: u32) -> i32 {
    if size <= 1 {
        return 0;
    }
    let clamped = coord_1000.clamp(0, 1000) as f64;
    ((clamped / 1000.0) * f64::from(size - 1)).round() as i32
}

/// Maps a model coordinate in either screenshot pixel space (`0..image_size`) or
/// normalized `0..1000` space into physical display pixel coordinates (`0..screen_size`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoordMode {
    /// Model emits exact pixel coordinates matching the sent screenshot (`image_w x image_h`).
    ImagePixel { image_w: u32, image_h: u32 },
    /// Model emits normalized `0..=1000` coordinates (used by cloud Realtime WS models).
    Norm1000,
}

impl CoordMode {
    pub fn map_x(self, coord: i32, screen_w: u32) -> i32 {
        if screen_w <= 1 {
            return 0;
        }
        match self {
            Self::Norm1000 => norm_to_pixel(coord, screen_w),
            Self::ImagePixel { image_w, .. } => {
                let src = image_w.max(1);
                let clamped = coord.clamp(0, src as i32) as f64;
                ((clamped / f64::from(src)) * f64::from(screen_w))
                    .round()
                    .clamp(0.0, f64::from(screen_w - 1)) as i32
            }
        }
    }

    pub fn map_y(self, coord: i32, screen_h: u32) -> i32 {
        if screen_h <= 1 {
            return 0;
        }
        match self {
            Self::Norm1000 => norm_to_pixel(coord, screen_h),
            Self::ImagePixel { image_h, .. } => {
                let src = image_h.max(1);
                let clamped = coord.clamp(0, src as i32) as f64;
                ((clamped / f64::from(src)) * f64::from(screen_h))
                    .round()
                    .clamp(0.0, f64::from(screen_h - 1)) as i32
            }
        }
    }

    pub fn map_radius(self, r: i32, screen_w: u32, screen_h: u32) -> i32 {
        let min_screen = screen_w.min(screen_h).max(1);
        match self {
            Self::Norm1000 => norm_to_pixel(r, min_screen).max(2),
            Self::ImagePixel { image_w, image_h } => {
                let min_img = image_w.min(image_h).max(1);
                ((f64::from(r.max(1)) / f64::from(min_img)) * f64::from(min_screen))
                    .round()
                    .max(2.0) as i32
            }
        }
    }
}

/// A captured JPEG screen frame held in memory.
#[derive(Debug, Clone)]
pub struct ScreenFrame {
    pub seq: u64,
    /// Physical desktop screen width in pixels.
    pub width: u32,
    /// Physical desktop screen height in pixels.
    pub height: u32,
    /// Encoded JPEG image width sent to the model (e.g. 1280 for 1080p screen).
    pub image_width: u32,
    /// Encoded JPEG image height sent to the model (e.g. 720 for 1080p screen).
    pub image_height: u32,
    pub jpeg: Vec<u8>,
    pub captured_at_ms: u64,
    pub masked: bool,
}

/// Structured desktop/overlay/speech command emitted line-by-line by the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "verb", rename_all = "snake_case")]
pub enum ActionCommand {
    Click {
        x: i32,
        y: i32,
    },
    DoubleClick {
        x: i32,
        y: i32,
    },
    RightClick {
        x: i32,
        y: i32,
    },
    Move {
        x: i32,
        y: i32,
    },
    Drag {
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
    },
    MouseDown {
        x: Option<i32>,
        y: Option<i32>,
        button: String,
    },
    MouseUp {
        x: Option<i32>,
        y: Option<i32>,
        button: String,
    },
    MovePath {
        points: Vec<(i32, i32)>,
        duration_ms: u64,
        smooth: bool,
    },
    Stroke {
        points: Vec<(i32, i32)>,
    },
    Circle {
        cx: i32,
        cy: i32,
        r: i32,
        segments: u32,
    },
    Ellipse {
        cx: i32,
        cy: i32,
        rx: i32,
        ry: i32,
        angle_deg: f64,
        segments: u32,
    },
    Scroll {
        x: i32,
        y: i32,
        delta_x: f64,
        delta_y: f64,
    },
    Type {
        text: String,
    },
    Hotkey {
        keys: String,
    },
    KeyDown {
        key: String,
    },
    KeyUp {
        key: String,
    },
    Wait {
        ms: u64,
    },
    OpenApp {
        name: String,
    },
    OpenUrl {
        url: String,
    },
    MaximizeWindow,
    MinimizeWindow,
    RestoreWindow,
    Say {
        text: String,
    },
    Callout {
        x: i32,
        y: i32,
        title: String,
        text: String,
        duration_ms: u64,
    },
    Highlight {
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
        label: String,
        color: String,
    },
    ClearInk,
    Escalate {
        reason: String,
    },
    Overlay {
        kind: String,
        payload: Value,
    },
    Done {
        summary: String,
    },
    Noop,
}

impl ActionCommand {
    /// Returns true if this command is safe to dispatch speculatively before the user finishes speaking.
    pub fn is_early_partial_safe(&self) -> bool {
        matches!(
            self,
            Self::Say { .. }
                | Self::Callout { .. }
                | Self::Highlight { .. }
                | Self::ClearInk
                | Self::Overlay { .. }
                | Self::Move { .. }
                | Self::Scroll { .. }
                | Self::OpenApp { .. }
                | Self::OpenUrl { .. }
                | Self::MaximizeWindow
                | Self::Wait { .. }
                | Self::Noop
        )
    }

    /// Returns true if this command terminates the current fast burst.
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Done { .. } | Self::Noop | Self::Escalate { .. })
    }
}

/// Result of executing one [`ActionCommand`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionResult {
    pub command: ActionCommand,
    pub ok: bool,
    pub elapsed_ms: u64,
    pub simulated: bool,
    pub detail: Option<String>,
}

/// Structured post-action reflection decision returned by the slow-thinking model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReflectionDecision {
    pub task_completed: bool,
    pub should_continue: bool,
    #[serde(default)]
    pub next_action_plan: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub recall_range: Option<(u64, u64)>,
}

/// Live events broadcast to `/v1/stream`, `/v1/session`, and CLI subscribers.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EngineEvent {
    #[serde(rename = "task.started")]
    TaskStarted {
        task_id: String,
        instruction: String,
    },
    #[serde(rename = "action.emit")]
    ActionEmit {
        task_id: String,
        raw_line: String,
        command: ActionCommand,
    },
    #[serde(rename = "action.result")]
    ActionResult {
        task_id: String,
        result: ActionResult,
    },
    #[serde(rename = "say")]
    Say { text: String },
    #[serde(rename = "ink.draw")]
    InkDraw { kind: String, payload: Value },
    #[serde(rename = "reflection.started")]
    ReflectionStarted { task_id: String },
    #[serde(rename = "reflection.json")]
    ReflectionJson {
        task_id: String,
        decision: ReflectionDecision,
    },
    #[serde(rename = "task.completed")]
    TaskCompleted { task_id: String, summary: String },
    #[serde(rename = "task.stopped")]
    TaskStopped { task_id: String, reason: String },
    #[serde(rename = "screen.changed")]
    ScreenChanged { seq: u64, changed_ratio: f64 },
    #[serde(rename = "audio.level")]
    AudioLevel { dbfs: f64, speaking: bool },
    #[serde(rename = "audio.partial")]
    AudioPartial { text: String },
    #[serde(rename = "audio.transcript")]
    AudioTranscript { text: String },
    #[serde(rename = "error")]
    Error { message: String },
}
