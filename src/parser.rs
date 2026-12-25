//! Streaming line-by-line action parser for the 0..1000 normalized coordinate grid.
//!
//! Parses commands as soon as each `\n` arrives during SSE or Realtime WS token streaming,
//! enabling sub-second first-action execution without waiting for full response completion.

use serde_json::json;

use crate::types::ActionCommand;

/// Stateful line buffer fed incrementally with streamed token deltas.
#[derive(Debug, Default)]
pub struct LineActionParser {
    buffer: String,
}

impl LineActionParser {
    /// Creates an empty streaming parser.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a streamed text delta and returns all newly completed `(raw_line, ActionCommand)` pairs.
    pub fn push_delta(&mut self, delta: &str) -> Vec<(String, ActionCommand)> {
        self.buffer.push_str(delta);
        let mut out = Vec::new();
        while let Some(pos) = self.buffer.find('\n') {
            let line = self.buffer[..pos].to_string();
            self.buffer.drain(..=pos);
            if let Some(cmd) = parse_action_line(&line) {
                out.push((line.trim().to_string(), cmd));
            }
        }
        out
    }

    /// Flushes any trailing partial line when the stream ends.
    pub fn finish(&mut self) -> Option<(String, ActionCommand)> {
        let rest = std::mem::take(&mut self.buffer);
        let trimmed = rest.trim().to_string();
        parse_action_line(&trimmed).map(|cmd| (trimmed, cmd))
    }
}

fn clean_line(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    // Normalize smart quotes to ASCII quotes.
    for (from, to) in [
        ('\u{201c}', '"'),
        ('\u{201d}', '"'),
        ('\u{201e}', '"'),
        ('\u{2018}', '\''),
        ('\u{2019}', '\''),
    ] {
        s = s.replace(from, &to.to_string());
    }
    // Strip leading markdown bullets, numbered prefixes, or inline code ticks.
    loop {
        let trimmed = s.trim_start();
        if let Some(rest) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .or_else(|| trimmed.strip_prefix("> "))
            .or_else(|| trimmed.strip_prefix('`'))
        {
            s = rest.to_string();
            continue;
        }
        break;
    }
    while s.ends_with('`') {
        s.pop();
        s = s.trim_end().to_string();
    }
    s.trim().to_string()
}

fn unquote(raw: &str) -> String {
    let t = raw.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        let inner = &t[1..t.len() - 1];
        return inner
            .replace("\\\"", "\"")
            .replace("\\'", "'")
            .replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace("\\\\", "\\");
    }
    t.to_string()
}

fn parse_xy(raw_x: &str, raw_y: &str) -> Option<(i32, i32)> {
    let sx = raw_x
        .trim()
        .trim_matches(|c| matches!(c, '(' | ')' | '[' | ']' | ','));
    let sy = raw_y
        .trim()
        .trim_matches(|c| matches!(c, '(' | ')' | '[' | ']' | ','));
    let mut fx: f64 = sx.parse().ok()?;
    let mut fy: f64 = sy.parse().ok()?;
    if !fx.is_finite() || !fy.is_finite() {
        return None;
    }
    // Support fractional 0..1 coordinates if emitted by a model.
    if sx.contains('.')
        && sy.contains('.')
        && (0.0..=1.0).contains(&fx)
        && (0.0..=1.0).contains(&fy)
    {
        fx *= 1000.0;
        fy *= 1000.0;
    }
    Some((
        fx.round().clamp(0.0, 10_000.0) as i32,
        fy.round().clamp(0.0, 10_000.0) as i32,
    ))
}

/// Parses one line of model output into a typed [`ActionCommand`].
pub fn parse_action_line(raw: &str) -> Option<ActionCommand> {
    let cleaned = clean_line(raw);
    if cleaned.is_empty() || cleaned.starts_with('#') || cleaned.starts_with("```") {
        return None;
    }

    let mut parts = cleaned.splitn(2, char::is_whitespace);
    let verb = parts.next()?.to_ascii_lowercase();
    let rest = parts.next().unwrap_or("").trim();

    match verb.as_str() {
        "click" => {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            let (x, y) = parse_xy(toks.first()?, toks.get(1)?)?;
            Some(ActionCommand::Click { x, y })
        }
        "double_click" | "dblclick" => {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            let (x, y) = parse_xy(toks.first()?, toks.get(1)?)?;
            Some(ActionCommand::DoubleClick { x, y })
        }
        "right_click" => {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            let (x, y) = parse_xy(toks.first()?, toks.get(1)?)?;
            Some(ActionCommand::RightClick { x, y })
        }
        "move" | "hover" => {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            let (x, y) = parse_xy(toks.first()?, toks.get(1)?)?;
            Some(ActionCommand::Move { x, y })
        }
        "drag" => {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            let (x1, y1) = parse_xy(toks.first()?, toks.get(1)?)?;
            let (x2, y2) = parse_xy(toks.get(2)?, toks.get(3)?)?;
            Some(ActionCommand::Drag { x1, y1, x2, y2 })
        }
        "mouse_down" => {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            let (x, y, button) = if toks.len() >= 2 {
                let (x, y) = parse_xy(toks[0], toks[1])?;
                let btn = toks.get(2).copied().unwrap_or("left").to_ascii_lowercase();
                (Some(x), Some(y), btn)
            } else {
                let btn = toks.first().copied().unwrap_or("left").to_ascii_lowercase();
                (None, None, btn)
            };
            Some(ActionCommand::MouseDown { x, y, button })
        }
        "mouse_up" => {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            let (x, y, button) = if toks.len() >= 2 {
                let (x, y) = parse_xy(toks[0], toks[1])?;
                let btn = toks.get(2).copied().unwrap_or("left").to_ascii_lowercase();
                (Some(x), Some(y), btn)
            } else {
                let btn = toks.first().copied().unwrap_or("left").to_ascii_lowercase();
                (None, None, btn)
            };
            Some(ActionCommand::MouseUp { x, y, button })
        }
        "move_path" => {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            if toks.len() < 4 || !toks.len().is_multiple_of(2) {
                return None;
            }
            let mut points = Vec::with_capacity(toks.len() / 2);
            for chunk in toks.as_chunks::<2>().0 {
                points.push(parse_xy(chunk[0], chunk[1])?);
            }
            Some(ActionCommand::MovePath {
                points,
                duration_ms: 250,
                smooth: true,
            })
        }
        "scroll" => {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            let (x, y) = parse_xy(toks.first()?, toks.get(1)?)?;
            let (dx, dy) = if toks.len() >= 4 {
                (toks[2].parse().ok()?, toks[3].parse().ok()?)
            } else {
                (0.0, toks.get(2)?.parse().ok()?)
            };
            Some(ActionCommand::Scroll {
                x,
                y,
                delta_x: dx,
                delta_y: dy,
            })
        }
        "type" => {
            let text = unquote(rest);
            if text.is_empty() {
                return None;
            }
            Some(ActionCommand::Type { text })
        }
        "hotkey" | "press" => {
            let keys = unquote(rest);
            if keys.is_empty() {
                return None;
            }
            Some(ActionCommand::Hotkey { keys })
        }
        "key_down" => {
            let key = unquote(rest);
            if key.is_empty() {
                return None;
            }
            Some(ActionCommand::KeyDown { key })
        }
        "key_up" => {
            let key = unquote(rest);
            if key.is_empty() {
                return None;
            }
            Some(ActionCommand::KeyUp { key })
        }
        "wait" => {
            let ms: u64 = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or(500);
            Some(ActionCommand::Wait { ms: ms.min(30_000) })
        }
        "open_app" => {
            let name = unquote(rest);
            if name.is_empty() {
                return None;
            }
            Some(ActionCommand::OpenApp { name })
        }
        "open_url" => {
            let url = unquote(rest);
            if url.is_empty() {
                return None;
            }
            Some(ActionCommand::OpenUrl { url })
        }
        "say" | "reply" | "answer" | "speak" => {
            let text = unquote(rest);
            if text.is_empty() {
                return None;
            }
            Some(ActionCommand::Say { text })
        }
        "pen" | "marker" | "label" | "caption" | "clear" | "clear_ink" => {
            let kind = if verb == "clear_ink" {
                "clear".to_string()
            } else {
                verb
            };
            Some(ActionCommand::Overlay {
                kind,
                payload: json!({ "raw": rest }),
            })
        }
        "done" => Some(ActionCommand::Done {
            summary: unquote(rest),
        }),
        "noop" => Some(ActionCommand::Noop),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_streaming_deltas_line_by_line() {
        let mut p = LineActionParser::new();
        assert!(p.push_delta("click 500").is_empty());
        let cmds = p.push_delta(" 300\nsay \"Opening settings\"\ndone \"ok\"\n");
        assert_eq!(cmds.len(), 3);
        assert_eq!(cmds[0].1, ActionCommand::Click { x: 500, y: 300 });
        assert_eq!(
            cmds[1].1,
            ActionCommand::Say {
                text: "Opening settings".to_string()
            }
        );
        assert_eq!(
            cmds[2].1,
            ActionCommand::Done {
                summary: "ok".to_string()
            }
        );
    }

    #[test]
    fn parses_fractional_coords_and_realtime_split_inputs() {
        assert_eq!(
            parse_action_line("click 0.5 0.25"),
            Some(ActionCommand::Click { x: 500, y: 250 })
        );
        assert_eq!(
            parse_action_line("mouse_down 100 200 left"),
            Some(ActionCommand::MouseDown {
                x: Some(100),
                y: Some(200),
                button: "left".to_string()
            })
        );
        assert_eq!(
            parse_action_line("key_down Shift"),
            Some(ActionCommand::KeyDown {
                key: "Shift".to_string()
            })
        );
        assert_eq!(
            parse_action_line("move_path 100 100 200 150 300 100"),
            Some(ActionCommand::MovePath {
                points: vec![(100, 100), (200, 150), (300, 100)],
                duration_ms: 250,
                smooth: true,
            })
        );
    }
}
