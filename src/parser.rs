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
            for seg in split_semicolon_commands(&line) {
                if let Some(cmd) = parse_action_line(&seg) {
                    out.push((seg, cmd));
                }
            }
        }
        out
    }

    /// Flushes any trailing partial line when the stream ends.
    pub fn finish(&mut self) -> Vec<(String, ActionCommand)> {
        let rest = std::mem::take(&mut self.buffer);
        let mut out = Vec::new();
        for seg in split_semicolon_commands(&rest) {
            if let Some(cmd) = parse_action_line(&seg) {
                out.push((seg, cmd));
            }
        }
        out
    }
}

/// Splits a single output line on unquoted `;` delimiters so even if a model chains multiple
/// commands on one line (`click 100 200 ; wait 300 ; type "a;b"`), every command is parsed
/// cleanly while semicolons inside quotes are preserved verbatim.
pub fn split_semicolon_commands(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quote: Option<char> = None;
    let mut escaped = false;
    for ch in line.chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quote.is_some() {
            cur.push(ch);
            escaped = true;
            continue;
        }
        let norm_q = match ch {
            '\u{201c}' | '\u{201d}' | '\u{201e}' => '"',
            '\u{2018}' | '\u{2019}' => '\'',
            other => other,
        };
        if let Some(q) = in_quote {
            cur.push(ch);
            if norm_q == q {
                in_quote = None;
            }
        } else if norm_q == '"' || norm_q == '\'' {
            in_quote = Some(norm_q);
            cur.push(ch);
        } else if ch == ';' {
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    let trimmed = cur.trim();
    if !trimmed.is_empty() {
        out.push(trimmed.to_string());
    }
    out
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

struct OverlayKv {
    has_color: bool,
    color: String,
    width: Option<f64>,
    ttl_ms: Option<u64>,
}

fn map_named_ink_color(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "coral" | "red" => "#fb7185".to_string(),
        "rose" | "pink" => "#f472b6".to_string(),
        "amber" | "orange" => "#f59e0b".to_string(),
        "gold" | "yellow" => "#facc15".to_string(),
        "sky" | "cyan" | "blue" => "#38bdf8".to_string(),
        "mint" | "green" | "emerald" => "#34d399".to_string(),
        "violet" | "purple" => "#a855f7".to_string(),
        "white" => "#f8fafc".to_string(),
        "ink" | "black" => "#0f172a".to_string(),
        other => other.to_string(),
    }
}

fn parse_overlay_kv(tokens: &[&str]) -> OverlayKv {
    let mut out = OverlayKv {
        has_color: false,
        color: "#38bdf8".to_string(),
        width: None,
        ttl_ms: None,
    };
    for tok in tokens {
        let Some((k, v)) = tok.split_once('=') else {
            continue;
        };
        let val = v.trim_matches(|c| matches!(c, '"' | '\'' | ','));
        match k.trim().to_ascii_lowercase().as_str() {
            "color" => {
                out.has_color = true;
                out.color = map_named_ink_color(val);
            }
            "width" => {
                if let Ok(w) = val.parse::<f64>() {
                    out.width = Some(w.clamp(1.5, 48.0));
                }
            }
            "ttl" | "ttl_ms" => {
                if let Ok(ms) = val.parse::<u64>() {
                    out.ttl_ms = Some(ms.clamp(800, 30_000));
                }
            }
            _ => {}
        }
    }
    out
}

fn take_leading_xy(rest: &str) -> Option<(i32, i32, &str)> {
    let s1 = rest.trim_start();
    let idx1 = s1.find(char::is_whitespace)?;
    let raw_x = &s1[..idx1];
    let s2 = s1[idx1..].trim_start();
    let (raw_y, tail) = match s2.find(char::is_whitespace) {
        Some(idx2) => (&s2[..idx2], s2[idx2..].trim_start()),
        None => (s2, ""),
    };
    let (x, y) = parse_xy(raw_x, raw_y)?;
    Some((x, y, tail))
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
        "stroke" => {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            let numeric: Vec<&str> = toks.into_iter().take_while(|t| !t.contains('=')).collect();
            if numeric.len() < 4 || !numeric.len().is_multiple_of(2) {
                return None;
            }
            let mut points = Vec::with_capacity(numeric.len() / 2);
            for chunk in numeric.as_chunks::<2>().0 {
                points.push(parse_xy(chunk[0], chunk[1])?);
            }
            Some(ActionCommand::Stroke { points })
        }
        "circle" => {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            let numeric: Vec<&str> = toks
                .iter()
                .copied()
                .take_while(|t| !t.contains('='))
                .collect();
            let opts = parse_overlay_kv(&toks[numeric.len()..]);
            let (cx, cy) = parse_xy(numeric.first()?, numeric.get(1)?)?;
            let r: i32 = numeric.get(2)?.parse::<f64>().ok()?.round().max(2.0) as i32;
            if opts.has_color {
                return Some(ActionCommand::Overlay {
                    kind: "circle".to_string(),
                    payload: json!({
                        "cx": cx,
                        "cy": cy,
                        "r": r,
                        "color": opts.color,
                        "width": opts.width.unwrap_or(5.0),
                        "ttl_ms": opts.ttl_ms.unwrap_or(5500),
                    }),
                });
            }
            let segments: u32 = numeric
                .get(3)
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(36)
                .clamp(12, 72);
            Some(ActionCommand::Circle {
                cx,
                cy,
                r,
                segments,
            })
        }
        "ellipse" => {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            let numeric: Vec<&str> = toks
                .iter()
                .copied()
                .take_while(|t| !t.contains('='))
                .collect();
            let opts = parse_overlay_kv(&toks[numeric.len()..]);
            let (cx, cy) = parse_xy(numeric.first()?, numeric.get(1)?)?;
            let rx: i32 = numeric.get(2)?.parse::<f64>().ok()?.round().max(2.0) as i32;
            let ry: i32 = numeric.get(3)?.parse::<f64>().ok()?.round().max(2.0) as i32;
            let angle_deg: f64 = numeric
                .get(4)
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.0);
            if opts.has_color {
                return Some(ActionCommand::Overlay {
                    kind: "ellipse".to_string(),
                    payload: json!({
                        "cx": cx,
                        "cy": cy,
                        "rx": rx,
                        "ry": ry,
                        "angle_deg": angle_deg,
                        "color": opts.color,
                        "width": opts.width.unwrap_or(5.0),
                        "ttl_ms": opts.ttl_ms.unwrap_or(5500),
                    }),
                });
            }
            Some(ActionCommand::Ellipse {
                cx,
                cy,
                rx,
                ry,
                angle_deg,
                segments: 36,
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
        "maximize" | "maximize_window" | "fullscreen_window" => Some(ActionCommand::MaximizeWindow),
        "minimize" | "minimize_window" => Some(ActionCommand::MinimizeWindow),
        "restore" | "restore_window" | "unmaximize" => Some(ActionCommand::RestoreWindow),
        "say" | "reply" | "answer" | "speak" => {
            let text = unquote(rest);
            if text.is_empty() {
                return None;
            }
            Some(ActionCommand::Say { text })
        }
        "callout" | "caption" | "label" => {
            let (x, y, after) = take_leading_xy(rest)?;
            let text = unquote(after);
            if text.is_empty() {
                return None;
            }
            Some(ActionCommand::Callout {
                x,
                y,
                title: "MiniSkydive".to_string(),
                text,
                duration_ms: 12_000,
            })
        }
        "highlight" | "box" | "mark" => {
            let (x1, y1, rest1) = take_leading_xy(rest)?;
            let (x2, y2, rest2) = take_leading_xy(rest1)?;
            let label = unquote(rest2);
            Some(ActionCommand::Highlight {
                x1: x1.min(x2),
                y1: y1.min(y2),
                x2: x1.max(x2),
                y2: y1.max(y2),
                label,
                color: "#38bdf8".to_string(),
            })
        }
        "clear" | "clear_ink" => Some(ActionCommand::ClearInk),
        "escalate" => Some(ActionCommand::Escalate {
            reason: unquote(rest),
        }),
        "pen" | "marker" => {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            let numeric: Vec<&str> = toks
                .iter()
                .copied()
                .take_while(|t| !t.contains('='))
                .collect();
            if numeric.len() < 4 || !numeric.len().is_multiple_of(2) {
                return None;
            }
            let mut pts = Vec::with_capacity(numeric.len() / 2);
            for chunk in numeric.as_chunks::<2>().0 {
                let (px, py) = parse_xy(chunk[0], chunk[1])?;
                pts.push(json!([px, py]));
            }
            let opts = parse_overlay_kv(&toks[numeric.len()..]);
            let default_w = if verb == "marker" { 18.0 } else { 5.0 };
            let default_color = if verb == "marker" {
                "#fbbf24"
            } else {
                "#38bdf8"
            };
            Some(ActionCommand::Overlay {
                kind: verb,
                payload: json!({
                    "points": pts,
                    "color": if opts.has_color { opts.color } else { default_color.to_string() },
                    "width": opts.width.unwrap_or(default_w),
                    "ttl_ms": opts.ttl_ms.unwrap_or(5500),
                }),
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
    fn splits_chained_semicolon_commands_while_preserving_quoted_semicolons() {
        let mut p = LineActionParser::new();
        let mut cmds =
            p.push_delta("click 637 119 ; wait 300 ; type \"脱缰凯;测试\" ; hotkey \"Enter\"\n");
        cmds.extend(p.finish());
        assert_eq!(cmds.len(), 4);
        assert_eq!(cmds[0].1, ActionCommand::Click { x: 637, y: 119 });
        assert_eq!(cmds[1].1, ActionCommand::Wait { ms: 300 });
        assert_eq!(
            cmds[2].1,
            ActionCommand::Type {
                text: "脱缰凯;测试".to_string()
            }
        );
        assert_eq!(
            cmds[3].1,
            ActionCommand::Hotkey {
                keys: "Enter".to_string()
            }
        );
    }

    #[test]
    fn parses_callout_highlight_and_clear_ink_commands() {
        assert_eq!(
            parse_action_line("callout 420 260 \"这里点击进入作者主页\""),
            Some(ActionCommand::Callout {
                x: 420,
                y: 260,
                title: "MiniSkydive".to_string(),
                text: "这里点击进入作者主页".to_string(),
                duration_ms: 12_000,
            })
        );
        assert_eq!(
            parse_action_line("highlight 100 200 380 260 \"搜索框\""),
            Some(ActionCommand::Highlight {
                x1: 100,
                y1: 200,
                x2: 380,
                y2: 260,
                label: "搜索框".to_string(),
                color: "#38bdf8".to_string(),
            })
        );
        assert_eq!(
            parse_action_line("clear_ink"),
            Some(ActionCommand::ClearInk)
        );
        assert_eq!(
            parse_action_line("escalate \"inspect local git log via bash\""),
            Some(ActionCommand::Escalate {
                reason: "inspect local git log via bash".to_string()
            })
        );
        let pen = parse_action_line("pen 100 100 200 150 300 120 color=coral width=6 ttl=4000")
            .expect("pen overlay");
        match pen {
            ActionCommand::Overlay { kind, payload } => {
                assert_eq!(kind, "pen");
                assert_eq!(payload["color"], "#fb7185");
                assert_eq!(payload["width"], 6.0);
                assert_eq!(payload["ttl_ms"], 4000);
                assert_eq!(payload["points"].as_array().map(Vec::len), Some(3));
            }
            other => panic!("unexpected: {other:?}"),
        }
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
