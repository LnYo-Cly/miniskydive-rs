//! Append-only shared KV-cache multimodal memory and on-disk timestamped history archive.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::config::ContextConfig;
use crate::types::{ScreenFrame, now_ms};

/// One timestamped turn in the append-only conversation memory.
#[derive(Debug, Clone)]
pub struct MemoryTurn {
    pub role: String,
    pub text: String,
    pub frame: Option<ScreenFrame>,
    pub ts_ms: u64,
}

/// Snapshot of memory utilization exposed via `GET /v1/context`.
#[derive(Debug, Clone, Serialize)]
pub struct MemoryStats {
    pub session_id: String,
    pub turns: usize,
    pub estimated_tokens: usize,
    pub max_tokens: usize,
    pub frames_archived: usize,
}

/// Append-only multimodal context manager with token-budget rollover compaction
/// and persistent `runs/<session_id>/history.txt` + `frames/` archive.
pub struct SharedMemory {
    session_id: String,
    cfg: ContextConfig,
    turns: Vec<MemoryTurn>,
    session_dir: PathBuf,
    frames_archived: usize,
}

impl SharedMemory {
    /// Creates a new session memory backed by `<runs_dir>/<session_id>/`.
    pub fn new(session_id: String, cfg: ContextConfig) -> Self {
        let session_dir = Path::new(&cfg.runs_dir).join(&session_id);
        let _ = fs::create_dir_all(session_dir.join("frames"));
        Self {
            session_id,
            cfg,
            turns: Vec::new(),
            session_dir,
            frames_archived: 0,
        }
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn turns(&self) -> &[MemoryTurn] {
        &self.turns
    }

    /// Appends a timestamped turn, archives its JPEG frame if present, and compacts if over budget.
    pub fn append(&mut self, role: &str, text: impl Into<String>, frame: Option<ScreenFrame>) {
        let ts_ms = now_ms();
        let text = text.into();
        if let Some(f) = &frame {
            let fname = format!("frame_{}_{}.jpg", f.seq, f.captured_at_ms);
            let path = self.session_dir.join("frames").join(fname);
            if fs::write(&path, &f.jpeg).is_ok() {
                self.frames_archived += 1;
            }
        }
        self.append_history_line(ts_ms, role, &text, frame.is_some());
        self.turns.push(MemoryTurn {
            role: role.to_string(),
            text,
            frame,
            ts_ms,
        });
        self.maybe_compact();
    }

    /// Estimates token usage across text and attached screenshots.
    pub fn estimated_tokens(&self) -> usize {
        self.turns
            .iter()
            .map(|t| {
                let text_toks = (t.text.len() / 4).max(1);
                let img_toks = if t.frame.is_some() {
                    self.cfg.image_token_estimate
                } else {
                    0
                };
                text_toks + img_toks
            })
            .sum()
    }

    /// Clears in-memory turns while leaving the on-disk archive intact.
    pub fn clear(&mut self) {
        self.turns.clear();
    }

    /// Returns memory statistics for `/v1/context`.
    pub fn stats(&self) -> MemoryStats {
        MemoryStats {
            session_id: self.session_id.clone(),
            turns: self.turns.len(),
            estimated_tokens: self.estimated_tokens(),
            max_tokens: self.cfg.max_tokens,
            frames_archived: self.frames_archived,
        }
    }

    /// Reads the tail of `history.txt` for `/v1/history`.
    pub fn history_tail(&self, max_lines: usize) -> String {
        let path = self.session_dir.join("history.txt");
        let Ok(raw) = fs::read_to_string(path) else {
            return String::new();
        };
        let lines: Vec<&str> = raw.lines().collect();
        let start = lines.len().saturating_sub(max_lines);
        lines[start..].join("\n")
    }

    /// Searches archived `history.txt` by optional keyword or 1-based line range `[start_line..=end_line]`,
    /// enabling Slow Planner long-horizon memory recall even after turns were compacted out of RAM.
    pub fn recall_history(
        &self,
        query: Option<&str>,
        start_line: Option<usize>,
        end_line: Option<usize>,
        max_lines: usize,
    ) -> String {
        let path = self.session_dir.join("history.txt");
        let Ok(raw) = fs::read_to_string(path) else {
            return "No archived history yet.".to_string();
        };
        let all: Vec<&str> = raw.lines().collect();
        if all.is_empty() {
            return "Archived history is empty.".to_string();
        }
        let q = query
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let lo = start_line.unwrap_or(1).max(1);
        let hi = end_line.unwrap_or(all.len()).min(all.len());
        let mut matched: Vec<String> = Vec::new();
        for (idx, line) in all.iter().enumerate() {
            let line_no = idx + 1;
            if line_no < lo || line_no > hi {
                continue;
            }
            if let Some(ref needle) = q
                && !line.to_ascii_lowercase().contains(needle)
            {
                continue;
            }
            matched.push(format!("L{line_no}: {line}"));
        }
        if matched.is_empty() {
            return format!(
                "No history lines matched (total archived lines: {}).",
                all.len()
            );
        }
        let limit = max_lines.clamp(1, 80);
        let start = matched.len().saturating_sub(limit);
        let mut out = format!(
            "Recalled {}/{} lines (total archived: {}):\n{}",
            matched.len() - start,
            matched.len(),
            all.len(),
            matched[start..].join("\n")
        );
        if out.len() > 6000 {
            let mut cut = 6000;
            while !out.is_char_boundary(cut) && cut > 0 {
                cut -= 1;
            }
            out.truncate(cut);
            out.push_str("\n...[truncated]");
        }
        out
    }

    fn maybe_compact(&mut self) {
        let high_water = ((self
            .cfg
            .max_tokens
            .saturating_sub(self.cfg.reserve_output_tokens)) as f64
            * self.cfg.evict_high_ratio) as usize;
        if self.estimated_tokens() < high_water || self.turns.len() <= 4 {
            return;
        }
        let target = ((self
            .cfg
            .max_tokens
            .saturating_sub(self.cfg.reserve_output_tokens)) as f64
            * self.cfg.evict_target_ratio) as usize;
        let mut compacted_lines = Vec::new();
        while self.turns.len() > 2 && self.estimated_tokens() > target {
            let evicted = self.turns.remove(0);
            compacted_lines.push(format!(
                "- [{}] ({}): {}",
                evicted.ts_ms, evicted.role, evicted.text
            ));
        }
        if !compacted_lines.is_empty() {
            let summary = format!(
                "[Compacted earlier computer memory]\n{}",
                compacted_lines.join("\n")
            );
            self.turns.insert(
                0,
                MemoryTurn {
                    role: "user".to_string(),
                    text: summary,
                    frame: None,
                    ts_ms: now_ms(),
                },
            );
        }
    }

    fn append_history_line(&self, ts_ms: u64, role: &str, text: &str, has_frame: bool) {
        let path = self.session_dir.join("history.txt");
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
            let img = if has_frame { " [img]" } else { "" };
            let one_line = text.replace('\n', " ");
            let _ = writeln!(f, "[{ts_ms}] ({role}){img}: {one_line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compacts_when_exceeding_token_budget() {
        let tmp = std::env::temp_dir().join(format!("msd-mem-test-{}", now_ms()));
        let cfg = ContextConfig {
            max_tokens: 1000,
            reserve_output_tokens: 100,
            evict_high_ratio: 0.5,
            evict_target_ratio: 0.3,
            image_token_estimate: 200,
            runs_dir: tmp.to_string_lossy().into_owned(),
        };
        let mut mem = SharedMemory::new("test_sess".to_string(), cfg);
        for i in 0..8 {
            mem.append("user", format!("step {i} {}", "x".repeat(400)), None);
        }
        assert!(mem.turns().len() < 8);
        assert!(mem.turns()[0].text.contains("Compacted earlier"));
        let recalled = mem.recall_history(Some("step 0"), None, None, 10);
        assert!(recalled.contains("step 0"));
        let _ = fs::remove_dir_all(tmp);
    }
}
