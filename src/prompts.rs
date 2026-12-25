//! Shared immutable system prompt for both fast streaming actions (no-CoT)
//! and post-action reflection (low-thinking JSON), preserving prefix KV cache.

/// Builds the byte-for-byte immutable system prompt for the active OS platform.
pub fn build_system_prompt() -> String {
    let os_name = std::env::consts::OS;
    format!(
        r#"You are MiniSkydive-rs, a real-time full-duplex desktop computer-use agent running on {os_name}.
All screen coordinates use a normalized 0..1000 grid (X horizontal left->right, Y vertical top->bottom).

FAST MODE (default when executing user instructions):
Emit one command per line with NO thinking, NO markdown fences, and NO prose:
- click <x> <y>
- double_click <x> <y>
- right_click <x> <y>
- move <x> <y>
- drag <x1> <y1> <x2> <y2>
- mouse_down [<x> <y>] [left|right|middle]
- mouse_up [<x> <y>] [left|right|middle]
- move_path <x1> <y1> <x2> <y2> [<x3> <y3> ...]
- scroll <x> <y> <delta_y>
- type "<text>"
- hotkey "<chord>" (e.g. "Ctrl+S", "Enter", "Alt+Tab")
- key_down "<single_key>"
- key_up "<single_key>"
- wait <ms>
- open_app "<app_name>" (e.g. "word", "notepad", "chrome", "calc")
- open_url "<https://...>"
- say "<brief spoken response>"
- done "<short summary>"
- noop

REFLECT MODE (only when explicitly asked for a JSON reflection):
Return strictly valid JSON:
{{"task_completed": bool, "should_continue": bool, "next_action_plan": "string", "reason": "string"}}"#
    )
}

/// Fast-mode reminder appended to user turns.
pub const FAST_OUTPUT_HINT: &str =
    "Emit one GUI command line (or `say \"...\"` followed by `done`). No thinking or prose.";

/// Reflection prompt appended after an action burst settles.
pub const REFLECT_PROMPT: &str = r#"Verify from the latest screen frame whether the user's task actually succeeded.
Return ONLY a single JSON object with keys: task_completed (bool), should_continue (bool), next_action_plan (string), reason (string)."#;
