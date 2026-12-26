//! Zero-latency speculative early-partial action planner ("话未说完抢跑").
//!
//! Dispatches strictly non-destructive, idempotent, or reversible preparation actions
//! (`Scroll`, `Move`, `OpenApp`, `OpenUrl`, `MaximizeWindow`) while the user is still
//! mid-sentence, saving an entire VLM round before the utterance even completes.

use crate::types::ActionCommand;

/// Result of speculative early-partial analysis on an in-progress speech transcript.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeculativeAction {
    /// Stable deduplication key for the current utterance so the same safe action runs once.
    pub key: &'static str,
    /// Human-readable line for telemetry and toast display.
    pub raw_line: String,
    /// Safe non-destructive command (`cmd.is_early_partial_safe() == true`).
    pub command: ActionCommand,
}

fn contains_negation_or_close(lower: &str) -> bool {
    [
        "别", "不要", "不用", "关闭", "关掉", "退出", "取消", "算了", "删除", "卸载", "don't",
        "do not", "close", "quit", "exit", "cancel", "delete",
    ]
    .iter()
    .any(|w| lower.contains(w))
}

/// Inspects a partial streaming transcript and optionally proposes a safe speculative action
/// to start scrolling, moving, maximizing, or opening/focusing a named app/site before the
/// user finishes speaking.
pub fn plan_early_partial(partial_text: &str) -> Option<SpeculativeAction> {
    let lower = partial_text.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return None;
    }

    // 1. Directional smooth scrolling (safe reversible viewport movement; DY>0 DOWN, DY<0 UP)
    if lower.contains("往下滚")
        || lower.contains("向下滚")
        || lower.contains("往下翻")
        || lower.contains("向下翻")
        || lower.contains("往下滑")
        || lower.contains("向下滑")
        || lower.contains("scroll down")
        || lower.contains("page down")
    {
        let cmd = ActionCommand::Scroll {
            x: 500,
            y: 500,
            delta_x: 0.0,
            delta_y: 360.0,
        };
        debug_assert!(cmd.is_early_partial_safe());
        return Some(SpeculativeAction {
            key: "scroll_down",
            raw_line: "scroll 500 500 0 360 (early)".to_string(),
            command: cmd,
        });
    }
    if lower.contains("往上滚")
        || lower.contains("向上滚")
        || lower.contains("往上翻")
        || lower.contains("向上翻")
        || lower.contains("往上滑")
        || lower.contains("向上滑")
        || lower.contains("scroll up")
        || lower.contains("page up")
    {
        let cmd = ActionCommand::Scroll {
            x: 500,
            y: 500,
            delta_x: 0.0,
            delta_y: -360.0,
        };
        debug_assert!(cmd.is_early_partial_safe());
        return Some(SpeculativeAction {
            key: "scroll_up",
            raw_line: "scroll 500 500 0 -360 (early)".to_string(),
            command: cmd,
        });
    }

    // 2. Safe, non-negated pre-launch / focus of common desktop apps mid-sentence.
    // Never speculatively call `open_url` here so we never spawn duplicate browser tabs
    // when the user already has that site open in an existing tab!
    if !contains_negation_or_close(&lower) {
        let open_intent = lower.contains("打开")
            || lower.contains("启动")
            || lower.contains("切到")
            || lower.contains("切换")
            || lower.contains("open ")
            || lower.contains("launch ");
        if open_intent {
            let apps: &[(&'static str, &[&str], &str)] = &[
                (
                    "app_paint",
                    &["画图", "画板", "paint", "mspaint"],
                    "mspaint",
                ),
                ("app_notepad", &["记事本", "备忘录", "notepad"], "notepad"),
                ("app_calc", &["计算器", "calc"], "calc"),
                ("app_chrome", &["谷歌浏览器", "chrome"], "chrome"),
                ("app_edge", &["edge", "浏览器", "a级浏览器"], "msedge"),
                ("app_wechat", &["微信", "wechat"], "wechat"),
                ("app_feishu", &["飞书", "feishu", "lark"], "feishu"),
                (
                    "app_explorer",
                    &["资源管理器", "文件夹", "explorer"],
                    "explorer",
                ),
                ("app_word", &["word", "文档"], "word"),
                ("app_excel", &["excel", "表格"], "excel"),
                ("app_ppt", &["powerpoint", "ppt"], "powerpoint"),
                ("app_terminal", &["终端", "命令行", "terminal"], "wt"),
                ("app_vscode", &["vscode", "vs code"], "code"),
            ];
            for &(key, cues, app_name) in apps {
                if cues.iter().any(|c| lower.contains(c)) {
                    let cmd = ActionCommand::OpenApp {
                        name: app_name.to_string(),
                    };
                    debug_assert!(cmd.is_early_partial_safe());
                    return Some(SpeculativeAction {
                        key,
                        raw_line: format!("open_app \"{app_name}\" (early)"),
                        command: cmd,
                    });
                }
            }
        }

        // 3. Idempotent window maximize mid-sentence (never un-maximizes).
        if lower.contains("最大化") || lower.contains("全屏") || lower.contains("maximize") {
            let cmd = ActionCommand::MaximizeWindow;
            debug_assert!(cmd.is_early_partial_safe());
            return Some(SpeculativeAction {
                key: "maximize_window",
                raw_line: "maximize_window (early)".to_string(),
                command: cmd,
            });
        }
    }

    // 4. Cursor pre-positioning toward screen regions (safe hover, never clicks)
    let region: Option<(&'static str, i32, i32)> = if lower.contains("左上")
        || lower.contains("top left")
        || lower.contains("top-left")
    {
        Some(("move_tl", 140, 140))
    } else if lower.contains("右上") || lower.contains("top right") || lower.contains("top-right")
    {
        Some(("move_tr", 860, 140))
    } else if lower.contains("左下")
        || lower.contains("bottom left")
        || lower.contains("bottom-left")
    {
        Some(("move_bl", 140, 860))
    } else if lower.contains("右下")
        || lower.contains("bottom right")
        || lower.contains("bottom-right")
    {
        Some(("move_br", 860, 860))
    } else if lower.contains("屏幕中间")
        || lower.contains("移到中间")
        || lower.contains("move to center")
    {
        Some(("move_center", 500, 500))
    } else {
        None
    };

    if let Some((key, x, y)) = region {
        let cmd = ActionCommand::Move { x, y };
        debug_assert!(cmd.is_early_partial_safe());
        return Some(SpeculativeAction {
            key,
            raw_line: format!("move {x} {y} (early)"),
            command: cmd,
        });
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_only_early_partial_safe_actions() {
        let down = plan_early_partial("帮我往下滚").expect("scroll down");
        assert!(down.command.is_early_partial_safe());
        assert_eq!(down.key, "scroll_down");

        let corner = plan_early_partial("把鼠标移到右上角").expect("move top right");
        assert!(corner.command.is_early_partial_safe());
        assert_eq!(corner.command, ActionCommand::Move { x: 860, y: 140 });

        let paint = plan_early_partial("帮我打开画图然后").expect("pre-launch paint");
        assert_eq!(
            paint.command,
            ActionCommand::OpenApp {
                name: "mspaint".to_string()
            }
        );

        // Speculative pre-open should focus browser without spawning duplicate website tabs.
        assert!(plan_early_partial("打开抖音搜一下").is_none());
        let browser = plan_early_partial("打开浏览器的抖音").expect("focus browser");
        assert_eq!(
            browser.command,
            ActionCommand::OpenApp {
                name: "msedge".to_string()
            }
        );

        // Negated or destructive instructions must NEVER trigger speculative actions.
        assert!(plan_early_partial("关闭画图工具").is_none());
        assert!(plan_early_partial("不要打开浏览器").is_none());
        assert!(plan_early_partial("删除所有文件").is_none());
    }
}
