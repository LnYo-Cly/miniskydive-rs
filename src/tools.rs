//! Controlled Slow Planner tools (`run_bash` / `run_shell`) with safety blocklist,
//! hard timeout, zero console window flash on Windows, and bounded UTF-8 output.

use std::time::Duration;

use tokio::process::Command;

const MAX_OUTPUT_BYTES: usize = 8192;

const BLOCKED_PATTERNS: &[&str] = &[
    "rm -rf /",
    "rm -rf /*",
    "mkfs",
    "dd if=",
    "shutdown",
    "reboot",
    "format c:",
    "format d:",
    "del /s /q c:\\",
    "rd /s /q c:\\",
    "rmdir /s /q c:\\",
    "reg delete",
    "diskpart",
    "bcdedit",
    ":(){:|:&};:",
];

/// Returns `Err` if `command` matches an obviously destructive system pattern.
pub fn check_shell_safety(command: &str) -> Result<(), String> {
    let trimmed = command.trim();
    if trimmed.is_empty() {
        return Err("command must not be empty".to_string());
    }
    let lower = trimmed.to_ascii_lowercase();
    for pat in BLOCKED_PATTERNS {
        if lower.contains(pat) {
            return Err(format!(
                "refused potentially destructive command matching `{pat}`"
            ));
        }
    }
    Ok(())
}

/// Runs a bounded, non-interactive shell command (`cmd /C` on Windows, `sh -c` on Unix)
/// with timeout and truncated UTF-8 stdout/stderr output.
pub async fn run_shell_bounded(command: &str, timeout_s: f64) -> Result<String, String> {
    check_shell_safety(command)?;
    let timeout = Duration::from_secs_f64(timeout_s.clamp(2.0, 60.0));

    let mut cmd = {
        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            if let Some(ps_script) = extract_powershell_script(command) {
                let wrapped = format!(
                    "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; {ps_script}"
                );
                let mut c = Command::new("powershell");
                c.args(["-NoProfile", "-NonInteractive", "-Command", &wrapped])
                    .creation_flags(CREATE_NO_WINDOW);
                c
            } else {
                let utf8_cmd = format!("chcp 65001 >nul & {command}");
                let mut c = Command::new("cmd");
                c.args(["/C", &utf8_cmd]).creation_flags(CREATE_NO_WINDOW);
                c
            }
        }
        #[cfg(not(windows))]
        {
            let mut c = Command::new("sh");
            c.args(["-c", command]);
            c
        }
    };
    cmd.kill_on_drop(true);

    let output = tokio::time::timeout(timeout, cmd.output())
        .await
        .map_err(|_| format!("command timed out after {:.0}s", timeout.as_secs_f64()))?
        .map_err(|e| format!("failed to spawn shell command: {e}"))?;

    let code = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let mut combined = String::new();
    combined.push_str(&format!("exit_code={code}\n"));
    if !stdout.trim().is_empty() {
        combined.push_str("stdout:\n");
        combined.push_str(stdout.trim_end());
        combined.push('\n');
    }
    if !stderr.trim().is_empty() {
        combined.push_str("stderr:\n");
        combined.push_str(stderr.trim_end());
        combined.push('\n');
    }
    if combined.len() > MAX_OUTPUT_BYTES {
        let mut cut = MAX_OUTPUT_BYTES;
        while !combined.is_char_boundary(cut) && cut > 0 {
            cut -= 1;
        }
        combined.truncate(cut);
        combined.push_str("\n...[truncated]");
    }
    Ok(combined)
}

#[cfg(windows)]
fn extract_powershell_script(command: &str) -> Option<String> {
    let trimmed = command.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("powershell") || lower.starts_with("pwsh") {
        // Extract everything after `-Command` / `-c` and unquote outer quotes if balanced.
        for flag in ["-command ", "-c "] {
            if let Some(pos) = lower.find(flag) {
                let rest = trimmed[pos + flag.len()..].trim();
                let unquoted = if rest.len() >= 2
                    && ((rest.starts_with('"') && rest.ends_with('"'))
                        || (rest.starts_with('\'') && rest.ends_with('\'')))
                {
                    &rest[1..rest.len() - 1]
                } else {
                    rest
                };
                if !unquoted.is_empty() {
                    return Some(unquoted.to_string());
                }
            }
        }
    }
    if lower.contains("get-process")
        || lower.contains("get-childitem")
        || lower.contains("sort-object")
        || lower.contains("select-object")
    {
        return Some(trimmed.to_string());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_destructive_shell_commands() {
        assert!(check_shell_safety("rm -rf /").is_err());
        assert!(check_shell_safety("FORMAT C: /q").is_err());
        assert!(check_shell_safety("shutdown /s /t 0").is_err());
        assert!(check_shell_safety("echo hello").is_ok());
    }

    #[tokio::test]
    async fn runs_safe_echo_command_and_captures_output() {
        let out = run_shell_bounded("echo miniskydive_ok", 5.0)
            .await
            .expect("echo should succeed");
        assert!(out.contains("exit_code=0"));
        assert!(out.contains("miniskydive_ok"));
    }
}
