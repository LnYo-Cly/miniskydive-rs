//! OpenAI-compatible HTTP ASR client (`/v1/audio/transcriptions`) with filler filtering.

use std::time::Duration;

use reqwest::Client;
use reqwest::multipart::{Form, Part};
use serde_json::Value;

use crate::audio::encode_wav_pcm16;
use crate::config::AsrConfig;

const FILLERS: &[&str] = &[
    "嗯",
    "嗯嗯",
    "嗯哼",
    "啊",
    "啊啊",
    "呃",
    "哦",
    "哦哦",
    "唉",
    "喂",
    "对",
    "对呀",
    "对啊",
    "是",
    "是的",
    "好",
    "好的",
    "好吧",
    "行",
    "行吧",
    "然后",
    "然后的话",
    "那个",
    "就是",
    "等等",
    "等一下",
    "uh",
    "um",
    "hm",
    "hmm",
    "ah",
    "oh",
    "ok",
    "okay",
    "yeah",
    "yep",
];

/// Returns true for empty utterances or isolated filler vocalizations that should not trigger actions.
pub fn is_voice_filler(text: &str) -> bool {
    let cleaned = text
        .trim()
        .trim_matches(|c: char| "。，！？,.!?…~～、 ".contains(c));
    if cleaned.is_empty() {
        return true;
    }
    let lower = cleaned.to_ascii_lowercase();
    FILLERS.contains(&lower.as_str())
}

/// Async HTTP speech-to-text client supporting Whisper, SenseVoice, Qwen3-ASR, and SiliconFlow endpoints.
#[derive(Clone)]
pub struct HttpAsrClient {
    http: Client,
    http_local: Client,
}

impl HttpAsrClient {
    pub fn new() -> Result<Self, String> {
        let http = Client::builder()
            .timeout(Duration::from_secs(20))
            .build()
            .map_err(|e| format!("failed to build ASR HTTP client: {e}"))?;
        let http_local = Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(20))
            .build()
            .map_err(|e| format!("failed to build local ASR HTTP client: {e}"))?;
        Ok(Self { http, http_local })
    }

    fn client_for(&self, url: &str) -> &Client {
        let lower = url.to_ascii_lowercase();
        if lower.starts_with("http://127.0.0.1")
            || lower.starts_with("http://localhost")
            || lower.starts_with("http://[::1]")
        {
            &self.http_local
        } else {
            &self.http
        }
    }

    /// Transcribes mono PCM16 audio samples at `sample_rate` Hz.
    ///
    /// - `mode = "local"` (default): uses zero-key OS built-in offline speech recognition on Windows
    ///   (`System.Speech.Recognition.SpeechRecognitionEngine`) without calling any external API.
    /// - `mode = "http"`: posts WAV to an OpenAI-compatible `/v1/audio/transcriptions` endpoint.
    pub async fn transcribe_pcm16(
        &self,
        cfg: &AsrConfig,
        samples: &[i16],
        sample_rate: u32,
    ) -> Result<String, String> {
        if cfg.mode.eq_ignore_ascii_case("disabled") {
            return Ok(String::new());
        }
        let wav = encode_wav_pcm16(samples, sample_rate);
        if cfg.mode.eq_ignore_ascii_case("local") {
            return tokio::task::spawn_blocking(move || transcribe_local_wav(&wav))
                .await
                .map_err(|e| format!("local ASR task failed: {e}"))?;
        }
        let file_part = Part::bytes(wav)
            .file_name("utterance.wav")
            .mime_str("audio/wav")
            .map_err(|e| format!("invalid multipart mime: {e}"))?;
        let mut form = Form::new()
            .part("file", file_part)
            .text("model", cfg.model.clone());
        if !cfg.language.trim().is_empty() {
            form = form.text("language", cfg.language.trim().to_string());
        }

        let mut req = self
            .client_for(&cfg.endpoint)
            .post(&cfg.endpoint)
            .multipart(form);
        if let Some(tok) = cfg.resolve_api_token() {
            req = req.bearer_auth(tok);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("ASR HTTP request failed: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(format!("ASR endpoint returned {status}: {body}"));
        }
        let val: Value = resp
            .json()
            .await
            .map_err(|e| format!("invalid ASR JSON response: {e}"))?;
        Ok(val
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string())
    }
}

#[cfg(windows)]
fn transcribe_local_wav(wav_bytes: &[u8]) -> Result<String, String> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let tmp = std::env::temp_dir().join(format!("msd_asr_{}.wav", uuid::Uuid::new_v4().simple()));
    std::fs::write(&tmp, wav_bytes).map_err(|e| format!("failed to write temp wav: {e}"))?;
    let script = concat!(
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; ",
        "Add-Type -AssemblyName System.Speech; ",
        "$rec = $null; ",
        "try { $zh = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers() | Where-Object { $_.Culture.Name -like 'zh*' } | Select-Object -First 1; ",
        "if ($null -ne $zh) { $rec = New-Object System.Speech.Recognition.SpeechRecognitionEngine($zh) } } catch {}; ",
        "if ($null -eq $rec) { $rec = New-Object System.Speech.Recognition.SpeechRecognitionEngine }; ",
        "$rec.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar)); ",
        "$rec.SetInputToWaveFile($env:MSD_WAV_PATH); ",
        "$res = $rec.Recognize(); ",
        "if ($null -ne $res -and $res.Text) { Write-Output $res.Text }; ",
        "$rec.Dispose()"
    );
    let output = std::process::Command::new("powershell")
        .creation_flags(CREATE_NO_WINDOW)
        .env("MSD_WAV_PATH", &tmp)
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .output();
    let _ = std::fs::remove_file(&tmp);
    let out =
        output.map_err(|e| format!("local Windows speech recognition failed to launch: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "local Windows speech recognition error: {}",
            stderr.trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

#[cfg(not(windows))]
fn transcribe_local_wav(_wav_bytes: &[u8]) -> Result<String, String> {
    Err("local offline ASR is built-in on Windows; on Linux/macOS use a Realtime dialect (Qwen-Omni-Realtime / Gemini Live / OpenAI Realtime) or configure HTTP ASR".to_string())
}
