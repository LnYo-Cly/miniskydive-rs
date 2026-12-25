//! OpenAI-compatible HTTP ASR client (`/v1/audio/transcriptions`) with filler filtering.

use std::time::Duration;

use reqwest::Client;
use reqwest::multipart::{Form, Part};
use serde_json::Value;

use crate::audio::encode_wav_pcm16;
use crate::config::AsrConfig;

const FILLERS: &[&str] = &[
    "嗯", "啊", "呃", "哦", "唉", "喂", "uh", "um", "hm", "hmm", "ah", "oh", "ok", "okay",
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

    /// Transcribes mono PCM16 audio samples at `sample_rate` Hz using the configured HTTP ASR endpoint.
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
