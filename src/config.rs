//! Configuration loading and live-update structures compatible with MiniSkydive's `config.toml`
//! and `GET/POST /v1/config`.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Supported LLM / Realtime protocol dialects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmDialect {
    /// OpenAI-compatible HTTP `/v1/chat/completions` with SSE streaming (default).
    #[default]
    Deepseek,
    /// OpenAI Realtime full-duplex WebSocket (`/v1/realtime`).
    OpenaiRealtime,
    /// Alibaba Bailian / DashScope Qwen-Omni-Realtime full-duplex WebSocket.
    QwenOmniRealtime,
    /// Google Gemini Live full-duplex WebSocket (`BidiGenerateContent`).
    GeminiLive,
}

impl LlmDialect {
    /// Parses a dialect string case-insensitively.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "deepseek" | "openai" | "http" | "http_vlm" => Some(Self::Deepseek),
            "openai_realtime" | "realtime" => Some(Self::OpenaiRealtime),
            "qwen_omni_realtime" | "qwen_realtime" | "dashscope_realtime" | "bailian_realtime" => {
                Some(Self::QwenOmniRealtime)
            }
            "gemini_live" | "gemini" => Some(Self::GeminiLive),
            _ => None,
        }
    }
}

/// Top-level application configuration.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub server: ServerConfig,
    pub llm: LlmConfig,
    pub context: ContextConfig,
    pub vad: VadConfig,
    pub asr: AsrConfig,
    pub agent: AgentConfig,
}

/// Local HTTP/WebSocket server settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub allowed_origins: Vec<String>,
    pub allowed_hosts: Vec<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8790,
            allowed_origins: Vec::new(),
            allowed_hosts: Vec::new(),
        }
    }
}

/// Vision LLM / Realtime WS configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmConfig {
    pub dialect: LlmDialect,
    pub base_url: String,
    pub model: String,
    pub api_key_env: String,
    /// Optional in-memory override set via `POST /v1/config` (never written to logs).
    #[serde(skip_serializing)]
    pub api_token_override: Option<String>,
    pub timeout_s: f64,
    pub action_max_tokens: u32,
    pub reflect_max_tokens: u32,
    pub reflect_reasoning_effort: String,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            dialect: LlmDialect::Deepseek,
            base_url: "https://api.openai.com/v1".to_string(),
            model: "deepseek-v4.1-flash".to_string(),
            api_key_env: "SKYDIVE_API_TOKEN".to_string(),
            api_token_override: None,
            timeout_s: 60.0,
            action_max_tokens: 768,
            reflect_max_tokens: 2048,
            reflect_reasoning_effort: "low".to_string(),
        }
    }
}

impl LlmConfig {
    /// Resolves the active API token from runtime override or configured environment variable.
    pub fn resolve_api_token(&self) -> Option<String> {
        if let Some(tok) = &self.api_token_override
            && !tok.trim().is_empty()
        {
            return Some(tok.trim().to_string());
        }
        std::env::var(&self.api_key_env)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .or_else(|| {
                std::env::var("OPENAI_API_KEY")
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
            })
    }
}

/// Shared KV-cache context window & history archive configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ContextConfig {
    pub max_tokens: usize,
    pub reserve_output_tokens: usize,
    pub evict_high_ratio: f64,
    pub evict_target_ratio: f64,
    pub image_token_estimate: usize,
    pub runs_dir: String,
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            max_tokens: 32_768,
            reserve_output_tokens: 2_048,
            evict_high_ratio: 0.90,
            evict_target_ratio: 0.50,
            image_token_estimate: 900,
            runs_dir: "runs".to_string(),
        }
    }
}

/// Voice Activity Detection configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VadConfig {
    pub sample_rate: u32,
    pub frame_ms: u32,
    pub speech_dbfs: f64,
    pub start_ms: u32,
    pub hangover_ms: u32,
    pub partial_min_ms: u32,
    pub partial_interval_ms: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            frame_ms: 30,
            speech_dbfs: -42.0,
            start_ms: 90,
            hangover_ms: 360,
            partial_min_ms: 360,
            partial_interval_ms: 300,
        }
    }
}

/// Speech-to-text (ASR) configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AsrConfig {
    pub mode: String,
    pub endpoint: String,
    pub model: String,
    pub api_key_env: String,
    #[serde(skip_serializing)]
    pub api_token_override: Option<String>,
    pub language: String,
}

impl Default for AsrConfig {
    fn default() -> Self {
        Self {
            mode: "http".to_string(),
            endpoint: "https://api.openai.com/v1/audio/transcriptions".to_string(),
            model: "whisper-1".to_string(),
            api_key_env: "SKYDIVE_ASR_TOKEN".to_string(),
            api_token_override: None,
            language: String::new(),
        }
    }
}

impl AsrConfig {
    /// Resolves the active ASR API token from runtime override, configured env, or `OPENAI_API_KEY`.
    pub fn resolve_api_token(&self) -> Option<String> {
        if let Some(tok) = &self.api_token_override
            && !tok.trim().is_empty()
        {
            return Some(tok.trim().to_string());
        }
        std::env::var(&self.api_key_env)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .or_else(|| {
                std::env::var("OPENAI_API_KEY")
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
            })
    }
}

/// Real-time execution and proactive screen watcher parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AgentConfig {
    pub max_steps_per_task: usize,
    pub fast_burst_max_steps: usize,
    pub reflect_mode: String,
    pub dry_run: bool,
    pub mask_inputs: bool,
    pub post_action_settle_ms: u64,
    pub proactive_screen_watch: bool,
    pub watch_interval_ms: u64,
    pub watch_min_change_ratio: f64,
    pub jpeg_quality: u8,
    pub esc_monitor: bool,
    pub mic_enabled: bool,
    /// Automatically start microphone listening when woken by the global shortcut.
    pub wake_auto_mic: bool,
    /// Global keyboard shortcut toggling the desktop Floating Bar (e.g. `Ctrl+Shift+Space`).
    pub wake_shortcut: String,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            max_steps_per_task: 24,
            fast_burst_max_steps: 8,
            reflect_mode: "always".to_string(),
            dry_run: false,
            mask_inputs: true,
            post_action_settle_ms: 150,
            proactive_screen_watch: true,
            watch_interval_ms: 600,
            watch_min_change_ratio: 0.02,
            jpeg_quality: 65,
            esc_monitor: true,
            mic_enabled: false,
            wake_auto_mic: true,
            wake_shortcut: if cfg!(target_os = "macos") {
                "Cmd+Shift+Space".to_string()
            } else {
                "Ctrl+Shift+Space".to_string()
            },
        }
    }
}

/// Payload accepted by `POST /v1/config` for zero-restart hot switching.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ConfigPatch {
    pub dialect: Option<String>,
    pub url: Option<String>,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub token: Option<String>,
    pub dry_run: Option<bool>,
    pub mask_inputs: Option<bool>,
    pub jpeg_quality: Option<u8>,
    pub wake_auto_mic: Option<bool>,
    pub wake_shortcut: Option<String>,
}

impl AppConfig {
    /// Loads `config.toml` if present, then loads optional `.env.local` (without mutating global
    /// process env) and applies `SKYDIVE_*` overrides.
    pub fn load(path: Option<&Path>) -> Result<Self, String> {
        let mut cfg = match path {
            Some(p) if p.exists() => {
                let raw = fs::read_to_string(p)
                    .map_err(|e| format!("failed to read `{}`: {e}", p.display()))?;
                toml::from_str::<Self>(&raw)
                    .map_err(|e| format!("failed to parse `{}`: {e}", p.display()))?
            }
            _ => Self::default(),
        };

        let dotenv_path = path
            .and_then(Path::parent)
            .filter(|p| !p.as_os_str().is_empty())
            .map(|dir| dir.join(".env.local"))
            .unwrap_or_else(|| Path::new(".env.local").to_path_buf());
        let file_env = parse_dotenv_file(&dotenv_path);

        let get_val = |key: &str| -> Option<String> {
            std::env::var(key)
                .ok()
                .filter(|v| !v.trim().is_empty())
                .or_else(|| file_env.get(key).cloned())
        };

        if let Some(dialect) = get_val("SKYDIVE_DIALECT")
            && let Some(parsed) = LlmDialect::parse(&dialect)
        {
            cfg.llm.dialect = parsed;
        }
        if let Some(url) = get_val("SKYDIVE_API_BASE_URL") {
            cfg.llm.base_url = url;
        } else if cfg.llm.dialect == LlmDialect::Deepseek
            && cfg.llm.base_url == "https://api.openai.com/v1"
            && let Some(url) = get_val("OPENAI_BASE_URL")
        {
            cfg.llm.base_url = url;
        }
        if let Some(model) = get_val("SKYDIVE_MODEL") {
            cfg.llm.model = model;
        }
        let resolved_tok = if cfg.llm.dialect == LlmDialect::QwenOmniRealtime {
            get_val("DASHSCOPE_API_KEY")
                .or_else(|| get_val(&cfg.llm.api_key_env))
                .or_else(|| get_val("SKYDIVE_API_TOKEN"))
        } else {
            get_val(&cfg.llm.api_key_env)
                .or_else(|| get_val("SKYDIVE_API_TOKEN"))
                .or_else(|| get_val("DASHSCOPE_API_KEY"))
        };
        if let Some(tok) = resolved_tok {
            cfg.llm.api_token_override = Some(tok);
        }
        if let Some(asr_tok) = get_val(&cfg.asr.api_key_env) {
            cfg.asr.api_token_override = Some(asr_tok);
        }
        Ok(cfg)
    }

    /// Applies a live `POST /v1/config` update in memory.
    pub fn apply_patch(&mut self, patch: ConfigPatch) -> Result<(), String> {
        if let Some(d) = patch.dialect {
            let parsed = LlmDialect::parse(&d).ok_or_else(|| {
                format!("unknown dialect `{d}`; expected deepseek, openai_realtime, or gemini_live")
            })?;
            self.llm.dialect = parsed;
        }
        if let Some(url) = patch.url.or(patch.base_url)
            && !url.trim().is_empty()
        {
            self.llm.base_url = url.trim().to_string();
        }
        if let Some(model) = patch.model
            && !model.trim().is_empty()
        {
            self.llm.model = model.trim().to_string();
        }
        if let Some(tok) = patch.token {
            self.llm.api_token_override = Some(tok);
        }
        if let Some(dry) = patch.dry_run {
            self.agent.dry_run = dry;
        }
        if let Some(mask) = patch.mask_inputs {
            self.agent.mask_inputs = mask;
        }
        if let Some(q) = patch.jpeg_quality {
            if q == 0 || q > 100 {
                return Err(format!("invalid jpeg_quality {q}; expected 1..=100"));
            }
            self.agent.jpeg_quality = q;
        }
        if let Some(auto_mic) = patch.wake_auto_mic {
            self.agent.wake_auto_mic = auto_mic;
        }
        if let Some(sc) = patch.wake_shortcut
            && !sc.trim().is_empty()
        {
            self.agent.wake_shortcut = sc.trim().to_string();
        }
        Ok(())
    }
}

fn parse_dotenv_file(path: &Path) -> std::collections::BTreeMap<String, String> {
    let mut map = std::collections::BTreeMap::new();
    let Ok(raw) = fs::read_to_string(path) else {
        return map;
    };
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim().trim_matches('"').trim_matches('\'');
        if !key.is_empty() && !val.is_empty() {
            map.insert(key.to_string(), val.to_string());
        }
    }
    map
}
