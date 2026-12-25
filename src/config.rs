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
    /// Google Gemini Live full-duplex WebSocket (`BidiGenerateContent`).
    GeminiLive,
}

impl LlmDialect {
    /// Parses a dialect string case-insensitively.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "deepseek" | "openai" | "http" | "http_vlm" => Some(Self::Deepseek),
            "openai_realtime" | "realtime" => Some(Self::OpenaiRealtime),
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
            model: "gpt-4o-mini".to_string(),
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
}

impl AppConfig {
    /// Loads `config.toml` if present, then applies `SKYDIVE_*` environment overrides.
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

        if let Ok(url) = std::env::var("SKYDIVE_API_BASE_URL")
            && !url.trim().is_empty()
        {
            cfg.llm.base_url = url.trim().to_string();
        }
        if let Ok(model) = std::env::var("SKYDIVE_MODEL")
            && !model.trim().is_empty()
        {
            cfg.llm.model = model.trim().to_string();
        }
        if let Ok(dialect) = std::env::var("SKYDIVE_DIALECT")
            && let Some(parsed) = LlmDialect::parse(&dialect)
        {
            cfg.llm.dialect = parsed;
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
        Ok(())
    }
}
