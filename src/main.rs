//! CLI entry point for `miniskydive` (`serve`, `run`, `doctor`).

use std::net::SocketAddr;
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use miniskydive_rs::api::server::build_router;
use miniskydive_rs::config::AppConfig;
use miniskydive_rs::runtime::SkyDiveRuntime;

#[derive(Parser)]
#[command(
    name = "miniskydive",
    version,
    about = "Full-duplex real-time computer-use agent in Rust powered by do-anything"
)]
struct Cli {
    /// Path to config.toml (defaults to ./config.toml if present).
    #[arg(long, default_value = "config.toml")]
    config: PathBuf,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the loopback HTTP + WebSocket brain server (default 127.0.0.1:8790).
    Serve {
        /// Override listening port.
        #[arg(long)]
        port: Option<u16>,
        /// Run without dispatching real OS desktop input.
        #[arg(long)]
        dry_run: bool,
        /// Enable live microphone capture (`cpal` + VAD + ASR).
        #[arg(long)]
        mic: bool,
        /// Disable global Esc emergency-stop monitor.
        #[arg(long)]
        no_esc: bool,
    },
    /// Execute a single real-time instruction against the desktop and exit.
    Run {
        /// Natural-language instruction for the agent.
        instruction: String,
        /// Run without dispatching real OS desktop input.
        #[arg(long)]
        dry_run: bool,
    },
    /// Check active configuration, API token presence, audio/hotkey status, and desktop readiness.
    Doctor,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "miniskydive_rs=info,info".into()),
        )
        .init();

    let cli = Cli::parse();
    let mut cfg = AppConfig::load(Some(&cli.config))?;

    match cli.command {
        Commands::Serve {
            port,
            dry_run,
            mic,
            no_esc,
        } => {
            if let Some(p) = port {
                cfg.server.port = p;
            }
            if dry_run {
                cfg.agent.dry_run = true;
            }
            if mic {
                cfg.agent.mic_enabled = true;
            }
            if no_esc {
                cfg.agent.esc_monitor = false;
            }
            let esc_enabled = cfg.agent.esc_monitor;
            let mic_enabled = cfg.agent.mic_enabled;
            let bind_addr: SocketAddr = format!("{}:{}", cfg.server.host, cfg.server.port)
                .parse()
                .map_err(|e| format!("invalid bind address: {e}"))?;
            let runtime = SkyDiveRuntime::new(cfg)?;
            runtime.spawn_screen_watcher();
            let _esc_guard = esc_enabled.then(|| runtime.spawn_esc_guard());
            let _mic_guard = if mic_enabled {
                match runtime.spawn_mic_loop().await {
                    Ok(h) => {
                        tracing::info!("live microphone capture started");
                        Some(h)
                    }
                    Err(e) => {
                        tracing::warn!("microphone capture unavailable: {e}");
                        None
                    }
                }
            } else {
                None
            };
            let app = build_router(runtime);
            let listener = tokio::net::TcpListener::bind(bind_addr).await?;
            tracing::info!("miniskydive-rs listening on http://{bind_addr}");
            axum::serve(listener, app).await?;
        }
        Commands::Run {
            instruction,
            dry_run,
        } => {
            if dry_run {
                cfg.agent.dry_run = true;
            }
            let runtime = SkyDiveRuntime::new(cfg)?;
            let _esc_guard = runtime.spawn_esc_guard();
            let summary = runtime.run_instruction(&instruction).await?;
            println!("{summary}");
        }
        Commands::Doctor => {
            let token_ok = cfg.llm.resolve_api_token().is_some();
            let asr_token_ok = cfg.asr.resolve_api_token().is_some();
            println!(
                "miniskydive-rs doctor:\n  dialect: {:?}\n  base_url: {}\n  model: {}\n  api_token_set: {}\n  asr_mode: {} (token_set: {})\n  audio_feature: {}\n  esc_monitor: {}\n  dry_run: {}\n  mask_inputs: {}",
                cfg.llm.dialect,
                cfg.llm.base_url,
                cfg.llm.model,
                token_ok,
                cfg.asr.mode,
                asr_token_ok,
                cfg!(feature = "audio"),
                cfg.agent.esc_monitor,
                cfg.agent.dry_run,
                cfg.agent.mask_inputs,
            );
        }
    }
    Ok(())
}
