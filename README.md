# MiniSkydive-rs

An open-source, pure-Rust (`#![forbid(unsafe_code)]`) full-duplex real-time computer-use agent inspired by [MiG-NJU/MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) and powered by [`do-anything`](https://github.com/LnYo-Cly/do-anything)'s embedded `DirectDesktop` foundation.

## Capabilities

- **Cross-Platform Desktop Execution & Fast Capture (`src/executor.rs`)**: Powered by `do_anything::sdk::DirectDesktop` (`default-features = false, features = ["desktop"]`) — zero disk lock, Windows UIA / Linux AT-SPI2+X11 / macOS AX+CGEvent, split `mouse_down`/`mouse_up`/`key_down`/`key_up`, Catmull-Rom `move_path`, cooperative `CancelToken` interruption, and zero-dependency in-memory RGBA/JPEG capture with `FrameBuffer::diff`.
- **Multi-Protocol Brain (`src/llm/`)**:
  - `deepseek` (HTTP SSE VLM): OpenAI-compatible `/v1/chat/completions` streaming with `LineActionParser` executing actions line-by-line before generation finishes, followed by post-action JSON reflection.
  - `qwen_omni_realtime`: Alibaba Bailian / DashScope Qwen-Omni-Realtime WebSocket (`wss://dashscope.aliyuncs.com/api-ws/v1/realtime`, e.g. `Qwen3.8-Omni-Flash-Realtime`, with `input_image_buffer.append` & `input_audio_buffer.append`).
  - `openai_realtime`: OpenAI Realtime WebSocket (`/v1/realtime`).
  - `gemini_live`: Google Gemini Live WebSocket (`BidiGenerateContent` with `contextWindowCompression` and `sessionResumption`).
- **Real-Time Voice Pipeline (`src/audio/`)**: Cross-platform `cpal` microphone capture (`--features audio`, enabled by default), linear PCM16 resampling + WAV encoding, streaming dBFS Voice Activity Detection with speech-onset barge-in (`StreamingVad`), and OpenAI-compatible HTTP ASR (`/v1/audio/transcriptions`) with filler filtering.
- **Global `Esc` Emergency-Stop Monitor (`src/esc_monitor.rs`)**: Zero-unsafe global `Esc` detector (`winsafe::GetAsyncKeyState` on Windows, `x11rb` keymap polling on Linux) — single `Esc` cancels active actions immediately; double `Esc` pauses/resumes background watching & listening.
- **Append-Only Multimodal Memory (`src/memory.rs`)**: Token-budget rollover compaction plus persistent `runs/<session_id>/history.txt` and `frames/*.jpg` archive.
- **MiniSkydive-Compatible Local Server & Built-in `/console` (`src/api/`)**: Loopback-only (`127.0.0.1:8790`) with DNS-rebinding & cross-site `Origin` protection, built-in dark glassmorphic Web Console (`http://127.0.0.1:8790/console`), hot-switch `GET/POST /v1/config`, `/v1/input/text`, `/v1/input/frame`, `/v1/input/audio`, `/v1/control/stop`, `/v1/stream`, and MiniSkydive Protocol v1 `/v1/session` WebSocket (`>BdI` binary video + 24 kHz PCM16 audio frames).
- **Native Cross-Platform Desktop App (`desktop-app/`)**: Tauri v2 companion shell embedding `SkyDiveRuntime` in-process (zero IPC latency) with a frameless always-on-top Floating Bar, expandable Settings Drawer, and fullscreen transparent click-through Overlay (virtual `AI` cursor + bottom caption bar + `ink.draw` canvas). Packaged automatically into Windows `.exe`/`.msi`, macOS `.dmg` (Apple Silicon & Intel), and Linux `.AppImage`/`.deb` via GitHub Actions Releases.

## Quick Start

```sh
# 1. Copy example env file and fill in your local API key (.env.local is git-ignored)
cp .env.example .env.local

# 2. Check active configuration
cargo run -- doctor

# 3. Start the loopback brain server (add --mic for live microphone, --dry-run for safe preview)
cargo run -- serve --dry-run

# 4. Run a single instruction from CLI
cargo run -- run "Open settings and check updates" --dry-run
```

## Offline Skydive-Arena Evaluation

`benchmarks/run_skydive_arena.py` drives `miniskydive-rs` against the offline [Skydive-Arena](https://github.com/MiG-NJU/MiniSkydive/tree/main/skydive-arena) benchmark using headless Chrome/Edge with zero extra Python packages:

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/MiG-NJU/MiniSkydive.git benchmarks/skydive-arena-upstream
git -C benchmarks/skydive-arena-upstream sparse-checkout set skydive-arena
python benchmarks/run_skydive_arena.py --task cups --lang en --max-turns 1 --spawn-server --dry-run
```

## Switching `do-anything` to crates.io

`Cargo.toml` currently tracks `do-anything`'s `main` branch to use the newly merged `DirectDesktop` + real-time input + fast capture APIs. Once the next `do-anything` release is published on crates.io, replace the `git = ...` line in `Cargo.toml` with the released `version = "..."` constraint.
