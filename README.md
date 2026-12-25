# MiniSkydive-rs

An open-source, pure-Rust (`#![forbid(unsafe_code)]`) full-duplex real-time computer-use agent inspired by [MiG-NJU/MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) and powered by [`do-anything`](https://github.com/LnYo-Cly/do-anything)'s embedded `DirectDesktop` foundation.

## Architecture

- **Desktop Execution & Fast Capture (`src/executor.rs`)**: Powered by `do_anything::sdk::DirectDesktop` (`default-features = false, features = ["desktop"]`) — zero disk lock, cross-platform Windows UIA / Linux AT-SPI2+X11 / macOS AX+CGEvent, split `mouse_down`/`mouse_up`/`key_down`/`key_up`, Catmull-Rom `move_path`, cooperative `CancelToken` interruption, and zero-dependency in-memory RGBA/JPEG capture with `FrameBuffer::diff`.
- **Dual-Protocol Brain (`src/llm/`)**:
  - `http_vlm.rs`: OpenAI-compatible `/v1/chat/completions` **SSE token streaming** with `LineActionParser` executing actions immediately line-by-line before generation finishes, followed by post-action JSON reflection.
  - `realtime.rs`: Native bidirectional WebSocket bridge for **OpenAI Realtime API** (`/v1/realtime`) and **Google Gemini Live API** (`BidiGenerateContent` with `contextWindowCompression` and `sessionResumption`).
- **Append-Only Multimodal Memory (`src/memory.rs`)**: Token-budget rollover compaction plus persistent `runs/<session_id>/history.txt` and `frames/*.jpg` archive.
- **MiniSkydive-Compatible Local Server (`src/api/`)**: Loopback-only (`127.0.0.1:8790`) with DNS-rebinding & cross-site `Origin` protection, hot-switch `GET/POST /v1/config`, `/v1/input/text`, `/v1/input/frame`, `/v1/control/stop`, `/v1/stream`, and MiniSkydive Protocol v1 `/v1/session` WebSocket (with `>BdI` binary media header support).

## Quick Start

```sh
# 1. Inspect configuration
cargo run -- doctor

# 2. Start the loopback brain server (add --dry-run to test without OS input)
SKYDIVE_API_TOKEN=sk-... cargo run -- serve --dry-run

# 3. Hot-switch protocol / model at runtime
curl -X POST http://127.0.0.1:8790/v1/config \
  -H "Content-Type: application/json" \
  -d '{"dialect":"deepseek","url":"https://api.openai.com/v1","model":"gpt-4o-mini"}'

# 4. Run a single instruction from CLI
SKYDIVE_API_TOKEN=sk-... cargo run -- run "Open settings and check updates" --dry-run
```

## Switching `do-anything` to crates.io

`Cargo.toml` currently points at `do-anything`'s `main` branch to use the newly merged `DirectDesktop` + real-time input + fast capture APIs. Once the next `do-anything` release is published to crates.io, replace the `git = ...` line in `Cargo.toml` with the released `version = "..."` constraint.
