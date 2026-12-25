//! Dual-protocol LLM clients: OpenAI-compatible HTTP SSE streaming VLM
//! plus full-duplex OpenAI Realtime & Google Gemini Live WebSocket bridges.

pub mod http_vlm;
pub mod realtime;
