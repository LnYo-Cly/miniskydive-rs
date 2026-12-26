//! Full-duplex async runtime orchestrating:
//! - Fast no-CoT streaming actions executed immediately line-by-line while tokens arrive
//! - Post-action low-thinking JSON reflection (`task_completed` / `should_continue`)
//! - Cooperative `CancelToken` interruption (aborts in-flight LLM stream + `DirectDesktop` gestures)
//! - Shared append-only multimodal memory and proactive screen-change frame watching

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use tokio::sync::{Mutex, RwLock, broadcast, mpsc, watch};
use uuid::Uuid;

use crate::audio::asr::{HttpAsrClient, is_voice_filler};
use crate::audio::mic::{MicStreamHandle, start_mic_capture};
use crate::audio::realtime_asr::{RealtimeAsrBridge, RealtimeAsrEvent};
use crate::audio::speaker::SpeakerHandle;
use crate::audio::vad::{StreamingVad, VadEvent};
use crate::config::{AppConfig, LlmDialect};
use crate::esc_monitor::{EscMonitorHandle, EscSignal, spawn_esc_monitor};
use crate::executor::DoAnythingExecutor;
use crate::llm::http_vlm::{HttpVlmClient, SlowToolStep};
use crate::llm::realtime::{
    RealtimeBridge, RealtimeInbound, RealtimeOutbound, RealtimeSessionMode,
};
use crate::memory::{MemoryStats, SharedMemory};
use crate::speculative::plan_early_partial;
use crate::tools::run_shell_bounded;
use crate::types::{ActionCommand, ActionResult, CoordMode, EngineEvent, ScreenFrame};

/// Shared full-duplex agent runtime driving one desktop session.
pub struct SkyDiveRuntime {
    pub cfg: RwLock<AppConfig>,
    pub executor: Arc<DoAnythingExecutor>,
    pub memory: Mutex<SharedMemory>,
    pub http_vlm: HttpVlmClient,
    pub asr: HttpAsrClient,
    pub speaker: SpeakerHandle,
    pub latest_frame: RwLock<Option<ScreenFrame>>,
    pub events: broadcast::Sender<EngineEvent>,
    pub paused: AtomicBool,
    active_task: Mutex<Option<String>>,
    active_task_acted: AtomicBool,
    task_gen: AtomicU64,
    gen_tx: watch::Sender<u64>,
}

impl SkyDiveRuntime {
    /// Initializes the runtime with an attached `DirectDesktop` (or dry-run) executor.
    pub fn new(cfg: AppConfig) -> Result<Arc<Self>, String> {
        let executor = if cfg.agent.dry_run {
            DoAnythingExecutor::dry_run()?
        } else {
            DoAnythingExecutor::attach_screen(cfg.agent.mask_inputs, false)
                .or_else(|_| DoAnythingExecutor::dry_run())?
        };
        let session_id = format!("s_{}", &Uuid::new_v4().simple().to_string()[..12]);
        let memory = SharedMemory::new(session_id, cfg.context.clone());
        let http_vlm = HttpVlmClient::new(cfg.llm.timeout_s)?;
        let asr = HttpAsrClient::new()?;
        let speaker = SpeakerHandle::new();
        let (events, _) = broadcast::channel(256);
        let (gen_tx, _) = watch::channel(0u64);
        Ok(Arc::new(Self {
            cfg: RwLock::new(cfg),
            executor: Arc::new(executor),
            memory: Mutex::new(memory),
            http_vlm,
            asr,
            speaker,
            latest_frame: RwLock::new(None),
            events,
            paused: AtomicBool::new(false),
            active_task: Mutex::new(None),
            active_task_acted: AtomicBool::new(false),
            task_gen: AtomicU64::new(0),
            gen_tx,
        }))
    }

    fn is_cancelled_for(&self, my_gen: u64) -> bool {
        self.task_gen.load(Ordering::Acquire) != my_gen
            || self.executor.cancel_token().is_cancelled()
    }

    async fn wait_cancelled(&self, my_gen: u64) {
        if self.is_cancelled_for(my_gen) {
            return;
        }
        let mut rx = self.gen_tx.subscribe();
        loop {
            if self.is_cancelled_for(my_gen) {
                return;
            }
            if rx.changed().await.is_err() {
                return;
            }
        }
    }

    fn emit_ink_for_command(&self, cmd: &ActionCommand, frame_size: (u32, u32), enabled: bool) {
        self.emit_ink_for_command_with_mode(cmd, frame_size, CoordMode::Norm1000, enabled);
    }

    fn emit_ink_for_command_with_mode(
        &self,
        cmd: &ActionCommand,
        frame_size: (u32, u32),
        coord_mode: CoordMode,
        enabled: bool,
    ) {
        if !enabled {
            return;
        }
        let (w, h) = frame_size;
        let payload = match cmd {
            ActionCommand::Click { x, y } => Some((
                "click",
                serde_json::json!({
                    "x": coord_mode.map_x(*x, w),
                    "y": coord_mode.map_y(*y, h),
                    "label": "Click"
                }),
            )),
            ActionCommand::DoubleClick { x, y } => Some((
                "click",
                serde_json::json!({
                    "x": coord_mode.map_x(*x, w),
                    "y": coord_mode.map_y(*y, h),
                    "label": "Double Click"
                }),
            )),
            ActionCommand::RightClick { x, y } => Some((
                "click",
                serde_json::json!({
                    "x": coord_mode.map_x(*x, w),
                    "y": coord_mode.map_y(*y, h),
                    "label": "Right Click"
                }),
            )),
            ActionCommand::Move { x, y } => Some((
                "move",
                serde_json::json!({
                    "x": coord_mode.map_x(*x, w),
                    "y": coord_mode.map_y(*y, h),
                    "label": "Target"
                }),
            )),
            ActionCommand::Drag { x1, y1, x2, y2 } => Some((
                "drag",
                serde_json::json!({
                    "x": coord_mode.map_x(*x2, w),
                    "y": coord_mode.map_y(*y2, h),
                    "x1": coord_mode.map_x(*x1, w),
                    "y1": coord_mode.map_y(*y1, h),
                    "label": "Drag"
                }),
            )),
            ActionCommand::Stroke { points } => points.last().map(|(lx, ly)| {
                (
                    "drag",
                    serde_json::json!({
                        "x": coord_mode.map_x(*lx, w),
                        "y": coord_mode.map_y(*ly, h),
                        "label": "Stroke"
                    }),
                )
            }),
            ActionCommand::Circle { cx, cy, .. } => Some((
                "drag",
                serde_json::json!({
                    "x": coord_mode.map_x(*cx, w),
                    "y": coord_mode.map_y(*cy, h),
                    "label": "Circle"
                }),
            )),
            ActionCommand::Ellipse { cx, cy, .. } => Some((
                "drag",
                serde_json::json!({
                    "x": coord_mode.map_x(*cx, w),
                    "y": coord_mode.map_y(*cy, h),
                    "label": "Ellipse"
                }),
            )),
            ActionCommand::Scroll { x, y, delta_y, .. } => Some((
                if *delta_y >= 0.0 {
                    "scroll_down"
                } else {
                    "scroll_up"
                },
                serde_json::json!({
                    "x": coord_mode.map_x(*x, w),
                    "y": coord_mode.map_y(*y, h),
                    "label": if *delta_y >= 0.0 { "Scroll ↓" } else { "Scroll ↑" }
                }),
            )),
            ActionCommand::Callout {
                x,
                y,
                title,
                text,
                duration_ms,
            } => Some((
                "callout",
                serde_json::json!({
                    "x": coord_mode.map_x(*x, w),
                    "y": coord_mode.map_y(*y, h),
                    "title": title,
                    "text": text,
                    "duration_ms": duration_ms,
                }),
            )),
            ActionCommand::Highlight {
                x1,
                y1,
                x2,
                y2,
                label,
                color,
            } => Some((
                "highlight",
                serde_json::json!({
                    "x1": coord_mode.map_x(*x1, w),
                    "y1": coord_mode.map_y(*y1, h),
                    "x2": coord_mode.map_x(*x2, w),
                    "y2": coord_mode.map_y(*y2, h),
                    "label": label,
                    "color": color,
                }),
            )),
            ActionCommand::ClearInk => Some(("clear", serde_json::json!({}))),
            ActionCommand::Say { text } => {
                let (cx, cy) = self
                    .executor
                    .last_cursor_px()
                    .unwrap_or((((w * 3) / 4) as i32, ((h * 2) / 3) as i32));
                Some((
                    "callout",
                    serde_json::json!({
                        "x": cx,
                        "y": cy,
                        "title": "MiniSkydive",
                        "text": text,
                        "duration_ms": 10_000,
                    }),
                ))
            }
            ActionCommand::Overlay { kind, payload } => Some((
                kind.as_str(),
                map_overlay_payload(kind, payload, frame_size, coord_mode),
            )),
            _ => None,
        };
        if let Some((kind, payload)) = payload {
            let _ = self.events.send(EngineEvent::InkDraw {
                kind: kind.to_string(),
                payload,
            });
        }
    }

    fn emit_virtual_cursor(
        &self,
        cmd: &ActionCommand,
        frame_size: (u32, u32),
        coord_mode: CoordMode,
        enabled: bool,
    ) {
        if !enabled {
            return;
        }
        let (w, h) = frame_size;
        let pt: Option<(i32, i32, &str)> = match cmd {
            ActionCommand::Click { x, y } => {
                Some((coord_mode.map_x(*x, w), coord_mode.map_y(*y, h), "Click"))
            }
            ActionCommand::DoubleClick { x, y } => {
                Some((coord_mode.map_x(*x, w), coord_mode.map_y(*y, h), "2× Click"))
            }
            ActionCommand::RightClick { x, y } => Some((
                coord_mode.map_x(*x, w),
                coord_mode.map_y(*y, h),
                "Right Click",
            )),
            ActionCommand::Move { x, y } => {
                Some((coord_mode.map_x(*x, w), coord_mode.map_y(*y, h), "Move"))
            }
            ActionCommand::Drag { x2, y2, .. } => {
                Some((coord_mode.map_x(*x2, w), coord_mode.map_y(*y2, h), "Drag"))
            }
            ActionCommand::Stroke { points } => points
                .last()
                .map(|(x, y)| (coord_mode.map_x(*x, w), coord_mode.map_y(*y, h), "Draw")),
            ActionCommand::Circle { cx, cy, .. } => {
                Some((coord_mode.map_x(*cx, w), coord_mode.map_y(*cy, h), "Circle"))
            }
            ActionCommand::Ellipse { cx, cy, .. } => Some((
                coord_mode.map_x(*cx, w),
                coord_mode.map_y(*cy, h),
                "Ellipse",
            )),
            ActionCommand::Scroll { x, y, delta_y, .. } => Some((
                coord_mode.map_x(*x, w),
                coord_mode.map_y(*y, h),
                if *delta_y >= 0.0 {
                    "Scroll ↓"
                } else {
                    "Scroll ↑"
                },
            )),
            _ => None,
        };
        if let Some((x, y, label)) = pt {
            let _ = self.events.send(EngineEvent::InkDraw {
                kind: "cursor".to_string(),
                payload: serde_json::json!({ "x": x, "y": y, "label": label }),
            });
        }
    }

    fn maybe_speak_reply(&self, text: &str, cfg: &AppConfig) {
        if cfg.agent.dry_run || !cfg.agent.tts_enabled || cfg.llm.realtime_audio_out {
            return;
        }
        let cleaned = text.trim();
        if !cleaned.is_empty() && cleaned != "Done" && cleaned != "ok" {
            self.speaker.speak_text(cleaned);
        }
    }

    /// Toggles 7x24 listening/watching pause state (triggered by double-`Esc`).
    pub fn toggle_pause(&self) -> bool {
        let prev = self.paused.fetch_xor(true, Ordering::AcqRel);
        !prev
    }

    /// Spawns the global `Esc` emergency-stop monitor wired to this runtime.
    pub fn spawn_esc_guard(self: &Arc<Self>) -> EscMonitorHandle {
        let rt = Arc::clone(self);
        let handle = tokio::runtime::Handle::current();
        spawn_esc_monitor(move |sig| match sig {
            EscSignal::StopTask => {
                rt.executor.cancel_token().cancel();
                let rt_inner = Arc::clone(&rt);
                handle.spawn(async move {
                    rt_inner.stop_current_task("global_esc_pressed").await;
                });
            }
            EscSignal::TogglePause => {
                let paused = rt.toggle_pause();
                let _ = rt.events.send(EngineEvent::Say {
                    text: if paused {
                        "Listening paused (Esc x2)".to_string()
                    } else {
                        "Listening resumed".to_string()
                    },
                });
            }
        })
    }

    /// Transcribes a complete PCM16 utterance via HTTP ASR and dispatches it if non-filler.
    pub async fn ingest_audio_utterance(
        &self,
        samples: &[i16],
        sample_rate: u32,
    ) -> Result<String, String> {
        let asr_cfg = self.cfg.read().await.asr.clone();
        let text = self
            .asr
            .transcribe_pcm16(&asr_cfg, samples, sample_rate)
            .await?;
        if is_voice_filler(&text) {
            return Ok(String::new());
        }
        let _ = self
            .events
            .send(EngineEvent::AudioTranscript { text: text.clone() });
        let _ = self.run_instruction(&text).await?;
        Ok(text)
    }

    /// Spawns live `cpal` microphone capture.
    ///
    /// - When using a native Realtime WebSocket dialect (`qwen_omni_realtime`, `openai_realtime`,
    ///   `gemini_live`), streams PCM16 audio + latest screen frames directly into the Realtime WS
    ///   (zero extra ASR API key required) and executes returned actions line-by-line.
    /// - When using HTTP VLM (`deepseek`), runs `StreamingVad` -> barge-in -> HTTP ASR -> fast SSE.
    pub async fn spawn_mic_loop(self: &Arc<Self>) -> Result<MicStreamHandle, String> {
        let cfg_snap = self.cfg.read().await.clone();
        let vad_cfg = cfg_snap.vad.clone();
        let target_rate = vad_cfg.sample_rate;
        let is_realtime = matches!(
            cfg_snap.llm.dialect,
            LlmDialect::QwenOmniRealtime | LlmDialect::OpenaiRealtime | LlmDialect::GeminiLive
        );
        let (mic_handle, mut pcm_rx) = start_mic_capture(target_rate)?;
        let rt = Arc::clone(self);

        tokio::spawn(async move {
            let mut vad = StreamingVad::new(vad_cfg.clone());
            let mut tick: u32 = 0;

            // Optional native full-duplex Realtime WS bridge for single-model Realtime dialects.
            let mut realtime_bridge: Option<RealtimeBridge> = None;
            // Optional dedicated Bailian streaming ASR ear (`qwen3-asr-flash-realtime`) for HTTP
            // Dual-Mode VLM (`deepseek`) when a DashScope key is available (not required: falls
            // back cleanly to local/HTTP ASR when absent).
            let mut asr_bridge: Option<RealtimeAsrBridge> = None;
            let mut sent_frame_this_utterance = false;
            if is_realtime {
                match RealtimeBridge::connect_with_mode(&cfg_snap.llm, RealtimeSessionMode::Voice)
                    .await
                {
                    Ok((bridge, mut out_rx)) => {
                        // Refresh cached screen frame locally (do not send before audio is flowing on Bailian).
                        let _ = rt.capture_fresh_frame().await;
                        let rt_out = Arc::clone(&rt);
                        let bridge_out = bridge.clone();
                        let cfg_out = cfg_snap.clone();
                        tokio::spawn(async move {
                            rt_out
                                .drive_realtime_voice_events(&mut out_rx, bridge_out, cfg_out)
                                .await;
                        });
                        realtime_bridge = Some(bridge);
                    }
                    Err(err) => {
                        let _ = rt.events.send(EngineEvent::Error {
                            message: format!("Realtime voice connect failed: {err}"),
                        });
                        // Never fall back to HTTP ASR (`api.openai.com`) when a Realtime dialect is selected.
                        return;
                    }
                }
            } else if let Some(dash_tok) = cfg_snap.llm.resolve_dashscope_asr_token() {
                match RealtimeAsrBridge::connect_bailian(&dash_tok, &cfg_snap.asr.language).await {
                    Ok((bridge, mut asr_rx)) => {
                        let rt_asr = Arc::clone(&rt);
                        tokio::spawn(async move {
                            rt_asr.drive_streaming_asr_events(&mut asr_rx).await;
                        });
                        asr_bridge = Some(bridge);
                        tracing::info!(
                            "HTTP Dual-Mode VLM upgraded with Bailian qwen3-asr-flash-realtime streaming ear"
                        );
                    }
                    Err(err) => {
                        tracing::warn!(
                            "Bailian streaming ASR unavailable ({err}); falling back to local/HTTP ASR"
                        );
                    }
                }
            }

            let mut http_last_speculated_key: Option<&'static str> = None;
            while let Some(chunk) = pcm_rx.recv().await {
                if rt.paused.load(Ordering::Acquire) {
                    continue;
                }
                let dbfs = StreamingVad::rms_dbfs(&chunk);
                // Echo suppression: while speaker/TTS is playing (plus 320ms acoustic tail),
                // ignore soft speaker bleed (< -18 dBFS), but let loud user voice barge in immediately.
                if rt.speaker.is_active_or_tail(320) {
                    if dbfs >= -18.0 {
                        rt.speaker.stop();
                    } else {
                        tick = tick.wrapping_add(1);
                        if tick.is_multiple_of(3) {
                            let _ = rt.events.send(EngineEvent::AudioLevel {
                                dbfs: -60.0,
                                speaking: false,
                            });
                        }
                        continue;
                    }
                }
                let speaking = dbfs >= vad_cfg.speech_dbfs;
                tick = tick.wrapping_add(1);
                if tick.is_multiple_of(3) {
                    let _ = rt.events.send(EngineEvent::AudioLevel { dbfs, speaking });
                }

                if let Some(ref bridge) = realtime_bridge {
                    let pcm_bytes = crate::audio::samples_to_pcm16_bytes(&chunk);
                    if bridge.send(RealtimeInbound::AudioPcm16(pcm_bytes)).is_err() {
                        // WebSocket dropped (server timeout/reset): reconnect transparently so
                        // subsequent voice commands never go deaf.
                        realtime_bridge = None;
                        tokio::time::sleep(Duration::from_millis(400)).await;
                        let latest_cfg = rt.cfg.read().await.clone();
                        if let Ok((new_bridge, mut new_out_rx)) = RealtimeBridge::connect_with_mode(
                            &latest_cfg.llm,
                            RealtimeSessionMode::Voice,
                        )
                        .await
                        {
                            let rt_re = Arc::clone(&rt);
                            let br_re = new_bridge.clone();
                            let cfg_re = latest_cfg.clone();
                            tokio::spawn(async move {
                                rt_re
                                    .drive_realtime_voice_events(&mut new_out_rx, br_re, cfg_re)
                                    .await;
                            });
                            realtime_bridge = Some(new_bridge);
                            sent_frame_this_utterance = false;
                            tracing::info!("realtime voice WebSocket reconnected");
                        }
                        continue;
                    }
                    if speaking {
                        // Send a fresh screen snapshot right after speech audio is flowing
                        // (and refresh every ~1.5s while speaking) so Bailian always has audio buffered first.
                        if !sent_frame_this_utterance || tick.is_multiple_of(75) {
                            let frame_opt = rt.latest_frame.read().await.clone();
                            if let Some(frame) = frame_opt {
                                let _ = bridge.send(RealtimeInbound::ScreenJpeg(frame));
                                sent_frame_this_utterance = true;
                            }
                        }
                    } else if tick.is_multiple_of(35) {
                        sent_frame_this_utterance = false;
                    }
                    continue;
                }

                if let Some(ref bridge) = asr_bridge {
                    let pcm_bytes = crate::audio::samples_to_pcm16_bytes(&chunk);
                    if bridge.send_pcm16(pcm_bytes).is_err() {
                        asr_bridge = None;
                        tokio::time::sleep(Duration::from_millis(400)).await;
                        let latest_cfg = rt.cfg.read().await.clone();
                        if let Some(dash_tok) = latest_cfg.llm.resolve_dashscope_asr_token()
                            && let Ok((new_bridge, mut new_rx)) =
                                RealtimeAsrBridge::connect_bailian(
                                    &dash_tok,
                                    &latest_cfg.asr.language,
                                )
                                .await
                        {
                            let rt_re = Arc::clone(&rt);
                            tokio::spawn(async move {
                                rt_re.drive_streaming_asr_events(&mut new_rx).await;
                            });
                            asr_bridge = Some(new_bridge);
                            tracing::info!("Bailian streaming ASR ear reconnected");
                        }
                    }
                    continue;
                }

                for ev in vad.push_samples(&chunk) {
                    match ev {
                        VadEvent::SpeechStart => {
                            http_last_speculated_key = None;
                            rt.speaker.stop();
                            // Barge-in: stop active task immediately when the user speaks.
                            rt.stop_current_task("voice_barge_in").await;
                        }
                        VadEvent::Partial(partial_samples) => {
                            let early_on = rt.cfg.read().await.agent.early_partial_enabled;
                            if early_on {
                                let rt_p = Arc::clone(&rt);
                                let prev_key = http_last_speculated_key;
                                let asr_cfg = rt.cfg.read().await.asr.clone();
                                if let Ok(text) = rt_p
                                    .asr
                                    .transcribe_pcm16(&asr_cfg, &partial_samples, target_rate)
                                    .await
                                    && !text.trim().is_empty()
                                {
                                    let _ = rt_p
                                        .events
                                        .send(EngineEvent::AudioPartial { text: text.clone() });
                                    if let Some(spec) = plan_early_partial(&text)
                                        && prev_key != Some(spec.key)
                                    {
                                        http_last_speculated_key = Some(spec.key);
                                        rt_p.executor.reset_cancel();
                                        let frame_size = rt_p
                                            .latest_frame
                                            .read()
                                            .await
                                            .as_ref()
                                            .map(|f| (f.width, f.height))
                                            .unwrap_or((1920, 1080));
                                        let ink_on =
                                            rt_p.cfg.read().await.agent.ink_overlay_enabled;
                                        rt_p.emit_ink_for_command(
                                            &spec.command,
                                            frame_size,
                                            ink_on,
                                        );
                                        let _ = rt_p.events.send(EngineEvent::ActionEmit {
                                            task_id: "early_partial".to_string(),
                                            raw_line: spec.raw_line,
                                            command: spec.command.clone(),
                                        });
                                        let exec = Arc::clone(&rt_p.executor);
                                        let cmd_clone = spec.command;
                                        let _ = tokio::task::spawn_blocking(move || {
                                            exec.execute_sync(&cmd_clone, frame_size)
                                        })
                                        .await;
                                    }
                                }
                            }
                        }
                        VadEvent::SpeechEnd(utterance) => {
                            http_last_speculated_key = None;
                            let rt_bg = Arc::clone(&rt);
                            tokio::spawn(async move {
                                if let Err(err) =
                                    rt_bg.ingest_audio_utterance(&utterance, target_rate).await
                                {
                                    tracing::warn!("voice utterance error: {err}");
                                    let _ = rt_bg.events.send(EngineEvent::Error {
                                        message: format!("ASR error: {err}"),
                                    });
                                }
                            });
                        }
                    }
                }
            }
            if let Some(bridge) = realtime_bridge {
                let _ = bridge.send(RealtimeInbound::Close);
            }
            if let Some(bridge) = asr_bridge {
                bridge.close();
            }
        });

        Ok(mic_handle)
    }

    async fn drive_streaming_asr_events(
        self: &Arc<Self>,
        asr_rx: &mut mpsc::UnboundedReceiver<RealtimeAsrEvent>,
    ) {
        let mut last_speculated_key: Option<&'static str> = None;
        let mut pending_utterance: Option<(String, std::time::Instant)> = None;
        while let Some(ev) = asr_rx.recv().await {
            match ev {
                RealtimeAsrEvent::SpeechStarted => {
                    last_speculated_key = None;
                    self.speaker.stop();
                    if self.active_task_acted.load(Ordering::Acquire) {
                        // Previous task already executed GUI actions, so a new utterance starts fresh.
                        pending_utterance = None;
                    }
                    if self.active_task.lock().await.is_some() {
                        self.stop_current_task("voice_barge_in").await;
                    }
                    let _ = self.events.send(EngineEvent::AudioPartial {
                        text: String::new(),
                    });
                }
                RealtimeAsrEvent::Partial(text) => {
                    let _ = self
                        .events
                        .send(EngineEvent::AudioPartial { text: text.clone() });
                    let (early_on, ink_on) = {
                        let c = self.cfg.read().await;
                        (c.agent.early_partial_enabled, c.agent.ink_overlay_enabled)
                    };
                    if early_on
                        && let Some(spec) = plan_early_partial(&text)
                        && last_speculated_key != Some(spec.key)
                    {
                        last_speculated_key = Some(spec.key);
                        tracing::info!(
                            key = spec.key,
                            action = %spec.raw_line,
                            "speculative early-partial fired"
                        );
                        self.executor.reset_cancel();
                        let frame_size = self
                            .latest_frame
                            .read()
                            .await
                            .as_ref()
                            .map(|f| (f.width, f.height))
                            .unwrap_or((1920, 1080));
                        self.emit_ink_for_command(&spec.command, frame_size, ink_on);
                        let _ = self.events.send(EngineEvent::ActionEmit {
                            task_id: "early_partial".to_string(),
                            raw_line: spec.raw_line,
                            command: spec.command.clone(),
                        });
                        let exec = Arc::clone(&self.executor);
                        let cmd_clone = spec.command;
                        let _ = tokio::task::spawn_blocking(move || {
                            exec.execute_sync(&cmd_clone, frame_size)
                        })
                        .await;
                    }
                }
                RealtimeAsrEvent::Completed(text) => {
                    last_speculated_key = None;
                    if is_voice_filler(&text) {
                        continue;
                    }
                    let now = std::time::Instant::now();
                    let combined = if !self.active_task_acted.load(Ordering::Acquire)
                        && let Some((prev, ts)) = pending_utterance.take()
                        && now.duration_since(ts) <= Duration::from_secs(8)
                        && !is_explicit_reset_phrase(&text)
                    {
                        format!("{prev} {text}")
                    } else {
                        text
                    };
                    pending_utterance = Some((combined.clone(), now));
                    tracing::info!(transcript = %combined, "streaming ASR completed");
                    let _ = self.events.send(EngineEvent::AudioTranscript {
                        text: combined.clone(),
                    });
                    let rt_bg = Arc::clone(self);
                    tokio::spawn(async move {
                        let _ = rt_bg.run_instruction(&combined).await;
                    });
                }
                RealtimeAsrEvent::Closed(reason) => {
                    tracing::warn!(reason = %reason, "streaming ASR ear closed; will auto-reconnect");
                    break;
                }
                RealtimeAsrEvent::Error(msg) => {
                    let _ = self.events.send(EngineEvent::Error {
                        message: format!("Streaming ASR: {msg}"),
                    });
                }
            }
        }
    }

    async fn drive_realtime_voice_events(
        self: &Arc<Self>,
        out_rx: &mut mpsc::UnboundedReceiver<RealtimeOutbound>,
        bridge_out: RealtimeBridge,
        cfg_out: AppConfig,
    ) {
        let max_steps = cfg_out.agent.max_steps_per_task.max(1);
        let mut active_goal: Option<String> = None;
        let mut turn_actions: usize = 0;
        let mut turn_saw_terminal = false;
        let mut turn_saw_open_app = false;
        let mut continuation_steps: usize = 0;
        let mut turn_in_flight = false;
        let mut turn_cancelled = false;
        let mut last_speculated_key: Option<&'static str> = None;

        while let Some(ev) = out_rx.recv().await {
            match ev {
                RealtimeOutbound::SpeechStarted => {
                    self.speaker.stop();
                    if turn_in_flight {
                        self.stop_current_task("realtime_speech_barge_in").await;
                    }
                    active_goal = None;
                    turn_actions = 0;
                    turn_saw_terminal = false;
                    turn_saw_open_app = false;
                    continuation_steps = 0;
                    turn_in_flight = false;
                    turn_cancelled = true;
                    last_speculated_key = None;
                    let _ = self.events.send(EngineEvent::AudioPartial {
                        text: String::new(),
                    });
                }
                RealtimeOutbound::SpeechStopped => {
                    self.executor.reset_cancel();
                    turn_actions = 0;
                    turn_saw_terminal = false;
                    turn_saw_open_app = false;
                    continuation_steps = 0;
                    turn_in_flight = true;
                    turn_cancelled = false;
                    let _ = self.events.send(EngineEvent::TaskStarted {
                        task_id: "live_voice".to_string(),
                        instruction: "Thinking...".to_string(),
                    });
                }
                RealtimeOutbound::PartialTranscript(t) => {
                    let _ = self
                        .events
                        .send(EngineEvent::AudioPartial { text: t.clone() });
                    // Speculative early-partial execution ("话未说完抢跑") for safe actions only.
                    if cfg_out.agent.early_partial_enabled
                        && let Some(spec) = plan_early_partial(&t)
                        && last_speculated_key != Some(spec.key)
                    {
                        last_speculated_key = Some(spec.key);
                        self.executor.reset_cancel();
                        let frame_size = self
                            .latest_frame
                            .read()
                            .await
                            .as_ref()
                            .map(|f| (f.width, f.height))
                            .unwrap_or((1920, 1080));
                        self.emit_ink_for_command(
                            &spec.command,
                            frame_size,
                            cfg_out.agent.ink_overlay_enabled,
                        );
                        let _ = self.events.send(EngineEvent::ActionEmit {
                            task_id: "early_partial".to_string(),
                            raw_line: spec.raw_line,
                            command: spec.command.clone(),
                        });
                        let exec = Arc::clone(&self.executor);
                        let cmd_clone = spec.command;
                        let _ = tokio::task::spawn_blocking(move || {
                            exec.execute_sync(&cmd_clone, frame_size)
                        })
                        .await;
                    }
                }
                RealtimeOutbound::Transcript(t) => {
                    self.executor.reset_cancel();
                    active_goal = Some(t.clone());
                    turn_in_flight = true;
                    turn_cancelled = false;
                    let _ = self
                        .events
                        .send(EngineEvent::AudioTranscript { text: t.clone() });
                    let _ = self.events.send(EngineEvent::TaskStarted {
                        task_id: "live_voice".to_string(),
                        instruction: t,
                    });
                }
                RealtimeOutbound::AudioDelta { pcm16, sample_rate } => {
                    if cfg_out.agent.tts_enabled && !turn_cancelled {
                        self.speaker.push_pcm16_bytes(&pcm16, sample_rate);
                    }
                }
                RealtimeOutbound::ActionLine(raw_line, cmd) => {
                    if turn_cancelled {
                        continue;
                    }
                    if !turn_in_flight {
                        self.executor.reset_cancel();
                        turn_in_flight = true;
                    }
                    if cmd.is_terminal() {
                        turn_saw_terminal = true;
                    } else if !matches!(
                        cmd,
                        ActionCommand::Say { .. } | ActionCommand::Overlay { .. }
                    ) {
                        turn_actions += 1;
                    }
                    if matches!(
                        cmd,
                        ActionCommand::OpenApp { .. } | ActionCommand::OpenUrl { .. }
                    ) {
                        turn_saw_open_app = true;
                    }
                    let frame_size = self
                        .latest_frame
                        .read()
                        .await
                        .as_ref()
                        .map(|f| (f.width, f.height))
                        .unwrap_or((1920, 1080));
                    self.emit_ink_for_command(&cmd, frame_size, cfg_out.agent.ink_overlay_enabled);
                    let _ = self.events.send(EngineEvent::ActionEmit {
                        task_id: "live_voice".to_string(),
                        raw_line: raw_line.clone(),
                        command: cmd.clone(),
                    });
                    if let ActionCommand::Say { ref text } = cmd {
                        let _ = self.events.send(EngineEvent::Say { text: text.clone() });
                        self.maybe_speak_reply(text, &cfg_out);
                    }
                    let exec = Arc::clone(&self.executor);
                    let cmd_clone = cmd.clone();
                    if let Ok(res) = tokio::task::spawn_blocking(move || {
                        exec.execute_sync(&cmd_clone, frame_size)
                    })
                    .await
                    {
                        if !res.ok {
                            let detail = res
                                .detail
                                .clone()
                                .unwrap_or_else(|| "unknown error".to_string());
                            let _ = self.events.send(EngineEvent::Error {
                                message: format!("Action `{raw_line}` failed: {detail}"),
                            });
                        }
                        let _ = self.events.send(EngineEvent::ActionResult {
                            task_id: "live_voice".to_string(),
                            result: res,
                        });
                    }
                }
                RealtimeOutbound::TurnDone => {
                    let should_continue = !turn_cancelled
                        && !turn_saw_terminal
                        && turn_actions > 0
                        && continuation_steps < max_steps
                        && !self.executor.cancel_token().is_cancelled();
                    if should_continue {
                        continuation_steps += 1;
                        let settle_ms = if turn_saw_open_app { 750 } else { 220 };
                        turn_actions = 0;
                        turn_saw_terminal = false;
                        turn_saw_open_app = false;
                        tokio::time::sleep(Duration::from_millis(settle_ms)).await;
                        if !self.executor.cancel_token().is_cancelled() {
                            let goal_text =
                                active_goal.as_deref().unwrap_or("the user's last request");
                            let follow_up = format!(
                                "Previous step executed. Look carefully at the updated screen and continue completing the user's goal ({goal_text}). Emit the remaining GUI commands, or `done \"...\"` if completely finished."
                            );
                            if let Ok(frame) = self.capture_fresh_frame().await {
                                let _ = bridge_out.send(RealtimeInbound::TurnWithFrame {
                                    frame,
                                    text: follow_up,
                                });
                            } else {
                                let _ = bridge_out.send(RealtimeInbound::UserText(follow_up));
                            }
                            continue;
                        }
                    }
                    active_goal = None;
                    turn_actions = 0;
                    turn_saw_terminal = false;
                    turn_saw_open_app = false;
                    continuation_steps = 0;
                    turn_in_flight = false;
                    last_speculated_key = None;
                    let _ = self.events.send(EngineEvent::TaskCompleted {
                        task_id: "live_voice".to_string(),
                        summary: "Done".to_string(),
                    });
                }
                RealtimeOutbound::Closed(reason) => {
                    tracing::warn!(
                        reason = %reason,
                        "realtime voice WebSocket closed; will auto-reconnect"
                    );
                    let _ = self.events.send(EngineEvent::TaskCompleted {
                        task_id: "live_voice".to_string(),
                        summary: "Reconnecting voice...".to_string(),
                    });
                    break;
                }
                RealtimeOutbound::Error(msg) => {
                    turn_in_flight = false;
                    let _ = self.events.send(EngineEvent::Error { message: msg });
                }
            }
        }
    }

    /// Subscribes to live [`EngineEvent`] broadcasts.
    pub fn subscribe(&self) -> broadcast::Receiver<EngineEvent> {
        self.events.subscribe()
    }

    /// Interrupts the currently running task and any in-flight `DirectDesktop` gesture.
    pub async fn stop_current_task(&self, reason: &str) {
        self.speaker.stop();
        let next = self.task_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = self.gen_tx.send(next);
        self.executor.cancel_token().cancel();
        let active = self.active_task.lock().await.take();
        if let Some(task_id) = active {
            tracing::info!(task_id = %task_id, reason = %reason, "task stopped");
            let _ = self.events.send(EngineEvent::TaskStopped {
                task_id,
                reason: reason.to_string(),
            });
        }
    }

    /// Stores an externally supplied screen frame (e.g. from `/v1/session` or `/v1/input/frame`).
    pub async fn ingest_frame(&self, frame: ScreenFrame) {
        *self.latest_frame.write().await = Some(frame);
    }

    /// Returns memory stats for `GET /v1/context`.
    pub async fn context_stats(&self) -> MemoryStats {
        self.memory.lock().await.stats()
    }

    /// Clears in-memory conversation turns (`POST /v1/context/clear`).
    pub async fn clear_context(&self) {
        self.memory.lock().await.clear();
    }

    /// Returns the tail of `history.txt` (`GET /v1/history`).
    pub async fn history_tail(&self, max_lines: usize) -> String {
        self.memory.lock().await.history_tail(max_lines)
    }

    /// Captures a fresh JPEG frame (falling back to the last ingested frame if dry-run).
    pub async fn capture_fresh_frame(&self) -> Result<ScreenFrame, String> {
        self.capture_fresh_frame_with_crosshair(None).await
    }

    /// Captures a fresh 1280px JPEG frame with an optional red calibration crosshair drawn at
    /// physical screen pixel `crosshair_px` (MiniSkydive visual self-calibration).
    pub async fn capture_fresh_frame_with_crosshair(
        &self,
        crosshair_px: Option<(i32, i32)>,
    ) -> Result<ScreenFrame, String> {
        self.capture_fresh_frame_with_crosshair_and_diff(crosshair_px)
            .await
            .map(|(f, _)| f)
    }

    /// Captures a fresh 1280px JPEG frame (with optional red crosshair) and returns
    /// `(ScreenFrame, changed_ratio)` relative to the prior RGBA frame.
    pub async fn capture_fresh_frame_with_crosshair_and_diff(
        &self,
        crosshair_px: Option<(i32, i32)>,
    ) -> Result<(ScreenFrame, f64), String> {
        let quality = self.cfg.read().await.agent.jpeg_quality;
        let exec = Arc::clone(&self.executor);
        let (frame, ratio) = tokio::task::spawn_blocking(move || {
            exec.capture_jpeg_with_crosshair_and_diff(quality, crosshair_px)
        })
        .await
        .map_err(|e| format!("capture task join error: {e}"))??;
        *self.latest_frame.write().await = Some(frame.clone());
        Ok((frame, ratio))
    }

    async fn sleep_cancellable(&self, ms: u64, my_gen: u64) -> bool {
        let deadline = tokio::time::Instant::now() + Duration::from_millis(ms);
        while tokio::time::Instant::now() < deadline {
            if self.is_cancelled_for(my_gen) {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
        !self.is_cancelled_for(my_gen)
    }

    /// Waits for UI transitions / slow web page loads / skeleton loaders to settle before
    /// handing the post-action screenshot to the model, remaining instantly cancellable.
    async fn capture_settled_frame(
        &self,
        initial_settle_ms: u64,
        expect_transition: bool,
        crosshair_px: Option<(i32, i32)>,
        my_gen: u64,
    ) -> Result<(ScreenFrame, f64), String> {
        if initial_settle_ms > 0 && !self.sleep_cancellable(initial_settle_ms, my_gen).await {
            return Err("task cancelled".to_string());
        }
        let (mut frame, first_ratio) = self
            .capture_fresh_frame_with_crosshair_and_diff(crosshair_px)
            .await?;
        let mut total_ratio = first_ratio;
        if expect_transition && !self.cfg.read().await.agent.dry_run && first_ratio > 0.03 {
            for _ in 0..2 {
                if !self.sleep_cancellable(550, my_gen).await {
                    return Err("task cancelled".to_string());
                }
                if let Ok((next_frame, next_ratio)) = self
                    .capture_fresh_frame_with_crosshair_and_diff(crosshair_px)
                    .await
                {
                    frame = next_frame;
                    total_ratio = total_ratio.max(next_ratio);
                    if next_ratio <= 0.02 {
                        break;
                    }
                }
            }
        }
        Ok((frame, total_ratio))
    }

    /// Spawns a background proactive screen-change watcher powered by `FrameBuffer::diff`.
    /// When `proactive_vision_act` is enabled, significant screen transitions while idle
    /// proactively trigger a lightweight vision-driven check.
    pub fn spawn_screen_watcher(self: &Arc<Self>) {
        let rt = Arc::clone(self);
        tokio::spawn(async move {
            let mut last_proactive = std::time::Instant::now()
                .checked_sub(Duration::from_secs(10))
                .unwrap_or_else(std::time::Instant::now);
            loop {
                let (enabled, proactive_act, interval_ms, quality, min_ratio, dry_run) = {
                    let c = rt.cfg.read().await;
                    (
                        c.agent.proactive_screen_watch,
                        c.agent.proactive_vision_act,
                        c.agent.watch_interval_ms.max(150),
                        c.agent.jpeg_quality,
                        c.agent.watch_min_change_ratio,
                        c.agent.dry_run,
                    )
                };
                tokio::time::sleep(Duration::from_millis(interval_ms)).await;
                if !enabled || rt.paused.load(Ordering::Acquire) {
                    continue;
                }
                let exec = Arc::clone(&rt.executor);
                let changed = tokio::task::spawn_blocking(move || {
                    exec.capture_if_changed(quality, min_ratio)
                })
                .await;
                if let Ok(Ok(Some((frame, ratio)))) = changed {
                    let seq = frame.seq;
                    *rt.latest_frame.write().await = Some(frame);
                    let _ = rt.events.send(EngineEvent::ScreenChanged {
                        seq,
                        changed_ratio: ratio,
                    });
                    if proactive_act
                        && !dry_run
                        && ratio >= min_ratio.max(0.05)
                        && last_proactive.elapsed() >= Duration::from_secs(4)
                        && rt.active_task.lock().await.is_none()
                    {
                        last_proactive = std::time::Instant::now();
                        let rt_bg = Arc::clone(&rt);
                        tokio::spawn(async move {
                            let _ = rt_bg
                                .run_instruction(
                                    "[PROACTIVE SCREEN CHANGE] The screen just changed noticeably while idle. If an important alert, dialog, error, or expected page finished loading and warrants telling the user, use `callout`/`say` and `done`; otherwise emit `noop`.",
                                )
                                .await;
                        });
                    }
                }
            }
        });
    }

    /// Runs one end-to-end user instruction using either:
    /// - HTTP SSE streaming VLM + Post-Action Reflector (`LlmDialect::Deepseek`), or
    /// - OpenAI Realtime / Gemini Live full-duplex WebSocket (`OpenaiRealtime` / `GeminiLive`).
    pub async fn run_instruction(&self, instruction: &str) -> Result<String, String> {
        self.stop_current_task("superseded_by_new_instruction")
            .await;
        let my_gen = self.task_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = self.gen_tx.send(my_gen);
        self.executor.reset_cancel();
        self.active_task_acted.store(false, Ordering::Release);
        let task_id = format!("t_{}", &Uuid::new_v4().simple().to_string()[..10]);
        *self.active_task.lock().await = Some(task_id.clone());
        tracing::info!(
            task_id = %task_id,
            gen = my_gen,
            instruction = %instruction,
            "task started"
        );
        let _ = self.events.send(EngineEvent::TaskStarted {
            task_id: task_id.clone(),
            instruction: instruction.to_string(),
        });

        let cfg = self.cfg.read().await.clone();
        let outcome = match cfg.llm.dialect {
            LlmDialect::Deepseek => {
                self.run_http_dual_mode(&task_id, my_gen, instruction, &cfg)
                    .await
            }
            LlmDialect::OpenaiRealtime | LlmDialect::QwenOmniRealtime | LlmDialect::GeminiLive => {
                self.run_realtime_ws(&task_id, my_gen, instruction, &cfg)
                    .await
            }
        };

        if self.task_gen.load(Ordering::Acquire) == my_gen {
            *self.active_task.lock().await = None;
            match &outcome {
                Ok(summary) => {
                    tracing::info!(task_id = %task_id, summary = %summary, "task completed");
                    let _ = self.events.send(EngineEvent::TaskCompleted {
                        task_id,
                        summary: summary.clone(),
                    });
                }
                Err(msg) => {
                    tracing::warn!(task_id = %task_id, error = %msg, "task error");
                    let _ = self.events.send(EngineEvent::Error {
                        message: msg.clone(),
                    });
                }
            }
        } else {
            tracing::info!(
                task_id = %task_id,
                gen = my_gen,
                "preempted task exited silently"
            );
        }
        outcome
    }

    async fn run_http_dual_mode(
        &self,
        task_id: &str,
        my_gen: u64,
        instruction: &str,
        cfg: &AppConfig,
    ) -> Result<String, String> {
        let original_goal = instruction.to_string();
        let mut active_plan: Option<String> = None;
        let mut step_log: Vec<String> = Vec::new();
        let mut recent_sigs: Vec<String> = Vec::new();
        let mut consecutive_no_change: usize = 0;
        let mut consecutive_waits: usize = 0;
        let mut burst_steps: usize = 0;
        let mut final_summary = String::new();
        let mut next_round_frame: Option<ScreenFrame> = None;

        for round in 0..cfg.agent.max_steps_per_task {
            if self.is_cancelled_for(my_gen) {
                return Err("task cancelled".to_string());
            }

            let frame = match next_round_frame.take() {
                Some(f) => f,
                None => self.capture_fresh_frame().await?,
            };
            let frame_size = (frame.width, frame.height);
            let coord_mode = if crate::prompts::uses_norm1000_coords(&cfg.llm.model) {
                CoordMode::Norm1000
            } else {
                CoordMode::ImagePixel {
                    image_w: frame.image_width.max(1),
                    image_h: frame.image_height.max(1),
                }
            };

            let fg_before = self.executor.foreground_window_info();
            let current_prompt = build_structured_fast_prompt(
                &original_goal,
                active_plan.as_deref(),
                &step_log,
                fg_before.as_ref(),
                round,
            );
            // Snapshot history BEFORE appending current turn so the current frame is sent once, not twice.
            let history_before = self.memory.lock().await.turns().to_vec();

            // Stream tokens via SSE and execute every parsed line immediately on arrival.
            let (tx, mut rx) = mpsc::unbounded_channel::<(String, ActionCommand)>();
            let client = self.http_vlm.clone();
            let llm_cfg = cfg.llm.clone();
            let prompt_clone = current_prompt.clone();
            let frame_clone = frame.clone();
            let stream_task = tokio::spawn(async move {
                client
                    .stream_fast_actions(
                        &llm_cfg,
                        &history_before,
                        &prompt_clone,
                        Some(&frame_clone),
                        tx,
                    )
                    .await
            });

            let mut executed_lines = Vec::new();
            let mut saw_done = false;
            let mut saw_noop = false;
            let mut escalate_reason: Option<String> = None;
            let mut early_wait_frame: Option<ScreenFrame> = None;
            let mut did_gui_action = false;
            let mut did_pointer_action = false;
            let mut did_transition_action = false;
            let mut only_wait = true;
            let mut any_action_failed = false;
            let mut aborted_repetition = false;
            let mut last_raw_line: Option<String> = None;
            let mut same_line_streak: usize = 0;
            let mut last_sig: Option<String> = None;

            loop {
                let maybe_item = tokio::select! {
                    _ = self.wait_cancelled(my_gen) => {
                        stream_task.abort();
                        return Err("task cancelled".to_string());
                    }
                    item = rx.recv() => item,
                };
                let Some((raw_line, cmd)) = maybe_item else {
                    break;
                };
                if self.is_cancelled_for(my_gen) {
                    stream_task.abort();
                    return Err("task cancelled".to_string());
                }
                if last_raw_line
                    .as_deref()
                    .is_some_and(|prev| prev.eq_ignore_ascii_case(&raw_line))
                {
                    same_line_streak += 1;
                } else {
                    last_raw_line = Some(raw_line.clone());
                    same_line_streak = 1;
                }
                if same_line_streak >= 3 || executed_lines.len() >= 20 {
                    tracing::warn!(
                        task_id = %task_id,
                        round = round + 1,
                        action = %raw_line,
                        streak = same_line_streak,
                        count = executed_lines.len(),
                        "aborted degenerate repetition loop in Fast SSE stream"
                    );
                    aborted_repetition = true;
                    stream_task.abort();
                    break;
                }
                if !matches!(cmd, ActionCommand::Wait { .. }) {
                    only_wait = false;
                }
                if !matches!(
                    cmd,
                    ActionCommand::Say { .. }
                        | ActionCommand::Callout { .. }
                        | ActionCommand::Highlight { .. }
                        | ActionCommand::ClearInk
                        | ActionCommand::Escalate { .. }
                        | ActionCommand::Overlay { .. }
                        | ActionCommand::Done { .. }
                        | ActionCommand::Noop
                ) {
                    did_gui_action = true;
                    self.active_task_acted.store(true, Ordering::Release);
                }
                if matches!(
                    cmd,
                    ActionCommand::Click { .. }
                        | ActionCommand::DoubleClick { .. }
                        | ActionCommand::RightClick { .. }
                        | ActionCommand::Move { .. }
                        | ActionCommand::Drag { .. }
                        | ActionCommand::Stroke { .. }
                        | ActionCommand::Circle { .. }
                        | ActionCommand::Ellipse { .. }
                ) {
                    did_pointer_action = true;
                }
                if matches!(
                    cmd,
                    ActionCommand::OpenApp { .. }
                        | ActionCommand::OpenUrl { .. }
                        | ActionCommand::Click { .. }
                        | ActionCommand::DoubleClick { .. }
                ) || matches!(&cmd, ActionCommand::Hotkey { keys } if keys.eq_ignore_ascii_case("enter"))
                {
                    did_transition_action = true;
                }
                if let Some(sig) = action_signature(&cmd) {
                    last_sig = Some(sig);
                }

                tracing::info!(
                    task_id = %task_id,
                    round = round + 1,
                    action = %raw_line,
                    "action emit"
                );
                self.emit_ink_for_command_with_mode(
                    &cmd,
                    frame_size,
                    coord_mode,
                    cfg.agent.ink_overlay_enabled,
                );
                self.emit_virtual_cursor(&cmd, frame_size, coord_mode, cfg.agent.virtual_cursor);
                let _ = self.events.send(EngineEvent::ActionEmit {
                    task_id: task_id.to_string(),
                    raw_line: raw_line.clone(),
                    command: cmd.clone(),
                });
                executed_lines.push(raw_line.clone());
                if let ActionCommand::Say { ref text } = cmd {
                    let _ = self.events.send(EngineEvent::Say { text: text.clone() });
                    self.maybe_speak_reply(text, cfg);
                } else if let ActionCommand::Done { ref summary } = cmd {
                    saw_done = true;
                    final_summary = summary.clone();
                } else if let ActionCommand::Escalate { ref reason } = cmd {
                    escalate_reason = Some(reason.clone());
                } else if matches!(cmd, ActionCommand::Noop) {
                    saw_noop = true;
                }

                let res = if let ActionCommand::Wait { ms } = cmd
                    && ms >= 600
                    && !cfg.agent.dry_run
                {
                    let (woke_frame, elapsed_ms) = self
                        .smart_wait_for_change(ms, cfg.agent.jpeg_quality, my_gen)
                        .await?;
                    if woke_frame.is_some() {
                        early_wait_frame = woke_frame;
                    }
                    ActionResult {
                        command: cmd.clone(),
                        ok: true,
                        elapsed_ms,
                        simulated: false,
                        detail: None,
                    }
                } else {
                    let exec = Arc::clone(&self.executor);
                    let cmd_clone = cmd.clone();
                    tokio::task::spawn_blocking(move || {
                        exec.execute_sync_with_mode(&cmd_clone, frame_size, coord_mode)
                    })
                    .await
                    .map_err(|e| format!("executor task join error: {e}"))?
                };
                if self.is_cancelled_for(my_gen) {
                    stream_task.abort();
                    return Err("task cancelled".to_string());
                }
                if !res.ok {
                    any_action_failed = true;
                    let detail = res
                        .detail
                        .clone()
                        .unwrap_or_else(|| "unknown error".to_string());
                    let _ = self.events.send(EngineEvent::Error {
                        message: format!("Action `{raw_line}` failed: {detail}"),
                    });
                    step_log.push(format!("R{}: {} -> FAILED ({detail})", round + 1, raw_line));
                }
                let _ = self.events.send(EngineEvent::ActionResult {
                    task_id: task_id.to_string(),
                    result: res,
                });
                if cmd.is_terminal() {
                    break;
                }
            }

            let raw_text = if aborted_repetition {
                executed_lines.join("\n")
            } else {
                tokio::select! {
                    _ = self.wait_cancelled(my_gen) => {
                        return Err("task cancelled".to_string());
                    }
                    res = stream_task => res.map_err(|e| format!("stream task failed: {e}"))??,
                }
            };
            if self.is_cancelled_for(my_gen) {
                return Err("task cancelled".to_string());
            }
            let assistant_history = if executed_lines.is_empty() {
                raw_text.clone()
            } else {
                // Always store one command per line so the VLM never imitates `;` chaining.
                executed_lines.join("\n")
            };
            let summary_actions = if executed_lines.is_empty() {
                raw_text.clone()
            } else {
                executed_lines.join(" -> ")
            };
            {
                let mut mem = self.memory.lock().await;
                mem.append("user", current_prompt, Some(frame.clone()));
                mem.append("assistant", assistant_history, None);
            }

            if let Some(reason) = escalate_reason {
                let decision = self
                    .run_slow_planner_with_tools(
                        task_id,
                        my_gen,
                        &original_goal,
                        &reason,
                        &step_log,
                        fg_before.as_ref(),
                        Some(&frame),
                        cfg,
                    )
                    .await?;
                let _ = self.events.send(EngineEvent::ReflectionJson {
                    task_id: task_id.to_string(),
                    decision: decision.clone(),
                });
                if decision.task_completed || !decision.should_continue {
                    let summary = if !decision.reason.is_empty() {
                        decision.reason
                    } else {
                        "completed via slow planner".to_string()
                    };
                    let _ = self.events.send(EngineEvent::Say {
                        text: summary.clone(),
                    });
                    self.emit_ink_for_command_with_mode(
                        &ActionCommand::Say {
                            text: summary.clone(),
                        },
                        frame_size,
                        coord_mode,
                        cfg.agent.ink_overlay_enabled,
                    );
                    return Ok(summary);
                }
                if !decision.next_action_plan.trim().is_empty() {
                    active_plan = Some(decision.next_action_plan.trim().to_string());
                }
                next_round_frame = Some(frame);
                continue;
            }

            if saw_done
                && !aborted_repetition
                && (!did_gui_action
                    || (cfg.agent.reflect_mode != "always" && cfg.agent.reflect_mode != "adaptive"))
            {
                return Ok(final_summary);
            }

            // Adaptive visual settle gate: reuses early-wakeup wait frame if screen already updated,
            // otherwise waits briefly and extends while skeleton/loading viewport is still changing.
            let (post_frame, changed_ratio) = if let Some(ef) = early_wait_frame.take() {
                (Some(ef), 0.05)
            } else {
                let initial_ms = if executed_lines
                    .iter()
                    .any(|l| l.starts_with("open_app") || l.starts_with("open_url"))
                {
                    cfg.agent.post_action_settle_ms.max(850)
                } else if did_transition_action {
                    cfg.agent.post_action_settle_ms.max(260)
                } else {
                    cfg.agent.post_action_settle_ms
                };
                let crosshair = if did_pointer_action {
                    self.executor.last_cursor_px()
                } else {
                    None
                };
                match self
                    .capture_settled_frame(initial_ms, did_transition_action, crosshair, my_gen)
                    .await
                {
                    Ok((f, r)) => (Some(f), r),
                    Err(e) if e == "task cancelled" => return Err(e),
                    Err(_) => (None, 1.0),
                }
            };
            if self.is_cancelled_for(my_gen) {
                return Err("task cancelled".to_string());
            }

            if !any_action_failed {
                step_log.push(format!(
                    "R{}: {} (screen Δ={:.1}%)",
                    round + 1,
                    summary_actions,
                    changed_ratio * 100.0
                ));
            }
            if step_log.len() > 14 {
                let drain_n = step_log.len() - 14;
                step_log.drain(0..drain_n);
            }

            let fg_after = self.executor.foreground_window_info();
            let switched_intentionally = executed_lines.iter().any(|l| {
                let low = l.to_ascii_lowercase();
                low.starts_with("open_app")
                    || low.starts_with("open_url")
                    || low.starts_with("minimize")
                    || low.starts_with("restore")
                    || low.contains("alt+tab")
                    || low.contains("alt+f4")
                    || low.contains("ctrl+w")
            });
            let mut window_drift_note: Option<String> = None;
            if !switched_intentionally
                && let (Some((t_before, max_before)), Some((t_after, max_after))) =
                    (&fg_before, &fg_after)
                && !t_before.is_empty()
                && !t_after.is_empty()
                && !t_before.contains("MiniSkydive-rs")
                && !t_after.contains("MiniSkydive-rs")
            {
                if max_before != max_after
                    && !executed_lines.iter().any(|l| l.starts_with("maximize"))
                {
                    window_drift_note = Some(format!(
                        "[WINDOW DRIFT ALERT] Foreground window `{t_after}` changed maximize state unexpectedly ({} -> {}). Do NOT continue blindly on background windows; restore or re-maximize the target window first!",
                        if *max_before { "maximized" } else { "normal" },
                        if *max_after { "maximized" } else { "normal" }
                    ));
                } else if t_before != t_after && did_pointer_action {
                    // Check if the app suffix changed completely (different app, not just a page title update).
                    let app_before = t_before.rsplit(" - ").next().unwrap_or(t_before);
                    let app_after = t_after.rsplit(" - ").next().unwrap_or(t_after);
                    if !app_before.eq_ignore_ascii_case(app_after) {
                        window_drift_note = Some(format!(
                            "[WINDOW DRIFT ALERT] Focus unexpectedly jumped from `{t_before}` to `{t_after}`! Do NOT click in the wrong app; verify if this was intended or switch back via `open_app`."
                        ));
                    }
                }
            }

            // Detect stuck/oscillating clicks, repetition loops, or repeated waits.
            let mut stuck_alert: Option<String> = window_drift_note;
            if aborted_repetition {
                stuck_alert = Some(
                    "[STUCK ALERT] Model entered a repetition loop (repeated identical command >= 3x in one turn). Stop repeating and switch strategy (e.g. in Paint use `hotkey \"Ctrl+A\"` then `hotkey \"Delete\"` to clear canvas instead of spamming Ctrl+Z).".to_string(),
                );
            }
            if only_wait && did_gui_action {
                consecutive_waits += 1;
                if consecutive_waits >= 4 {
                    stuck_alert = Some(
                        "[STUCK ALERT] Waited 4 consecutive times; check if page failed to load, needs refresh, or is blocked by a popup/login.".to_string(),
                    );
                }
            } else {
                consecutive_waits = 0;
            }
            if did_pointer_action && !cfg.agent.dry_run && changed_ratio < 0.004 {
                consecutive_no_change += 1;
                if consecutive_no_change >= 2 {
                    stuck_alert = Some(
                        "[STUCK ALERT] Last 2 pointer actions caused <0.4% screen change. Inspect the red crosshair and switch strategy (different coordinates, close popup/Esc, scroll, or keyboard shortcut).".to_string(),
                    );
                }
            } else if did_gui_action {
                consecutive_no_change = 0;
            }
            if let Some(sig) = last_sig {
                let repeated = recent_sigs.last().is_some_and(|prev| prev == &sig);
                recent_sigs.push(sig);
                if recent_sigs.len() > 6 {
                    recent_sigs.remove(0);
                }
                if repeated && did_pointer_action {
                    stuck_alert = Some(
                        "[STUCK ALERT] Identical pointer action repeated back-to-back. Do NOT repeat it again — switch strategy or inspect red crosshair.".to_string(),
                    );
                }
            }

            // In `adaptive` mode, if Fast emitted `done` cleanly with visible screen change and
            // zero errors/drift/repetition, return immediately instead of spending 10-20s on a
            // redundant Reflect round-trip. Still reflect whenever blank/no-change/error occurs!
            if saw_done
                && cfg.agent.reflect_mode == "adaptive"
                && !aborted_repetition
                && !any_action_failed
                && stuck_alert.is_none()
                && (!did_pointer_action || cfg.agent.dry_run || changed_ratio >= 0.002)
            {
                return Ok(if final_summary.is_empty() {
                    "completed".to_string()
                } else {
                    final_summary
                });
            }

            burst_steps += 1;
            let force_reflect = saw_done
                || saw_noop
                || aborted_repetition
                || any_action_failed
                || stuck_alert.is_some()
                || burst_steps >= cfg.agent.fast_burst_max_steps.max(1)
                || executed_lines.is_empty();

            if !force_reflect && did_gui_action {
                next_round_frame = post_frame;
                continue;
            }

            // Post-action low-thinking visual verification & milestone planning (`[MODE: LOW_THINK_REFLECT]`).
            burst_steps = 0;
            let _ = self.events.send(EngineEvent::ReflectionStarted {
                task_id: task_id.to_string(),
            });
            let reflect_ctx = build_reflect_context(
                &original_goal,
                active_plan.as_deref(),
                &step_log,
                fg_after.as_ref(),
                stuck_alert.as_deref(),
            );
            let history_after = self.memory.lock().await.turns().to_vec();
            let reflect_res = tokio::select! {
                _ = self.wait_cancelled(my_gen) => {
                    return Err("task cancelled".to_string());
                }
                res = self.http_vlm.reflect_after_action_with_context(
                    &cfg.llm,
                    &history_after,
                    &reflect_ctx,
                    post_frame.as_ref(),
                ) => res,
            };
            if self.is_cancelled_for(my_gen) {
                return Err("task cancelled".to_string());
            }
            let decision = match reflect_res {
                Ok(d) => d,
                Err(err) => {
                    tracing::warn!(
                        task_id = %task_id,
                        round = round + 1,
                        error = %err,
                        "reflection call failed; degrading gracefully"
                    );
                    if saw_done {
                        return Ok(if final_summary.is_empty() {
                            "completed".to_string()
                        } else {
                            final_summary
                        });
                    }
                    next_round_frame = post_frame;
                    continue;
                }
            };
            tracing::info!(
                task_id = %task_id,
                round = round + 1,
                completed = decision.task_completed,
                should_continue = decision.should_continue,
                plan = %decision.next_action_plan,
                reason = %decision.reason,
                "reflection decision"
            );
            let _ = self.events.send(EngineEvent::ReflectionJson {
                task_id: task_id.to_string(),
                decision: decision.clone(),
            });
            if decision.task_completed || !decision.should_continue {
                let summary = if !decision.reason.is_empty() {
                    decision.reason
                } else if !final_summary.is_empty() {
                    final_summary
                } else {
                    "completed".to_string()
                };
                if !decision.task_completed && !summary.is_empty() {
                    let _ = self.events.send(EngineEvent::Say {
                        text: summary.clone(),
                    });
                }
                return Ok(summary);
            }
            next_round_frame = post_frame;
            let mut next_plan = decision.next_action_plan.trim().to_string();
            if let Some((lo, hi)) = decision.recall_range {
                let recalled = self.memory.lock().await.recall_history(
                    None,
                    Some(lo as usize),
                    Some(hi as usize),
                    30,
                );
                if !recalled.is_empty() {
                    next_plan =
                        format!("[Recalled History L{lo}-L{hi}]\n{recalled}\n\n{next_plan}");
                }
            }
            if !next_plan.is_empty() {
                active_plan = Some(next_plan);
            }
            if stuck_alert.is_some() {
                consecutive_no_change = 0;
                consecutive_waits = 0;
            }
        }
        Ok(if final_summary.is_empty() {
            "reached max_steps_per_task".to_string()
        } else {
            final_summary
        })
    }

    /// Vision-aware smart `wait`: sleeps up to `ms`, aborting immediately on cancellation and
    /// waking early the instant the screen visibly changes (`>= 1.5%`) after an initial 350ms settle.
    async fn smart_wait_for_change(
        &self,
        ms: u64,
        quality: u8,
        my_gen: u64,
    ) -> Result<(Option<ScreenFrame>, u64), String> {
        let started = std::time::Instant::now();
        let deadline = tokio::time::Instant::now() + Duration::from_millis(ms);
        let mut last_poll = std::time::Instant::now();
        while tokio::time::Instant::now() < deadline {
            if self.is_cancelled_for(my_gen) {
                return Err("task cancelled".to_string());
            }
            if started.elapsed() >= Duration::from_millis(350)
                && last_poll.elapsed() >= Duration::from_millis(250)
            {
                last_poll = std::time::Instant::now();
                let exec = Arc::clone(&self.executor);
                let changed =
                    tokio::task::spawn_blocking(move || exec.capture_if_changed(quality, 0.015))
                        .await;
                if let Ok(Ok(Some((frame, ratio)))) = changed {
                    let elapsed_ms = started.elapsed().as_millis() as u64;
                    tracing::info!(
                        requested_ms = ms,
                        actual_ms = elapsed_ms,
                        changed_ratio = ratio,
                        "smart wait woke early on screen change"
                    );
                    *self.latest_frame.write().await = Some(frame.clone());
                    return Ok((Some(frame), elapsed_ms));
                }
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        Ok((None, started.elapsed().as_millis() as u64))
    }

    /// Runs the Slow Planner tool loop (`run_bash` + `recall_history`) on `escalate`.
    #[allow(clippy::too_many_arguments)]
    async fn run_slow_planner_with_tools(
        &self,
        task_id: &str,
        my_gen: u64,
        original_goal: &str,
        reason: &str,
        step_log: &[String],
        fg_window: Option<&(String, bool)>,
        frame: Option<&ScreenFrame>,
        cfg: &AppConfig,
    ) -> Result<crate::types::ReflectionDecision, String> {
        let _ = self.events.send(EngineEvent::ReflectionStarted {
            task_id: task_id.to_string(),
        });
        let base_ctx = build_reflect_context(
            original_goal,
            Some(&format!("Fast agent escalated: {reason}")),
            step_log,
            fg_window,
            None,
        );
        let max_rounds = cfg.agent.slow_max_tool_rounds.clamp(1, 12);
        let mut tool_transcript: Vec<serde_json::Value> = Vec::new();
        let history = self.memory.lock().await.turns().to_vec();

        for tool_round in 0..max_rounds {
            if self.is_cancelled_for(my_gen) {
                return Err("task cancelled".to_string());
            }
            let step = tokio::select! {
                _ = self.wait_cancelled(my_gen) => {
                    return Err("task cancelled".to_string());
                }
                res = self.http_vlm.slow_plan_step(
                    &cfg.llm,
                    &history,
                    &tool_transcript,
                    &base_ctx,
                    frame,
                    cfg.agent.allow_slow_bash,
                ) => res?,
            };
            match step {
                SlowToolStep::RunBash {
                    call_id,
                    command,
                    assistant_msg,
                } => {
                    tracing::info!(
                        task_id = %task_id,
                        tool_round = tool_round + 1,
                        command = %command,
                        "slow planner run_bash"
                    );
                    let _ = self.events.send(EngineEvent::ActionEmit {
                        task_id: task_id.to_string(),
                        raw_line: format!("run_bash \"{command}\""),
                        command: ActionCommand::Overlay {
                            kind: "tool".to_string(),
                            payload: serde_json::json!({ "tool": "run_bash", "command": command }),
                        },
                    });
                    let out = if !cfg.agent.allow_slow_bash {
                        "Error: run_bash is disabled by user configuration.".to_string()
                    } else if cfg.agent.dry_run {
                        format!("[dry-run] skipped shell command: {command}")
                    } else {
                        tokio::select! {
                            _ = self.wait_cancelled(my_gen) => {
                                return Err("task cancelled".to_string());
                            }
                            r = run_shell_bounded(&command, cfg.agent.slow_bash_timeout_s) => {
                                r.unwrap_or_else(|e| format!("Error: {e}"))
                            }
                        }
                    };
                    let preview: String = out.chars().take(160).collect();
                    tracing::info!(
                        task_id = %task_id,
                        tool_round = tool_round + 1,
                        out_len = out.len(),
                        preview = %preview.replace('\n', " "),
                        "slow planner run_bash result"
                    );
                    if let Some(amsg) = assistant_msg {
                        tool_transcript.push(amsg);
                        tool_transcript.push(serde_json::json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": out
                        }));
                    } else {
                        tool_transcript.push(serde_json::json!({
                            "role": "user",
                            "content": format!("[Tool Result: run_bash]\n{out}\n\nNow return the final JSON decision (`task_completed`, `should_continue`, `next_action_plan`, `reason`) summarizing the answer clearly for the user.")
                        }));
                    }
                }
                SlowToolStep::RecallHistory {
                    call_id,
                    query,
                    start_line,
                    end_line,
                    assistant_msg,
                } => {
                    tracing::info!(
                        task_id = %task_id,
                        tool_round = tool_round + 1,
                        query = ?query,
                        start_line = ?start_line,
                        end_line = ?end_line,
                        "slow planner recall_history"
                    );
                    let _ = self.events.send(EngineEvent::ActionEmit {
                        task_id: task_id.to_string(),
                        raw_line: format!(
                            "recall_history {:?}",
                            query.as_deref().unwrap_or("range")
                        ),
                        command: ActionCommand::Overlay {
                            kind: "tool".to_string(),
                            payload: serde_json::json!({ "tool": "recall_history" }),
                        },
                    });
                    let recalled = self.memory.lock().await.recall_history(
                        query.as_deref(),
                        start_line,
                        end_line,
                        40,
                    );
                    if let Some(amsg) = assistant_msg {
                        tool_transcript.push(amsg);
                        tool_transcript.push(serde_json::json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": recalled
                        }));
                    } else {
                        tool_transcript.push(serde_json::json!({
                            "role": "user",
                            "content": format!("[Tool Result: recall_history]\n{recalled}\n\nNow return the final JSON decision.")
                        }));
                    }
                }
                SlowToolStep::Final(decision) => {
                    tracing::info!(
                        task_id = %task_id,
                        completed = decision.task_completed,
                        should_continue = decision.should_continue,
                        reason = %decision.reason,
                        "slow planner finished"
                    );
                    return Ok(decision);
                }
            }
        }
        Ok(crate::types::ReflectionDecision {
            task_completed: false,
            should_continue: false,
            next_action_plan: String::new(),
            reason: "Slow Planner reached maximum tool rounds.".to_string(),
            recall_range: None,
        })
    }

    async fn run_realtime_ws(
        &self,
        task_id: &str,
        my_gen: u64,
        instruction: &str,
        cfg: &AppConfig,
    ) -> Result<String, String> {
        let (bridge, mut rx) =
            RealtimeBridge::connect_with_mode(&cfg.llm, RealtimeSessionMode::Text).await?;
        if self.is_cancelled_for(my_gen) {
            let _ = bridge.send(RealtimeInbound::Close);
            return Err("task cancelled".to_string());
        }
        let cached_frame = self.latest_frame.read().await.clone();
        let frame = match cached_frame {
            Some(f) => f,
            None => self.capture_fresh_frame().await?,
        };
        let mut frame_size = (frame.width, frame.height);
        bridge.send(RealtimeInbound::TurnWithFrame {
            frame,
            text: instruction.to_string(),
        })?;

        let mut summary = String::new();
        let mut turn_actions: usize = 0;
        let mut turn_saw_terminal = false;
        let mut turn_saw_open_app = false;
        let mut continuation_steps: usize = 0;
        let max_steps = cfg.agent.max_steps_per_task.max(1);

        loop {
            let maybe_ev = tokio::select! {
                _ = self.wait_cancelled(my_gen) => {
                    let _ = bridge.send(RealtimeInbound::Interrupt);
                    let _ = bridge.send(RealtimeInbound::Close);
                    return Err("task cancelled".to_string());
                }
                ev = rx.recv() => ev,
            };
            let Some(ev) = maybe_ev else {
                break;
            };
            if self.is_cancelled_for(my_gen) {
                let _ = bridge.send(RealtimeInbound::Interrupt);
                let _ = bridge.send(RealtimeInbound::Close);
                return Err("task cancelled".to_string());
            }
            match ev {
                RealtimeOutbound::AudioDelta { pcm16, sample_rate } => {
                    if cfg.agent.tts_enabled {
                        self.speaker.push_pcm16_bytes(&pcm16, sample_rate);
                    }
                }
                RealtimeOutbound::ActionLine(raw_line, cmd) => {
                    if cmd.is_terminal() {
                        turn_saw_terminal = true;
                    } else if !matches!(
                        cmd,
                        ActionCommand::Say { .. } | ActionCommand::Overlay { .. }
                    ) {
                        turn_actions += 1;
                    }
                    if matches!(
                        cmd,
                        ActionCommand::OpenApp { .. } | ActionCommand::OpenUrl { .. }
                    ) {
                        turn_saw_open_app = true;
                    }
                    self.emit_ink_for_command(&cmd, frame_size, cfg.agent.ink_overlay_enabled);
                    let _ = self.events.send(EngineEvent::ActionEmit {
                        task_id: task_id.to_string(),
                        raw_line: raw_line.clone(),
                        command: cmd.clone(),
                    });
                    if let ActionCommand::Say { ref text } = cmd {
                        let _ = self.events.send(EngineEvent::Say { text: text.clone() });
                        self.maybe_speak_reply(text, cfg);
                    } else if let ActionCommand::Done { summary: ref s } = cmd {
                        summary = s.clone();
                    }
                    let exec = Arc::clone(&self.executor);
                    let cmd_clone = cmd.clone();
                    let res = tokio::task::spawn_blocking(move || {
                        exec.execute_sync(&cmd_clone, frame_size)
                    })
                    .await
                    .map_err(|e| format!("executor task join error: {e}"))?;
                    if !res.ok {
                        let detail = res
                            .detail
                            .clone()
                            .unwrap_or_else(|| "unknown error".to_string());
                        let _ = self.events.send(EngineEvent::Error {
                            message: format!("Action `{raw_line}` failed: {detail}"),
                        });
                    }
                    let _ = self.events.send(EngineEvent::ActionResult {
                        task_id: task_id.to_string(),
                        result: res,
                    });
                    if cmd.is_terminal() {
                        break;
                    }
                }
                RealtimeOutbound::TurnDone => {
                    if !turn_saw_terminal
                        && turn_actions > 0
                        && continuation_steps < max_steps
                        && !self.is_cancelled_for(my_gen)
                    {
                        continuation_steps += 1;
                        let settle_ms = if turn_saw_open_app { 750 } else { 220 };
                        turn_actions = 0;
                        turn_saw_terminal = false;
                        turn_saw_open_app = false;
                        if !self.sleep_cancellable(settle_ms, my_gen).await {
                            let _ = bridge.send(RealtimeInbound::Close);
                            return Err("task cancelled".to_string());
                        }
                        let follow_up = format!(
                            "Previous step executed. Look carefully at the updated screen and continue completing the user's goal ({instruction}). Emit the remaining GUI commands, or `done \"...\"` if completely finished."
                        );
                        if let Ok(next_frame) = self.capture_fresh_frame().await {
                            frame_size = (next_frame.width, next_frame.height);
                            let _ = bridge.send(RealtimeInbound::TurnWithFrame {
                                frame: next_frame,
                                text: follow_up,
                            });
                        } else {
                            let _ = bridge.send(RealtimeInbound::UserText(follow_up));
                        }
                        continue;
                    }
                    break;
                }
                RealtimeOutbound::Error(msg) => {
                    let _ = bridge.send(RealtimeInbound::Close);
                    return Err(msg);
                }
                _ => {}
            }
        }
        let _ = bridge.send(RealtimeInbound::Close);
        Ok(if summary.is_empty() {
            "realtime turn completed".to_string()
        } else {
            summary
        })
    }
}

fn build_structured_fast_prompt(
    original_goal: &str,
    active_plan: Option<&str>,
    step_log: &[String],
    fg_window: Option<&(String, bool)>,
    round: usize,
) -> String {
    let fg_line = fg_window
        .filter(|(t, _)| !t.trim().is_empty() && !t.contains("MiniSkydive-rs"))
        .map(|(t, is_max)| {
            format!(
                "[Foreground Window] title=\"{t}\" state={}\n",
                if *is_max { "maximized" } else { "normal" }
            )
        })
        .unwrap_or_default();
    if round == 0 && active_plan.is_none() && step_log.is_empty() {
        return format!("{fg_line}{original_goal}");
    }
    let mut out = format!("{fg_line}[Original User Goal]\n{original_goal}\n");
    if let Some(plan) = active_plan {
        out.push_str(&format!("\n[Active Milestone Plan]\n{plan}\n"));
    }
    if !step_log.is_empty() {
        out.push_str("\n[Recent Executed Steps]\n");
        let start = step_log.len().saturating_sub(6);
        for line in &step_log[start..] {
            out.push_str("- ");
            out.push_str(line);
            out.push('\n');
        }
    }
    out.push_str(
        "\nInspect the latest screenshot (red crosshair marks last pointer landing point). If still loading/skeleton, emit `wait 1800`. If a dismissible popup blocks the target, close it first. If blocked by mandatory login/CAPTCHA, emit `say` and `noop`. Otherwise execute the next step.",
    );
    out
}

fn build_reflect_context(
    original_goal: &str,
    active_plan: Option<&str>,
    step_log: &[String],
    fg_window: Option<&(String, bool)>,
    stuck_alert: Option<&str>,
) -> String {
    let mut out = format!("[Original User Goal]\n{original_goal}\n");
    if let Some((t, is_max)) = fg_window
        && !t.trim().is_empty()
        && !t.contains("MiniSkydive-rs")
    {
        out.push_str(&format!(
            "[Foreground Window] title=\"{t}\" state={}\n",
            if *is_max { "maximized" } else { "normal" }
        ));
    }
    if let Some(plan) = active_plan {
        out.push_str(&format!("\n[Previous Milestone Plan]\n{plan}\n"));
    }
    if !step_log.is_empty() {
        out.push_str("\n[Executed Step Log]\n");
        for line in step_log {
            out.push_str("- ");
            out.push_str(line);
            out.push('\n');
        }
    }
    if let Some(alert) = stuck_alert {
        out.push_str(&format!("\n{alert}\n"));
    }
    out
}

fn map_overlay_payload(
    kind: &str,
    payload: &serde_json::Value,
    frame_size: (u32, u32),
    coord_mode: CoordMode,
) -> serde_json::Value {
    let (w, h) = frame_size;
    let mut out = payload.clone();
    let Some(obj) = out.as_object_mut() else {
        return out;
    };
    match kind {
        "pen" | "marker" => {
            if let Some(pts) = payload.get("points").and_then(|v| v.as_array()) {
                let mapped: Vec<serde_json::Value> = pts
                    .iter()
                    .filter_map(|p| {
                        let arr = p.as_array()?;
                        let x = arr.first()?.as_i64()? as i32;
                        let y = arr.get(1)?.as_i64()? as i32;
                        Some(serde_json::json!([
                            coord_mode.map_x(x, w),
                            coord_mode.map_y(y, h)
                        ]))
                    })
                    .collect();
                obj.insert("points".to_string(), serde_json::Value::Array(mapped));
            }
        }
        "circle" => {
            if let (Some(cx), Some(cy), Some(r)) = (
                payload.get("cx").and_then(|v| v.as_i64()),
                payload.get("cy").and_then(|v| v.as_i64()),
                payload.get("r").and_then(|v| v.as_i64()),
            ) {
                obj.insert(
                    "cx".to_string(),
                    serde_json::json!(coord_mode.map_x(cx as i32, w)),
                );
                obj.insert(
                    "cy".to_string(),
                    serde_json::json!(coord_mode.map_y(cy as i32, h)),
                );
                obj.insert(
                    "r".to_string(),
                    serde_json::json!(coord_mode.map_radius(r as i32, w, h)),
                );
            }
        }
        "ellipse" => {
            if let (Some(cx), Some(cy), Some(rx), Some(ry)) = (
                payload.get("cx").and_then(|v| v.as_i64()),
                payload.get("cy").and_then(|v| v.as_i64()),
                payload.get("rx").and_then(|v| v.as_i64()),
                payload.get("ry").and_then(|v| v.as_i64()),
            ) {
                let pcx = coord_mode.map_x(cx as i32, w);
                let pcy = coord_mode.map_y(cy as i32, h);
                let prx = (coord_mode.map_x((cx + rx) as i32, w) - pcx).abs().max(4);
                let pry = (coord_mode.map_y((cy + ry) as i32, h) - pcy).abs().max(4);
                obj.insert("cx".to_string(), serde_json::json!(pcx));
                obj.insert("cy".to_string(), serde_json::json!(pcy));
                obj.insert("rx".to_string(), serde_json::json!(prx));
                obj.insert("ry".to_string(), serde_json::json!(pry));
            }
        }
        _ => {}
    }
    out
}

fn is_explicit_reset_phrase(text: &str) -> bool {
    let trimmed = text.trim();
    if [
        "取消",
        "停止",
        "不要了",
        "别做了",
        "重来",
        "cancel",
        "stop",
        "never mind",
    ]
    .iter()
    .any(|p| trimmed.starts_with(p))
    {
        return true;
    }
    // Only treat "算了" as a full context wipe when spoken as a short standalone cancellation,
    // NOT when followed by a replacement request like "算了，画中国象棋吧".
    trimmed.starts_with("算了") && trimmed.chars().count() <= 6
}

fn action_signature(cmd: &ActionCommand) -> Option<String> {
    match cmd {
        ActionCommand::Click { x, y } => Some(format!("click:{}:{}", x / 16, y / 16)),
        ActionCommand::DoubleClick { x, y } => Some(format!("dbl:{}:{}", x / 16, y / 16)),
        ActionCommand::RightClick { x, y } => Some(format!("rclick:{}:{}", x / 16, y / 16)),
        ActionCommand::Drag { x1, y1, x2, y2 } => Some(format!(
            "drag:{}:{}:{}:{}",
            x1 / 24,
            y1 / 24,
            x2 / 24,
            y2 / 24
        )),
        ActionCommand::Stroke { points } => {
            let first = points.first().copied().unwrap_or((0, 0));
            let last = points.last().copied().unwrap_or((0, 0));
            Some(format!(
                "stroke:{}:{}:{}:{}:{}",
                points.len(),
                first.0 / 24,
                first.1 / 24,
                last.0 / 24,
                last.1 / 24
            ))
        }
        ActionCommand::Circle { cx, cy, r, .. } => {
            Some(format!("circle:{}:{}:{}", cx / 24, cy / 24, r / 16))
        }
        ActionCommand::Ellipse { cx, cy, rx, ry, .. } => Some(format!(
            "ellipse:{}:{}:{}:{}",
            cx / 24,
            cy / 24,
            rx / 16,
            ry / 16
        )),
        ActionCommand::Hotkey { keys } => Some(format!("key:{}", keys.to_ascii_lowercase())),
        ActionCommand::Type { text } => Some(format!("type:{text}")),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn generation_bump_preempts_old_task_even_after_executor_reset() {
        let mut cfg = AppConfig::default();
        cfg.agent.dry_run = true;
        let rt = SkyDiveRuntime::new(cfg).expect("dry-run runtime");
        let gen1 = rt.task_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = rt.gen_tx.send(gen1);
        assert!(!rt.is_cancelled_for(gen1));

        // Simulate a newer task stopping the old one and resetting the shared executor cancel token.
        rt.stop_current_task("superseded").await;
        let gen2 = rt.task_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = rt.gen_tx.send(gen2);
        rt.executor.reset_cancel();

        // Old task MUST remain cancelled while the new task stays active.
        assert!(rt.is_cancelled_for(gen1));
        assert!(!rt.is_cancelled_for(gen2));
    }
}
