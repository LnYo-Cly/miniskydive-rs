//! Full-duplex async runtime orchestrating:
//! - Fast no-CoT streaming actions executed immediately line-by-line while tokens arrive
//! - Post-action low-thinking JSON reflection (`task_completed` / `should_continue`)
//! - Cooperative `CancelToken` interruption (aborts in-flight LLM stream + `DirectDesktop` gestures)
//! - Shared append-only multimodal memory and proactive screen-change frame watching

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use tokio::sync::{Mutex, RwLock, broadcast, mpsc};
use uuid::Uuid;

use crate::audio::asr::{HttpAsrClient, is_voice_filler};
use crate::audio::mic::{MicStreamHandle, start_mic_capture};
use crate::audio::vad::{StreamingVad, VadEvent};
use crate::config::{AppConfig, LlmDialect};
use crate::esc_monitor::{EscMonitorHandle, EscSignal, spawn_esc_monitor};
use crate::executor::DoAnythingExecutor;
use crate::llm::http_vlm::HttpVlmClient;
use crate::llm::realtime::{RealtimeBridge, RealtimeInbound, RealtimeOutbound};
use crate::memory::{MemoryStats, SharedMemory};
use crate::types::{ActionCommand, EngineEvent, ScreenFrame};

/// Shared full-duplex agent runtime driving one desktop session.
pub struct SkyDiveRuntime {
    pub cfg: RwLock<AppConfig>,
    pub executor: Arc<DoAnythingExecutor>,
    pub memory: Mutex<SharedMemory>,
    pub http_vlm: HttpVlmClient,
    pub asr: HttpAsrClient,
    pub latest_frame: RwLock<Option<ScreenFrame>>,
    pub events: broadcast::Sender<EngineEvent>,
    pub paused: AtomicBool,
    active_task: Mutex<Option<String>>,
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
        let (events, _) = broadcast::channel(256);
        Ok(Arc::new(Self {
            cfg: RwLock::new(cfg),
            executor: Arc::new(executor),
            memory: Mutex::new(memory),
            http_vlm,
            asr,
            latest_frame: RwLock::new(None),
            events,
            paused: AtomicBool::new(false),
            active_task: Mutex::new(None),
        }))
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

            // Optional native full-duplex Realtime WS bridge for zero-ASR voice interaction.
            let mut realtime_bridge: Option<RealtimeBridge> = None;
            if is_realtime {
                match RealtimeBridge::connect(&cfg_snap.llm).await {
                    Ok((bridge, mut out_rx)) => {
                        if let Ok(frame) = rt.capture_fresh_frame().await {
                            let _ = bridge.send(RealtimeInbound::ScreenJpeg(frame));
                        }
                        let rt_out = Arc::clone(&rt);
                        tokio::spawn(async move {
                            while let Some(ev) = out_rx.recv().await {
                                match ev {
                                    RealtimeOutbound::SpeechStarted => {
                                        rt_out.stop_current_task("realtime_speech_barge_in").await;
                                    }
                                    RealtimeOutbound::Transcript(t) => {
                                        let _ = rt_out.events.send(EngineEvent::Say {
                                            text: format!("Heard: {t}"),
                                        });
                                    }
                                    RealtimeOutbound::ActionLine(raw_line, cmd) => {
                                        let _ = rt_out.events.send(EngineEvent::ActionEmit {
                                            task_id: "live_voice".to_string(),
                                            raw_line,
                                            command: cmd.clone(),
                                        });
                                        if let ActionCommand::Say { ref text } = cmd {
                                            let _ = rt_out
                                                .events
                                                .send(EngineEvent::Say { text: text.clone() });
                                        }
                                        let frame_size = rt_out
                                            .latest_frame
                                            .read()
                                            .await
                                            .as_ref()
                                            .map(|f| (f.width, f.height))
                                            .unwrap_or((1920, 1080));
                                        let exec = Arc::clone(&rt_out.executor);
                                        let cmd_clone = cmd.clone();
                                        let _ = tokio::task::spawn_blocking(move || {
                                            exec.execute_sync(&cmd_clone, frame_size)
                                        })
                                        .await;
                                    }
                                    RealtimeOutbound::Error(msg) => {
                                        let _ =
                                            rt_out.events.send(EngineEvent::Error { message: msg });
                                    }
                                    _ => {}
                                }
                            }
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
            }

            while let Some(chunk) = pcm_rx.recv().await {
                if rt.paused.load(Ordering::Acquire) {
                    continue;
                }
                let dbfs = StreamingVad::rms_dbfs(&chunk);
                let speaking = dbfs >= vad_cfg.speech_dbfs;
                tick = tick.wrapping_add(1);
                if tick.is_multiple_of(3) {
                    let _ = rt.events.send(EngineEvent::AudioLevel { dbfs, speaking });
                }

                if let Some(ref bridge) = realtime_bridge {
                    let pcm_bytes = crate::audio::samples_to_pcm16_bytes(&chunk);
                    let _ = bridge.send(RealtimeInbound::AudioPcm16(pcm_bytes));
                    if tick.is_multiple_of(50)
                        && let Some(frame) = rt.latest_frame.read().await.clone()
                    {
                        let _ = bridge.send(RealtimeInbound::ScreenJpeg(frame));
                    }
                    continue;
                }

                for ev in vad.push_samples(&chunk) {
                    match ev {
                        VadEvent::SpeechStart => {
                            // Barge-in: stop active task immediately when the user speaks.
                            rt.stop_current_task("voice_barge_in").await;
                        }
                        VadEvent::Partial(_) => {}
                        VadEvent::SpeechEnd(utterance) => {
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
        });

        Ok(mic_handle)
    }

    /// Subscribes to live [`EngineEvent`] broadcasts.
    pub fn subscribe(&self) -> broadcast::Receiver<EngineEvent> {
        self.events.subscribe()
    }

    /// Interrupts the currently running task and any in-flight `DirectDesktop` gesture.
    pub async fn stop_current_task(&self, reason: &str) {
        self.executor.cancel_token().cancel();
        let active = self.active_task.lock().await.take();
        if let Some(task_id) = active {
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
        let quality = self.cfg.read().await.agent.jpeg_quality;
        let exec = Arc::clone(&self.executor);
        let frame = tokio::task::spawn_blocking(move || exec.capture_jpeg(quality))
            .await
            .map_err(|e| format!("capture task join error: {e}"))??;
        *self.latest_frame.write().await = Some(frame.clone());
        Ok(frame)
    }

    /// Spawns a background proactive screen-change watcher powered by `FrameBuffer::diff`.
    pub fn spawn_screen_watcher(self: &Arc<Self>) {
        let rt = Arc::clone(self);
        tokio::spawn(async move {
            loop {
                let (enabled, interval_ms, quality, min_ratio) = {
                    let c = rt.cfg.read().await;
                    (
                        c.agent.proactive_screen_watch,
                        c.agent.watch_interval_ms.max(150),
                        c.agent.jpeg_quality,
                        c.agent.watch_min_change_ratio,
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
        self.executor.reset_cancel();
        let task_id = format!("t_{}", &Uuid::new_v4().simple().to_string()[..10]);
        *self.active_task.lock().await = Some(task_id.clone());
        let _ = self.events.send(EngineEvent::TaskStarted {
            task_id: task_id.clone(),
            instruction: instruction.to_string(),
        });

        let cfg = self.cfg.read().await.clone();
        let outcome = match cfg.llm.dialect {
            LlmDialect::Deepseek => self.run_http_dual_mode(&task_id, instruction, &cfg).await,
            LlmDialect::OpenaiRealtime | LlmDialect::QwenOmniRealtime | LlmDialect::GeminiLive => {
                self.run_realtime_ws(&task_id, instruction, &cfg).await
            }
        };

        *self.active_task.lock().await = None;
        match &outcome {
            Ok(summary) => {
                let _ = self.events.send(EngineEvent::TaskCompleted {
                    task_id,
                    summary: summary.clone(),
                });
            }
            Err(msg) => {
                let _ = self.events.send(EngineEvent::Error {
                    message: msg.clone(),
                });
            }
        }
        outcome
    }

    async fn run_http_dual_mode(
        &self,
        task_id: &str,
        instruction: &str,
        cfg: &AppConfig,
    ) -> Result<String, String> {
        let mut current_goal = instruction.to_string();
        let mut final_summary = String::new();

        for _round in 0..cfg.agent.max_steps_per_task {
            let cancel = self.executor.cancel_token();
            if cancel.is_cancelled() {
                return Err("task cancelled".to_string());
            }

            let cached_frame = self.latest_frame.read().await.clone();
            let frame = match cached_frame {
                Some(f) => f,
                None => self.capture_fresh_frame().await?,
            };
            let frame_size = (frame.width, frame.height);
            let history_snapshot = {
                let mut mem = self.memory.lock().await;
                mem.append("user", current_goal.clone(), Some(frame.clone()));
                mem.turns().to_vec()
            };

            // Stream tokens via SSE and execute every parsed line immediately on arrival.
            let (tx, mut rx) = mpsc::unbounded_channel::<(String, ActionCommand)>();
            let client = self.http_vlm.clone();
            let llm_cfg = cfg.llm.clone();
            let goal_clone = current_goal.clone();
            let frame_clone = frame.clone();
            let stream_task = tokio::spawn(async move {
                client
                    .stream_fast_actions(
                        &llm_cfg,
                        &history_snapshot,
                        &goal_clone,
                        Some(&frame_clone),
                        tx,
                    )
                    .await
            });

            let mut executed_lines = Vec::new();
            let mut saw_done = false;
            while let Some((raw_line, cmd)) = rx.recv().await {
                if self.executor.cancel_token().is_cancelled() {
                    stream_task.abort();
                    return Err("task cancelled".to_string());
                }
                let _ = self.events.send(EngineEvent::ActionEmit {
                    task_id: task_id.to_string(),
                    raw_line: raw_line.clone(),
                    command: cmd.clone(),
                });
                executed_lines.push(raw_line);
                if let ActionCommand::Say { ref text } = cmd {
                    let _ = self.events.send(EngineEvent::Say { text: text.clone() });
                } else if let ActionCommand::Overlay {
                    ref kind,
                    ref payload,
                } = cmd
                {
                    let _ = self.events.send(EngineEvent::InkDraw {
                        kind: kind.clone(),
                        payload: payload.clone(),
                    });
                } else if let ActionCommand::Done { ref summary } = cmd {
                    saw_done = true;
                    final_summary = summary.clone();
                }

                let exec = Arc::clone(&self.executor);
                let cmd_clone = cmd.clone();
                let res =
                    tokio::task::spawn_blocking(move || exec.execute_sync(&cmd_clone, frame_size))
                        .await
                        .map_err(|e| format!("executor task join error: {e}"))?;
                let _ = self.events.send(EngineEvent::ActionResult {
                    task_id: task_id.to_string(),
                    result: res,
                });
                if cmd.is_terminal() {
                    break;
                }
            }

            let raw_text = stream_task
                .await
                .map_err(|e| format!("stream task failed: {e}"))??;
            {
                let mut mem = self.memory.lock().await;
                mem.append(
                    "assistant",
                    if executed_lines.is_empty() {
                        raw_text
                    } else {
                        executed_lines.join("\n")
                    },
                    None,
                );
            }

            if cfg.agent.post_action_settle_ms > 0 {
                tokio::time::sleep(Duration::from_millis(cfg.agent.post_action_settle_ms)).await;
            }
            if saw_done && cfg.agent.reflect_mode != "always" {
                return Ok(final_summary);
            }

            // Post-action low-thinking verification.
            let _ = self.events.send(EngineEvent::ReflectionStarted {
                task_id: task_id.to_string(),
            });
            let post_frame = self.capture_fresh_frame().await.ok();
            let history_after = self.memory.lock().await.turns().to_vec();
            let decision = self
                .http_vlm
                .reflect_after_action(&cfg.llm, &history_after, post_frame.as_ref())
                .await?;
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
                return Ok(summary);
            }
            if !decision.next_action_plan.trim().is_empty() {
                current_goal = decision.next_action_plan;
            }
        }
        Ok(if final_summary.is_empty() {
            "reached max_steps_per_task".to_string()
        } else {
            final_summary
        })
    }

    async fn run_realtime_ws(
        &self,
        task_id: &str,
        instruction: &str,
        cfg: &AppConfig,
    ) -> Result<String, String> {
        let (bridge, mut rx) = RealtimeBridge::connect(&cfg.llm).await?;
        let cached_frame = self.latest_frame.read().await.clone();
        let frame = match cached_frame {
            Some(f) => f,
            None => self.capture_fresh_frame().await?,
        };
        let frame_size = (frame.width, frame.height);
        bridge.send(RealtimeInbound::ScreenJpeg(frame))?;
        bridge.send(RealtimeInbound::UserText(instruction.to_string()))?;

        let mut summary = String::new();
        while let Some(ev) = rx.recv().await {
            if self.executor.cancel_token().is_cancelled() {
                let _ = bridge.send(RealtimeInbound::Interrupt);
                let _ = bridge.send(RealtimeInbound::Close);
                return Err("task cancelled".to_string());
            }
            match ev {
                RealtimeOutbound::ActionLine(raw_line, cmd) => {
                    let _ = self.events.send(EngineEvent::ActionEmit {
                        task_id: task_id.to_string(),
                        raw_line,
                        command: cmd.clone(),
                    });
                    if let ActionCommand::Say { ref text } = cmd {
                        let _ = self.events.send(EngineEvent::Say { text: text.clone() });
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
                    let _ = self.events.send(EngineEvent::ActionResult {
                        task_id: task_id.to_string(),
                        result: res,
                    });
                    if cmd.is_terminal() {
                        break;
                    }
                }
                RealtimeOutbound::TurnDone => break,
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
