//! Cross-platform full-duplex audio output (`cpal` PCM16 streaming + native OS TTS fallback)
//! with atomic playback tracking and instant barge-in cancellation for echo suppression.

use std::collections::VecDeque;
use std::process::Child;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::types::now_ms;

/// Shared handle controlling both streaming PCM16 audio output and native OS TTS playback.
#[derive(Clone)]
pub struct SpeakerHandle {
    pcm_queue: Arc<Mutex<VecDeque<i16>>>,
    pcm_rate_hz: Arc<AtomicU64>,
    playing_pcm: Arc<AtomicBool>,
    playing_tts: Arc<AtomicBool>,
    last_audio_ms: Arc<AtomicU64>,
    tts_child: Arc<Mutex<Option<Child>>>,
    #[cfg(feature = "audio")]
    _output_stop: Arc<Mutex<Option<std::sync::mpsc::Sender<()>>>>,
}

impl Default for SpeakerHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeakerHandle {
    /// Initializes a speaker controller. If the `audio` feature is enabled and an OS default
    /// output device is available, starts a persistent low-latency `cpal` playback thread.
    pub fn new() -> Self {
        let pcm_queue = Arc::new(Mutex::new(VecDeque::<i16>::with_capacity(48_000)));
        let pcm_rate_hz = Arc::new(AtomicU64::new(24_000));
        let playing_pcm = Arc::new(AtomicBool::new(false));
        let playing_tts = Arc::new(AtomicBool::new(false));
        let last_audio_ms = Arc::new(AtomicU64::new(0));
        let tts_child = Arc::new(Mutex::new(None));

        #[cfg(feature = "audio")]
        let output_stop = {
            let stop = spawn_cpal_output(
                Arc::clone(&pcm_queue),
                Arc::clone(&pcm_rate_hz),
                Arc::clone(&playing_pcm),
                Arc::clone(&last_audio_ms),
            );
            Arc::new(Mutex::new(stop))
        };

        Self {
            pcm_queue,
            pcm_rate_hz,
            playing_pcm,
            playing_tts,
            last_audio_ms,
            tts_child,
            #[cfg(feature = "audio")]
            _output_stop: output_stop,
        }
    }

    /// Returns `true` if audio (PCM or TTS) is currently playing or stopped within `tail_ms`.
    pub fn is_active_or_tail(&self, tail_ms: u64) -> bool {
        if self.playing_pcm.load(Ordering::Acquire) || self.playing_tts.load(Ordering::Acquire) {
            return true;
        }
        let last = self.last_audio_ms.load(Ordering::Acquire);
        last > 0 && now_ms().saturating_sub(last) <= tail_ms
    }

    /// Enqueues mono PCM16 samples (typically 24 kHz from Realtime WS) for immediate playback.
    pub fn push_pcm16_bytes(&self, pcm_bytes: &[u8], sample_rate: u32) {
        if pcm_bytes.is_empty() {
            return;
        }
        let samples = super::pcm16_bytes_to_samples(pcm_bytes);
        if samples.is_empty() {
            return;
        }
        self.pcm_rate_hz
            .store(u64::from(sample_rate.max(8_000)), Ordering::Release);
        self.playing_pcm.store(true, Ordering::Release);
        self.last_audio_ms.store(now_ms(), Ordering::Release);
        if let Ok(mut q) = self.pcm_queue.lock() {
            // Cap buffer to ~8s to avoid runaway latency.
            let max_len = (sample_rate as usize).saturating_mul(8);
            if q.len() + samples.len() > max_len {
                let drop_n = (q.len() + samples.len()).saturating_sub(max_len);
                for _ in 0..drop_n {
                    let _ = q.pop_front();
                }
            }
            q.extend(samples);
        }
    }

    /// Speaks short natural-language responses (`say` / `done`) using the host OS TTS engine.
    /// Non-blocking; any previous TTS utterance is cancelled immediately.
    pub fn speak_text(&self, text: &str) {
        let cleaned = text.trim();
        if cleaned.is_empty() {
            return;
        }
        self.stop_tts_only();
        let text_owned = cleaned.to_string();
        let playing_tts = Arc::clone(&self.playing_tts);
        let last_audio_ms = Arc::clone(&self.last_audio_ms);
        let child_slot = Arc::clone(&self.tts_child);

        std::thread::Builder::new()
            .name("miniskydive-tts".to_string())
            .spawn(move || {
                let spawn_res = spawn_os_tts_process(&text_owned);
                let Ok(mut child) = spawn_res else {
                    return;
                };
                playing_tts.store(true, Ordering::Release);
                last_audio_ms.store(now_ms(), Ordering::Release);
                if let Ok(mut slot) = child_slot.lock() {
                    if let Some(mut prev) = slot.take() {
                        let _ = prev.kill();
                        let _ = prev.wait();
                    }
                    *slot = Some(child);
                } else {
                    let _ = child.kill();
                    playing_tts.store(false, Ordering::Release);
                    return;
                }

                // Poll child completion so `stop()` can lock and kill it cleanly without deadlock.
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(40));
                    let finished = if let Ok(mut slot) = child_slot.lock() {
                        match slot.as_mut() {
                            Some(c) => match c.try_wait() {
                                Ok(Some(_)) | Err(_) => {
                                    *slot = None;
                                    true
                                }
                                Ok(None) => false,
                            },
                            None => true,
                        }
                    } else {
                        true
                    };
                    if finished {
                        break;
                    }
                    last_audio_ms.store(now_ms(), Ordering::Release);
                }
                last_audio_ms.store(now_ms(), Ordering::Release);
                playing_tts.store(false, Ordering::Release);
            })
            .ok();
    }

    /// Immediately stops all in-flight PCM16 and TTS audio playback (for voice barge-in / Esc).
    pub fn stop(&self) {
        if let Ok(mut q) = self.pcm_queue.lock() {
            q.clear();
        }
        self.playing_pcm.store(false, Ordering::Release);
        self.stop_tts_only();
    }

    fn stop_tts_only(&self) {
        if let Ok(mut slot) = self.tts_child.lock()
            && let Some(mut child) = slot.take()
        {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.playing_tts.store(false, Ordering::Release);
    }
}

fn spawn_os_tts_process(text: &str) -> Result<Child, String> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let ps = r#"
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.Rate = 2
$s.Speak($env:MSD_TTS_TEXT)
"#;
        std::process::Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", ps])
            .env("MSD_TTS_TEXT", text)
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .map_err(|e| format!("failed to spawn Windows TTS: {e}"))
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("say")
            .arg(text)
            .spawn()
            .map_err(|e| format!("failed to spawn macOS say: {e}"))
    }
    #[cfg(target_os = "linux")]
    {
        std::process::Command::new("spd-say")
            .arg(text)
            .spawn()
            .or_else(|_| std::process::Command::new("espeak-ng").arg(text).spawn())
            .map_err(|e| format!("failed to spawn Linux TTS: {e}"))
    }
}

#[cfg(feature = "audio")]
fn spawn_cpal_output(
    pcm_queue: Arc<Mutex<VecDeque<i16>>>,
    pcm_rate_hz: Arc<AtomicU64>,
    playing_pcm: Arc<AtomicBool>,
    last_audio_ms: Arc<AtomicU64>,
) -> Option<std::sync::mpsc::Sender<()>> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
    std::thread::Builder::new()
        .name("miniskydive-speaker".to_string())
        .spawn(move || {
            let host = cpal::default_host();
            let Some(device) = host.default_output_device() else {
                return;
            };
            let Ok(supported) = device.default_output_config() else {
                return;
            };
            let dst_rate = supported.sample_rate().max(8_000);
            let channels = usize::from(supported.channels().max(1));
            let err_fn = |err| tracing::debug!("speaker stream error: {err}");

            let mut phase: f64 = 0.0;
            let mut cur_sample: i16 = 0;

            let q_clone = Arc::clone(&pcm_queue);
            let rate_clone = Arc::clone(&pcm_rate_hz);
            let play_clone = Arc::clone(&playing_pcm);
            let ts_clone = Arc::clone(&last_audio_ms);

            let mut next_sample = move || -> i16 {
                let src_rate = rate_clone.load(Ordering::Acquire).max(8_000) as f64;
                let step = src_rate / f64::from(dst_rate);
                phase += step;
                let advance = phase.floor() as usize;
                phase -= advance as f64;
                if advance > 0
                    && let Ok(mut q) = q_clone.lock()
                {
                    if q.is_empty() {
                        cur_sample = 0;
                        if play_clone.swap(false, Ordering::AcqRel) {
                            ts_clone.store(now_ms(), Ordering::Release);
                        }
                    } else {
                        for _ in 0..advance {
                            if let Some(s) = q.pop_front() {
                                cur_sample = s;
                            } else {
                                cur_sample = 0;
                                break;
                            }
                        }
                        ts_clone.store(now_ms(), Ordering::Release);
                    }
                }
                cur_sample
            };

            let stream_res = match supported.sample_format() {
                cpal::SampleFormat::F32 => device.build_output_stream(
                    supported.into(),
                    move |data: &mut [f32], _| {
                        for frame in data.chunks_mut(channels) {
                            let s = f32::from(next_sample()) / 32768.0;
                            for ch in frame.iter_mut() {
                                *ch = s;
                            }
                        }
                    },
                    err_fn,
                    None,
                ),
                cpal::SampleFormat::I16 => device.build_output_stream(
                    supported.into(),
                    move |data: &mut [i16], _| {
                        for frame in data.chunks_mut(channels) {
                            let s = next_sample();
                            for ch in frame.iter_mut() {
                                *ch = s;
                            }
                        }
                    },
                    err_fn,
                    None,
                ),
                _ => return,
            };

            let Ok(stream) = stream_res else {
                return;
            };
            if stream.play().is_err() {
                return;
            }
            let _ = stop_rx.recv();
            drop(stream);
        })
        .ok()?;
    Some(stop_tx)
}
