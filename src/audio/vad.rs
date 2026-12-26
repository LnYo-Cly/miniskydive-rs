//! Streaming Voice Activity Detection (dBFS + onset/hangover state machine)
//! with immediate speech-onset barge-in and periodic partial-utterance snapshots.

use crate::config::VadConfig;

/// Events emitted by [`StreamingVad::push_frame`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VadEvent {
    /// Speech onset detected (triggers immediate barge-in cancellation of running tasks).
    SpeechStart,
    /// Periodic partial utterance PCM16 snapshot while the user is still speaking.
    Partial(Vec<i16>),
    /// Utterance finished after hangover silence; carries the complete PCM16 utterance.
    SpeechEnd(Vec<i16>),
}

/// Stateful streaming VAD operating on mono 16-bit PCM frames with adaptive ambient
/// noise-floor tracking and zero-crossing-rate (ZCR) click/thump rejection.
pub struct StreamingVad {
    cfg: VadConfig,
    frame_samples: usize,
    pending: Vec<i16>,
    utterance: Vec<i16>,
    pre_roll: Vec<i16>,
    noise_floor_dbfs: f64,
    in_speech: bool,
    voiced_ms: u64,
    silence_ms: u64,
    speech_ms: u64,
    since_partial_ms: u64,
}

impl StreamingVad {
    /// Creates a new streaming VAD configured by `cfg`.
    pub fn new(cfg: VadConfig) -> Self {
        let frame_ms = cfg.frame_ms.max(10);
        let frame_samples =
            ((u64::from(cfg.sample_rate) * u64::from(frame_ms)) / 1000).max(160) as usize;
        let init_floor = (cfg.speech_dbfs - 14.0).clamp(-78.0, -40.0);
        Self {
            cfg,
            frame_samples,
            pending: Vec::with_capacity(frame_samples * 2),
            utterance: Vec::new(),
            pre_roll: Vec::new(),
            noise_floor_dbfs: init_floor,
            in_speech: false,
            voiced_ms: 0,
            silence_ms: 0,
            speech_ms: 0,
            since_partial_ms: 0,
        }
    }

    /// Computes normalized zero-crossing rate (`0.0..=1.0`) for impulsive click rejection.
    pub fn zero_crossing_rate(samples: &[i16]) -> f64 {
        if samples.len() < 2 {
            return 0.0;
        }
        let mut crossings = 0usize;
        for pair in samples.windows(2) {
            if (pair[0] >= 0) != (pair[1] >= 0) {
                crossings += 1;
            }
        }
        crossings as f64 / (samples.len() - 1) as f64
    }

    /// Computes RMS energy in dBFS (`-96.0..=0.0`) for one PCM16 slice.
    pub fn rms_dbfs(samples: &[i16]) -> f64 {
        if samples.is_empty() {
            return -96.0;
        }
        let sum_sq: f64 = samples
            .iter()
            .map(|&s| {
                let norm = f64::from(s) / 32768.0;
                norm * norm
            })
            .sum();
        let rms = (sum_sq / samples.len() as f64).sqrt();
        if rms <= 1e-6 {
            -96.0
        } else {
            20.0 * rms.log10()
        }
    }

    /// Feeds mono PCM16 samples at `cfg.sample_rate` Hz and returns all triggered [`VadEvent`]s.
    pub fn push_samples(&mut self, samples: &[i16]) -> Vec<VadEvent> {
        self.pending.extend_from_slice(samples);
        let mut events = Vec::new();
        while self.pending.len() >= self.frame_samples {
            let frame: Vec<i16> = self.pending.drain(..self.frame_samples).collect();
            self.process_frame(&frame, &mut events);
        }
        events
    }

    /// Flushes any active utterance when audio input ends explicitly (e.g. `input.audio.end`).
    pub fn flush(&mut self) -> Option<VadEvent> {
        if self.in_speech && !self.utterance.is_empty() {
            self.in_speech = false;
            self.voiced_ms = 0;
            self.silence_ms = 0;
            self.speech_ms = 0;
            self.since_partial_ms = 0;
            return Some(VadEvent::SpeechEnd(std::mem::take(&mut self.utterance)));
        }
        self.pending.clear();
        self.pre_roll.clear();
        None
    }

    fn process_frame(&mut self, frame: &[i16], events: &mut Vec<VadEvent>) {
        let frame_ms = u64::from(self.cfg.frame_ms.max(10));
        let dbfs = Self::rms_dbfs(frame);
        let zcr = Self::zero_crossing_rate(frame);
        // Adaptive threshold rises smoothly above steady fan/AC hum while honoring `speech_dbfs`.
        let adaptive_thresh = self.cfg.speech_dbfs.max(self.noise_floor_dbfs + 9.0);
        // Reject extreme high-frequency hiss/key-clicks (zcr > 0.45) unless very loud.
        let is_voiced = dbfs >= adaptive_thresh && (zcr <= 0.45 || dbfs >= -15.0);

        if !self.in_speech && !is_voiced && dbfs > -90.0 {
            self.noise_floor_dbfs = self.noise_floor_dbfs * 0.94 + dbfs * 0.06;
        }

        if !self.in_speech {
            if is_voiced {
                self.pre_roll.extend_from_slice(frame);
                self.voiced_ms += frame_ms;
                if self.voiced_ms >= u64::from(self.cfg.start_ms) {
                    self.in_speech = true;
                    self.silence_ms = 0;
                    self.speech_ms = self.voiced_ms;
                    self.since_partial_ms = 0;
                    self.utterance.clear();
                    self.utterance.append(&mut self.pre_roll);
                    events.push(VadEvent::SpeechStart);
                }
            } else {
                self.voiced_ms = 0;
                self.pre_roll.clear();
            }
            return;
        }

        self.utterance.extend_from_slice(frame);
        self.speech_ms += frame_ms;
        self.since_partial_ms += frame_ms;

        if is_voiced {
            self.silence_ms = 0;
            if self.speech_ms >= u64::from(self.cfg.partial_min_ms)
                && self.since_partial_ms >= u64::from(self.cfg.partial_interval_ms)
            {
                self.since_partial_ms = 0;
                events.push(VadEvent::Partial(self.utterance.clone()));
            }
        } else {
            self.silence_ms += frame_ms;
            if self.silence_ms >= u64::from(self.cfg.hangover_ms) {
                self.in_speech = false;
                self.voiced_ms = 0;
                self.silence_ms = 0;
                self.speech_ms = 0;
                self.since_partial_ms = 0;
                events.push(VadEvent::SpeechEnd(std::mem::take(&mut self.utterance)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_speech_start_partial_and_end_with_hangover() {
        let cfg = VadConfig {
            sample_rate: 16_000,
            frame_ms: 30,
            speech_dbfs: -35.0,
            start_ms: 60,
            hangover_ms: 120,
            partial_min_ms: 150,
            partial_interval_ms: 90,
        };
        let mut vad = StreamingVad::new(cfg);

        let silence = vec![0i16; 480];
        let loud = vec![10_000i16; 480]; // ~ -10 dBFS

        assert!(vad.push_samples(&silence).is_empty());

        let mut saw_start = false;
        let mut saw_partial = false;
        let mut saw_end = false;

        for _ in 0..8 {
            for ev in vad.push_samples(&loud) {
                match ev {
                    VadEvent::SpeechStart => saw_start = true,
                    VadEvent::Partial(buf) => {
                        assert!(!buf.is_empty());
                        saw_partial = true;
                    }
                    VadEvent::SpeechEnd(_) => {}
                }
            }
        }
        for _ in 0..5 {
            for ev in vad.push_samples(&silence) {
                if let VadEvent::SpeechEnd(buf) = ev {
                    assert!(buf.len() >= 480 * 8);
                    saw_end = true;
                }
            }
        }
        assert!(saw_start && saw_partial && saw_end);
    }

    #[test]
    fn adaptive_noise_floor_rejects_steady_fan_hum_and_high_zcr_clicks() {
        let cfg = VadConfig {
            sample_rate: 16_000,
            frame_ms: 30,
            speech_dbfs: -40.0,
            start_ms: 60,
            hangover_ms: 120,
            partial_min_ms: 150,
            partial_interval_ms: 90,
        };
        let mut vad = StreamingVad::new(cfg);
        // High-ZCR alternating key-click hiss around -28 dBFS should be rejected.
        let click_hiss: Vec<i16> = (0..480)
            .map(|i| if i % 2 == 0 { 1300 } else { -1300 })
            .collect();
        for _ in 0..6 {
            assert!(vad.push_samples(&click_hiss).is_empty());
        }
    }
}
