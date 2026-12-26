//! Real-time audio pipeline:
//! - Linear PCM16 resampling + WAV encoding (`wav`)
//! - Streaming energy/dBFS Voice Activity Detection with speech onset, partial utterance ticks,
//!   and hangover endpointing (`vad`)
//! - OpenAI-compatible HTTP multipart ASR client (`asr`)
//! - Cross-platform `cpal` live microphone capture (`mic`, gated by `--features audio`)

pub mod asr;
pub mod mic;
pub mod realtime_asr;
pub mod speaker;
pub mod vad;

/// Linearly resamples mono PCM16 samples from `src_rate` Hz to `dst_rate` Hz.
pub fn resample_pcm16(samples: &[i16], src_rate: u32, dst_rate: u32) -> Vec<i16> {
    if samples.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return samples.to_vec();
    }
    let out_len = ((samples.len() as u64).saturating_mul(u64::from(dst_rate)) / u64::from(src_rate))
        .max(1) as usize;
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos.floor() as usize).min(samples.len() - 1);
        let next = (idx + 1).min(samples.len() - 1);
        let frac = pos - idx as f64;
        let v = f64::from(samples[idx]) * (1.0 - frac) + f64::from(samples[next]) * frac;
        out.push(v.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16);
    }
    out
}

/// Encodes mono PCM16 samples into a standard 44-byte-header RIFF/WAVE buffer.
pub fn encode_wav_pcm16(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate.saturating_mul(2);
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM linear
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Converts raw little-endian PCM16 bytes into `Vec<i16>`.
pub fn pcm16_bytes_to_samples(bytes: &[u8]) -> Vec<i16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| i16::from_le_bytes(*chunk))
        .collect()
}

/// Converts `i16` samples into raw little-endian PCM16 bytes.
pub fn samples_to_pcm16_bytes(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resamples_and_encodes_valid_wav() {
        let src: Vec<i16> = (0..480).map(|i| ((i % 20) as i16 - 10) * 1000).collect();
        let down = resample_pcm16(&src, 48_000, 16_000);
        assert_eq!(down.len(), 160);
        let wav = encode_wav_pcm16(&down, 16_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(wav.len(), 44 + 160 * 2);
    }
}
