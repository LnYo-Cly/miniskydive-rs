//! Cross-platform live microphone capture (`cpal`) emitting resampled 16 kHz mono PCM16 chunks.

use tokio::sync::mpsc;

/// Handle keeping the live microphone capture stream alive until dropped.
pub struct MicStreamHandle {
    #[cfg(feature = "audio")]
    _stop_tx: std::sync::mpsc::Sender<()>,
}

/// Starts capturing the OS default input microphone and streams 16 kHz mono PCM16 chunks over the
/// returned unbounded channel.
#[cfg(feature = "audio")]
pub fn start_mic_capture(
    target_sample_rate: u32,
) -> Result<(MicStreamHandle, mpsc::UnboundedReceiver<Vec<i16>>), String> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    let (pcm_tx, pcm_rx) = mpsc::unbounded_channel::<Vec<i16>>();
    let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();

    std::thread::Builder::new()
        .name("miniskydive-mic".to_string())
        .spawn(move || {
            let host = cpal::default_host();
            let Some(device) = host.default_input_device() else {
                let _ = ready_tx.send(Err("no default input microphone device found".to_string()));
                return;
            };
            let supported = match device.default_input_config() {
                Ok(c) => c,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("failed to query default mic config: {e}")));
                    return;
                }
            };
            let src_rate = supported.sample_rate();
            let channels = usize::from(supported.channels().max(1));
            let err_fn = |err| tracing::debug!("microphone stream error: {err}");

            let stream_res = match supported.sample_format() {
                cpal::SampleFormat::I16 => {
                    let tx = pcm_tx.clone();
                    device.build_input_stream(
                        supported.into(),
                        move |data: &[i16], _| {
                            let mono = downmix_i16(data, channels);
                            let resampled =
                                super::resample_pcm16(&mono, src_rate, target_sample_rate);
                            let _ = tx.send(resampled);
                        },
                        err_fn,
                        None,
                    )
                }
                cpal::SampleFormat::F32 => {
                    let tx = pcm_tx.clone();
                    device.build_input_stream(
                        supported.into(),
                        move |data: &[f32], _| {
                            let mono = downmix_f32_to_i16(data, channels);
                            let resampled =
                                super::resample_pcm16(&mono, src_rate, target_sample_rate);
                            let _ = tx.send(resampled);
                        },
                        err_fn,
                        None,
                    )
                }
                other => {
                    let _ = ready_tx.send(Err(format!("unsupported microphone format: {other:?}")));
                    return;
                }
            };

            let stream = match stream_res {
                Ok(s) => s,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("failed to build mic input stream: {e}")));
                    return;
                }
            };
            if let Err(e) = stream.play() {
                let _ = ready_tx.send(Err(format!("failed to start mic stream: {e}")));
                return;
            }
            let _ = ready_tx.send(Ok(()));
            let _ = stop_rx.recv();
            drop(stream);
        })
        .map_err(|e| format!("failed to spawn mic capture thread: {e}"))?;

    ready_rx
        .recv()
        .map_err(|_| "mic capture thread exited before initialization".to_string())??;
    Ok((MicStreamHandle { _stop_tx: stop_tx }, pcm_rx))
}

#[cfg(not(feature = "audio"))]
pub fn start_mic_capture(
    _target_sample_rate: u32,
) -> Result<(MicStreamHandle, mpsc::UnboundedReceiver<Vec<i16>>), String> {
    Err("built without `audio` feature; rebuild with `--features audio`".to_string())
}

#[cfg(feature = "audio")]
fn downmix_i16(interleaved: &[i16], channels: usize) -> Vec<i16> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    interleaved
        .chunks(channels)
        .map(|frame| {
            let sum: i32 = frame.iter().map(|&s| i32::from(s)).sum();
            (sum / frame.len() as i32) as i16
        })
        .collect()
}

#[cfg(feature = "audio")]
fn downmix_f32_to_i16(interleaved: &[f32], channels: usize) -> Vec<i16> {
    interleaved
        .chunks(channels.max(1))
        .map(|frame| {
            let avg = frame.iter().copied().sum::<f32>() / frame.len() as f32;
            (avg.clamp(-1.0, 1.0) * 32767.0).round() as i16
        })
        .collect()
}
