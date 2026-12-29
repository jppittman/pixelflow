//! Native Linux audio sink backed directly by ALSA (`libasound`) when the
//! `audio` feature is enabled.
//!
//! Targets the `"default"` PCM device so desktop PulseAudio and PipeWire systems
//! route audio transparently through `pulseaudio-alsa` / `pipewire-alsa` with no
//! separate backend and no `cpal` dependency.

#[cfg(feature = "audio")]
mod imp {
    use crate::error::RuntimeError;
    use std::ffi::{CStr, c_char, c_int, c_uint, c_ulong, c_void};
    use std::num::NonZeroU32;
    use std::ptr;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread::{self, JoinHandle};

    const SND_PCM_STREAM_PLAYBACK: c_int = 0;
    const SND_PCM_FORMAT_FLOAT_LE: c_int = 14;
    const SND_PCM_ACCESS_RW_INTERLEAVED: c_int = 3;

    type SndPcm = c_void;

    #[link(name = "asound")]
    unsafe extern "C" {
        fn snd_pcm_open(
            pcm: *mut *mut SndPcm,
            name: *const c_char,
            stream: c_int,
            mode: c_int,
        ) -> c_int;
        fn snd_pcm_close(pcm: *mut SndPcm) -> c_int;
        fn snd_pcm_set_params(
            pcm: *mut SndPcm,
            format: c_int,
            access: c_int,
            channels: c_uint,
            rate: c_uint,
            soft_resample: c_int,
            latency: c_uint,
        ) -> c_int;
        fn snd_pcm_writei(pcm: *mut SndPcm, buffer: *const c_void, size: c_ulong) -> isize;
        fn snd_pcm_recover(pcm: *mut SndPcm, err: c_int, silent: c_int) -> c_int;
    }

    /// Active ALSA playback thread writing interleaved `f32` PCM frames.
    pub struct LinuxAudioSink {
        stop: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
    }

    impl LinuxAudioSink {
        #[must_use]
        pub fn default_sample_rate() -> NonZeroU32 {
            NonZeroU32::new(48_000).expect("non-zero sample rate")
        }

        fn open_pcm(rate: u32, channels: u32) -> Result<*mut SndPcm, RuntimeError> {
            let mut pcm: *mut SndPcm = ptr::null_mut();
            let name: &CStr = c"default";
            let err = unsafe { snd_pcm_open(&mut pcm, name.as_ptr(), SND_PCM_STREAM_PLAYBACK, 0) };
            if err < 0 || pcm.is_null() {
                return Err(RuntimeError::InitError(format!(
                    "snd_pcm_open(\"default\") failed: {err}"
                )));
            }
            let cfg = unsafe {
                snd_pcm_set_params(
                    pcm,
                    SND_PCM_FORMAT_FLOAT_LE,
                    SND_PCM_ACCESS_RW_INTERLEAVED,
                    channels,
                    rate,
                    1,      // allow soft resampling
                    50_000, // 50ms latency target
                )
            };
            if cfg < 0 {
                unsafe {
                    let _ = snd_pcm_close(pcm);
                }
                return Err(RuntimeError::InitError(format!(
                    "snd_pcm_set_params failed: {cfg}"
                )));
            }
            Ok(pcm)
        }

        fn write_all(pcm: *mut SndPcm, data: &[f32], channels: usize) {
            let mut offset = 0usize;
            let total_frames = data.len() / channels;
            while offset < total_frames {
                let frames = (total_frames - offset) as c_ulong;
                let ptr = unsafe { data.as_ptr().add(offset * channels) as *const c_void };
                let written = unsafe { snd_pcm_writei(pcm, ptr, frames) };
                if written < 0 {
                    let rec = unsafe { snd_pcm_recover(pcm, written as c_int, 1) };
                    assert!(rec >= 0, "ALSA recovery failed: {rec}");
                } else {
                    assert!(written > 0, "ALSA write made no progress");
                    offset += written as usize;
                }
            }
        }

        /// Open a sink pulling directly from an [`AudioTarget`](crate::audio::AudioTarget).
        pub fn open_target(
            mut target: crate::audio::AudioTarget,
            sample_rate: NonZeroU32,
            channels: u16,
            frames_per_buffer: u32,
        ) -> Result<Self, RuntimeError> {
            let rate = sample_rate.get();
            let ch = u32::from(channels.max(1));
            let frames = frames_per_buffer.max(64) as usize;
            let pcm = Self::open_pcm(rate, ch)? as usize;

            let stop = Arc::new(AtomicBool::new(false));
            let stop_bg = Arc::clone(&stop);
            let ch_usize = ch as usize;

            let thread = thread::spawn(move || {
                let pcm = pcm as *mut SndPcm;
                let mut buf = vec![0.0_f32; frames * ch_usize];
                while !stop_bg.load(Ordering::Relaxed) {
                    target.render_frames(&mut buf, ch_usize, |s| s);
                    Self::write_all(pcm, &buf, ch_usize);
                }
                unsafe {
                    let _ = snd_pcm_close(pcm);
                }
            });

            Ok(Self {
                stop,
                thread: Some(thread),
            })
        }
    }

    impl Drop for LinuxAudioSink {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(handle) = self.thread.take() {
                handle.join().expect("ALSA audio thread failed");
            }
        }
    }
}

pub use imp::LinuxAudioSink;
