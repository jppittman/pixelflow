//! Native Linux audio sink backed directly by ALSA (`libasound`) when the
//! `audio` feature is enabled.
//!
//! Targets the `"default"` PCM device so desktop PulseAudio and PipeWire systems
//! route audio transparently through `pulseaudio-alsa` / `pipewire-alsa` with no
//! separate backend and no `cpal` dependency.

#[cfg(feature = "audio")]
mod imp {
    use crate::display::messages::{Sink, Surface};
    use crate::error::RuntimeError;
    use std::collections::VecDeque;
    use std::ffi::{CStr, c_char, c_int, c_uint, c_ulong, c_void};
    use std::num::NonZeroU32;
    use std::ptr;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread::{self, JoinHandle};

    const SND_PCM_STREAM_PLAYBACK: c_int = 0;
    const SND_PCM_FORMAT_FLOAT_LE: c_int = 14;
    const SND_PCM_ACCESS_RW_INTERLEAVED: c_int = 3;

    type SndPcm = c_void;
    type BlockQueue = Arc<(Mutex<VecDeque<Vec<f32>>>, Condvar)>;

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
        blocks: Option<BlockQueue>,
        thread: Option<JoinHandle<()>>,
        surface: Surface,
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
                    if rec < 0 {
                        break;
                    }
                } else {
                    offset += written as usize;
                }
            }
        }

        /// Open a sink accepting [`Sink`] blocks submitted via `DisplayData::PresentAudio`.
        pub fn open_blocks(surface: Surface) -> Result<Self, RuntimeError> {
            let rate = if surface.scale > 0.0 {
                surface.scale as u32
            } else {
                48_000
            };
            let channels = surface.physical.height.max(1);
            let frames_per_buffer = surface.physical.width.max(64) as usize;
            let pcm = Self::open_pcm(rate, channels)? as usize;

            let stop = Arc::new(AtomicBool::new(false));
            let blocks: BlockQueue =
                Arc::new((Mutex::new(VecDeque::<Vec<f32>>::new()), Condvar::new()));
            let stop_bg = Arc::clone(&stop);
            let blocks_bg = Arc::clone(&blocks);
            let ch = channels as usize;

            let thread = thread::spawn(move || {
                let pcm = pcm as *mut SndPcm;
                let silence = vec![0.0_f32; frames_per_buffer * ch];
                while !stop_bg.load(Ordering::Relaxed) {
                    let next = {
                        let (lock, cvar) = &*blocks_bg;
                        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                        if q.is_empty() {
                            let (q2, _) = cvar
                                .wait_timeout(q, std::time::Duration::from_millis(10))
                                .unwrap_or_else(|e| e.into_inner());
                            q = q2;
                        }
                        q.pop_front()
                    };
                    match next {
                        Some(block) => Self::write_all(pcm, &block, ch),
                        None => Self::write_all(pcm, &silence, ch),
                    }
                }
                unsafe {
                    let _ = snd_pcm_close(pcm);
                }
            });

            Ok(Self {
                stop,
                blocks: Some(blocks),
                thread: Some(thread),
                surface,
            })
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

            let surface = Surface {
                id: crate::api::private::WindowId::PRIMARY,
                logical: crate::geometry::LogicalSize::new(frames_per_buffer, ch),
                physical: crate::geometry::PhysicalSize::new(frames_per_buffer, ch),
                scale: f64::from(rate),
            };
            Ok(Self {
                stop,
                blocks: None,
                thread: Some(thread),
                surface,
            })
        }

        #[must_use]
        pub fn surface(&self) -> Surface {
            self.surface
        }

        /// Submit one interleaved `f32` audio block for playback.
        pub fn submit(&mut self, sink: Sink) {
            if let Some(shared) = &self.blocks {
                let (lock, cvar) = &**shared;
                if let Ok(mut q) = lock.lock() {
                    q.push_back(sink.block);
                    cvar.notify_one();
                }
            }
        }
    }

    impl Drop for LinuxAudioSink {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(shared) = &self.blocks {
                shared.1.notify_all();
            }
            if let Some(handle) = self.thread.take() {
                drop(handle.join());
            }
        }
    }
}

#[cfg(not(feature = "audio"))]
mod imp {
    use crate::display::messages::{Sink, Surface};
    use crate::error::RuntimeError;
    use std::num::NonZeroU32;

    /// Stub Linux audio sink used when `pixelflow-runtime` is built without
    /// the `audio` feature, avoiding an unconditional `-lasound` link.
    pub struct LinuxAudioSink(Surface);

    impl LinuxAudioSink {
        #[must_use]
        pub fn default_sample_rate() -> NonZeroU32 {
            NonZeroU32::new(48_000).expect("non-zero sample rate")
        }

        pub fn open_blocks(_surface: Surface) -> Result<Self, RuntimeError> {
            Err(RuntimeError::InitError(
                "pixelflow-runtime built without audio feature".into(),
            ))
        }

        #[must_use]
        pub fn surface(&self) -> Surface {
            self.0
        }

        pub fn submit(&mut self, _sink: Sink) {}
    }
}

pub use imp::LinuxAudioSink;
