//! Native Linux audio sink backed directly by ALSA (`libasound`) when the
//! `audio` feature is enabled.
//!
//! The default device is ALSA's `"default"` PCM, so desktop PulseAudio and
//! PipeWire systems route audio transparently through `pulseaudio-alsa` /
//! `pipewire-alsa` with no separate backend and no `cpal` dependency.

#[cfg(feature = "audio")]
mod imp {
    use crate::api::public::{AudioDevice, SinkDescriptor};
    use crate::audio::timeline::Moment;
    use crate::display::messages::Surface;
    use crate::error::RuntimeError;
    use std::ffi::{CStr, CString, c_char, c_int, c_long, c_uint, c_ulong, c_void};
    use std::num::NonZeroU32;
    use std::ptr;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    const SND_PCM_STREAM_PLAYBACK: c_int = 0;
    const SND_PCM_FORMAT_FLOAT_LE: c_int = 14;
    const SND_PCM_ACCESS_RW_INTERLEAVED: c_int = 3;

    const RATE: NonZeroU32 = NonZeroU32::new(48_000).expect("non-zero sample rate");
    const CHANNELS: usize = 2;
    const FRAMES: usize = 512;
    const LATENCY: Duration = Duration::from_millis(50);

    const DEFAULT: &str = "default";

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
        fn snd_pcm_writei(pcm: *mut SndPcm, buffer: *const c_void, size: c_ulong) -> c_long;
        fn snd_pcm_recover(pcm: *mut SndPcm, err: c_int, silent: c_int) -> c_int;
        fn snd_pcm_delay(pcm: *mut SndPcm, delay: *mut c_long) -> c_int;
        fn snd_device_name_hint(
            card: c_int,
            interface: *const c_char,
            hints: *mut *mut *mut c_void,
        ) -> c_int;
        fn snd_device_name_get_hint(hint: *const c_void, id: *const c_char) -> *mut c_char;
        fn snd_device_name_free_hint(hints: *mut *mut c_void) -> c_int;
    }

    /// One text field of an ALSA hint, which may lack it.
    ///
    /// # Safety
    /// `hint` must be an entry of a list that has not been freed.
    unsafe fn hint_text(hint: *const c_void, field: &CStr) -> Option<String> {
        // SAFETY: the hint is live and the field's name ends in NUL.
        let text = unsafe { snd_device_name_get_hint(hint, field.as_ptr()) };
        if text.is_null() {
            return None;
        }
        // SAFETY: ALSA returned an owned string that ends in NUL.
        unsafe {
            let owned = CStr::from_ptr(text).to_string_lossy().into_owned();
            libc::free(text.cast());
            Some(owned)
        }
    }

    /// The device that `hint` describes, if a sink could be given it.
    ///
    /// # Safety
    /// `hint` must be an entry of a list that has not been freed.
    unsafe fn offered(hint: *const c_void) -> Option<AudioDevice> {
        // SAFETY: the caller's promise.
        let text = |field| unsafe { hint_text(hint, field) };
        // A device for both directions has no direction.
        if text(c"IOID").is_some_and(|direction| direction != "Output") {
            return None;
        }
        // The first is what no choice means, and the other plays to nobody.
        let name = text(c"NAME").filter(|name| name != DEFAULT && name != "null")?;
        // ALSA puts the card and what the device does on separate lines.
        let label = text(c"DESC").map(|label| label.replace('\n', ", "));
        let label = label.filter(|label| !label.is_empty());
        Some(AudioDevice {
            label: label.unwrap_or_else(|| name.clone()),
            name,
        })
    }

    /// The devices ALSA has now.
    #[must_use]
    pub fn devices() -> Vec<AudioDevice> {
        const EVERY_CARD: c_int = -1;
        let mut hints = ptr::null_mut();
        // SAFETY: `hints` is a valid out pointer and the name ends in NUL.
        let err = unsafe { snd_device_name_hint(EVERY_CARD, c"pcm".as_ptr(), &mut hints) };
        if err < 0 || hints.is_null() {
            log::error!("ALSA could not list its devices: {err}");
            return Vec::new();
        }
        let mut devices = Vec::new();
        // SAFETY: the list ends in a null entry and is freed once, after its
        // last use.
        unsafe {
            let mut entry = hints;
            while !(*entry).is_null() {
                devices.extend(offered(*entry));
                entry = entry.add(1);
            }
            let err = snd_device_name_free_hint(hints);
            if err < 0 {
                log::warn!("snd_device_name_free_hint failed: {err}");
            }
        }
        devices
    }

    /// An open playback stream.
    struct Pcm(*mut SndPcm);

    // SAFETY: ALSA allows a PCM handle on any thread, one at a time, and `Pcm`
    // is neither `Sync` nor `Clone`.
    unsafe impl Send for Pcm {}

    impl Pcm {
        fn open(device: &CStr) -> Result<Self, RuntimeError> {
            let mut pcm: *mut SndPcm = ptr::null_mut();
            // SAFETY: `pcm` is a valid out pointer and `device` ends in NUL.
            let err =
                unsafe { snd_pcm_open(&mut pcm, device.as_ptr(), SND_PCM_STREAM_PLAYBACK, 0) };
            if err < 0 || pcm.is_null() {
                return Err(RuntimeError::InitError(format!(
                    "snd_pcm_open({device:?}) failed: {err}"
                )));
            }
            let pcm = Self(pcm);
            const SOFT_RESAMPLE: c_int = 1;
            // SAFETY: the handle was opened above.
            let err = unsafe {
                snd_pcm_set_params(
                    pcm.0,
                    SND_PCM_FORMAT_FLOAT_LE,
                    SND_PCM_ACCESS_RW_INTERLEAVED,
                    CHANNELS as c_uint,
                    RATE.get(),
                    SOFT_RESAMPLE,
                    LATENCY.as_micros() as c_uint,
                )
            };
            if err < 0 {
                return Err(RuntimeError::InitError(format!(
                    "snd_pcm_set_params failed: {err}"
                )));
            }
            Ok(pcm)
        }

        /// When the next frame written will be heard.
        fn heard(&self) -> Moment {
            let mut frames: c_long = 0;
            // SAFETY: the handle is open and `frames` is a valid out pointer.
            let err = unsafe { snd_pcm_delay(self.0, &mut frames) };
            // A stream that has underrun or not started has nothing queued.
            let queued = if err < 0 { 0 } else { frames.max(0) };
            Moment::from(Instant::now()) + Duration::from_secs(queued as u64) / RATE.get()
        }

        /// Wait for room and queue `data`. Fails when the device is gone.
        fn write(&self, data: &[f32]) -> Result<(), RuntimeError> {
            let mut rest = data;
            while !rest.is_empty() {
                let frames = (rest.len() / CHANNELS) as c_ulong;
                // SAFETY: `rest` holds `frames` interleaved frames.
                let written = unsafe { snd_pcm_writei(self.0, rest.as_ptr().cast(), frames) };
                if let Ok(written) = usize::try_from(written) {
                    rest = &rest[written * CHANNELS..];
                    continue;
                }
                // SAFETY: the handle is open.
                let recovered = unsafe { snd_pcm_recover(self.0, written as c_int, 1) };
                if recovered < 0 {
                    return Err(RuntimeError::InitError(format!(
                        "ALSA playback failed: {recovered}"
                    )));
                }
            }
            Ok(())
        }
    }

    impl Drop for Pcm {
        fn drop(&mut self) {
            // SAFETY: this is the only owner, and the last use.
            let err = unsafe { snd_pcm_close(self.0) };
            if err < 0 {
                log::warn!("snd_pcm_close failed: {err}");
            }
        }
    }

    /// An open device and the thread that plays a scene on it.
    pub struct LinuxAudioSink {
        closed: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
        surface: Surface,
    }

    impl LinuxAudioSink {
        /// Open the device, then compile and play the scene on its own thread.
        pub fn open(settings: SinkDescriptor) -> Result<Self, RuntimeError> {
            let SinkDescriptor { id, device, scene } = settings;
            let device = CString::new(device.as_ref().map_or(DEFAULT, |device| &device.name))
                .map_err(|e| RuntimeError::InitError(format!("ALSA device name: {e}")))?;
            let pcm = Pcm::open(&device)?;
            let closed = Arc::new(AtomicBool::new(false));
            let stop = closed.clone();
            let thread = thread::spawn(move || {
                let mut target = scene.prepare(RATE);
                let mut block = [0.; FRAMES * CHANNELS];
                let mut reported = false;
                while !stop.load(Ordering::Relaxed) {
                    let drawn = target.render_frames(pcm.heard(), &mut block, CHANNELS);
                    if let Err(e) = pcm.write(&block) {
                        log::error!("audio sink {} ended: {e}", id.0);
                        return;
                    }
                    // Once the block is queued there is time to say so.
                    if let Err(e) = drawn
                        && !reported
                    {
                        reported = true;
                        log::error!("audio sink {} is silent where {e}", id.0);
                    }
                }
            });
            Ok(Self {
                closed,
                thread: Some(thread),
                surface: Surface {
                    id,
                    width_px: FRAMES as u32,
                    height_px: CHANNELS as u32,
                    frame_width: FRAMES as u32,
                    frame_height: CHANNELS as u32,
                    scale: f64::from(RATE.get()),
                },
            })
        }

        #[must_use]
        pub fn surface(&self) -> Surface {
            self.surface
        }
    }

    impl Drop for LinuxAudioSink {
        fn drop(&mut self) {
            self.closed.store(true, Ordering::Relaxed);
            let thread = self.thread.take().expect("sink closed twice");
            if thread.join().is_err() {
                log::error!("ALSA playback thread panicked");
            }
        }
    }
}

#[cfg(not(feature = "audio"))]
mod imp {
    use crate::api::public::{AudioDevice, SinkDescriptor};
    use crate::display::messages::Surface;
    use crate::error::RuntimeError;

    /// None, since no sink can be opened.
    #[must_use]
    pub fn devices() -> Vec<AudioDevice> {
        Vec::new()
    }

    /// Stub Linux audio sink used when `pixelflow-runtime` is built without
    /// the `audio` feature, avoiding an unconditional `-lasound` link.
    pub struct LinuxAudioSink(Surface);

    impl LinuxAudioSink {
        pub fn open(_settings: SinkDescriptor) -> Result<Self, RuntimeError> {
            Err(RuntimeError::InitError(
                "pixelflow-runtime built without audio feature".into(),
            ))
        }

        #[must_use]
        pub fn surface(&self) -> Surface {
            self.0
        }
    }
}

pub use imp::{LinuxAudioSink, devices};

#[cfg(all(test, feature = "audio"))]
mod tests {
    use super::*;
    use crate::api::public::{AudioDevice, SinkDescriptor, WindowId};
    use crate::audio::{AudioScene, Start};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    /// ALSA's own `file` device, which keeps what it is asked to play.
    struct Recording(PathBuf);

    impl Recording {
        fn new(name: &str) -> Self {
            let file = format!("pixelflow-{}-{name}.raw", std::process::id());
            Self(std::env::temp_dir().join(file))
        }

        fn sink(&self, id: u64, scene: &Arc<AudioScene>) -> LinuxAudioSink {
            let name = format!("file:FILE={},FORMAT=raw", self.0.display());
            LinuxAudioSink::open(SinkDescriptor {
                id: WindowId(id),
                device: Some(AudioDevice {
                    name,
                    label: "a recording".into(),
                }),
                scene: scene.clone(),
            })
            .expect("open ALSA's file device")
        }

        fn len(&self) -> u64 {
            Path::metadata(&self.0).map_or(0, |file| file.len())
        }

        fn wait_beyond(&self, bytes: u64) {
            const PATIENCE: Duration = Duration::from_secs(10);
            let deadline = Instant::now() + PATIENCE;
            while self.len() <= bytes {
                assert!(Instant::now() < deadline, "nothing more was played");
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        /// The scene is a ramp from 0 to 1 every second.
        fn assert_unbroken(&self) {
            const STEP: f32 = 1. / RATE;
            const RATE: f32 = 48_000.;
            let bytes = std::fs::read(&self.0).expect("read the recording");
            let (samples, _) = bytes.as_chunks::<4>();
            let (frames, _) = samples.as_chunks::<2>();
            assert!(frames.len() > 1);
            for (n, pair) in frames.windows(2).enumerate() {
                let [[a, right], [b, _]] = [pair[0], pair[1]].map(|f| f.map(f32::from_le_bytes));
                assert_eq!(a, right, "frame {n}");
                let step = (b - a).rem_euclid(1.);
                assert!((step - STEP).abs() < STEP / 100., "frame {n}: {a} to {b}");
            }
        }
    }

    impl Drop for Recording {
        fn drop(&mut self) {
            std::fs::remove_file(&self.0).expect("remove the recording");
        }
    }

    #[test]
    fn one_scene_plays_on_two_devices_and_outlives_one_of_them() {
        let start = Start::in_phase();
        start.play();
        let ramp = start.time().started().select(start.time() % 1., 0.);
        let scene = Arc::new(AudioScene::new(ramp, [&start]));
        let [speakers, headphones] = ["speakers", "headphones"].map(Recording::new);
        let first = speakers.sink(1, &scene);
        let second = headphones.sink(2, &scene);
        speakers.wait_beyond(0);
        headphones.wait_beyond(0);

        drop(first);
        let closed = speakers.len();
        headphones.wait_beyond(headphones.len());
        assert_eq!(speakers.len(), closed, "a closed sink went on playing");
        drop(second);
        speakers.assert_unbroken();
        headphones.assert_unbroken();
    }

    #[test]
    fn a_signal_that_is_not_a_number_is_silent_and_stops_no_other_sink() {
        let start = Start::in_phase();
        start.play();
        let ramp = start.time().started().select(start.time() % 1., 0.);
        // Past the domain of `sin`.
        let bad = start.time().seconds().add(&1e9.into()).sin();
        let [broken, working] = ["broken", "working"].map(Recording::new);
        let first = broken.sink(1, &Arc::new(AudioScene::new(bad, [&start])));
        let second = working.sink(2, &Arc::new(AudioScene::new(ramp, [&start])));
        broken.wait_beyond(0);
        // The device goes on playing after its first bad block, and so does
        // the other one.
        broken.wait_beyond(broken.len());
        working.wait_beyond(working.len());
        drop((first, second));
        let silence = std::fs::read(&broken.0).expect("read the recording");
        assert!(silence.iter().all(|&byte| byte == 0));
        working.assert_unbroken();
    }

    #[test]
    fn listed_devices_have_labels_and_leave_out_the_default() {
        for device in devices() {
            assert!(!device.label().is_empty() && !device.label().contains('\n'));
            assert!(!["", "default", "null"].contains(&device.name.as_str()));
        }
    }

    #[test]
    fn a_device_that_does_not_exist_is_an_error() {
        let opened = LinuxAudioSink::open(SinkDescriptor {
            id: WindowId(1),
            device: Some(AudioDevice {
                name: "pixelflow-no-such-device".into(),
                label: "unplugged".into(),
            }),
            scene: Arc::default(),
        });
        assert!(opened.is_err());
    }
}
