//! Native output adapter backed directly by the platform audio sink
//! ([`crate::platform::NativeAudioSink`]).
//! Zero `cpal` dependency: the OS callback owns the clock and block size.
use super::AudioScene;
use crate::EngineTroupe;
use crate::platform::NativeAudioSink;
use std::error::Error;
use std::num::NonZeroU32;

const DEFAULT_CHANNELS: u16 = 2;
const DEFAULT_FRAMES: u32 = 512;

impl EngineTroupe {
    /// Run the engine with an independent audio render target on the default
    /// output device. The stream lives exactly as long as the engine runs.
    pub fn play_with_audio(self, scene: AudioScene) -> Result<(), Box<dyn Error + Send + Sync>> {
        let _sink = scene.start()?;
        self.play()
    }
}

impl AudioScene {
    fn start(self) -> Result<NativeAudioSink, Box<dyn Error + Send + Sync>> {
        let rate: NonZeroU32 = NativeAudioSink::default_sample_rate();
        let target = self.prepare(rate);
        let sink = NativeAudioSink::open_target(target, rate, DEFAULT_CHANNELS, DEFAULT_FRAMES)?;
        Ok(sink)
    }
}
