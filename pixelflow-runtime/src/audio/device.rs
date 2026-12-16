//! Native output adapter. The device owns the clock and the block size.
use super::{AudioScene, AudioTarget};
use crate::EngineTroupe;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, FromSample, SampleFormat, SizedSample, Stream, StreamConfig};
use std::error::Error;

impl EngineTroupe {
    /// Run the engine with an independent audio render target on the default
    /// output device. The stream lives exactly as long as the engine runs.
    pub fn play_with_audio(self, scene: AudioScene) -> Result<(), Box<dyn Error + Send + Sync>> {
        let _stream = scene.start()?;
        self.play()
    }
}

impl AudioScene {
    fn start(self) -> Result<Stream, Box<dyn Error + Send + Sync>> {
        let device = cpal::default_host()
            .default_output_device()
            .ok_or("no audio output device")?;
        let default = device.default_output_config()?;
        let config = default.config();
        let rate = config
            .sample_rate
            .0
            .try_into()
            .map_err(|_| "audio device reported zero sample rate")?;
        let target = self.prepare(rate);
        let stream = match default.sample_format() {
            SampleFormat::F32 => connect::<f32>(&device, &config, target),
            SampleFormat::I16 => connect::<i16>(&device, &config, target),
            SampleFormat::U16 => connect::<u16>(&device, &config, target),
            format => return Err(format!("unsupported audio output format {format}").into()),
        }?;
        stream.play()?;
        Ok(stream)
    }
}

fn connect<T: SizedSample + FromSample<f32>>(
    device: &Device,
    config: &StreamConfig,
    mut target: AudioTarget,
) -> Result<Stream, cpal::BuildStreamError> {
    let channels = usize::from(config.channels);
    device.build_output_stream(
        config,
        move |output: &mut [T], _| target.render_frames(output, channels, T::from_sample),
        |error| panic!("audio output stream failed: {error}"),
        None,
    )
}

#[test]
#[ignore = "requires a default audio output device"]
fn device_pulls_silent_blocks() {
    use std::time::{Duration, Instant};
    let mut scene = AudioScene::default();
    let window = scene.window();
    let sound = scene.bind(
        pixelflow_core::Kernel::constant(0.),
        Duration::from_millis(10),
    );
    for _ in 0..super::PENDING_PRESENTATIONS {
        window.present(sound).unwrap();
    }
    let stream = scene.start().unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match actor_scheduler::mealy::PortTarget::try_deliver(&window, sound) {
            Ok(()) => break,
            Err(actor_scheduler::TrySendError::Full(_)) => {
                assert!(
                    Instant::now() < deadline,
                    "audio callback never consumed a block"
                );
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(actor_scheduler::TrySendError::Disconnected(_)) => panic!("audio stream closed"),
        }
    }
    drop(stream);
}
