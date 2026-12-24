use super::*;
#[cfg(test)]
pub(super) use pixelflow_runtime::input::KeySymbol;
#[cfg(all(test, feature = "metal", target_os = "macos"))]
#[path = "../bench.rs"]
mod bench;
#[cfg(test)]
#[path = "../game_tests.rs"]
mod game_tests;
#[cfg(test)]
mod tests;

#[cfg(all(feature = "metal", target_os = "macos"))]
use metal::compile;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
#[cfg(not(all(feature = "metal", target_os = "macos")))]
use cpu::compile;
#[cfg(not(all(feature = "metal", target_os = "macos")))]
mod cpu;

pub(super) fn play(mut troupe: EngineTroupe, [width, height]: [u32; 2]) -> anyhow::Result<()> {
    #[cfg(feature = "audio")]
    let mut audio = pixelflow_runtime::audio::AudioScene::default();
    #[cfg(feature = "audio")]
    let playback = Some(sound::tracks(&mut audio));
    #[cfg(not(feature = "audio"))]
    let playback = None;
    let window = WindowDescriptor {
        width,
        height,
        title: TITLE.into(),
        resizable: true,
        ..Default::default()
    };
    let engine = troupe
        .engine_handle()
        .register_transducer(draw::application(playback, compile), window)?;
    #[cfg(feature = "audio")]
    engine
        .send(actor_scheduler::Message::Management(sound::speakers(audio)))
        .map_err(|err| anyhow::anyhow!("open speakers: {err:?}"))?;
    #[cfg(not(feature = "audio"))]
    drop(engine);
    troupe.play().map_err(anyhow::Error::from_boxed)
}
