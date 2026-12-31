use super::*;
#[cfg(test)]
pub(super) use pixelflow_runtime::input::KeySymbol;
#[cfg(test)]
#[path = "../game_tests.rs"]
mod game_tests;
#[cfg(test)]
mod tests;

use cpu::compile;
mod cpu;

pub(super) fn play(mut troupe: EngineTroupe, [width, height]: [u32; 2]) -> anyhow::Result<()> {
    #[cfg(feature = "audio")]
    let (audio, playback) = sound::mix();
    #[cfg(feature = "audio")]
    let playback = Some(playback);
    #[cfg(not(feature = "audio"))]
    let playback = None;
    let window = WindowDescriptor {
        size: pixelflow_runtime::geometry::LogicalSize::new(width, height),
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
