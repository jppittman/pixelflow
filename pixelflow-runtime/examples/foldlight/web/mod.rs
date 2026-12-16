//! Foldlight application linked to the WASI browser driver and a precompiled scene.
#![cfg(target_os = "wasi")]
#[path = "../draw.rs"]
mod draw;
#[path = "../game.rs"]
mod game;
#[path = "../simulation.rs"]
mod simulation;
#[path = "../sound.rs"]
pub mod sound;
use pixelflow_runtime::{audio::AudioScene, platform::web::Bundle, web_scene};

const SCENE: Bundle<{ game::PARAMETERS }> = web_scene!();

#[unsafe(no_mangle)]
pub extern "C" fn start() {
    let mut audio = AudioScene::default();
    let playback = sound::windows(&mut audio).expect("start audio");
    let audio = audio.with_image(include_bytes!(concat!(
        env!("PIXELFLOW_BUILD"),
        "/audio.pfl"
    )));
    let app = draw::application(Some(playback), |extent| draw::Shader {
        extent,
        program: SCENE.program(extent),
    });
    SCENE.launch(
        "Foldlight",
        app,
        audio,
        (0..game::ROOMS.len()).map(game::reference),
    );
}
