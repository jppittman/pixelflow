//! Foldlight application linked to the WASI browser driver and a precompiled scene.
#![cfg(target_os = "wasi")]
#[path = "../draw.rs"]
mod draw;
#[path = "../game.rs"]
mod game;
#[path = "../simulation.rs"]
mod simulation;
use pixelflow_runtime::{audio::AudioScene, platform::web::Bundle, web_scene, web_sound};

const SCENE: Bundle<{ game::PARAMETERS }> = web_scene!();

#[unsafe(no_mangle)]
pub extern "C" fn start() {
    let mut audio = AudioScene::default();
    let jump = web_sound!(audio, "takeoff");
    let music = web_sound!(audio, "music");
    let playback = simulation::Audio::new(&mut audio, jump, music).expect("start audio");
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
