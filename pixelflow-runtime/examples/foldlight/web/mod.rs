//! Foldlight application linked to the WASI browser driver and a precompiled scene.
#![cfg(target_os = "wasi")]
#[path = "../draw.rs"]
mod draw;
#[path = "../game.rs"]
mod game;
#[path = "../simulation.rs"]
mod simulation;
use pixelflow_runtime::{audio::AudioScene, platform::web::Bundle, web_cue, web_scene};

const SCENE: Bundle<{ game::PARAMETERS }> = web_scene!();

#[unsafe(no_mangle)]
pub extern "C" fn start() {
    let mut audio = AudioScene::default();
    let jump = web_cue!(audio, "takeoff");
    web_cue!(audio, "music").play().expect("start music");
    let app = draw::application(Some(jump), |extent| draw::Shader {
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
