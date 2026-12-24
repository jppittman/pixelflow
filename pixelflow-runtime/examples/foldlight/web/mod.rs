//! Foldlight application linked to the WASI browser driver.
#![cfg(target_os = "wasi")]
#[path = "../art.rs"]
mod art;
#[path = "../draw.rs"]
mod draw;
#[path = "../game.rs"]
mod game;
#[path = "../simulation.rs"]
mod simulation;
#[path = "../sound.rs"]
pub mod sound;

use draw::Shader;
use game::PARAMETERS;
use pixelflow_core::{Lattice, Uniform};
use pixelflow_graphics::render::scene::{SceneLattice, SceneProgram};
use pixelflow_graphics::scene3d::Rgba;
use pixelflow_runtime::audio::AudioScene;
use pixelflow_runtime::{EngineConfig, EngineTroupe, WindowConfig, WindowDescriptor};

const SIZE: [u32; 2] = [960, 540];
const TITLE: &str = "Foldlight";

fn field(extent: [u32; 2]) -> (Rgba, [Uniform; PARAMETERS]) {
    let params = std::array::from_fn(|_| Uniform::new(0.));
    (art::scene(extent, params.map(Uniform::kernel)), params)
}

impl<P: SceneProgram<PARAMETERS>> Shader<P> {
    fn new<B>(lattice: Lattice<B>) -> Self
    where
        Lattice<B>: SceneLattice<Program<PARAMETERS> = P>,
    {
        let extent = lattice.extent;
        let (color, params) = field(extent);
        Self {
            program: lattice
                .compile_scene(&color, params)
                .expect("compile Foldlight scene"),
            extent,
        }
    }
}

fn compile(extent: [u32; 2]) -> Shader<impl SceneProgram<PARAMETERS>> {
    #[cfg(feature = "webgpu")]
    return Shader::new(Lattice::new(extent).on(pixelflow_core::WebGpu));
    #[cfg(not(feature = "webgpu"))]
    return Shader::new(Lattice::new(extent));
}

#[unsafe(no_mangle)]
pub extern "C" fn start() {
    let [width, height] = SIZE;
    let mut audio = AudioScene::default();
    let playback = sound::tracks(&mut audio);
    let audio = audio.with_image(include_bytes!(concat!(
        env!("PIXELFLOW_BUILD"),
        "/audio.pfl"
    )));
    let mut troupe = EngineTroupe::with_config(EngineConfig {
        window: WindowConfig {
            title: TITLE.into(),
            width,
            height,
        },
        ..Default::default()
    })
    .expect("start Foldlight engine");
    let window = WindowDescriptor {
        width,
        height,
        title: TITLE.into(),
        resizable: false,
        ..Default::default()
    };
    let engine = troupe
        .engine_handle()
        .register_transducer(draw::application(Some(playback), compile), window)
        .expect("register Foldlight");
    engine
        .send(actor_scheduler::Message::Management(sound::speakers(audio)))
        .expect("open Foldlight speakers");
    troupe.play().expect("play Foldlight");
}
