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

use draw::{Binder, Shader};
use game::PARAMETERS;
use pixelflow_core::Uniform;
use pixelflow_graphics::render::packed::PackedManifold;
use pixelflow_graphics::render::scene::{Scene, compile_platform_packed};
use pixelflow_graphics::scene3d::Rgba;
use pixelflow_runtime::{EngineConfig, EngineTroupe, WindowConfig, WindowDescriptor};

const SIZE: [u32; 2] = [960, 540];
const TITLE: &str = "Foldlight";

fn field(extent: [u32; 2]) -> (Rgba, [Uniform; PARAMETERS]) {
    let params = std::array::from_fn(|_| Uniform::new(0.));
    (art::scene(extent, params.map(Uniform::kernel)), params)
}

struct CpuBinder {
    program: PackedManifold,
    params: [Uniform; PARAMETERS],
}

impl Binder for CpuBinder {
    fn bind(&mut self, values: [f32; PARAMETERS]) -> Scene {
        let mut block = self.program.block();
        for (u, v) in self.params.into_iter().zip(values) {
            block.set(u, v).expect("foldlight uniform");
        }
        Scene::Packed(self.program.frame_with(&block))
    }
}

fn compile(extent: [u32; 2]) -> Shader<impl Binder> {
    let (color, params) = field(extent);
    Shader {
        program: CpuBinder {
            program: compile_platform_packed(&color, extent),
            params,
        },
        extent,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn start() {
    let [width, height] = SIZE;
    let (audio, playback) = sound::mix();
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
        size: pixelflow_runtime::geometry::LogicalSize::new(width, height),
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
