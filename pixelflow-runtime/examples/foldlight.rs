//! Foldlight — a little coordinate puzzle. Tap A/D to hop, W/S to bend,
//! space to flatten, R to restart. Arrow keys work too. L toggles environment light, O toggles AO.
//! Run with `--features audio` for procedural music and jump effects. M silences or restarts music.
#[path = "foldlight/art.rs"]
mod art;
#[path = "foldlight/game.rs"]
mod game;
#[path = "foldlight/native/mod.rs"]
mod native;
#[path = "foldlight/sound.rs"]
pub mod sound;

use pixelflow_core::{Lattice, Uniform};

use pixelflow_graphics::render::scene::{SceneLattice, SceneProgram};
use pixelflow_graphics::scene3d::Rgba;

use pixelflow_runtime::{EngineConfig, EngineTroupe, WindowConfig, WindowDescriptor};

const SIZE: [u32; 2] = [960, 540];
const TITLE: &str = "Foldlight";

#[path = "foldlight/draw.rs"]
mod draw;
use draw::Shader;

use game::PARAMETERS;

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
#[path = "foldlight/simulation.rs"]
mod simulation;

fn main() -> anyhow::Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--web") {
        let dir: std::path::PathBuf = std::env::args_os()
            .nth(2)
            .expect("--web needs an output directory")
            .into();
        std::fs::create_dir_all(&dir)?;
        let mut audio = pixelflow_runtime::audio::AudioScene::default();
        let _playback = sound::windows(&mut audio).map_err(|err| anyhow::anyhow!("{err:?}"))?;
        std::fs::write(dir.join("audio.pfl"), audio.export())?;
        let (color, params) = field(SIZE);
        let cpu = pixelflow_graphics::render::scene::compile_packed_for::<
            pixelflow_graphics::render::Rgba8,
        >(&color, SIZE);
        let mut block = cpu.block();
        let mut frame = pixelflow_graphics::render::Frame::<pixelflow_graphics::render::Rgba8>::new(
            SIZE[0], SIZE[1],
        );
        for room in 0..game::ROOMS.len() {
            let args = game::reference(room);
            for (arg, v) in params.into_iter().zip(args) {
                block.set(arg, v).expect("reference uniform");
            }
            pixelflow_graphics::render::scene::Scene::Packed(cpu.frame_with(&block))
                .render(&mut frame, 2);
            std::fs::write(dir.join(format!("room{room}.rgba")), frame.as_bytes())?;
        }
        return Ok(());
    }
    let [width, height] = SIZE;
    let troupe = EngineTroupe::with_config(EngineConfig {
        window: WindowConfig {
            title: TITLE.into(),
            width,
            height,
        },
        ..Default::default()
    })?;
    native::play(troupe, SIZE)
}
