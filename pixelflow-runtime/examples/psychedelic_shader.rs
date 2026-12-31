//! Psychedelic Shader - The PixelFlow Way
//!
//! Original GLSL (shadertoy style):
//! ```glsl
//! vec2 p=(FC.xy*2.-r)/r.y,l,v=p*(1.-(l+=abs(.7-dot(p,p))))/.2;
//! for(float i;i++<8.;o+=(sin(v.xyyx)+1.)*abs(v.x-v.y)*.2)
//!   v+=cos(v.yx*i+vec2(0,i)+t)/i+.7;
//! o=tanh(exp(p.y*vec4(1,-1,-2,0))*exp(-4.*l.x)/o);
//! ```
//!
//! The PixelFlow approach: DON'T translate the loop literally. The GLSL loop
//! is just summing interference at different frequencies. That's algebra, not
//! iteration.
//!
//! **Time is a uniform**, as in `animated_sphere`: the three channels differ
//! only in one weight, they are compiled **once** at the window's shape, and
//! each frame is the same program with a new value written into its block
//! (`UniformBlock`). Baking the timestamp in as a constant would mean a JIT
//! compile per frame.

use actor_scheduler::{HandlerError, mealy::Transducer};
use pixelflow_core::{Uniform, UniformBlock};
use pixelflow_graphics::render::packed::PackedManifold;
use pixelflow_graphics::render::scene::{Scene, compile_platform_packed};
use pixelflow_graphics::scene3d::Rgba;
use pixelflow_runtime::api::public::{EngineEvent, EngineEventData};
use pixelflow_runtime::{EngineConfig, EngineTroupe, WindowConfig};
use std::time::Instant;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;

// ============================================================================
// THE SHADER - four channel kernels over the screen and time
// ============================================================================

use pixelflow_graphics::render::psychedelic as field;

/// The scene compiled at the window's shape. A resize is the only thing that
/// invalidates it.
fn compile(width: u32, height: u32) -> (PackedManifold, Uniform) {
    let time = Uniform::new(0.0);
    let color = Rgba::from(field::channels(width, height, time));
    (compile_platform_packed(&color, [width, height]), time)
}

/// The compiled scene and the frame size it was compiled for.
struct CompiledScene {
    width: u32,
    height: u32,
    program: PackedManifold,
    /// The shader's clock, kept because a handle is the only way to write it.
    time: Uniform,
    /// This program's block, reused across frames.
    block: UniformBlock,
}

impl CompiledScene {
    fn new(width: u32, height: u32) -> Self {
        let (program, time) = compile(width, height);
        let block = program.block();
        Self {
            width,
            height,
            program,
            time,
            block,
        }
    }

    /// The scene at time `t`, recompiling only if the window changed size.
    fn at(&mut self, width: u32, height: u32, t: f32) -> Scene {
        if (width, height) != (self.width, self.height) {
            log::info!("recompiling the shader for {width}x{height}");
            *self = Self::new(width, height);
        }
        self.block
            .set(self.time, t)
            .expect("the clock is this program's argument");
        Scene::Packed(self.program.frame_with(&self.block))
    }
}

// ============================================================================
// APPLICATION
// ============================================================================

struct PsychedelicApp {
    start: Instant,
    scene: CompiledScene,
}

impl Transducer for PsychedelicApp {
    type Input = EngineEvent;
    type Output = Option<Scene>;

    fn step(&mut self, event: EngineEvent) -> Result<Option<Scene>, HandlerError> {
        // The engine is ready for a frame — this is the pull.
        let EngineEvent::Data(EngineEventData::RequestFrame {
            timestamp, target, ..
        }) = event
        else {
            log::debug!("App received {event:?}");
            return Ok(None);
        };
        let t = timestamp.duration_since(self.start).as_secs_f32();
        let (width, height) = (
            target.surface.physical.width(),
            target.surface.physical.height(),
        );
        Ok(Some(self.scene.at(width, height, t)))
    }
}

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    println!("Psychedelic Shader (PixelFlow Native)");
    println!("=====================================");
    println!("Resolution: {}x{}", WIDTH, HEIGHT);
    println!();

    let config = EngineConfig {
        window: WindowConfig {
            title: "Psychedelic Shader".to_string(),
            width: WIDTH,
            height: HEIGHT,
        },
        ..Default::default()
    };

    let mut troupe = EngineTroupe::with_config(config)?;
    let unregistered_handle = troupe.engine_handle();
    let start = Instant::now();

    let app = PsychedelicApp {
        start,
        scene: CompiledScene::new(WIDTH, HEIGHT),
    };

    use pixelflow_runtime::WindowDescriptor;
    use pixelflow_runtime::geometry::LogicalSize;
    let window = WindowDescriptor {
        size: LogicalSize::new(WIDTH, HEIGHT),
        title: "Psychedelic Shader".into(),
        resizable: true,
        ..Default::default()
    };
    let _engine_handle = unregistered_handle.register_transducer(app, window)?;

    println!("Running... (close window to exit)");
    troupe.play().map_err(|e| anyhow::anyhow!("{}", e))?;

    println!("Done!");
    Ok(())
}
