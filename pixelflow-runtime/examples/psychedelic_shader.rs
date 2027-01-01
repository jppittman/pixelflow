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
//! **Time and viewport extent are uniforms**: the three channels differ only
//! in one weight, the packed program is compiled **once** into resident
//! power-of-two row spans, and every frame or window resize updates uniforms
//! and reschedules those resident spans with **zero** recompilations.

use actor_scheduler::{HandlerError, mealy::Transducer};
use pixelflow_core::{Uniform, UniformBlock};
use pixelflow_graphics::render::packed::PackedManifold;
use pixelflow_graphics::render::scene::{Scene, compile_platform_packed_resizable};
use pixelflow_graphics::scene3d::Rgba;
use pixelflow_runtime::api::public::{EngineEvent, EngineEventData};
use pixelflow_runtime::{EngineConfig, EngineTroupe, WindowConfig};
use std::time::Instant;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const MAX_SPAN: u32 = 64;

// ============================================================================
// THE SHADER - four channel kernels over the screen, viewport, and time
// ============================================================================

use pixelflow_graphics::render::psychedelic as field;

/// The scene compiled once into resident row spans, plus its compile and
/// reschedule counters. Window resizes update uniforms and reschedule without
/// compiling.
struct CompiledScene {
    width: u32,
    height: u32,
    program: PackedManifold,
    /// Viewport width uniform.
    width_uniform: Uniform,
    /// Viewport height uniform.
    height_uniform: Uniform,
    /// The shader's clock, kept because a handle is the only way to write it.
    time: Uniform,
    /// This program's block, reused across frames and resizes.
    block: UniformBlock,
    /// Number of times this scene compiled native code (always 1).
    compiles: u64,
    /// Number of times a resize rescheduled the resident spans.
    reschedules: u64,
}

impl CompiledScene {
    fn new(width: u32, height: u32) -> Self {
        let width_uniform = Uniform::new(width as f32);
        let height_uniform = Uniform::new(height as f32);
        let time = Uniform::new(0.0);
        let color = Rgba::from(field::channels_for_viewport(
            [width_uniform, height_uniform],
            time,
        ));
        let program = compile_platform_packed_resizable(&color, MAX_SPAN);
        let block = program.block();
        Self {
            width,
            height,
            program,
            width_uniform,
            height_uniform,
            time,
            block,
            compiles: 1,
            reschedules: 0,
        }
    }

    /// The scene at `(width, height)` and time `t`: reschedules on resize with
    /// zero recompiles.
    fn at(&mut self, width: u32, height: u32, t: f32) -> Scene {
        if (width, height) != (self.width, self.height) {
            self.width = width;
            self.height = height;
            self.reschedules += 1;
            log::info!(
                "rescheduled shader for {width}x{height} (compiles={}, reschedules={})",
                self.compiles,
                self.reschedules
            );
        }
        self.block
            .set(self.width_uniform, width as f32)
            .expect("viewport width is this program's argument");
        self.block
            .set(self.height_uniform, height as f32)
            .expect("viewport height is this program's argument");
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
