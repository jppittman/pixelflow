//! Exercise the normal application entry and render driver in the packaged reactor.
mod linked_scene_test;

use pixelflow_graphics::render::scene::{Scene, SceneProgram};
use pixelflow_runtime::{
    EngineConfig, EngineEvent, EngineEventData, EngineTroupe, WindowConfig, WindowDescriptor,
    actor::{HandlerError, mealy::Transducer},
    config::PerformanceConfig,
};

struct App<P> {
    program: P,
    clock: f32,
}

impl<P: SceneProgram<2>> Transducer for App<P> {
    type Input = EngineEvent;
    type Output = Option<Scene>;

    fn step(&mut self, event: EngineEvent) -> Result<Option<Scene>, HandlerError> {
        let EngineEvent::Data(EngineEventData::RequestFrame { .. }) = event else {
            return Ok(None);
        };
        let frame = self.program.bind([4., self.clock]);
        self.clock = 1. - self.clock;
        Ok(Some(frame))
    }
}

pixelflow_runtime::application!(run);

fn run() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let [width, height] = [129, 7];
    let program = adaptive_scene::link()
        .unwrap()
        .schedule_with([width, height], &[(0, 4.)])
        .unwrap();
    let mut engine = EngineTroupe::with_config(EngineConfig {
        window: WindowConfig {
            width,
            height,
            ..Default::default()
        },
        performance: PerformanceConfig {
            render_threads: 2,
            ..Default::default()
        },
    })
    .unwrap();
    let window = WindowDescriptor {
        width,
        height,
        ..Default::default()
    };
    let _handle = engine
        .engine_handle()
        .register_transducer(App { program, clock: 0. }, window)
        .unwrap();
    engine.play()
}
