//! One application crate for the build, native executable and browser reactor.
use pixelflow_graphics::{
    colors::Rgba,
    ui::{Id, Size, Surface},
};
use pixelflow_runtime::audio::{AudioScene, Start};

fn button() -> Surface {
    Surface::button(Id::new(7), Size::new(4., 2.), Rgba::clear())
}

fn score(start: &Start) -> AudioScene {
    let time = start.time();
    AudioScene::new(time.started().select(time.seconds(), 0.), [start])
}

#[cfg(feature = "export-scenes")]
mod scene_export;

#[cfg(feature = "export-scenes")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    scene_build::run(scene_export::build)
}

#[cfg(feature = "linked-scenes")]
mod linked_scene_test;

#[cfg(feature = "linked-scenes")]
pixelflow_runtime::application!(playback::run);

#[cfg(feature = "linked-scenes")]
mod playback {
    use super::linked_scene_test;
    use pixelflow_graphics::render::scene::{CpuScene, Scene};
    use pixelflow_runtime::api::public::EngineEventManagement::{KeyDown, MouseClick};
    use pixelflow_runtime::{
        EngineConfig, EngineEvent, EngineEventData, EngineTroupe, WindowConfig, WindowDescriptor,
        actor::{HandlerError, mealy::Transducer},
        config::PerformanceConfig,
        geometry::LogicalSize,
    };

    struct App {
        program: CpuScene<2>,
        clock: f32,
    }

    impl Transducer for App {
        type Input = EngineEvent;
        type Output = Option<Scene>;

        fn step(&mut self, event: EngineEvent) -> Result<Option<Scene>, HandlerError> {
            if let EngineEvent::Management(input) = event {
                match input {
                    KeyDown { .. } => self.clock = 0.25,
                    MouseClick { .. } => self.clock = 0.5,
                    _ => {}
                }
                return Ok(None);
            }
            let EngineEvent::Data(EngineEventData::RequestFrame { .. }) = event else {
                return Ok(None);
            };
            let tables = linked_scene_test::tables(if self.clock == 0. { 0.125 } else { 0.5 });
            let frame = linked_scene_test::bind(&mut self.program, [4., self.clock], &tables);
            if self.clock == 0. {
                self.clock = 1.;
            }
            Ok(Some(frame))
        }
    }

    pub(super) fn run() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let [width, height] = [129, 7];
        let program = adaptive_scene::schedule_with([width, height], &[(0, 4.)]).unwrap();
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
            size: LogicalSize::new(width, height),
            ..Default::default()
        };
        let _handle = engine
            .engine_handle()
            .register_transducer(App { program, clock: 0. }, window)
            .unwrap();
        engine.play()
    }
}
