//! A settings panel driven by the runtime's pull loop.
//! Drag the brightness slider, or move focus with Tab and adjust with ←/→.
//! Use R to reset. Run with `cargo run --release -p pixelflow-runtime --example settings`.
use actor_scheduler::{HandlerError, mealy::Transducer};
use pixelflow_core::Kernel;
use pixelflow_graphics::{
    Font,
    colors::Rgba,
    render::{
        packed::PackedManifold,
        scene::{Scene, compile_platform_packed},
    },
    ui::{
        Action, Button, Direction, Id, Input, Key, Phase, Picker, Size, State, Style, Surface,
        label, meter,
    },
};
use pixelflow_runtime::{
    EngineConfig, EngineEvent, EngineEventData, EngineEventManagement as Event, EngineTroupe,
    WindowConfig, WindowDescriptor,
    display::messages::{FrameTarget, Generation},
    geometry::LogicalSize,
    input::{KeySymbol, MouseButton},
};

const MOUSE: u64 = 0;
const BRIGHTNESS: Id = Id::new(1);
const RESET: Id = Id::new(2);
const DEFAULT: f32 = 0.6;

// Only the drawable's extent specializes these programs. Device coordinates
// and the scene use the very same fitted field.
struct View {
    extent: [u32; 2],
    pixels_per_point: [f32; 2],
    program: PackedManifold,
    visible: Picker,
    drag: Picker,
    shown: Option<(Generation, [f32; 2])>,
}

struct Settings {
    panel: Surface,
    reset: Button,
    brightness: Kernel,
    level: f32,
    state: State,
    view: Option<View>,
}

impl Settings {
    fn new() -> Self {
        let font = Font::parse(include_bytes!(
            "../../pixelflow-graphics/assets/DejaVuSansMono-Fallback.ttf"
        ))
        .expect("font");
        let style = Style::default();
        let brightness = Kernel::input(DEFAULT);
        let reset = Button::new(RESET);
        let heading = Surface::clear().ink(label(&font, "BRIGHTNESS", 17., 2.), style.text.clone());
        let completed = brightness.clone().mul(&7.0.into()).round();
        let hud = meter(7, 26., 8., completed, &style);
        let slider = style.slider(BRIGHTNESS, Size::new(216., 18.), brightness.clone());
        let button = style
            .button(
                reset.clone(),
                Size::new(128., 32.),
                &label(&font, "Reset [R]", 15., 2.),
            )
            .shortcut('r');
        let panel = heading
            .center(0., -62.)
            .over(&hud.center(0., -29.))
            .over(&slider.center(0., 7.))
            .over(&button.center(0., 52.));
        Self {
            panel,
            reset,
            brightness,
            level: DEFAULT,
            state: State::default(),
            view: None,
        }
    }

    fn frame(&mut self, target: FrameTarget) -> Option<Scene> {
        let s = target.surface;
        let extent = s.physical.as_array();
        if self.view.as_ref().is_none_or(|v| v.extent != extent) {
            let [w, h] = extent.map(|n| n as f32);
            let screen = self
                .panel
                .clone()
                .fit(Size::new(320., 180.), Size::new(w, h));
            let color = screen.color().over(&Rgba::rgb(0x101927));
            let program = compile_platform_packed(&color, extent);
            self.view = Some(View {
                extent,
                program,
                pixels_per_point: [1., 1.],
                shown: None,
                visible: screen.pointers(1),
                drag: screen.captured(BRIGHTNESS, 1),
            });
        }
        let view = self.view.as_mut().expect("compiled menu");
        assert!(!s.logical.is_empty(), "empty logical window");
        view.pixels_per_point = [
            s.physical.width() as f32 / s.logical.width() as f32,
            s.physical.height() as f32 / s.logical.height() as f32,
        ];
        let values = [self.level, self.reset.value(&self.state)];
        let next = (target.generation, values);
        if view.shown == Some(next) {
            return None;
        }
        view.shown = Some(next);
        let mut block = view.program.block();
        block.set(&self.brightness, values[0]).expect("brightness");
        block.set(&self.reset.feedback(), values[1]).expect("reset");
        Some(Scene::Packed(view.program.frame_with(&block)))
    }

    fn pointer(&self, phase: Phase, x: u32, y: u32) -> Option<Input> {
        // Before the first frame there are no presented controls to hit.
        let view = self.view.as_ref()?;
        let picker = match self.state.capture(MOUSE) {
            Some(BRIGHTNESS) => &view.drag,
            None => &view.visible,
            Some(other) => panic!("unrecognized slider {other:?}"),
        };
        let [sx, sy] = view.pixels_per_point;
        let point = [(x as f32 + 0.5) * sx, (y as f32 + 0.5) * sy];
        Some(Input::Pointer(MOUSE, phase, picker.sample(&[point])[0]))
    }

    fn input(&self, event: Event) -> Option<Input> {
        use Direction::{Backward, Forward};
        let key = match event {
            Event::FocusLost => return Some(Input::Blur),
            Event::MouseClick {
                position,
                button: MouseButton::Left,
            } => return self.pointer(Phase::Down, position.x(), position.y()),
            Event::MouseRelease {
                position,
                button: MouseButton::Left,
            } => return self.pointer(Phase::Up, position.x(), position.y()),
            Event::MouseMove { position, .. } => {
                return self.pointer(Phase::Move, position.x(), position.y());
            }
            Event::KeyDown { key, .. } => key,
            _ => return None,
        };
        Some(Input::Key(match key {
            KeySymbol::Tab | KeySymbol::Down => Key::Focus(Forward),
            KeySymbol::Up => Key::Focus(Backward),
            KeySymbol::Left => Key::Adjust(Backward),
            KeySymbol::Right => Key::Adjust(Forward),
            KeySymbol::Enter => Key::Submit,
            KeySymbol::Char(c) => Key::Shortcut(c.to_ascii_lowercase()),
            _ => return None,
        }))
    }
}

impl Transducer for Settings {
    type Input = EngineEvent;
    type Output = Option<Scene>;

    fn step(&mut self, event: EngineEvent) -> Result<Self::Output, HandlerError> {
        let event = match event {
            EngineEvent::Data(EngineEventData::RequestFrame { target, .. }) => {
                return Ok(self.frame(target));
            }
            EngineEvent::Management(event) => event,
            EngineEvent::Control(_) => return Ok(None),
        };
        let Some(input) = self.input(event) else {
            return Ok(None);
        };
        let (next, action) = std::mem::take(&mut self.state).step(&self.panel, input);
        self.state = next;
        self.level = match action {
            Some(Action::Set(BRIGHTNESS, u)) => u,
            Some(Action::Nudge(BRIGHTNESS, Direction::Forward)) => (self.level + 0.05).min(1.),
            Some(Action::Nudge(BRIGHTNESS, Direction::Backward)) => (self.level - 0.05).max(0.),
            Some(Action::Activate(RESET)) => DEFAULT,
            Some(other) => panic!("unrecognized action {other:?}"),
            None => self.level,
        };
        Ok(None)
    }
}

fn main() -> anyhow::Result<()> {
    let (width, height, title) = (640, 360, "PixelFlow settings");
    let mut troupe = EngineTroupe::with_config(EngineConfig {
        window: WindowConfig {
            width,
            height,
            title: title.into(),
        },
        ..Default::default()
    })?;
    let window = WindowDescriptor {
        size: LogicalSize::new(width, height),
        title: title.into(),
        resizable: true,
        ..Default::default()
    };
    let _handle = troupe
        .engine_handle()
        .register_transducer(Settings::new(), window)?;
    troupe.play().map_err(anyhow::Error::from_boxed)
}

#[test]
fn input_uses_the_presented_scale_and_only_frame_requests_draw() {
    use pixelflow_runtime::display::messages::{Surface, WindowId};
    use pixelflow_runtime::geometry::{LogicalPoint, LogicalSize};
    let mut app = Settings::new();
    let mut target = FrameTarget {
        surface: Surface::from_logical(WindowId::PRIMARY, LogicalSize::new(320, 180), 2.),
        generation: Generation::NONE.next(),
    };
    let mut pixels = pixelflow_graphics::Frame::<pixelflow_graphics::PlatformPixel>::new(640, 360);
    app.frame(target)
        .expect("initial frame")
        .render(&mut pixels);
    let meter = 122 * 640 + 320;
    let track = 194 * 640 + 320;
    let before = [meter, track].map(|i| pixels.as_slice()[i]);
    assert!(app.frame(target).is_none());
    let send = |app: &mut Settings, event| {
        assert!(app.step(EngineEvent::Management(event)).unwrap().is_none());
    };
    send(
        &mut app,
        Event::MouseClick {
            position: LogicalPoint::new(160, 97),
            button: MouseButton::Left,
        },
    );
    assert!((app.level - 0.5).abs() < 0.005);
    send(
        &mut app,
        Event::MouseMove {
            position: LogicalPoint::new(310, 0),
            mods: Default::default(),
        },
    );
    assert_eq!(app.level, 1.);
    send(
        &mut app,
        Event::MouseRelease {
            position: LogicalPoint::new(10, 0),
            button: MouseButton::Left,
        },
    );
    assert_eq!(app.level, 0.);
    app.frame(target)
        .expect("level changed")
        .render(&mut pixels);
    assert_ne!(before[0], pixels.as_slice()[meter]);
    assert_ne!(before[1], pixels.as_slice()[track]);
    send(
        &mut app,
        Event::KeyDown {
            key: KeySymbol::Char('R'),
            mods: Default::default(),
            text: None,
        },
    );
    assert_eq!(app.level, DEFAULT);
    assert!(app.frame(target).is_some());
    target.generation = target.generation.next();
    assert!(app.frame(target).is_some());
    target.surface = Surface::from_logical(
        WindowId::PRIMARY,
        LogicalSize::new(400, target.surface.logical.height()),
        2.,
    );
    assert!(app.frame(target).is_some());
    send(
        &mut app,
        Event::MouseClick {
            position: LogicalPoint::new(200, 97),
            button: MouseButton::Left,
        },
    );
    assert!((app.level - 0.5).abs() < 0.005);
    send(&mut app, Event::FocusLost);
    assert_eq!(app.state, State::default());
}
