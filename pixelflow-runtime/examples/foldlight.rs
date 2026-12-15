//! Foldlight — a little coordinate puzzle. Tap A/D to hop, W/S to bend,
//! space to flatten, R to restart. Arrow keys work too. L toggles environment light, O toggles AO.
//! Run with `--features audio` for procedural music and jump effects.
#[path = "foldlight/art.rs"]
mod art;
#[path = "foldlight/game.rs"]
mod game;
#[cfg(any(test, feature = "audio"))]
#[path = "foldlight/sound.rs"]
mod sound;

use actor_scheduler::{HandlerError, mealy::Transducer};
use game::{Bend, Game, STEP};
use pixelflow_core::{Lattice, Uniform};

use pixelflow_graphics::render::scene::{Scene, SceneLattice, SceneProgram};
use pixelflow_graphics::scene3d::Rgba;

use pixelflow_runtime::api::public::{EngineEvent, EngineEventData, EngineEventManagement};
use pixelflow_runtime::input::KeySymbol;
use pixelflow_runtime::{EngineConfig, EngineTroupe, WindowConfig, WindowDescriptor};

use std::time::Instant;

const SIZE: [u32; 2] = [960, 540];
const TITLE: &str = "Foldlight";

struct Shader<P> {
    program: P,
    extent: [u32; 2],
}

const PARAMETERS: usize = 11;

#[derive(Clone, Copy)]
struct Lighting {
    environment: bool,
    occlusion: bool,
}
const LIT: Lighting = Lighting {
    environment: true,
    occlusion: true,
};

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

    #[cfg(test)]
    fn draw(&mut self, g: &Game) -> Scene {
        self.draw_with(g, LIT)
    }

    fn draw_with(&mut self, g: &Game, lighting: Lighting) -> Scene {
        let room = g.room as f32;
        let menu = if g.won() { 3. } else { room };
        let values = [
            g.x,
            g.feet,
            g.offset,
            room,
            menu,
            g.facing,
            g.time * 2.,
            g.anchor as f32,
            match g.trace_hint() {
                game::Trace::Hidden => -1.,
                game::Trace::Reachable => 0.,
                game::Trace::Miss => 1.,
            },
            f32::from(lighting.environment),
            f32::from(lighting.occlusion),
        ];
        self.program.bind(values)
    }
}

struct Draw<P> {
    compile: fn([u32; 2]) -> Shader<P>,
    view: Option<Shader<P>>,
}
struct Snapshot {
    extent: [u32; 2],
    game: Game,
    lighting: Lighting,
}

struct Simulation {
    jump: Option<pixelflow_runtime::audio::Cue>,
    game: Game,
    lighting: Lighting,
    last: Option<Instant>,
    pending: f32,
}

impl Simulation {
    fn new(jump: Option<pixelflow_runtime::audio::Cue>) -> Self {
        Self {
            jump,
            game: Game::new(0),
            lighting: LIT,
            last: None,
            pending: 0.,
        }
    }

    fn key(&mut self, key: KeySymbol) -> Result<(), HandlerError> {
        let g = &mut self.game;
        match key {
            KeySymbol::Char('l' | 'L') => self.lighting.environment = !self.lighting.environment,
            KeySymbol::Char('o' | 'O') => self.lighting.occlusion = !self.lighting.occlusion,
            KeySymbol::Left | KeySymbol::Char('a' | 'A') => return self.hop(-1),
            KeySymbol::Right | KeySymbol::Char('d' | 'D') => return self.hop(1),
            KeySymbol::Up | KeySymbol::Char('w' | 'W') => g.bend = Bend::Up,
            KeySymbol::Down | KeySymbol::Char('s' | 'S') => g.bend = Bend::Down,
            KeySymbol::Char(' ' | 'f' | 'F') => g.bend = Bend::Flat,
            KeySymbol::Char('r' | 'R') => *g = Game::new(if g.won() { 0 } else { g.room }),
            _ => {}
        }
        Ok(())
    }
    fn hop(&mut self, direction: isize) -> Result<(), HandlerError> {
        if !self.game.hop(direction) {
            return Ok(());
        }
        if let Some(jump) = &self.jump {
            jump.play()?;
        }
        Ok(())
    }
    fn advance(&mut self, time: Instant) {
        if let Some(last) = self.last.replace(time) {
            self.pending += time.saturating_duration_since(last).as_secs_f32().min(0.1);
        }
        while self.pending >= STEP {
            self.game.step();
            self.pending -= STEP;
        }
    }
}

impl Transducer for Simulation {
    type Input = EngineEvent;
    type Output = Option<Snapshot>;
    fn step(&mut self, event: Self::Input) -> Result<Self::Output, HandlerError> {
        match event {
            EngineEvent::Management(EngineEventManagement::KeyDown { key, .. }) => self.key(key)?,
            EngineEvent::Data(EngineEventData::RequestFrame {
                timestamp, target, ..
            }) => {
                self.advance(timestamp);
                return Ok(Some(Snapshot {
                    extent: [target.surface.frame_width, target.surface.frame_height],
                    game: self.game.clone(),
                    lighting: self.lighting,
                }));
            }
            _ => {}
        }
        Ok(None)
    }
}

impl<P: SceneProgram<PARAMETERS>> Transducer for Draw<P> {
    type Input = Snapshot;
    type Output = Scene;
    fn step(
        &mut self,
        Snapshot {
            extent,
            game,
            lighting,
        }: Snapshot,
    ) -> Result<Scene, HandlerError> {
        if self.view.as_ref().is_none_or(|v| v.extent != extent) {
            self.view = Some((self.compile)(extent));
        }
        Ok(self
            .view
            .as_mut()
            .expect("compiled scene")
            .draw_with(&game, lighting))
    }
}

fn main() -> anyhow::Result<()> {
    let [width, height] = SIZE;
    let mut troupe = EngineTroupe::with_config(EngineConfig {
        window: WindowConfig {
            title: TITLE.into(),
            width,
            height,
        },
        ..Default::default()
    })?;
    #[cfg(feature = "audio")]
    let mut audio = pixelflow_runtime::audio::AudioScene::default();
    #[cfg(feature = "audio")]
    let simulation = Simulation::new(Some(sound::jump(&mut audio)));
    #[cfg(feature = "audio")]
    let music = sound::music(&mut audio);
    #[cfg(feature = "audio")]
    music
        .play()
        .map_err(|err| anyhow::anyhow!("start music: {err:?}"))?;
    #[cfg(not(feature = "audio"))]
    let simulation = Simulation::new(None);
    let draw = Draw {
        view: None,
        compile: |extent| {
            let lattice = Lattice::new(extent);
            #[cfg(all(feature = "metal", target_os = "macos"))] // cfg-encapsulation: backend choice
            let lattice = lattice.on(pixelflow_core::Metal);
            Shader::new(lattice)
        },
    };
    let window = WindowDescriptor {
        width,
        height,
        title: TITLE.into(),
        resizable: true,
        ..Default::default()
    };
    let _handle = troupe
        .engine_handle()
        .register_transducer(simulation.then(draw.on_some()), window)?;
    #[cfg(feature = "audio")]
    let result = troupe.play_with_audio(audio);
    #[cfg(not(feature = "audio"))]
    let result = troupe.play();
    result.map_err(anyhow::Error::from_boxed)
}

#[test]
fn replay_frame_requests_without_an_engine() {
    use std::time::Duration;
    let mut app = Simulation::new(None).then(
        Draw {
            compile: |size| Shader::new(Lattice::new(size)),
            view: None,
        }
        .on_some(),
    );
    let start = Instant::now();
    let request = |i| {
        let interval = Duration::from_millis(16);
        let timestamp = start + interval * i;
        EngineEvent::Data(EngineEventData::RequestFrame {
            target: pixelflow_runtime::display::messages::FrameTarget {
                surface: pixelflow_runtime::display::messages::Surface {
                    id: pixelflow_runtime::display::messages::WindowId::PRIMARY,
                    width_px: SIZE[0],
                    height_px: SIZE[1],
                    frame_width: SIZE[0],
                    frame_height: SIZE[1],
                    scale: 1.,
                },
                generation: pixelflow_runtime::display::messages::Generation::NONE.next(),
            },
            timestamp,
            target_timestamp: timestamp + interval,
            refresh_interval: interval,
        })
    };
    for i in 1..=3 {
        assert!(matches!(
            app.step(request(i)).unwrap(),
            Some(Scene::Packed(_))
        ));
    }
}

#[test]
fn render_level() {
    use pixelflow_graphics::render::{Frame, color::PlatformPixel};
    let extent = SIZE.map(|n| n * 2);
    let mut view = Shader::new(Lattice::new(extent));
    let mut pixels = Frame::<PlatformPixel>::new(extent[0], extent[1]);
    view.draw(&Game::new(0)).render(&mut pixels, 2);
    let center = pixels.pitch() * (extent[1] as usize / 2) + extent[0] as usize / 2;
    assert_ne!(pixels.as_slice()[0], pixels.as_slice()[center]);
    if let Some(path) = std::env::var_os("FOLDLIGHT_PREVIEW") {
        std::fs::write(path, pixels.as_bytes()).expect("write preview");
    }
}

#[test]
fn lighting_controls_change_the_same_scene_independently() {
    use pixelflow_graphics::render::{Frame, color::PlatformPixel};
    let mut view = Shader::new(Lattice::new(SIZE));
    let game = Game::new(0);
    let mut render = |lighting| {
        let mut pixels = Frame::<PlatformPixel>::new(SIZE[0], SIZE[1]);
        view.draw_with(&game, lighting).render(&mut pixels, 2);
        pixels
    };
    let lit = render(LIT);
    for option in [
        Lighting {
            environment: false,
            ..LIT
        },
        Lighting {
            occlusion: false,
            ..LIT
        },
    ] {
        let changed = render(option);
        let differences = lit
            .as_slice()
            .iter()
            .zip(changed.as_slice())
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            differences > 100 && differences < lit.as_slice().len() / 4,
            "lighting affected {differences} pixels"
        );
    }
    assert_eq!(render(LIT).as_slice(), lit.as_slice());
}

#[test]
fn foreground_bounds_preserve_the_painted_scene() {
    use pixelflow_graphics::render::{Frame, color::PlatformPixel};

    // Choosing every foreground arm unconditionally retains the same
    // antialiased paint, including where two objects overlap.
    let extent = [512, 320];
    let (scene, params) = field(extent);
    let all = scene.fold(&|channels| Rgba::from(channels), &|_, foreground, _| {
        foreground
    });
    let compile = |color: &Rgba| Shader {
        program: Lattice::new(extent).compile_scene(color, params).unwrap(),
        extent,
    };
    let mut guarded = compile(&scene);
    let mut reference = compile(&all);
    let mut a = Frame::<PlatformPixel>::new(extent[0], extent[1]);
    let mut b = Frame::<PlatformPixel>::new(extent[0], extent[1]);
    for room in 0..game::ROOMS.len() {
        let mut game = Game::new(room);
        for bend in [Bend::Down, Bend::Up] {
            game.bend = bend;
            for _ in 0..45 {
                game.step();
            }
            guarded.draw(&game).render(&mut a, 2);
            reference.draw(&game).render(&mut b, 2);
            assert!(
                a.as_bytes()
                    .iter()
                    .zip(b.as_bytes())
                    .all(|(x, y)| x.abs_diff(*y) <= 1),
                "foreground clipped in room {room} during {bend:?}"
            );
        }
    }
}

#[test]
fn retina_preserves_the_entire_playfield() {
    use pixelflow_graphics::render::{Frame, color::PlatformPixel};
    let game = Game::new(0);
    let render = |extent: [u32; 2]| {
        let mut pixels = Frame::<PlatformPixel>::new(extent[0], extent[1]);
        Shader::new(Lattice::new(extent))
            .draw(&game)
            .render(&mut pixels, 2);
        pixels
    };
    let normal = render(SIZE);
    let retina = render(SIZE.map(|n| 2 * n));
    let w = SIZE[0] as usize;
    let mut error = 0usize;
    let mut detail = 0;
    let high = retina.as_bytes();
    for (i, pixel) in normal.as_bytes().chunks_exact(4).enumerate() {
        let start = 4 * (i / w * 4 * w + 2 * (i % w));
        for c in 0..3 {
            let samples = [0, 4, 8 * w, 8 * w + 4].map(|offset| high[start + c + offset] as usize);
            detail += usize::from(samples[0].abs_diff(samples[1]) > 10);
            error += (4 * pixel[c] as usize).abs_diff(samples.into_iter().sum());
        }
    }
    let mean = error as f32 / (12 * normal.as_slice().len()) as f32;
    assert!(mean < 1., "downsampled mean channel error {mean}");
    assert!(detail > 1000, "only {detail} subpixel edges");
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
#[path = "foldlight/bench.rs"]
mod bench;

#[test]
fn discovers_static_background() {
    let (color, _) = field(SIZE);
    let k = pixelflow_graphics::render::packed::packed_kernel(&color, [16, 8, 0, 24]);
    let p = pixelflow_core::lattice::materialize::Plan::discover(&k);
    assert_eq!(p.selected(SIZE).len(), 3);
}

#[test]
fn moon_shadow_switches_sides_across_the_sky() {
    use pixelflow_graphics::render::{Frame, color::PlatformPixel};
    let mut view = Shader::new(Lattice::new(SIZE));
    let mut image = Frame::<PlatformPixel>::new(SIZE[0], SIZE[1]);
    let mut game = Game::new(0);
    for (i, away) in [(0, -1), (5, 1)] {
        game.anchor = i;
        game.x = game::center(i) as f32;
        game.feet = game::ROOMS[0][i] as f32;
        let mut sample = |environment| {
            view.draw_with(
                &game,
                Lighting {
                    environment,
                    occlusion: false,
                },
            )
            .render(&mut image, 2);
            [away, -away].map(|side| {
                let x = (game::center(i) + side * 12) as usize * 2;
                let y = game.feet as usize * 2 + 2;
                let offset = (y * image.pitch() + x) * 4;
                image.as_bytes()[offset..offset + 4]
                    .iter()
                    .map(|v| i32::from(*v))
                    .sum::<i32>()
            })
        };
        let [dark, bright] = sample(true);
        let [a, b] = sample(false);
        assert!(
            // The scarf and tail also cast light-side shadows. Check
            // directional contrast rather than assuming that side is empty.
            a - dark > 100 && a - dark > 3 * (b - bright).abs(),
            "island {i}: shadow {} vs {}",
            a - dark,
            b - bright
        );
    }
}
