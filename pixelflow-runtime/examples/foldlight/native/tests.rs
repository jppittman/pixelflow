use super::super::game::{Bend, Game, LIT, Lighting};
use super::*;
use pixelflow_graphics::render::scene::Scene;
use pixelflow_runtime::api::public::{EngineEvent, EngineEventData};
use std::time::Instant;

impl<P: SceneProgram<PARAMETERS>> Shader<P> {
    pub(super) fn draw_with(&mut self, g: &Game, lighting: Lighting) -> Scene {
        self.program.bind(game::values(g, lighting))
    }
    pub(super) fn draw(&mut self, g: &Game) -> Scene {
        self.draw_with(g, LIT)
    }
}

#[test]
fn replay_frame_requests_without_an_engine() {
    use actor_scheduler::mealy::Transducer;
    use pixelflow_runtime::display::messages::Generation;
    use std::time::Duration;
    let mut app = draw::application(None, |size| Shader::new(Lattice::new(size)));
    let start = Instant::now();
    let frame = |i, generation| {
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
                generation,
            },
            timestamp,
            target_timestamp: timestamp + interval,
            refresh_interval: interval,
        })
    };
    let generation = Generation::NONE.next();
    let request = |i| frame(i, generation);
    assert!(matches!(
        app.step(request(1)).unwrap(),
        Some(Scene::Packed(_))
    ));
    assert!(app.step(request(2)).unwrap().is_none());
    let press = |key| {
        EngineEvent::Management(
            pixelflow_runtime::api::public::EngineEventManagement::KeyDown {
                key,
                mods: pixelflow_runtime::input::Modifiers::empty(),
                text: None,
            },
        )
    };
    app.step(press(KeySymbol::Left)).unwrap();
    assert!(app.step(request(3)).unwrap().is_none());
    app.step(press(KeySymbol::Right)).unwrap();
    assert!(app.step(request(1000)).unwrap().is_some());
    assert!(app.step(request(1001)).unwrap().is_some());
    for i in 1002..1100 {
        drop(app.step(request(i)).unwrap());
    }
    assert!(app.step(request(1100)).unwrap().is_none());
    app.step(press(KeySymbol::Char('l'))).unwrap();
    assert!(app.step(request(1101)).unwrap().is_some());
    assert!(app.step(request(1102)).unwrap().is_none());
    // Identical extents can name a different drawable pool.
    assert!(app.step(frame(1103, generation.next())).unwrap().is_some());
    assert!(app.step(frame(1104, generation.next())).unwrap().is_none());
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
