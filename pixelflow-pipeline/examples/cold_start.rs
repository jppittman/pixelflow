//! What a scene's first frame costs on three paths, and what a frame costs
//! afterwards.
//!
//! ```text
//! cargo run --release -p pixelflow-pipeline --example cold_start
//! ```
//!
//! This is step 2 of
//! `docs/compiler/2026-12-26-compile-ahead-schedule-at-runtime.md`. That
//! design moves the search for a good expression to build time and leaves
//! run time to emit code for an expression already chosen. The tree can
//! already do both halves separately: `encode_pixels` searches and stores
//! the chosen expression, and `Drawing` restores it and emits with no
//! search. So the two questions the design needs answered are measurable
//! today: how long does emission alone take, and does a scene drawn that way
//! run as fast as one compiled live.
//!
//! **Paths.**
//!
//! - `live`: `Lattice::compile_scene_with`, what an application calls today.
//!   It places sub-pictures into cached planes, searches, and emits.
//! - `rows`: `Lattice::compile_pixels` on the packed pixel kernel. Search and
//!   emission in one call, the whole picture as one program, no planes.
//! - `stored`: `encode_pixels` in one process (`bake`), then `Drawing::new`
//!   and `Drawing::bind` on the bytes in another (`load`). The load process
//!   never constructs the scene and refuses to go on if it saturated
//!   anything. It draws the same one program `rows` does.
//!
//! `stored` against `rows` isolates the cost of the search. `stored` against
//! `live` is the comparison an application would feel, and it also carries
//! the difference between one program and a program with cached planes.
//!
//! **Protocol.** Every row is one fresh process, because the saturation and
//! code caches are process-wide and a second compile in one process is not
//! cold. The driver (no arguments) runs each row [`REPS`] times and prints
//! the median. A frame is timed on one worker: [`WARMUP_FRAMES`] untimed,
//! then the median of [`TIMED_FRAMES`]. `first_frame_ms` is the first draw,
//! which includes whatever the path compiles lazily. Wall-clock numbers from
//! a shared host are comparable between rows of one run and not across runs.
//!
//! `pixels` is a hash of the last frame. `stored` and `rows` are expected to
//! agree; `live` draws through planes and may differ in low bits.

#[path = "../../pixelflow-graphics/examples/vesper_wardrobe/drawing.rs"]
mod drawing;

use std::collections::BTreeMap;
use std::process::Command;
use std::time::Instant;

use drawing::{painting, read};
use pixelflow_compiler::kernel;
use pixelflow_core::lattice::manifold::image::{Drawing, encode_pixels};
use pixelflow_core::raster::{PitchedPlane, Raster};
use pixelflow_core::{Kernel, Lattice, Uniform};
use pixelflow_graphics::{
    Frame,
    colors::Rgba,
    fonts::Font,
    render::color::PlatformPixel,
    render::scene::{Automatic, SceneLattice, SceneProgram},
    scene3d::{Hit, Plane, Ray, Sphere, checker, sky},
    ui::{Button, Id, Size, Style, Surface, label, meter, row},
};

/// Fresh processes per row.
const REPS: usize = 3;
const WARMUP_FRAMES: usize = 3;
const TIMED_FRAMES: usize = 15;

const SCENES: [(&str, [[u32; 2]; 3]); 3] = [
    ("sphere", [[1280, 720], [1920, 1080], [2560, 1440]]),
    ("menu", [[960, 480], [1280, 640], [1920, 960]]),
    ("portrait", [[560, 640], [840, 960], [1120, 1280]]),
];

fn k(n: f32) -> Kernel {
    Kernel::constant(n)
}
fn shift(x: &Kernel, n: f32) -> Kernel {
    x.sub(&k(n))
}
fn unit(x: Kernel) -> Kernel {
    x.clamp(&k(0.), &k(1.))
}

macro_rules! layer {
    ($name:literal) => {
        include_str!(concat!(
            "../../pixelflow-graphics/examples/vesper_wardrobe/layers/",
            $name,
            ".paths"
        ))
    };
}

/// The wardrobe example's figure in plate, striking.
fn portrait() -> Rgba {
    let layers = [
        layer!("ponytail"),
        layer!("mantle"),
        layer!("lining"),
        layer!("leggings"),
        layer!("boots"),
        layer!("greaves"),
        layer!("casting-arm"),
        layer!("far-pauldron"),
        layer!("casting-forearm"),
        layer!("far-vambrace"),
        layer!("strike"),
        layer!("neck"),
        layer!("sun-skirt"),
        layer!("breastplate"),
        layer!("fauld"),
        layer!("left-arm"),
        layer!("near-pauldron"),
        layer!("near-vambrace"),
    ];
    let scale = 2.;
    let layers: Vec<_> = layers.into_iter().flat_map(read).collect();
    let body = painting(&layers, scale, [0., 0.], Rgba::rgb(0x302336));
    const HEAD: f32 = 1254. / 60.;
    let portrait = painting(
        &read(layer!("head")),
        scale / HEAD,
        [-109. * HEAD, -13. * HEAD],
        body,
    );
    let [x, y] = [Kernel::x(), Kernel::y()].map(|p| p.add(&k(0.5)));
    portrait.at(x, y)
}

kernel! {
    pub fn panel(title: Surface, slots: Surface, caption: Surface, level: Surface) -> Surface {
        let audio = (X < -124.).select(caption.at(X + 168., Y), level.at(X - 48., Y));
        let body = (Y < 62.).select(slots, audio.at(X, Y - 85.));
        (Y < -62.).select(title.at(X, Y + 85.), body)
    }
    pub fn stroke(d: f32) -> f32 { (1.5 - d.abs()).clamp(0., 1.) }
    pub fn spark() -> f32 {
        let a = X.abs() * 1.6 + Y.abs();
        let b = Y.abs() * 1.6 + X.abs();
        stroke(a.min(b) - 16.).max((4. - X.hypot(Y)).clamp(0., 1.))
    }
    pub fn seal() -> f32 {
        stroke(X.hypot(Y) - 16.).max(stroke(X.abs() + Y.abs() - 9.))
    }
    pub fn cross() -> f32 {
        let a = X.abs().max(Y.abs()) - 15.;
        let b = X.abs().min(Y.abs()) - 5.;
        stroke(a.max(b))
    }
}

/// The menu example's text and buttons.
fn menu() -> Rgba {
    let font = Font::parse(include_bytes!(
        "../../pixelflow-graphics/assets/DejaVuSansMono-Fallback.ttf"
    ))
    .expect("font");
    let [kindle, ward, mend] = [Id::new(1), Id::new(2), Id::new(3)].map(Button::new);
    let volume = Uniform::new(0.25).kernel();
    let style = Style::default();
    let text = |s: &str, height| label(&font, s, height, 2.);
    let title = Surface::clear()
        .ink(text("SPELLBOOK", 21.), style.text.clone())
        .center(-160., 0.);
    let header = meter(7, 17., 5., 5., &style).center(153., 0.).over(&title);
    let spells = [
        (kindle, 'a', "A  Kindle", spark(), 0xffae75),
        (ward, 's', "S  Ward", seal(), 0x9bd5ff),
        (mend, 'd', "D  Mend", cross(), 0x71e6c3),
    ];
    let cards = row(
        Size::new(144., 112.),
        spells.map(|(button, key, name, icon, tint)| {
            let caption = text(name, 17.).at(Kernel::x(), kernel!(|| Y - 28.));
            let glyph = icon.at(Kernel::x(), kernel!(|| Y + 12.));
            style
                .button(button, Size::new(134., 104.), &caption)
                .ink(glyph, Rgba::rgb(tint))
                .shortcut(key)
        }),
    );
    let caption = Surface::clear().ink(text("VOLUME", 16.), style.text.clone());
    let slider = style.slider(Id::new(4), Size::new(326., 14.), volume);
    let canvas = Size::new(480., 240.);
    panel(header, cards, caption, slider)
        .fit(canvas, Size::new(960., 480.))
        .over(&Surface::decoration(Rgba::rgb(0x101927)))
        .color()
        .clone()
}

fn world(ray: &Ray, floor_height: f32) -> Rgba {
    let floor = Plane::at_height(k(floor_height)).hit(ray);
    floor.select(
        &checker(&floor.point()[0], &floor.point()[2], &floor.footprint()),
        &sky(ray),
    )
}

/// A chrome sphere over a checker floor.
fn sphere() -> Rgba {
    let ray = Ray::through_screen(1920., 1080.);
    let sphere: Hit = Sphere::new([k(0.0), k(0.0), k(4.0)], k(1.0)).hit(&ray);
    let mirrored = ray.reflected(sphere.normal());
    sphere.select(&world(&mirrored, -1.0), &world(&ray, -1.0))
}

fn scene(name: &str) -> Rgba {
    match name {
        "sphere" => sphere(),
        "menu" => menu(),
        "portrait" => portrait(),
        other => panic!("unknown scene {other}"),
    }
}

/// Saturation misses and native emissions so far in this process.
fn compiler_work() -> [u64; 2] {
    [
        pixelflow_search::runtime::saturation_cache_stats().misses as u64,
        pixelflow_codegen::emit::emission_count() as u64,
    ]
}

fn hash(bytes: impl IntoIterator<Item = u8>) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    bytes
        .into_iter()
        .fold(OFFSET, |h, b| (h ^ u64::from(b)).wrapping_mul(PRIME))
}

/// One row of output: named numbers, in the order they were recorded.
#[derive(Default)]
struct Row(Vec<(&'static str, String)>);

impl Row {
    fn timed<T>(&mut self, name: &'static str, f: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let out = f();
        let ms = start.elapsed().as_secs_f64() * 1e3;
        self.0.push((name, format!("{ms:.3}")));
        out
    }

    fn count(&mut self, name: &'static str, value: u64) {
        self.0.push((name, value.to_string()));
    }

    /// The first draw, then the median of the timed ones.
    fn frames(&mut self, mut draw: impl FnMut()) {
        self.timed("first_frame_ms", &mut draw);
        for _ in 0..WARMUP_FRAMES {
            draw();
        }
        let mut times: Vec<f64> = (0..TIMED_FRAMES)
            .map(|_| {
                let start = Instant::now();
                draw();
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        self.0
            .push(("frame_ms", format!("{:.3}", times[TIMED_FRAMES / 2])));
    }

    fn print(&self) {
        let fields: Vec<_> = self.0.iter().map(|(k, v)| format!("{k}={v}")).collect();
        println!("ROW\t{}", fields.join("\t"));
    }
}

fn live(name: &str, extent: [u32; 2]) {
    let mut row = Row::default();
    let color = row.timed("build_ms", || scene(name));
    let before = compiler_work();
    let mut program = row.timed("compile_ms", || {
        Lattice::new(extent)
            .compile_scene_with(&color, [], None::<Automatic>)
            .expect("compile scene")
    });
    let [w, h] = extent;
    let mut frame = Frame::<PlatformPixel>::new(w, h);
    row.frames(|| program.bind([]).render(&mut frame));
    let after = compiler_work();
    row.count("saturated", after[0] - before[0]);
    row.count("emitted", after[1] - before[1]);
    row.count("pixels", hash(frame.as_bytes().iter().copied()));
    row.print();
}

/// Draw a bound pixel program into a dense frame.
fn draw(program: &pixelflow_core::Manifold, out: &mut [u32], width: usize) {
    let plane = PitchedPlane {
        width,
        height: out.len() / width,
        pitch: width,
    };
    let raster = Raster::new(program, plane);
    let bands = raster.bands();
    for words in (0..).map_while(|i| bands.words(i)) {
        raster.pixels(words.start, &mut out[words]);
    }
}

fn words(out: &[u32]) -> u64 {
    hash(out.iter().flat_map(|w| w.to_ne_bytes()))
}

fn rows(name: &str, extent: [u32; 2]) {
    let mut row = Row::default();
    let packed = row.timed("build_ms", || scene(name).packed_for::<PlatformPixel>());
    let before = compiler_work();
    let program = row.timed("compile_ms", || {
        let program = Lattice::new(extent).compile_pixels(&packed);
        let block = program.block();
        program.with_uniforms(&block)
    });
    let [w, h] = extent.map(|n| n as usize);
    let mut out = vec![0u32; w * h];
    row.frames(|| draw(&program, &mut out, w));
    let after = compiler_work();
    row.count("saturated", after[0] - before[0]);
    row.count("emitted", after[1] - before[1]);
    row.count("pixels", words(&out));
    row.print();
}

fn bake(name: &str, extent: [u32; 2], file: &str) {
    let mut row = Row::default();
    let packed = row.timed("build_ms", || scene(name).packed_for::<PlatformPixel>());
    let before = compiler_work();
    let image = row.timed("bake_ms", || encode_pixels(&packed, &[], extent));
    let after = compiler_work();
    std::fs::write(file, &image.bytes).expect("write image");
    row.count("saturated", after[0] - before[0]);
    row.count("bytes", image.bytes.len() as u64);
    row.print();
}

/// Never constructs the scene: everything it draws came from `file`.
fn load(extent: [u32; 2], file: &str) {
    let mut row = Row::default();
    let before = compiler_work();
    let bytes = row.timed("read_ms", || std::fs::read(file).expect("read image"));
    let mut drawing = row.timed("link_ms", || Drawing::new(&bytes));
    // An image's arguments are bound by position; this report draws each at
    // the value its author gave it.
    let args: Vec<f32> = drawing
        .capture()
        .uniforms()
        .iter()
        .map(|u| u.default.expect("an argument with no default"))
        .collect();
    let program = row.timed("emit_ms", || drawing.bind(extent, &args));
    let [w, h] = extent.map(|n| n as usize);
    let mut out = vec![0u32; w * h];
    row.frames(|| draw(&program, &mut out, w));
    let after = compiler_work();
    assert_eq!(
        after[0], before[0],
        "loading a stored image saturated; it is not an emit-only path"
    );
    row.count("saturated", 0);
    row.count("emitted", after[1] - before[1]);
    row.count("pixels", words(&out));
    row.print();
}

/// A row, or the message of the panic that refused it.
type Outcome = Result<BTreeMap<String, String>, String>;

/// Run this binary once with `args` and return its row.
fn child(args: &[String]) -> Outcome {
    let exe = std::env::current_exe().expect("own path");
    let output = Command::new(exe).args(args).output().expect("spawn row");
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let message = stderr
            .lines()
            .skip_while(|l| !l.contains("panicked at"))
            .nth(1)
            .unwrap_or_else(|| panic!("row {args:?} failed without a panic message:\n{stderr}"));
        return Err(message.to_string());
    }
    let stdout = String::from_utf8(output.stdout).expect("utf-8 row");
    let line = stdout
        .lines()
        .find_map(|l| l.strip_prefix("ROW\t"))
        .unwrap_or_else(|| panic!("row {args:?} printed no ROW line:\n{stdout}"));
    Ok(line
        .split('\t')
        .map(|field| {
            let (k, v) = field.split_once('=').expect("key=value");
            (k.to_string(), v.to_string())
        })
        .collect())
}

/// The median over [`REPS`] fresh processes of every timing, and the counts
/// of the last one after checking that every run agreed on them. A path that
/// refuses a scene refuses it every time, so the first refusal is the row.
fn median(args: &[String]) -> Outcome {
    let runs = (0..REPS)
        .map(|_| child(args))
        .collect::<Result<Vec<_>, _>>()?;
    let mut out = runs[0].clone();
    for (key, value) in &mut out {
        if key.ends_with("_ms") {
            let mut times: Vec<f64> = runs
                .iter()
                .map(|r| r[key].parse().expect("a time"))
                .collect();
            times.sort_by(f64::total_cmp);
            *value = format!("{:.3}", times[REPS / 2]);
        } else {
            assert!(
                runs.iter().all(|r| r[key] == *value),
                "row {args:?}: `{key}` differs between runs"
            );
        }
    }
    Ok(out)
}

fn driver() {
    let dir = std::env::temp_dir().join(format!("pixelflow-cold-start-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch directory");
    println!(
        "| scene | extent | path | to first call ms | first frame ms | frame ms | saturated | emitted | pixels |"
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    let mut bakes = Vec::new();
    for (name, extents) in SCENES {
        for [w, h] in extents {
            let size = [w.to_string(), h.to_string()];
            let args = |mode: &str, rest: &[&str]| -> Vec<String> {
                [mode]
                    .into_iter()
                    .chain(rest.iter().copied())
                    .map(String::from)
                    .collect()
            };
            let file = dir.join(format!("{name}-{w}x{h}.pfp"));
            let file = file.to_str().expect("utf-8 path");
            let live = median(&args("live", &[name, &size[0], &size[1]]));
            let rows = median(&args("rows", &[name, &size[0], &size[1]]));
            let baked = median(&args("bake", &[name, &size[0], &size[1], file]));
            let stored = baked
                .clone()
                .and_then(|_| median(&args("load", &[&size[0], &size[1], file])));
            let paths: [(&str, &Outcome, &[&str]); 3] = [
                ("live", &live, &["compile_ms"]),
                ("rows", &rows, &["compile_ms"]),
                ("stored", &stored, &["read_ms", "link_ms", "emit_ms"]),
            ];
            for (path, outcome, ready) in paths {
                let row = match outcome {
                    Ok(row) => row,
                    Err(refusal) => {
                        println!("| {name} | {w}×{h} | {path} | refused: {refusal} | | | | | |");
                        continue;
                    }
                };
                let ready: f64 = ready
                    .iter()
                    .map(|k| row[*k].parse::<f64>().expect("a time"))
                    .sum();
                println!(
                    "| {name} | {w}×{h} | {path} | {ready:.1} | {} | {} | {} | {} | {:016x} |",
                    row["first_frame_ms"],
                    row["frame_ms"],
                    row["saturated"],
                    row["emitted"],
                    row["pixels"].parse::<u64>().expect("a hash"),
                );
            }
            if let (Ok(baked), Ok(stored)) = (&baked, &stored) {
                bakes.push(format!(
                    "| {name} | {w}×{h} | {} | {} | {} | {} | {} | {} |",
                    baked["bake_ms"],
                    baked["saturated"],
                    baked["bytes"],
                    stored["read_ms"],
                    stored["link_ms"],
                    stored["emit_ms"],
                ));
            }
        }
    }
    println!();
    println!("| scene | extent | bake ms | saturated | bytes | read ms | link ms | emit ms |");
    println!("|---|---|---|---|---|---|---|---|");
    for line in bakes {
        println!("{line}");
    }
    std::fs::remove_dir_all(&dir).expect("remove scratch directory");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let extent = |w: &str, h: &str| [w, h].map(|n| n.parse::<u32>().expect("an extent"));
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] => driver(),
        ["live", name, w, h] => live(name, extent(w, h)),
        ["rows", name, w, h] => rows(name, extent(w, h)),
        ["bake", name, w, h, file] => bake(name, extent(w, h), file),
        ["load", w, h, file] => load(extent(w, h), file),
        _ => panic!(
            "usage: cold_start [live|rows|bake <scene> <w> <h> [file] | load <w> <h> <file>]"
        ),
    }
}
