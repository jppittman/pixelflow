//! A projected row must choose the same item the color kernel displays.
use pixelflow_core::Kernel;
use pixelflow_graphics::{
    Bgra8, Frame, Pixel, Rgba8,
    colors::Rgba,
    render::scene::{Scene, compile_packed_for},
    ui::{Browse, Catalog, Choices, Hit, Size, Surface, chamfer, column},
};

#[test]
fn a_short_last_page_has_no_phantom_offer() {
    let items = ["cloak", "seal", "crown", "book", "wand"];
    let list = Catalog::new(&items, 3, 2);
    assert_eq!(list.browse(Browse::PageDown), 4);
    let last = Catalog::new(&items, 4, 2);
    assert_eq!(last.current(), Some(&"wand"));
    assert_eq!(last.browse(Browse::Next), 0);
    assert_eq!(last.browse(Browse::PageUp), 2);
    assert_eq!(
        last.visible()
            .map(|r| (r.slot, r.index, r.selected))
            .collect::<Vec<_>>(),
        [(0, 4, true)]
    );
    let none = Catalog::<u8>::new(&[], 0, 2);
    assert_eq!(none.current(), None);
    assert_eq!(none.visible().count(), 0);
    assert_eq!(none.browse(Browse::Previous), 0);
}

fn check<P: Pixel>(first: [u8; 4], second: [u8; 4]) {
    let items = [0xff0000, 0x0000ff];
    let list = Catalog::new(&items, 1, 2);
    let mut choices = Choices::default();
    let size = Size::new(16., 12.);
    let d = chamfer(size, 4.);
    let rows = list.visible().map(|row| {
        let face = Rgba::rgb(*row.item);
        choices
            .choice(*row.item, face)
            .select(&d.le(&Kernel::constant(0.)), &Surface::clear())
    });
    let menu = column(size, rows).center(12., 12.);
    let points = [
        [4.5, 0.5],
        [12.5, 11.5],
        [12.5, 12.],
        [12.5, 17.5],
        [20.5, 16.5],
    ];
    let answers = menu.pointers(5).sample(&points);
    assert_eq!(
        answers
            .iter()
            .map(|hit| match hit {
                Hit::Button(id) => Some(*choices.get(*id)),
                Hit::Pass => None,
                hit => panic!("unexpected hit {hit:?}"),
            })
            .collect::<Vec<_>>(),
        [None, Some(items[0]), Some(items[1]), Some(items[1]), None]
    );
    let mut frame = Frame::<P>::new(24, 24);
    let program = compile_packed_for::<P>(menu.color(), [24, 24]);
    Scene::Packed(program.frame_with(&program.block())).render(&mut frame, 2);
    let pixel = |x: usize, y: usize| {
        let i = 4 * (frame.pitch() * y + x);
        &frame.as_bytes()[i..i + 4]
    };
    assert_eq!(pixel(4, 0), [0; 4]);
    assert_eq!(pixel(12, 11), first);
    assert_eq!(pixel(12, 12), second);
    assert_eq!(pixel(20, 16), [0; 4]);
}

#[test]
fn placed_rows_and_cut_corners_agree_in_both_byte_orders() {
    check::<Rgba8>([255, 0, 0, 255], [0, 0, 255, 255]);
    check::<Bgra8>([0, 0, 255, 255], [255, 0, 0, 255]);
}

#[test]
fn one_field_accepts_new_geometry_without_recompiling_either_projection() {
    use pixelflow_core::Lattice;
    use pixelflow_graphics::{
        render::{
            color::PlatformPixel,
            scene::{SceneField, SceneProgram},
        },
        ui::{RegionField, Regions},
    };
    let field = RegionField::<4>::default();
    let menu = field.surface(|cell| {
        Rgba::rgb(0xffffff).select(
            &cell
                .material
                .gt(&1.5.into())
                .and(&cell.distance.lt(&0.0.into())),
            &Rgba::rgb(0),
        )
    });
    let mut scene = SceneField {
        color: menu.color(),
        params: [],
        sampling: None,
    }
    .compile_with_inputs(&Lattice::new([24, 16]), &[field.input()])
    .unwrap();
    let points = [[2.5, 2.5], [5.5, 5.5], [8.5, 8.5], [11.5, 8.5], [19.5, 8.5]];
    let picker = menu.pointers(points.len());
    let mut rows = Regions::<&str, 4>::default();
    rows.rectangle(Some("box"), [8., 8., 12., 12.], 3., 0., 1.);
    rows.disc("disc", [8.5, 8.5], 3., 2.);
    rows.rectangle(None, [5.5, 5.5, 2., 2.], 0., 0., 2.);
    let mut moved = Regions::<&str, 4>::default();
    // The wide button must keep its own distance even where its local
    // coordinates would select the narrower first row.
    moved.disc("narrow", [0., 0.], 1., 1.);
    moved.rectangle(Some("wide"), [15.5, 8.5, 12., 4.], 0., 0., 2.);
    let first = scene.bind_samples([], &[rows.samples()]);
    let second = scene.bind_samples([], &[moved.samples()]);
    let white = |scene: Scene| {
        let mut frame = Frame::<PlatformPixel>::new(24, 16);
        scene.render(&mut frame, 1);
        points.map(|[x, y]| {
            frame.as_u32_slice()[y as usize * frame.pitch() + x as usize] & 0x00ff_ffff
                == 0x00ff_ffff
        })
    };
    assert_eq!(white(second), [false, false, false, true, true]);
    assert_eq!(white(first), [false, true, true, false, false]);
    let answers = rows.bind(&field, picker);
    assert_eq!(
        answers.sample(&points),
        [None, None, Some(&"disc"), Some(&"box"), None]
    );
}

#[test]
#[should_panic(expected = "region capacity")]
fn region_overflow_is_an_error() {
    let mut cells = pixelflow_graphics::ui::Regions::<_, 1>::default();
    cells.disc(1, [0., 0.], 1., 0.);
    cells.disc(2, [0., 0.], 1., 0.);
}

#[test]
fn scheduling_depends_on_viewport_and_target_only() {
    use pixelflow_core::{DiscreteParam, Lattice};
    use pixelflow_graphics::render::scene::{CpuScene, SceneField, SceneSchedule};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    static LOADS: AtomicUsize = AtomicUsize::new(0);
    fn load(extent: [u32; 2]) -> Result<CpuScene<0>, String> {
        LOADS.fetch_add(1, Ordering::Relaxed);
        let input = DiscreteParam::new([1, 1]);
        let color = Rgba::new(input.nearest(), 0., 0., 1.);
        SceneField {
            color: &color,
            params: [],
            sampling: None,
        }
        .compile_with_inputs(&Lattice::new(extent), &[input])
        .map_err(|err| err.to_string())
    }
    let program = SceneSchedule::new(load);
    let frame = |w, gpu, value| {
        program
            .bind([w, 5], gpu, [], &[Arc::new(vec![value])])
            .unwrap()
    };
    let _first = frame(17, false, 0.);
    let _second = frame(17, false, 1.);
    assert_eq!(LOADS.load(Ordering::Relaxed), 1);
    let _resized = frame(31, false, 1.);
    assert_eq!(LOADS.load(Ordering::Relaxed), 2);
    let _device = frame(31, true, 1.);
    assert_eq!(LOADS.load(Ordering::Relaxed), 3);
}
