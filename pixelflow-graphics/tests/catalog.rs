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
