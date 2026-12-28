//! Exercise the public menu algebra through packed frames and pointer batches.
use pixelflow_compiler::kernel;
use pixelflow_core::{DiscreteParam, Kernel, Uniform};
use pixelflow_graphics::{
    Bgra8, Frame, Pixel, Rgba8,
    colors::Rgba,
    fonts::Font,
    render::scene::{Scene, compile_packed_for},
    ui::{
        Action, Button, Direction, Hit, Id, Input, Key, Phase, Size, State, Style, Surface, column,
        label, meter, row,
    },
};

const A: Id = Id::new(1);
const S: Id = Id::new(2);
const D: Id = Id::new(3);

kernel! {
    // Library fields compose inside the language, including a supplied
    // background that stays in its original coordinates.
    pub fn stencil(mask: f32, front: Surface, back: Surface) -> Surface {
        (mask > 0.5).select(front, back)
    }

    pub fn dial(slider: Surface) -> Surface {
        slider.at(20. * X.atan2(-Y), X.hypot(Y) - 20.)
    }

    pub fn settings(track: Surface, background: Surface) -> Surface {
        let reverse = track.at(-X, Y);
        let foreground = reverse.at((X - 100.) * 0.5, Y - 30.);
        (X >= 24.).select(foreground,background)
    }
}

fn cards() -> Surface {
    let cell = Size::new(158., 47.);
    let cards = [(A, 'a', 0xff0000), (S, 's', 0x00ff00), (D, 'd', 0x0000ff)];
    row(
        cell,
        cards.map(|(id, key, ink)| {
            let face = Surface::decoration(Rgba::rgb(ink))
                .clip(Size::new(150., 32.))
                .center(0., -3.5);
            Surface::choice(id, face.color().clone()).shortcut(key)
        }),
    )
    .center(480., 516.5)
}

#[test]
fn the_cell_owns_the_transparent_padding_and_the_parent_owns_the_clip() {
    let menu = cards();
    let points = [242., 243., 400., 401., 558., 559., 716., 717.].map(|x| [x, 513.]);
    let pick = menu.pointers(points.len());
    use Hit::{Button, Pass};
    assert_eq!(
        pick.sample(&points),
        [
            Pass,
            Button(A),
            Button(A),
            Button(S),
            Button(S),
            Button(D),
            Button(D),
            Pass
        ]
    );
    let clip = menu
        .center(-480., -516.5)
        .fit(Size::new(474., 47.), Size::new(948., 200.));
    assert_eq!(
        clip.pointers(4)
            .sample(&[[474., 52.], [474., 53.], [474., 146.], [474., 147.]]),
        [Pass, Button(S), Button(S), Pass]
    );
    let stack = column(
        Size::new(474., 47.),
        [
            cards().center(-480., -516.5),
            Surface::choice(Id::new(4), Rgba::rgb(0xabcdef)),
        ],
    );
    assert_eq!(
        stack.pointers(2).sample(&[[0., -1.], [0., 0.]]),
        [Button(S), Button(Id::new(4))]
    );
}

#[test]
fn entry_placement_carries_the_slider_and_capture_outside_the_clip() {
    let style = Style::default();
    let menu = settings(
        style.slider(S, Size::new(100., 18.), 0.25),
        Surface::button(A, Size::new(8., 8.), style.face).center(12., 30.),
    );
    let picks = menu.pointers(5).sample(&[
        [12., 30.],
        [50., 30.],
        [100., 30.],
        [150., 30.],
        [225., 30.],
    ]);
    assert_eq!(
        picks,
        [
            Hit::Button(A),
            Hit::Slider(S, 0.75),
            Hit::Slider(S, 0.5),
            Hit::Slider(S, 0.25),
            Hit::Pass
        ]
    );
    let (state, down) = State::default().step(&menu, Input::Pointer(10, Phase::Down, picks[1]));
    assert_eq!(down, Some(Action::Set(S, 0.75)));
    let captured = menu.captured(state.capture(10).unwrap(), 2);
    let [start, end] = captured.sample(&[[-20., 40.], [250., 40.]])[..] else {
        panic!("capture batch length")
    };
    let (state, moved) = state.step(&menu, Input::Pointer(10, Phase::Move, start));
    assert_eq!(moved, Some(Action::Set(S, 1.)));
    let (state, up) = state.step(&menu, Input::Pointer(10, Phase::Up, end));
    assert_eq!(up, Some(Action::Set(S, 0.)));
    assert_eq!(state.capture(10), None);
}

#[test]
fn a_reused_pointer_program_follows_bound_geometry_and_ignores_unused_axes() {
    let center = Uniform::new(20.);
    let slider = Style::default().slider(A, Size::new(16., 4.), 0.5);
    let moved = slider.at(Kernel::x().sub(&center.kernel()), Kernel::y());
    let mut pick = moved.pointers(2);
    let points = [[20., 0.], [2., 0.]];
    assert_eq!(pick.sample(&points), [Hit::Slider(A, 0.5), Hit::Pass]);
    let mut block = pick.block();
    block.set(center, 2.).expect("bound placement");
    pick.bind(&block);
    assert_eq!(pick.sample(&points), [Hit::Pass, Hit::Slider(A, 0.5)]);
    assert_eq!(Surface::clear().pointers(2).sample(&points), [Hit::Pass; 2]);
    assert_eq!(
        Surface::shield(Rgba::clear()).pointers(2).sample(&points),
        [Hit::Block; 2]
    );
}

#[test]
fn two_fingers_cancel_and_release_independently() {
    let menu = cards();
    let (state, _) = State::default().step(&menu, Input::Pointer(1, Phase::Down, Hit::Button(A)));
    let (state, _) = state.step(&menu, Input::Pointer(2, Phase::Down, Hit::Button(S)));
    assert!(state.pressed(A) && state.pressed(S));
    let (state, result) = state.step(&menu, Input::Cancel(1));
    assert_eq!(result, None);
    assert!(!state.pressed(A) && state.pressed(S));
    let (state, result) = state.step(&menu, Input::Pointer(2, Phase::Up, Hit::Button(S)));
    assert_eq!(result, Some(Action::Activate(S)));
    let (state, _) = state.step(&menu, Input::Pointer(1, Phase::Down, Hit::Button(D)));
    let (_, result) = state.step(&menu, Input::Pointer(1, Phase::Up, Hit::Button(A)));
    assert_eq!(result, None);
}

fn render<P: Pixel + Into<Rgba8>>(surface: &Surface) -> Vec<Rgba8> {
    let program = compile_packed_for::<P>(surface.color(), [474, 47]);
    let mut frame = Frame::<P>::new(474, 47);
    Scene::Packed(program.frame_with(&program.block())).render(&mut frame, 1);
    frame.as_slice().iter().copied().map(Into::into).collect()
}

#[test]
fn a_meter_changes_ink_and_a_modal_changes_ownership() {
    let menu = cards().center(-243., -493.);
    let decorated = meter(7, 16., 4., 3., &Style::default())
        .center(158., 20.)
        .over(&menu);
    let points = [110., 126., 142., 158., 174., 190., 206.].map(|x| [x, 20.]);
    let before = menu.pointers(7).sample(&points);
    assert_eq!(decorated.pointers(7).sample(&points), before);
    let image = render::<Rgba8>(&menu);
    assert_eq!(render::<Bgra8>(&menu), image);
    assert_eq!(image[20 * 474 + 79], Rgba8::new(255, 0, 0, 255));
    assert_eq!(image[20 * 474 + 158].a(), 0);
    let marked = render::<Rgba8>(&decorated);
    assert_ne!(marked[20 * 474 + 110], image[20 * 474 + 110]);
    assert_eq!(marked, render::<Bgra8>(&decorated));
    let blocked = Surface::clear().modal(Rgba::clear(), &menu);
    assert_eq!(render::<Rgba8>(&blocked), image);
    assert_eq!(blocked.pointers(7).sample(&points), [Hit::Block; 7]);
}

#[test]
fn a_modal_replaces_the_shortcuts_and_focus_order() {
    let menu = cards();
    let (state, result) = State::default().step(&menu, Input::Key(Key::Shortcut('s')));
    assert_eq!(result, Some(Action::Activate(S)));
    let (state, _) = state.step(&menu, Input::Key(Key::Focus(Direction::Backward)));
    assert_eq!(state.focus(), Some(A));
    let (state, _) = state.step(&menu, Input::Key(Key::Focus(Direction::Backward)));
    let (_, result) = state.step(&menu, Input::Key(Key::Submit));
    assert_eq!(result, Some(Action::Activate(D)));
    let close = Id::new(9);
    let modal = Surface::button(close, Size::new(40., 30.), Rgba::rgb(0x442233))
        .shortcut('p')
        .modal(Rgba::clear(), &menu);
    assert_eq!(
        modal.pointers(2).sample(&[[0., 0.], [322., 513.]]),
        [Hit::Button(close), Hit::Block]
    );
    assert_eq!(
        State::default()
            .step(&modal, Input::Key(Key::Shortcut('s')))
            .1,
        None
    );
    let (state, _) = State::default().step(&modal, Input::Key(Key::Focus(Direction::Forward)));
    assert_eq!(state.focus(), Some(close));
}

#[test]
#[should_panic(expected = "duplicate control")]
fn duplicate_control_is_an_error() {
    let _menu = row(Size::new(32., 32.), [cards(), cards()]);
}

#[test]
fn a_dial_and_its_drag_keep_the_same_polar_map() {
    let length = 40. * std::f32::consts::PI;
    let menu = dial(Style::default().slider(S, Size::new(length, 8.), 0.75));
    let points = [[-20., 0.], [0., -20.], [20., 0.], [100., 0.]];
    let [
        Hit::Slider(S, left),
        Hit::Slider(S, top),
        Hit::Slider(S, right),
        Hit::Pass,
    ] = menu.pointers(4).sample(&points)[..]
    else {
        panic!("dial ring coverage")
    };
    for (observed, expected) in [(left, 0.25), (top, 0.5), (right, 0.75)] {
        assert!(
            (observed - expected).abs() < 0.001,
            "expected {expected}, received {observed} (dial {left}, {top}, {right})"
        );
    }
    assert_eq!(
        menu.captured(S, 1).sample(&points[3..]),
        [Hit::Slider(S, right)]
    );
}

#[test]
fn disabled_controls_shield_only_their_own_support() {
    let style = Style::default();
    let disabled = Surface::button(A, Size::new(30., 20.), style.face.clone())
        .shortcut('a')
        .disabled();
    let menu = disabled.over(&style.slider(S, Size::new(100., 20.), 0.));
    assert_eq!(
        menu.pointers(3).sample(&[[0., 0.], [25., 0.], [100., 0.]]),
        [Hit::Block, Hit::Slider(S, 0.75), Hit::Pass]
    );
    let (state, action) = State::default().step(&menu, Input::Key(Key::Shortcut('a')));
    assert!(action.is_none());
    let (state, _) = state.step(&menu, Input::Key(Key::Focus(Direction::Forward)));
    assert_eq!(state.focus(), Some(S));
    let (state, action) = state.step(&menu, Input::Key(Key::Adjust(Direction::Backward)));
    assert_eq!(action, Some(Action::Nudge(S, Direction::Backward)));
    let (state, _) = state.step(&menu, Input::Pointer(6, Phase::Down, Hit::Slider(S, 1.)));
    assert_eq!(state.capture(6), Some(S));
    let (state, action) = state.step(&menu, Input::Blur);
    assert!(action.is_none());
    assert_eq!(state, State::default());
}

#[test]
fn bind_press_feedback_without_rebuilding_a_label_or_changing_its_hit() {
    let font = Font::parse(include_bytes!("../assets/DejaVuSansMono-Fallback.ttf")).unwrap();
    let caption = label(&font, "A", 16., 1.);
    let button = Button::new(A);
    let menu = Style::default()
        .button(button, Size::new(32., 24.), &caption)
        .center(16., 12.);
    let program = compile_packed_for::<Rgba8>(menu.color(), [32, 24]);
    let paint = |state: &State| {
        let mut block = program.block();
        block.set(button.uniform(), button.value(state)).unwrap();
        let mut frame = Frame::<Rgba8>::new(32, 24);
        Scene::Packed(program.frame_with(&block)).render(&mut frame, 1);
        frame.as_slice().to_vec()
    };
    let picker = menu.pointers(2);
    let points = [[1., 1.], [16., 12.]];
    let hits = picker.sample(&points);
    assert_eq!(hits, [Hit::Button(A); 2]);
    let state = State::default();
    let idle = paint(&state);
    assert!(idle.iter().any(|c| c.r() > 180), "caption has no ink");
    let (state, _) = state.step(&menu, Input::Pointer(1, Phase::Move, hits[0]));
    let hover = paint(&state);
    let (state, _) = state.step(&menu, Input::Pointer(1, Phase::Down, hits[1]));
    let pressed = paint(&state);
    assert_ne!(idle[0], hover[0]);
    assert_ne!(hover[0], pressed[0]);
    assert_eq!(hits, picker.sample(&points));
}

#[test]
fn one_live_stencil_controls_the_packed_frame_and_pointer_batch() {
    let mask = DiscreteParam::new([2, 1]);
    let menu = stencil(
        mask.nearest(),
        Surface::choice(A, Rgba::rgb(0xff0000)),
        Surface::choice(S, Rgba::rgb(0x0000ff)),
    );
    let picker = menu.pointers(2);
    assert!(picker.requires(mask));
    let program = compile_packed_for::<Rgba8>(menu.color(), [2, 1]);
    let mut frame = Frame::<Rgba8>::new(2, 1);
    for values in [[1., 0.], [0., 1.]] {
        let inputs = [mask.snapshot(values.to_vec().into())];
        let hits = picker.sample_with_inputs(&[[0.5, 0.5], [1.5, 0.5]], &inputs);
        Scene::Packed(program.frame_with_inputs(&inputs, &program.block())).render(&mut frame, 1);
        for (i, alpha) in values.into_iter().enumerate() {
            let (id, pixel) = if alpha > 0.5 {
                (A, Rgba8::new(255, 0, 0, 255))
            } else {
                (S, Rgba8::new(0, 0, 255, 255))
            };
            assert_eq!(hits[i], Hit::Button(id));
            assert_eq!(frame.as_slice()[i], pixel);
        }
    }
}

#[test]
#[should_panic(expected = "missing menu glyph")]
fn a_missing_label_character_is_an_error() {
    let font = Font::parse(include_bytes!("../assets/DejaVuSansMono-Fallback.ttf")).unwrap();
    let _caption = label(&font, "\u{ffff}", 12., 1.);
}

#[test]
fn fitted_row_of_identical_clipped_tiles_shares_one_callee() {
    use pixelflow_graphics::ui::chamfer;
    use pixelflow_ir::{ExprData, KernelKey};
    use std::collections::BTreeSet;

    let cell = Size::new(24., 24.);
    let tile_size = Size::new(20., 20.);
    // One non-constant channel (chamfer SDF) inside a clipped tile exercises
    // both static nested-Apply composition (for the centered tile body) and
    // pure comparison-mask inlining (for clip and partition seam masks).
    let tile = Surface::decoration(Rgba::new(chamfer(tile_size, 3.), 0., 0., 1.)).clip(tile_size);

    for n in [4usize, 16, 64] {
        let span = 24. * n as f32;
        let fitted =
            row(cell, (0..n).map(|_| tile.clone())).fit(Size::new(span, 24.), Size::new(span, 24.));
        let packed = fitted.color().packed_for::<Rgba8>();
        let callees: BTreeSet<KernelKey> = packed
            .dag()
            .iter()
            .filter_map(|node| match node.get() {
                ExprData::Apply(r) | ExprData::Ref(r) => Some(r.key()),
                _ => None,
            })
            .collect();
        assert_eq!(
            callees.len(),
            1,
            "expected 1 shared callee for N={n} identical clipped tiles under row().fit(), got {}",
            callees.len()
        );
    }
}
