//! A scene states every input that has no value of its own.
use pixelflow_core::{Kernel, Lattice, Uniform};
use pixelflow_graphics::colors::Rgba;
use pixelflow_graphics::render::scene::{Automatic, SceneLattice, SceneProgram};
use pixelflow_ir::arena::Parameter;

static POSE: Parameter = Parameter {
    of: "hero",
    name: "pose",
};

fn lit_by(level: &Kernel) -> Rgba {
    let one = Kernel::constant(1.0);
    Rgba::new(level.clone(), level.clone(), level.clone(), one)
}

#[test]
fn a_scene_that_leaves_out_an_open_input_does_not_compile() {
    let (pose, glow) = (Uniform::open(&POSE), Uniform::new(0.5));
    let color = lit_by(&pose.kernel().mul(&glow.kernel()));
    let refusal = match Lattice::new([4, 4]).compile_scene(&color, [glow]) {
        Ok(_) => panic!("the scene never says what pose is"),
        Err(refusal) => refusal.to_string(),
    };
    assert_eq!(refusal, "no value was given for `hero.pose`");

    let mut scene = Lattice::new([4, 4])
        .compile_scene(&color, [pose])
        .expect("glow has a value of its own");
    let _bound = scene.bind([1.0]);
}

/// An input the colour declares and never reads can be left out: no program
/// has a place to put it.
#[test]
fn an_open_input_nothing_reads_can_be_left_out() {
    let unread = Kernel::x().at(Kernel::constant(0.5), Uniform::open(&POSE).kernel());
    assert_eq!(unread.uniforms().len(), 1, "declared all the same");
    let mut scene = Lattice::new([4, 4])
        .compile_scene(&lit_by(&unread), [])
        .expect("nothing reads pose");
    let _bound = scene.bind([]);
}

/// An input extraction does away with can be left out too: a slope does not
/// move with a constant lift.
#[test]
fn an_open_input_that_only_a_derivative_reads_can_be_left_out() {
    let time = Uniform::new(0.0);
    let height = Kernel::x().mul(&Uniform::open(&POSE).kernel().add(&Kernel::x()));
    let lifted = Kernel::x().add(&Uniform::open(&POSE).kernel()).dx();
    let named = Kernel::x()
        .sin()
        .at(Kernel::x().mul(&time.kernel()), Kernel::y());
    let frames = core::num::NonZeroU32::new(60).expect("nonzero");
    let compile = |level: &Kernel| {
        Lattice::new([4, 4]).compile_scene_with(
            &lit_by(&named.add(level)),
            [time],
            Some(Automatic { frames }),
        )
    };
    let mut scene = compile(&lifted).expect("the slope is one, whatever pose is");
    let _bound = scene.bind([1.0]);
    assert!(compile(&height.dx()).is_err(), "this slope moves with pose");
}
