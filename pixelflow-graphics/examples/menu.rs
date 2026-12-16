//! Run with `cargo run --release -p pixelflow-graphics --example menu -- menu.png`.
//! The key and pointer below stand in for a device event stream.
#[path = "support/png.rs"]
mod png;

use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Uniform};
use pixelflow_graphics::{
    Frame, Rgba8,
    colors::Rgba,
    fonts::Font,
    render::scene::{Scene, compile_packed_for},
    ui::{
        Action, Button, Hit, Id, Input, Key, Phase, Size, State, Style, Surface, label, meter, row,
    },
};

const KINDLE: Id = Id::new(1);
const WARD: Id = Id::new(2);
const MEND: Id = Id::new(3);
const VOLUME: Id = Id::new(4);

kernel! {
    // All layout below is local to a centered 480 × 240 canvas.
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

fn menu(font: &Font<'_>, [kindle, ward, mend]: [Button; 3], volume: Kernel) -> Surface {
    let style = Style::default();
    let text = |s: &str, height| label(font, s, height, 2.);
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
    let slider = style.slider(VOLUME, Size::new(326., 14.), volume);
    let canvas = Size::new(480., 240.);
    panel(header, cards, caption, slider)
        .fit(canvas, Size::new(960., 480.))
        .over(&Surface::decoration(Rgba::rgb(0x101927)))
}

fn main() {
    let path = std::env::args().nth(1).expect("pass an output PNG path");
    let font = Font::parse(include_bytes!("../assets/DejaVuSansMono-Fallback.ttf")).expect("font");
    let volume = Uniform::new(0.25);
    let buttons = [KINDLE, WARD, MEND].map(Button::new);
    let screen = menu(&font, buttons, volume.kernel());
    let program = compile_packed_for::<Rgba8>(screen.color(), [960, 480]);
    let hits = screen.pointers(2).sample(&[[480., 240.], [657.5, 410.]]);
    assert_eq!(hits[0], Hit::Button(WARD));
    let (state, action) = State::default().step(&screen, Input::Pointer(0, Phase::Down, hits[1]));
    let Some(Action::Set(VOLUME, requested)) = action else {
        panic!("expected volume")
    };
    assert!((requested - 0.625).abs() <= f32::EPSILON);
    let (state, action) = state.step(&screen, Input::Key(Key::Shortcut('s')));
    assert_eq!(action, Some(Action::Activate(WARD)));

    let mut block = program.block();
    for button in buttons {
        block
            .set(button.uniform(), button.value(&state))
            .expect("button feedback");
    }
    block.set(volume, requested).expect("volume binding");
    let mut frame = Frame::<Rgba8>::new(960, 480);
    Scene::Packed(program.frame_with(&block)).render(&mut frame, 2);
    png::write_png(&path, 960, 480, frame.as_bytes());
    println!("wrote {path} with Ward focused and volume set to {requested:.3}");
}
