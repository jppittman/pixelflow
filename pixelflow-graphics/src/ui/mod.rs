//! A menu is a picture and a reply at each point.
//!
//! `Surface` is a library field for `kernel!`. Place it with `.at`, choose
//! it with a mask, then request either the color or a batch of replies.
//! Layout consumes its children immediately. A flat list retains keyboard
//! order, shortcuts and the unclipped fields needed during pointer capture.
//! Each independently focusable occurrence needs its own stable [Id].
//!
//! See the [menu example](https://github.com/jppittman/pixelflow/blob/main/pixelflow-graphics/examples/menu.rs).
use crate::colors::Rgba;
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, RecordKernel};
use std::num::NonZeroU16;

mod caption;
mod catalog;
mod input;
mod layout;
mod paint;
mod regions;
pub use caption::{Faces, Mnemonic, label};
pub use catalog::{Browse, Catalog, Choices, Listing};
pub use input::{Action, Direction, Hit, Input, Key, Phase, Picker, Pointer, State};
pub use layout::{Size, chamfer, column, row};
pub use paint::{Button, Style, meter};
pub use regions::{Cell, RegionField, RegionPicker, Regions};

/// The on-lattice representation of a menu answer. Tags and identifiers
/// are exact small integers in the flat real record ABI.
pub mod fields {
    use pixelflow_compiler::kernel;
    kernel! {
        /// Leave the answer under this material intact.
        pub const PASS: f32 = 0.;
        /// Consume input without issuing a command.
        pub const BLOCK: f32 = 1.;
        /// A discrete choice.
        pub const CHOOSE: f32 = 2.;
        /// A continuous choice.
        pub const ADJUST: f32 = 3.;

        /// A tag, stable control identifier and optional normalized argument.
        pub struct Reply { pub tag: f32, pub id: f32, pub value: f32 }

        /// A decoration passes input through.
        pub fn pass() -> Reply { Reply { tag: PASS, id: 0., value: 0. } }
        /// An input shield.
        pub fn block() -> Reply { Reply { tag: BLOCK, id: 0., value: 0. } }
        /// A spatially constant choice.
        pub fn choose(id: f32) -> Reply { Reply { tag: CHOOSE, id, value: 0. } }
        /// A slider with ends at −1 and 1. Keep this field total for capture.
        pub fn slider(id: f32) -> Reply {
            let u = ((X + 1.) * 0.5).clamp(0., 1.);
            Reply { tag: ADJUST, id, value: u }
        }
    }
}
use fields::Reply;

/// Stable identity of a control across presentations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(NonZeroU16);

impl Id {
    /// Zero is reserved for the absence of a control.
    #[must_use]
    pub const fn new(value: u16) -> Self {
        Self(NonZeroU16::new(value).expect("a control id must be nonzero"))
    }

    /// Exact representation in the kernel language.
    #[must_use]
    pub fn scalar(self) -> f32 {
        f32::from(self.0.get())
    }
}

#[derive(Clone)]
struct Control {
    id: Id,
    shortcuts: Vec<char>,
    // Taken from the control before clipping, then placed along with it.
    drag: Option<RecordKernel<Reply>>,
}

/// A premultiplied picture paired with a field of answers.
#[derive(Clone)]
#[must_use]
pub struct Surface {
    color: Rgba,
    reply: RecordKernel<Reply>,
    controls: Vec<Control>,
}

impl Surface {
    /// A label, icon or other decoration. Colors must be premultiplied.
    pub fn decoration(color: Rgba) -> Self {
        Self {
            color,
            reply: fields::pass(),
            controls: Vec::new(),
        }
    }

    /// Transparent and unclaimed everywhere.
    pub fn clear() -> Self {
        Self::decoration(Rgba::clear())
    }

    /// A shield, including a completely transparent one.
    pub fn shield(color: Rgba) -> Self {
        Self {
            color,
            reply: fields::block(),
            controls: Vec::new(),
        }
    }

    /// Offer this choice everywhere. A parent cell or clip supplies the extent.
    pub fn choice(id: Id, face: Rgba) -> Self {
        Self {
            color: face,
            reply: fields::choose(id.scalar()),
            controls: vec![Control {
                id,
                shortcuts: Vec::new(),
                drag: None,
            }],
        }
    }

    /// A button centered on its own origin.
    pub fn button(id: Id, size: Size, face: Rgba) -> Self {
        Self::choice(id, face).clip(size)
    }

    /// A horizontal slider. The same local field paints the fill and
    /// supplies the requested value, including under nonlinear placement.
    pub fn slider(id: Id, size: Size, current: impl Into<Kernel>, fill: Rgba, track: Rgba) -> Self {
        let reply = fields::slider(id.scalar());
        let color = progress(reply.project(Reply::VALUE), current, fill, track);
        let control = Control {
            id,
            shortcuts: Vec::new(),
            drag: Some(reply.clone()),
        };
        Self {
            color,
            reply,
            controls: vec![control],
        }
        .at([Kernel::x().mul(&(2. / size.width()).into()), Kernel::y()])
        .clip(size)
    }

    /// Add a keyboard alias to a single button. Repeated bindings are errors.
    pub fn shortcut(mut self, key: char) -> Self {
        let [control] = self.controls.as_mut_slice() else {
            panic!("a shortcut needs exactly one control");
        };
        assert!(
            control.drag.is_none(),
            "a slider needs a value, use directional keys"
        );
        assert!(
            !control.shortcuts.contains(&key),
            "duplicate shortcut {key}"
        );
        control.shortcuts.push(key);
        self
    }

    /// Only the picture is needed for packed rendering.
    #[must_use]
    pub fn color(&self) -> &Rgba {
        &self.color
    }

    /// The spatial answer before compilation. Project or tabulate as usual.
    #[must_use]
    pub fn reply(&self) -> &RecordKernel<Reply> {
        &self.reply
    }

    /// Pull the entire material back through a coordinate map.
    pub fn at(&self, [x,y]: [impl Into<Kernel>; 2]) -> Self {
        let (x, y) = (x.into(), y.into());
        let mut controls = self.controls.clone();
        for control in &mut controls {
            if let Some(drag) = &mut control.drag {
                *drag = drag.at([&x, &y]);
            }
        }
        Self {
            color: self.color.at(&x, &y),
            reply: self.reply.at([&x, &y]),
            controls,
        }
    }

    /// Put the local origin at a point in the parent.
    pub fn center(&self, x: f32, y: f32) -> Self {
        assert!(x.is_finite() && y.is_finite(), "invalid control center");
        self.at([Kernel::x().sub(&x.into()), Kernel::y().sub(&y.into())])
    }

    /// Choose one whole surface per point. The arms contribute independent
    /// controls to the focus order. Use `modal` to replace a focus scope.
    pub fn select(&self, mask: &Kernel, other: &Self) -> Self {
        Self {
            color: self.color.select(mask, &other.color),
            reply: RecordKernel::select_record(mask, &self.reply, &other.reply),
            controls: self.combined(other),
        }
    }

    fn claims(&self) -> Kernel {
        self.reply
            .project(Reply::TAG)
            .gt(&Kernel::constant(fields::PASS))
    }

    /// Preserve the painted surface and block its controls. Transparent
    /// margins still pass through wherever the original surface did.
    /// Disabled controls leave the focus order and lose their shortcuts.
    pub fn disabled(mut self) -> Self {
        self.reply = RecordKernel::select_record(&self.claims(), &fields::block(), &fields::pass());
        self.controls.clear();
        self
    }

    /// Composite premultiplied ink. The first answer other than Pass wins.
    pub fn over(&self, background: &Self) -> Self {
        Self {
            color: self.color.over(&background.color),
            reply: RecordKernel::select_record(&self.claims(), &self.reply, &background.reply),
            controls: self.combined(background),
        }
    }

    /// Keep the original background behind the scrim. Only the foreground
    /// controls participate in focus, shortcuts and hit testing.
    pub fn modal(&self, scrim: Rgba, background: &Self) -> Self {
        self.over(&Self::shield(scrim.over(&background.color)))
    }

    /// Draw a coverage field without changing focus, capture or pointer answers.
    /// Apply `clip` afterwards to crop the new ink too.
    pub fn ink(mut self, coverage: impl Into<Kernel>, color: Rgba) -> Self {
        self.color = color.mix(coverage, &self.color);
        self
    }

    fn combined(&self, other: &Self) -> Vec<Control> {
        let mut controls = self.controls.clone();
        for next in &other.controls {
            assert!(
                !self.controls.iter().any(|c| c.id == next.id),
                "duplicate control {:?}",
                next.id
            );
            for key in &next.shortcuts {
                assert!(
                    !self.controls.iter().any(|c| c.shortcuts.contains(key)),
                    "duplicate shortcut {key}"
                );
            }
            controls.push(next.clone());
        }
        controls
    }
}

kernel! {
    /// A whole-color choice. The caller supplies the normalized value field.
    pub fn progress(u: f32, current: f32, fill: Rgba, track: Rgba) -> Rgba {
        (u <= current).select(fill, track)
    }
}
