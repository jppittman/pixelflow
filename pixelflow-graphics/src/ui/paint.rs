//! Reusable materials. A skin may be procedural, a baked image, or a choice.
use super::{Id, Size, State, Surface};
use crate::{
    colors::Rgba,
    fonts::{self, Font},
};
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Lattice, Uniform};

/// Bind one button's visual state without rebuilding the menu.
/// Use `uniform` when compiling the scene and `value` for each frame.
#[derive(Clone, Copy, Debug)]
pub struct Button {
    id: Id,
    feedback: Uniform,
}

impl Button {
    /// Allocate one feedback uniform for this control.
    #[must_use]
    pub fn new(id: Id) -> Self {
        Self {
            id,
            feedback: Uniform::new(REST),
        }
    }

    /// Handle in the color program.
    #[must_use]
    pub fn uniform(self) -> Uniform {
        self.feedback
    }

    /// Snapshot of the feedback signal. A press takes precedence over focus.
    #[must_use]
    pub fn value(self, state: &State) -> f32 {
        if state.pressed(self.id) {
            return HELD;
        }
        if state.hovered(self.id) || state.focus() == Some(self.id) {
            return LIT;
        }
        REST
    }
}

/// A palette of materials for common menu states.
#[derive(Clone)]
pub struct Style {
    /// Resting button face.
    pub face: Rgba,
    /// Pointer hover or keyboard focus.
    pub focus: Rgba,
    /// Depressed button face.
    pub pressed: Rgba,
    /// Label and icon material.
    pub text: Rgba,
    /// Completed part of a meter or slider.
    pub accent: Rgba,
    /// Unfilled part of a meter or slider.
    pub track: Rgba,
}

impl Default for Style {
    fn default() -> Self {
        Self {
            face: Rgba::rgb(0x24354e),
            focus: Rgba::rgb(0x385a78),
            pressed: Rgba::rgb(0x152539),
            text: Rgba::rgb(0xf1f6fa),
            accent: Rgba::rgb(0x71e6c3),
            track: Rgba::rgb(0x344967),
        }
    }
}

impl Style {
    /// Supply a centered coverage kernel for the caption, icon or both.
    /// Bind `button.uniform()` to `button.value(state)` in the color program.
    pub fn button(&self, button: Button, size: Size, caption: &Kernel) -> Surface {
        let face = feedback(
            button.uniform().kernel(),
            self.face.clone(),
            self.focus.clone(),
            self.pressed.clone(),
        );
        Surface::button(button.id, size, self.text.mix(caption, &face))
    }

    /// A slider using the palette's fill and track.
    pub fn slider(&self, id: Id, size: Size, current: impl Into<Kernel>) -> Surface {
        Surface::slider(id, size, current, self.accent.clone(), self.track.clone())
    }
}

/// Tabulate one centered text run at the requested texels per logical unit.
/// Reuse the resulting coverage like any other kernel.
///
/// # Panics
/// Requires a supported glyph and advance for each character and positive
/// finite metrics. Empty labels have zero coverage.
#[must_use]
pub fn label(font: &Font<'_>, caption: &str, height: f32, density: f32) -> Kernel {
    let size = height * density;
    assert!(
        height > 0. && density > 0. && size.is_finite() && size > 0.,
        "invalid text metrics"
    );
    if caption.is_empty() {
        return Kernel::constant(0.);
    }
    let advance: f32 = caption
        .chars()
        .map(|ch| {
            let id = font
                .cmap_lookup(ch)
                .filter(|&id| id != 0)
                .unwrap_or_else(|| panic!("missing menu glyph {ch:?}"));
            font.advance_scaled_by_id(id, size)
                .unwrap_or_else(|| panic!("missing glyph advance for {ch:?}"))
        })
        .sum();
    // Pad the table so a clamped lookup outside the text stays transparent.
    let pad = size.ceil();
    let width = (advance + pad * 2.).ceil() as usize;
    let rows = (size + pad * 2.).ceil() as usize;
    let place = |axis: Kernel, offset: f32| axis.sub(&offset.into());
    let run = fonts::text(font, caption, size)
        .kernel()
        .at(place(Kernel::x(), pad), place(Kernel::y(), pad));
    let table = Lattice::frame(width, rows).bake_pixels(&run);
    let center = |axis: Kernel, span: f32| {
        axis.mul(&density.into())
            .add(&(pad + span * 0.5 - 0.5).into())
    };
    table
        .bilinear()
        .kernel()
        .at(center(Kernel::x(), advance), center(Kernel::y(), size))
}

kernel! {
    pub const REST: f32 = 0.;
    pub const LIT: f32 = 1.;
    pub const HELD: f32 = 2.;
    pub fn feedback(state: f32, normal: Rgba, focus: Rgba, pressed: Rgba) -> Rgba {
        let up = (state == LIT).select(focus, normal);
        (state == HELD).select(pressed, up)
    }

    pub fn nearest(last: f32, inverse: f32) -> f32 {
        (X * inverse + last * 0.5).round().clamp(0.,last)
    }

    pub fn diamond() -> f32 { X.abs() + Y.abs() }
    pub fn pips(last: f32, spacing: f32, inverse: f32, radius: f32) -> f32 {
        let i = nearest(last, inverse);
        let u = X - (i - last * 0.5) * spacing;
        (0.5 + radius - diamond().at(u, Y)).clamp(0.,1.)
    }

    pub fn progress_color(last: f32, inverse: f32, completed: f32, full: Rgba, empty: Rgba) -> Rgba {
        let i = nearest(last, inverse);
        (i < completed).select(full,empty)
    }
}

/// A centered strip of diamond indicators. `completed` counts filled
/// diamonds, from zero to `count`. The whole strip passes input through.
pub fn meter(
    count: u16,
    spacing: f32,
    radius: f32,
    completed: impl Into<Kernel>,
    style: &Style,
) -> Surface {
    assert!(
        count > 0 && radius > 0. && spacing.is_finite() && spacing >= 2. * radius + 1.,
        "invalid meter dimensions"
    );
    let last = f32::from(count - 1);
    let color = progress_color(
        last,
        spacing.recip(),
        completed,
        style.accent.clone(),
        style.track.clone(),
    );
    let coverage = pips(last, spacing, spacing.recip(), radius);
    Surface::decoration(color.mix(coverage, &Rgba::clear()))
}
