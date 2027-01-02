//! Allocation happens at construction. Cells own half-open intervals.
use super::Surface;
use pixelflow_compiler::kernel;
use pixelflow_core::Kernel;

/// A positive, finite extent in the parent's logical units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Size([f32; 2]);

impl Size {
    /// Both dimensions must be finite and positive.
    #[must_use]
    pub fn new(width: f32, height: f32) -> Self {
        assert!(
            [width, height].iter().all(|v| v.is_finite() && *v > 0.),
            "invalid menu size"
        );
        Self([width, height])
    }
    /// Full horizontal span.
    #[must_use]
    pub fn width(self) -> f32 {
        self.0[0]
    }
    /// Full vertical span.
    #[must_use]
    pub fn height(self) -> f32 {
        self.0[1]
    }
}

kernel! {
    pub fn cut(w: f32, h: f32, inset: f32) -> f32 {
        let u=X.abs()-w;
        let v=Y.abs()-h;
        u.max(v).max((u+v+inset)*0.70710677)
    }

    pub fn window(w: f32, h: f32, child: Surface, outside: Surface) -> Surface {
        let horizontal = (X >= -w) & (X < w);
        let vertical = (Y >= -h) & (Y < h);
        (horizontal & vertical).select(child, outside)
    }
}

/// A centered rectangle with equal 45-degree corner cuts. Negative inside.
/// Use the same field for border insets, coverage and surface selection.
/// The cut is measured along an edge in local units.
#[must_use]
pub fn chamfer(size: Size, inset: f32) -> Kernel {
    let w = size.width() * 0.5;
    let h = size.height() * 0.5;
    assert!((0.0..=w.min(h)).contains(&inset), "invalid menu corner cut");
    cut(w, h, inset)
}

impl Surface {
    /// Clip paint and ordinary input at the same boundary. Captured sliders
    /// continue to receive their own local coordinates. Focus order is unchanged.
    pub fn clip(self, size: Size) -> Self {
        window(size.width() * 0.5, size.height() * 0.5, self, Self::clear())
    }

    /// Fit a centered logical rectangle inside a top-left-origin viewport.
    /// Letterboxing is transparent and passes input through.
    pub fn fit(self, logical: Size, viewport: Size) -> Self {
        let scale = (viewport.width() / logical.width()).min(viewport.height() / logical.height());
        let inverse = scale.recip();
        assert!(
            inverse.is_finite() && inverse > 0.,
            "invalid viewport scale"
        );
        let map = |p: Kernel, span: f32| p.sub(&(0.5 * span).into()).mul(&inverse.into());
        self.clip(logical).at([
            map(Kernel::x(), viewport.width()),
            map(Kernel::y(), viewport.height()),
        ])
    }
}

/// Adjacent horizontal cells centered on the origin. The right cell owns a seam.
pub fn row(cell: Size, children: impl IntoIterator<Item = Surface>) -> Surface {
    strip(cell, children, 0)
}

/// Adjacent vertical cells centered on the origin. The lower cell owns a seam.
pub fn column(cell: Size, children: impl IntoIterator<Item = Surface>) -> Surface {
    strip(cell, children, 1)
}

fn strip(cell: Size, children: impl IntoIterator<Item = Surface>, axis: usize) -> Surface {
    let children: Vec<_> = children.into_iter().collect();
    if children.is_empty() {
        return Surface::clear();
    }
    let mut extent = cell.0;
    extent[axis] *= children.len() as f32;
    let size = Size::new(extent[0], extent[1]);
    partition(&children, axis, cell.0[axis], -0.5 * extent[axis]).clip(size)
}

// A balanced selection bounds the depth of both the color and reply fields.
fn partition(children: &[Surface], axis: usize, step: f32, start: f32) -> Surface {
    if let [child] = children {
        let mut center = [0.; 2];
        center[axis] = start + step * 0.5;
        return child.center(center[0], center[1]);
    }
    assert!(!children.is_empty(), "empty strip partition");
    let (left, right) = children.split_at(children.len() / 2);
    let seam = start + left.len() as f32 * step;
    let mask = [Kernel::x(), Kernel::y()][axis].lt(&seam.into());
    partition(left, axis, step, start).select(&mask, &partition(right, axis, step, seam))
}
