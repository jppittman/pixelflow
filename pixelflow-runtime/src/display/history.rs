//! Temporal reuse at the boundary between simulation and drawing.
use super::messages::FrameTarget;

/// The last scene submitted for one window. A matching key means that all
/// visible inputs (including any external tables) are unchanged. Drawable
/// replacement, layout and scale are tracked here, outside the application key.
///
/// Inline transducers call [`Self::changed`] after advancing simulation.
/// Producers with fallible delivery use [`Self::matches`] and record the key
/// with [`Self::submitted`] only once delivery succeeds.
pub struct FrameHistory<K> {
    last: Option<(FrameTarget, K)>,
}

impl<K> Default for FrameHistory<K> {
    fn default() -> Self {
        Self { last: None }
    }
}

impl<K: PartialEq> FrameHistory<K> {
    /// Does the current drawable already have this submission?
    #[must_use]
    pub fn matches(&self, target: FrameTarget, key: &K) -> bool {
        self.last
            .as_ref()
            .is_some_and(|(previous, value)| *previous == target && value == key)
    }

    /// Record a successful delivery.
    pub fn submitted(&mut self, target: FrameTarget, key: K) {
        self.last = Some((target, key));
    }

    /// Commit an inline submission unless the previous one is reusable.
    #[must_use]
    pub fn changed(&mut self, target: FrameTarget, key: K) -> bool {
        if self.matches(target, &key) {
            return false;
        }
        self.submitted(target, key);
        true
    }

    /// Force a redraw after an input outside the key changes.
    pub fn invalidate(&mut self) {
        self.last = None;
    }
}

#[test]
fn reuse_requires_both_content_and_drawable_identity() {
    use super::messages::{Generation, Surface, WindowId};
    let mut t = FrameTarget {
        generation: Generation::NONE.next(),
        surface: Surface {
            id: WindowId::PRIMARY,
            width_px: 480,
            height_px: 270,
            frame_width: 960,
            frame_height: 540,
            scale: 2.,
        },
    };
    let mut h = FrameHistory::default();
    assert!(h.changed(t, 1));
    assert!(!h.changed(t, 1));
    assert!(!h.matches(t, &2));
    assert!(h.changed(t, 2));
    t.generation = t.generation.next();
    assert!(h.changed(t, 2));
    t.surface.scale = 1.;
    assert!(h.changed(t, 2));
    t.surface.frame_width = 480;
    assert!(h.changed(t, 2));
    h.invalidate();
    assert!(h.changed(t, 2));
}
