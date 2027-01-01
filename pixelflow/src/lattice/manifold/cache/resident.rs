#![cfg_attr(not(test), expect(dead_code, reason = "used by unit tests"))]
//! The same closed expression can fill different input slots in successive
//! schedules. Keep the slot local. Share only a matching physical plane.
//! Weak references let the last owner reclaim it without a global flush.
use super::{Arc, Kernel, LatticeShape, Plane, Reuse, Source, jit_cache, std};
use crate::search::egraph::decision::SearchModel;
use alloc::{collections::VecDeque, sync::Weak, vec::Vec};

/// Bound the index even when clients keep many independent scenes alive.
const MAX_ENTRIES: usize = 2048;
struct Entry {
    digest: u64,
    source: Source,
    plane: Weak<Plane>,
}

std::thread_local! {
    // Only compilation touches the index. Render workers share the Arc.
    static RECENT:core::cell::RefCell<VecDeque<Entry>>=const{core::cell::RefCell::new(VecDeque::new())};
}

// The digest locates candidates. Full key equality also preserves slot
// aliasing and the placement of names. Equal code never proves equal data.
fn matches(prior: &Kernel, next: &Kernel, grid: [u32; 2], model: &SearchModel) -> bool {
    let a = prior.link_signature();
    let b = next.link_signature();
    if a.expanded.key != b.expanded.key
        || a.composition != b.composition
        || !a
            .expanded
            .uniforms
            .iter()
            .map(|u| u.default.map(f32::to_bits))
            .eq(b
                .expanded
                .uniforms
                .iter()
                .map(|u| u.default.map(f32::to_bits)))
        || a.expanded.buffers.len() != b.expanded.buffers.len()
    {
        return false;
    }
    let mut compare = Vec::new();
    let mut bytes = 0_u128;
    for (u, v) in a.expanded.buffers.iter().zip(&b.expanded.buffers) {
        let Some((_, old)) = prior.buffer_data().find(|(id, _)| *id == u.id) else {
            return false;
        };
        let Some((_, new)) = next.buffer_data().find(|(id, _)| *id == v.id) else {
            return false;
        };
        if !Arc::ptr_eq(old, new) {
            if old.len() != new.len() {
                return false;
            }
            compare.push((old, new));
            bytes += core::mem::size_of_val(new.as_ref()) as u128;
        }
    }
    let stores = u128::from(grid[0]) * u128::from(grid[1]);
    let local = model.focused("resident", next.term());
    let model = local.as_ref();
    if !model.prefers_reuse(stores, bytes, || {
        crate::search::runtime::tiles::tabulation_cost_with_search(next, grid, model)
    }) {
        return false;
    }
    compare.into_iter().all(|(old, new)| {
        old.iter()
            .zip(new.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
    })
}

// Bound the work of rejecting an unrelated capture with the same
// program shape. Equality below still examines every differing allocation.
fn bucket(body: &Kernel, grid: [u32; 2]) -> u64 {
    use core::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    jit_cache::key_digest(body, LatticeShape::new(grid)).hash(&mut h);
    let sig = &body.link_signature().expanded;
    for u in &sig.uniforms {
        u.default.map(f32::to_bits).hash(&mut h);
    }
    const SAMPLES: usize = 16;
    for d in &sig.buffers {
        if let Some((_, data)) = body.buffer_data().find(|(id, _)| *id == d.id) {
            let n = data.len();
            n.hash(&mut h);
            for sample in data.iter().step_by(n.div_ceil(SAMPLES).max(1)) {
                sample.to_bits().hash(&mut h);
            }
        }
    }
    h.finish()
}

pub(super) fn obtain(
    body: &Kernel,
    grid: [u32; 2],
    source: Source,
    reuse: Reuse<'_>,
    images: &jit_cache::FrameImages<'_>,
) -> Arc<Plane> {
    let (model, schedule) = match reuse {
        Reuse::Platform(model) => (model, None),
        Reuse::Scheduled(owner) => (owner.as_ref(), Some(owner)),
    };
    let create = || {
        Arc::new(Plane::compile(
            super::Producer { body, grid, source },
            schedule,
            images,
        ))
    };
    if body.root().names_a_kernel() || body.root().free_index().is_some() {
        return create();
    }
    let digest = bucket(body, grid);
    let hit = RECENT.with_borrow_mut(|recent| {
        for idx in (0..recent.len()).rev() {
            let entry = &recent[idx];
            if entry.digest != digest || entry.source != source {
                continue;
            }
            let Some(plane) = entry.plane.upgrade() else {
                recent.remove(idx).expect("dead entry is in the index");
                continue;
            };
            if plane.source.state.codes.same_policy(schedule)
                && plane.extent == grid
                // Page offsets can agree at build time and diverge later.
                // A scheduled exact plane must retain its own argument identities.
                && {
                    let prior = plane
                        .body
                        .as_ref()
                        .unwrap_or_else(|| plane.source.state.codes.source.kernel());
                    (source != Source::Rows
                        || schedule.is_none()
                        || prior.link_signature().expanded.uniforms
                            == body.link_signature().expanded.uniforms)
                        && matches(prior, body, grid, model)
                }
            {
                let found = recent.remove(idx).expect("matched entry is in the index");
                recent.push_back(found);
                return Some(plane);
            }
        }
        None
    });
    if let Some(plane) = hit {
        return plane;
    }
    let plane = create();
    RECENT.with_borrow_mut(|recent| {
        if recent.len() == MAX_ENTRIES {
            recent.retain(|e| e.plane.strong_count() != 0);
            if recent.len() == MAX_ENTRIES {
                recent.pop_front().expect("full index");
            }
        }
        recent.push_back(Entry {
            digest,
            source,
            plane: Arc::downgrade(&plane),
        });
    });
    plane
}
