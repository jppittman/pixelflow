//! The arguments of a compiled entry, the same for every target.

/// What one call of a compiled entry reads besides the row it writes.
#[derive(Clone, Copy)]
pub struct CallContext {
    /// One base pointer per buffer slot, in slot order.
    pub tables: *const *const f32,
    /// The uniform block, in offset order.
    pub uniforms: *const f32,
    /// The region's first sample: X, then Y.
    pub origin: *const f32,
}
