//! Binding and presentation contract shared by native and browser targets.
use super::scene::Scene;

/// Rebind a compiled scene without changing its lattice.
pub trait SceneProgram<const N: usize> {
    /// Capture the input values for one queued frame.
    fn bind(&mut self, values: [f32; N]) -> Scene;
}
