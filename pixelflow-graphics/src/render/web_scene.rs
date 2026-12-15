//! A linked browser pixel program applied to its arguments.
pub use super::contract::SceneProgram;
use super::{Frame, Pixel};
use core::ops::DerefMut;
/// Storage that can surrender exclusive ownership of a frame during a render.
pub trait RenderTarget<P: Pixel>: DerefMut<Target = [P]> + Sized {
    /// Return the same frame with the completed scene.
    fn render_scene(frame: Frame<P, Self>, scene: &Scene, threads: usize) -> Frame<P, Self>;
}

/// Browser destination for this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Simd,
    WebGpu,
}

/// A single program is linked into the browser host at startup.
#[derive(Debug, Clone)]
pub struct Scene {
    pub backend: Backend,
    pub args: std::sync::Arc<[f32]>,
}

/// A linked program's canonical arguments. Keep the previous block available
/// for re-presentation when a browser changes renderer while the app is idle.
pub struct LinkedProgram<const N: usize> {
    slots: [usize; N],
    blocks: [std::sync::Arc<[f32]>; 2],
}
impl<const N: usize> LinkedProgram<N> {
    /// Construct from the slot map and constants emitted by the host compiler.
    #[must_use]
    pub fn new(slots: [usize; N], defaults: &[f32]) -> Self {
        Self {
            slots,
            blocks: std::array::from_fn(|_| defaults.into()),
        }
    }
}
impl<const N: usize> SceneProgram<N> for LinkedProgram<N> {
    fn bind(&mut self, values: [f32; N]) -> Scene {
        self.blocks.swap(0, 1);
        let args = std::sync::Arc::make_mut(&mut self.blocks[0]);
        for (slot, value) in self.slots.into_iter().zip(values) {
            args[slot] = value;
        }
        Scene {
            args: self.blocks[0].clone(),
            backend: Backend::Simd,
        }
    }
}
