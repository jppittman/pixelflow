//! Packed frames and prelinked programs presented by the browser driver.
pub use super::contract::*;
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

/// A frame carries a packed program or bindings for the installed image.
#[derive(Clone)]
pub enum Scene {
    Linked {
        backend: Backend,
        args: std::sync::Arc<[f32]>,
    },
    Packed(super::packed::PackedFrame),
}
impl core::fmt::Debug for Scene {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Packed(_) => f.write_str("Packed"),
            Self::Linked { backend, args } => {
                f.debug_tuple("Linked").field(backend).field(args).finish()
            }
        }
    }
}
impl From<super::packed::PackedFrame> for Scene {
    fn from(frame: super::packed::PackedFrame) -> Self {
        Self::Packed(frame)
    }
}
impl Scene {
    /// Select a compatible presentation backend for this frame.
    pub fn select(&mut self, requested: Backend) {
        match self {
            Self::Linked { backend, .. } => *backend = requested,
            Self::Packed(_) => assert_eq!(requested, Backend::Simd, "packed frames require SIMD"),
        }
    }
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
        Scene::Linked {
            args: self.blocks[0].clone(),
            backend: Backend::Simd,
        }
    }
}
