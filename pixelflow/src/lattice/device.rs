//! A queued frame owns its arguments, never a second copy of its device pipeline.
extern crate std;
use super::exports::{PlatformGpu, PlatformSurface, UniformBlock};
use alloc::{boxed::Box, sync::Arc};
use std::sync::Mutex;

/// The platform's compiled packed-word field.
pub type DeviceManifold = crate::Manifold<PlatformGpu>;

/// A draw borrows the resident program exclusively for the duration of submission.
/// Producers can bind later snapshots while a draw is in flight.
#[derive(Clone)]
pub struct DeviceFrame {
    program: Arc<Mutex<DeviceManifold>>,
    uniforms: UniformBlock,
    inputs: Arc<[crate::DiscreteArgument]>,
    extent: [u32; 2],
}

impl From<DeviceManifold> for DeviceFrame {
    fn from(program: DeviceManifold) -> Self {
        Self {
            extent: program.extent(),
            uniforms: program.block(),
            inputs: Arc::from([]),
            program: Arc::new(Mutex::new(program)),
        }
    }
}

impl DeviceFrame {
    /// Bind the actual frame loan's dimensions before submission.
    pub fn set_extent(&mut self, extent: [u32; 2]) {
        self.extent = extent;
    }

    /// Scheduled destination dimensions.
    pub fn extent(&self) -> [u32; 2] {
        self.extent
    }

    /// A writable copy of the frame's arguments.
    pub fn block(&self) -> UniformBlock {
        UniformBlock {
            values: self.uniforms.values.detached(),
            link: Arc::clone(&self.uniforms.link),
        }
    }

    /// Snapshot a complete argument block without touching the device.
    #[must_use]
    pub fn with_uniforms(&self, uniforms: &UniformBlock) -> Self {
        assert!(
            Arc::ptr_eq(&self.uniforms.link, &uniforms.link),
            "uniforms for a different device program"
        );
        uniforms.values().expect("incomplete device argument block");
        Self {
            uniforms: uniforms.clone(),
            ..self.clone()
        }
    }

    /// Retain immutable discrete inputs until the renderer owns the device.
    #[must_use]
    pub fn with_inputs(&self, inputs: &[crate::DiscreteArgument]) -> Self {
        Self {
            inputs: Arc::from(inputs),
            ..self.clone()
        }
    }

    /// Dispatch this snapshot directly into the surface.
    pub fn render(&self, surface: &mut PlatformSurface) -> Result<(), Box<dyn core::error::Error>> {
        let mut program = self.program.lock().expect("device program poisoned");
        program.set_extent(self.extent)?;
        program.set_inputs(&self.inputs)?;
        program.set_uniforms(&self.uniforms);
        program.render(surface)
    }
}
