//! On hosts without a device no frame or surface can be constructed.
use super::exports::UniformBlock;

/// No GPU program can be supplied.
pub type DeviceManifold = DeviceFrame;

/// No device frames can be submitted.
#[derive(Clone)]
pub enum DeviceFrame {}

/// No device surface is available.
pub enum PlatformSurface {}

impl DeviceFrame {
    /// Bind the actual frame loan's dimensions before submission.
    pub fn set_extent(&mut self, _: [u32; 2]) {
        match *self {}
    }

    /// Scheduled destination dimensions.
    pub fn extent(&self) -> [u32; 2] {
        match *self {}
    }
    /// A writable copy of the frame's arguments.
    pub fn block(&self) -> UniformBlock {
        match *self {}
    }
    /// Snapshot the discrete inputs.
    pub fn with_inputs(&self, _: &[crate::DiscreteArgument]) -> Self {
        match *self {}
    }
    /// Snapshot a complete argument block.
    pub fn with_uniforms(&self, _: &UniformBlock) -> Self {
        match *self {}
    }
}
