use super::super::{CpuField, Geometry};

#[derive(Clone, Default)]
pub(crate) struct Image;
#[derive(Clone, Default)]
pub(crate) struct Submission;

impl Image {
    pub(crate) fn bind(
        &self,
        _: [u32; 2],
        _: &[f32],
        _: &[pixelflow_core::DiscreteArgument],
    ) -> Submission {
        Submission
    }
}

pub(crate) fn prepare<const N: usize>(
    _: &CpuField<'_, N>,
    _: Geometry,
    _: &mut super::super::Archive,
) -> std::io::Result<(String, Vec<u8>)> {
    Ok(Default::default())
}
