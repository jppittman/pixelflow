use super::super::{CpuField, Geometry};

#[derive(Clone, Default)]
pub(crate) struct Image;
#[derive(Clone, Default)]
pub(crate) struct Submission;

impl Image {
    pub(crate) fn bind(&self, _: [u32; 2], _: &[f32]) -> Submission {
        Submission
    }
}

pub(crate) fn prepare<const N: usize>(
    _: &CpuField<'_, N>,
    _: Geometry,
    _: &mut super::super::Archive,
    _: &mut impl std::io::Write,
) -> std::io::Result<String> {
    Ok(String::new())
}
