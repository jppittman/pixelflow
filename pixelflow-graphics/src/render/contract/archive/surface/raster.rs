use super::super::{Bindings, Projection};
use pixelflow_core::{DiscreteArgument, Manifold};

#[derive(Clone, Default)]
pub(crate) struct Image;

#[derive(Default)]
pub(in crate::render::contract) struct Queue;

#[derive(Clone)]
pub(crate) struct Submission(Manifold);

impl From<Manifold> for Submission {
    fn from(frame: Manifold) -> Self {
        Self(frame)
    }
}

impl AsRef<Manifold> for Submission {
    fn as_ref(&self) -> &Manifold {
        &self.0
    }
}

impl super::super::Program {
    pub(in crate::render::contract) fn bind(
        &mut self,
        _: &Image,
        bindings: Bindings<'_>,
        inputs: &[DiscreteArgument],
    ) -> Submission {
        let Self {
            raster,
            queue: Queue,
        } = self;
        raster.bind(bindings, inputs).into()
    }
}

pub(in super::super) fn prepare(
    _: &Projection,
    _: &mut super::super::Archive,
) -> std::io::Result<(String, Vec<u8>)> {
    Ok(Default::default())
}
