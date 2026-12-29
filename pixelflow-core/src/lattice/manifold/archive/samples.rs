//! Pixel-centered scalar fields with runtime table arguments. Code and
//! shape are closed. The application supplies its own argument identities.
use super::{Archive, Loader};
use crate::{Kernel, Lattice, Manifold, lattice::backend::sample_centers, raster};

impl Archive {
    /// Seal the full raster and its parallel claims for every field.
    /// A caller may rebind buffers with the same layout at link time.
    pub fn samples(&mut self, grid: &Lattice, fields: &[Kernel]) {
        let regions = raster::sample_regions(grid.extent);
        for field in fields {
            let kernel = sample_centers(field);
            self.compile_blocks(&kernel, grid.extent, regions.iter().copied());
        }
    }
}

impl Loader<'_> {
    /// Link the fields recorded by [Archive::samples] to the current bindings.
    ///
    /// # Panics
    /// Rejects a different expression, input layout or raster shape.
    #[must_use]
    pub fn samples<const N: usize>(
        mut self,
        grid: &Lattice,
        fields: &[Kernel; N],
    ) -> [Manifold; N] {
        let regions = raster::sample_regions(grid.extent);
        let programs = fields
            .each_ref()
            .map(|field| self.blocks(&sample_centers(field), grid.extent, regions.iter().copied()));
        self.finish();
        programs
    }
}
