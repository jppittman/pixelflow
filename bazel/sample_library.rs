//! A family of linked scalar passes.
use pixelflow_core::{
    DiscreteManifold, DiscreteParam, Manifold, Uniform, lattice::manifold::archive::Loader,
};

/// A position in the sealed family of sample passes.
pub struct Variant(usize);

/// Select a program without preparing its siblings.
pub fn variant(index: usize) -> Variant {
    Variant(index)
}

/// Bind the single program in a sample library.
///
/// # Errors
/// Reports missing entries or incompatible target images.
pub fn link(
    params: &[Uniform],
    inputs: &[DiscreteParam],
    asset: impl Fn(&[u8]) -> DiscreteManifold,
) -> Result<[Manifold; PASSES], String> {
    variant(0).link(params, inputs, asset)
}

impl Variant {
    /// Bind the declared parameters and tables without reconstructing a field.
    ///
    /// # Errors
    /// Reports missing entries or incompatible target images.
    ///
    /// # Panics
    /// Rejects a declaration that disagrees with the sealed layout.
    pub fn link(
        self,
        params: &[Uniform],
        inputs: &[DiscreteParam],
        asset: impl Fn(&[u8]) -> DiscreteManifold,
    ) -> Result<[Manifold; PASSES], String> {
        let &start = OFFSETS.get(self.0).ok_or("unknown sample variant")?;
        let &end = OFFSETS.get(self.0 + 1).ok_or("unknown sample variant")?;
        static IMAGE: std::sync::OnceLock<Result<Image, String>> = std::sync::OnceLock::new();
        // SAFETY: the directory and the image are generated together.
        let image = IMAGE
            .get_or_init(|| unsafe { link_image() }.map_err(|e| e.to_string()))
            .as_ref()
            .map_err(Clone::clone)?;
        let resolve = |i, n| image.resolve(i, n);
        let layout = &include_bytes!("scene.bin")[start..end];
        // SAFETY: the build sealed this layout and its ordered calls together.
        let loader = unsafe { Loader::new(layout, &[], &resolve) };
        Ok(loader.with_inputs(inputs).samples(params, &asset))
    }
}
