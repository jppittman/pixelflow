use super::*;
pub(super) fn compile(extent: [u32; 2]) -> Shader<impl SceneProgram<PARAMETERS>> {
    Shader::new(Lattice::new(extent).on(pixelflow_core::Metal))
}
