use super::*;
use pixelflow_graphics::render::packed::PackedManifold;
use pixelflow_graphics::render::scene::{Scene, compile_platform_packed};

struct CpuBinder {
    program: PackedManifold,
    params: [Uniform; PARAMETERS],
}

impl Binder for CpuBinder {
    fn bind(&mut self, values: [f32; PARAMETERS]) -> Scene {
        let mut block = self.program.block();
        for (u, v) in self.params.into_iter().zip(values) {
            block.set(u, v).expect("foldlight uniform");
        }
        Scene::Packed(self.program.frame_with(&block))
    }
}

pub(super) fn compile(extent: [u32; 2]) -> Shader<impl Binder> {
    let (color, params) = field(extent);
    Shader {
        program: CpuBinder {
            program: compile_platform_packed(&color, extent),
            params,
        },
        extent,
    }
}
