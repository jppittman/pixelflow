//! WebGPU fragment entry point. A fragment supplies its own sample origin.
use crate::shader::{Dialect, Sort, sample};
use pixelflow_ir::{ExprArena, ExprId};
const HEADER: &str = r#"
@group(0) @binding(0) var<storage,read> args: array<f32>;
@group(0) @binding(1) var<storage,read> tables: array<f32>;

@vertex fn triangle(@builtin(vertex_index) index:u32)->@builtin(position) vec4f {
    let p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));
    return vec4f(p[index],0,1);
}
@fragment fn pixels(@builtin(position) xy:vec4f)->@location(0) vec4f {
"#;

struct Wgsl<'a>(&'a [(u32, u32)]);

impl Dialect for Wgsl<'_> {
    const LET: &str = "let ";
    const VAR: &str = "var ";
    const LOOP: &str = "loop {";
    const ROUND: &str = "round";
    const RSQRT: &str = "inverseSqrt";
    const TO_BITS: &str = "bitcast<u32>";
    const TO_REAL: &str = "bitcast<f32>";
    fn trunc(value: String) -> String {
        format!("u32(i32({value}))")
    }
    fn int_to_float(bits: String) -> String {
        format!("f32(bitcast<i32>({bits}))")
    }
    fn declare(line: usize, sort: Sort) -> String {
        let ty = match sort {
            Sort::Real => "f32",
            Sort::Mask => "bool",
            Sort::Word => "u32",
        };
        format!("var v{line}:{ty};")
    }
    fn select(no: String, yes: String, cond: String) -> String {
        format!("select({no},{yes},{cond})")
    }
    fn uniform(&self, slot: usize) -> String {
        format!("args[{slot}u]")
    }
    fn gather(&self, slot: usize, index: String) -> String {
        let (start, len) = self.0[slot];
        format!("tables[{start}u + min(u32({index}),{}u)]", len - 1)
    }
}

#[allow(dead_code)]
pub(super) fn pixels(
    arena: &ExprArena,
    root: ExprId,
    tables: &[(u32, u32)],
) -> Result<String, Box<dyn std::error::Error>> {
    let shader = sample(arena, root, Wgsl(tables), Sort::Word)?;
    Ok(format!(
        "{HEADER}{}\nreturn unpack4x8unorm({});\n}}",
        shader.body, shader.value
    ))
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) enum ComputeKind {
    RealIndices,
    WordPixels,
}

#[allow(dead_code)]
pub(super) fn compute(
    arena: &ExprArena,
    root: ExprId,
    extent: [u32; 2],
    tables: &[(u32, u32)],
    kind: ComputeKind,
) -> Result<String, Box<dyn std::error::Error>> {
    let [w, h] = extent;
    let total = u64::from(w)
        .checked_mul(u64::from(h))
        .filter(|&n| n > 0 && n <= u64::from(u32::MAX))
        .ok_or("invalid WebGPU compute lattice extent")?;
    let (sort, ty, offset) = match kind {
        ComputeKind::RealIndices => (Sort::Real, "f32", "0.0"),
        ComputeKind::WordPixels => (Sort::Word, "u32", "0.5"),
    };
    let shader = sample(arena, root, Wgsl(tables), sort)?;
    Ok(format!(
        "@group(0) @binding(0) var<storage,read_write> out: array<{ty}>;\n\
         @group(0) @binding(1) var<storage,read> args: array<f32>;\n\
         @group(0) @binding(2) var<storage,read> tables: array<f32>;\n\
         @compute @workgroup_size(64) fn collapse(@builtin(global_invocation_id) gid: vec3u) {{\n\
         let idx = gid.x;\n\
         if (idx >= {total}u) {{ return; }}\n\
         let xy = vec2f(f32(idx % {w}u) + {offset}, f32(idx / {w}u) + {offset});\n\
         {}\n\
         out[idx] = {};\n\
         }}",
        shader.body, shader.value
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::{
        OpKind,
        arena::{BufferDecl, BufferIdentity},
    };

    #[test]
    fn compute_real_uses_index_coordinates_and_f32_output() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let slot = a.declare_uniform(pixelflow_ir::Uniform::new(1.5).decl());
        let u = a.push_uniform(slot);
        let sum = a.push_binary(OpKind::Add, x, y);
        let root = a.push_binary(OpKind::Add, sum, u);
        let wgsl = compute(&a, root, [8, 4], &[], ComputeKind::RealIndices).unwrap();
        assert!(
            wgsl.contains("var<storage,read_write> out: array<f32>;"),
            "{wgsl}"
        );
        assert!(
            wgsl.contains("@compute @workgroup_size(64) fn collapse"),
            "{wgsl}"
        );
        assert!(wgsl.contains("if (idx >= 32u) { return; }"), "{wgsl}");
        assert!(wgsl.contains("f32(idx % 8u) + 0.0"), "{wgsl}");
        assert!(wgsl.contains("args[0u]"), "{wgsl}");
    }

    #[test]
    fn compute_word_uses_pixel_centers_tables_and_u32_output() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let table = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 4,
            height: 2,
        });
        let gathered = a.push_gather(table, x, y);
        let root = a.push_unary(OpKind::TruncToInt, gathered);
        let wgsl = compute(&a, root, [5, 3], &[(0, 8)], ComputeKind::WordPixels).unwrap();
        assert!(
            wgsl.contains("var<storage,read_write> out: array<u32>;"),
            "{wgsl}"
        );
        assert!(wgsl.contains("if (idx >= 15u) { return; }"), "{wgsl}");
        assert!(wgsl.contains("f32(idx % 5u) + 0.5"), "{wgsl}");
        assert!(wgsl.contains("tables[0u + min(u32("), "{wgsl}");
    }
}
