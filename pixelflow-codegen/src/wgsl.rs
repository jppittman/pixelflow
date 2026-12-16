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
