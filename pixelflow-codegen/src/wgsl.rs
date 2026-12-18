//! WebGPU entries. Fragments supply pixel centers, compute invocations supply integer indices.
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

/// Fragments bind a single read-only image. Compute stages bind individual
/// planes so each output can be consumed in-place by subsequent dispatches.
trait Tables {
    fn address(&self, slot: usize) -> (String, u32);
}
struct Image<'a>(&'a [(u32, u32)]);
impl Tables for Image<'_> {
    fn address(&self, slot: usize) -> (String, u32) {
        let (start, len) = self.0[slot];
        (format!("tables[{start}u + "), len)
    }
}
struct Planes<'a>(&'a [(u32, u32)]);
impl Tables for Planes<'_> {
    fn address(&self, slot: usize) -> (String, u32) {
        (format!("plane{slot}["), self.0[slot].1)
    }
}
struct Wgsl<T>(T);
impl<T: Tables> Dialect for Wgsl<T> {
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
        let (address, len) = self.0.address(slot);
        format!("{address}min(u32({index}),{}u)]", len - 1)
    }
}

pub(super) fn pixels(
    arena: &ExprArena,
    root: ExprId,
    tables: &[(u32, u32)],
) -> Result<String, Box<dyn std::error::Error>> {
    let shader = sample(arena, root, Wgsl(Image(tables)), Sort::Word)?;
    Ok(format!(
        "{HEADER}{}\nreturn unpack4x8unorm({});\n}}",
        shader.body, shader.value
    ))
}

pub(super) fn compute(
    arena: &ExprArena,
    root: ExprId,
    tables: &[(u32, u32)],
    [width, height]: [u32; 2],
) -> Result<(String, [u32; 2]), Box<dyn std::error::Error>> {
    use std::fmt::Write;
    const LANES: u32 = 64;
    const MAX_GROUPS: u32 = 65535;
    let count = width
        .checked_mul(height)
        .filter(|&n| n > 0 && n <= u32::MAX / 4)
        .ok_or("WebGPU output must fit in a nonempty 32-bit byte range")?;
    let groups = count.div_ceil(LANES);
    let rows = groups.div_ceil(MAX_GROUPS);
    let cols = groups.div_ceil(rows);
    let shader = sample(arena, root, Wgsl(Planes(tables)), Sort::Real)?;
    let mut source = String::from(
        "@group(0) @binding(0) var<storage,read> args:array<f32>;\n\
         @group(0) @binding(1) var<storage,read_write> result:array<f32>;\n",
    );
    for slot in 0..tables.len() {
        writeln!(
            source,
            "@group(0) @binding({}) var<storage,read> plane{slot}:array<f32>;",
            slot + 2
        )?;
    }
    // Independently of the device grid shape, invocation j is exactly the
    // jth point of the row-major lattice. Padding performs no memory access.
    writeln!(
        source,
        r#"@compute @workgroup_size({LANES})
fn collapse(@builtin(global_invocation_id) id:vec3u) {{
    let j = id.x + id.y * {stride}u;
    if (j >= {count}u) {{ return; }}
    let xy = vec4f(f32(j % {width}u), f32(j / {width}u), 0., 1.);
    {body}
    result[j] = {value};
}}"#,
        stride = cols * LANES,
        body = shader.body,
        value = shader.value
    )?;
    Ok((source, [cols, rows]))
}
