//! A fragment per pixel. Bindings 0 and 1 are tightly packed f32 storage arrays.
//! Keep each DAG value once, including values shared by both arms of a select.
use pixelflow_ir::{ExprArena, ExprId, ExprNode::*, Lit, OpKind as Op};
use std::fmt::Write;

pub(super) fn pixels(
    arena: &ExprArena,
    root: ExprId,
    tables: &[(u32, u32)],
) -> Result<String, Box<dyn std::error::Error>> {
    let mut code = String::from(
        r#"
@group(0) @binding(0) var<storage,read> args: array<f32>;
@group(0) @binding(1) var<storage,read> tables: array<f32>;

@vertex fn triangle(@builtin(vertex_index) index:u32)->@builtin(position) vec4f {
    let p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));
    return vec4f(p[index],0,1);
}
@fragment fn pixels(@builtin(position) xy:vec4f)->@location(0) vec4f {
"#,
    );
    let v = |id: ExprId| format!("v{}", id.0);
    for (id, node) in arena.nodes() {
        let value = match node {
            Buffer(_) => continue,
            Var(0) => "xy.x".into(),
            Var(1) => "xy.y".into(),
            Uniform(slot) => format!("args[{}u]", slot.0),
            // WGSL rejects nonfinite constant expressions. A let-bound word
            // keeps a legalization sentinel as a runtime bit pattern.
            Const(Lit::Real(x)) if !x.is_finite() => {
                writeln!(code, "let bits{} = {}u;", id.0, x.to_bits())?;
                format!("bitcast<f32>(bits{})", id.0)
            }
            Const(Lit::Real(x)) => format!("bitcast<f32>({}u)", x.to_bits()),
            Const(Lit::Mask(m)) => m.to_string(),
            Unary(op, a) => {
                let x = v(a);
                match op {
                    Op::Float => format!("bitcast<f32>({x})"),
                    Op::Bits => format!("bitcast<u32>({x})"),
                    Op::TruncToInt => format!("u32(i32({x}))"),
                    Op::Neg => format!("-{x}"),
                    Op::Recip => format!("1.0f / {x}"),
                    Op::Abs => format!("abs({x})"),
                    Op::Floor => format!("floor({x})"),
                    Op::Round => format!("round({x})"),
                    Op::Ceil => format!("ceil({x})"),
                    Op::Sqrt => format!("sqrt({x})"),
                    Op::Rsqrt => format!("inverseSqrt({x})"),
                    _ => return Err(format!("unsupported WGSL unary {op:?}").into()),
                }
            }
            Binary(Op::RawGather, b, i) => {
                let Buffer(slot) = arena.node(b) else {
                    return Err("WGSL gather requires a table".into());
                };
                let (base, len) = tables[usize::from(slot.0)];
                format!("tables[{base}u + min(u32({}), {}u)]", v(i), len - 1)
            }
            Binary(op, a, b) => {
                let (x, y) = (v(a), v(b));
                match op {
                    Op::Min => format!("min({x},{y})"),
                    Op::Max => format!("max({x},{y})"),
                    Op::Shl => format!("bitcast<u32>({x}) << u32({y})"),
                    Op::Shr => format!("bitcast<u32>({x}) >> u32({y})"),
                    Op::IAdd => format!("bitcast<u32>({x}) + bitcast<u32>({y})"),
                    _ => {
                        let infix = match op {
                            Op::Add => "+",
                            Op::Sub => "-",
                            Op::Mul => "*",
                            Op::Div => "/",
                            Op::Lt => "<",
                            Op::Gt => ">",
                            Op::Le => "<=",
                            Op::Ge => ">=",
                            Op::Eq => "==",
                            Op::Ne => "!=",
                            Op::BitAnd => "&",
                            Op::BitOr => "|",
                            _ => return Err(format!("unsupported WGSL binary {op:?}").into()),
                        };
                        format!("{x} {infix} {y}")
                    }
                }
            }
            Ternary(Op::MulAdd, a, b, c) => format!("fma({},{},{})", v(a), v(b), v(c)),
            Ternary(Op::If, m, a, b) => format!("select({},{},{})", v(b), v(a), v(m)),
            _ => return Err(format!("unsupported WGSL node {node:?}").into()),
        };
        writeln!(code, "let {} = {value};", v(id))?;
    }
    writeln!(
        code,
        "return unpack4x8unorm(bitcast<u32>({}));\n}}",
        v(root)
    )?;
    Ok(code)
}
