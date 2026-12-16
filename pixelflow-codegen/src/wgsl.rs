//! A fragment per pixel. Bindings 0 and 1 are tightly packed f32 storage arrays.
//! Keep each DAG value once, including values shared by both arms of a select.
use pixelflow_ir::{ExprArena, ExprData::*, ExprId, Lit, OpKind as Op};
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
    // A value's name is its position in the arena's node order.
    let mut position = arena.dag().side_table(0usize);
    for (index, n) in arena.dag().iter().enumerate() {
        position[n] = index;
    }
    let v = |n: pixelflow_ir::Node<'_, pixelflow_ir::ExprData>| format!("v{}", position[n]);
    for (index, n) in arena.dag().iter().enumerate() {
        let value = match (*n, &*n.kids()) {
            (Buffer(_), _) => continue,
            (Var(0), _) => "xy.x".into(),
            (Var(1), _) => "xy.y".into(),
            (Uniform(slot), _) => format!("args[{}u]", slot.0),
            // WGSL rejects nonfinite constant expressions. A let-bound word
            // keeps a legalization sentinel as a runtime bit pattern.
            (Const(Lit::Real(x)), _) if !x.is_finite() => {
                writeln!(code, "let bits{} = {}u;", index, x.to_bits())?;
                format!("bitcast<f32>(bits{})", index)
            }
            (Const(Lit::Real(x)), _) => format!("bitcast<f32>({}u)", x.to_bits()),
            (Const(Lit::Mask(m)), _) => m.to_string(),
            (Op(op), &[a]) => {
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
            (Op(Op::RawGather), &[b, i]) => {
                let Buffer(slot) = *b else {
                    return Err("WGSL gather requires a table".into());
                };
                let (base, len) = tables[usize::from(slot.0)];
                format!("tables[{base}u + min(u32({}), {}u)]", v(i), len - 1)
            }
            (Op(op), &[a, b]) => {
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
            (Op(Op::MulAdd), &[a, b, c]) => format!("fma({},{},{})", v(a), v(b), v(c)),
            (Op(Op::If), &[m, a, b]) => format!("select({},{},{})", v(b), v(a), v(m)),
            _ => return Err(format!("unsupported WGSL node {:?}", *n).into()),
        };
        writeln!(code, "let {} = {value};", v(n))?;
    }
    writeln!(
        code,
        "return unpack4x8unorm(bitcast<u32>({}));\n}}",
        v(arena.at(root))
    )?;
    Ok(code)
}
