//! SIMD128 target. Wasm locals are virtual registers. The browser allocates them.
use pixelflow_ir::{ExprArena, ExprData as E, ExprId, Lit, Node, OpKind as Op, SideTable};
use wasm_encoder::{Instruction::*, *};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Scope {
    Call,
    Row,
    Batch,
}
type Error = Box<dyn std::error::Error>;
const ROW: u32 = 0;
const END: u32 = 1;
const TABLES: u32 = 2;
const ARGS: u32 = 3;
const PTR: u32 = 4;
const X: u32 = 5;
const GATHER: u32 = 6;
const FIRST: u32 = 7;
const LANES: u32 = 4;

fn mem(offset: u32) -> MemArg {
    MemArg {
        offset: offset.into(),
        align: 2,
        memory_index: 0,
    }
}
fn vector(values: [f32; 4]) -> Instruction<'static> {
    let bits = values.map(f32::to_le_bytes);
    V128Const(i128::from_le_bytes(bits.as_flattened().try_into().unwrap()))
}
/// The node's position in the arena's dag: the wasm local that holds its value.
type Positions = SideTable<u32>;

fn get(pos: &Positions, n: Node<'_, E>) -> Instruction<'static> {
    LocalGet(FIRST + pos[n])
}

fn select(
    f: &mut Function,
    pos: &Positions,
    n: Node<'_, E>,
    tables: &[(u32, u32)],
) -> Result<(), Error> {
    let kids = n.kids();
    match (*n, &*kids) {
        (E::Buffer(_), _) => return Ok(()),
        (E::Var(0), _) => {
            f.instruction(&LocalGet(X))
                .instruction(&F32ConvertI32U)
                .instruction(&F32x4Splat)
                .instruction(&vector([0.5, 1.5, 2.5, 3.5]))
                .instruction(&F32x4Add);
        }
        (E::Var(1), _) => {
            f.instruction(&LocalGet(ROW))
                .instruction(&F32ConvertI32U)
                .instruction(&F32x4Splat)
                .instruction(&vector([0.5; 4]))
                .instruction(&F32x4Add);
        }
        (E::Uniform(slot), _) => {
            f.instruction(&LocalGet(ARGS))
                .instruction(&V128Load32Splat(mem(u32::try_from(slot.0)? * 4)));
        }
        (E::Const(Lit::Real(v)), _) => {
            f.instruction(&vector([v; 4]));
        }
        (E::Const(Lit::Mask(m)), _) => {
            f.instruction(&V128Const(-i128::from(m)));
        }
        (E::Op(Op::Bits | Op::Float), &[a]) => {
            f.instruction(&get(pos, a));
        }
        (E::Op(op @ (Op::Recip | Op::Rsqrt)), &[a]) => {
            f.instruction(&vector([1.; 4])).instruction(&get(pos, a));
            if op == Op::Rsqrt {
                f.instruction(&F32x4Sqrt);
            }
            f.instruction(&F32x4Div);
        }
        (E::Op(op), &[a]) => {
            let inst = match op {
                Op::Neg => F32x4Neg,
                Op::Abs => F32x4Abs,
                Op::Floor => F32x4Floor,
                Op::Ceil => F32x4Ceil,
                Op::Round => F32x4Nearest,
                Op::Sqrt => F32x4Sqrt,
                Op::TruncToInt => I32x4TruncSatF32x4S,
                _ => return Err(format!("unsupported SIMD unary {op:?}").into()),
            };
            f.instruction(&get(pos, a)).instruction(&inst);
        }
        (E::Op(Op::RawGather), &[b, i]) => {
            let E::Buffer(slot) = *b else {
                return Err("expected table".into());
            };
            let (base, len) = tables[usize::from(slot.0)];
            // Clamp after conversion. A large last index can round up as f32.
            f.instruction(&get(pos, i))
                .instruction(&I32x4TruncSatF32x4U)
                .instruction(&I32Const((len - 1) as i32))
                .instruction(&I32x4Splat)
                .instruction(&I32x4MinU)
                .instruction(&LocalSet(GATHER))
                .instruction(&V128Const(0));
            for lane in 0..4 {
                f.instruction(&LocalGet(GATHER))
                    .instruction(&I32x4ExtractLane(lane))
                    .instruction(&I32Const(2))
                    .instruction(&I32Shl)
                    .instruction(&LocalGet(TABLES))
                    .instruction(&I32Add)
                    .instruction(&I32Load(mem(base * 4)))
                    .instruction(&I32x4ReplaceLane(lane));
            }
        }
        (E::Op(op @ (Op::Shl | Op::Shr)), &[a, b]) => {
            let E::Const(Lit::Real(n)) = *b else {
                return Err("expected literal shift".into());
            };
            if !(0.0..32.).contains(&n) || n.fract() != 0. {
                return Err("invalid shift".into());
            }
            f.instruction(&get(pos, a))
                .instruction(&I32Const(n as i32))
                .instruction(&if op == Op::Shl { I32x4Shl } else { I32x4ShrU });
        }
        (E::Op(op), &[a, b]) => {
            let inst = match op {
                Op::Add => F32x4Add,
                Op::Sub => F32x4Sub,
                Op::Mul => F32x4Mul,
                Op::Div => F32x4Div,
                Op::Min => F32x4Min,
                Op::Max => F32x4Max,
                Op::Lt => F32x4Lt,
                Op::Le => F32x4Le,
                Op::Gt => F32x4Gt,
                Op::Ge => F32x4Ge,
                Op::Eq => F32x4Eq,
                Op::Ne => F32x4Ne,
                Op::BitAnd => V128And,
                Op::BitOr => V128Or,
                Op::IAdd => I32x4Add,
                _ => return Err(format!("unsupported SIMD binary {op:?}").into()),
            };
            f.instruction(&get(pos, a))
                .instruction(&get(pos, b))
                .instruction(&inst);
        }
        (E::Op(Op::If), &[m, a, b]) => {
            f.instruction(&get(pos, a))
                .instruction(&get(pos, b))
                .instruction(&get(pos, m))
                .instruction(&V128Bitselect);
        }
        (E::Op(Op::MulAdd), &[a, b, c]) => {
            f.instruction(&get(pos, a))
                .instruction(&get(pos, b))
                .instruction(&F32x4Mul)
                .instruction(&get(pos, c))
                .instruction(&F32x4Add);
        }
        (other, _) => return Err(format!("unsupported SIMD node {other:?}").into()),
    }
    Ok(())
}

pub(super) fn minimum_pages([w, h]: [u32; 2], words: u32, uniforms: usize) -> Result<u64, Error> {
    let start = words
        .checked_add(u32::try_from(uniforms)?)
        .ok_or("uniform overflow")?;
    let bytes = w
        .checked_mul(h)
        .and_then(|n| n.checked_add(start))
        .and_then(|n| n.checked_mul(4))
        .ok_or("wasm32 image overflow")?;
    Ok(u64::from(bytes).div_ceil(65536))
}

pub(crate) fn pixels(
    (arena, root): (&ExprArena, ExprId),
    [w, h]: [u32; 2],
    tables: &[(u32, u32)],
    pages: u64,
    placement: &[Scope],
) -> Result<Vec<u8>, Error> {
    if w == 0 || h == 0 || !w.is_multiple_of(LANES) {
        return Err("SIMD grid requires positive extent and width divisible by four".into());
    }
    let mut module = Module::new();
    let mut types = TypeSection::new();
    types.ty().function([ValType::I32; 5], []);
    module.section(&types);
    module.section(ImportSection::new().import(
        "env",
        "memory",
        MemoryType {
            minimum: pages,
            maximum: Some(65536),
            shared: true,
            memory64: false,
            page_size_log2: None,
        },
    ));
    module.section(FunctionSection::new().function(0));
    module.section(ExportSection::new().export("collapse", ExportKind::Func, 0));
    let mut pos: Positions = arena.dag().side_table(0);
    for (i, n) in arena.dag().iter().enumerate() {
        pos[n] = u32::try_from(i)?;
    }
    let mut f = Function::new([
        (1, ValType::I32),
        (u32::try_from(arena.len())? + 1, ValType::V128),
    ]);
    f.instruction(&LocalGet(ROW))
        .instruction(&LocalGet(END))
        .instruction(&I32GeU)
        .instruction(&LocalGet(END))
        .instruction(&I32Const(h as i32))
        .instruction(&I32GtU)
        .instruction(&I32Or)
        .instruction(&If(BlockType::Empty))
        .instruction(&Unreachable)
        .instruction(&End);
    for scope in [Scope::Call, Scope::Row, Scope::Batch] {
        if scope == Scope::Row {
            f.instruction(&Loop(BlockType::Empty))
                .instruction(&I32Const(0))
                .instruction(&LocalSet(X));
        }
        if scope == Scope::Batch {
            f.instruction(&Loop(BlockType::Empty));
        }
        for (i, n) in arena.dag().iter().enumerate() {
            if placement[i] != scope || matches!(*n, E::Buffer(_)) {
                continue;
            }
            select(&mut f, &pos, n, tables)?;
            f.instruction(&LocalSet(FIRST + u32::try_from(i)?));
        }
    }
    f.instruction(&LocalGet(PTR))
        .instruction(&get(&pos, arena.at(root)))
        .instruction(&V128Store(mem(0)));
    f.instruction(&LocalGet(PTR))
        .instruction(&I32Const(16))
        .instruction(&I32Add)
        .instruction(&LocalSet(PTR));
    for (var, step, bound) in [(X, LANES, I32Const(w as i32)), (ROW, 1, LocalGet(END))] {
        f.instruction(&LocalGet(var))
            .instruction(&I32Const(step as i32))
            .instruction(&I32Add)
            .instruction(&LocalTee(var))
            .instruction(&bound)
            .instruction(&I32LtU)
            .instruction(&BrIf(0))
            .instruction(&End);
    }
    f.instruction(&End);
    module.section(CodeSection::new().function(&f));
    Ok(module.finish())
}

/// Link a device's dynamic row programs by index. The imported table is
/// populated once by the browser. A pull stays entirely inside Wasm.
#[must_use]
pub fn row_dispatch() -> Vec<u8> {
    let mut module = Module::new();
    let mut types = TypeSection::new();
    types.ty().function([ValType::I32; 5], []);
    types.ty().function([ValType::I32; 3], []);
    module.section(&types);
    module.section(ImportSection::new().import(
        "env",
        "rows",
        TableType {
            element_type: RefType::FUNCREF,
            table64: false,
            minimum: 0,
            maximum: None,
            shared: false,
        },
    ));
    module.section(FunctionSection::new().function(1));
    module.section(ExportSection::new().export("collapse", ExportKind::Func, 0));
    // (id, args, out) -> rows[id](first_row, end, tables, args, out)
    let mut body = Function::new([]);
    body.instruction(&I32Const(0))
        .instruction(&I32Const(1))
        .instruction(&I32Const(0))
        .instruction(&LocalGet(1))
        .instruction(&LocalGet(2))
        .instruction(&LocalGet(0))
        .instruction(&CallIndirect {
            type_index: 0,
            table_index: 0,
        })
        .instruction(&End);
    module.section(CodeSection::new().function(&body));
    module.finish()
}
