//! One sample of a shader. The device supplies xy, bindings and the final
//! store. Arm ownership, loop structure and scalar operations come from the
//! same selector as native code and SIMD128.
use crate::{
    CompileError,
    pass::Pass,
    program::{BinaryOp, CompareOp, IfArm, MaskOp, Scope, ShiftOp, UnaryOp},
    schedule::schedule,
    selection::{Count, LaneOp, LoopScope, Select, Selection},
};
use pixelflow_ir::kind::OpSet;
use pixelflow_ir::{ExprArena, ExprId, LatticeShape, Lit};
use std::fmt::Write;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Sort {
    Real,
    Mask,
    Word,
}

/// Fixed-shape platform cost vector for Metal (Apple Silicon GPU, MSL).
///
/// Reflects 32-wide SIMD-group divergence (`branch_cycles = 20`), single-issue
/// GPU FMA (`Mul`/`MulAdd = 4`), native SFU `rsqrt` and trig/exp ratios,
/// native MSL `popcount` and `addsat`, device-memory `Gather`, and
/// software-emulated table/matrix ops.
#[allow(dead_code)]
pub(crate) const METAL_COST_VECTOR: pixelflow_ir::PlatformCostVector =
    pixelflow_ir::PlatformCostVector::NEUTRAL
        .with_op(pixelflow_ir::OpKind::Neg, 1)
        .with_op(pixelflow_ir::OpKind::Abs, 1)
        .with_op(pixelflow_ir::OpKind::Mul, 4)
        .with_op(pixelflow_ir::OpKind::MulAdd, 4)
        .with_op(pixelflow_ir::OpKind::Min, 4)
        .with_op(pixelflow_ir::OpKind::Max, 4)
        .with_op(pixelflow_ir::OpKind::Div, 12)
        .with_op(pixelflow_ir::OpKind::Sqrt, 18)
        .with_op(pixelflow_ir::OpKind::Rsqrt, 12)
        .with_op(pixelflow_ir::OpKind::Recip, 12)
        .with_op(pixelflow_ir::OpKind::Sin, 24)
        .with_op(pixelflow_ir::OpKind::Cos, 24)
        .with_op(pixelflow_ir::OpKind::Tan, 32)
        .with_op(pixelflow_ir::OpKind::Asin, 40)
        .with_op(pixelflow_ir::OpKind::Acos, 40)
        .with_op(pixelflow_ir::OpKind::Atan, 32)
        .with_op(pixelflow_ir::OpKind::Atan2, 32)
        .with_op(pixelflow_ir::OpKind::Exp, 20)
        .with_op(pixelflow_ir::OpKind::Exp2, 20)
        .with_op(pixelflow_ir::OpKind::Ln, 24)
        .with_op(pixelflow_ir::OpKind::Log2, 24)
        .with_op(pixelflow_ir::OpKind::Log10, 24)
        .with_op(pixelflow_ir::OpKind::Pow, 48)
        .with_op(pixelflow_ir::OpKind::IMul, 4)
        .with_op(pixelflow_ir::OpKind::Gather, 16)
        .with_op(pixelflow_ir::OpKind::RawGather, 16)
        .with_op(pixelflow_ir::OpKind::Lookup, 12)
        .with_op(pixelflow_ir::OpKind::RawLookup, 12)
        .with_op(pixelflow_ir::OpKind::Popcount, 2)
        .with_op(pixelflow_ir::OpKind::UAddSat, 1)
        .with_op(pixelflow_ir::OpKind::BitMatXor, 40)
        .with_op(pixelflow_ir::OpKind::BitMatOr, 40)
        .with_branch_cycles(20)
        .with_guard_edge_min_work(0);

/// Fixed-shape platform cost vector for Metal (MSL).
#[allow(dead_code)]
#[must_use]
pub(crate) fn metal_cost_vector() -> &'static pixelflow_ir::PlatformCostVector {
    &METAL_COST_VECTOR
}

/// Cost model for Metal (MSL), constructed from [`metal_cost_vector`].
#[allow(dead_code)]
#[must_use]
pub(crate) fn metal_cost_model() -> &'static pixelflow_search::egraph::CostModel {
    static MODEL: std::sync::LazyLock<pixelflow_search::egraph::CostModel> =
        std::sync::LazyLock::new(|| {
            pixelflow_search::egraph::CostModel::from_platform_vector(METAL_COST_VECTOR)
        });
    &MODEL
}

/// Search model for Metal (MSL), pairing [`metal_cost_model`] with its derived
/// cache/call matrix.
#[allow(dead_code)]
#[must_use]
pub(crate) fn metal_search_model() -> &'static pixelflow_search::egraph::decision::SearchModel {
    static MODEL: std::sync::LazyLock<pixelflow_search::egraph::decision::SearchModel> =
        std::sync::LazyLock::new(|| {
            pixelflow_search::egraph::decision::SearchModel::from_cost_model(
                metal_cost_model().clone(),
            )
        });
    &MODEL
}

/// Target spellings and resource addressing for one invocation.
pub(crate) trait Dialect {
    /// Optional word ops this shader language provides natively.
    const NATIVE: OpSet;
    const LET: &'static str;
    const VAR: &'static str;
    const LOOP: &'static str;
    const ROUND: &'static str;
    const RSQRT: &'static str;
    const POPCOUNT: &'static str;
    fn cost_vector() -> &'static pixelflow_ir::PlatformCostVector;
    fn trunc(value: String) -> String;
    fn int_to_float(bits: String) -> String;
    const TO_BITS: &'static str;
    const TO_REAL: &'static str;
    /// Reinterpret a `u32` as the `i32` with its bits. [`Dialect::TO_BITS`] is
    /// the way back.
    const TO_SIGNED: &'static str;
    fn declare(line: usize, sort: Sort) -> String;
    fn select(no: String, yes: String, cond: String) -> String;
    /// Unsigned 32-bit saturating add, for dialects whose [`Dialect::NATIVE`]
    /// holds `UAddSat`.
    fn saturating_add(_a: String, _b: String) -> String {
        crate::selection::not_native("a saturating add")
    }
    fn uniform(&self, slot: usize) -> String;
    /// The 32-bit word at `index`, clamped into the table. Tables are words on
    /// every dialect: a load typed `f32` may canonicalize a NaN payload, and a
    /// packed word can be one. A reader that wants a real reinterprets it.
    fn gather(&self, slot: usize, index: String) -> String;
}

pub(crate) struct Sample {
    pub body: String,
    pub value: String,
}

pub(crate) fn sample<D: Dialect>(
    arena: &ExprArena,
    root: ExprId,
    dialect: D,
    want: Sort,
) -> Result<Sample, Box<dyn std::error::Error>> {
    let target = Shader {
        dialect,
        lines: Vec::new(),
        declarations: String::new(),
        blocks: vec![0],
        output: None,
    };
    let (body, lane) = schedule(LatticeShape::new([1, 1]), 1, Shader::<D>::NATIVE)
        .then(Select(target))
        .run(arena.term(root))?;
    let value = match want {
        Sort::Real if lane.sort == Sort::Mask => {
            return Err("shader expected Real, got Mask".into());
        }
        Sort::Real => lane.real::<D>(),
        Sort::Word => lane.bits::<D>(),
        Sort::Mask => lane.mask::<D>(),
    };
    Ok(Sample { body, value })
}

struct Shader<D> {
    dialect: D,
    output: Option<Lane>,
    lines: Vec<String>,
    declarations: String,
    blocks: Vec<usize>,
}

#[derive(Clone, Copy)]
enum Address {
    Arguments,
    Origin,
    Table(usize),
    Output,
}
#[derive(Clone, Copy)]
struct Lane {
    line: usize,
    depth: usize,
    sort: Sort,
}

impl Lane {
    fn name(self) -> String {
        format!("v{}", self.line)
    }
    fn opmask(self) -> Option<Self> {
        (self.sort == Sort::Mask).then_some(self)
    }
    fn bits<D: Dialect>(self) -> String {
        let v = self.name();
        match self.sort {
            Sort::Word => v,
            Sort::Real => format!("{}({v})", D::TO_BITS),
            Sort::Mask => D::select("0u".into(), "0xffffffffu".into(), v),
        }
    }
    fn real<D: Dialect>(self) -> String {
        match self.sort {
            Sort::Real => self.name(),
            Sort::Word | Sort::Mask => format!("{}({})", D::TO_REAL, self.bits::<D>()),
        }
    }
    /// The word as an `i32`, for the ops that read its sign. The rest of the
    /// word arithmetic is on `u32`, which wraps in both languages.
    fn signed<D: Dialect>(self) -> String {
        format!("{}({})", D::TO_SIGNED, self.bits::<D>())
    }
    fn mask<D: Dialect>(self) -> String {
        match self.sort {
            Sort::Mask => self.name(),
            Sort::Real | Sort::Word => format!("({} != 0u)", self.bits::<D>()),
        }
    }
}

impl<D: Dialect> Shader<D> {
    fn define(&mut self, sort: Sort, expr: String) -> Lane {
        let line = self.lines.len();
        self.lines.push(format!("{}v{line} = {expr};", D::LET));
        Lane {
            line,
            depth: self.blocks.len() - 1,
            sort,
        }
    }
    fn word(&mut self, expr: String) -> Lane {
        self.define(Sort::Word, expr)
    }
    // A later arm can reuse a value from an earlier sibling under the
    // same mask. The definition is visible if its original block is still
    // open. Otherwise lift only the declaration, keeping the work guarded.
    fn read(&mut self, word: Lane) {
        if self
            .blocks
            .get(word.depth)
            .is_some_and(|start| *start <= word.line)
        {
            return;
        }
        let statement = &mut self.lines[word.line];
        if let Some(assignment) = statement.strip_prefix(D::LET) {
            writeln!(self.declarations, "{}", D::declare(word.line, word.sort)).unwrap();
            *statement = assignment.to_owned();
        }
    }
    fn real(&mut self, expr: String) -> Lane {
        self.define(Sort::Real, expr)
    }
    fn feedback(&mut self, sort: Sort, value: String) -> Lane {
        let line = self.lines.len();
        self.lines.push(format!("{}v{line} = {value};", D::VAR));
        Lane {
            sort,
            line,
            depth: self.blocks.len() - 1,
        }
    }
}

enum Loop {
    Sample,
    Fold(Lane, Lane),
}

impl<D: Dialect> Selection for Shader<D> {
    type Output = (String, Lane);
    type Index = u32;
    type Lane = Lane;
    type Pointer = Address;
    type Loop = Loop;
    type Arm = ();
    const NATIVE: OpSet = D::NATIVE;
    fn cost_vector(&self) -> &pixelflow_ir::PlatformCostVector {
        D::cost_vector()
    }
    fn index(&mut self, v: u32) -> u32 {
        v
    }
    fn coordinate(&mut self, i: u32) -> Lane {
        self.real(format!("{i}.0f"))
    }
    fn advance(&mut self, i: u32, stride: u32) -> u32 {
        i + stride
    }
    fn context(&mut self, slot: u32) -> Result<Address, CompileError> {
        Ok(match slot {
            0 => Address::Arguments,
            1 => Address::Origin,
            _ => panic!("unknown context slot {slot}"),
        })
    }
    fn table(&mut self, slot: u16) -> Result<Address, CompileError> {
        Ok(Address::Table(usize::from(slot)))
    }
    fn lane(&mut self, op: LaneOp<Lane, Address>) -> Result<Lane, CompileError> {
        let expr = match op {
            LaneOp::Const(Lit::Real(v)) if v.is_finite() && !v.is_subnormal() => literal(v),
            // WGSL constant expressions cannot denote NaN or infinity.
            // Materialize the sentinel once, before any joins that use it.
            LaneOp::Const(Lit::Real(v)) if v.is_infinite() || v.to_bits() == f32::NAN.to_bits() => {
                let bits = self.word(format!("{}u", v.to_bits()));
                bits.real::<D>()
            }
            // A word, a mask, or a real no float literal denotes: its bits.
            LaneOp::Const(v) => return Ok(self.word(format!("{}u", v.bits()))),
            LaneOp::Lanes => "0.0f".into(),
            LaneOp::Unary(op, a) => {
                self.read(a);
                let x = a.real::<D>();
                match op {
                    UnaryOp::Abs => format!("abs({x})"),
                    UnaryOp::Neg => format!("-{x}"),
                    UnaryOp::Sqrt => format!("sqrt({x})"),
                    UnaryOp::Floor => format!("floor({x})"),
                    UnaryOp::Ceil => format!("ceil({x})"),
                    UnaryOp::Round => format!("{}({x})", D::ROUND),
                    UnaryOp::Recip => format!("1.0f / {x}"),
                    UnaryOp::Rsqrt => format!("{}({x})", D::RSQRT),
                    UnaryOp::TruncToInt => return Ok(self.word(D::trunc(x))),
                    UnaryOp::IntToFloat => D::int_to_float(a.bits::<D>()),
                }
            }
            LaneOp::Binary(op, a, b) => {
                self.read(a);
                self.read(b);
                if let Some((logic, x, y)) = op.on_masks(a.opmask(), b.opmask()) {
                    let symbol = match logic {
                        MaskOp::And => "&&",
                        MaskOp::Or => "||",
                        MaskOp::Xor => "!=",
                    };
                    return Ok(
                        self.define(Sort::Mask, format!("{} {symbol} {}", x.name(), y.name()))
                    );
                }
                let word = |symbol| format!("{} {symbol} {}", a.bits::<D>(), b.bits::<D>());
                let signed = |f| {
                    let (to_bits, x, y) = (D::TO_BITS, a.signed::<D>(), b.signed::<D>());
                    format!("{to_bits}({f}({x},{y}))")
                };
                let (x, y) = (a.real::<D>(), b.real::<D>());
                match op {
                    BinaryOp::Add => format!("{x} + {y}"),
                    BinaryOp::Sub => format!("{x} - {y}"),
                    BinaryOp::Mul => format!("{x} * {y}"),
                    BinaryOp::Div => format!("{x} / {y}"),
                    BinaryOp::Min => format!("min({x},{y})"),
                    BinaryOp::Max => format!("max({x},{y})"),
                    BinaryOp::IAdd => return Ok(self.word(word("+"))),
                    BinaryOp::ISub => return Ok(self.word(word("-"))),
                    BinaryOp::IMul => return Ok(self.word(word("*"))),
                    BinaryOp::BitAnd => return Ok(self.word(word("&"))),
                    BinaryOp::BitOr => return Ok(self.word(word("|"))),
                    BinaryOp::BitXor => return Ok(self.word(word("^"))),
                    // `min` on `u32` is the unsigned one, in both languages.
                    BinaryOp::UMin => {
                        let min = format!("min({},{})", a.bits::<D>(), b.bits::<D>());
                        return Ok(self.word(min));
                    }
                    BinaryOp::IMin => return Ok(self.word(signed("min"))),
                    BinaryOp::IMax => return Ok(self.word(signed("max"))),
                }
            }
            LaneOp::Compare(op, a, b) => {
                self.read(a);
                self.read(b);
                let cmp = match op {
                    CompareOp::Eq => "==",
                    CompareOp::Ne => "!=",
                    CompareOp::Lt => "<",
                    CompareOp::Le => "<=",
                    CompareOp::Gt => ">",
                    CompareOp::Ge => ">=",
                };
                return Ok(self.define(
                    Sort::Mask,
                    format!("{} {cmp} {}", a.real::<D>(), b.real::<D>()),
                ));
            }
            LaneOp::Shift(op, a, n) => {
                self.read(a);
                let expr = match op {
                    ShiftOp::Shl => format!("{} << {n}u", a.bits::<D>()),
                    ShiftOp::Shr => format!("{} >> {n}u", a.bits::<D>()),
                    // `>>` on an `i32` shifts the sign in, in both languages.
                    ShiftOp::Sar => format!("{}({} >> {n}u)", D::TO_BITS, a.signed::<D>()),
                };
                return Ok(self.word(expr));
            }
            LaneOp::MulAdd(a, b, c) => {
                self.read(a);
                self.read(b);
                self.read(c);
                format!("fma({},{},{})", a.real::<D>(), b.real::<D>(), c.real::<D>())
            }
            LaneOp::Blend {
                cond,
                if_true,
                if_false,
            } => {
                self.read(cond);
                self.read(if_true);
                self.read(if_false);
                if (if_true.sort, if_false.sort) == (Sort::Real, Sort::Real) {
                    return Ok(self.real(D::select(
                        if_false.name(),
                        if_true.name(),
                        cond.mask::<D>(),
                    )));
                }
                return Ok(self.word(D::select(
                    if_false.bits::<D>(),
                    if_true.bits::<D>(),
                    cond.mask::<D>(),
                )));
            }
            LaneOp::Uniform { base, element } => match base {
                Address::Arguments => self
                    .dialect
                    .uniform(usize::try_from(element).expect("shader uniform slot overflow")),
                Address::Origin => match element {
                    0 => "xy.x".into(),
                    1 => "xy.y".into(),
                    _ => panic!("invalid axis"),
                },
                _ => panic!("invalid uniform base"),
            },
            LaneOp::Gather { base, index } | LaneOp::Broadcast { base, index } => {
                self.read(index);
                let Address::Table(slot) = base else {
                    panic!("expected a table")
                };
                let word = self.dialect.gather(slot, index.real::<D>());
                return Ok(self.word(word));
            }
            LaneOp::TableRow { .. } => crate::selection::not_native("a lookup's table row"),
            LaneOp::Shuffle { .. } => crate::selection::not_native("a lookup's shuffle"),
            LaneOp::Popcount(a) => {
                self.read(a);
                return Ok(self.word(format!("{}({})", D::POPCOUNT, a.bits::<D>())));
            }
            LaneOp::SaturatingAdd(a, b) => {
                self.read(a);
                self.read(b);
                return Ok(self.word(D::saturating_add(a.bits::<D>(), b.bits::<D>())));
            }
            LaneOp::MatrixRows { .. }
            | LaneOp::MatrixProduct { .. }
            | LaneOp::LanewiseMatrixProduct { .. }
            | LaneOp::UnionColumns(_)
            | LaneOp::UnionProduct { .. } => crate::selection::not_native("a bit matrix product"),
        };
        Ok(self.real(expr))
    }
    fn constant_is_rematerializable(&self) -> bool {
        false
    }
    fn open_arm(&mut self, _: Scope, cond: Lane, arm: IfArm) {
        self.read(cond);
        let invert = match arm {
            IfArm::True => "",
            IfArm::False => "!",
        };
        self.lines
            .push(format!("if ({invert}{}) {{", cond.mask::<D>()));
        self.blocks.push(self.lines.len());
    }
    fn close_arm(&mut self, (): ()) {
        self.lines.push("}".into());
        self.blocks.pop().expect("missing shader block");
    }
    fn begin_sweep(&mut self, scope: LoopScope, index: u32) -> (Loop, u32) {
        assert_eq!(scope.count, Count::Exact(1));
        (Loop::Sample, index)
    }
    fn output(&mut self, row: u32, col: u32) -> Address {
        assert_eq!((row, col), (0, 0));
        Address::Output
    }
    fn begin_columns(&mut self, scope: LoopScope, row: u32, index: u32) -> (Loop, u32, Address) {
        assert_eq!((scope.count, row), (Count::Exact(1), 0));
        (Loop::Sample, index, Address::Output)
    }
    fn repeat(&mut self, head: Loop, step: u32, end: u32, _: Option<Address>) {
        assert!(matches!(head, Loop::Sample) && step == end);
    }
    fn store(&mut self, out: Address, values: &[Lane], lanes: u32) -> Address {
        assert!(matches!(out, Address::Output));
        assert_eq!((values.len(), lanes), (1, 1));
        self.read(values[0]);
        assert!(
            self.output.replace(values[0]).is_none(),
            "multiple shader results"
        );
        out
    }
    fn begin_fold(&mut self, _: LoopScope, start: Lane, identity: Lane) -> (Loop, Lane, Lane) {
        self.read(start);
        self.read(identity);
        let index = self.feedback(Sort::Real, start.real::<D>());
        // A zero seed can mean SUM or ANY. Preserve every bit on the
        // back edge, including the all-ones mask produced by a quantifier.
        let acc = self.feedback(Sort::Word, identity.bits::<D>());
        self.lines.push(D::LOOP.into());
        self.blocks.push(self.lines.len());
        (Loop::Fold(index, acc), index, acc)
    }
    fn next_fold(&mut self, head: Loop, done: Lane, step: Lane, sum: Lane) {
        let Loop::Fold(index, acc) = head else {
            panic!("expected a reduction")
        };
        self.read(sum);
        self.read(step);
        self.read(done);
        self.lines.push(format!(
            "{} = {}; {} = {}; if ({}) {{ break; }} }}",
            index.name(),
            step.real::<D>(),
            acc.name(),
            sum.bits::<D>(),
            done.mask::<D>()
        ));
        self.blocks.pop().expect("missing shader block");
    }
    fn finish(self, _: Vec<u64>, _: u32) -> Self::Output {
        assert_eq!(self.blocks, [0]);
        (
            self.declarations + &self.lines.join("\n"),
            self.output.expect("shader has no result"),
        )
    }
}

// Both languages accept hexadecimal float literals. Spell the exact f32
// significand without a decimal round trip or an integer reinterpretation.
fn literal(v: f32) -> String {
    if v == 0. {
        return if v.is_sign_negative() {
            "-0.0f"
        } else {
            "0.0f"
        }
        .into();
    }
    let bits = v.to_bits();
    let sign = if v.is_sign_negative() { "-" } else { "" };
    let exp = ((bits >> 23) & 255) as i32 - 127;
    let fraction = (bits & 0x7fffff) << 1;
    format!("{sign}0x1.{fraction:06x}p{exp}f")
}
