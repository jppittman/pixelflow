//! One sample of a shader. The device supplies xy, bindings and the final
//! store. Arm ownership, loop structure and scalar operations come from the
//! same selector as native code and SIMD128.
use crate::codegen::{
    CompileError,
    pass::Pass,
    program::{
        BinaryOp, BinaryTranscendental, Comparison, IfArm, MaskOp, Relation, ShiftOp, UnaryOp,
        UnaryTranscendental,
    },
    selection::{Count, LaneOp, LoopHeader},
};

use super::{
    Function, Integer, IsaBackend, Pointer, Selected, Value, ValueName, Vector, source::Inst,
};

use crate::ir::Lit;
use std::fmt::Write;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Sort {
    Real,
    Mask,
    Word,
}

/// Source spellings shared by every program for this target.
pub(crate) trait Syntax: 'static {
    const NATIVE: crate::ir::kind::OpSet;
    const LET: &'static str;
    const VAR: &'static str;
    const LOOP: &'static str;
    const ROUND: &'static str;
    const RSQRT: &'static str;
    const POPCOUNT: &'static str;

    fn trunc(value: String) -> String;
    fn int_to_float(bits: String) -> String;
    const TO_BITS: &'static str;
    const TO_REAL: &'static str;
    /// Reinterpret a `u32` as the `i32` with its bits. [`Syntax::TO_BITS`] is
    /// the way back.
    const TO_SIGNED: &'static str;
    /// Scalar float cast spelling (`"float"` in MSL, `"f32"` in WGSL).
    const CAST_FLOAT: &'static str;
    fn declare(line: usize, sort: Sort) -> String;
    fn select(cond: String, arms: [String; 2]) -> String;
    /// Unsigned 32-bit saturating add, for dialects whose [`Syntax::NATIVE`]
    /// holds `UAddSat`.
    fn saturating_add(_a: String, _b: String) -> String {
        crate::codegen::selection::not_native("a saturating add")
    }
    /// 4-byte dot-product accumulate (`IDot` / `UDot` / `UIDot`), for dialects
    /// whose [`Syntax::NATIVE`] holds the corresponding op.
    fn dot(_kind: crate::codegen::program::DotKind, _args: [String; 3]) -> String {
        crate::codegen::selection::not_native("a byte dot product")
    }
    /// Base-10 logarithm of `x` (`log10(x)` in MSL; WGSL has no `log10` builtin
    /// and overrides with `log2(x) * LOG10_2`).
    fn log10(x: String) -> String {
        format!("log10({x})")
    }
}

use super::source::Source;
use crate::codegen::shader::{Bindings, Destination};

/// A dialect consumes the same selected function as a physical ISA.
trait Dialect: IsaBackend<Inst<Selected> = Inst<Selected>> {
    type Language: Syntax;
}
impl<L: Syntax> Dialect for Source<L> {
    type Language = L;
}

impl crate::codegen::shader::WideSpec {
    pub(in crate::codegen) fn emission<R: Bindings, M: super::Prices + super::ColumnPrices>(
        &self,
        model: &M,
        bindings: &R,
        destination: Destination,
    ) -> impl Pass<Input = crate::codegen::schedule::Ready, Output = String> {
        let target = Shader {
            bindings,
            origin_base: self.tg_base,
            lanes: self.lanes.get(),
            destination,
            lines: Vec::new(),
            declarations: String::new(),
            blocks: vec![0],
        };

        super::select_for::<Source<R::Syntax>, _>(model).then(target)
    }
}

impl<R: Bindings> Pass for Shader<'_, R> {
    type Input = Function<Source<R::Syntax>>;
    type Output = String;
    fn run(self, program: Self::Input) -> Result<String, CompileError> {
        self.render(program)
    }
}
struct Shader<'a, R> {
    bindings: &'a R,
    origin_base: u64,
    lanes: u32,
    destination: Destination,

    lines: Vec<String>,
    declarations: String,
    blocks: Vec<usize>,
}

#[derive(Clone, Copy)]
enum Address {
    Arguments,
    TableDirectory,
    Table(usize),
    Output { row: Index, col: Index },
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
    fn bits<D: Syntax>(self) -> String {
        let v = self.name();
        match self.sort {
            Sort::Word => v,
            Sort::Real => format!("{}({v})", D::TO_BITS),
            Sort::Mask => D::select(v, ["0u".into(), "0xffffffffu".into()]),
        }
    }
    fn real<D: Syntax>(self) -> String {
        match self.sort {
            Sort::Real => self.name(),
            Sort::Word | Sort::Mask => format!("{}({})", D::TO_REAL, self.bits::<D>()),
        }
    }
    /// The word as an `i32`, for the ops that read its sign. The rest of the
    /// word arithmetic is on `u32`, which wraps in both languages.
    fn signed<D: Syntax>(self) -> String {
        format!("{}({})", D::TO_SIGNED, self.bits::<D>())
    }
    fn mask<D: Syntax>(self) -> String {
        match self.sort {
            Sort::Mask => self.name(),
            Sort::Real | Sort::Word => format!("({} != 0u)", self.bits::<D>()),
        }
    }
}

impl<D: Syntax, R: Bindings<Syntax = D>> Shader<'_, R> {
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
    fn open_reduction(&mut self, index: Lane, identities: &[Lane]) -> (Loop, Vec<Lane>) {
        // A zero seed can mean SUM or ANY. Preserve all feedback bits.
        let accs: Vec<_> = identities
            .iter()
            .map(|&seed| {
                self.read(seed);
                self.feedback(Sort::Word, seed.bits::<D>())
            })
            .collect();
        self.lines.push(D::LOOP.into());
        self.blocks.push(self.lines.len());
        (Loop::Fold(index, accs.clone()), accs)
    }

    fn close_reduction(&mut self, head: Loop, progress: Progress, sums: &[Lane]) {
        let (step, done) = match progress {
            Progress::Counted { next, limit } => {
                self.read(next);
                (next.name(), format!("{} >= {limit}u", next.name()))
            }
            Progress::Sample { next, done } => {
                self.read(next);
                self.read(done);
                (next.real::<D>(), done.mask::<D>())
            }
        };
        let Loop::Fold(index, accs) = head else {
            panic!("expected a reduction")
        };
        assert_eq!(accs.len(), sums.len(), "accumulator count mismatch");
        let mut line = format!("{} = {step};", index.name());
        for (acc, &sum) in accs.iter().zip(sums) {
            self.read(sum);
            write!(line, " {} = {};", acc.name(), sum.bits::<D>()).unwrap();
        }
        write!(line, " if ({done}) {{ break; }} }}").unwrap();
        self.lines.push(line);
        self.blocks.pop().expect("missing shader block");
    }
}

enum Progress {
    Counted { next: Lane, limit: u32 },
    Sample { next: Lane, done: Lane },
}

/// The grid is one invocation. A counted reduction introduces a mutable
/// integer inside that invocation, independent of its coordinates.
#[derive(Clone, Copy)]
enum Index {
    Literal(u32),
    Counter(Lane),
}
impl Index {
    fn literal(self) -> u32 {
        let Self::Literal(value) = self else {
            panic!("expected a literal shader index")
        };
        value
    }
}

enum Loop {
    Sample,
    Sweep(Lane),
    Fold(Lane, Vec<Lane>),
}

impl<D: Syntax, R: Bindings<Syntax = D>> Shader<'_, R> {
    fn index(&mut self, value: u32) -> Index {
        Index::Literal(value)
    }
    fn coordinate(&mut self, index: Index) -> Lane {
        match index {
            Index::Literal(i) => self.real(format!("{i}.0f")),
            Index::Counter(i) => {
                self.read(i);
                self.real(D::int_to_float(i.name()))
            }
        }
    }
    fn advance(&mut self, index: Index, stride: u32) -> Index {
        match index {
            Index::Literal(i) => {
                Index::Literal(i.checked_add(stride).expect("shader index overflow"))
            }
            Index::Counter(i) => {
                self.read(i);
                Index::Counter(self.word(format!("{} + {stride}u", i.name())))
            }
        }
    }
    fn context(&mut self, slot: u32) -> Result<Address, CompileError> {
        Ok(match slot {
            0 => Address::Arguments,
            1 => Address::TableDirectory,
            _ => panic!("unknown context slot {slot}"),
        })
    }
    fn table(&mut self, slot: u16) -> Result<Address, CompileError> {
        Ok(Address::Table(usize::from(slot)))
    }
    fn load_sweep(&mut self, base: Address, counter: Index) -> Result<Lane, CompileError> {
        if self.lanes == 1 {
            let index = self.coordinate(counter);
            return self.lane(LaneOp::LoadContiguous { base, index });
        }
        let Address::Table(slot) = base else {
            panic!("expected a table")
        };
        let expr = match counter {
            Index::Literal(i) => format!("{i}u"),
            Index::Counter(c) => {
                self.read(c);
                c.name()
            }
        };
        let word = self.bindings.load_sweep(slot, &expr);
        Ok(self.word(word))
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
            LaneOp::Lanes => {
                if self.lanes == 1 {
                    "0.0f".into()
                } else {
                    format!("{}(lane)", D::CAST_FLOAT)
                }
            }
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
            LaneOp::UnaryTranscendental(op, a) => {
                self.read(a);
                let x = a.real::<D>();
                match op {
                    UnaryTranscendental::Sin => format!("sin({x})"),
                    UnaryTranscendental::Cos => format!("cos({x})"),
                    UnaryTranscendental::Tan => format!("tan({x})"),
                    UnaryTranscendental::Asin => format!("asin({x})"),
                    UnaryTranscendental::Acos => format!("acos({x})"),
                    UnaryTranscendental::Atan => format!("atan({x})"),
                    UnaryTranscendental::Exp => format!("exp({x})"),
                    UnaryTranscendental::Exp2 => format!("exp2({x})"),
                    UnaryTranscendental::Ln => format!("log({x})"),
                    UnaryTranscendental::Log2 => format!("log2({x})"),
                    UnaryTranscendental::Log10 => D::log10(x),
                }
            }
            LaneOp::BinaryTranscendental(op, a, b) => {
                self.read(a);
                self.read(b);
                let (y, x) = (a.real::<D>(), b.real::<D>());
                match op {
                    BinaryTranscendental::Atan2 => format!("atan2({y},{x})"),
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
                    BinaryOp::AbsDiff => format!("abs({x} - {y})"),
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
                // Shader compilers (notably Metal fast-math, including WGSL
                // lowered to MSL by Tint/Naga) fold `x == x` to `true` and
                // `x != x` to `false`. Testing the IEEE-754 exponent/mantissa
                // bits in unsigned integer arithmetic is exact for all 2^32
                // `f32` patterns and immune to fast-math assumptions.
                let symbol = |relation| match relation {
                    Relation::Eq => "==",
                    Relation::Ne => "!=",
                    Relation::Lt => "<",
                    Relation::Le => "<=",
                    Relation::Gt => ">",
                    Relation::Ge => ">=",
                };
                let relation = match op.comparison() {
                    // Neither language has a comparison of magnitudes, so one
                    // is its meaning: `abs` of each operand, then the relation.
                    Comparison::Magnitudes(inequality) => {
                        let cmp = symbol(inequality.into());
                        let (x, y) = (a.real::<D>(), b.real::<D>());
                        return Ok(self.define(Sort::Mask, format!("abs({x}) {cmp} abs({y})")));
                    }
                    Comparison::Values(relation) => relation,
                };
                let nan_test = match relation {
                    Relation::Eq => Some("<="),
                    Relation::Ne => Some(">"),
                    Relation::Lt | Relation::Le | Relation::Gt | Relation::Ge => None,
                };
                if let Some(cmp) = nan_test.filter(|_| a.line == b.line) {
                    return Ok(self.define(
                        Sort::Mask,
                        format!("(({} & 0x7fffffffu) {cmp} 0x7f800000u)", a.bits::<D>()),
                    ));
                }
                let cmp = symbol(relation);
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
            LaneOp::NegMulAdd(a, b, c) => {
                self.read(a);
                self.read(b);
                self.read(c);
                format!(
                    "fma(-({}),{},{})",
                    a.real::<D>(),
                    b.real::<D>(),
                    c.real::<D>()
                )
            }
            LaneOp::BitAndNot(a, b) => {
                self.read(a);
                self.read(b);
                if let (Some(x), Some(y)) = (a.opmask(), b.opmask()) {
                    return Ok(self.define(Sort::Mask, format!("({} && !{})", x.name(), y.name())));
                }
                return Ok(self.word(format!("({} & ~{})", a.bits::<D>(), b.bits::<D>())));
            }
            LaneOp::BitOrNot(a, b) => {
                self.read(a);
                self.read(b);
                if let (Some(x), Some(y)) = (a.opmask(), b.opmask()) {
                    return Ok(self.define(Sort::Mask, format!("({} || !{})", x.name(), y.name())));
                }
                return Ok(self.word(format!("({} | ~{})", a.bits::<D>(), b.bits::<D>())));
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
                        cond.mask::<D>(),
                        [if_false.name(), if_true.name()],
                    )));
                }
                return Ok(self.word(D::select(
                    cond.mask::<D>(),
                    [if_false.bits::<D>(), if_true.bits::<D>()],
                )));
            }
            LaneOp::Uniform { base, element } => match base {
                Address::Arguments => {
                    if element == self.origin_base {
                        "xy.x".into()
                    } else if element == self.origin_base + 1 {
                        "xy.y".into()
                    } else {
                        self.bindings.uniform(
                            usize::try_from(element).expect("shader uniform slot overflow"),
                        )
                    }
                }
                _ => panic!("invalid uniform base"),
            },
            LaneOp::Gather { base, index }
            | LaneOp::Broadcast { base, index }
            | LaneOp::LoadContiguous { base, index } => {
                self.read(index);
                let Address::Table(slot) = base else {
                    panic!("expected a table")
                };
                let word = self.bindings.gather(slot, index.real::<D>());
                return Ok(self.word(word));
            }
            LaneOp::Gather2D { base, x, y } => {
                self.read(x);
                self.read(y);
                let Address::Table(slot) = base else {
                    panic!("expected a table")
                };
                let word = self.bindings.gather_2d(slot, x.real::<D>(), y.real::<D>());
                return Ok(self.word(word));
            }
            LaneOp::TableRow { .. } => {
                crate::codegen::selection::not_native("a lookup's table row")
            }
            LaneOp::Shuffle { .. } => crate::codegen::selection::not_native("a lookup's shuffle"),
            LaneOp::Popcount(a) => {
                self.read(a);
                return Ok(self.word(format!("{}({})", D::POPCOUNT, a.bits::<D>())));
            }
            LaneOp::SaturatingAdd(a, b) => {
                self.read(a);
                self.read(b);
                return Ok(self.word(D::saturating_add(a.bits::<D>(), b.bits::<D>())));
            }
            LaneOp::Dot(kind, acc, a, b) => {
                self.read(acc);
                self.read(a);
                self.read(b);
                return Ok(self.word(D::dot(
                    kind,
                    [acc.bits::<D>(), a.bits::<D>(), b.bits::<D>()],
                )));
            }
            LaneOp::MatrixRows { .. }
            | LaneOp::MatrixProduct { .. }
            | LaneOp::LanewiseMatrixProduct { .. }
            | LaneOp::NibbleColumns(..)
            | LaneOp::NibbleProduct { .. } => {
                crate::codegen::selection::not_native("a bit matrix product")
            }
        };
        Ok(self.real(expr))
    }

    fn open_arm(&mut self, cond: Lane, arm: IfArm) -> Result<(), CompileError> {
        self.read(cond);
        let invert = match arm {
            IfArm::True => "",
            IfArm::False => "!",
        };
        self.lines
            .push(format!("if ({invert}{}) {{", cond.mask::<D>()));
        self.blocks.push(self.lines.len());
        Ok(())
    }
    fn close_arm(&mut self) {
        self.lines.push("}".into());
        self.blocks.pop().expect("missing shader block");
    }
    fn begin_sweep(&mut self, count: Count, index: Index) -> Result<(Loop, Index), CompileError> {
        if count == Count::Exact(1) {
            return Ok((Loop::Sample, index));
        }
        let counter = self.feedback(Sort::Word, format!("{}u", index.literal()));
        self.lines.push(D::LOOP.into());
        self.blocks.push(self.lines.len());
        Ok((Loop::Sweep(counter), Index::Counter(counter)))
    }
    fn output(&mut self, row: Index, col: Index) -> Address {
        Address::Output { row, col }
    }
    fn begin_columns(
        &mut self,
        count: Count,
        row: Index,
        index: Index,
    ) -> Result<LoopHeader<Loop, Index, Address>, CompileError> {
        if count == Count::Exact(1) {
            return Ok(LoopHeader {
                head: Loop::Sample,
                counter: index,
                state: Address::Output { row, col: index },
            });
        }
        let counter = self.feedback(Sort::Word, format!("{}u", index.literal()));
        self.lines.push(D::LOOP.into());
        self.blocks.push(self.lines.len());
        let idx = Index::Counter(counter);
        Ok(LoopHeader {
            head: Loop::Sweep(counter),
            counter: idx,
            state: Address::Output { row, col: idx },
        })
    }
    fn repeat(&mut self, head: Loop, step: Index, end: Index) -> Result<(), CompileError> {
        match head {
            Loop::Sample => {
                assert_eq!(step.literal(), end.literal());
            }
            Loop::Sweep(counter) => {
                let Index::Counter(next) = step else {
                    panic!("expected an advanced sweep counter")
                };
                self.read(next);
                let limit = end.literal();
                self.lines.push(format!(
                    "{} = {}; if ({} >= {limit}u) {{ break; }} }}",
                    counter.name(),
                    next.name(),
                    next.name(),
                ));
                self.blocks.pop().expect("missing shader sweep block");
            }
            Loop::Fold(..) => panic!("repeat on fold loop"),
        }
        Ok(())
    }
    fn store(
        &mut self,
        out: Address,
        values: &[Lane],
        lanes: u32,
    ) -> Result<Address, CompileError> {
        let Address::Output { row, col } = out else {
            panic!("expected output address")
        };
        assert_eq!(lanes, self.lanes);
        let row_expr = match row {
            Index::Literal(r) => format!("{r}u"),
            Index::Counter(c) => {
                self.read(c);
                c.name()
            }
        };
        let base_col = match col {
            Index::Literal(c) => format!("{c}u"),
            Index::Counter(c) => {
                self.read(c);
                c.name()
            }
        };
        for (i, &lane) in values.iter().enumerate() {
            self.read(lane);
            let Destination::Entry(want) = self.destination else {
                self.lines.push(format!("return {};", lane.bits::<D>()));
                continue;
            };
            let value = match want {
                Sort::Real if lane.sort == Sort::Mask => {
                    return Err(CompileError::Legalize("shader expected Real, got Mask"));
                }
                Sort::Real => lane.real::<D>(),
                Sort::Word => lane.bits::<D>(),
                Sort::Mask => lane.mask::<D>(),
            };
            let col_expr = if i == 0 {
                base_col.clone()
            } else {
                format!("({base_col} + {}u)", i as u32 * lanes)
            };
            let stmt = self.bindings.store([&col_expr, &row_expr], &value);
            self.lines.push(stmt);
        }
        let next_col = self.advance(col, values.len() as u32 * lanes);
        Ok(Address::Output { row, col: next_col })
    }
    fn begin_counted(
        &mut self,
        start: Index,
        identities: &[Lane],
    ) -> Result<LoopHeader<Loop, Index, Vec<Lane>>, CompileError> {
        let index = self.feedback(Sort::Word, format!("{}u", start.literal()));
        let (head, state) = self.open_reduction(index, identities);
        Ok(LoopHeader {
            head,
            counter: Index::Counter(index),
            state,
        })
    }
    fn next_counted(
        &mut self,
        head: Loop,
        remaining: core::ops::Range<Index>,
        sums: &[Lane],
    ) -> Result<(), CompileError> {
        let Index::Counter(step) = remaining.start else {
            panic!("expected an advanced reduction counter")
        };
        self.close_reduction(
            head,
            Progress::Counted {
                next: step,
                limit: remaining.end.literal(),
            },
            sums,
        );
        Ok(())
    }
    fn begin_fold(
        &mut self,
        start: Lane,
        identities: &[Lane],
    ) -> Result<LoopHeader<Loop, Lane, Vec<Lane>>, CompileError> {
        self.read(start);
        let index = self.feedback(Sort::Real, start.real::<D>());
        let (head, state) = self.open_reduction(index, identities);
        Ok(LoopHeader {
            head,
            counter: index,
            state,
        })
    }
    fn finish(self) -> String {
        assert_eq!(self.blocks, [0]);
        self.declarations + &self.lines.join("\n")
    }
}

/// Largest `f32` strictly below `2^32`, so float-to-unsigned conversion never
/// overflows before the integer clamp runs.
const MAX_U32_F32: f32 = 4_294_967_040.0;

/// Format a 2D clamped linear buffer offset `yi * width + xi` where each axis
/// is clamped independently to `[0, extent - 1]` in both float (avoiding
/// out-of-range float-to-unsigned conversion) and unsigned integer (defending
/// against NaN).
pub(crate) fn clamped_2d_index(uint_ty: &str, extent: [u32; 2], [x, y]: [String; 2]) -> String {
    let [w, h] = extent;
    let clamp_axis = |coord: String, len: u32| -> String {
        let last = len.checked_sub(1).expect("empty table extent");
        let hi = literal((last as f32).min(MAX_U32_F32));
        format!("min({uint_ty}(clamp(floor({coord}),0.0f,{hi})),{last}u)")
    };
    match (w, h) {
        (1, 1) => "0u".into(),
        (_, 1) => clamp_axis(x, w),
        (1, _) => clamp_axis(y, h),
        (_, _) => {
            let yi = clamp_axis(y, h);
            let xi = clamp_axis(x, w);
            format!("{yi} * {w}u + {xi}")
        }
    }
}

// Both languages accept hexadecimal float literals. Spell the exact f32
// significand without a decimal round trip or an integer reinterpretation.
pub(crate) fn literal(v: f32) -> String {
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
#[derive(Clone, Copy)]
enum Binding {
    Lane(Lane),
    Index(Index),
    Address(Address),
}
struct Values(Vec<Option<Binding>>);
impl Values {
    fn get(&self, v: ValueName) -> Binding {
        self.0[v.id as usize].expect("missing shader value")
    }
    fn put(&mut self, v: ValueName, x: Binding) {
        assert!(
            self.0[v.id as usize].replace(x).is_none(),
            "duplicate shader definition"
        )
    }
    fn lane(&self, v: Value<Vector>) -> Lane {
        let Binding::Lane(x) = self.get(v.name()) else {
            panic!("expected lane")
        };
        x
    }
    fn index(&self, v: Value<Integer>) -> Index {
        let Binding::Index(x) = self.get(v.name()) else {
            panic!("expected index")
        };
        x
    }
    fn address(&self, v: Value<Pointer>) -> Address {
        let Binding::Address(x) = self.get(v.name()) else {
            panic!("expected address")
        };
        x
    }
    fn lanes(&self, args: &[ValueName]) -> Vec<Lane> {
        args.iter().map(|x| self.lane(x.typed())).collect()
    }
}

impl<D: Syntax, R: Bindings<Syntax = D>> Shader<'_, R> {
    fn render<B: Dialect<Language = D>>(
        mut self,
        program: Function<B>,
    ) -> Result<String, CompileError> {
        let mut values = Values(vec![None; program.classes.len()]);
        let mut headers = program.loops.iter().peekable();
        let mut loops = Vec::new();
        let mut blocks = program.blocks.iter().peekable();
        while let Some(block) = blocks.next() {
            for pushed in &block.insts {
                let v = &values;
                let (name, value) = match &pushed.inst {
                    Inst::Lane(d, op) => (
                        d.value().name(),
                        Binding::Lane(self.lane(op.map(
                            &mut (),
                            |_, x| v.lane(x),
                            |_, p| v.address(p),
                        ))?),
                    ),
                    Inst::Coordinate(d, i) => (
                        d.value().name(),
                        Binding::Lane(self.coordinate(v.index(*i))),
                    ),
                    Inst::Load(d, p, i) => (
                        d.value().name(),
                        Binding::Lane(self.load_sweep(v.address(*p), v.index(*i))?),
                    ),
                    Inst::Index(d, n) => (d.value().name(), Binding::Index(self.index(*n))),
                    Inst::Advance(d, i, n) => (
                        d.value().name(),
                        Binding::Index(self.advance(v.index(*i), *n)),
                    ),
                    Inst::Context(d, p, s) => {
                        let addr = if p.id == program.entry.ctx.id {
                            self.context((*s).try_into().expect("context slot"))?
                        } else {
                            assert!(matches!(v.address(*p), Address::TableDirectory));
                            self.table((*s).try_into().expect("table slot"))?
                        };
                        (d.value().name(), Binding::Address(addr))
                    }
                    Inst::Address(d, r, c) => (
                        d.value().name(),
                        Binding::Address(self.output(v.index(*r), v.index(*c))),
                    ),
                    Inst::Store(d, p, x, n) => {
                        let lanes = x.iter().map(|a| v.lane(*a)).collect::<Vec<_>>();
                        (
                            d.value().name(),
                            Binding::Address(self.store(v.address(*p), &lanes, *n)?),
                        )
                    }
                    Inst::Jump(t) => {
                        if t.args.is_empty() {
                            self.close_arm();
                            continue;
                        }
                        let header = headers.next().expect("missing shader loop");
                        assert_eq!(header.head, t.label);
                        let params = &blocks.peek().expect("missing loop block").params;
                        let head =
                            self.header(&mut values, header.count, params.iter().zip(&t.args))?;
                        loops.push((t.label, head));
                        continue;
                    }
                    Inst::Branch(c, arm, t, _) => {
                        if t.args.is_empty() {
                            self.open_arm(v.lane(*c), *arm)?;
                        } else {
                            let (label, head) = loops.pop().expect("missing fold");
                            assert_eq!(label, t.label);
                            self.close_reduction(
                                head,
                                Progress::Sample {
                                    done: v.lane(*c),
                                    next: v.lane(t.args[0].typed()),
                                },
                                &v.lanes(&t.args[1..]),
                            );
                        }
                        continue;
                    }
                    Inst::Repeat(i, e, t, _) => {
                        let (label, head) = loops.pop().expect("missing sweep");
                        assert_eq!(label, t.label);
                        let (step, end) = (v.index(*i), v.index(*e));
                        if matches!(head, Loop::Fold(..)) {
                            self.next_counted(head, step..end, &v.lanes(&t.args[1..]))?
                        } else {
                            self.repeat(head, step, end)?
                        }
                        continue;
                    }
                    Inst::Argument(d, axis) => (
                        d.value().name(),
                        Binding::Lane(self.real(format!("arg{axis}"))),
                    ),
                    Inst::Call(d, key, args) => {
                        let [x, y] = args.map(|a| {
                            let x = v.lane(a);
                            self.read(x);
                            x.real::<D>()
                        });
                        (
                            d.value().name(),
                            Binding::Lane(self.word(self.bindings.invoke(*key, [x, y]))),
                        )
                    }
                };
                values.put(name, value);
            }
        }
        assert!(loops.is_empty() && headers.next().is_none());
        Ok(self.finish())
    }

    /// The selector places the counter first, then the output cursor for a
    /// column sweep or the accumulator lanes for a reduction. Bind the
    /// header parameters to mutable shader locals before entering the loop.
    fn header<'a>(
        &mut self,
        v: &mut Values,
        count: Count,
        mut incoming: impl Iterator<Item = (&'a ValueName, &'a ValueName)> + Clone,
    ) -> Result<Loop, CompileError> {
        let (&param, &first) = incoming.next().expect("loop counter");
        let seeds = || {
            incoming
                .clone()
                .map(|(_, x)| v.lane(x.typed()))
                .collect::<Vec<_>>()
        };
        let (head, idx, state) = match v.get(first) {
            Binding::Lane(x) => {
                let h = self.begin_fold(x, &seeds())?;
                (h.head, Binding::Lane(h.counter), h.state)
            }
            Binding::Index(i) => match incoming.clone().next().map(|(_, x)| v.get(*x)) {
                None => {
                    let (head, counter) = self.begin_sweep(count, i)?;
                    v.put(param, Binding::Index(counter));
                    return Ok(head);
                }
                Some(Binding::Address(Address::Output { row, .. })) => {
                    let h = self.begin_columns(count, row, i)?;
                    v.put(param, Binding::Index(h.counter));
                    v.put(
                        *incoming.next().expect("output cursor").0,
                        Binding::Address(h.state),
                    );
                    return Ok(h.head);
                }
                Some(Binding::Lane(_)) => {
                    let h = self.begin_counted(i, &seeds())?;
                    (h.head, Binding::Index(h.counter), h.state)
                }
                _ => panic!("invalid shader loop state"),
            },
            _ => panic!("invalid shader induction"),
        };
        v.put(param, idx);
        for ((&p, _), x) in incoming.zip(state) {
            v.put(p, Binding::Lane(x))
        }
        Ok(head)
    }
}
