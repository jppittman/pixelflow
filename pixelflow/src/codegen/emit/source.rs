//! A thread's selected instructions. Device compilers allocate the virtual values.
use super::shader::Syntax;
use super::*;
use crate::codegen::selection::LaneOp as Op;
use build::{Builder, Def};

pub(super) struct Source<L>(PhantomData<L>);

pub(super) enum Inst<S: Stage> {
    Lane(S::Write<Vector>, Op<S::Read<Vector>, S::Read<Pointer>>),
    Load(S::Write<Vector>, S::Read<Pointer>, S::Read<Integer>),
    Context(S::Write<Pointer>, S::Read<Pointer>, u64),
    Index(S::Write<Integer>, u32),
    Advance(S::Write<Integer>, S::Read<Integer>, u32),
    Coordinate(S::Write<Vector>, S::Read<Integer>),
    Address(S::Write<Pointer>, S::Read<Integer>, S::Read<Integer>),
    Store(
        S::Write<Pointer>,
        S::Read<Pointer>,
        Vec<S::Read<Vector>>,
        u32,
    ),
    Jump(S::Target),
    Branch(S::Read<Vector>, IfArm, S::Target, S::Target),
    Repeat(S::Read<Integer>, S::Read<Integer>, S::Target, S::Target),
    Call(S::Write<Vector>, u64, [S::Read<Vector>; 2]),
    Argument(S::Write<Vector>, u8),
}

fn define<B: IsaBackend<Inst<Selected> = Inst<Selected>>, C: Class>(
    b: &mut Builder<B>,
    inst: impl FnOnce(Def<C>) -> Inst<Selected>,
) -> Value<C> {
    let dst = b.def();
    let value = dst.value();
    b.push(inst(dst));
    value
}
fn next(label: Label) -> Target {
    Target {
        label,
        args: Vec::new(),
    }
}
impl<L: Syntax> IsaBackend for Source<L> {
    type Inst<S: Stage> = Inst<S>;
    type Constant = core::convert::Infallible;
    type Anchors = ();
    type Lane = Value<Vector>;
    const POOL_REACH: u64 = 0;
    const COLUMN_FACTORS: &'static [u32] = &[1];
    const NATIVE: OpSet = L::NATIVE;
    fn load_batch(
        b: &mut Builder<Self>,
        base: Value<Pointer>,
        index: Value<Integer>,
    ) -> Self::Lane {
        define(b, |d| Inst::Load(d, base, index))
    }
    fn lane(b: &mut Builder<Self>, op: LaneOp<Self::Lane>) -> Result<Self::Lane, CompileError> {
        Ok(define(b, |d| Inst::Lane(d, op)))
    }
    fn materialize(_: &mut Builder<Self>, v: Self::Lane) -> Result<ValueName, CompileError> {
        Ok(v.name())
    }
    fn param_lane(v: ValueName) -> Self::Lane {
        v.typed()
    }
    fn call(
        b: &mut Builder<Self>,
        callee: Callee,
        point: [Self::Lane; 2],
    ) -> Result<Self::Lane, CompileError> {
        Ok(define(b, |d| Inst::Call(d, callee.symbol, point)))
    }
    fn argument(b: &mut Builder<Self>, _: Value<Pointer>, axis: u8) -> Self::Lane {
        define(b, |d| Inst::Argument(d, axis))
    }
    fn context(
        b: &mut Builder<Self>,
        ctx: Value<Pointer>,
        slot: u64,
    ) -> Result<Value<Pointer>, CompileError> {
        Ok(define(b, |d| Inst::Context(d, ctx, slot)))
    }
    fn index(b: &mut Builder<Self>, v: u32) -> Value<Integer> {
        define(b, |d| Inst::Index(d, v))
    }
    fn coordinate(b: &mut Builder<Self>, i: Value<Integer>) -> Self::Lane {
        define(b, |d| Inst::Coordinate(d, i))
    }
    fn advance(b: &mut Builder<Self>, i: Value<Integer>, stride: u32) -> Value<Integer> {
        define(b, |d| Inst::Advance(d, i, stride))
    }
    fn repeat(b: &mut Builder<Self>, remaining: core::ops::Range<Value<Integer>>, edges: Edges) {
        let core::ops::Range { start: i, end } = remaining;
        b.push(Inst::Repeat(i, end, edges.taken, next(edges.next)))
    }
    fn address(b: &mut Builder<Self>, _: Value<Pointer>, cell: Cell) -> Value<Pointer> {
        define(b, |d| Inst::Address(d, cell.row, cell.col))
    }
    fn store(
        b: &mut Builder<Self>,
        super::Store {
            base,
            value: v,
            lanes,
        }: super::Store<&[Self::Lane]>,
    ) -> Result<Value<Pointer>, CompileError> {
        Ok(define(b, |d| Inst::Store(d, base, v.to_vec(), lanes)))
    }
    fn branch(b: &mut Builder<Self>, test: Test<Self>, edges: Edges) -> Result<(), CompileError> {
        b.push(Inst::Branch(
            test.cond,
            test.dead,
            edges.taken,
            next(edges.next),
        ));
        Ok(())
    }
    fn jump(b: &mut Builder<Self>, to: Target, fallthrough: Label) {
        assert_eq!(to.label, fallthrough);
        b.push(Inst::Jump(to))
    }
    fn enter(_: &mut Builder<Self>) {}
    fn ret(_: &mut Builder<Self>) {}
    fn rematerializable(_: &Inst<Selected>) -> bool {
        false
    }
    fn walk<T: Stage>(inst: &Inst<Selected>, f: &mut impl Rebind<T>) -> Inst<T> {
        use Inst::*;
        match inst {
            Lane(d, op) => Lane(f.write(d), op.map(f, |f, v| f.read(v), |f, p| f.read(p))),
            Load(d, p, i) => Load(f.write(d), f.read(*p), f.read(*i)),
            Context(d, p, s) => Context(f.write(d), f.read(*p), *s),
            Index(d, i) => Index(f.write(d), *i),
            Advance(d, i, n) => Advance(f.write(d), f.read(*i), *n),
            Coordinate(d, i) => Coordinate(f.write(d), f.read(*i)),
            Address(d, r, c) => Address(f.write(d), f.read(*r), f.read(*c)),
            Store(d, p, v, n) => Store(
                f.write(d),
                f.read(*p),
                v.iter().map(|x| f.read(*x)).collect(),
                *n,
            ),
            Jump(t) => Jump(f.target(t)),
            Branch(c, a, t, n) => Branch(f.read(*c), *a, f.target(t), f.target(n)),
            Repeat(i, e, t, n) => Repeat(f.read(*i), f.read(*e), f.target(t), f.target(n)),
            Call(d, k, v) => Call(f.write(d), *k, v.map(|x| f.read(x))),
            Argument(d, a) => Argument(f.write(d), *a),
        }
    }
}
