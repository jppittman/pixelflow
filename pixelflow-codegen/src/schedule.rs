//! From a term to a guarded loop nest at the target vector width.
use crate::error::CompileError;
use crate::pass::Pass;
use crate::program::{
    Batches, Collapse, Domain, Factored, FusionBudget, Layout, Lowered, Nest, Own,
    arena_to_schedule,
};
use core::marker::PhantomData;
use pixelflow_ir::arena::{ExprArena, ExprId, UniformDecl, UniformId, UniformIdentity};
use pixelflow_ir::kind::{OpKind, OpSet};
use pixelflow_ir::{ExprData, LatticeShape, Node, PlatformCostVector, Term};

/// The two per-call scalars every collapse reads: where the lattice's sample
/// `(0, 0)` lies, `x0` then `y0`.
///
/// Declared as uniforms by `program::lattice::collapse`, so the arena names
/// them the way it names any per-call scalar and the emitter loads them the
/// way it loads any uniform — once per call, broadcast. What is particular
/// to them is *where*: not in the link's block, whose layout is the
/// caller's, but in a block of their own, the context entry after the
/// link's (see `KernelFn`). One identity
/// per axis for the whole process, minted once, so every arena declares the
/// same two instances and [`origin_slots`] can find them by identity
/// afterwards.
fn origin() -> [UniformDecl; 2] {
    static ORIGIN: std::sync::OnceLock<[UniformDecl; 2]> = std::sync::OnceLock::new();
    *ORIGIN.get_or_init(|| {
        [0.0, 0.0].map(|default| UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(default),
        })
    })
}

/// The uniform slots [`origin`]'s two instances hold in a legalized arena —
/// the two `program::lattice::collapse` declared, which is why they are always
/// present.
fn origin_slots(arena: &ExprArena) -> [UniformId; 2] {
    origin().map(|decl| {
        let slot = arena
            .uniforms()
            .iter()
            .position(|d| d.id == decl.id)
            .unwrap_or_else(|| panic!("a legalized arena declares the origin; this one does not"));
        UniformId(slot as u64)
    })
}

/// `passes::legalize_front`: names and derivatives, before the lattice.
///
/// The front of the chain and the one place a term enters the open phase:
/// `legalize_front` is an arena pass (`pixelflow-ir` owns it), so the term is
/// spliced into an arena of its own here, once, and every stage below
/// works on that.
struct Front<'a, 'm>(PhantomData<Term<'a>>, Batches<'m>);

impl<'a> Pass for Front<'a, '_> {
    type Input = Term<'a>;
    type Output = (ExprArena, ExprId);

    fn run(self, term: Self::Input) -> Result<Self::Output, CompileError> {
        let mut arena = ExprArena::new();
        let root = arena.splice_term(term);
        if matches!(self.1, Batches::Caller(_)) {
            assert!(
                !arena.at(root).descendants().any(|node| matches!(
                    node.get(),
                    ExprData::Apply(_) | ExprData::Op(OpKind::Dwrt)
                )),
                "open application in closed native caller"
            );
            return Ok((arena, root));
        }
        pixelflow_ir::passes::legalize_front(&arena, root).map_err(CompileError::Legalize)
    }
}

/// `passes::legalize_back`: the optional word ops, reads, transcendentals and the
/// value-bound guard, after the lattice.
///
/// `native` is the target's: the optional ops (`Lookup`, `Popcount`,
/// `UAddSat`, `BitMatXor`, `BitMatOr`) it has an instruction for. A `Lookup`
/// keeps its instruction only where its row is the same in every lane, and a
/// nibble product only where its matrix is. Row products may vary by lane. Every
/// other is written in word arithmetic by `legalize_back`.
struct Back {
    native: Native,
}

#[derive(Clone, Copy)]
pub(crate) struct Native {
    pub ops: OpSet,
    pub xor: crate::program::XorLayout,
    pub lowering: pixelflow_ir::passes::LoweringTarget,
    pub fusion: FusionBudget,
    pub costs: PlatformCostVector,
}

impl Native {
    pub(crate) const fn cpu(ops: OpSet, xor: crate::program::XorLayout) -> Self {
        Self {
            ops,
            xor,
            lowering: pixelflow_ir::passes::LoweringTarget::CPU,
            fusion: FusionBudget::UNBOUNDED,
            costs: PlatformCostVector::NEUTRAL,
        }
    }

    pub(crate) const fn with_lowering(
        mut self,
        lowering: pixelflow_ir::passes::LoweringTarget,
    ) -> Self {
        self.lowering = lowering;
        self
    }

    pub(crate) const fn with_fusion(mut self, fusion: FusionBudget) -> Self {
        self.fusion = fusion;
        self
    }

    pub(crate) const fn with_costs(mut self, costs: PlatformCostVector) -> Self {
        self.costs = costs;
        self
    }
}

impl From<OpSet> for Native {
    fn from(ops: OpSet) -> Self {
        Self::cpu(ops, crate::program::XorLayout::Rows)
    }
}

impl Pass for Back {
    type Input = Factored;
    type Output = Factored;

    fn run(self, factored: Self::Input) -> Result<Self::Output, CompileError> {
        let lane = factored.traversal.lane.var();
        let variance = pixelflow_ir::variance::table(factored.arena.dag());
        let keep = |node: Node<'_, ExprData>| {
            let ExprData::Op(op) = *node else {
                return false;
            };
            let kids = node.kids();
            // What must be one table for the whole batch.
            let table = match op {
                OpKind::Lookup => &kids[1..2],
                OpKind::BitMatXor if self.native.xor == crate::program::XorLayout::Nibbles => {
                    &kids[..2]
                }
                OpKind::BitMatOr => &kids[..2],
                _ => &[],
            };
            self.native.ops.contains(op) && table.iter().all(|&n| variance[n].is_invariant_in(lane))
        };
        let (arena, root) =
            self.native
                .lowering
                .legalize_back(&factored.arena, factored.root, &keep);
        Ok(Factored {
            arena,
            root,
            ..factored
        })
    }
}

/// Legalization of a collapse of a lattice of `shape` on a target of
/// `lanes` lanes, which has an instruction for the optional ops in `native`:
/// the kernel comes back spelled through the target's traversal, every op a
/// backend can emit. The traversal sits between the IR's two halves of
/// legalization (`pixelflow_ir::passes`'s module doc for why).
pub(crate) fn legalization<'a>(
    shape: LatticeShape,
    lanes: u32,
    native: impl Into<Native>,
) -> impl Pass<Input = Term<'a>, Output = Factored> {
    legalization_for(
        shape.into(),
        lanes,
        native,
        Batches::Independent(crate::platform_search_model()),
    )
}

fn legalization_for<'a, 'm>(
    grid: crate::program::half::Grid,
    lanes: u32,
    native: impl Into<Native>,
    batches: Batches<'m>,
) -> impl Pass<Input = Term<'a>, Output = Factored> {
    let domain = Domain {
        shape: grid.shape,
        origin: origin(),
        fixed_origin: grid.origin,
    };
    Front(PhantomData, batches)
        .then(Collapse {
            domain,
            lanes,
            batches,
        })
        .then(Back {
            native: native.into(),
        })
}

/// `arena_to_schedule`: a legalized arena to the flat schedule the later
/// stages read.
pub(crate) struct Lower(pub crate::program::XorLayout);

impl Pass for Lower {
    type Input = Factored;
    type Output = Lowered;

    fn run(self, factored: Self::Input) -> Result<Self::Output, CompileError> {
        let Factored {
            arena,
            root,
            traversal,
        } = factored;
        let (schedule, value) =
            arena_to_schedule(&arena, root, origin_slots(&arena), Some(&traversal), self.0);
        Ok(Lowered {
            schedule,
            value,
            traversal,
        })
    }
}

struct BindArguments<'m>(Batches<'m>);
impl Pass for BindArguments<'_> {
    type Input = Lowered;
    type Output = Lowered;
    fn run(self, mut program: Lowered) -> Result<Lowered, CompileError> {
        use crate::program::ScheduledOp;
        if matches!(self.0, Batches::Callee) {
            for def in &mut program.schedule {
                def.op = match def.op {
                    ScheduledOp::Lanes => ScheduledOp::Argument(0),
                    ScheduledOp::Var(b) if b == program.traversal.row => ScheduledOp::Argument(1),
                    _ => continue,
                };
            }
        }
        Ok(program)
    }
}

/// Every target enters selection with the same ownership and arm layout.
/// `native` is as for [`legalization`].
pub(crate) fn schedule<'a>(
    shape: LatticeShape,
    lanes: u32,
    native: impl Into<Native>,
) -> impl Pass<Input = Term<'a>, Output = crate::program::ScopedSchedule<crate::program::Flow>> {
    schedule_for_batches(
        shape,
        lanes,
        native,
        Batches::Independent(crate::platform_search_model()),
    )
}

pub(crate) fn schedule_for_batches<'a, 'm>(
    grid: impl Into<crate::program::half::Grid>,
    lanes: u32,
    native: impl Into<Native>,
    batches: Batches<'m>,
) -> impl Pass<Input = Term<'a>, Output = crate::program::ScopedSchedule<crate::program::Flow>> {
    let native = native.into();
    legalization_for(grid.into(), lanes, native, batches)
        .then(Lower(native.xor))
        .then(BindArguments(batches))
        .then(Nest::new(native.fusion).with_costs(native.costs))
        .then(Own)
        .then(Layout)
}
