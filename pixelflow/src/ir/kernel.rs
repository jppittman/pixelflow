//! `Kernel` — the language's runtime value.
//!
//! A `Kernel` is a handle to a term: its graph, laid out as a
//! [`Rooted`], with its declarations. It is the value the front
//! end (the `kernel!` macro) produces and the thing consumers compose — `sum`,
//! `at`, `select`, arithmetic — and read through [`Kernel::term`]; it has no
//! arena form (docs/compiler/2026-12-14-one-term-two-phases.md). This is the
//! authoring surface. The type parameter carries the result contract.
//! The target chooses a representation from the certified alternatives.
//!
//! Composition shares: a combinator holds its operands by handle and builds
//! one node, so building a kernel costs its size, never the square of it. The
//! term is laid out as one graph the first time something reads it, and once
//! (docs/language/2026-12-14-composition-shares.md). Values are immutable and
//! cheaply cloned (`Arc`).

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::ir::arena::{
    Axis, BufferDecl, BufferIdentity, ExprArena, ExprId, FoldTerms, IndexSpaceFull, Parameter,
    UniformDecl, UniformIdentity,
};
use crate::ir::dag::{Builder, Dag, Id, Node, Rooted};
use crate::ir::expr::{
    Environment, ExprData, arena_of, copy_subgraph, layout_of, splice, substitute_vars,
};
use crate::ir::fold::{Binder, Bound, BoundEnd, BoundRefusal, Chain, Fold, Monoid, Placeholder};
use crate::ir::kind::OpKind;
use crate::ir::library::{self, Terms};
use crate::ir::lit::Lit;
use crate::ir::shift::ShiftCount;

/// The next construction-scope identity. These identities never enter `Var`'s
/// finite namespace and are never reissued, so a value kept past its closure
/// cannot become the index of a later fold.
static NEXT_PLACEHOLDER: AtomicU64 = AtomicU64::new(Placeholder::COUNT as u64);

/// The owned identity of one binder construction scope.
struct BinderScope {
    placeholder: Placeholder,
}

impl BinderScope {
    fn enter() -> Self {
        let identity = NEXT_PLACEHOLDER
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .unwrap_or_else(|_| panic!("kernel fold-index identity space exhausted"));
        Self {
            placeholder: Placeholder::from_identity(identity),
        }
    }
}

/// A named scalar argument of a kernel: the JIT tier's spelling of a
/// builder's struct field.
///
/// Creating one mints an identity; the handle is the only way to set the
/// value later, so a kernel's arguments are exactly the handles its author
/// kept. It composes as a leaf ([`Uniform::kernel`]); the value is invariant
/// across the lattice and unknown until the call, so the compiler hoists
/// everything that depends only on it into the per-call prologue and never
/// folds it. (A `kernel!` entry's parameters are uniforms too, declared by
/// its expansion and bound by position rather than through a handle.)
///
/// Two handles from two `new` calls are two arguments, even with equal
/// defaults; one handle read from twenty places is one argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Uniform {
    decl: UniformDecl,
}

impl From<Uniform> for UniformIdentity {
    fn from(input: Uniform) -> Self {
        input.identity()
    }
}

impl From<&Kernel> for UniformIdentity {
    fn from(input: &Kernel) -> Self {
        input.input_id()
    }
}

impl Uniform {
    /// A new argument, holding `default` until a block binds it.
    ///
    /// # Panics
    ///
    /// Panics if `default` is NaN or infinite.
    #[must_use]
    #[track_caller]
    pub fn new(default: f32) -> Self {
        let id = UniformIdentity::mint();
        let default = id
            .admit(default)
            .unwrap_or_else(|refused| panic!("{refused}"));
        Self {
            decl: UniformDecl {
                id,
                default: Some(default),
            },
        }
    }

    /// A new argument with no value: a program that reads it refuses to run
    /// until it is bound, naming `parameter`
    /// ([`OpenArguments`](crate::ir::OpenArguments)).
    ///
    /// # Panics
    ///
    /// Panics if `parameter` is a schedule parameter rather than a frame
    /// uniform (`docs/language/2026-12-23-schedule-parameters.md`).
    #[must_use]
    pub fn open(parameter: &'static Parameter) -> Self {
        assert_eq!(
            parameter.stage,
            crate::ir::arena::BindingStage::Frame,
            "Uniform::open requires a Frame-stage Parameter; use ScheduleParam::open for Schedule-stage parameters"
        );
        Self {
            decl: UniformDecl {
                id: UniformIdentity::of(parameter),
                default: None,
            },
        }
    }

    /// The binding stage of this uniform ([`BindingStage::Frame`](crate::ir::arena::BindingStage::Frame)).
    #[must_use]
    pub fn stage(self) -> crate::ir::arena::BindingStage {
        self.decl.id.stage()
    }

    /// The declaration this handle carries into every arena that reads it.
    #[must_use]
    pub fn decl(self) -> UniformDecl {
        self.decl
    }

    /// Which argument this is.
    #[must_use]
    pub fn identity(self) -> UniformIdentity {
        self.decl.id
    }

    /// The value the kernel holds for this argument when nothing binds it, or
    /// `None` when it must be bound.
    #[must_use]
    pub fn default_value(self) -> Option<f32> {
        self.decl.default
    }

    /// The leaf, as a fragment: composes like any [`Kernel`].
    #[must_use]
    pub fn kernel(self) -> Kernel {
        let mut b = Builder::new();
        let mut env = Environment::new();
        let slot = env.slot_for_uniform(self.decl);
        let r = b.push_uniform(slot);
        Kernel::wrap(b.finish(&[r]), env, BTreeMap::new())
    }
}

/// A count parameter supplied at setup / schedule time and held fixed for
/// one plan (`docs/language/2026-12-23-schedule-parameters.md`).
///
/// Distinct from a per-frame [`Uniform`]: a `ScheduleParam` has binding stage
/// [`BindingStage::Schedule`](crate::ir::arena::BindingStage::Schedule)
/// (domain `0..=Fold::EXACT_BOUND`), may bound a fold
/// ([`Kernel::over_schedule`]), and cannot be written through a frame's
/// [`UniformBlock::set`](crate::UniformBlock::set). A frame
/// [`Uniform`] has binding stage `Frame` and cannot silently stand in for a
/// schedule count.
///
/// Two handles from two `new` calls are two distinct schedule parameters,
/// even with equal defaults; repeating one handle shares its slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ScheduleParam {
    decl: UniformDecl,
}

impl ScheduleParam {
    /// A new schedule parameter holding `default` until bound at setup /
    /// reschedule time.
    ///
    /// # Panics
    ///
    /// Panics if `default` exceeds `Fold::EXACT_BOUND` (`2²⁴`).
    #[must_use]
    #[track_caller]
    pub fn new(default: u32) -> Self {
        assert!(
            u64::from(default) <= Fold::EXACT_BOUND,
            "schedule parameter default {default} exceeds exact fold bound ({})",
            Fold::EXACT_BOUND
        );
        let id = UniformIdentity::mint_schedule();
        let default = id
            .admit(default as f32)
            .unwrap_or_else(|refused| panic!("{refused}"));
        Self {
            decl: UniformDecl {
                id,
                default: Some(default),
            },
        }
    }

    /// A new schedule parameter with no default value: must be bound before
    /// execution.
    ///
    /// # Panics
    ///
    /// Panics if `parameter.stage` is not `BindingStage::Schedule`.
    #[must_use]
    pub fn open(parameter: &'static Parameter) -> Self {
        assert_eq!(
            parameter.stage,
            crate::ir::arena::BindingStage::Schedule,
            "ScheduleParam::open requires a Schedule-stage Parameter"
        );
        Self {
            decl: UniformDecl {
                id: UniformIdentity::of(parameter),
                default: None,
            },
        }
    }

    /// The declaration this handle carries into every arena that reads it.
    #[must_use]
    pub fn decl(self) -> UniformDecl {
        self.decl
    }

    /// Which schedule parameter this is.
    #[must_use]
    pub fn identity(self) -> UniformIdentity {
        self.decl.id
    }

    /// The binding stage of this parameter ([`BindingStage::Schedule`](crate::ir::arena::BindingStage::Schedule)).
    #[must_use]
    pub fn stage(self) -> crate::ir::arena::BindingStage {
        self.decl.id.stage()
    }

    /// The default count this schedule parameter holds when nothing binds it,
    /// or `None` when it must be bound explicitly.
    #[must_use]
    pub fn default_value(self) -> Option<u32> {
        self.decl.default.map(|v| v as u32)
    }

    /// The leaf, as a fragment: may be read in ordinary arithmetic as well as
    /// in a fold bound (`docs/language/2026-12-23-schedule-parameters.md`).
    #[must_use]
    pub fn kernel(self) -> Kernel {
        let mut b = Builder::new();
        let mut env = Environment::new();
        let slot = env.slot_for_uniform(self.decl);
        let r = b.push_uniform(slot);
        Kernel::wrap(b.finish(&[r]), env, BTreeMap::new())
    }
}

/// A loop bound known at build or schedule time: either a static literal count
/// or a [`ScheduleParam`] fixed for the life of a plan.
///
/// A per-frame [`Uniform`] is deliberately unrepresentable here
/// (`docs/language/2026-12-23-schedule-parameters.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScheduleBound {
    /// Fixed at Rust / AOT build time.
    Static(u32),
    /// Fixed for one scheduled plan.
    Param(ScheduleParam),
}

impl From<u32> for ScheduleBound {
    fn from(count: u32) -> Self {
        Self::Static(count)
    }
}

impl From<ScheduleParam> for ScheduleBound {
    fn from(param: ScheduleParam) -> Self {
        Self::Param(param)
    }
}

/// A half-open loop range `[lo, hi)` whose bounds are known at static or
/// schedule time (`docs/language/2026-12-23-schedule-parameters.md`).
///
/// A per-frame [`Uniform`] is deliberately unrepresentable as either endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ScheduleRange {
    /// Inclusive lower bound.
    pub lo: ScheduleBound,
    /// Exclusive upper bound.
    pub hi: ScheduleBound,
}

impl ScheduleRange {
    /// The half-open range `[lo, hi)`.
    #[must_use]
    pub fn new(lo: impl Into<ScheduleBound>, hi: impl Into<ScheduleBound>) -> Self {
        Self {
            lo: lo.into(),
            hi: hi.into(),
        }
    }
}

impl From<ScheduleParam> for ScheduleRange {
    fn from(hi: ScheduleParam) -> Self {
        Self::new(0u32, hi)
    }
}

/// A composed expression fragment: the front-end value.
pub struct Kernel<T = Real, const N: usize = 2, Body = Arc<KernelData>> {
    pub(crate) inner: Body,
    result: core::marker::PhantomData<fn() -> T>,
}

/// A real-valued field, with representation selected during lowering.
pub enum Real {}

/// Exact bitwise algebra of a word. Storage is chosen by the destination.
pub enum Word {}

/// The value set named by a scalar refinement in `kernel!`.
pub trait Refinement {
    /// Inclusive limits of the result in its declared algebra.
    const DOMAIN: crate::ir::requirement::Interval;
}

impl<T: Refinement> Kernel<T> {
    /// Construction hook for a bounded entry emitted by `kernel!`.
    #[doc(hidden)]
    pub fn certified(field: Kernel) -> Self {
        let ExprData::Precision(proof) = field.root().get() else {
            panic!("refined entry has no precision proof");
        };
        assert_eq!(
            proof.output,
            Some(T::DOMAIN),
            "refined entry has a different result domain"
        );
        field.typed()
    }

    /// Forget the name when arithmetic widens the range. The term retains its proof.
    #[must_use]
    pub fn real(&self) -> Kernel {
        self.expression()
    }
}

/// Storage algebra for a result. Refinements retain their type up to lowering.
#[doc(hidden)]
pub trait Output {
    type Algebra;
}
impl Output for Real {
    type Algebra = Real;
}
impl Output for Word {
    type Algebra = Word;
}
impl<T: Refinement> Output for T {
    type Algebra = Real;
}

impl<T, const N: usize, D> Kernel<T, N, D> {
    pub(crate) fn from_body(inner: D) -> Self {
        Self {
            inner,
            result: core::marker::PhantomData,
        }
    }
}

/// Precomposition acts pointwise on products.
#[doc(hidden)]
pub trait Pullback<const N: usize> {
    fn precompose(&self, args: [Kernel; N]) -> Self;
}
impl<T, const N: usize, D: Pullback<N>> Kernel<T, N, D> {
    /// Substitute one actual per domain coordinate. The result contract is preserved.
    #[must_use]
    pub fn at(&self, inputs: [impl Into<Kernel>; N]) -> Kernel<T, 2, D> {
        Kernel::from_body(self.inner.precompose(inputs.map(Into::into)))
    }
}
impl<const N: usize> Pullback<N> for Arc<KernelData> {
    fn precompose(&self, args: [Kernel; N]) -> Self {
        let field = Kernel::<Real> {
            inner: self.clone(),
            result: core::marker::PhantomData,
        };
        let Some(ports) = &self.ports else {
            let [x, y] = args.as_slice() else {
                unreachable!("coordinate domain")
            };
            return field.pullback(x, y).inner;
        };
        let mut dst = ExprArena::new();
        let mut tables = field.inner.buffers.clone();
        let actual = args.each_ref().map(|arg| {
            merge_buffer_data(&mut tables, &arg.inner.buffers);
            for decl in arg.uniforms() {
                dst.declare_uniform(*decl);
            }
            for decl in arg.buffers() {
                dst.declare_buffer(*decl);
            }
            if arg.root().free_index().is_some()
                || arg.root().children().len() == 0
                || arg
                    .dag()
                    .iter()
                    .any(|n| matches!(*n, ExprData::Op(OpKind::Dwrt)))
            {
                dst.splice_term(arg.term())
            } else {
                dst.push_ref(arg.intern_code())
            }
        });
        let root = ports.apply(&mut dst, &actual);
        let mut result = Kernel::from_parts_carrying(dst, root, tables);
        Arc::get_mut(&mut result.inner).expect("fresh application").arguments =
            products(core::iter::once(&field).chain(args.iter()));
        result.inner
    }
}

impl<T, const N: usize, Body: Clone> Clone for Kernel<T, N, Body> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            result: core::marker::PhantomData,
        }
    }
}

impl<T> Kernel<T> {
    /// Declare the product supplied by each snapshot in source order.
    /// Spatial extents are supplied by the scheduler. Unused inputs retain
    /// their source positions even when the linker eliminates their reads.
    /// Initialized arguments outside the product are captures of this instance.
    /// An open argument must have a source in the product.
    #[must_use]
    pub fn arguments<const D: usize>(
        self,
        fields: &[Kernel],
        axes: [ScheduleParam; D],
        tables: &[super::discrete::DiscreteParam],
    ) -> Self {
        assert!(D <= 2, "a frame has at most two axes");
        let mut field = self.expression();
        drop(self);
        assert!(
            field.inner.ports.is_none(),
            "apply formal arguments before declaring a snapshot"
        );
        let declared: std::collections::HashMap<_, _> = fields
            .iter()
            .enumerate()
            .map(|(i, k)| (k.input_id(), ScalarSource::Field(i)))
            .chain(
                axes.into_iter()
                    .enumerate()
                    .map(|(i, p)| (p.identity(), ScalarSource::Axis(i))),
            )
            .collect();
        assert_eq!(declared.len(), fields.len() + D, "duplicate snapshot input");
        let layout = ArgumentLayout {
            arity: fields.len(),
            table_count: tables.len(),
            scalars: field
                .link_signature()
                .expanded
                .uniforms
                .iter()
                .map(|d| match declared.get(&d.id) {
                    Some(&source) => source,
                    None => ScalarSource::Capture(
                        d.default
                            .unwrap_or_else(|| panic!("undeclared scalar input {}", d.id))
                            .to_bits(),
                    ),
                })
                .collect(),
            tables: field
                .discrete_inputs()
                .iter()
                .map(|p| {
                    tables
                        .iter()
                        .position(|d| d == p)
                        .expect("undeclared discrete input")
                })
                .collect(),
        };
        if Arc::get_mut(&mut field.inner).is_none() {
            field = field.with_bindings(&BTreeMap::new());
        }
        field.set_product(layout);
        field.typed()
    }

    /// Restore constant planes emitted with a static kernel, in ABI order.
    #[doc(hidden)]
    pub fn with_static_inputs(
        self,
        planes: &[(usize, &[u8])],
        arity: usize,
        table_count: usize,
        scalars: &[ScalarSource],
        tables: &[usize],
    ) -> Self {
        let field = self.expression();
        let mut bindings = BTreeMap::new();
        for &(slot, bytes) in planes {
            let decl = field.link_signature().expanded.buffers[slot];
            assert_eq!(
                bytes.len() as u64,
                4 * u64::from(decl.width) * u64::from(decl.height),
                "invalid linked plane"
            );
            let data: Arc<[f32]> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().expect("sample width")))
                .collect();
            assert!(
                bindings.insert(decl.id, data).is_none(),
                "duplicate linked plane"
            );
        }
        let mut imported = field.with_bindings(&bindings);
        assert_eq!(
            imported.uniforms().len(),
            scalars.len(),
            "invalid scalar projection"
        );
        assert_eq!(
            imported.discrete_inputs().len(),
            tables.len(),
            "invalid table projection"
        );
        imported.set_product(ArgumentLayout {
            arity,
            table_count,
            scalars: scalars.to_vec(),
            tables: tables.to_vec(),
        });
        imported.typed()
    }

    fn typed<U>(self) -> Kernel<U> {
        Kernel {
            inner: self.inner,
            result: core::marker::PhantomData,
        }
    }

    pub(crate) fn expression(&self) -> Kernel {
        self.clone().typed()
    }

    /// Name a definition while retaining its result contract.
    #[must_use]
    pub fn by_ref(&self) -> Self {
        self.expression().reference_field().typed()
    }

    /// Resolve definitions while retaining the result contract.
    #[must_use]
    pub fn linked(&self) -> Self {
        self.expression().resolve_field().typed()
    }
}

impl From<f32> for Kernel {
    fn from(value: f32) -> Self {
        Self::constant(value)
    }
}

impl<T> From<&Kernel<T>> for Kernel<T> {
    fn from(field: &Kernel<T>) -> Self {
        field.clone()
    }
}

/// Shape-independent identity and slot order of a linked kernel.
pub struct LinkSignature {
    /// Expanded graph bytes and the declarations in their ABI order.
    pub expanded: crate::ir::key::Canonical,
    /// Whether a reduction is reachable through any linked precision alternative.
    pub has_reductions: bool,
    /// Call boundaries that can change extraction even for identical expansions.
    pub composition: Option<Vec<u8>>,
}

/// Per-instance scalar sources in the linked signature's slot order.
/// Captures use bits so that signed zero and NaN payloads survive emission.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarSource {
    Field(usize),
    Axis(usize),
    Capture(u32),
}

/// A projection of the source arguments into the linked instance. Positions
/// are relative to the source product, never byte offsets or process IDs.
#[derive(Debug, Clone)]
pub(crate) struct ArgumentLayout {
    pub(crate) arity: usize,
    pub(crate) table_count: usize,
    pub(crate) scalars: Vec<ScalarSource>,
    pub(crate) tables: Vec<usize>,
}

// A snapshot belongs to an instance. Two placements of one instance
// share it, while two imports of the same code have independent products.
type Products = Arc<[Arc<Product>]>;

struct Product {
    layout: ArgumentLayout,
    scalars: Vec<UniformIdentity>,
    tables: Vec<super::discrete::DiscreteParam>,
}

fn products<'a>(fields: impl IntoIterator<Item = &'a Kernel>) -> Option<Products> {
    let mut parts = fields.into_iter().filter_map(|k| k.inner.arguments.as_ref());
    let first = parts.next()?;
    let mut result = first.clone();
    for part in parts {
        if Arc::ptr_eq(part, &result) { continue; }
        let extra = part.iter().filter(|x| !result.iter().any(|y| Arc::ptr_eq(x,y)));
        result = result.iter().chain(extra).cloned().collect();
    }
    Some(result)
}

#[doc(hidden)]
pub struct KernelData {
    arguments: Option<Products>,
    ports: Option<alloc::boxed::Box<crate::ir::variance::Residual<ExprArena>>>,
    signature: std::sync::OnceLock<alloc::boxed::Box<LinkSignature>>,
    operations: std::sync::OnceLock<alloc::boxed::Box<crate::ir::operations::OperationSummary>>,
    built: Built,
    /// The term as one graph: given for a [`Built::Piece`], laid out from the
    /// operands for a [`Built::Apply`], sliced from the shared layout for a
    /// [`Built::Projection`] (docs/language/2026-12-14-composition-shares.md).
    layout: Memo<Rooted<ExprData>>,
    /// Every declaration the term makes, in positional order: the receiver's,
    /// then each operand's in turn. Merged when the kernel is built, so the
    /// layout only assigns slots.
    env: Environment,
    /// Tabulations this kernel carries, by the [`BufferIdentity`] each was
    /// seeded under — the data travelling with the value, so a consumer
    /// never carries a binding beside the kernel that needs it
    /// (docs/language/2026-09-09-composition-is-linking.md §6). `Arc<[f32]>`,
    /// not `Arc<Vec<f32>>`: the tabulation is immutable once seeded, so the
    /// `Vec` header is a wasted indirection, and every combinator below
    /// merges two of these by cloning the `Arc` — a refcount bump, never a
    /// deep copy.
    buffers: BTreeMap<BufferIdentity, Arc<[f32]>>,
}

/// What a kernel is built as (docs/language/2026-12-14-composition-shares.md).
enum Built {
    /// A graph built in one piece — a leaf, a closed fold, a warp, an adopted
    /// arena — held in the kernel's layout.
    Piece,
    /// A linked extraction can go straight to scheduling and emission.
    Extracted,
    /// One result of a graph shared by several outputs. Only demanded
    /// projections acquire a scalar layout.
    Projection(Arc<Rooted<ExprData>>, usize),
    /// An operation over kernels, held by handle: building one walks no
    /// operand, and one operand used twice is one subterm.
    Apply(OpKind, Vec<Kernel>),
}

impl Drop for KernelData {
    /// A chain of thirty thousand `add`s is a kernel, and dropping it the
    /// default way recurses once per link. Unlink it onto a heap stack.
    fn drop(&mut self) {
        let Built::Apply(_, operands) = &mut self.built else {
            return;
        };
        let mut unlinked = core::mem::take(operands);
        while let Some(kernel) = unlinked.pop() {
            let Some(mut data) = Arc::into_inner(kernel.inner) else {
                continue;
            };
            if let Built::Apply(_, operands) = &mut data.built {
                unlinked.append(operands);
            }
        }
    }
}

/// A value derived from a kernel's term, built on first demand and once.
///
/// The same lazy path with and without `std`: `once_cell`'s `OnceBox`
/// publishes the value with one atomic compare-and-swap, so it needs atomics
/// and an allocator, not a lock. Two threads racing on an unbuilt cell may
/// both build it — the value is a pure function of the term, so either is
/// the value — and the loser's is dropped. A build that panics publishes
/// nothing, so the next reader builds it again rather than finding the cell
/// stranded.
struct Memo<T>(once_cell::race::OnceBox<T>);

impl<T> Memo<T> {
    fn empty() -> Self {
        Self(once_cell::race::OnceBox::new())
    }

    fn built(value: T) -> Self {
        Self(once_cell::race::OnceBox::with_value(
            alloc::boxed::Box::new(value),
        ))
    }

    fn get(&self, build: impl FnOnce() -> T) -> &T {
        self.0.get_or_init(|| alloc::boxed::Box::new(build()))
    }

    fn peek(&self) -> Option<&T> {
        self.0.get()
    }

    #[cfg(test)]
    fn is_built(&self) -> bool {
        self.0.get().is_some()
    }
}

pub(crate) struct KernelHeapMeasure {
    seen_kernels: std::collections::HashSet<usize>,
    seen_rooted: std::collections::HashSet<usize>,
    seen_buffers: std::collections::HashSet<usize>,
    pub(crate) kernel_bytes: usize,
    pub(crate) buffer_bytes: usize,
}

impl KernelHeapMeasure {
    pub(crate) fn new() -> Self {
        Self {
            seen_kernels: std::collections::HashSet::new(),
            seen_rooted: std::collections::HashSet::new(),
            seen_buffers: std::collections::HashSet::new(),
            kernel_bytes: 0,
            buffer_bytes: 0,
        }
    }

    pub(crate) fn add(&mut self, root: &Kernel) {
        let mut stack = alloc::vec![root];
        while let Some(k) = stack.pop() {
            let ptr = Arc::as_ptr(&k.inner) as usize;
            if !self.seen_kernels.insert(ptr) {
                continue;
            }
            let data = &*k.inner;
            self.kernel_bytes += core::mem::size_of::<KernelData>()
                + data.env.buffers.heap_bytes()
                + data.env.uniforms.heap_bytes();
            if let Some(layout) = data.layout.peek() {
                self.kernel_bytes += core::mem::size_of::<Rooted<ExprData>>() + layout.heap_bytes();
            }
            if let Some(profile) = data.operations.get() {
                self.kernel_bytes +=
                    core::mem::size_of::<crate::ir::operations::OperationSummary>()
                        + profile.heap_bytes();
            }
            if let Some(sig) = data.signature.get() {
                self.kernel_bytes += core::mem::size_of::<LinkSignature>()
                    + sig.expanded.heap_bytes()
                    + sig.composition.as_ref().map_or(0, Vec::capacity);
            }
            for buf in data.buffers.values() {
                let bptr = buf.as_ptr() as usize;
                if self.seen_buffers.insert(bptr) {
                    self.buffer_bytes += buf.len() * core::mem::size_of::<f32>();
                }
            }
            match &data.built {
                Built::Piece | Built::Extracted => {}
                Built::Projection(rooted, _) => {
                    let rptr = Arc::as_ptr(rooted) as usize;
                    if self.seen_rooted.insert(rptr) {
                        self.kernel_bytes +=
                            core::mem::size_of::<Rooted<ExprData>>() + rooted.heap_bytes();
                    }
                }
                Built::Apply(_, operands) => {
                    self.kernel_bytes += operands.capacity() * core::mem::size_of::<Kernel>();
                    for op in operands {
                        stack.push(op);
                    }
                }
            }
        }
    }
}

/// `op` over `operands` as one graph declaring `env`: each operand laid out
/// once however often it recurs, by an iterative walk so a deep chain cannot
/// overflow the stack.
///
/// # Panics
///
/// Panics if an operand declares something `env` does not: the declarations
/// are merged when an `Apply` is built, and laying out only assigns slots.
fn lay_out(op: OpKind, operands: &[Kernel], env: &Environment) -> Rooted<ExprData> {
    let mut b = Builder::new();
    let mut slots = env.clone();
    let mut placed: BTreeMap<*const KernelData, Id> = BTreeMap::new();
    let mut stack: Vec<(&Kernel, bool)> = operands.iter().rev().map(|k| (k, false)).collect();
    while let Some((kernel, expanded)) = stack.pop() {
        let at = Arc::as_ptr(&kernel.inner);
        if placed.contains_key(&at) {
            continue;
        }
        let id = match &kernel.inner.built {
            Built::Piece | Built::Extracted | Built::Projection(..) => {
                splice(&mut b, &mut slots, kernel.root(), &kernel.inner.env)
            }
            Built::Apply(op, operands) if expanded => {
                let children: Vec<Id> = operands
                    .iter()
                    .map(|k| placed[&Arc::as_ptr(&k.inner)])
                    .collect();
                b.push_nary(*op, &children)
            }
            Built::Apply(_, operands) => {
                stack.push((kernel, true));
                stack.extend(operands.iter().rev().map(|k| (k, false)));
                continue;
            }
        };
        placed.insert(at, id);
    }
    // `slot_for_*` only ever appends, so a length that grew is a declaration
    // the merge missed. (Lengths, not `==`: a uniform's default may be NaN.)
    assert!(
        slots.buffers.len() == env.buffers.len() && slots.uniforms.len() == env.uniforms.len(),
        "Kernel: an operand declares {} buffers and {} uniforms the composite never merged",
        slots.buffers.len() - env.buffers.len(),
        slots.uniforms.len() - env.uniforms.len(),
    );
    let children: Vec<Id> = operands
        .iter()
        .map(|k| placed[&Arc::as_ptr(&k.inner)])
        .collect();
    let root = b.push_nary(op, &children);
    b.finish(&[root])
}

/// Merge `other`'s tabulations into `base`. An identity new to `base` is
/// inserted (a refcount clone of the `Arc`, never the data); an identity
/// already present must name the very same tabulation — two kernels
/// composed under one `BufferIdentity` are, by construction
/// (`BufferIdentity::mint`'s doc), reads of the very same buffer, so a
/// pointer that disagrees is a programming error to fail loudly on, not a
/// pair of tabulations to silently pick between.
fn merge_buffer_data(
    base: &mut BTreeMap<BufferIdentity, Arc<[f32]>>,
    other: &BTreeMap<BufferIdentity, Arc<[f32]>>,
) {
    for (id, data) in other {
        match base.get(id) {
            Some(existing) => assert!(
                Arc::ptr_eq(existing, data),
                "Kernel: {id:?} names two different tabulations"
            ),
            None => {
                base.insert(*id, Arc::clone(data));
            }
        }
    }
}

/// Kernel values as a place to build [`library`] terms: a node is a
/// `Kernel`, built as every combinator builds one — one node over its
/// operands — so a composite built through the one definition lays out as
/// the combinators always do.
struct Values;

impl library::sealed::Sealed for Values {}

impl Terms for Values {
    type Term = Kernel;

    fn constant(&mut self, value: f32) -> Kernel {
        Kernel::constant(value)
    }

    fn unary(&mut self, op: OpKind, operand: Kernel) -> Kernel {
        operand.map(op)
    }

    fn binary(&mut self, op: OpKind, [a, b]: [Kernel; 2]) -> Kernel {
        a.combine(&b, op)
    }

    fn ternary(&mut self, op: OpKind, [a, b, c]: [Kernel; 3]) -> Kernel {
        a.combine3(&b, &c, op)
    }
}

impl Kernel {
    pub(crate) fn from_extraction(arena: ExprArena, root: ExprId) -> Self {
        let mut result = Self::from_parts(arena, root);
        Arc::get_mut(&mut result.inner)
            .expect("new extraction")
            .built = Built::Extracted;
        result
    }

    pub(crate) fn is_extracted(&self) -> bool {
        matches!(self.inner.built, Built::Extracted)
    }

    fn wrap(
        rooted: Rooted<ExprData>,
        env: Environment,
        buffers: BTreeMap<BufferIdentity, Arc<[f32]>>,
    ) -> Self {
        Self {
            result: core::marker::PhantomData,
            inner: Arc::new(KernelData {
                arguments: None,
                ports: None,
                signature: std::sync::OnceLock::new(),
                operations: std::sync::OnceLock::new(),
                built: Built::Piece,
                layout: Memo::built(rooted),
                env,
                buffers,
            }),
        }
    }

    /// Adopt an already-built fragment.
    #[must_use]
    pub fn from_rooted(
        rooted: Rooted<ExprData>,
        buffers: Vec<BufferDecl>,
        uniforms: Vec<UniformDecl>,
    ) -> Self {
        let root = rooted.entry();
        assert!(
            root.retired_axis().is_none(),
            "Kernel::from_rooted: the expression names Var({}), which was the {} coordinate; a lattice has {} axes and a per-call scalar is a Uniform",
            root.retired_axis().unwrap_or_default(),
            if root.retired_axis() == Some(2) {
                "Z"
            } else {
                "W"
            },
            crate::ir::arena::COORD_AXES,
        );
        let env = Environment {
            buffers: buffers.into(),
            uniforms: uniforms.into(),
        };
        Self::wrap(rooted, env, BTreeMap::new())
    }
}

impl<T> Kernel<T> {
    /// The root expression node handle. Lays the term out as one graph on
    /// the first call ([`Kernel::rooted`]).
    #[must_use]
    pub fn root(&self) -> Node<'_, ExprData> {
        self.layout().entry()
    }

    /// The DAG structure.
    #[must_use]
    pub fn dag(&self) -> &Dag<ExprData> {
        self.layout()
    }

    /// The rooted DAG.
    #[must_use]
    pub fn rooted(&self) -> &Rooted<ExprData> {
        self.layout()
    }

    /// The term as one graph, laid out on first demand.
    fn layout(&self) -> &Rooted<ExprData> {
        let data = &*self.inner;
        data.layout.get(|| match &data.built {
            Built::Projection(graph, index) => {
                let mut builder = Builder::new();
                let root = copy_subgraph(&mut builder, graph.entry_at(*index));
                builder.finish(&[root])
            }
            Built::Apply(op, operands) => lay_out(*op, operands, &data.env),
            Built::Piece | Built::Extracted => unreachable!("a piece is built with its graph"),
        })
    }

    /// The kernel's term: its laid-out root and its declarations, borrowed
    /// (docs/compiler/2026-12-14-one-term-two-phases.md, P2). Lays the term
    /// out as one graph on the first call.
    #[must_use]
    pub fn term(&self) -> crate::ir::term::Term<'_> {
        crate::ir::term::Term::new(self.root(), &self.inner.env)
    }

    /// Every declaration the kernel makes, in positional order.
    #[must_use]
    pub fn env(&self) -> &Environment {
        &self.inner.env
    }

    /// Buffer declarations.
    #[must_use]
    pub fn buffers(&self) -> &[BufferDecl] {
        &self.inner.env.buffers
    }

    /// Uniform declarations, in declaration order — the order a positional
    /// binding supplies them in. A composition declares its receiver's, then
    /// each operand's in turn, each in that operand's own order and read or
    /// not; one instance composed twice is declared once, where it first
    /// appears.
    #[must_use]
    pub fn uniforms(&self) -> &[UniformDecl] {
        &self.inner.env.uniforms
    }

    /// Arguments of the linked expression in its expanded binding order.
    /// Includes parameters captured by calls and preserves their original domains.
    pub(crate) fn linked_uniforms(&self) -> impl ExactSizeIterator<Item = Uniform> + '_ {
        self.link_signature()
            .expanded
            .uniforms
            .iter()
            .map(|&decl| Uniform { decl })
    }

    /// Whether this kernel reads the supplied scalar input, including
    /// reads inside named definitions.
    #[must_use]
    pub fn reads(&self, input: &Kernel) -> bool {
        let id = input.input_id();
        self.link_signature()
            .expanded
            .uniforms
            .iter()
            .any(|d| d.id == id)
    }

    /// The link depends only on the immutable term and its named bodies.
    /// Share it across clones, lattice extents and compilation targets.
    #[must_use]
    pub fn link_signature(&self) -> &LinkSignature {
        self.inner.signature.get_or_init(|| {
            if let ExprData::Ref(reference) = self.root().get()
                && reference.import().is_some()
            {
                // The imported definition has no local body. Its declaration
                // order already is the canonical order of the linked entry.
                let mut expanded = self.term().canonical();
                expanded.uniforms = self.uniforms().to_vec();
                expanded.buffers = self.buffers().to_vec();
                return alloc::boxed::Box::new(LinkSignature {
                    expanded,
                    has_reductions: false,
                    composition: None,
                });
            }
            let linked = self.root().names_a_kernel().then(|| self.linked());
            let field = linked.as_ref().unwrap_or(self);
            alloc::boxed::Box::new(LinkSignature {
                expanded: field.term().canonical(),
                has_reductions: field
                    .root()
                    .descendants()
                    .any(|n| matches!(*n, ExprData::Fold(_))),
                composition: linked.as_ref().map(|_| self.term().composition_key()),
            })
        })
    }
}

impl Kernel {
    // ─────────────────────────── leaves ───────────────────────────

    /// The X coordinate.
    #[must_use]
    pub fn x() -> Self {
        Self::coord(Axis::X)
    }
    /// The Y coordinate.
    #[must_use]
    pub fn y() -> Self {
        Self::coord(Axis::Y)
    }
    fn coord(axis: Axis) -> Self {
        let mut b = Builder::new();
        let r = b.push_var(axis.var());
        Self::wrap(b.finish(&[r]), Environment::new(), BTreeMap::new())
    }

    /// A scalar input, initialized by the instance. Its value is absent from the code key.
    #[must_use]
    pub fn input(value: f32) -> Self {
        Uniform::new(value).kernel()
    }

    pub(crate) fn argument_layout(&self) -> Option<Arc<ArgumentLayout>> {
        let products = self.inner.arguments.as_ref()?;
        let mut projected = ArgumentLayout {
            arity: 0, table_count: 0, scalars: Vec::new(), tables: Vec::new(),
        };
        let mut scalars = std::collections::HashMap::new();
        let mut tables = Vec::new();
        for part in products.iter() {
            for (&id, &source) in part.scalars.iter().zip(&part.layout.scalars) {
                let source = match source {
                    ScalarSource::Field(i) => ScalarSource::Field(projected.arity + i),
                    other => other,
                };
                if let Some(previous) = scalars.insert(id, source) {
                    assert_eq!(previous, source, "conflicting snapshot sources");
                }
            }
            for (&id, &index) in part.tables.iter().zip(&part.layout.tables) {
                tables.push((id, projected.table_count + index));
            }
            projected.arity += part.layout.arity;
            projected.table_count += part.layout.table_count;
        }
        for decl in &self.link_signature().expanded.uniforms {
            let source = scalars.get(&decl.id).copied().unwrap_or_else(|| {
                projected.arity += 1;
                ScalarSource::Field(projected.arity - 1)
            });
            projected.scalars.push(source);
        }
        for param in self.discrete_inputs() {
            let index = tables.iter().find(|(p, _)| *p == param).map_or_else(|| {
                projected.table_count += 1;
                projected.table_count - 1
            }, |&(_, i)| i);
            projected.tables.push(index);
        }
        Some(Arc::new(projected))
    }

    fn set_product(&mut self, layout: ArgumentLayout) {
        let product = Product {
            layout,
            scalars: self.link_signature().expanded.uniforms.iter().map(|u| u.id).collect(),
            tables: self.discrete_inputs(),
        };
        Arc::get_mut(&mut self.inner).expect("fresh instance").arguments =
            Some(Arc::from([Arc::new(product)]));
    }

    /// A required input whose domain is declared by the kernel entry.
    #[must_use]
    pub fn open(parameter: &'static Parameter) -> Self {
        Uniform::open(parameter).kernel()
    }

    pub(crate) fn input_id(&self) -> UniformIdentity {
        self.input_handle().identity()
    }
    pub(crate) fn input_handle(&self) -> Uniform {
        let ExprData::Uniform(slot) = *self.root() else {
            panic!("expected a scalar input")
        };
        Uniform {
            decl: *self.term().uniform_decl(slot),
        }
    }

    /// A constant.
    #[must_use]
    pub fn constant(v: f32) -> Self {
        Self::literal(Lit::Real(v))
    }

    fn literal(lit: Lit) -> Self {
        let mut b = Builder::new();
        let r = b.push_lit(lit);
        Self::wrap(b.finish(&[r]), Environment::new(), BTreeMap::new())
    }

    /// Adopt an already-built fragment — the `kernel!` macro's entry point.
    ///
    /// # Panics
    ///
    /// Panics if the arena names a retired coordinate axis (`Var(2)` or
    /// `Var(3)`, the old Z and W). A lattice has
    /// [`COORD_AXES`](crate::ir::arena::COORD_AXES) axes; a scalar that is the
    /// same at every sample is a [`Uniform`], not an axis of extent 1. This
    /// is where the refusal lives because `Var` is also a reduction binder's
    /// index and a rewrite rule's metavariable, and a `Kernel` is the one
    /// thing that becomes machine code.
    #[must_use]
    pub fn from_parts(arena: ExprArena, root: ExprId) -> Self {
        Self::from_parts_carrying(arena, root, BTreeMap::new())
    }

    /// Freeze the union of the requested roots once. Each scalar handle
    /// retains the declaration order and acquires its own reachable layout
    /// on first demand. Repeated entries and entries with parents are legal.
    ///
    /// # Panics
    ///
    /// The result must be nonempty. As for [`Self::from_parts`], every root
    /// must exist and use live axes.
    #[must_use]
    pub fn from_roots(arena: ExprArena, roots: &[ExprId]) -> Vec<Self> {
        assert!(!roots.is_empty(), "Kernel::from_roots: empty result");
        let (graph, env) = layout_of(&arena, roots);
        assert!(
            graph.entries().all(|entry| entry.retired_axis().is_none()),
            "Kernel::from_roots: retired coordinate axis"
        );
        let graph = Arc::new(graph);
        (0..roots.len())
            .map(|index| {
                Self::deferred(
                    Built::Projection(Arc::clone(&graph), index),
                    env.clone(),
                    BTreeMap::new(),
                )
            })
            .collect()
    }

    /// [`Kernel::from_parts`], carrying `buffers`.
    fn from_parts_carrying(
        arena: ExprArena,
        root: ExprId,
        buffers: BTreeMap<BufferIdentity, Arc<[f32]>>,
    ) -> Self {
        let kernel = Self::adopt(arena, root, buffers);
        let entry = kernel.root();
        assert!(
            entry.retired_axis().is_none(),
            "Kernel::from_parts: the arena names Var({}), which was the {} \
             coordinate; a lattice has {} axes and a per-call scalar is a \
             Uniform (docs/archive/plans/2026-09-06-lattice-is-the-index.md)",
            entry.retired_axis().unwrap_or_default(),
            if entry.retired_axis() == Some(2) {
                "Z"
            } else {
                "W"
            },
            crate::ir::arena::COORD_AXES,
        );
        kernel
    }

    /// The kernel `arena`'s `root` is, carrying `buffers`: what `root`
    /// reaches, laid out, with every declaration the arena makes.
    fn adopt(
        arena: ExprArena,
        root: ExprId,
        buffers: BTreeMap<BufferIdentity, Arc<[f32]>>,
    ) -> Self {
        let (rooted, env) = layout_of(&arena, &[root]);
        Self::wrap(rooted, env, buffers)
    }

    // ───────────────────── the builder seam ───────────────────────
    //
    // Every operation over kernels is `apply`, the chokepoint: it merges the
    // operands' declarations and buffer tables and holds the operands. A
    // warp (`at`) splices its coordinates and merges theirs, and `over`
    // carries its `body`'s.

    /// `op` over `operands`, the first the receiver: the operands are held,
    /// not copied, and only their declarations and tabulations are merged.
    fn apply(op: OpKind, operands: Vec<Kernel>) -> Self {
        let (receiver, rest) = operands
            .split_first()
            .expect("an operation has at least one operand");
        let mut env = receiver.inner.env.clone();
        let mut buffers = receiver.inner.buffers.clone();
        for operand in rest {
            for &decl in operand.inner.env.buffers.iter() {
                env.slot_for_buffer(decl);
            }
            for &decl in operand.inner.env.uniforms.iter() {
                env.slot_for_uniform(decl);
            }
            merge_buffer_data(&mut buffers, &operand.inner.buffers);
        }
        Self::deferred(Built::Apply(op, operands), env, buffers)
    }

    fn deferred(
        term: Built,
        env: Environment,
        buffers: BTreeMap<BufferIdentity, Arc<[f32]>>,
    ) -> Self {
        let layout = Memo::empty();
        Self {
            result: core::marker::PhantomData,
            inner: Arc::new(KernelData {
                arguments: match &term {
                    Built::Apply(_, operands) => products(operands),
                    _ => None,
                },
                ports: None,
                signature: std::sync::OnceLock::new(),
                operations: std::sync::OnceLock::new(),
                built: term,
                layout,
                env,
                buffers,
            }),
        }
    }

    /// Apply a unary node.
    fn map(&self, op: OpKind) -> Self {
        Self::apply(op, alloc::vec![self.clone()])
    }

    /// Apply a binary node with `self` on the left and `rhs` on the right.
    fn combine(&self, rhs: &Kernel, op: OpKind) -> Self {
        Self::apply(op, alloc::vec![self.clone(), rhs.clone()])
    }

    /// Apply a ternary node with `self` first, then `b` and `c`.
    fn combine3(&self, b: &Kernel, c: &Kernel, op: OpKind) -> Self {
        Self::apply(op, alloc::vec![self.clone(), b.clone(), c.clone()])
    }

    // ───────────────────────── arithmetic ─────────────────────────

    /// `self + rhs`.
    #[must_use]
    pub fn add(&self, rhs: &Kernel) -> Self {
        self.combine(rhs, OpKind::Add)
    }
    /// `self - rhs`.
    #[must_use]
    pub fn sub(&self, rhs: &Kernel) -> Self {
        self.combine(rhs, OpKind::Sub)
    }
    /// Fused multiply-add of this field, a multiplier and an addend.
    #[must_use]
    pub fn mul_add(&self, multiplier: &Kernel, addend: &Kernel) -> Self {
        self.combine3(multiplier, addend, OpKind::MulAdd)
    }

    /// `self * rhs`.
    #[must_use]
    pub fn mul(&self, rhs: &Kernel) -> Self {
        self.combine(rhs, OpKind::Mul)
    }
    /// `self / rhs`.
    #[must_use]
    pub fn div(&self, rhs: &Kernel) -> Self {
        self.combine(rhs, OpKind::Div)
    }
    /// `min(self, rhs)`.
    #[must_use]
    pub fn min(&self, rhs: &Kernel) -> Self {
        self.combine(rhs, OpKind::Min)
    }
    /// `max(self, rhs)`.
    #[must_use]
    pub fn max(&self, rhs: &Kernel) -> Self {
        self.combine(rhs, OpKind::Max)
    }

    /// `-self`.
    #[must_use]
    pub fn neg(&self) -> Self {
        self.map(OpKind::Neg)
    }
    /// `|self|`.
    #[must_use]
    pub fn abs(&self) -> Self {
        self.map(OpKind::Abs)
    }
    /// `√self`.
    #[must_use]
    pub fn sqrt(&self) -> Self {
        self.map(OpKind::Sqrt)
    }
    /// `1/self`.
    #[must_use]
    pub fn recip(&self) -> Self {
        self.map(OpKind::Recip)
    }
    /// `1/√self`.
    #[must_use]
    pub fn rsqrt(&self) -> Self {
        self.map(OpKind::Rsqrt)
    }

    // ────────────────────────── rounding ──────────────────────────

    /// `⌊self⌋`.
    #[must_use]
    pub fn floor(&self) -> Self {
        self.map(OpKind::Floor)
    }
    /// `⌈self⌉`.
    #[must_use]
    pub fn ceil(&self) -> Self {
        self.map(OpKind::Ceil)
    }
    /// Round to the nearest integer.
    #[must_use]
    pub fn round(&self) -> Self {
        self.map(OpKind::Round)
    }
    /// The fractional part, `self - ⌊self⌋`. Library, not a primitive:
    /// [`library::fract`], the one definition `kernel!`'s `.fract()` builds
    /// too.
    #[must_use]
    pub fn fract(&self) -> Self {
        library::fract(&mut Values, self.clone())
    }

    // ───────────────────── transcendentals ────────────────────────

    /// `sin self` (radians).
    #[must_use]
    pub fn sin(&self) -> Self {
        self.map(OpKind::Sin)
    }
    /// `cos self` (radians).
    #[must_use]
    pub fn cos(&self) -> Self {
        self.map(OpKind::Cos)
    }
    /// `tan self` (radians).
    #[must_use]
    pub fn tan(&self) -> Self {
        self.map(OpKind::Tan)
    }
    /// `asin self`.
    #[must_use]
    pub fn asin(&self) -> Self {
        self.map(OpKind::Asin)
    }
    /// `acos self`.
    #[must_use]
    pub fn acos(&self) -> Self {
        self.map(OpKind::Acos)
    }
    /// `atan self`.
    #[must_use]
    pub fn atan(&self) -> Self {
        self.map(OpKind::Atan)
    }
    /// `atan2(self, x)` — the quadrant-correct angle, i.e. the polar angle of
    /// `(x, self)`.
    #[must_use]
    pub fn atan2(&self, x: &Kernel) -> Self {
        self.combine(x, OpKind::Atan2)
    }
    /// `e^self`.
    #[must_use]
    pub fn exp(&self) -> Self {
        self.map(OpKind::Exp)
    }
    /// `2^self`.
    #[must_use]
    pub fn exp2(&self) -> Self {
        self.map(OpKind::Exp2)
    }
    /// `ln self`.
    #[must_use]
    pub fn ln(&self) -> Self {
        self.map(OpKind::Ln)
    }
    /// `log₂ self`.
    #[must_use]
    pub fn log2(&self) -> Self {
        self.map(OpKind::Log2)
    }
    /// `self^exponent`.
    #[must_use]
    pub fn pow(&self, exponent: &Kernel) -> Self {
        self.combine(exponent, OpKind::Pow)
    }
    /// `√(self² + other²)` — the length of `(self, other)`. Library, not a
    /// primitive: no hardware computes it, so a `Hypot` node bought nothing
    /// but a decomposition each backend had to write for itself.
    /// [`library::hypot`], the one definition `kernel!`'s `.hypot()` builds
    /// too.
    #[must_use]
    pub fn hypot(&self, other: &Kernel) -> Self {
        library::hypot(&mut Values, [self.clone(), other.clone()])
    }

    // ─────────────────────── comparisons / masks ──────────────────

    /// `self < rhs` (a mask).
    #[must_use]
    pub fn lt(&self, rhs: &Kernel) -> Self {
        self.combine(rhs, OpKind::Lt)
    }
    /// `self <= rhs`.
    #[must_use]
    pub fn le(&self, rhs: &Kernel) -> Self {
        self.combine(rhs, OpKind::Le)
    }
    /// `self > rhs`.
    #[must_use]
    pub fn gt(&self, rhs: &Kernel) -> Self {
        self.combine(rhs, OpKind::Gt)
    }
    /// `self >= rhs`.
    #[must_use]
    pub fn ge(&self, rhs: &Kernel) -> Self {
        self.combine(rhs, OpKind::Ge)
    }
    /// Mask AND (canonical masks in both tiers).
    #[must_use]
    pub fn and(&self, rhs: &Kernel) -> Self {
        self.combine(rhs, OpKind::BitAnd)
    }
    /// Mask OR.
    #[must_use]
    pub fn or(&self, rhs: &Kernel) -> Self {
        self.combine(rhs, OpKind::BitOr)
    }

    // ─────────────────────────── int domain ───────────────────────

    /// Truncate toward zero to a lane-wide `i32`, entering the BIT domain
    /// (`cvttps2dq` / `fcvtzs`).
    ///
    /// Returns [`Kernel<Word>`], not `Kernel`, because the result is a bit pattern
    /// rather than a number: multiplying it by `2.0` is meaningless, and with
    /// one shared type that mistake compiles and yields plausible pixels. The
    /// type is the enforcement — see "Denote before you build" in AGENTS.md.
    #[must_use]
    pub fn trunc_to_int(&self) -> Kernel<Word> {
        self.map(OpKind::TruncToInt).typed()
    }

    /// The same 32 bits, read as a word: a reinterpretation, not a
    /// conversion ([`OpKind::Bits`], no instruction). How a table of words,
    /// which a buffer holds as the reals that share their bits, is read as
    /// words; [`Kernel::trunc_to_int`] is the conversion.
    #[must_use]
    pub fn bits(&self) -> Kernel<Word> {
        self.map(OpKind::Bits).typed()
    }

    // ─────────────────────────── control ──────────────────────────

    /// `self ? if_true : if_false` — `self` is the mask.
    ///
    /// Lowers to [`OpKind::If`]. The method keeps its name until Phase B of
    /// docs/language/2026-09-25-the-language-is-kernel.md renames it `if`.
    #[must_use]
    pub fn select<T>(
        &self,
        if_true: impl Into<Kernel<T>>,
        if_false: impl Into<Kernel<T>>,
    ) -> Kernel<T> {
        self.combine3(
            &if_true.into().typed(),
            &if_false.into().typed(),
            OpKind::If,
        )
        .typed()
    }
    /// `clamp(self, lo, hi)` = `min(max(self, lo), hi)`.
    ///
    /// Library, not a primitive: this builds the composition it denotes,
    /// [`library::clamp`], so there is exactly one definition of clamping —
    /// `kernel!`'s `.clamp()` builds it too — and every tier evaluates the
    /// same nodes. (It used to be an IR node
    /// that three backends and the e-graph's derivative rule each
    /// re-decomposed by hand, and they disagreed on degenerate `lo > hi`
    /// bounds.) Passing `lo > hi` yields `hi`, as the composition says.
    #[must_use]
    pub fn clamp(&self, lo: &Kernel, hi: &Kernel) -> Self {
        library::clamp(&mut Values, self.clone(), [lo.clone(), hi.clone()])
    }

    // ───────────────────────── composition ────────────────────────

    /// `Σ kernels`, empty summing to `0` — the variadic monoid fold the
    /// fixed-arity operators cannot express (glyph outlines, text runs).
    ///
    /// A chain of `Add`s over the terms, each held by handle: O(terms) to
    /// build, and laid out once.
    #[must_use]
    pub fn sum(kernels: &[Kernel]) -> Self {
        Self::fold(Monoid::SUM, kernels)
    }

    /// `⊕ kernels` under any [`Monoid`], empty folding to its identity.
    ///
    /// The general form of [`Kernel::sum`], which is this at [`Monoid::SUM`].
    /// What `sum` and a variadic `min` have in common is not "sum and min" —
    /// it is *monoid*, and `Monoid` already names that, so there is one
    /// definition rather than one per operator. (A glyph run wanted the `MIN`
    /// instance: distances combine under `min` exactly as windings combine
    /// under `+`.)
    ///
    /// Note this is the **fixed-arity** fold over a slice of distinct terms,
    /// not [`Kernel::over`], which folds one body over a bounded index.
    ///
    /// Its shape is `Chain`'s, the one a fold of distinct terms has:
    /// `((k₀ ⊕ k₁) ⊕ k₂) ⊕ …`.
    #[must_use]
    pub(crate) fn fold(monoid: Monoid, kernels: &[Kernel]) -> Self {
        let mut chain = Chain::new(monoid);
        for term in kernels {
            chain.push(term.clone(), |op, folded, term| folded.combine(&term, op));
        }
        chain.finish(Self::literal)
    }

    /// `⊕_{i ∈ range} body(i)` — **the** reduction binder: fold `body` over
    /// a bounded discrete domain under `monoid`, eliminating that dimension.
    ///
    /// This is the primitive; [`Kernel::sum_over`] and friends are one-line
    /// helpers over it at `0..extent`, and a new [`Monoid`] extends the
    /// language without touching this method.
    ///
    /// The closure receives the bound index as a `Kernel` of its own, so Rust's
    /// scoping is the binder's scoping for what the closure returns, and a
    /// repeated index in nested folds is a genuine contraction rather than an
    /// accident. Each invocation owns a never-reissued index identity. A clone
    /// kept past the closure therefore remains open instead of being captured
    /// by a later fold, and APIs requiring a closed kernel refuse it.
    /// `range` is the literal spelling of a known
    /// range; a bound that is a value is [`Kernel::over_values`]'s. Either way
    /// no bound reads a coordinate, which is what keeps
    /// the language total and its cost closed-form — `|D|·cost(body) +
    /// (|D|−1)·cost(⊕)` (docs/language/2026-10-20-a-bound-is-a-value.md §1.5).
    /// A fold that survives extraction is a loop; extraction unrolls a known
    /// one where that is cheaper.
    ///
    /// **Where the domain starts is the fold's, not the body's.** Two folds
    /// whose bodies read `table[i]` over different rows of one table have
    /// one body, and the e-graph reasons about it once; spelling the second
    /// as `table[i + offset]` over `0..len` gives it a body of its own.
    ///
    /// Nesting is supported (up to [`Binder::COUNT`] live binders — the
    /// reserved index space): each fold takes the lowest index slot its body
    /// does not already bind.
    ///
    /// The slot is chosen only after the body exists: the body is built
    /// against a placeholder, and [`ExprArena::close_over`] — the one
    /// definition of the choice and the rename, which `kernel!`'s lowering
    /// closes its folds through too — picks the slot and renames it.
    ///
    /// # Panics
    ///
    /// Panics unless [`KnownRange::admits`](crate::ir::fold::KnownRange::admits) `range`: if it runs backwards, or ends
    /// past 2²⁴, where an `f32` index stops naming every integer. Panics too
    /// when the body already binds every slot, i.e. one fold deeper than the
    /// index space.
    ///
    /// ```
    /// use pixelflow::{Kernel, Monoid};
    ///
    /// // Σ_{i < 64} X·i: a contraction over the shared index.
    /// let sum = Kernel::over(Monoid::SUM, 0..64, |i| Kernel::x().mul(i));
    /// assert_eq!(sum.uniforms().len(), 0);
    /// ```
    #[must_use]
    pub(crate) fn over(
        monoid: Monoid,
        range: core::ops::Range<u32>,
        body: impl FnOnce(&Kernel) -> Kernel,
    ) -> Self {
        let scope = BinderScope::enter();
        let index = {
            let mut b = Builder::new();
            let r = b.push_placeholder(scope.placeholder.identity());
            Self::wrap(b.finish(&[r]), Environment::new(), BTreeMap::new())
        };
        let body = body(&index);
        // The fold closes over an open arena: the body's term is spliced into
        // one, the design's one sanctioned copy.
        let mut open = ExprArena::new();
        let root = open.splice_term(body.term());
        let terms = FoldTerms {
            monoid,
            lo: Bound::Lit(u64::from(range.start)),
            hi: Bound::Lit(u64::from(range.end)),
        };
        let closed = open.close_over(root, scope.placeholder, terms);
        let (arena, root) = closed.unwrap_or_else(|IndexSpaceFull| {
            panic!(
                "more than {} live nested reductions: the index space is full",
                Binder::COUNT
            )
        });
        // Only `body`'s own graph is used above — no other kernel is spliced
        // in — so its buffer table carries forward unchanged.
        Self::adopt(arena, root, body.inner.buffers.clone())
    }

    /// Total left fold: `foldl (λacc i. step(i, acc)) init [range.start..range.end)`.
    ///
    /// Both `i` and `acc` are explicit binders in the IR, so the e-graph can
    /// fuse `acc` directly into `step` (e.g. `MulAdd`, `NegMulAdd`, `Dot`,
    /// Porter-Duff alpha compositing, Horner's rule).
    #[must_use]
    pub(crate) fn fold_over(
        init: &Kernel,
        range: core::ops::Range<u32>,
        step: impl FnOnce(&Kernel, &Kernel) -> Kernel,
    ) -> Self {
        let index_scope = BinderScope::enter();
        let acc_scope = BinderScope::enter();
        let make_ph = |ph: crate::ir::fold::Placeholder| {
            let mut b = Builder::new();
            let r = b.push_placeholder(ph.identity());
            Self::wrap(b.finish(&[r]), Environment::new(), BTreeMap::new())
        };
        let index = make_ph(index_scope.placeholder);
        let acc = make_ph(acc_scope.placeholder);
        let step = step(&index, &acc);
        let mut open = ExprArena::new();
        let init_id = open.splice_term(init.term());
        let step_id = open.splice_term(step.term());
        let (arena, root) = open
            .close_over_fold(crate::ir::arena::FoldClosure {
                init: init_id,
                step: step_id,
                index: index_scope.placeholder,
                acc: acc_scope.placeholder,
                bounds: [
                    Bound::Lit(u64::from(range.start)),
                    Bound::Lit(u64::from(range.end)),
                ],
            })
            .unwrap_or_else(|IndexSpaceFull| {
                panic!(
                    "more than {} live nested folds: the index space is full",
                    Binder::COUNT
                )
            });
        let mut buffers = init.inner.buffers.clone();
        for (id, data) in &step.inner.buffers {
            buffers.entry(*id).or_insert_with(|| data.clone());
        }
        Self::adopt(arena, root, buffers)
    }

    /// `⊕_{i ∈ [lo, hi)} body(i)`: [`Kernel::over`] with bounds that are values
    /// — a per-call count (a [`Uniform`]) or a constant
    /// (docs/language/2026-10-20-a-bound-is-a-value.md §1.2).
    ///
    /// A bound that is a value is read per call: `n` a [`Uniform`] is one
    /// compiled program for every `n`, and the fold runs `n` trips. A bound that
    /// is no count at run time — a count is an integer in `0..=2²⁴`; a uniform
    /// set to `2.5`, `−1`, NaN or `2²⁴ + 2` is none — makes the fold NaN (L5),
    /// and a pair that runs backwards at run time is the identity, up to the
    /// factoring edge `FactorFold` accepts at a runtime-empty range (decision
    /// 5). The NaN has an exception on the optimized path: under
    /// [`Monoid::SUM`], a body with a factor the optimizer proves zero (a
    /// literal `0`, or one such as `X − X`) loses its fold to the annihilation rule
    /// (`0·y → 0`, [`OpKind::annihilator`]), so no fold is left for the guard
    /// to wrap and a bound that is no count gives `0` (`FactorFold`'s doc).
    /// Annihilation is one of the algebraic rules unsound at NaN: cancellation
    /// and inverse annihilation drop a fold from an enclosing expression the
    /// same way (Linear JP-12).
    ///
    /// Constness is discovered, not declared: a bound that is a constant naming
    /// a count is the fold's data, so `over_values(⊕, 0, 4, f)` is
    /// `over(⊕, 0..4, f)` node for node, and a pair of constants running
    /// backwards is the empty range (`over_values(⊕, 5, 3, f)` is the identity,
    /// L2), where `over`'s literal `5..3` is refused. A bound that is not a
    /// constant is a child of the fold, after the body, and the fold's range is
    /// not known: it is not unrolled, and is priced at an estimate.
    ///
    /// The arena declares the body's uniforms, then `lo`'s, then `hi`'s, each in
    /// its own order, as every composition does ([`Kernel::uniforms`]).
    ///
    /// # Panics
    ///
    /// On a bound that is not a leaf
    /// ([`BoundRefusal::BoundArithmetic`]: until bounds are `Int`, a computed
    /// bound can round into the domain, §1.4); on one that is not a number
    /// ([`BoundRefusal::BoundNotANumber`]: a `Param`, a `Buffer`); on a constant
    /// naming no count ([`BoundRefusal::BoundOutOfDomain`]) or a mask
    /// ([`BoundRefusal::BoundSort`]); and, from the fold
    /// [`ExprArena::close_over`] builds, on a bound reading a coordinate
    /// ([`BoundRefusal::BoundVaries`], L3), on an index
    /// ([`BoundRefusal::BoundIndex`]), on a value bound under `ANY` or `ALL`
    /// ([`BoundRefusal::BoundSort`]), and when the body binds every
    /// slot.
    ///
    /// ```
    /// use pixelflow::{Kernel, Monoid, Uniform};
    ///
    /// let n = Uniform::new(8.0);
    /// // Σ_{i < n} X·i, one program for every n.
    /// let sum = Kernel::over_values(Monoid::SUM, &Kernel::constant(0.0), &n.kernel(), |i| {
    ///     Kernel::x().mul(i)
    /// });
    /// assert_eq!(sum.uniforms().len(), 1);
    /// ```
    #[must_use]
    pub(crate) fn over_values(
        monoid: Monoid,
        lo: &Kernel,
        hi: &Kernel,
        body: impl FnOnce(&Kernel) -> Kernel,
    ) -> Self {
        for (end, bound) in [(BoundEnd::Lo, lo), (BoundEnd::Hi, hi)] {
            if let Err(refusal) = Self::user_bound(end, bound) {
                panic!("{refusal}");
            }
        }
        let scope = BinderScope::enter();
        let index = {
            let mut b = Builder::new();
            let r = b.push_placeholder(scope.placeholder.identity());
            Self::wrap(b.finish(&[r]), Environment::new(), BTreeMap::new())
        };
        let body = body(&index);
        // One arena, the body's terms first and each bound's after, declared in
        // that order. A leaf bound carries no tabulation (`user_bound`), so the
        // body's table is the fold's.
        let mut b = Builder::new();
        let mut env = body.inner.env.clone();
        let body_root = copy_subgraph(&mut b, body.root());
        let lo_root = splice(&mut b, &mut env, lo.root(), &lo.inner.env);
        let hi_root = splice(&mut b, &mut env, hi.root(), &hi.inner.env);
        let rooted = b.finish(&[body_root, lo_root, hi_root]);
        let entries: Vec<_> = rooted.entries().collect();
        let (arena, ids) = arena_of(&rooted, &entries, &env);
        let terms = FoldTerms {
            monoid,
            lo: Bound::Value(ids[1]),
            hi: Bound::Value(ids[2]),
        };
        let (arena, root) = arena
            .close_over(ids[0], scope.placeholder, terms)
            .unwrap_or_else(|IndexSpaceFull| {
                panic!(
                    "more than {} live nested reductions: the index space is full",
                    Binder::COUNT
                )
            });
        Self::adopt(arena, root, body.inner.buffers.clone())
    }

    /// Whether `bound`, the fold's `end` bound as a user wrote it, is one
    /// `over_values` takes: a leaf naming a number — a constant naming a count,
    /// or a uniform — and nothing computed (§1.4, until T6).
    fn user_bound(end: BoundEnd, bound: &Kernel) -> Result<(), BoundRefusal> {
        match *bound.root() {
            ExprData::Uniform(_) => Ok(()),
            ExprData::Placeholder(_) => Err(BoundRefusal::BoundIndex { end }),
            ExprData::Var(var) if Binder::from_var(var).is_some() => {
                Err(BoundRefusal::BoundIndex { end })
            }
            ExprData::Var(var) => Err(BoundRefusal::BoundVaries {
                end,
                reads: crate::ir::Variance::from_var(var),
            }),
            ExprData::Const(Lit::Mask(_) | Lit::Int(_)) => Err(BoundRefusal::BoundSort { end }),
            ExprData::Const(literal @ Lit::Real(real)) => Fold::count(literal)
                .map(|_| ())
                .ok_or(BoundRefusal::BoundOutOfDomain { end, literal: real }),
            ExprData::Param(_) | ExprData::Buffer(_) => Err(BoundRefusal::BoundNotANumber { end }),
            ExprData::Precision(_)
            | ExprData::Op(_)
            | ExprData::Fold(_)
            | ExprData::Ref(_)
            | ExprData::Apply(_) => Err(BoundRefusal::BoundArithmetic { end }),
        }
    }

    /// `⊕_{i ∈ range} body(i)` with bounds fixed at static or schedule time
    /// (`docs/language/2026-12-23-schedule-parameters.md`).
    ///
    /// Unlike [`Kernel::over_values`], the type signature admits only static
    /// counts (`u32`) and [`ScheduleParam`]s — a per-frame [`Uniform`] cannot
    /// be passed as a loop bound.
    #[must_use]
    pub(crate) fn over_schedule(
        monoid: Monoid,
        range: impl Into<ScheduleRange>,
        body: impl FnOnce(&Kernel) -> Kernel,
    ) -> Self {
        let to_kernel = |bound: ScheduleBound| match bound {
            ScheduleBound::Static(n) => Self::constant(n as f32),
            ScheduleBound::Param(param) => param.kernel(),
        };
        let range = range.into();
        let lo_kernel = to_kernel(range.lo);
        let hi_kernel = to_kernel(range.hi);
        Self::over_values(monoid, &lo_kernel, &hi_kernel, body)
    }

    /// Sum over the scheduled range.
    #[must_use]
    pub fn sum_schedule(
        range: impl Into<ScheduleRange>,
        body: impl FnOnce(&Kernel) -> Kernel,
    ) -> Self {
        Self::over_schedule(Monoid::SUM, range, body)
    }

    /// Sum over a half-open range of scalar bounds.
    #[must_use]
    pub fn sum_over_values(lo: &Kernel, hi: &Kernel, body: impl FnOnce(&Kernel) -> Kernel) -> Self {
        Self::over_values(Monoid::SUM, lo, hi, body)
    }

    /// `Σ_{i ∈ 0..extent} body(i)` — contraction, projection, and every other
    /// sum over a bounded index.
    #[must_use]
    pub fn sum_over(extent: u32, body: impl FnOnce(&Kernel) -> Kernel) -> Self {
        Self::over(Monoid::SUM, 0..extent, body)
    }

    /// `Π_{i ∈ 0..extent} body(i)`.
    #[must_use]
    pub fn product_over(extent: u32, body: impl FnOnce(&Kernel) -> Kernel) -> Self {
        Self::over(Monoid::PRODUCT, 0..extent, body)
    }

    /// `max_{i ∈ 0..extent} body(i)` — the stabilizer half of a softmax, and
    /// the shape of any "best over a bounded set" query.
    #[must_use]
    pub fn max_over(extent: u32, body: impl FnOnce(&Kernel) -> Kernel) -> Self {
        Self::over(Monoid::MAX, 0..extent, body)
    }

    /// `min_{i ∈ 0..extent} body(i)` — e.g. the nearest hit of a bounded set
    /// of SDFs.
    #[must_use]
    pub fn min_over(extent: u32, body: impl FnOnce(&Kernel) -> Kernel) -> Self {
        Self::over(Monoid::MIN, 0..extent, body)
    }

    /// `∃_{i ∈ 0..extent} body(i)` — a mask that is set where *any* index
    /// satisfies `body`.
    #[must_use]
    pub fn any_over(extent: u32, body: impl FnOnce(&Kernel) -> Kernel) -> Self {
        Self::over(Monoid::ANY, 0..extent, body)
    }

    /// `∀_{i ∈ 0..extent} body(i)` — a mask that is set where *every* index
    /// satisfies `body`.
    #[must_use]
    pub fn all_over(extent: u32, body: impl FnOnce(&Kernel) -> Kernel) -> Self {
        Self::over(Monoid::ALL, 0..extent, body)
    }

    /// Repeat the field along X using an ordinary coordinate substitution.
    ///
    /// The reciprocal is rounded here, once. A division by the period would
    /// let a target estimate it, and an estimate below `1 / period` leaves the
    /// first samples of a cycle past the end of the one before.
    #[must_use]
    pub fn periodic_x(&self, period: f32) -> Self {
        let rate = period.recip();
        assert!(
            period.is_finite() && period > 0. && rate.is_finite(),
            "invalid X period"
        );
        let x = Self::x();
        let cycle = x.mul(&Self::constant(rate)).floor();
        self.at([x.sub(&cycle.mul(&Self::constant(period))), Self::y()])
    }
}

/// Pure comparison or boolean mask over affine coordinates: inline under
/// `Kernel::at` rather than interning every seam or clip predicate as a callee.
/// Closed under affine pullbacks (`Add`, `Sub`, constant-sided `Mul`, `Neg`) so
/// nested `center()` + `fit()` clips stay inline while non-mask arithmetic,
/// nonlinear comparisons (`x * y < c`), and raw bitwise coordinate ops (`x & y`)
/// still intern.
fn is_pure_coord_mask(root: Node<'_, ExprData>) -> bool {
    if !matches!(
        *root,
        ExprData::Op(
            OpKind::Lt | OpKind::Le | OpKind::Gt | OpKind::Ge | OpKind::BitAnd | OpKind::BitOr
        )
    ) {
        return false;
    }
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum MaskClass {
        Other,
        Const,
        Affine,
        Mask,
    }
    let mut class = root.dag().side_table(MaskClass::Other);
    for n in root.dag().iter() {
        class[n] = match *n {
            ExprData::Const(_) => MaskClass::Const,
            ExprData::Var(0 | 1) => MaskClass::Affine,
            ExprData::Op(OpKind::Neg) => match &*n.kids() {
                &[a] => match class[a] {
                    MaskClass::Const => MaskClass::Const,
                    MaskClass::Affine => MaskClass::Affine,
                    _ => MaskClass::Other,
                },
                _ => MaskClass::Other,
            },
            ExprData::Op(OpKind::Add | OpKind::Sub) => match &*n.kids() {
                &[a, b] => match (class[a], class[b]) {
                    (MaskClass::Const, MaskClass::Const) => MaskClass::Const,
                    (
                        MaskClass::Const | MaskClass::Affine,
                        MaskClass::Const | MaskClass::Affine,
                    ) => MaskClass::Affine,
                    _ => MaskClass::Other,
                },
                _ => MaskClass::Other,
            },
            ExprData::Op(OpKind::Mul) => match &*n.kids() {
                &[a, b] => match (class[a], class[b]) {
                    (MaskClass::Const, MaskClass::Const) => MaskClass::Const,
                    (MaskClass::Const, MaskClass::Affine)
                    | (MaskClass::Affine, MaskClass::Const) => MaskClass::Affine,
                    _ => MaskClass::Other,
                },
                _ => MaskClass::Other,
            },
            ExprData::Op(OpKind::Lt | OpKind::Le | OpKind::Gt | OpKind::Ge) => match &*n.kids() {
                &[a, b] => match (class[a], class[b]) {
                    (
                        MaskClass::Const | MaskClass::Affine,
                        MaskClass::Const | MaskClass::Affine,
                    ) => MaskClass::Mask,
                    _ => MaskClass::Other,
                },
                _ => MaskClass::Other,
            },
            ExprData::Op(OpKind::BitAnd | OpKind::BitOr) => match &*n.kids() {
                &[a, b] if class[a] == MaskClass::Mask && class[b] == MaskClass::Mask => {
                    MaskClass::Mask
                }
                _ => MaskClass::Other,
            },
            _ => MaskClass::Other,
        };
    }
    class[root] == MaskClass::Mask
}

/// Whether an `ExprData::Apply` receiver's inner warp arguments are pure static
/// coordinate expressions (no uniforms, buffers, reductions, or opaque callees).
/// Inspects the warp DAG nodes rather than `KernelData::env`, because the
/// `Apply` carries the referent's declarations even when the warp is static.
fn is_static_apply_warp(root: Node<'_, ExprData>) -> bool {
    root.dag().iter().all(|n| {
        n == root
            || !matches!(
                *n,
                ExprData::Uniform(_)
                    | ExprData::Buffer(_)
                    | ExprData::Fold(_)
                    | ExprData::Ref(_)
                    | ExprData::Apply(_)
            )
    })
}

impl Kernel {
    /// Sample `self` at warped coordinates — contramap / `.at()`. Each of
    /// `cx`, `cy` is itself a kernel of the outer coordinates; the inner's
    /// `X`/`Y` are substituted by them.
    ///
    /// In a std build a closed receiver stays a named application until
    /// extraction. A free fold index must remain visible to its binder.
    /// Two coordinates, because a lattice has two axes. A scalar that was a
    /// third or fourth coordinate is a [`Uniform`], and it needs no
    /// substitution: it is already the same value everywhere.
    #[must_use]
    fn pullback(&self, cx: impl Into<Kernel>, cy: impl Into<Kernel>) -> Self {
        let (cx, cy) = (&cx.into(), &cy.into());
        {
            let root = self.root();
            let identity =
                matches!(*cx.root(), ExprData::Var(0)) && matches!(*cy.root(), ExprData::Var(1));
            if identity
                && cx.uniforms().is_empty()
                && cy.uniforms().is_empty()
                && cx.buffers().is_empty()
                && cy.buffers().is_empty()
            {
                return self.clone();
            }
            if identity
                || matches!(
                    *root,
                    ExprData::Ref(_) | ExprData::Const(_) | ExprData::Var(_) | ExprData::Uniform(_)
                )
                // A diagonal can collapse distinct formals inside a reader.
                // Compose before hiding the operation behind a name.
                || (Arc::ptr_eq(&cx.inner, &cy.inner)
                    && matches!(root.get(), ExprData::Op(OpKind::If | OpKind::BitAnd | OpKind::BitOr | OpKind::BitXor)))
                || is_pure_coord_mask(root)
            {
                return self.substitute_at(cx, cy);
            }
            // A moving pullback of a closed reduction is a candidate for
            // local tabulation. Never hide an open index or differentiate
            // through a sampled replacement. Keep static fold warps eager.
            let moving_closed = core::cell::LazyCell::new(|| {
                (!cx.uniforms().is_empty() || !cy.uniforms().is_empty())
                    && cx.root().free_index().is_none()
                    && cy.root().free_index().is_none()
            });
            if root.free_index().is_some()
                || self.dag().iter().any(|n| match *n {
                    ExprData::Fold(_) => !*moving_closed,
                    ExprData::Op(OpKind::Dwrt) => true,
                    _ => false,
                })
            {
                return self.substitute_at(cx, cy);
            }
            // Compose static nested warps directly onto the referent; for
            // moving or stateful inner warps, preserve the intermediate `Apply`
            // unless the warps cancel back to `Ref`.
            if matches!(*root, ExprData::Apply(_)) {
                let composed = self.substitute_at(cx, cy);
                if is_static_apply_warp(root) || matches!(*composed.root(), ExprData::Ref(_)) {
                    return composed;
                }
            }
            let referent = self.intern_code();
            self.reference(referent).substitute_at(cx, cy)
        }
    }

    fn substitute_at(&self, cx: &Kernel, cy: &Kernel) -> Self {
        // A warp substitutes the receiver's *coordinate* variables. A `Ref`
        // has none to rewrite — only a name — so the substitution carries
        // it through the warp as an `Apply` of that name, which denotes the
        // composite without expanding it: the choice to expand, call, or
        // tabulate is a later pass's, not this constructor's
        // (docs/language/2026-09-09-composition-is-linking.md §8).
        let mut b = Builder::new();
        let mut env = self.inner.env.clone();
        // Preserve the positional binding schema even when a named body
        // ignores an argument. Never copy its graph or capture its index.
        let support = match self.root().get() {
            ExprData::Ref(k) => k.variance(),
            _ => crate::ir::Variance::COORDS,
        };
        let mut actual = |axis: Axis, arg: &Kernel| {
            if support.depends_on(axis.var()) {
                return splice(&mut b, &mut env, arg.root(), &arg.inner.env);
            }
            for &decl in arg.inner.env.buffers.iter() {
                env.slot_for_buffer(decl);
            }
            for &decl in arg.inner.env.uniforms.iter() {
                env.slot_for_uniform(decl);
            }
            b.push_lit(Lit::Real(0.0))
        };
        let x = actual(Axis::X, cx);
        let y = actual(Axis::Y, cy);
        let root = match self.root().get() {
            ExprData::Ref(k) => b.push_apply(k.clone(), x, y),
            _ => substitute_vars(&mut b, self.root(), &[(0, x), (1, y)]),
        };
        let mut buffers = self.inner.buffers.clone();
        merge_buffer_data(&mut buffers, &cx.inner.buffers);
        merge_buffer_data(&mut buffers, &cy.inner.buffers);
        let mut result = Self::wrap(b.finish(&[root]), env, buffers);
        Arc::get_mut(&mut result.inner).expect("fresh application").arguments =
            products([self, cx, cy]);
        result
    }

    /// The derivative `∂self/∂var` (0=X, 1=Y), resolved symbolically at
    /// compile time. The building block of screen-space antialiasing: no jet
    /// domain, just an expression the calculus differentiates.
    ///
    /// # Panics
    ///
    /// Panics unless `var` names a coordinate axis.
    #[must_use]
    pub fn dwrt(&self, var: u8) -> Self {
        let Some(&axis) = Axis::ALL.get(usize::from(var)) else {
            panic!(
                "Kernel::dwrt: no axis {var}; a lattice has {} \
                 (0 = X, 1 = Y)",
                crate::ir::arena::COORD_AXES
            );
        };
        self.derivative(axis)
    }

    /// `∂self/∂X`.
    #[must_use]
    pub fn dx(&self) -> Self {
        self.derivative(Axis::X)
    }
    /// `∂self/∂Y`.
    #[must_use]
    pub fn dy(&self) -> Self {
        self.derivative(Axis::Y)
    }

    /// `∂self/∂axis`: [`library::derivative`], the one definition of the
    /// `Dwrt` encoding, which `kernel!`'s `DX`, `DY` and the Hessian family
    /// build too.
    fn derivative(&self, axis: Axis) -> Self {
        library::derivative(&mut Values, self.clone(), axis)
    }

    // ───────────────────────── back end ───────────────────────────

    /// This kernel with every [`Ref`](ExprData::Ref) and
    /// [`Apply`](ExprData::Apply) resolved to its referent:
    /// `⟦k.linked()⟧ = ⟦k⟧`. A reader that wants a fact a name hides — a
    /// derivative, a node count, the buffers it reads — asks the linked
    /// kernel. A kernel that names nothing is its own link, returned as it
    /// is; the tabulations it carries come along either way.
    #[must_use]
    fn resolve_field(&self) -> Kernel {
        if !self.root().names_a_kernel() {
            return self.clone();
        }
        let mut open = ExprArena::new();
        let root = open.splice_term(self.term());
        let (arena, root) = crate::ir::passes::expand_refs_owned(&open, root);
        let mut result = Self::from_parts_carrying(arena, root, self.inner.buffers.clone());
        Arc::get_mut(&mut result.inner).expect("fresh expansion").arguments =
            self.inner.arguments.clone();
        result
    }

    // ────────────────────────── linking ───────────────────────────

    /// This kernel as a one-node *reference* to itself: intern it in the
    /// [`KernelStore`](crate::ir::store::KernelStore) and return the kernel
    /// `Ref(key)`.
    ///
    /// Composition splices — `a.add(&b)` copies `b`'s arena into the result —
    /// which is static linking with no alternative, and is why a 26-character
    /// string cost millions of nodes to *construct*. A reference is the other
    /// option: `k.by_ref()` denotes exactly what `k` denotes, at one node,
    /// and composes like any other kernel
    /// (docs/language/2026-09-09-composition-is-linking.md §1).
    ///
    /// The tabulations `k` carries come along, so the data still travels with
    /// the value; the referent's arena, root and tables are reachable through
    /// the key.
    ///
    /// **A name is an optimization unit.** The runtime tier
    /// (`crate::search::runtime::optimize_runtime`) saturates and
    /// extracts a referent by itself, holds it in the referring term as an
    /// opaque leaf no rewrite reaches inside, and links the two after
    /// extraction ([`link`](crate::ir::passes::link)), so the emitter still sees
    /// one program. That is how a font too big for one e-graph is optimized
    /// a glyph at a time (docs/language/2026-09-25-the-language-is-kernel.md §4,
    /// O1). So this changes what a kernel *costs to build* and where the
    /// optimizer's boundaries fall — which rewrites can cross the name —
    /// never what it means.
    ///
    /// This is the only way a `Ref` node is produced — so it is also why a
    /// `no_std` build cannot hold one: the store a name is looked up in needs
    /// a lock, `core` has none, and this method goes with the store behind
    /// the `std` feature. Composition by value is unaffected, being what
    /// every combinator did before a name existed.
    ///
    /// # Panics
    ///
    /// Panics on a kernel that is *open* ([`ExprArena::free_index`]) — one
    /// holding a [`BinderScope`] placeholder, i.e. the index a `Kernel::over`
    /// body is being built against, or reading a binder no fold in it binds.
    /// A name for an open term means nothing: the referent's value depends
    /// on a binding the store cannot carry, the binder's rename cannot reach
    /// through a name to substitute it, and a fold built around the name
    /// chooses its binder without seeing through it — so what expansion
    /// would put back is an index nothing binds, or the wrong fold's.
    #[must_use]
    fn intern_code(&self) -> crate::ir::KernelRef {
        // The application owns its table data. The process-wide
        // store needs only the code and binding identities.
        let code = if self.inner.buffers.is_empty() {
            self.clone()
        } else {
            let mut open = ExprArena::new();
            let r = open.splice_term(self.term());
            Self::adopt(open, r, BTreeMap::new())
        };
        crate::ir::store::KernelStore::intern(&code)
    }

    fn reference_field(&self) -> Self {
        let open = self.root().free_index();
        assert!(
            open.is_none(),
            "Kernel::by_ref: this kernel reads Var({}), an index no fold in it \
             binds — the body of a `Kernel::over` still under construction, or \
             a fold's body cut from its fold — and an open term has no identity \
             to name it by",
            open.unwrap_or_default(),
        );
        let referent = self.intern_code();
        self.reference(referent)
    }

    pub(crate) fn imported<T>(
        referent: crate::ir::KernelRef,
        uniforms: impl IntoIterator<Item = UniformDecl>,
        buffers: impl IntoIterator<Item = BufferDecl>,
    ) -> Kernel<T> {
        assert!(referent.import().is_some(), "expected an imported symbol");
        let mut env = Environment::new();
        for u in uniforms {
            env.slot_for_uniform(u);
        }
        for b in buffers {
            env.slot_for_buffer(b);
        }
        let mut builder = Builder::new();
        let r = builder.push_ref(referent);
        Self::wrap(builder.finish(&[r]), env, BTreeMap::new()).typed()
    }

    fn reference(&self, referent: crate::ir::KernelRef) -> Self {
        let mut b = Builder::new();
        let r = b.push_ref(referent);
        let mut result = Self::wrap(
            b.finish(&[r]),
            self.inner.env.clone(),
            self.inner.buffers.clone(),
        );
        Arc::get_mut(&mut result.inner).expect("fresh reference").arguments =
            self.inner.arguments.clone();
        result
    }

    // ────────────────────── bound-memory link ──────────────────────

    /// Seed this kernel's own tabulation table with `data` under `id` — the
    /// write side of "the data travels with the value"
    /// (docs/language/2026-09-09-composition-is-linking.md §6). A kernel over
    /// bound memory (`DiscreteManifold::kernel`, `BilinearSampler::kernel`)
    /// calls this once, at the point its data exists, so every later
    /// composition — `.at`, `.add`, `Kernel::sum`, a reduction body, … —
    /// carries the tabulation forward with no caller gathering a binding by
    /// hand.
    ///
    /// `id` need not already be a buffer this kernel's own arena declares:
    /// the table is independent of arena structure — it travels with
    /// whichever fragment reads that identity once the two are composed
    /// together — which is what lets a table be seeded on a leaf kernel
    /// before it is spliced into a larger one.
    ///
    /// # Panics
    ///
    /// Panics if `id` already names different data in this kernel's table
    /// (see [`Kernel`]'s combinators, which enforce the same invariant on
    /// every merge).
    #[must_use]
    pub fn with_buffer_data(&self, id: BufferIdentity, data: Arc<[f32]>) -> Self {
        self.with_bindings(&BTreeMap::from([(id, data)]))
    }

    fn with_bindings(&self, bindings: &BTreeMap<BufferIdentity, Arc<[f32]>>) -> Self {
        let mut buffers = self.inner.buffers.clone();
        merge_buffer_data(&mut buffers, bindings);
        let data = &*self.inner;
        let (term, layout) = match &data.built {
            Built::Extracted => (Built::Extracted, Memo::built(self.layout().clone())),
            Built::Piece => (Built::Piece, Memo::built(self.layout().clone())),
            Built::Projection(graph, index) => {
                (Built::Projection(Arc::clone(graph), *index), Memo::empty())
            }
            Built::Apply(op, operands) => {
                let term = Built::Apply(*op, operands.clone());
                let layout = Memo::empty();
                (term, layout)
            }
        };
        Self {
            result: core::marker::PhantomData,
            inner: Arc::new(KernelData {
                arguments: data.arguments.clone(),
                ports: None,
                signature: std::sync::OnceLock::new(),
                operations: std::sync::OnceLock::new(),
                built: term,
                layout,
                env: data.env.clone(),
                buffers,
            }),
        }
    }

    /// Transfer a source's captured values to a transformed term, retaining
    /// only declarations the new expression actually reaches.
    ///
    /// # Panics
    /// As for [`Self::with_buffer_data`], conflicting values of a binding
    /// identity are an error.
    #[must_use]
    pub fn with_reachable_buffers_from(self, source: &Self) -> Self {
        if source.inner.buffers.is_empty() || Arc::ptr_eq(&self.inner, &source.inner) {
            return self;
        }
        let linked = self.linked();
        self.transfer_reachable(source, &linked)
    }

    /// Inspect the same expansion that determines which captures survive.
    /// The returned kernel preserves its original reference boundaries.
    /// The inspector sees the linked expression before buffer transfer.
    ///
    /// # Panics
    /// Conflicting tabulations of a binding identity are an error, as in
    /// [`Self::with_reachable_buffers_from`].
    #[must_use]
    pub fn inspect_reachable_from<T>(
        self,
        source: &Self,
        inspect: impl FnOnce(&Self) -> T,
    ) -> (Self, T) {
        let linked = self.linked();
        let facts = inspect(&linked);
        (self.transfer_reachable(source, &linked), facts)
    }

    fn transfer_reachable(self, source: &Self, linked: &Self) -> Self {
        let bindings: BTreeMap<_, _> = linked
            .buffers()
            .iter()
            .filter_map(|b| {
                source
                    .inner
                    .buffers
                    .get(&b.id)
                    .map(|data| (b.id, Arc::clone(data)))
            })
            .collect();
        if bindings.is_empty() {
            self
        } else {
            self.with_bindings(&bindings)
        }
    }

    /// The tabulations this kernel carries, by the [`BufferIdentity`] each
    /// was seeded under ([`Kernel::with_buffer_data`]) — every buffer a
    /// consumer (`Lattice::compile`) can bind without gathering a binding
    /// separately from the kernel that reads it.
    pub fn buffer_data(&self) -> impl Iterator<Item = (BufferIdentity, &Arc<[f32]>)> {
        self.inner.buffers.iter().map(|(id, data)| (*id, data))
    }
}

/// A kernel admitted as an argument of a program being built in an arena
/// ([`ExprArena::admit`]): checked closed and reading no table, its uniforms
/// declared there in its own order. It is what [`ExprArena::apply`] takes,
/// so no argument is applied without those two checks; that the arena it is
/// applied in declared its uniforms is `apply`'s own assertion, since a
/// fold's body is built in a copy of the arena that admitted it
/// ([`ExprArena::open_fold`]), which a borrow of that arena could not name.
#[derive(Clone, Copy)]
pub struct Argument<'k>(&'k Kernel);

/// **Application is contramap, in an arena.** A `kernel!` entry that takes a
/// kernel-typed parameter, `k: impl Fn(f32, f32) -> f32`, runs lowering's
/// steps when it is called, and `k(u, v)` in its body is one of them
/// (docs/language/2026-09-25-the-language-is-kernel.md, Phase D-a).
///
/// What `k(u, v)` denotes. A kernel is a function of the coordinate map:
/// `⟦k⟧ : (S → ℝ²) → (S → ℝ)`, with `X`, `Y` the map's two components and
/// `DX`, `DY` derivatives in the sample `s ∈ S`. Applying it precomposes
/// the map: `⟦k(u, v)⟧(φ) = ⟦k⟧(s ↦ (⟦u⟧(φ)(s), ⟦v⟧(φ)(s)))`. That is
/// [`Kernel::at`], and the term is the same, `k[X := u, Y := v]` — the IR's
/// own substitution, [`ExprArena::substitute_vars_with`], the arena-level
/// sibling of the one `at` makes over a kernel's DAG — one canonical key
/// with `at`'s, for an argument that names no other kernel. One that does,
/// applied at `(X, Y)`, keeps the name ([`ExprArena::apply`]) where `at`
/// expands it: the same program, under another key. A `Dwrt` in `k`
/// survives the substitution, so a derivative in an argument is taken in
/// the sample, by the chain rule, as it is under `at`
/// (`derivative_under_warp.rs`): `DX` of `X·X` applied at `(2X, Y)` is
/// `8X`, not the `4X` that `2x` evaluated at `2X` would be.
///
/// Binders. An application inside a fold's body happens while that fold is
/// open: its index is a placeholder, and the folds around the hole choose
/// their binders only when they close ([`ExprArena::close_fold`]), after
/// the argument is in — the lowest slot no fold in the body binds, the
/// argument's folds among them. So the argument keeps its own binders, the
/// folds around it take others, and the hole's coordinates may read those
/// folds' indices: nothing is captured, with no second binder rule beside
/// [`ExprArena::close_over`]'s.
impl ExprArena {
    /// Admit `kernel` as an argument of the program this arena builds, and
    /// declare its uniforms here, in its own declaration order, read or not
    /// — after whatever this arena declared before (an entry's own
    /// parameters), and once each: an instance admitted twice, or shared
    /// with an earlier argument, is declared where it first appears. That is
    /// the order `Kernel`'s combinators declare an operand's in, so a
    /// positional binding of the composed program reads it off the
    /// composition.
    ///
    /// # Panics
    ///
    /// If `kernel` reads a table — a buffer declared or carried: the
    /// language has none (D3 of docs/language/2026-09-25-the-language-is-kernel.md)
    /// — or is open ([`ExprArena::free_index`]): an index no fold in it binds
    /// would be bound by whichever fold this arena builds around its
    /// application, as [`Kernel::by_ref`] refuses a name for one.
    pub fn admit<'k>(&mut self, kernel: &'k Kernel) -> Argument<'k> {
        assert!(
            kernel.buffers().is_empty() && kernel.buffer_data().next().is_none(),
            "a kernel-typed argument reads a table, and the language has none (D3 of \
             docs/language/2026-09-25-the-language-is-kernel.md): pass a kernel over \
             uniforms",
        );
        let open = kernel.root().free_index();
        assert!(
            open.is_none(),
            "a kernel-typed argument reads Var({}), an index no fold in it binds, which \
             a fold around its application would bind: an argument is closed (D4 of \
             docs/language/2026-09-25-the-language-is-kernel.md)",
            open.unwrap_or_default(),
        );
        for decl in kernel.uniforms() {
            self.declare_uniform(*decl);
        }
        Argument(kernel)
    }

    /// Apply an admitted argument through the same contramap as Rust
    /// composition. Only the coordinate terms cross into the kernel. The
    /// linker retains the same named definitions in either spelling.
    ///
    /// # Panics
    ///
    /// If this arena does not declare `argument`'s uniforms — it, or the
    /// arena it was copied from to build a fold's body, did not
    /// [`admit`](Self::admit) it. Spliced here, they would be declared in
    /// the order this application reads them, and only those it reads,
    /// which is not the order a positional binding of the composed program
    /// reads off its parameters (D-a and O3 of
    /// docs/language/2026-09-25-the-language-is-kernel.md).
    ///
    pub fn apply(&mut self, argument: &Argument<'_>, [u, v]: [ExprId; 2]) -> ExprId {
        let Argument(kernel) = *argument;
        let declared = |decl: &UniformDecl| self.uniforms().iter().any(|d| d.id == decl.id);
        assert!(
            kernel.uniforms().iter().all(declared),
            "a kernel-typed argument applied in an arena that did not admit it: its \
             uniforms would be declared in the order this application reads them, not \
             its own (D-a of docs/language/2026-09-25-the-language-is-kernel.md)",
        );
        let map = [u, v].map(|id| {
            let mut arena = ExprArena::new();
            let root = arena.splice_term(self.term(id));
            Kernel::from_parts(arena, root)
        });
        self.splice_term(kernel.at(map).term())
    }
}

impl<T> Kernel<T> {
    /// Construct a typed kernel from the formal arguments of a kernel entry.
    #[doc(hidden)]
    pub fn definition<const N: usize>(
        body: impl FnOnce(ExprArena, [ExprId; N]) -> (ExprArena, ExprId),
    ) -> Kernel<T, N> {
        let mut arena = ExprArena::new();
        let key = core::array::from_fn(|i| {
            arena.push_param(u8::try_from(i).expect("kernel parameter index"))
        });
        let (source, root) = body(arena, key);
        let (layout, env) = layout_of(&source, &[root]);
        let mut field = Kernel::wrap(layout, env, BTreeMap::new());
        Arc::get_mut(&mut field.inner).expect("fresh kernel").ports =
            Some(alloc::boxed::Box::new(crate::ir::variance::Residual {
                source,
                root,
                key: key.to_vec(),
            }));
        Kernel {
            inner: field.inner,
            result: core::marker::PhantomData,
        }
    }
}
impl Kernel<Word> {
    /// Splice each field once, preserving shared inputs and backing tables.
    fn build_word<const N: usize>(
        fields: [&Kernel; N],
        body: impl FnOnce(ExprArena, [ExprId; N]) -> (ExprArena, ExprId),
    ) -> Self {
        let mut arena = ExprArena::default();
        let mut tables = BTreeMap::new();
        let args = fields.map(|field| {
            merge_buffer_data(&mut tables, &field.inner.buffers);
            arena.splice_term(field.term())
        });
        let (arena, root) = body(arena, args);
        let mut result = Kernel::from_parts_carrying(arena, root, tables);
        Arc::get_mut(&mut result.inner).expect("fresh word").arguments = products(fields);
        result.typed()
    }

    /// `self << bits` — a logical shift of the lane's bit pattern.
    ///
    /// The count is pushed as a `Const` operand, which the emitter folds into
    /// the hardware shift immediate.
    ///
    /// # Panics
    ///
    /// Panics if `bits` is not below [`ShiftCount::WORD_BITS`] — a 32-bit lane
    /// has no bits there.
    #[must_use]
    pub fn shl(&self, bits: u32) -> Self {
        shifted(&self.expression(), OpKind::Shl, bits).typed()
    }

    /// Bitwise OR of two lane patterns.
    #[must_use]
    pub fn or(&self, rhs: &Self) -> Self {
        self.expression().or(&rhs.expression()).typed()
    }

    /// Bitwise AND of two lane patterns.
    #[must_use]
    pub fn and(&self, rhs: &Self) -> Self {
        self.expression().and(&rhs.expression()).typed()
    }

    /// View the same bit pattern as an unrefined scalar expression.
    /// For word output, pass the typed kernel directly to the lattice.
    #[must_use]
    pub fn into_kernel(self) -> Kernel {
        self.typed()
    }

    /// The word `word`, in every lane.
    #[must_use]
    pub fn word(word: u32) -> Self {
        Kernel::literal(Lit::Int(word as i32)).typed()
    }

    /// Bitwise exclusive or of two lane patterns: addition in GF(2), lane by
    /// lane and bit by bit. A NOT is the exclusive or with `u32::MAX`.
    #[must_use]
    pub fn xor(&self, rhs: &Self) -> Self {
        self.expression()
            .combine(&rhs.expression(), OpKind::BitXor)
            .typed()
    }

    /// `self >> bits`, zeros shifted in.
    ///
    /// # Panics
    ///
    /// Panics if `bits` is not below [`ShiftCount::WORD_BITS`].
    #[must_use]
    pub fn shr(&self, bits: u32) -> Self {
        shifted(&self.expression(), OpKind::Shr, bits).typed()
    }

    /// The number of bits set, `0..=32`.
    #[must_use]
    pub fn popcount(&self) -> Int {
        Int {
            inner: self.expression().map(OpKind::Popcount),
        }
    }

    fn dot(&self, other: &Self, acc: &Int, op: OpKind) -> Int {
        Self::build_word(
            [&acc.inner, &self.expression(), &other.expression()],
            |mut arena, [acc, a, b]| {
                let root = arena.push_ternary(op, acc, a, b);
                (arena, root)
            },
        )
        .int()
    }

    /// Signed 4-byte dot product accumulated into `acc`:
    /// `acc + sum_{k=0..4} (self_k as i8 as i32) * (other_k as i8 as i32)`.
    #[must_use]
    pub fn idot(&self, other: &Self, acc: &Int) -> Int {
        self.dot(other, acc, OpKind::IDot)
    }

    /// Unsigned 4-byte dot product accumulated into `acc`:
    /// `acc + sum_{k=0..4} (self_k as u8 as i32) * (other_k as u8 as i32)`.
    #[must_use]
    pub fn udot(&self, other: &Self, acc: &Int) -> Int {
        self.dot(other, acc, OpKind::UDot)
    }

    /// Mixed unsigned×signed 4-byte dot product accumulated into `acc`:
    /// `acc + sum_{k=0..4} (self_k as u8 as i32) * (other_k as i8 as i32)`.
    #[must_use]
    pub fn uidot(&self, other: &Self, acc: &Int) -> Int {
        self.dot(other, acc, OpKind::UIDot)
    }

    /// The same bits, read as a two's complement integer.
    #[must_use]
    pub fn int(self) -> Int {
        Int {
            inner: self.expression(),
        }
    }

    /// A sixteen-entry byte table applied to each byte of `x`: byte `k` of
    /// the result is byte `x_k & 15` of row `row` of `table`, a row being its
    /// four words read as sixteen little-endian bytes. `row` is floored and
    /// clamped to the table's rows, as a [`Kernel`] read of a table clamps
    /// its coordinates. The table is an operand: its contents are bound with
    /// the kernel, captured or per call, and never compiled in.
    ///
    /// A table is a `Buffer` the caller declares; `pixelflow-core`'s
    /// `WordParam` is the way to one.
    ///
    /// # Panics
    ///
    /// Panics unless `table` is four words wide.
    #[must_use]
    pub fn lookup(table: BufferDecl, row: &Kernel, x: &Self) -> Self {
        assert_lookup_table(&table);
        Self::build_word([row, &x.expression()], |mut arena, [row, x]| {
            let slot = arena.declare_buffer(table);
            let buffer = arena.push_buffer(slot);
            let root = arena.push_ternary(OpKind::Lookup, buffer, row, x);
            (arena, root)
        })
    }

    /// The same bits, read as an unsigned cost that saturates.
    #[must_use]
    pub fn cost(self) -> Cost {
        Cost {
            inner: self.expression(),
        }
    }

    /// `⊕_{i ∈ range} body(i)`: the exclusive or of a word per index, `0`
    /// over an empty range. The sum in GF(2): a row of a
    /// bit matrix applied to a packed vector is the exclusive or of the
    /// columns its set bits pick. Paths that two terms share cancel; when
    /// they must not, [`Kernel::<Word>::or_over`] is the fold.
    ///
    /// The index is a real, as every fold's is; `trunc_to_int` makes a word
    /// of it.
    ///
    /// # Panics
    ///
    /// As [`Kernel::over`].
    #[must_use]
    pub fn xor_over(range: core::ops::Range<u32>, body: impl FnOnce(&Kernel) -> Self) -> Self {
        Kernel::over(Monoid::XOR, range, |i| body(i).into_kernel()).typed()
    }

    /// `⋁_{i ∈ range} body(i)`: the bitwise or of a word per index, `0` over
    /// an empty range. Reachability over a Boolean matrix is the or of ands:
    /// a bit set by two terms stays set, where [`Kernel::<Word>::xor_over`] would
    /// cancel it.
    ///
    /// It folds under [`Monoid::ANY`], the one monoid whose operation is a
    /// bitwise or of lane patterns: on masks it is the quantifier, on words
    /// the or, and its identity is the all-clear lane either way, the same
    /// 32 zero bits as the word `0`.
    ///
    /// # Panics
    ///
    /// As [`Kernel::over`].
    #[must_use]
    pub fn or_over(range: core::ops::Range<u32>, body: impl FnOnce(&Kernel) -> Self) -> Self {
        Kernel::over(Monoid::ANY, range, |i| body(i).into_kernel()).typed()
    }
}

/// Words in a [`Kernel::<Word>::lookup`] row: sixteen bytes.
pub(crate) const LOOKUP_WORDS: u32 = 4;

/// Refuse a table that is not [`LOOKUP_WORDS`] wide: the one check, made
/// where a lookup is built and again where its expansion reads the row.
pub(crate) fn assert_lookup_table(table: &BufferDecl) {
    assert_eq!(
        table.width, LOOKUP_WORDS,
        "a lookup table is four words wide: one row of sixteen bytes"
    );
}

/// `value` shifted by `op` (`Shl`, `Shr` or `Sar`) by the literal `bits`.
///
/// # Panics
///
/// Panics if `bits` is not below [`ShiftCount::WORD_BITS`]: a 32-bit lane has
/// no bits there.
fn shifted(value: &Kernel, op: OpKind, bits: u32) -> Kernel {
    let Some(shift) = ShiftCount::from_literal(bits as f32) else {
        panic!("{op:?} of {bits} on a 32-bit lane");
    };
    let count = Kernel::constant(shift.literal());
    Kernel::apply(op, alloc::vec![value.clone(), count])
}

/// An 8×8 matrix of bits in every lane, applied to each byte of a word.
///
/// A byte is a vector of eight bits, its bit `c` (of weight `2^c`) being
/// component `c`. The matrix is its eight **columns**, and column `c` is the
/// byte the matrix makes of `1 << c`: bit `r` of column `c` is the entry in row
/// `r`, column `c`. For a graph of eight vertices, column `c` is the set of
/// vertices `c` leads to.
///
/// Two words hold it: columns 0 to 3 in the first and 4 to 7 in the second,
/// the lowest numbered in the least significant byte. [`BitMatrix::pack`] is
/// that layout, for a table filled by the host, so no caller writes it out.
///
/// The matrix is a value like any other. Its words may be constants, reads of
/// a table captured or bound per call, or different in every lane, and a bound
/// one is replaced without compiling again.
///
/// There are two products and each says which it is, because they answer
/// different questions and both look plausible:
///
/// - [`xor_of_ands`](Self::xor_of_ands) is linear algebra over GF(2). Two paths
///   from one bit to another cancel.
/// - [`or_of_ands`](Self::or_of_ands) is the Boolean product: reachability,
///   dependency, legality. A bit reached twice is reached.
///
/// The product of two matrices needs no operation of its own. Its columns are
/// `A` applied to the columns of `B`, which are bytes, so it is `A`'s product
/// with each of `B`'s two words, by either rule, and
/// `(A·B)·x = A·(B·x)`:
///
/// ```
/// use pixelflow::{BitMatrix, Kernel, Word};
/// let a = BitMatrix::constant([2, 4, 8, 16, 32, 64, 128, 0]);
/// let b = BitMatrix::pack([1, 3, 7, 15, 31, 63, 127, 255]).map(Kernel::<Word>::word);
/// let ab = BitMatrix::from_words(b.map(|word| a.or_of_ands(&word)));
/// ```
///
/// A matrix is not a word, so it cannot be passed as the operand:
///
/// ```compile_fail,E0308
/// use pixelflow::BitMatrix;
/// let a = BitMatrix::constant([0; 8]);
/// let wrong = a.xor_of_ands(&a);
/// ```
#[derive(Clone)]
pub struct BitMatrix {
    words: [Kernel<Word>; 2],
}

impl BitMatrix {
    /// The two words that hold the matrix with these columns, column 0 first:
    /// what a table of matrices is filled with.
    #[must_use]
    pub const fn pack(columns: [u8; 8]) -> [u32; 2] {
        let [a, b, c, d, e, f, g, h] = columns;
        [
            u32::from_le_bytes([a, b, c, d]),
            u32::from_le_bytes([e, f, g, h]),
        ]
    }

    /// The matrix with these columns, column 0 first, in every lane.
    #[must_use]
    pub fn constant(columns: [u8; 8]) -> Self {
        Self::from_words(Self::pack(columns).map(Kernel::<Word>::word))
    }

    /// The matrix `words` holds, in the order [`BitMatrix::pack`] gives them.
    #[must_use]
    pub const fn from_words(words: [Kernel<Word>; 2]) -> Self {
        Self { words }
    }

    /// Each byte of `x` through this matrix over GF(2): the exclusive or of
    /// the columns its set bits pick.
    ///
    /// `A·(x ⊕ y) = A·x ⊕ A·y`, exactly.
    #[must_use]
    pub fn xor_of_ands(&self, x: &Kernel<Word>) -> Kernel<Word> {
        self.product(x, OpKind::BitMatXor)
    }

    /// Each byte of `x` through this matrix over the Boolean semiring: the or
    /// of the columns its set bits pick.
    ///
    /// `A·(x ∨ y) = A·x ∨ A·y`, exactly.
    #[must_use]
    pub fn or_of_ands(&self, x: &Kernel<Word>) -> Kernel<Word> {
        self.product(x, OpKind::BitMatOr)
    }

    fn product(&self, x: &Kernel<Word>, op: OpKind) -> Kernel<Word> {
        let [m0, m1] = &self.words;
        let operands = [m0, m1, x].map(|word| word.expression());
        Kernel::apply(op, operands.into()).typed()
    }
}

/// A kernel whose lanes are two's complement 32-bit integers, with wrapping
/// arithmetic: every operation is exact modulo 2³² and the same on every
/// target, for every pattern of its operands.
///
/// The arithmetic half of the word domain, as [`Kernel<Word>`] is the bitwise half;
/// they are one lane, and [`Int::bits`] and [`Kernel::<Word>::int`] cross between them
/// at no cost. A count of set bits and a dot product of small
/// integers are `Int`s; a cost, which must not wrap, is a [`Cost`]. [`Int::to_real`] is the conversion to a
/// number.
#[derive(Clone)]
pub struct Int {
    inner: Kernel,
}

impl Int {
    /// The integer `value`, in every lane.
    #[must_use]
    pub fn constant(value: i32) -> Self {
        Self {
            inner: Kernel::literal(Lit::Int(value)),
        }
    }

    fn combine(&self, rhs: &Self, op: OpKind) -> Self {
        Self {
            inner: self.inner.combine(&rhs.inner, op),
        }
    }

    /// `self + rhs`, wrapping.
    #[must_use]
    pub fn add(&self, rhs: &Self) -> Self {
        self.combine(rhs, OpKind::IAdd)
    }

    /// `self - rhs`, wrapping.
    #[must_use]
    pub fn sub(&self, rhs: &Self) -> Self {
        self.combine(rhs, OpKind::ISub)
    }

    /// `self · rhs`, wrapping: the low 32 bits of the product.
    #[must_use]
    pub fn mul(&self, rhs: &Self) -> Self {
        self.combine(rhs, OpKind::IMul)
    }

    /// The lesser of the two, signed.
    #[must_use]
    pub fn min(&self, rhs: &Self) -> Self {
        self.combine(rhs, OpKind::IMin)
    }

    /// The greater of the two, signed.
    #[must_use]
    pub fn max(&self, rhs: &Self) -> Self {
        self.combine(rhs, OpKind::IMax)
    }

    /// `floor(self / 2^bits)`: the arithmetic shift right, the sign shifted
    /// in.
    ///
    /// # Panics
    ///
    /// Panics if `bits` is not below [`ShiftCount::WORD_BITS`].
    #[must_use]
    pub fn sar(&self, bits: u32) -> Self {
        Self {
            inner: shifted(&self.inner, OpKind::Sar, bits),
        }
    }

    /// The same bits, as a word.
    #[must_use]
    pub fn bits(self) -> Kernel<Word> {
        self.inner.typed()
    }

    /// The nearest real (`IntToFloat`): exact below 2²⁴ in magnitude.
    #[must_use]
    pub fn to_real(&self) -> Kernel {
        self.inner.map(OpKind::IntToFloat)
    }

    /// `Σ_{i ∈ range} body(i)`, wrapping, `0` over an empty
    /// range: exact modulo 2³², so the order the backend sums in
    /// cannot change the answer.
    ///
    /// The index is a real, as every fold's is; `trunc_to_int` makes a word
    /// of it.
    ///
    /// # Panics
    ///
    /// As [`Kernel::over`].
    #[must_use]
    pub fn sum_over(range: core::ops::Range<u32>, body: impl FnOnce(&Kernel) -> Self) -> Self {
        Self {
            inner: Kernel::over(Monoid::ISUM, range, |i| body(i).inner),
        }
    }
}

/// A kernel whose lanes are costs: whole numbers from `0` to `2³² − 1`, where
/// the greatest means "too expensive" and nothing is dearer.
///
/// Costs add, and the cheaper of two is taken. A sum past the top stays at the
/// top, so an overflowing cost never comes back as a cheap one. Both
/// operations are exact on every pattern and the same on every target, both
/// commute and associate, and addition distributes over the minimum:
/// `a + min(b, c) = min(a + b, a + c)`. `0` is free and `u32::MAX` is the
/// minimum's identity, which addition cannot lower. That is the min-plus
/// semiring, whose matrix product is a shortest path or a cheapest schedule.
/// Two sums that both reach the top tie.
///
/// [`Int`] is the other algebra on the same lane: it is signed and it wraps,
/// so adding under it can turn the dearest cost into the cheapest, and its
/// `min` calls every cost from `2³¹` up negative. The two are different types
/// for that reason. [`Kernel<Word>`] is the way between them, spelled out:
/// `int.bits().cost()`.
///
/// ```
/// use pixelflow::Cost;
/// let either = Cost::constant(1).min(&Cost::constant(2));
/// ```
///
/// A cost and an integer do not mix:
///
/// ```compile_fail,E0308
/// use pixelflow::{Cost, Int};
/// let either = Cost::constant(1).min(&Int::constant(2));
/// ```
///
/// ```compile_fail,E0308
/// use pixelflow::{Cost, Int};
/// let sum = Int::constant(1).add(&Cost::constant(2));
/// ```
#[derive(Clone)]
pub struct Cost {
    inner: Kernel,
}

impl Cost {
    /// The cost `value`, in every lane. `u32::MAX` is the cost no other
    /// exceeds.
    #[must_use]
    pub fn constant(value: u32) -> Self {
        Kernel::<Word>::word(value).cost()
    }

    /// `self + rhs`, and `u32::MAX` where that is more than `u32::MAX`.
    #[must_use]
    pub fn add(&self, rhs: &Self) -> Self {
        Self {
            inner: self.inner.combine(&rhs.inner, OpKind::UAddSat),
        }
    }

    /// The cheaper of the two.
    #[must_use]
    pub fn min(&self, rhs: &Self) -> Self {
        Self {
            inner: self.inner.combine(&rhs.inner, OpKind::UMin),
        }
    }

    /// The same bits, as a word.
    #[must_use]
    pub fn bits(self) -> Kernel<Word> {
        self.inner.typed()
    }

    /// `Σ_{i ∈ range} body(i)`, stopping at `u32::MAX`, and `0` over an empty
    /// range. Saturating addition of unsigned
    /// words associates, so the order the backend sums in cannot change the
    /// answer.
    ///
    /// The index is a real, as every fold's is; `trunc_to_int` makes a word
    /// of it.
    ///
    /// # Panics
    ///
    /// As [`Kernel::over`].
    #[must_use]
    pub fn sum_over(range: core::ops::Range<u32>, body: impl FnOnce(&Kernel) -> Self) -> Self {
        Self {
            inner: Kernel::over(Monoid::SATURATING_SUM, range, |i| body(i).inner),
        }
    }

    /// The cheapest `body(i)` for `i ∈ range`, and `u32::MAX` over an empty
    /// range.
    ///
    /// # Panics
    ///
    /// As [`Kernel::over`].
    #[must_use]
    pub fn min_over(range: core::ops::Range<u32>, body: impl FnOnce(&Kernel) -> Self) -> Self {
        Self {
            inner: Kernel::over(Monoid::UMIN, range, |i| body(i).inner),
        }
    }
}

impl Kernel {
    /// Once per immutable definition, independently of traversal, hardware
    /// and pricing. A bare reference inherits its definition's summary.
    ///
    /// # Panics
    /// Only expressions closed over all reduction indices can be summarized.
    #[must_use]
    pub fn operations(&self) -> &crate::ir::operations::OperationSummary {
        let mut field = self;
        while let crate::ir::ExprData::Ref(k) = field.root().get() {
            field = k.kernel();
        }
        field.inner.operations.get_or_init(|| {
            alloc::boxed::Box::new(crate::ir::operations::OperationSummary::of(field))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::fold::{Bound, Fold, FoldHeader};

    /// `k`'s term built in an open arena of its own — the form a builder
    /// works in, for the tests that pin node positions.
    fn opened(k: &Kernel) -> (ExprArena, ExprId) {
        let mut arena = ExprArena::new();
        let root = arena.splice_term(k.term());
        (arena, root)
    }

    /// The count is still checked at runtime; the OPERAND no longer needs
    /// checking, because `Kernel::x().shl(32)` does not compile at all now —
    /// `shl` exists only on [`Kernel<Word>`], which only `trunc_to_int` produces.
    #[test]
    #[should_panic(expected = "32-bit lane")]
    fn shl_past_the_lane_is_refused() {
        let _refused = Kernel::x().trunc_to_int().shl(32);
    }

    /// The builder refuses a fold past 2²⁴ as `kernel!` does: both answer to
    /// `KnownRange::admits`, the one statement of the contract. The builder
    /// meets it in `FoldHeader::new`, whose `KnownRange::new` panics with the
    /// message pinned here; `kernel!` asks `admits` while lowering a literal
    /// range, and refuses in its own words before any header is built. Before,
    /// `kernel!` refused and this summed the wrong terms without a word.
    #[test]
    #[should_panic(expected = "ends at most at 16777216 (2^24)")]
    fn a_fold_past_the_exact_bound_is_refused_by_the_builder_too() {
        let past = u32::try_from(Fold::EXACT_BOUND + 1).expect("2^24 + 1 fits u32");
        let _refused = Kernel::over(Monoid::SUM, 16_777_100..past, |i| i.clone());
    }

    /// A fold's layout — the graph a kernel is, in `dag.iter()` order, each
    /// node with its children's positions: the body from its root, first
    /// child first, then the fold. A layout, not a meaning, pinned because a
    /// compile is not promised to be blind to it. (It was pinned on the arena
    /// form, `close_over`'s own order — the binder's index first, then `Y`,
    /// then `X` — which is not what a kernel is once it is laid out.)
    #[test]
    fn a_fold_is_laid_out_body_first_then_the_fold() {
        let fold = Kernel::sum_over(4, |i| Kernel::x().mul(i).add(&Kernel::y()));
        let binder = Binder::from_slot(0).expect("slot 0");
        let acc = Binder::from_slot(1).expect("slot 1");
        let header = FoldHeader::new(Fold::new(binder, acc), Bound::Lit(0), Bound::Lit(4));
        assert_eq!(
            nodes_of(&fold),
            [
                (ExprData::Const(Lit::Real(0.0)), alloc::vec![]),
                (ExprData::Var(Axis::X.var()), alloc::vec![]),
                (ExprData::Var(binder.var()), alloc::vec![]),
                (ExprData::Op(OpKind::Mul), alloc::vec![1, 2]),
                (ExprData::Var(Axis::Y.var()), alloc::vec![]),
                (ExprData::Op(OpKind::Add), alloc::vec![3, 4]),
                (ExprData::Var(acc.var()), alloc::vec![]),
                (ExprData::Op(OpKind::Add), alloc::vec![5, 6]),
                (ExprData::Fold(header), alloc::vec![0, 7]),
            ],
        );
    }

    /// A literal equal to a fold's bound, built after the fold, is a node of
    /// its own after the fold: a known bound is the fold's data, so nothing
    /// the fold holds is there for the literal to intern to (plan L1,
    /// docs/language/2026-10-20-a-bound-is-a-value.md). `combine` copies the
    /// fold's kernel and then splices the divisor, so the divisor is the
    /// later node.
    #[test]
    fn a_literal_equal_to_a_bound_lands_after_its_fold() {
        let mean = Kernel::sum_over(4, |i| Kernel::x().mul(i)).div(&Kernel::constant(4.0));
        let (arena, root) = opened(&mean);
        let mut reached = arena.dag().side_table(false);
        for n in arena.at(root).descendants() {
            reached[n] = true;
        }
        let live = |n: &Node<'_, ExprData>| reached[*n];
        let fold = arena
            .dag()
            .iter()
            .filter(live)
            .find(|n| matches!(**n, ExprData::Fold(_)))
            .expect("a live fold");
        let fours: Vec<Node<'_, ExprData>> = arena
            .dag()
            .iter()
            .filter(live)
            .filter(|n| matches!(**n, ExprData::Const(Lit::Real(v)) if v == 4.0))
            .collect();
        assert_eq!(
            fours.len(),
            1,
            "one 4.0, the divisor: {}",
            arena.display(root)
        );
        assert!(
            fours[0] > fold,
            "the divisor follows the fold: {}",
            arena.display(root)
        );
        assert_eq!(
            fold.child_count(),
            2,
            "the fold's two children are its init and step"
        );
    }

    /// A hand-built arena that names the retired Z axis is refused where it
    /// would become a kernel. `Var` still carries reduction indices and the
    /// rewrite tier's pattern metavariables, so the arena cannot refuse the
    /// node itself; this is the boundary where it means a coordinate.
    #[test]
    #[should_panic(expected = "which was the Z coordinate")]
    fn an_arena_naming_a_retired_axis_is_not_a_kernel() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let z = a.push_var(2);
        let root = a.push_binary(OpKind::Add, x, z);
        let _refused = Kernel::from_parts(a, root);
    }

    /// And the same for W, so neither index is quietly readmitted.
    #[test]
    #[should_panic(expected = "which was the W coordinate")]
    fn the_fourth_axis_is_refused_too() {
        let mut a = ExprArena::new();
        let w = a.push_var(3);
        let _refused = Kernel::from_parts(a, w);
    }

    #[test]
    fn two_uniform_instances_are_two_arguments() {
        let u = Uniform::new(0.0);
        assert_eq!(u, u, "one instance is one argument");
        assert_ne!(
            Uniform::new(0.0),
            Uniform::new(0.0),
            "two instances are two arguments"
        );
    }

    // ───────────── the data travels with the value ─────────────

    /// [`Kernel::with_buffer_data`] seeds an entry [`Kernel::buffer_data`]
    /// reads straight back — the write and read sides of the carried table
    /// agree, a leaf kernel needs no arena declaration to carry one, and a
    /// fresh kernel carries none.
    #[test]
    fn with_buffer_data_round_trips_through_buffer_data() {
        assert_eq!(Kernel::constant(0.0).buffer_data().count(), 0);

        let id = BufferIdentity::mint();
        let data: Arc<[f32]> = Arc::from([1.0f32, 2.0, 3.0].as_slice());
        let seeded = Kernel::constant(0.0).with_buffer_data(id, Arc::clone(&data));

        let found: Vec<_> = seeded.buffer_data().collect();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, id);
        assert!(Arc::ptr_eq(found[0].1, &data));
    }

    fn read_buffer(id: BufferIdentity) -> Kernel {
        let mut a = ExprArena::new();
        let buf = a.declare_buffer(crate::ir::arena::BufferDecl {
            id,
            width: 1,
            height: 1,
        });
        let z = a.push_const(0.);
        let read = a.push_gather(buf, z, z);
        Kernel::from_parts(a, read)
    }

    #[test]
    fn a_bound_set_can_select_one_named_buffer_and_an_axis() {
        let id = BufferIdentity::mint();
        let field = read_buffer(id)
            .by_ref()
            .add(&read_buffer(BufferIdentity::mint()))
            .add(&Kernel::x());
        let (key, _) = field.linked().term().factor_over(|input| {
            matches!(input, crate::ir::variance::KernelInput::X)
                || matches!(input, crate::ir::variance::KernelInput::Buffer(b) if b.id == id)
        });
        assert_eq!(key.value.len(), 2);
        assert!(key.schedule.is_empty());
    }

    #[test]
    fn a_bulk_transfer_keeps_only_used_captures_and_preserves_unbound_inputs() {
        let [x, y, unused, input] = core::array::from_fn(|_| BufferIdentity::mint());
        let a: Arc<[f32]> = Arc::from([1.]);
        let b: Arc<[f32]> = Arc::from([2.]);
        let source = Kernel::x()
            .with_buffer_data(x, Arc::clone(&a))
            .with_buffer_data(unused, Arc::from([7.]))
            .with_buffer_data(y, Arc::clone(&b));
        let field = read_buffer(x)
            .by_ref()
            .add(&read_buffer(y))
            .add(&read_buffer(input));
        let result = field.clone().with_reachable_buffers_from(&source);
        assert!(field.buffer_data().next().is_none());
        assert_eq!(result.buffer_data().count(), 2);
        assert!(Arc::ptr_eq(&result.inner.buffers[&x], &a));
        assert!(Arc::ptr_eq(&result.inner.buffers[&y], &b));
        assert!(result.linked().buffers().iter().any(|d| d.id == input));
    }

    #[test]
    fn inspect_and_transfer_share_the_expansion_but_preserve_the_reference() {
        let [used, unused] = core::array::from_fn(|_| BufferIdentity::mint());
        let data = Arc::<[f32]>::from([3.]);
        let source = Kernel::x()
            .with_buffer_data(used, Arc::clone(&data))
            .with_buffer_data(unused, Arc::from([5.]));
        let field = read_buffer(used).by_ref();
        let (result, captures) = field.inspect_reachable_from(&source, |linked| {
            assert!(!linked.term().node().names_a_kernel());
            linked.buffers().iter().map(|d| d.id).collect::<Vec<_>>()
        });
        assert_eq!(captures, [used]);
        assert!(result.term().node().names_a_kernel());
        assert_eq!(result.buffer_data().count(), 1);
        assert!(Arc::ptr_eq(&result.inner.buffers[&used], &data));
    }

    #[test]
    #[should_panic(expected = "names two different tabulations")]
    fn bulk_transfer_refuses_a_second_snapshot_of_the_same_input() {
        let x = BufferIdentity::mint();
        let source = Kernel::x().with_buffer_data(x, Arc::from([1.]));
        let _refused = read_buffer(x)
            .with_buffer_data(x, Arc::from([1.]))
            .with_reachable_buffers_from(&source);
    }

    /// Every combinator that splices a second kernel in — `combine`
    /// (binary arithmetic/comparison), `combine3` (`select`), `sum`, and
    /// `at` — carries a seeded tabulation through to the result, and `map`/
    /// `dwrt`/`over`, which touch only one kernel's own arena, carry it
    /// forward unchanged. One test per chokepoint, all against the same
    /// seeded leaf, so a combinator that forgot to merge shows up as an
    /// empty `buffer_data()` rather than a wrong pixel three call sites away.
    #[test]
    fn every_combinator_carries_a_seeded_tabulation_through() {
        let id = BufferIdentity::mint();
        let data: Arc<[f32]> = Arc::from([7.0f32].as_slice());
        let seeded = Kernel::constant(1.0).with_buffer_data(id, data);
        let plain = Kernel::constant(2.0);

        let carries = |k: &Kernel| k.buffer_data().any(|(found, _)| found == id);

        assert!(carries(&seeded.add(&plain)), "combine (binary) via add");
        assert!(carries(&plain.add(&seeded)), "combine (binary), rhs seeded");
        assert!(
            carries(&Kernel::x().select(&seeded, &plain)),
            "combine3 via select's if_true arm"
        );
        assert!(
            carries(&Kernel::x().select(&plain, &seeded)),
            "combine3 via select's if_false arm"
        );
        assert!(
            carries(&Kernel::sum(&[plain.clone(), seeded.clone()])),
            "sum"
        );
        assert!(
            carries(&plain.at([Kernel::from(&seeded), Kernel::from(Kernel::y())])),
            "at, seeded in the X contramap"
        );
        assert!(carries(&seeded.map(OpKind::Neg)), "map touches only self");
        assert!(carries(&seeded.dwrt(0)), "dwrt touches only self");
        assert!(
            carries(&Kernel::sum_over(3, |i| i.add(&seeded))),
            "over carries its body's table"
        );
    }

    /// Two kernels that read the SAME buffer — the common case of a repeated
    /// glyph in a run, or a texture sampled from two places — merge into one
    /// entry rather than two, because both name the identity with the very
    /// same `Arc`.
    #[test]
    fn two_reads_of_one_identity_merge_into_one_entry() {
        let id = BufferIdentity::mint();
        let data: Arc<[f32]> = Arc::from([1.0f32].as_slice());
        let left = Kernel::x().with_buffer_data(id, Arc::clone(&data));
        let right = Kernel::y().with_buffer_data(id, Arc::clone(&data));

        let merged = left.add(&right);
        assert_eq!(merged.buffer_data().count(), 1);
    }

    /// The other side of that merge: two DIFFERENT tabulations claiming the
    /// same identity is a programming error `BufferIdentity::mint`'s own
    /// contract rules out by construction, so a combinator asserts rather
    /// than silently keeping one arm's data and discarding the other's.
    #[test]
    #[should_panic(expected = "names two different tabulations")]
    fn two_different_tabulations_under_one_identity_is_refused() {
        let id = BufferIdentity::mint();
        let left = Kernel::x().with_buffer_data(id, Arc::from([1.0f32].as_slice()));
        let right = Kernel::y().with_buffer_data(id, Arc::from([1.0f32].as_slice()));
        let _refused = left.add(&right);
    }

    // ───────────────────────── admit / apply ─────────────────────────

    /// `k` admitted into a fresh arena and applied at `(u, v)`, as the
    /// kernel it builds — what an entry taking `k` does with `k(u, v)`.
    fn applied(k: &Kernel, at: impl FnOnce(&mut ExprArena) -> [ExprId; 2]) -> Kernel {
        let mut arena = ExprArena::new();
        let argument = arena.admit(k);
        let at = at(&mut arena);
        let root = arena.apply(&argument, at);
        let (arena, root) = arena.compact(root);
        Kernel::from_parts(arena, root)
    }

    /// `k`'s canonical form with every name expanded. Without `std` there is
    /// no store, so nothing can be named and the kernel is its own linking.
    fn linked_canonical(k: &Kernel) -> crate::ir::key::Canonical {
        k.linked().term().canonical()
    }

    fn key(k: &Kernel) -> crate::ir::key::Canonical {
        k.term().canonical()
    }

    /// Applied under a warp, an argument is `Kernel::at`'s term: one
    /// program, by canonical key, with its uniforms where `at` puts them.
    #[test]
    fn an_application_is_at() {
        let r = Uniform::new(2.5);
        let k = Kernel::x().mul(&Kernel::y()).sub(&r.kernel());
        let warped = applied(&k, |a| {
            let (x, y) = (a.push_var(Axis::X.var()), a.push_var(Axis::Y.var()));
            let one = a.push_const(1.0);
            [
                a.push_binary(OpKind::Add, x, one),
                a.push_binary(OpKind::Mul, y, y),
            ]
        });
        let at = k.at([
            Kernel::x().add(&Kernel::constant(1.0)),
            Kernel::y().mul(&Kernel::y()),
        ]);
        assert_eq!(key(&warped), key(&at));
        assert_eq!(linked_canonical(&warped), linked_canonical(&at));
    }

    /// A derivative in the argument survives the application, to be taken
    /// in the sample: `DX(X·X)` applied at `(2X, Y)` is `at`'s term, `8X`,
    /// not `2x` read at `2X`.
    #[test]
    fn a_derivative_in_an_argument_is_at() {
        let k = Kernel::x().mul(&Kernel::x()).dx();
        let warped = applied(&k, |a| {
            let (x, y) = (a.push_var(Axis::X.var()), a.push_var(Axis::Y.var()));
            let two = a.push_const(2.0);
            [a.push_binary(OpKind::Mul, x, two), y]
        });
        let at = k.at([Kernel::x().mul(&Kernel::constant(2.0)), Kernel::y()]);
        assert_eq!(key(&warped), key(&at));
        assert_eq!(linked_canonical(&warped), linked_canonical(&at));
        assert!(
            warped
                .dag()
                .iter()
                .any(|n| matches!((n.get(), n.child_count()), (ExprData::Op(OpKind::Dwrt), 2))),
            "the derivative is still to be taken"
        );
    }

    /// An argument is applied only in an arena that admitted it, or in a
    /// fold body's copy of one: anywhere else its uniforms would be
    /// declared in the order the application reads them.
    #[test]
    #[should_panic(expected = "an arena that did not admit it")]
    fn an_argument_applied_where_it_was_not_admitted_is_refused() {
        let k = Uniform::new(1.0).kernel().mul(&Kernel::x());
        let mut admitting = ExprArena::new();
        let argument = admitting.admit(&k);
        let mut other = ExprArena::new();
        let (x, y) = (other.push_var(Axis::X.var()), other.push_var(Axis::Y.var()));
        let _refused = other.apply(&argument, [x, y]);
    }

    /// A fold's body is built in a copy of the arena ([`ExprArena::open_fold`]),
    /// which declares what the arena did: an argument admitted before the
    /// fold opened is applied inside it.
    #[test]
    fn an_argument_admitted_before_a_fold_is_applied_inside_it() {
        let k = Uniform::new(1.0).kernel().mul(&Kernel::x());
        let mut arena = ExprArena::new();
        let argument = arena.admit(&k);
        let open = arena.open_fold(0).expect("one fold open");
        let index = open.index();
        let y = arena.push_var(Axis::Y.var());
        let body = arena.apply(&argument, [index, y]);
        let terms = FoldTerms {
            monoid: Monoid::SUM,
            lo: Bound::Lit(0),
            hi: Bound::Lit(3),
        };
        let fold = arena
            .close_fold(open, body, terms)
            .expect("a binder is free");
        assert_eq!(arena.uniforms(), k.uniforms());
        assert!(matches!(*arena.at(fold), ExprData::Fold(_)));
    }

    /// At the sample the term is spliced as it stands, so a name in it
    /// stays a name — the reference a glyph's unit is held by (O1 of the
    /// plan) survives being summed. Under a warp it stays a name too: the
    /// `Apply` of that name, not its body.
    #[test]
    fn at_the_sample_a_name_stays_a_name() {
        let named = Kernel::x().mul(&Kernel::y()).by_ref();
        let here = applied(&named, |a| {
            [a.push_var(Axis::X.var()), a.push_var(Axis::Y.var())]
        });
        assert!(
            matches!(*here.root(), ExprData::Ref(_)),
            "{:?}",
            *here.root()
        );
        let moved = applied(&named, |a| {
            let x = a.push_var(Axis::X.var());
            [x, x]
        });
        assert!(
            matches!(*moved.root(), ExprData::Apply(_)),
            "under a warp the name is applied, not expanded: {:?}",
            *moved.root()
        );
    }

    /// `Ref(k).at(cx, cy)` names the composite and expands to what `k.at`
    /// builds: the choice to expand is a pass's, and it agrees with the
    /// constructor that used to make it
    /// (docs/language/2026-09-09-composition-is-linking.md §8).
    #[test]
    fn at_names_the_composite_and_expansion_agrees_with_inlining() {
        let body = Kernel::x().mul(&Kernel::constant(3.0)).add(&Kernel::y());
        let (cx, cy) = (Kernel::y().add(&Kernel::constant(1.0)), Kernel::x());
        let named = body.at([&cx, &cy]);
        assert!(
            matches!(named.root().get(), ExprData::Apply(r) if r.key() == body.term().key()),
            "{:?}",
            *named.root()
        );
        let inlined = body.substitute_at(&cx, &cy);
        let got = named.linked();
        assert!(
            got.root().subtree_eq(inlined.root()),
            "expanding the name does not give what inlining does"
        );
    }

    #[test]
    fn clones_share_link_work_but_distinct_bindings_keep_their_slots() {
        let field = || {
            let body = Uniform::new(1.0).kernel().mul(&Kernel::x());
            body.at([Kernel::y(), Kernel::x()])
        };
        let first = field();
        let second = field();
        let link = first.link_signature();
        assert!(core::ptr::eq(link, first.clone().link_signature()));
        assert!(link.composition.is_some());
        assert_eq!(link.expanded, first.linked().term().canonical());
        let other = second.link_signature();
        assert_eq!(link.expanded.key, other.expanded.key);
        assert_ne!(link.expanded.uniforms, other.expanded.uniforms);
    }

    /// Warps compose: a warp of an `Apply` is an `Apply` at the composed
    /// warp, still unexpanded, keeping the original referent key, and expands
    /// to the inlined double warp.
    #[test]
    fn a_warp_of_an_apply_is_an_apply_at_the_composed_warp() {
        let body = Kernel::x().mul(&Kernel::y());
        let first = (Kernel::x().add(&Kernel::constant(2.0)), Kernel::y());
        let second = (Kernel::y(), Kernel::x().mul(&Kernel::constant(0.5)));
        let named = body
            .by_ref()
            .at([&first.0, &first.1])
            .at([&second.0, &second.1]);
        assert!(
            matches!(named.root().get(), ExprData::Apply(r) if r.key() == body.term().key()),
            "static nested apply should preserve the original referent key: {:?}",
            *named.root()
        );
        let inlined = body
            .substitute_at(&first.0, &first.1)
            .substitute_at(&second.0, &second.1);
        assert!(named.linked().root().subtree_eq(inlined.root()));

        // Composition is uniform regardless of whether `floor` is in the inner
        // or outer static warp: both retain `body`'s referent key.
        let shift = (Kernel::x().add(&Kernel::constant(1.0)), Kernel::y());
        let quantized = (Kernel::x().floor(), Kernel::y());
        for (inner, outer) in [(&shift, &quantized), (&quantized, &shift)] {
            let composed = body
                .by_ref()
                .at([&inner.0, &inner.1])
                .at([&outer.0, &outer.1]);
            assert!(
                matches!(composed.root().get(), ExprData::Apply(r) if r.key() == body.term().key()),
                "static nested apply with floor should preserve original referent key: {:?}",
                *composed.root()
            );
            let expected = body
                .substitute_at(&inner.0, &inner.1)
                .substitute_at(&outer.0, &outer.1);
            assert!(composed.linked().root().subtree_eq(expected.root()));
        }
    }

    /// A moving inner warp (reading a `Uniform`) keeps its intermediate `Apply`
    /// boundary instead of collapsing through an outer warp.
    #[test]
    fn moving_nested_apply_preserves_intermediate_boundary() {
        let shift = Uniform::new(3.0);
        let body = Kernel::x().mul(&Kernel::y());
        let moving = body
            .by_ref()
            .at([Kernel::x().sub(&shift.kernel()), Kernel::y()]);
        let outer = moving.at([Kernel::x().mul(&Kernel::constant(0.5)), Kernel::y()]);
        assert!(
            matches!(outer.root().get(), ExprData::Apply(r) if r.key() == moving.term().key()),
            "moving inner warp must preserve its intermediate boundary: {:?}",
            *outer.root()
        );
        // Conversely, a static inner warp over a body that itself carries a
        // uniform still composes onto the body's referent.
        let body_with_uniform = shift.kernel().mul(&Kernel::x()).add(&Kernel::y());
        let shifted = body_with_uniform
            .at([Kernel::x().sub(&Kernel::constant(4.0)), Kernel::y()])
            .at([Kernel::x().mul(&Kernel::constant(2.0)), Kernel::y()]);
        assert!(
            matches!(
                shifted.root().get(),
                ExprData::Apply(r) if r.key() == body_with_uniform.term().key()
            ),
            "static inner warp over uniform-bearing body should keep body referent: {:?}",
            *shifted.root()
        );
    }

    /// Pure comparison and boolean masks over affine coordinates stay inline
    /// under `Kernel::at` without interning into `KernelStore`, while masks
    /// referencing uniforms or opaque callees still intern.
    #[test]
    fn pure_coord_masks_inline_under_at_without_interning() {
        let warp_x = Kernel::x()
            .sub(&Kernel::constant(5.0))
            .mul(&Kernel::constant(0.5));
        let warp_y = Kernel::y().add(&Kernel::constant(3.0));
        let masks = [
            Kernel::x().lt(&Kernel::constant(123_456.25)),
            Kernel::x().le(&Kernel::constant(123_456.5)),
            Kernel::y().gt(&Kernel::constant(123_456.75)),
            Kernel::y().ge(&Kernel::constant(123_457.0)),
            Kernel::x()
                .ge(&Kernel::constant(-123_457.25))
                .and(&Kernel::x().lt(&Kernel::constant(123_457.25)))
                .and(
                    &Kernel::y()
                        .ge(&Kernel::constant(-123_457.5))
                        .and(&Kernel::y().lt(&Kernel::constant(123_457.5))),
                ),
            Kernel::x()
                .lt(&Kernel::constant(123_457.75))
                .or(&Kernel::y().gt(&Kernel::constant(123_458.0))),
        ];
        for mask in &masks {
            let once = mask.at([&warp_x, &warp_y]);
            let twice = once.at([&warp_x, &warp_y]);
            for warped in [&once, &twice] {
                assert!(
                    !warped
                        .dag()
                        .iter()
                        .any(|n| matches!(*n, ExprData::Apply(_) | ExprData::Ref(_))),
                    "pure coord mask should inline without Apply/Ref: {:?}",
                    *warped.root()
                );
            }
            assert!(
                crate::ir::store::KernelStore::resolve(mask.term().key()).is_none(),
                "pure coord mask should not mint a KernelStore entry"
            );
            let expected = mask.substitute_at(&warp_x, &warp_y);
            assert!(once.root().subtree_eq(expected.root()));
        }

        // Non-affine comparisons, raw bitwise coordinate ops, mixed
        // predicate/coordinate bitwise ops, and masks reading a uniform are
        // not pure affine coordinate masks and still intern.
        let threshold = Uniform::new(0.5);
        let non_affine_masks = [
            ("uniform comparison", Kernel::x().lt(&threshold.kernel())),
            (
                "bilinear product comparison",
                Kernel::x().mul(&Kernel::y()).lt(&Kernel::constant(1.0)),
            ),
            ("raw bitwise coordinates", Kernel::x().and(&Kernel::y())),
            (
                "predicate bitwise-and coordinate",
                Kernel::x().lt(&Kernel::constant(1.0)).and(&Kernel::y()),
            ),
        ];
        for (label, mask) in &non_affine_masks {
            let warped = mask.at([&warp_x, &warp_y]);
            assert!(
                matches!(
                    warped.root().get(),
                    ExprData::Apply(r) if r.key() == mask.term().key()
                ),
                "{label} should still intern: {:?}",
                *warped.root()
            );
        }
    }

    /// `Apply(k, X, Y)` is `Ref(k)`: the identity warp is one node.
    #[test]
    fn the_identity_warp_is_the_reference() {
        let named = Kernel::x().add(&Kernel::y()).by_ref();
        let same = named.at([Kernel::x(), Kernel::y()]);
        assert!(matches!(*same.root(), ExprData::Ref(_)));
    }

    /// Warps that compose to the identity give the bare name back: the swap
    /// applied twice is `Ref(k)`, not `Apply(k, X, Y)` — one meaning, one node.
    #[test]
    fn warps_composing_to_the_identity_are_the_reference() {
        let named = Kernel::x().sub(&Kernel::y()).by_ref();
        let swap = |k: &Kernel| k.at([Kernel::y(), Kernel::x()]);
        let once = swap(&named);
        assert!(matches!(*once.root(), ExprData::Apply(_)));
        let twice = swap(&once);
        assert!(
            matches!(*twice.root(), ExprData::Ref(_)),
            "{:?}",
            *twice.root()
        );
    }

    /// A name inside a composition is carried through the warp as well:
    /// `(Ref k + X).at(cx, cy)` is `Apply(k, cx, cy) + cx`.
    #[test]
    fn a_name_inside_a_term_is_warped_with_the_term() {
        let body = Kernel::x().mul(&Kernel::constant(4.0));
        let term = body.by_ref().add(&Kernel::x());
        let (cx, cy) = (Kernel::y(), Kernel::x());
        let warped = term.at([&cx, &cy]);
        let inlined = body.add(&Kernel::x()).substitute_at(&cx, &cy);
        assert!(warped.linked().root().subtree_eq(inlined.root()));
    }

    /// The arena's own declarations first, then each argument's in its
    /// order, read or not; an instance admitted twice is declared once.
    #[test]
    fn an_argument_declares_its_uniforms_in_its_order_once() {
        let [a0, a1, b0] = [Uniform::new(1.0), Uniform::new(2.0), Uniform::new(3.0)];
        // `a1` is declared before `a0`, and nothing reads it.
        let a = {
            let mut arena = ExprArena::new();
            let _unread = arena.declare_uniform(a1.decl());
            let read = arena.declare_uniform(a0.decl());
            let root = arena.push_uniform(read);
            Kernel::from_parts(arena, root)
        };
        assert_eq!(a.uniforms(), [a1.decl(), a0.decl()]);
        let b = b0.kernel();
        let own = UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(0.5),
        };
        let mut arena = ExprArena::new();
        arena.declare_uniform(own);
        let _a = arena.admit(&a);
        let _b = arena.admit(&b);
        let _a_again = arena.admit(&a);
        let declared: Vec<UniformDecl> = arena.uniforms().to_vec();
        let mut want = alloc::vec![own];
        want.extend_from_slice(a.uniforms());
        want.push(b0.decl());
        assert_eq!(declared, want);
    }

    /// An argument reads no table: the language has none (D3).
    #[test]
    #[should_panic(expected = "reads a table")]
    fn an_argument_reading_a_table_is_refused() {
        let table =
            Kernel::x().with_buffer_data(BufferIdentity::mint(), Arc::from([1.0f32].as_slice()));
        let _refused = ExprArena::new().admit(&table);
    }

    /// A kernel reading only `index`, which nothing in it binds.
    fn open_at(index: u8) -> Kernel {
        let mut a = ExprArena::new();
        let root = a.push_var(index);
        Kernel::from_parts(a, root)
    }

    /// An argument is closed: the placeholder of a fold still being built —
    /// a `Kernel::over` body passed on from inside its closure — would be
    /// bound by the fold around its application.
    #[test]
    #[should_panic(expected = "an index no fold in it binds")]
    fn an_argument_holding_a_placeholder_is_refused() {
        let placeholder = crate::ir::fold::Placeholder::nth(0).expect("a placeholder");
        let mut arena = ExprArena::new();
        let root = arena.push_placeholder(placeholder.identity());
        let _refused = ExprArena::new().admit(&Kernel::from_parts(arena, root));
    }

    /// And so would a binder no fold in it binds — a fold's body cut from
    /// its fold — which a scan for placeholders alone let through.
    #[test]
    #[should_panic(expected = "an index no fold in it binds")]
    fn an_argument_reading_a_free_binder_is_refused() {
        let binder = Binder::from_slot(0).expect("a binder");
        let _refused = ExprArena::new().admit(&open_at(binder.var()));
    }

    /// A name asks the same question of what it names, with the same walk:
    /// a free binder has no identity either (`naming_an_open_term_is_refused`
    /// pins the placeholder).
    #[test]
    #[should_panic(expected = "an open term has no identity")]
    fn naming_a_term_reading_a_free_binder_is_refused() {
        let binder = Binder::from_slot(0).expect("a binder");
        let _refused = open_at(binder.var()).by_ref();
    }

    // ───────────────────────── over_values ─────────────────────────

    /// The body the `over_values` tests fold: `X·i + Y`.
    fn affine(i: &Kernel) -> Kernel {
        Kernel::x().mul(i).add(&Kernel::y())
    }

    /// The nodes of `kernel`'s graph, in order, each with its children's
    /// positions.
    fn nodes_of(kernel: &Kernel) -> Vec<(ExprData, Vec<u32>)> {
        kernel
            .dag()
            .iter()
            .map(|n| (n.get().clone(), n.children().map(Node::index).collect()))
            .collect()
    }

    /// The root's fold, with how its two bounds are held.
    fn root_fold(kernel: &Kernel) -> (Bound<()>, Bound<()>) {
        let header = kernel.root().fold_header();
        (header.lo(), header.hi())
    }

    /// L1: a bound that is a constant naming a count is the fold's data, so
    /// the fold over constants is `over` node for node — and no constant of
    /// the bounds is left in the arena.
    #[test]
    fn over_values_over_literals_is_over() {
        let by_values = Kernel::over_values(
            Monoid::SUM,
            &Kernel::constant(0.0),
            &Kernel::constant(4.0),
            affine,
        );
        let by_range = Kernel::over(Monoid::SUM, 0..4, affine);
        assert_eq!(nodes_of(&by_values), nodes_of(&by_range));
        assert!(
            !nodes_of(&by_values)
                .iter()
                .any(|(data, _)| matches!(data, ExprData::Const(Lit::Real(v)) if *v == 4.0)),
            "the upper bound 4.0 was read into the header"
        );
    }

    /// L2: constants running backwards are the empty range at the first, the
    /// fold's identity; the same fold as `over` over the empty range.
    #[test]
    fn over_values_from_five_to_three_is_the_empty_range() {
        let k = Kernel::over_values(
            Monoid::SUM,
            &Kernel::constant(5.0),
            &Kernel::constant(3.0),
            affine,
        );
        let range = k.root().known_range().expect("two constants are known");
        assert_eq!(range.range(), 5..5);
        assert!(range.is_empty());
        assert_eq!(
            nodes_of(&k),
            nodes_of(&Kernel::over(Monoid::SUM, 5..5, affine))
        );
    }

    /// The literal spelling keeps its refusal: `5..3` is a reversed range,
    /// which `over_values` over the same constants makes empty.
    #[test]
    #[should_panic(expected = "runs forwards")]
    fn over_from_five_to_three_is_still_refused() {
        // Through variables: a literal `5..3` is a lint about an empty range,
        // and the point here is the builder's refusal.
        let (lo, hi) = (5u32, 3u32);
        let _refused = Kernel::over(Monoid::SUM, lo..hi, affine);
    }

    /// A per-call count is a uniform: the bound is a child, the range is not
    /// known, and the arena declares the body's uniforms, then the bound's.
    #[test]
    fn over_values_takes_a_uniform_count() {
        let n = Uniform::new(8.0);
        let m = Uniform::new(2.0);
        let k = Kernel::over_values(Monoid::SUM, &Kernel::constant(0.0), &n.kernel(), |i| {
            i.mul(&m.kernel())
        });
        assert_eq!(k.root().known_range(), None);
        let (lo, hi) = root_fold(&k);
        assert_eq!(lo, Bound::Lit(0));
        assert!(matches!(hi, Bound::Value(())), "a value bound, got {hi:?}");
        let count = k
            .root()
            .children()
            .nth(2)
            .expect("the bound follows init and step");
        assert!(matches!(*count, ExprData::Uniform(_)));
        assert_eq!(k.uniforms(), [m.decl(), n.decl()]);
    }

    /// User folds are rectangular: an enclosing index is not a bound accepted
    /// by the public builder.
    #[test]
    #[should_panic(expected = "BoundIndex")]
    fn over_values_refuses_an_enclosing_index() {
        let _refused = Kernel::over(Monoid::SUM, 0..4, |i| {
            Kernel::over_values(Monoid::SUM, &Kernel::constant(0.0), i, |j| {
                j.mul(&Kernel::x())
            })
        });
    }

    /// Nested folds may read an enclosing index, and the resulting kernel is
    /// closed enough to name through the public API.
    #[test]
    fn nested_fold_capture_is_lawful() {
        let nested = Kernel::sum_over(2, |i| Kernel::sum_over(3, |j| i.add(j)));
        let _named = nested.by_ref();
    }

    /// Keeping an index past its fold does not let a later fold acquire that
    /// index. The later result remains open and is refused where the public API
    /// requires a closed kernel.
    #[test]
    #[should_panic(expected = "an index no fold in it binds")]
    fn a_later_fold_refuses_an_escaped_index() {
        let mut escaped = None;
        let _first = Kernel::sum_over(2, |i| {
            escaped = Some(i.clone());
            i.clone()
        });
        let escaped = escaped.expect("the first fold supplies its index");
        let captured = Kernel::sum_over(3, |j| j.add(&escaped));
        let _refused = captured.by_ref();
    }

    /// Each end is read for itself: a uniform lower bound beside a constant
    /// upper one is a value and a literal, and the same uniform at both ends is
    /// two value bounds that read one term.
    #[test]
    fn over_values_reads_each_end_for_itself() {
        let n = Uniform::new(2.0);
        let k = Kernel::over_values(Monoid::SUM, &n.kernel(), &Kernel::constant(6.0), affine);
        let (lo, hi) = root_fold(&k);
        assert!(matches!(lo, Bound::Value(_)), "{lo:?}");
        assert_eq!(hi, Bound::Lit(6));

        let k = Kernel::over_values(Monoid::SUM, &n.kernel(), &n.kernel(), affine);
        let (lo, hi) = root_fold(&k);
        let (Bound::Value(()), Bound::Value(())) = (lo, hi) else {
            panic!("two value bounds, got {lo:?} and {hi:?}");
        };
        let mut bounds = k.root().children().skip(2);
        let (lo, hi) = (bounds.next().expect("lo"), bounds.next().expect("hi"));
        assert_eq!(*lo, *hi);
        assert_eq!(k.root().known_range(), None);
        assert_eq!(k.uniforms(), [n.decl()]);
    }

    /// Until bounds are `Int`, a computed bound can round into the domain, so
    /// a user writes a leaf.
    #[test]
    #[should_panic(expected = "BoundArithmetic")]
    fn over_values_refuses_arithmetic() {
        let n = Uniform::new(8.0).kernel();
        let _refused = Kernel::over_values(
            Monoid::SUM,
            &Kernel::constant(0.0),
            &n.add(&Kernel::constant(1.0)),
            affine,
        );
    }

    /// L3: a coordinate would make the trip count a function of the pixel.
    #[test]
    #[should_panic(expected = "BoundVaries")]
    fn over_values_refuses_a_coordinate() {
        let _refused =
            Kernel::over_values(Monoid::SUM, &Kernel::constant(0.0), &Kernel::x(), affine);
    }

    /// A fraction names no count.
    #[test]
    #[should_panic(expected = "BoundOutOfDomain")]
    fn over_values_refuses_a_fraction() {
        let _refused = Kernel::over_values(
            Monoid::SUM,
            &Kernel::constant(0.0),
            &Kernel::constant(2.5),
            affine,
        );
    }

    /// Nor does a negative.
    #[test]
    #[should_panic(expected = "BoundOutOfDomain")]
    fn over_values_refuses_a_negative() {
        let _refused = Kernel::over_values(
            Monoid::SUM,
            &Kernel::constant(-1.0),
            &Kernel::constant(2.0),
            affine,
        );
    }

    /// Nor a count past the exact bound, which no `f32` counter steps through.
    #[test]
    #[should_panic(expected = "BoundOutOfDomain")]
    fn over_values_refuses_a_count_past_the_exact_bound() {
        let _refused = Kernel::over_values(
            Monoid::SUM,
            &Kernel::constant(0.0),
            &Kernel::constant(16_777_218.0),
            affine,
        );
    }

    /// A `Param` is a slot with no value.
    #[test]
    #[should_panic(expected = "BoundNotANumber")]
    fn over_values_refuses_a_param() {
        let mut arena = ExprArena::new();
        let param = arena.push_param(0);
        let _refused = Kernel::over_values(
            Monoid::SUM,
            &Kernel::constant(0.0),
            &Kernel::from_parts(arena, param),
            affine,
        );
    }

    /// A `Buffer` leaf is a table's address, read through a gather.
    #[test]
    #[should_panic(expected = "BoundNotANumber")]
    fn over_values_refuses_a_buffer() {
        let mut arena = ExprArena::new();
        let buffer = arena.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 4,
            height: 1,
        });
        let leaf = arena.push_buffer(buffer);
        let _refused = Kernel::over_values(
            Monoid::SUM,
            &Kernel::constant(0.0),
            &Kernel::from_parts(arena, leaf),
            affine,
        );
    }

    /// A fold of masks has no NaN to answer an out-of-domain bound.
    #[test]
    #[should_panic(expected = "BoundSort")]
    fn over_values_refuses_a_value_bound_on_any() {
        let n = Uniform::new(3.0).kernel();
        let _refused = Kernel::over_values(Monoid::ANY, &Kernel::constant(0.0), &n, |i| {
            i.lt(&Kernel::x())
        });
    }

    /// As for `ANY`.
    #[test]
    #[should_panic(expected = "BoundSort")]
    fn over_values_refuses_a_value_bound_on_all() {
        let n = Uniform::new(3.0).kernel();
        let _refused = Kernel::over_values(Monoid::ALL, &Kernel::constant(0.0), &n, |i| {
            i.lt(&Kernel::x())
        });
    }

    /// The monoid is `FoldHeader::new`'s to refuse, not an up-front check: a
    /// pair of constants is a literal fold, legal under `ANY`.
    #[test]
    fn over_values_takes_literal_bounds_on_any() {
        let k = Kernel::over_values(
            Monoid::ANY,
            &Kernel::constant(0.0),
            &Kernel::constant(3.0),
            |i| i.lt(&Kernel::x()),
        );
        assert_eq!(k.root().known_range().expect("literals").range(), 0..3);
    }

    /// L2: one kernel value is one subgraph, however often it is an operand.
    #[test]
    fn an_operand_used_twice_is_laid_out_once() {
        let shared = Kernel::x().mul(&Kernel::y()).sqrt();
        let twice = shared.add(&shared).mul(&shared);
        let sqrts = twice
            .dag()
            .iter()
            .filter(|n| matches!(**n, ExprData::Op(OpKind::Sqrt)))
            .count();
        assert_eq!(sqrts, 1, "a shared operand was laid out more than once");
    }

    /// L3: the layout is kept with the value.
    #[test]
    fn a_kernel_is_laid_out_once() {
        let k = Kernel::x().add(&Kernel::y()).abs();
        let first: *const Rooted<ExprData> = k.rooted();
        assert!(core::ptr::eq(first, k.rooted()));
        assert!(core::ptr::eq(first, k.clone().rooted()), "clones share it");
    }

    /// L4: building walks no operand. A chain far deeper than any stack
    /// frame budget builds and drops (both iteratively), and nothing on the
    /// way was laid out — a walk per link would have been quadratic. Not
    /// gated on `std`: the lazy path is the same on both targets.
    #[test]
    fn composing_walks_no_operand() {
        const LINKS: usize = 200_000;
        let one = Kernel::constant(1.0);
        let mut chain = Kernel::x();
        let mut middle = None;
        for link in 0..LINKS {
            chain = chain.add(&one);
            if link == LINKS / 2 {
                middle = Some(chain.clone());
            }
        }
        let middle = middle.expect("the chain has a middle");
        assert!(
            !middle.inner.layout.is_built(),
            "composition laid out an operand"
        );
        assert!(!chain.inner.layout.is_built());
        assert_eq!(
            chain.dag().len(),
            LINKS + 2,
            "X, one shared 1.0, one add per link"
        );
        assert!(
            !middle.inner.layout.is_built(),
            "laying out the whole lays out no part"
        );
        drop(chain);
        drop(middle);
    }

    /// How many applications reachable from `k` hold a built layout: the
    /// graphs a caller keeps alive by keeping `k` (a leaf is built with its
    /// one node and is not counted).
    fn retained_layouts(k: &Kernel) -> usize {
        let mut seen = alloc::collections::BTreeSet::new();
        let mut pending = alloc::vec![k];
        let mut built = 0;
        while let Some(k) = pending.pop() {
            if !seen.insert(Arc::as_ptr(&k.inner)) {
                continue;
            }
            if let Built::Apply(_, operands) = &k.inner.built {
                built += usize::from(k.inner.layout.is_built());
                pending.extend(operands);
            }
        }
        built
    }

    /// Keeping only the last of N applications keeps one layout, not the N
    /// prefixes: a chain of N retains O(N) nodes once observed, not Θ(N²),
    /// at N and at 2N, with or without `std`.
    #[test]
    fn observing_a_chain_keeps_one_layout_at_any_length() {
        const N: usize = 2_000;
        let one = Kernel::constant(1.0);
        for links in [N, 2 * N] {
            let mut chain = Kernel::x();
            for _ in 0..links {
                chain = chain.add(&one);
            }
            assert_eq!(retained_layouts(&chain), 0, "building laid out nothing");
            assert_eq!(chain.dag().len(), links + 2);
            assert_eq!(
                retained_layouts(&chain),
                1,
                "observing the root laid out no prefix ({links} links)"
            );
        }
    }

    /// The receiver's declarations, then each operand's in its own order,
    /// each once: a positional binding is unchanged by sharing.
    #[test]
    fn declarations_keep_the_receiver_then_operand_order() {
        let [a, b, c] = [1.0, 2.0, 3.0].map(Uniform::new);
        let left = a.kernel().add(&b.kernel());
        let right = c.kernel().mul(&a.kernel());
        let both = left.sub(&right);
        let order: Vec<_> = both.uniforms().iter().map(|d| d.id).collect();
        assert_eq!(order, [a.identity(), b.identity(), c.identity()]);
        let (arena, _) = opened(&both);
        assert_eq!(
            arena.uniforms(),
            both.uniforms(),
            "layout assigns the declared slots"
        );
    }
}
