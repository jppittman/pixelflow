//! The native driver composes the portable schedule with instruction
//! selection, register allocation and assembly for the host ISA.

use crate::emit::{self, CompileResult};
use crate::isa::{self, Isa, Target};
use crate::jit_cache::grid::Grid;
use crate::{
    error::CompileError,
    pass::Pass,
    schedule::{legalization, schedule_for_batches},
};
use pixelflow_ir::{ExprArena, ExprId, LatticeShape, Term};
use pixelflow_search::representation::JointKey;
/// The term as the CPU compiles it for a lattice of `shape`, one
/// step before scheduling: spelled through the traversal's binders at this
/// host's lane width, every op legal. For tools that read the arena a compile would
/// lower (telemetry dumps, cost examples) without emitting it.
///
/// # Errors
///
/// [`CompileError::Legalize`] for an expression with no derivative rule.
pub fn legalize(term: Term<'_>, shape: LatticeShape) -> Result<(ExprArena, ExprId), CompileError> {
    let target = isa::target();
    let lanes = (emit::vector_bytes(target.isa()) / core::mem::size_of::<f32>()) as u32;
    let factored = legalization(shape, lanes, emit::native_schedule(target)).run(term)?;
    Ok((factored.arena, factored.root))
}

/// Compile a term into a
/// **collapse** kernel for a lattice of `shape`: the kernel is wrapped in the
/// lattice's folds by
/// `legalization`, and every fold is emitted as a loop
/// inside the code — one call fills the whole extent with no per-row or
/// per-batch Rust↔JIT boundary. Matches the
/// `KernelFn` ABI `(ctx, out, pitch)`.
///
/// The context is one base pointer per declared buffer, in the term's slot
/// order, followed by the uniform block's base pointer (`f32` values in the
/// term's uniform-slot order, read once per call) and then the origin
/// block's: `x0`, `y0`.
///
/// A fold's bound may be a value rather than a literal: the fold is then
/// compiled inside its guard (`passes::legalize_back`), computing its fold or NaN
/// on every tier. A bound is read as a number: a select between two masks is a
/// mask in value but no emitter holds it as one, so its bits are read as a
/// float, on every tier alike, which the guard turns into NaN or a count.
///
/// # Panics
///
/// Panics if the term names a retired coordinate axis (`Var(2)`/`Var(3)`,
/// the old Z and W). This is the boundary the check belongs on, because it
/// is the *only* one every route to machine code passes through — the
/// shape-keyed cache is one caller, and the benchmark harnesses, the corpus
/// tools and several tests come straight here. `collapse` substitutes only
/// `X` and `Y`, so a retired axis would survive into the schedule as a `Var`
/// no fold binds, and the allocator's refusal there names a binder, not an
/// axis; this one names the axis. Also panics on a zero extent, which has
/// no sample to compute. A fold whose bound the emitter holds as a mask (a
/// comparison, or a bitwise and/or/xor of two such: `ScheduledOp::is_mask`) is
/// refused too, by name (`BoundSort`), at either end and on every tier alike: a
/// mask names no count.
pub(crate) fn compile_term(
    term: Term<'_>,
    shape: LatticeShape,
) -> Result<CompileResult, CompileError> {
    compile_term_with_schedule(term, shape, isa::target().search_model())
}

use crate::program::{Flow, Item, Looping, ScheduledOp, Scope, ScopedSchedule};
use pixelflow_search::runtime::ProductFold;
struct AttachProduct(Option<ProductFold>);

/// Whether `op` reads a table: per lane, one word for the batch, or a
/// lookup's row.
fn reads_a_table(op: &ScheduledOp) -> bool {
    matches!(
        op,
        ScheduledOp::Gather(..)
            | ScheduledOp::Gather2D(..)
            | ScheduledOp::Broadcast(..)
            | ScheduledOp::LoadContiguous(..)
            | ScheduledOp::TableRow(..)
    )
}

impl Pass for AttachProduct {
    type Input = ScopedSchedule<Flow>;
    type Output = Self::Input;
    fn run(self, mut scoped: Self::Input) -> Result<Self::Output, CompileError> {
        // Factoring may have moved the reduction outside the column loop.
        // A merged guard must never speculate a memory access.
        scoped.product = self.0.filter(|product| {
            let mut reductions = scoped.folds.iter().enumerate().flat_map(|(j, f)| {
                f.schedule.iter().filter_map(move |d| match d.op {
                    ScheduledOp::Reduce {
                        looping: Looping::Fold(fold),
                        lo,
                        hi,
                        body,
                    } => Some((j, d.value, fold, lo, hi, body)),
                    _ => None,
                })
            });
            let Some((j, value, fold, lo, hi, body)) = reductions.next() else {
                return false;
            };
            let (source, start, end) = product.domain();
            if reductions.next().is_some()
                || source != fold
                || lo.lit() != Some(start)
                || hi.lit() != Some(end)
            {
                return false;
            }
            let col = &scoped.folds[j];
            let Some(binder) = col.schedule.iter().find_map(|d| match d.op {
                ScheduledOp::Write { col, .. } => Some(col),
                _ => None,
            }) else {
                return false;
            };
            let inner = scoped
                .folds
                .iter()
                .find(|f| f.parent == Scope::Fold(j) && f.contains(value))
                .expect("reduction scope");
            if !inner.extra.is_empty() || !inner.schedule.iter().any(|d| d.value == body) {
                return false;
            }
            // Product guards can share a broadcast only if its address
            // and the guards inside the reduction agree across vectors.
            let guarded_read =
                |item: &Item| matches!(*item, Item::Def(at) if reads_a_table(&col.schedule[at].op));
            if col
                .analysis
                .arms
                .iter()
                .any(|arm| arm.items.iter().any(guarded_read))
            {
                return false;
            }
            if !inner.schedule.iter().any(|d| reads_a_table(&d.op)) {
                return true;
            }
            inner.schedule.iter().all(|d| match &d.op {
                ScheduledOp::Gather(..)
                | ScheduledOp::Gather2D(..)
                | ScheduledOp::LoadContiguous(..) => false,
                op => !reads_a_table(op) || d.variance.is_invariant_in(binder.var()),
            }) && inner.analysis.arms.iter().all(|arm| {
                let invariant = |mask| {
                    inner
                        .schedule
                        .iter()
                        .chain(&col.schedule)
                        .find(|d| d.value == mask)
                        .is_none_or(|d| d.variance.is_invariant_in(binder.var()))
                };
                match &arm.guard {
                    crate::program::Guard::Edge(mask, _) => invariant(*mask),
                    crate::program::Guard::Any(paths) => paths.keys().copied().all(invariant),
                }
            })
        });
        Ok(scoped)
    }
}

impl crate::jit_cache::Cpu {
    pub(crate) fn scheduled_rows(
        &self,
        kernel: &pixelflow_ir::Kernel,
        shape: LatticeShape,
        model: &pixelflow_search::egraph::decision::SearchModel,
    ) -> Result<CompileResult, CompileError> {
        compile_rows_with_schedule(kernel, shape, model)
    }

    pub(crate) fn scheduled_emit(
        &self,
        term: Term<'_>,
        shape: LatticeShape,
        model: &pixelflow_search::egraph::decision::SearchModel,
    ) -> Result<CompileResult, CompileError> {
        compile_term_with_schedule(term, shape, model)
    }

    pub(crate) fn compile_rows(
        &self,
        kernel: &pixelflow_ir::Kernel,
        shape: LatticeShape,
    ) -> Result<CompileResult, CompileError> {
        let link = &kernel.link_signature().expanded;
        let mut search = pixelflow_search::runtime::RowSearch::for_kernel(kernel, shape)
            .with_oracle(crate::linker::LinkRegistry::global());
        let (machine, tables) = rows_machine(isa::target(), &mut search, link)?;
        let mut result = machine.load()?;
        result.code.tables = tables;
        Ok(result)
    }
}

/// The row entry of `kernel` at `shape` for `target`, as bytes, with the
/// number of tables its context reads: optimize, relink to `link`
/// (the caller's ABI), schedule at its tier's lanes, emit. The
/// JIT's [`Cpu::compile_rows`](crate::jit_cache::Cpu) is this for the target
/// the process runs; `crate::aot` is this for every tier's guaranteed one.
pub(crate) fn rows_machine(
    target: Target,
    search: &mut pixelflow_search::runtime::RowSearch<'_>,
    link: &pixelflow_ir::key::Canonical,
) -> Result<(emit::Machine, usize), CompileError> {
    search.bind_model(target.row_model(search.row_kind()));
    RowEmitter {
        target,
        model: target.search_model(),
    }
    .rows(search, link.into(), RowScope::General)
}

/// Compile one training variant through native row extraction and emission,
/// including legal products and retained calls. The model governs both the
/// caller and its definitions. The JIT image cache is bypassed. Use the
/// expanded declarations of `kernel.link_signature()` for the context ABI.
///
/// # Errors
/// Returns the same optimization and emission errors as native row compilation.
///
/// # Panics
/// The extent and coordinate preconditions of [compile_term] apply.
pub fn compile_rows_with_schedule(
    kernel: &pixelflow_ir::Kernel,
    shape: LatticeShape,
    model: &pixelflow_search::egraph::decision::SearchModel,
) -> Result<CompileResult, CompileError> {
    ScheduledRows { kernel, model }.compile(shape, RowScope::General)
}

/// Explicit policies, with or without a certified sampling origin, use the
/// same per-caller pricing, extraction and target entry generation.
pub(crate) struct ScheduledRows<'a> {
    pub kernel: &'a pixelflow_ir::Kernel,
    pub model: &'a pixelflow_search::egraph::decision::SearchModel,
}

impl ScheduledRows<'_> {
    pub(crate) fn grid(
        self,
        grid: Grid,
    ) -> Result<(CompileResult, Option<JointKey>), CompileError> {
        let mut key = None;
        let entry = self.compile(grid.shape, RowScope::Grid(grid, &mut key))?;
        Ok((entry, key))
    }

    fn compile(
        self,
        shape: LatticeShape,
        scope: RowScope<'_>,
    ) -> Result<CompileResult, CompileError> {
        let Self { kernel, model } = self;
        LatticeEntry {
            term: kernel.term(),
            abi: (&kernel.link_signature().expanded).into(),
        }
        .compile(shape, model, scope)
    }
}

// Both the cached row compiler and open arenas use the same search, target
// legalization and emission. The caller owns the ABI, including unused slots.
struct LatticeEntry<'a> {
    term: Term<'a>,
    abi: crate::backend::Slots<'a>,
}
impl LatticeEntry<'_> {
    fn compile(
        self,
        shape: LatticeShape,
        model: &pixelflow_search::egraph::decision::SearchModel,
        scope: RowScope<'_>,
    ) -> Result<CompileResult, CompileError> {
        let Self { term, abi } = self;
        let search = pixelflow_search::runtime::RowSearch::new(term, shape)
            .with_oracle(crate::linker::LinkRegistry::global());
        let local = model.focused("row", term);
        let model = local.as_ref();
        let rows = model.for_rows(search.row_kind());
        let mut search = search.with_search(&rows);
        let (machine, tables) = RowEmitter {
            target: isa::target(),
            model: &rows,
        }
        .rows(&mut search, abi, scope)?;
        let mut result = machine.load()?;
        result.code.tables = tables;
        Ok(result)
    }
}

/// Compile a lattice with the caller's input slots and retain emission
/// traffic for diagnostics. All entries perform production row selection.
pub mod lattice {
    use super::{
        CompileError, CompileResult, ExprArena, ExprId, LatticeEntry, LatticeShape, RowScope, Term,
        isa,
    };
    use pixelflow_search::egraph::decision::SearchModel;

    /// Compile an open arena with the host's lattice policy.
    ///
    /// # Errors
    /// Propagates search, legalization and emission failures.
    pub fn compile(
        a: &ExprArena,
        r: ExprId,
        shape: LatticeShape,
    ) -> Result<CompileResult, CompileError> {
        compile_term(a.term(r), shape)
    }

    /// Compile a term with the host's lattice policy.
    ///
    /// # Errors
    /// Propagates search, legalization and emission failures.
    pub fn compile_term(
        term: Term<'_>,
        shape: LatticeShape,
    ) -> Result<CompileResult, CompileError> {
        compile_term_with_schedule(term, shape, isa::target().search_model())
    }

    /// Compile with an explicit price matrix, retaining the declared ABI.
    ///
    /// # Errors
    /// Propagates search, legalization and emission failures.
    pub fn compile_term_with_schedule(
        term: Term<'_>,
        shape: LatticeShape,
        model: &SearchModel,
    ) -> Result<CompileResult, CompileError> {
        let abi = crate::backend::Slots {
            buffers: &term.env().buffers,
            uniforms: &term.env().uniforms,
        };
        LatticeEntry { term, abi }.compile(shape, model, RowScope::General)
    }
}

/// The target and its effective row emission prices after selection.
#[derive(Clone, Copy)]
struct RowEmitter<'m> {
    target: Target,
    model: &'m pixelflow_search::egraph::decision::SearchModel,
}

/// Only arbitrary-origin rows can share a witness across band extents.
/// A fixed origin always prices and emits a single exact grid.
enum RowScope<'a> {
    General,
    Band(&'a mut Option<pixelflow_search::runtime::ColumnProgram>),
    Grid(Grid, &'a mut Option<JointKey>),
}

fn row_target(target: Target, shape: LatticeShape) -> pixelflow_search::runtime::RowTarget {
    let lanes =
        core::num::NonZeroU32::new((emit::vector_bytes(target.isa()) / size_of::<u32>()) as u32)
            .expect("SIMD width");
    pixelflow_search::runtime::RowTarget {
        lanes,
        product: target.isa() == Isa::Neon && shape.extent()[0].is_multiple_of(2 * lanes.get()),
        calls: (target.isa() == Isa::Neon).then_some(isa::NEON_BATCH),
    }
}

impl crate::jit_cache::Cpu {
    /// The first cold shape chooses a scalar witness for this exact caller.
    /// Shapes are requested largest first. Only the schedule and emission
    /// see the next extent. A product or an arbitrary callback stays local.
    pub(crate) fn compile_band(
        &self,
        kernel: &pixelflow_ir::Kernel,
        shape: LatticeShape,
        crate::jit_cache::Band { model, witness }: crate::jit_cache::Band<'_>,
    ) -> Result<emit::CompiledKernel, CompileError> {
        use pixelflow_search::runtime::RowSearch;
        let target = isa::target();
        let abi = &kernel.link_signature().expanded;
        let search =
            RowSearch::for_kernel(kernel, shape).with_oracle(crate::linker::LinkRegistry::global());
        let kind = search.row_kind();
        let local;
        let rows;
        let (selection, emission) = if let Some(model) = model {
            local = model.focused("row", kernel.term());
            rows = local.for_rows(kind);
            (rows.as_ref(), rows.as_ref())
        } else {
            (target.row_model(kind), target.search_model())
        };
        let mut search = search.with_search(selection);
        let row = row_target(target, shape);
        let share = search.can_share_bands(row.product.then_some(row.lanes));
        let hit = witness.is_some();
        assert!(share || !hit, "invalid band witness");
        let (machine, tables) = RowEmitter {
            target,
            model: emission,
        }
        .rows(
            &mut search,
            abi.into(),
            if share {
                RowScope::Band(witness)
            } else {
                RowScope::General
            },
        )?;
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!(
                "BAND_EMIT {:?} shared={hit} bytes={}",
                shape.extent(),
                machine.code.len()
            );
        }
        let mut code = machine.load()?.code;
        code.tables = tables;
        Ok(code)
    }
}

// A precision quote already ran the front end. Emit exactly that schedule
// if it wins, with its original prices and caller ABI.
struct Prepared<'m> {
    schedule: ScopedSchedule<Flow>,
    model: std::borrow::Cow<'m, pixelflow_search::egraph::decision::SearchModel>,
    tables: usize,
}

struct Narrow<'m> {
    prepared: std::rc::Rc<Prepared<'m>>,
    index: usize,
    plan: crate::program::half::Plan,
}

struct Selected;
impl Pass for Selected {
    type Input = ScopedSchedule<Flow>;
    type Output = Self::Input;
    fn run(self, s: Self::Input) -> Result<Self::Output, CompileError> {
        Ok(s)
    }
}

impl Prepared<'_> {
    fn emit(self, target: Target) -> Result<(emit::Machine, usize), CompileError> {
        let machine = emit::machine(target, |_, _| Selected, self.schedule, self.model.as_ref())?;
        Ok((machine, self.tables))
    }
}

impl<'m> RowEmitter<'m> {
    fn rows(
        self,
        search: &mut pixelflow_search::runtime::RowSearch<'_>,
        link: crate::backend::Slots<'_>,
        scope: RowScope<'_>,
    ) -> Result<(emit::Machine, usize), CompileError> {
        let shape = search.shape();
        let (witness, bound) = match scope {
            RowScope::General => (None, None),
            RowScope::Band(witness) => (Some(witness), None),
            RowScope::Grid(grid, storage) => (None, Some((grid, storage))),
        };
        let origin = bound.as_ref().map(|(grid, _)| grid.origin);
        if let Some(program) = witness.as_deref().and_then(Option::as_ref) {
            assert!(
                program.product.is_none(),
                "product requires shape-local selection"
            );
            return self.emit_rows(program, shape.into(), link);
        }
        let selection =
            search.select_rows(row_target(self.target, shape), |candidate, _prices| {
                self.layouts(
                    candidate,
                    crate::program::half::Grid { shape, origin },
                    link,
                )
            })?;
        // The selected scalar term is common to both traversals. Keep
        // shape-specific fold products and the arbitrary-origin ABI out of
        // this proof. A smaller traversal needs its own native schedule.
        if let Some((grid, storage)) = bound
            && link.uniforms.is_empty()
            && link.buffers.is_empty()
            && let Some(key) = selection.joint_key(grid.origin, self.model)
        {
            let producer = LatticeShape::new([key.keys(), 1]);
            *storage = Some(key);
            let (program, _) = selection.into_parts();
            return self.emit_rows(&program, producer.into(), link);
        }
        let (program, narrow) = selection.into_parts();
        if let Some(narrow) = narrow {
            assert!(
                witness.is_none() && program.product.is_none(),
                "precision requires a shape-local schedule"
            );
            let mut ready = std::rc::Rc::into_inner(narrow.prepared)
                .expect("only the winning schedule survives");
            ready.schedule.folds[narrow.index].analysis.narrow = Some(Box::new(narrow.plan));
            return ready.emit(self.target);
        }
        let machine =
            self.emit_rows(&program, crate::program::half::Grid { shape, origin }, link)?;
        if let Some(slot) = witness {
            assert!(
                program.product.is_none(),
                "product requires shape-local selection"
            );
            *slot = Some(program);
        }
        Ok(machine)
    }

    fn layouts(
        self,
        candidate: &pixelflow_search::runtime::ColumnProgram,
        grid: crate::program::half::Grid,
        link: crate::backend::Slots<'_>,
    ) -> Result<Vec<pixelflow_search::runtime::LaneLayout<Narrow<'m>>>, CompileError> {
        use crate::program::half;
        use pixelflow_search::runtime::LaneLayout;
        use std::sync::LazyLock;
        // NEON is the only target with this projection dictionary.
        static NEON_ROUTES: LazyLock<Vec<half::route::Route>> =
            LazyLock::new(|| half::route::compile(emit::half_dictionary()));
        let root = candidate.term.0.at(candidate.term.1);
        if !emit::supports_half(self.target, half::BATCHES)
            || candidate.product.is_some()
            || root.names_a_kernel()
            || !root
                .descendants()
                .any(|n| n.kind() == pixelflow_ir::OpKind::TruncToInt)
        {
            return Ok(Vec::new());
        }
        let term = crate::backend::linked(&candidate.term, link);
        let prepared = std::rc::Rc::new(self.prepare(term.0.term(term.1), grid, None)?);
        let layouts = half::layouts(&prepared.schedule, grid, &NEON_ROUTES);
        Ok(layouts
            .into_iter()
            .map(|l| LaneLayout {
                lanes: l.lanes,
                groups: l.groups,
                routing: l.routing,
                issued: l.issued,
                removed: l.removed,
                layout: Narrow {
                    prepared: prepared.clone(),
                    index: l.layout.0,
                    plan: l.layout.1,
                },
            })
            .collect())
    }

    fn emit_rows(
        self,
        program: &pixelflow_search::runtime::ColumnProgram,
        grid: crate::program::half::Grid,
        link: crate::backend::Slots<'_>,
    ) -> Result<(emit::Machine, usize), CompileError> {
        let RowEmitter { target, model } = self;
        let term = crate::backend::linked(&program.term, link);
        let (arena, root) = (&term.0, term.1);
        if arena.at(root).names_a_kernel() {
            assert!(program.product.is_none() && target.isa() == Isa::Neon);
            return batch_machine(RowEmitter { target, model }, arena.term(root), grid.shape);
        }
        self.machine(arena.term(root), grid, program.product.clone())
    }
}
/// Emit a selected expression using the target instruction set and register file.
/// The supplied model prices traversal, batching, legal reduction counters,
/// branch guards and register allocation. Start with `platform_search_model()`
/// and change one row to isolate a scheduling decision.
///
/// # Errors
/// Returns the same legalization and emission errors as [compile_term].
///
/// # Panics
/// The extent and coordinate preconditions of [compile_term] apply.
pub(crate) fn compile_term_with_schedule(
    term: Term<'_>,
    shape: LatticeShape,
    model: &pixelflow_search::egraph::decision::SearchModel,
) -> Result<CompileResult, CompileError> {
    let (machine, tables) = RowEmitter {
        target: isa::target(),
        model,
    }
    .machine(term, shape.into(), None)?;
    let mut result = machine.load()?;
    result.code.tables = tables;
    Ok(result)
}

/// Compile the closed implementations selected in the caller, without
/// revisiting either admission or extraction. All entries inherit the
/// enclosing directory, including holes for slots used only by siblings.
fn batch_machine(
    RowEmitter { target, model }: RowEmitter<'_>,
    term: Term<'_>,
    shape: LatticeShape,
) -> Result<(emit::Machine, usize), CompileError> {
    use crate::program::Batches;
    use pixelflow_ir::ExprData;
    let mut definitions = alloc::collections::BTreeMap::new();
    for n in term.node().descendants() {
        let ExprData::Ref(name) = n.get() else {
            continue;
        };
        let mut arena = ExprArena::new();
        let root = arena.splice_term(name.kernel().term());
        assert!(!arena.at(root).names_a_kernel(), "a callee must be closed");
        let (body, root) = arena.relink(root, &term.env().buffers, &term.env().uniforms);
        let local = model.focused("definition", body.term(root));
        let model = local.as_ref();

        let front = |lanes, native| {
            schedule_for_batches(
                LatticeShape::new([lanes, 1]),
                lanes,
                native,
                Batches::Callee,
            )
            .then(crate::program::JoinGuards(model))
            .then(crate::program::PriceCounters(model))
        };
        let body = emit::Link::Definition.machine_linked(
            target,
            emit::Lowering {
                front,
                input: body.term(root),
            },
            model,
        )?;
        assert!(
            definitions.insert(name.key().bits(), body).is_none(),
            "duplicate native definition"
        );
    }
    assert!(!definitions.is_empty(), "missing batch definitions");
    let local = model.focused("caller", term);
    let model = local.as_ref();
    let front = |lanes, native| {
        schedule_for_batches(shape, lanes, native, Batches::Caller(model))
            .then(crate::program::JoinGuards(model))
            .then(crate::program::PriceCounters(model))
    };
    let entry = emit::Link::Entry(definitions).machine_linked(
        target,
        emit::Lowering { front, input: term },
        model,
    )?;
    Ok((entry, term.env().buffers.len()))
}

impl<'m> RowEmitter<'m> {
    fn machine(
        self,
        term: Term<'_>,
        grid: crate::program::half::Grid,
        product: Option<ProductFold>,
    ) -> Result<(emit::Machine, usize), CompileError> {
        self.prepare(term, grid, product)?.emit(self.target)
    }
    fn prepare(
        self,
        term: Term<'_>,
        grid: crate::program::half::Grid,
        product: Option<ProductFold>,
    ) -> Result<Prepared<'m>, CompileError> {
        let shape = grid.shape;
        let model = self.model.focused("emit", term);
        let retired = term.node().retired_axis();
        assert!(
            retired.is_none(),
            "emit::compile: the term names Var({retired:?}), a coordinate axis a \
         lattice no longer has; a per-call scalar is a Uniform"
        );
        assert!(
            shape.extent().iter().all(|&e| e > 0),
            "emit::compile: degenerate extent {:?}",
            shape.extent()
        );
        let batches = if product.is_some() {
            crate::program::Batches::Product
        } else {
            crate::program::Batches::Independent(model.as_ref())
        };
        let schedule = schedule_for_batches(
            grid,
            row_target(self.target, shape).lanes.get(),
            emit::native_schedule(self.target),
            batches,
        )
        .then(AttachProduct(product))
        .then(crate::program::JoinGuards(model.as_ref()))
        .then(crate::program::PriceCounters(model.as_ref()))
        .run(term)?;
        Ok(Prepared {
            schedule,
            model,
            tables: term.env().buffers.len(),
        })
    }
}

/// [`compile_term`] of the term at `root` in an open arena.
///
/// # Errors
///
/// As [`compile_term`].
///
/// # Panics
///
/// As [`compile_term`].
pub(crate) fn compile(
    arena: &ExprArena,
    root: ExprId,
    shape: LatticeShape,
) -> Result<CompileResult, CompileError> {
    compile_term(arena.term(root), shape)
}

#[cfg(test)]
pub(crate) mod tests {
    // Backend fixtures intentionally supply lowered nodes and inspect exact machine routes.
    mod collapse_paths;
    mod context_past_imm12;
    mod empty_fold;
    mod register_pressure;
    mod transcendental_jit;
    mod value_bounds_jit;

    mod interleave;
    mod native_calls;
    use super::*;
    use crate::pass::Pass;
    use crate::{
        program::{Factored, Lowered, Nest},
        schedule::Lower,
    };
    use pixelflow_ir::kind::OpSet;

    #[test]
    fn band_selection_leaves_static_products_shape_local() {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};
        let mut a = ExprArena::new();
        let index = Binder::from_slot(0).unwrap();
        let i = a.push_var(index.var());
        let root = a.push_reduce(
            Fold::new(Monoid::SUM, index),
            Bound::Lit(0),
            Bound::Lit(128),
            i,
        );
        let job =
            pixelflow_search::runtime::RowSearch::new(a.term(root), LatticeShape::new([64, 8]));
        assert!(!job.can_share_bands(core::num::NonZeroU32::new(4)));
        assert!(job.can_share_bands(None));
    }

    #[test]
    fn selected_measurements_preserve_the_first_search() {
        use crate::jit_cache::FrameImages;
        use pixelflow_ir::Kernel;
        use pixelflow_search::egraph::decision::Site;
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        let field = Kernel::x().sin().add(&Kernel::y().cos());
        let shape = LatticeShape::new([64, 8]);
        let visits = Arc::new(AtomicUsize::new(0));
        let count = visits.clone();
        let model = crate::platform_search_model().clone().observe(move |obs| {
            if matches!(obs.site, Site::Ready(_)) {
                count.fetch_add(1, Ordering::Relaxed);
            }
        });
        lattice::compile_term_with_schedule(field.term(), shape, &model).expect("source");
        assert!(
            visits.swap(0, Ordering::Relaxed) > 0,
            "source skipped search"
        );
        let selected = pixelflow_search::runtime::optimize_runtime(field.term(), shape)
            .expect("production selection");
        let (arena, root) = selected.as_ref();
        let term = arena.term(*root);
        let image = FrameImages::new(Some(&model))
            .profile_extracted(term, shape)
            .expect("profile selection");
        assert_eq!(
            visits.load(Ordering::Relaxed),
            0,
            "measurement repeated search"
        );
        let expected =
            super::compile_term_with_schedule(term, shape, &model).expect("backend control");
        assert!(expected.code.as_bytes() == image.code.as_bytes());
        assert_eq!(expected.traffic, image.traffic);
    }

    #[test]
    fn one_band_witness_drives_two_emissions_and_never_crosses_dynamic_policies() {
        use crate::jit_cache::Cpu;
        use pixelflow_ir::Kernel;
        use pixelflow_search::egraph::decision::{SearchModel, Site};
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        let k = Kernel::x().sin().add(&Kernel::y().cos());
        let events = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&events);
        let model = SearchModel::default()
            .with_fixed_focus(|_, _| Vec::new())
            .observe(move |row| {
                if matches!(row.site, Site::Ready(_)) {
                    seen.fetch_add(1, Ordering::Relaxed);
                }
            });
        let mut slot = None;
        let primary = LatticeShape::new([32, 8]);
        let tail = LatticeShape::new([32, 4]);
        let first = Cpu
            .compile_band(
                &k,
                primary,
                crate::jit_cache::Band {
                    model: Some(&model),
                    witness: &mut slot,
                },
            )
            .unwrap();
        assert!(!first.as_bytes().is_empty());
        let selected = Arc::clone(&slot.as_ref().expect("ordinary witness").term);
        assert!(events.swap(0, Ordering::Relaxed) > 0);
        let second = Cpu
            .compile_band(
                &k,
                tail,
                crate::jit_cache::Band {
                    model: Some(&model),
                    witness: &mut slot,
                },
            )
            .unwrap();
        assert!(!second.as_bytes().is_empty());
        assert!(Arc::ptr_eq(&selected, &slot.unwrap().term));
        assert_eq!(events.swap(0, Ordering::Relaxed), 0);
        for dynamic in [
            model.clone().with_focus(|_, _| Vec::new()),
            model.with_scheduler(|batch| batch.iter().map(|r| r.score).collect()),
        ] {
            let mut slot = None;
            for shape in [primary, tail] {
                Cpu.compile_band(
                    &k,
                    shape,
                    crate::jit_cache::Band {
                        model: Some(&dynamic),
                        witness: &mut slot,
                    },
                )
                .unwrap();
                assert!(slot.is_none());
                assert!(events.swap(0, Ordering::Relaxed) > 0);
            }
        }
    }

    /// The stages that make a schedule, at a width a test chooses: everything
    /// a compile runs before scoping.
    pub(crate) fn schedule_for(term: Term<'_>, shape: LatticeShape, lanes: u32) -> Lowered {
        let schedule =
            legalization(shape, lanes, OpSet::EMPTY).then(Lower(crate::program::XorLayout::Rows));
        schedule.run(term).expect("legalize")
    }

    /// Where the stages put a fold whose bound is a count: a lattice of two
    /// rows of eight at four lanes, so the column fold is one fold and
    /// nothing is left over to strip-mine (a width that is not a multiple of
    /// the lanes makes a main fold and a remainder that share one store).
    const TWO_BATCHES: LatticeShape = LatticeShape::new([8, 2]);
    const FOUR_LANES: u32 = 4;

    /// The scoped schedule of `kernel` at `TWO_BATCHES` and `FOUR_LANES`.
    fn nest_of(kernel: &pixelflow_ir::Kernel) -> crate::program::ScopedSchedule<()> {
        use crate::program::Nest;

        let schedule = schedule_for(kernel.term(), TWO_BATCHES, FOUR_LANES);
        Nest::default().run(schedule).expect("the schedule nests")
    }

    /// The `SUM` fold the kernel wrote, as the scope it opens and the scope
    /// it sits in: not one of the lattice's, which are `SEQ`.
    fn the_written_fold(
        scoped: &crate::program::ScopedSchedule<()>,
    ) -> &crate::program::ScopeFold<()> {
        use crate::program::{ScheduledOp, Scope};
        use pixelflow_ir::fold::Monoid;

        let sits_in = |fold: &crate::program::ScopeFold<()>| match fold.parent {
            Scope::Body => &scoped.body.schedule,
            Scope::Fold(j) => &scoped.folds[j].schedule,
        };
        let mut written = scoped.folds.iter().filter(|fold| {
            sits_in(fold).iter().any(|def| {
                def.value == fold.reduce
                    && matches!(def.op, ScheduledOp::Reduce { looping, .. } if looping.accumulation().is_some_and(|fold| fold.monoid() == Monoid::SUM))
            })
        });
        let fold = written.next().expect("the kernel's own fold survives");
        assert!(written.next().is_none(), "the kernel wrote one fold");
        fold
    }

    /// How many `Compare` and `If` defs `schedule` holds, in that order.
    fn count_guards(schedule: &[Def]) -> (usize, usize) {
        use crate::program::ScheduledOp;

        let compares = schedule
            .iter()
            .filter(|def| matches!(def.op, ScheduledOp::Compare(..)))
            .count();
        let ifs = schedule
            .iter()
            .filter(|def| matches!(def.op, ScheduledOp::If(..)))
            .count();
        (compares, ifs)
    }

    /// `X · Σ_{k<n} (X + k)`: the body varies with the column, the bound
    /// with nothing. The guard's masks vary with nothing either, so they are
    /// computed once per call, in the body, whichever scope the fold is in;
    /// the fold and its two `If`s are the column fold's and read the masks from outside.
    #[test]
    fn a_guard_on_a_uniform_count_is_computed_once_per_call() {
        use crate::program::Scope;
        use pixelflow_ir::fold::Monoid;
        use pixelflow_ir::{Kernel, Uniform};

        let n = Uniform::new(7.0).kernel();
        let sum = Kernel::over_values(Monoid::SUM, &Kernel::constant(0.0), &n, |k| {
            Kernel::x().add(k)
        });
        use pixelflow_search::runtime::tiles::sweep::SweepOrder;
        for order in [SweepOrder::Rows, SweepOrder::Columns] {
            let mut lowered = schedule_for(Kernel::x().mul(&sum).term(), TWO_BATCHES, FOUR_LANES);
            lowered.traversal.order = order;
            let scoped = Nest::default().run(lowered).expect("nest the traversal");

            // Three tests of the domain (`0 <= n`, `n <= 2^24`, `floor(n) == n`) and
            // the range's (`0 < n`).
            let (compares, ifs) = count_guards(&scoped.body.schedule);
            assert_eq!((compares, ifs), (4, 0), "the masks are the call's");
            for fold in &scoped.folds {
                assert_eq!(count_guards(&fold.schedule).0, 0, "no mask is the fold's");
            }

            let Scope::Fold(column) = the_written_fold(&scoped).parent else {
                panic!("the fold is inside the lattice's, not in the body")
            };
            let stores = scoped.folds[column]
                .schedule
                .iter()
                .any(|def| matches!(def.op, crate::program::ScheduledOp::Write { .. }));
            assert_eq!(stores, order == SweepOrder::Rows);
            if order == SweepOrder::Columns {
                assert!(
                    scoped.folds.iter().any(|f| f.parent == Scope::Fold(column)
                        && f.schedule
                            .iter()
                            .any(|d| matches!(d.op, crate::program::ScheduledOp::Write { .. }))),
                    "the inner row stores the column's result"
                );
            }
            assert_eq!(
                count_guards(&scoped.folds[column].schedule).1,
                2,
                "both guard `If`s sit in the column fold, beside the fold they own"
            );
        }
    }

    /// `X + Σ_{k<n} k`: nothing the fold reads varies with the lattice, so
    /// the fold, its guard and its masks are all the call's. The carve sees
    /// the outer `If`, not the `Reduce`, as the def a deeper fold reads: the
    /// fold is its guard's alone and is carved at the body level, where the
    /// arm blocks hold it.
    #[test]
    fn a_fold_whose_body_reads_no_coordinate_is_carved_in_the_body() {
        use crate::program::{ScheduledOp, Scope};
        use pixelflow_ir::fold::Monoid;
        use pixelflow_ir::{Kernel, Uniform};

        let n = Uniform::new(7.0).kernel();
        let sum = Kernel::over_values(Monoid::SUM, &Kernel::constant(0.0), &n, |k| k.clone());
        let scoped = nest_of(&Kernel::x().add(&sum));

        let written = the_written_fold(&scoped);
        assert_eq!(written.parent, Scope::Body);
        let (_, ifs) = count_guards(&scoped.body.schedule);
        assert_eq!(ifs, 2, "the guard's two `If`s are the call's");

        let guarded = scoped
            .body
            .schedule
            .iter()
            .find_map(|def| match def.op {
                ScheduledOp::If(_, ran, _)
                    if matches!(
                        scoped.body.schedule.iter().find(|d| d.value == ran),
                        Some(d) if matches!(d.op, ScheduledOp::If(..))
                    ) =>
                {
                    Some(def.value)
                }
                _ => None,
            })
            .expect("the outer `If` of the guard");
        let lattice = scoped.folds.iter().filter(|f| f.reduce != written.reduce);
        let reads: Vec<_> = lattice
            .flat_map(|fold| fold.outer.iter().copied())
            .collect();
        let body_uses_guarded: Vec<_> = scoped
            .body
            .schedule
            .iter()
            .filter(|def| {
                def.value == guarded || crate::program::operands(&def.op).any(|v| v == guarded)
            })
            .map(|def| def.value)
            .collect();
        assert!(
            reads.iter().any(|v| body_uses_guarded.contains(v)),
            "the lattice's folds read the outer `If` (directly or through a call-hoisted op)"
        );
        assert!(
            !reads.contains(&written.reduce),
            "and never the `Reduce`: it is read by its guard alone"
        );
    }

    use crate::program::{Def, ScheduledOp};
    use pixelflow_ir::fold::{Binder, Bound, Fold, KNOWN_RANGE, Monoid};
    use pixelflow_ir::{ExprData, Lit, Node, OpKind};

    /// Every `Reduce` reachable from `root`.
    fn reachable_reduces(arena: &ExprArena, root: ExprId) -> usize {
        let mut seen = arena.dag().side_table(false);
        let mut stack = vec![arena.at(root)];
        let mut count = 0;
        while let Some(n) = stack.pop() {
            if std::mem::replace(&mut seen[n], true) {
                continue;
            }
            if matches!(*n, ExprData::Reduce(_)) {
                count += 1;
            }
            stack.extend(n.children());
        }
        count
    }

    /// A `Reduce` whose body reads another `Reduce`'s result reaches the
    /// backend as written: two folds, one inside the other, both inside the
    /// lattice's three. This used to be the one shape `legalize` still
    /// unrolled (`expand_nested_reduce`, deleted), because codegen carved
    /// fold bodies out one level at a time; it carves a fold inside a fold
    /// now, and the pass went with the restriction it existed for.
    ///
    /// `inner = sum_{i<3}(X+i)`; `outer = sum_{j<2}(inner+j)`.
    #[test]
    fn legalization_leaves_a_nested_reduce_standing_inside_the_lattices_folds() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let inner_binder = Binder::from_slot(0).expect("slot 0 exists");
        let i = a.push_var(inner_binder.var());
        let inner_body = a.push_binary(OpKind::Add, x, i);
        let inner = a.push_reduce(
            Fold::new(Monoid::SUM, inner_binder),
            Bound::Lit(0),
            Bound::Lit(3),
            inner_body,
        );

        let outer_binder = Binder::from_slot(1).expect("slot 1 exists");
        let j = a.push_var(outer_binder.var());
        let outer_body = a.push_binary(OpKind::Add, inner, j);
        let root = a.push_reduce(
            Fold::new(Monoid::SUM, outer_binder),
            Bound::Lit(0),
            Bound::Lit(2),
            outer_body,
        );

        let Factored {
            arena: legalized,
            root: new_root,
            ..
        } = legalization(LatticeShape::new([4, 1]), FOUR_LANES, OpSet::EMPTY)
            .run(a.term(root))
            .expect("legalize");
        // The arena holds the kernel's two folds and no loop of the lattice's.
        assert_eq!(
            reachable_reduces(&legalized, new_root),
            2,
            "both folds must survive legalization, and the traversal adds none"
        );
        let ExprData::Reduce(header) = *legalized.at(new_root) else {
            panic!("root must be the kernel's outer fold");
        };
        assert_eq!(header.fold().monoid(), Monoid::SUM);
        // A fold's range is read through the arena, which panics on any other
        // node: keep the shape check first.
        let ranges_over = |n: Node<'_, ExprData>, range: std::ops::Range<u64>| {
            matches!(*n, ExprData::Reduce(_))
                && n.known_range().expect(KNOWN_RANGE).range() == range
        };
        let outer = legalized
            .dag()
            .iter()
            .find(|&n| ranges_over(n, 0..2))
            .expect("the outer kernel fold survives");
        let (ExprData::Reduce(_), &[body, ..]) = (outer.get(), &*outer.kids()) else {
            unreachable!()
        };
        let (ExprData::Op(OpKind::Add), &[lhs, _]) = (body.get(), &*body.kids()) else {
            panic!("the outer body must still be `inner + j`");
        };
        assert!(
            ranges_over(lhs, 0..3),
            "the inner Reduce must be the outer body's own operand, not unrolled into it"
        );
    }

    /// `legalize` of `X + Σ_{k<u} k` at `[4, 2]` with four lanes: the kernel
    /// reads the sum only through its guard, and the schedule is walked by the
    /// lattice's two loops around one store.
    #[test]
    fn legalization_guards_a_value_bounded_fold_inside_the_lattice() {
        let mut a = ExprArena::new();
        let slot = a.declare_uniform(pixelflow_ir::Uniform::new(8.0).decl());
        let u = a.push_uniform(slot);
        let binder = Binder::from_slot(0).expect("slot 0 exists");
        let k = a.push_var(binder.var());
        let sum = a.push_reduce(
            Fold::new(Monoid::SUM, binder),
            Bound::Lit(0),
            Bound::Value(u),
            k,
        );
        let x = a.push_var(0);
        let root = a.push_binary(OpKind::Add, x, sum);

        let Factored {
            arena: legalized,
            root: new_root,
            ..
        } = legalization(LatticeShape::new([4, 2]), FOUR_LANES, OpSet::EMPTY)
            .run(a.term(root))
            .expect("legalize");

        // An arena keeps the nodes a rebuild replaced, so only what the root
        // reaches is the legalized kernel.
        let mut seen = legalized.dag().side_table(false);
        let mut stack = vec![legalized.at(new_root)];
        let mut reachable = Vec::new();
        while let Some(n) = stack.pop() {
            if !std::mem::replace(&mut seen[n], true) {
                reachable.push(n);
                stack.extend(n.children());
            }
        }
        let valued: Vec<Node<'_, ExprData>> = reachable
            .iter()
            .copied()
            .filter(|n| matches!(**n, ExprData::Reduce(_)))
            .collect();
        assert_eq!(
            valued.len(),
            1,
            "the kernel's fold is the one whose range is a value"
        );
        assert!(valued[0].known_range().is_none());

        let new_root = legalized.at(new_root);
        let fold_node = valued[0];
        // Every def-use path from `new_root` to the value-bounded fold must
        // pass through the two-level guard `If(_, If(_, fold, _), NaN)`,
        // regardless of how affine hoisting reassociates outer sums.
        fn every_path_to_fold_is_guarded(
            node: Node<'_, ExprData>,
            fold: Node<'_, ExprData>,
        ) -> (bool, bool) {
            if node == fold {
                return (true, false);
            }
            if let (ExprData::Op(OpKind::If), &[_, ran, nan]) = (node.get(), &*node.kids())
                && matches!(*nan, ExprData::Const(Lit::Real(v)) if v.is_nan())
                && let (ExprData::Op(OpKind::If), &[_, inner, _]) = (ran.get(), &*ran.kids())
                && inner == fold
            {
                return (true, true);
            }
            let mut reaches_fold = false;
            for child in node.children() {
                let (reaches, guarded) = every_path_to_fold_is_guarded(child, fold);
                if reaches {
                    if !guarded {
                        return (true, false);
                    }
                    reaches_fold = true;
                }
            }
            (reaches_fold, reaches_fold)
        }
        let (reaches, all_guarded) = every_path_to_fold_is_guarded(new_root, fold_node);
        assert!(reaches, "the bounded fold must remain reachable from root");
        assert!(
            all_guarded,
            "every path from root to the bounded fold must pass through its two-level guard"
        );
        // Negative check: an unguarded second use fails the path-guard invariant.
        let mut bad = legalized.clone();
        let bad_root = bad.push_binary(
            OpKind::Add,
            legalized.id_of(new_root),
            legalized.id_of(fold_node),
        );
        let (_, bad_guarded) =
            every_path_to_fold_is_guarded(bad.at(bad_root), bad.at(legalized.id_of(fold_node)));
        assert!(
            !bad_guarded,
            "an unguarded second consumer must fail guard coverage"
        );

        let lowered = schedule_for(a.term(root), LatticeShape::new([4, 2]), FOUR_LANES);
        let scoped = Nest::default().run(lowered).expect("the schedule nests");
        let schedule: Vec<&Def> = core::iter::once(&scoped.body)
            .map(|region| &region.schedule)
            .chain(scoped.folds.iter().map(|fold| &fold.schedule))
            .flatten()
            .collect();
        let count =
            |keep: fn(&ScheduledOp) -> bool| schedule.iter().filter(|d| keep(&d.op)).count();
        assert_eq!(count(|op| matches!(op, ScheduledOp::Write { .. })), 1);
        assert_eq!(
            count(|op| matches!(
                op,
                ScheduledOp::Reduce {
                    looping: crate::program::Looping::Sweep { .. },
                    ..
                }
            )),
            2,
            "the row and column loops"
        );
    }

    /// The backstop for an arena that never became a `Kernel`.
    /// `Kernel::from_parts` refuses an arena naming a retired axis
    /// (`pixelflow-ir`'s `an_arena_naming_a_retired_axis_is_not_a_kernel`),
    /// but `compile` takes a bare arena: the benchmark harnesses and corpus
    /// tools call it directly, and a rewrite rule that instantiated one of
    /// its own metavariables would hand it one past that refusal. So the
    /// arena goes straight in here, and the refusal is this function's own.
    #[test]
    #[should_panic(expected = "emit::compile: the term names Var")]
    fn an_arena_naming_a_retired_axis_never_reaches_the_emitter() {
        let mut a = pixelflow_ir::arena::ExprArena::new();
        let x = a.push_var(0);
        let z = a.push_var(2);
        let root = a.push_binary(pixelflow_ir::OpKind::Add, x, z);
        let _refused = super::compile(&a, root, LatticeShape::new([4, 4]));
    }

    #[test]
    fn a_column_sweep_preserves_pitched_stores_origins_and_reduction_order() {
        use pixelflow_ir::{Kernel, Monoid};
        use pixelflow_search::runtime::tiles::sweep::SweepOrder;
        let x = Kernel::x();
        let y = Kernel::y();
        let sum = Kernel::over(Monoid::SUM, 0..64, |i| x.add(i));
        let field = x.lt(&y).select(sum.add(&y), sum.sub(&y));
        let mut arena = ExprArena::new();
        let root = arena.splice_term(field.term());
        let origin = [-9.0f32, 5.0];
        let ctx = [core::ptr::null(), origin.as_ptr()];
        for width in [64, 67] {
            const PITCH: usize = 73;
            const H: usize = 5;
            let shape = LatticeShape::new([width, H as u32]);
            let lowered = schedule_for(arena.term(root), shape, 4);
            assert_eq!(
                lowered.traversal.order,
                if width == 64 {
                    SweepOrder::Columns
                } else {
                    SweepOrder::Rows
                }
            );
            use pixelflow_search::egraph::decision::Site;
            use pixelflow_search::runtime::tiles::sweep::Weights;
            use std::sync::{Arc, Mutex};

            // Send opposite prices through the actual emission entry. A tail
            // cannot be made legal by improving the price of the column row.
            for cheaper in [SweepOrder::Rows, SweepOrder::Columns] {
                let observations = Arc::new(Mutex::new(Vec::new()));
                let history = Arc::clone(&observations);
                let mut model = isa::target().search_model().clone().observe(move |o| {
                    let order = match o.site {
                        Site::SweepRows(extent, _) => {
                            assert_eq!(extent, shape.extent());
                            SweepOrder::Rows
                        }
                        Site::SweepColumns(extent, _) => {
                            assert_eq!(extent, shape.extent());
                            SweepOrder::Columns
                        }
                        _ => return,
                    };
                    history.lock().unwrap().push((order, o.score));
                });
                let penalty = |order| Weights {
                    stores: u32::from(order != cheaper),
                    ..Weights::ZERO
                };
                model.sweep.rows = penalty(SweepOrder::Rows);
                model.sweep.columns = penalty(SweepOrder::Columns);
                let kernel =
                    super::compile_term_with_schedule(arena.term(root), shape, &model).unwrap();
                let events = observations.lock().unwrap();
                if width == 64 {
                    assert_eq!(events.len(), 2);
                    assert_eq!(events[0].0, SweepOrder::Rows);
                    assert_eq!(events[1].0, SweepOrder::Columns);
                    for &(order, score) in events.iter() {
                        assert_eq!(score == 0, order == cheaper);
                    }
                } else {
                    assert!(events.is_empty(), "partial batches must stay in rows");
                }

                let mut actual = [-321.0; PITCH * H];
                // SAFETY: the expression reads just the origin, which outlives
                // the call. Every store, including the last, fits in this array.
                unsafe {
                    kernel.code.call(ctx.as_ptr(), actual.as_mut_ptr(), PITCH);
                }
                for (j, row) in actual.as_chunks::<PITCH>().0.iter().enumerate() {
                    let y = origin[1] + j as f32;
                    for (i, &value) in row.iter().enumerate() {
                        let x = origin[0] + i as f32;
                        let sum = (0..64).fold(0.0, |sum, k| sum + (x + k as f32));
                        let expected = if i >= width as usize {
                            -321.0
                        } else if x < y {
                            sum + y
                        } else {
                            sum - y
                        };
                        assert_eq!(
                            value.to_bits(),
                            expected.to_bits(),
                            "at {i},{j} in width {width}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn product_preserves_mixed_masks_and_pitched_rows() {
        use pixelflow_ir::{
            Kernel, OpKind,
            fold::{Binder, Bound, Fold, Monoid},
        };
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let index = Binder::from_slot(0).unwrap();
        let i = a.push_var(index.var());
        let c = a.push_unary(OpKind::Sqrt, i);
        let v = a.push_binary(OpKind::Sub, x, c);
        let mask = a.push_binary(OpKind::Lt, x, i);
        let value = a.push_ternary(OpKind::If, mask, v, c);
        let root = a.push_reduce(
            Fold::new(Monoid::SUM, index),
            Bound::Lit(0),
            Bound::Lit(128),
            value,
        );
        let low = a.push_const(9.0);
        let high = a.push_const(42.0);
        let before = a.push_binary(OpKind::Lt, x, low);
        let inside = a.push_binary(OpKind::Lt, x, high);
        let guarded = a.push_ternary(OpKind::If, inside, root, high);
        let nested = a.push_ternary(OpKind::If, before, low, guarded);
        check_product(Kernel::from_parts(a.clone(), nested));

        // The fold is needed on either outer interval. Adjacent vectors
        // can disagree about which interval, or whether either is active.
        let left = a.push_ternary(OpKind::If, before, root, low);
        let right = a.push_ternary(OpKind::If, inside, high, root);
        let siblings = a.push_binary(OpKind::Add, left, right);
        let scoped = crate::schedule::schedule(LatticeShape::new([64, 3]), 4, OpSet::EMPTY)
            .run(a.term(siblings))
            .unwrap();
        assert!(scoped.folds.iter().any(|f| {
            f.analysis
                .arms
                .iter()
                .any(|arm| matches!(arm.guard, crate::program::Guard::Any(_)))
        }));
        check_product(Kernel::from_parts(a, siblings));
    }

    fn check_product(kernel: pixelflow_ir::Kernel) {
        let shape = LatticeShape::new([64, 3]);
        let selected = pixelflow_search::runtime::optimize_columns(
            kernel.term(),
            shape,
            core::num::NonZeroU32::new(4).unwrap(),
        )
        .unwrap();
        assert!(selected.product.is_some(), "no product selected");
        let (arena, root) = selected.term.as_ref();
        let scoped = schedule_for_batches(shape, 4, OpSet::EMPTY, crate::program::Batches::Product)
            .then(AttachProduct(selected.product))
            .run(arena.term(*root))
            .unwrap();
        assert!(scoped.product.is_some());
        let reference = compile(arena, *root, shape).unwrap();
        let linked = crate::jit_cache::compile(&kernel, shape).unwrap();
        if crate::isa::detect() == crate::isa::Isa::Neon {
            assert_ne!(
                reference.code.as_bytes(),
                linked.kernel.as_bytes(),
                "the JIT must actually lower the product"
            );
        }
        let origin = [2.0f32, 5.0];
        let ctx = [core::ptr::null(), origin.as_ptr()];
        let mut expected = [-1.0; 3 * 67];
        let mut actual = expected;
        // SAFETY: no buffers or uniforms. The origin and pitched rows
        // outlive both calls, including the last full SIMD store.
        unsafe {
            reference.code.call(ctx.as_ptr(), expected.as_mut_ptr(), 67);
            linked.kernel.call(ctx.as_ptr(), actual.as_mut_ptr(), 67);
        }
        assert_eq!(actual, expected);
    }

    /// A lookup's row is a table read like any other to the product: shared
    /// across two vectors when nothing guards it, and refused under a guard
    /// the vectors can disagree on, since the merged guard would read a row
    /// one of them never asked for.
    #[test]
    fn a_product_never_merges_a_guard_over_a_lookups_row() {
        use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
        use pixelflow_ir::{Bits, Kernel, kind::OpKind};

        let table = BufferDecl {
            id: BufferIdentity::mint(),
            width: 4,
            height: 128,
        };
        let looked = |i: &Kernel| {
            Bits::lookup(table, i, &Kernel::x().trunc_to_int())
                .int()
                .to_real()
        };
        // The root is work two vectors share, which is what buys a product.
        let zero = Kernel::constant(0.0);
        let open = Kernel::sum_over(128, |i| looked(i).add(&i.sqrt()));
        let guarded = Kernel::sum_over(128, |i| {
            let read = Kernel::x().lt(i).select(looked(i), &zero);
            read.add(&i.sqrt())
        });

        let shape = LatticeShape::new([64, 3]);
        let lanes = core::num::NonZeroU32::new(FOUR_LANES).expect("four");
        let native = OpSet::EMPTY.with(OpKind::Lookup);
        let kept = |kernel: &Kernel| {
            let selected =
                pixelflow_search::runtime::optimize_columns(kernel.term(), shape, lanes).unwrap();
            assert!(selected.product.is_some(), "no product selected");
            let (arena, root) = selected.term.as_ref();
            schedule_for_batches(shape, FOUR_LANES, native, crate::program::Batches::Product)
                .then(AttachProduct(selected.product))
                .run(arena.term(*root))
                .unwrap()
                .product
                .is_some()
        };
        assert!(kept(&open), "a row both vectors read is shared");
        assert!(!kept(&guarded), "a guard they disagree on is not");
    }

    /// A lookup keeps its byte shuffle exactly where the target has one and
    /// the row is the same in every lane; its table row is then placed by
    /// the row's variance, so a row that varies only by lattice row is read
    /// once per row and not once per batch. Anywhere else it is word
    /// arithmetic, and no `Shuffle` reaches selection.
    #[test]
    fn a_lookup_is_a_shuffle_only_where_the_target_and_the_row_allow() {
        use crate::program::ScheduledOp;
        use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
        use pixelflow_ir::{Bits, Kernel};

        let table = BufferDecl {
            id: BufferIdentity::mint(),
            width: 4,
            height: 8,
        };
        let x = Kernel::x().trunc_to_int();
        let by_row = Bits::lookup(table, &Kernel::y().floor(), &x).into_kernel();
        let by_lane = Bits::lookup(table, &Kernel::x().floor(), &x).into_kernel();
        let lowered = |kernel: &Kernel, native| {
            legalization(TWO_BATCHES, FOUR_LANES, native)
                .then(Lower(crate::program::XorLayout::Rows))
                .run(kernel.term())
                .expect("legalize")
        };
        let shuffles = |lowered: &Lowered| {
            lowered
                .schedule
                .iter()
                .filter(|def| matches!(def.op, ScheduledOp::Shuffle(..)))
                .count()
        };
        let lookup = OpSet::EMPTY.with(pixelflow_ir::kind::OpKind::Lookup);

        let native = lowered(&by_row, lookup);
        assert_eq!(shuffles(&native), 1);
        let row = native
            .schedule
            .iter()
            .find(|def| matches!(def.op, ScheduledOp::TableRow(..)))
            .expect("a shuffle reads a table row");
        assert!(row.variance.is_invariant_in(native.traversal.lane.var()));
        assert!(row.variance.is_invariant_in(native.traversal.col.var()));
        assert!(!row.variance.is_invariant_in(native.traversal.row.var()));

        assert_eq!(shuffles(&lowered(&by_lane, lookup)), 0);
        assert_eq!(shuffles(&lowered(&by_row, OpSet::EMPTY)), 0);
    }

    /// What reads only a bit matrix is placed by the matrix's variance: with
    /// one matrix per lattice row, taking its columns apart is done once per
    /// row, and each batch is left four ops a column, less the shift by zero
    /// and the join before the first.
    #[test]
    fn a_bit_matrix_is_taken_apart_outside_the_lanes_it_is_the_same_in() {
        use crate::program::{BinaryOp, ScheduledOp};
        use pixelflow_ir::{BitMatrix, Kernel};

        let x = Kernel::x().trunc_to_int();
        let by_row = Kernel::y().trunc_to_int();
        let matrix = BitMatrix::from_words([by_row.clone(), by_row.shl(9)]);
        for product in [BitMatrix::xor_of_ands, BitMatrix::or_of_ands] {
            let kernel = product(&matrix, &x).into_kernel();
            let native = legalization(TWO_BATCHES, FOUR_LANES, OpSet::EMPTY)
                .then(Lower(crate::program::XorLayout::Rows))
                .run(kernel.term())
                .expect("legalize");
            let words = |per_batch: bool| {
                native
                    .schedule
                    .iter()
                    .filter(|def| {
                        let hoisted = [native.traversal.lane, native.traversal.col]
                            .iter()
                            .all(|binder| def.variance.is_invariant_in(binder.var()));
                        let word = match def.op {
                            ScheduledOp::ShiftImm(..) => true,
                            ScheduledOp::Binary(op, ..) => matches!(
                                op,
                                BinaryOp::BitAnd
                                    | BinaryOp::BitOr
                                    | BinaryOp::BitXor
                                    | BinaryOp::IMul
                            ),
                            _ => false,
                        };
                        word && hoisted != per_batch
                    })
                    .count()
            };
            assert_eq!(words(true), 7 + 8 + 8 + 7);
            // A word's four columns are three shifts and three masks, and the
            // second word is itself a shift.
            assert_eq!(words(false), 2 * (3 + 3) + 1);
        }
    }

    /// The same on a target with an instruction for the product: what reads
    /// only the matrix is a def of its own, outside every lane and batch the
    /// matrix is the same in. A matrix per lane leaves the or of ANDs in word
    /// arithmetic, since its product reads one matrix for the whole batch, and
    /// gives the exclusive or two vectors of matrices.
    #[test]
    fn a_native_bit_matrix_product_is_made_ready_outside_the_lanes() {
        use crate::program::ScheduledOp;
        use pixelflow_ir::kind::OpKind;
        use pixelflow_ir::{BitMatrix, Kernel};

        let native = OpSet::EMPTY.with(OpKind::BitMatXor).with(OpKind::BitMatOr);
        let by_row = Kernel::y().trunc_to_int();
        let by_lane = Kernel::x().trunc_to_int();
        let lowered = |words: [&pixelflow_ir::Bits; 2], product: fn(&BitMatrix, &_) -> _| {
            let matrix = BitMatrix::from_words([words[0].clone(), words[1].shl(9)]);
            let kernel: pixelflow_ir::Bits = product(&matrix, &by_lane);
            legalization(TWO_BATCHES, FOUR_LANES, native)
                .then(Lower(crate::program::XorLayout::Rows))
                .run(kernel.into_kernel().term())
                .expect("legalize")
        };
        let ready = |lowered: &Lowered| -> Vec<bool> {
            let batch = [lowered.traversal.lane, lowered.traversal.col];
            let is_ready = |op: &ScheduledOp| {
                matches!(
                    op,
                    ScheduledOp::MatrixRows(..) | ScheduledOp::NibbleColumns(..)
                )
            };
            lowered
                .schedule
                .iter()
                .filter(|def| is_ready(&def.op))
                .map(|def| {
                    batch
                        .iter()
                        .all(|binder| def.variance.is_invariant_in(binder.var()))
                })
                .collect()
        };
        let (xor, or) = (BitMatrix::xor_of_ands, BitMatrix::or_of_ands);
        assert_eq!(ready(&lowered([&by_row; 2], xor)), [true]);
        assert_eq!(ready(&lowered([&by_row; 2], or)), [true, true]);
        // One word that differs by lane makes the whole matrix differ by lane.
        for words in [
            [&by_lane, &by_lane],
            [&by_row, &by_lane],
            [&by_lane, &by_row],
        ] {
            assert_eq!(ready(&lowered(words, xor)), [false, false]);
            assert!(ready(&lowered(words, or)).is_empty());
        }
    }
}
