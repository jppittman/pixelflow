//! Resolve local definitions against one entry environment, in dependency order.
#[cfg(test)]
use crate::ir::Traversal as _;
use super::LinkRegistry;
use crate::codegen::error::CompileError;
use crate::ir::{ExprData, KernelKey, bounds, Term};
use crate::ir::{Kernel, KernelRef, KernelStore};
use crate::search::{
    egraph::decision::SearchModel,
    runtime::{
        RowSearch,
        tiles::invocation::{Inputs, LinkOracle, Protocol, RefContract},
    },
};
use alloc::collections::BTreeMap;

/// All outputs of one link share the entry and its concrete argument identities.
/// Only the schedule and immutable prices participate in selection. Output
/// representation is an emitter concern. A live policy may change between calls.
pub(crate) struct Selections<'a> {
    pub(crate) kernel: &'a Kernel,
    entries: Vec<Selected<'a>>,
}

struct Selected<'a> {
    shape: bounds::Axes,
    lanes: core::num::NonZeroU32,
    model: &'a SearchModel,
    term: alloc::sync::Arc<(crate::ir::ExprArena, crate::ir::ExprId)>,
}

impl<'a> Selections<'a> {
    pub(crate) fn new(kernel: &'a Kernel) -> Self {
        Self { kernel, entries: Vec::new() }
    }

    pub(crate) fn emit<B: crate::codegen::backend::Backend + ?Sized>(
        &mut self, backend: &B, shape: bounds::Axes, model: &'a SearchModel,
    ) -> Result<B::Program, B::Error> {
        let lanes = backend.lanes();
        let term = self.rows(lanes, shape, model)?;
        backend.emit(&term.0, term.1, shape)
    }

    pub(crate) fn rows(
        &mut self, lanes: core::num::NonZeroU32, shape: bounds::Axes, model: &'a SearchModel,
    ) -> Result<alloc::sync::Arc<(crate::ir::ExprArena, crate::ir::ExprId)>, CompileError> {
        if let Some(hit) = self.entries.iter().find(|e| {
            e.shape == shape && e.lanes == lanes && core::ptr::eq(e.model, model)
        }) {
            return Ok(hit.term.clone());
        }
        #[cfg(test)]
        EXTRACTIONS.set(EXTRACTIONS.get() + 1);
        let term = crate::codegen::schedule::Rows::independent(lanes, model)
            .extract(self.kernel, shape)?;
        let term = match crate::codegen::backend::linked(&term, &self.kernel.link_signature().expanded) {
            alloc::borrow::Cow::Borrowed(_) => term,
            alloc::borrow::Cow::Owned(bound) => alloc::sync::Arc::new(bound),
        };
        if model.reusable() {
            self.entries.push(Selected { shape, lanes, model, term: term.clone() });
        }
        Ok(term)
    }
}

#[cfg(test)]
std::thread_local! {
    static EXTRACTIONS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

pub(crate) struct Resolver;

impl LinkOracle for Resolver {
    fn contract(&self, key: KernelKey) -> Option<RefContract> {
        LinkRegistry::global().contract(key)
    }

    fn protocol(&self, _: KernelKey) -> Option<Protocol> {
        // Local definitions take two values and return one. The target model
        // prices invocation and the body competes with its inline expansion.
        Some(Protocol {
            fixed: Inputs {
                calls: 1,
                branches: 2,
                body: 0,
                moves: 0,
                stack: 0,
                loads: 0,
                stores: 0,
            },
            coordinate_loads: 0,
        })
    }
}

impl Resolver {
    /// Local ordinals distinguish equal code closed over different arguments.
    /// Each record uses the entry's ABI slots, including references in warps.
    pub(crate) fn archive(self, entry: &Kernel) -> Result<Vec<u8>, CompileError> {
        let slots = &entry.link_signature().expanded;
        let shape = bounds::scheduled(slots.uniforms.len());
        let search = RowSearch::for_kernel(entry, shape).with_oracle(&Resolver);
        let program = Selection::new(search.model(), shape).select(entry)?;
        let (arena, root) = &*program.term;
        let mut graph = Graph::default();
        graph.walk(arena.term(*root))?;
        let mut names = BTreeMap::new();
        let mut bytes = Vec::new();
        for name in graph.fixed.into_iter().chain(graph.scheduled) {
            let mut local = crate::ir::ExprArena::new();
            let id = local.splice_term(name.kernel().term());
            let (local, id) = local.relink(id, &slots.buffers, &slots.uniforms);
            super::wire::write_bound_with(&mut bytes, &local, id, |r| names[&r.key()]);
            names.insert(name.key(), names.len() as u64);
        }
        let (root_arena, root) = arena.relink(*root, &slots.buffers, &slots.uniforms);
        super::wire::write_bound_with(&mut bytes, &root_arena, root, |r| names[&r.key()]);
        Ok(bytes)
    }

    pub(super) fn instantiate(
        self, mut bytes: &[u8], env: &crate::ir::ExprArena,
    ) -> Result<Kernel, super::LinkerError> {
        let mut definitions: Vec<KernelRef> = Vec::new();
        loop {
            let (arena, id) = super::wire::read_bound_term(&mut bytes, env.clone(), |key| {
                usize::try_from(key.bits()).ok().and_then(|i| definitions.get(i)).cloned()
                    .ok_or(super::LinkerError::InvalidNativeImpl("forward or missing private definition"))
            })?;
            let body = if arena.term(id).has_dwrt() {
                Kernel::from_parts(arena, id)
            } else {
                Kernel::from_extraction(arena, id)
            };
            if bytes.is_empty() {
                return Ok(body);
            }
            definitions.push(KernelStore::intern(&body));
        }
    }

    /// Only the work estimate sees an expansion. Emission retains the selected edges.
    pub(crate) fn quote(
        self,
        arena: &crate::ir::ExprArena,
        root: crate::ir::ExprId,
    ) -> Result<(crate::ir::ExprArena, crate::ir::ExprId), CompileError> {
        Ok(crate::ir::passes::expand_refs_owned(arena, root))
    }

    pub(crate) fn visit(
        self,
        entry: Term<'_>,
        mut emit: impl FnMut(u64, Term<'_>) -> Result<(), CompileError>,
    ) -> Result<(), CompileError> {
        let mut graph = Graph::default();
        graph.walk(entry)?;
        // A dynamic bound is an operand of a compiled loop. Only definitions
        // with a schedule dependency wait for the schedule binding layout.
        for name in graph.fixed.into_iter().chain(graph.scheduled) {
            let env = entry.env();
            let mut arena = crate::ir::ExprArena::new();
            let root = arena.splice_term(name.kernel().term());
            let (arena, root) = arena.relink(root, &env.buffers, &env.uniforms);
            emit(name.key().bits(), arena.term(root))?;
        }
        Ok(())
    }
}

pub(crate) struct Selection<'a> {
    model: &'a SearchModel,
    shape: bounds::Axes,
    definitions: BTreeMap<KernelKey, Option<KernelRef>>,
    contracts: BTreeMap<KernelKey, super::Contract>,
}

impl LinkOracle for Selection<'_> {
    fn selected(&self, key: KernelKey) -> Option<&Kernel> {
        self.definitions.get(&key)?.as_ref()?.body().filter(|k| !k.term().has_dwrt())
    }

    fn contract(&self, key: KernelKey) -> Option<RefContract> {
        let name = self.definitions.get(&key).and_then(Option::as_ref);
        Resolver.contract(key).or_else(|| self.contracts.get(&name?.key())?.pricing(name?.body()))
    }

    fn protocol(&self, key: KernelKey) -> Option<Protocol> {
        Resolver.protocol(key)
    }
}

impl<'a> Selection<'a> {
    pub(crate) fn new(model: &'a SearchModel, shape: bounds::Axes) -> Self {
        Self { model, shape, definitions: BTreeMap::new(), contracts: BTreeMap::new() }
    }

    // Visit direct edges only. Search sees each selected definition at its
    // own coordinates; the application supplies the actuals and demand.
    pub(crate) fn prepare(&mut self, term: Term<'_>) -> Result<(), CompileError> {
        if !term.node().names_a_kernel() || term.has_dwrt() || term.has_precision() {
            return Ok(());
        }
        for n in term.node().descendants() {
            if let ExprData::Ref(k) | ExprData::Apply(k) = n.get() {
                self.resolve(k)?;
            }
        }
        Ok(())
    }

    // An archived reader can still receive a coordinate map. Extract its
    // independent definitions now, preserving the derivative until that map
    // is known. An executable entry has already supplied its lattice map.
    fn select(&mut self, k: &Kernel) -> Result<crate::search::runtime::ColumnProgram, CompileError> {
        let mut body = if k.term().has_dwrt() {
            let mut arena = crate::ir::ExprArena::new();
            let root = arena.splice_term(k.term());
            crate::search::runtime::ColumnProgram {
                term: alloc::sync::Arc::new((arena, root)),
                product: None,
            }
        } else {
            self.prepare(k.term())?;
            #[cfg(test)]
            EXTRACTIONS.set(EXTRACTIONS.get() + 1);
            RowSearch::for_kernel(k, self.shape)
                .with_search(self.model)
                .with_oracle(self)
                .extract(None)?
        };
        self.bind(&mut body)?;
        Ok(body)
    }

    fn resolve(&mut self, k: &KernelRef) -> Result<(), CompileError> {
        let key = k.key();
        if let Some(existing) = self.definitions.get(&key) {
            assert!(existing.is_some(), "cyclic definition {key:?}");
            return Ok(());
        }
        // A retained artifact already contains its extracted, recursively
        // linked definition. Only its placement in this caller is new.
        if k.body().is_none_or(Kernel::is_extracted)
            || Resolver.contract(key).is_some_and(|c| !c.inlineable)
        {
            self.definitions.insert(key, Some(k.clone()));
            return Ok(());
        }
        self.definitions.insert(key, None);
        use crate::search::runtime::OptimizationError::Admission;
        let body = self.select(k.kernel()).map_err(|error| match error {
            CompileError::Optimization(Admission { unit: None, reason }) => {
                CompileError::Optimization(Admission { unit: Some(key), reason })
            }
            other => other,
        })?;
        let (a, r) = alloc::sync::Arc::unwrap_or_clone(body.term);
        let selected = KernelStore::intern(&Kernel::from_parts(a, r));
        if !selected.kernel().term().has_dwrt() && !self.contracts.contains_key(&selected.key()) {
            let contract = super::Contract::from_term_with_contracts(selected.kernel().term(), |child| {
                self.contracts.get(&child.key()).cloned()
            });
            self.contracts.insert(selected.key(), contract);
        }
        // An inlined body may introduce a reference to its selected child.
        self.definitions.entry(selected.key()).or_insert_with(|| Some(selected.clone()));
        self.definitions.insert(key, Some(selected));
        Ok(())
    }
    // Search prices a closed application as one leaf. Recover its actual
    // coordinates before any lattice contramap, keeping the definition named.
    pub(crate) fn bind(
        &mut self,
        program: &mut crate::search::runtime::ColumnProgram,
    ) -> Result<(), CompileError> {
        use crate::ir::passes::rebuild_arena;
        if !program.term.0.at(program.term.1).names_a_kernel() {
            return Ok(());
        }
        let (arena, root) = alloc::sync::Arc::make_mut(&mut program.term);
        *root = rebuild_arena(arena, *root, |a, n, _| {
            let ExprData::Ref(site) = n else { return None };
            let body = site.body()?.term();
            matches!(body.node().get(), ExprData::Apply(_)).then(|| a.splice_term(body))
        });
        for n in arena.at(*root).descendants() {
            if let ExprData::Ref(k) | ExprData::Apply(k) = n.get() {
                self.resolve(k)?;
            }
        }
        *root = rebuild_arena(arena, *root, |a, n, args| {
            let (k, point) = match (n, args) {
                (ExprData::Ref(k), _) => (k, [a.push_var(0), a.push_var(1)]),
                (ExprData::Apply(k), &[x, y]) => (k, [x, y]),
                _ => return None,
            };
            let k = self.definitions[&k.key()]
                .as_ref()
                .expect("unresolved definition");
            let [x, y] = point;
            Some(a.push_apply(k.clone(), x, y))
        });
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    Fixed,
    Scheduled,
}

/// Classify the reachable graph before relinking to the entry environment.
/// Looking at that environment would charge every sibling for all parameters.
#[derive(Default)]
struct Graph {
    resolved: BTreeMap<KernelKey, Stage>,
    fixed: Vec<KernelRef>,
    scheduled: Vec<KernelRef>,
}

impl Graph {
    fn walk(&mut self, term: Term<'_>) -> Result<Stage, CompileError> {
        let mut stage = Stage::Fixed;
        for node in term.node().descendants() {
            match node.get() {
                ExprData::Uniform(id)
                    if term.uniform_decl(*id).id.stage() == crate::ir::arena::BindingStage::Schedule =>
                {
                    stage = Stage::Scheduled;
                }
                ExprData::Ref(name) | ExprData::Apply(name) => {
                    let key = name.key();
                    let dependency = if let Some(&known) = self.resolved.get(&key) {
                        known
                    } else {
                        let definition = name.body().ok_or(CompileError::MissingDefinition(key))?;
                        let dependency = self.walk(definition.term())?;
                        match dependency {
                            Stage::Fixed => self.fixed.push(name.clone()),
                            Stage::Scheduled => self.scheduled.push(name.clone()),
                        }
                        self.resolved.insert(key, dependency);
                        dependency
                    };
                    stage = stage.max(dependency);
                }
                _ => {}
            }
        }
        Ok(stage)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::codegen::{backend::Backend, msl};
    use crate::ir::{Kernel, Uniform};

    use crate::link_fixture::{held, nested};

    #[test]
    fn stage_follows_calls_but_does_not_leak_to_siblings() {
        let count = crate::ir::ScheduleParam::new(3);
        let leaf = Kernel::x().add(&Uniform::new(2.).kernel()).by_ref();
        let sum = Kernel::over_schedule(crate::ir::Monoid::SUM, count, |i| leaf.add(i)).by_ref();
        let parent = sum.add(&leaf).by_ref();
        let root = parent.add(&sum).add(&leaf);
        let mut graph = Graph::default();
        assert!(graph.walk(root.term()).unwrap() == Stage::Scheduled);
        assert_eq!(graph.fixed.len(), 1);
        assert_eq!(graph.scheduled.len(), 2);
    }

    #[test]
    fn archived_derivative_observes_the_final_map() {
        let x = Kernel::x();
        let y = Kernel::y();
        let square = x.mul(&x).by_ref();
        let field = square.dx().by_ref().add(&y);
        let bytes = Resolver.archive(&field).unwrap();
        let loaded = Resolver.instantiate(&bytes, &crate::ir::ExprArena::new()).unwrap();
        assert!(loaded.term().has_dwrt());
        let mapped = loaded.by_ref().at([x.add(&x), y]);
        let mut arena = crate::ir::ExprArena::new();
        let root = arena.splice_term(mapped.term());
        let value = crate::ir::passes::lower_dwrt(&mut arena, root).unwrap();
        assert!(arena.at(value).names_a_kernel());
        assert!(!arena.term(value).has_dwrt());
        let value = crate::ir::passes::expand_refs(&mut arena, value);
        let expected = field.by_ref().at([x.add(&x), Kernel::y()]);
        let target = arena.splice_term(expected.term());
        let target = crate::ir::passes::lower_dwrt(&mut arena, target).unwrap();
        let target = crate::ir::passes::expand_refs(&mut arena, target);
        assert_eq!(value, target);
    }

    #[test]
    fn a_selection_serves_both_outputs_and_each_shared_definition_once() {
        use core::num::NonZeroU32;
        use crate::codegen::wgsl_program::{self, Target};
        use crate::codegen::wgsl_compute::ComputeKind;

        let field = nested(Uniform::new(2.)).trunc_to_int().expression();
        let mut link = Selections::new(&field);
        let before = EXTRACTIONS.get();
        let plane = Target::Compute(ComputeKind::WordIndices);
        let (_, compute, _) = wgsl_program::portable(&mut link, wgsl_program::TILE, plane).unwrap();
        let (_, surface, _) = wgsl_program::portable(&mut link, wgsl_program::TILE, Target::Surface).unwrap();
        assert!(compute.contains("@compute") && surface.contains("@fragment"));
        // The entry, its parent and the leaf reached through both paths.
        assert_eq!(EXTRACTIONS.get() - before, 3);

        let shape = bounds::fixed([16, 2]);
        let model = msl::metal_search_model();
        for target in [msl::Metal::words(), msl::Metal::pixels(msl::Destination::Texture)] {
            let output = msl::Linked::new(&field, &target, None).unwrap();
            link.emit(&output, shape, model).unwrap();
        }
        assert_eq!(EXTRACTIONS.get() - before, 6);
        let repriced = held(model);
        let one = NonZeroU32::MIN;
        link.rows(one, shape, &repriced).unwrap();
        link.rows(one, bounds::fixed([32, 2]), &repriced).unwrap();
        link.rows(NonZeroU32::new(4).unwrap(), shape, &repriced).unwrap();
        link.rows(one, shape, &repriced).unwrap();
        assert_eq!(EXTRACTIONS.get() - before, 15);
    }

    #[test]
    fn shared_partial_is_selected_once_after_the_final_map() {
        let x = Kernel::x();
        let y = Kernel::y();
        let leaf = Kernel::sum_over(64, |i| x.add(i).sin()).by_ref();
        let field = leaf.at([x.add(&y), y.clone()]).dx().add(&leaf.at([x, y]).dx());
        let mut link = Selections::new(&field);
        let before = EXTRACTIONS.get();
        for _ in 0..2 {
            link.rows(core::num::NonZeroU32::MIN, bounds::fixed([16, 2]), msl::metal_search_model()).unwrap();
        }
        // Both call sites use the same x partial.
        assert_eq!(EXTRACTIONS.get() - before, 2);
    }

    #[test]
    fn nested_definitions_share_a_leaf() {
        let gain = Uniform::new(2.);
        let k = nested(gain);
        let [metal, wgsl] = shader_sources(&k);
        for (text, signature) in [(&metal, "static uint kernel_"), (&wgsl, "fn kernel_")] {
            assert_eq!(text.matches(signature).count(), 2, "{text}");
            assert_eq!(text.matches("kernel_").count(), 5, "{text}");
        }
    }

    #[test]
    fn shader_linkers_can_retain_a_named_partial() {
        let x = Kernel::x();
        let y = Kernel::y();
        let leaf = Kernel::sum_over(64, |i| x.add(i).sin()).by_ref();
        let field = leaf.at([x.add(&y), y]).dx().add(&x);
        let [metal, wgsl] = shader_sources(&field);
        assert!(metal.contains("static uint kernel_"), "{metal}");
        assert!(wgsl.contains("fn kernel_"), "{wgsl}");
    }

    fn shader_sources(k: &Kernel) -> [String; 2] {
        let shape = bounds::fixed([16, 2]);
        let model = held(msl::metal_search_model());
        let (metal, _) = msl::Linked::new(k, &msl::Metal::indices(), None)
            .unwrap()
            .compile_with_search(k, shape, &model)
            .unwrap();
        let term = crate::codegen::schedule::Rows::independent(core::num::NonZeroU32::MIN, &model)
            .extract(k, shape)
            .unwrap();
        let term = crate::codegen::backend::linked(&term, &k.link_signature().expanded);
        let wgsl = crate::codegen::wgsl_compute::compute(
            &term.0,
            term.1,
            shape.extent(),
            crate::codegen::wgsl::TableBindings {
                tables: &[],
                planes: &[],
            },
            crate::codegen::wgsl_compute::ComputeKind::RealIndices,
        )
        .unwrap();
        [metal, wgsl]
    }
}
