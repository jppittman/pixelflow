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
        let program = Selection {
            model: search.model(),
            shape,
            definitions: BTreeMap::new(),
        }.select(entry)?;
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

    pub(crate) fn resolve(
        self,
        program: &mut crate::search::runtime::ColumnProgram,
        model: &SearchModel,
        shape: bounds::Axes,
    ) -> Result<(), CompileError> {
        Selection {
            model,
            shape,
            definitions: BTreeMap::new(),
        }
        .bind(program)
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

struct Selection<'a> {
    model: &'a SearchModel,
    shape: bounds::Axes,
    definitions: BTreeMap<KernelKey, Option<KernelRef>>,
}

impl Selection<'_> {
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
            RowSearch::for_kernel(k, self.shape)
                .with_search(self.model)
                .with_oracle(&Resolver)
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
        let body = self.select(k.kernel())?;
        let (a, r) = alloc::sync::Arc::unwrap_or_clone(body.term);
        self.definitions
            .insert(key, Some(KernelStore::intern(&Kernel::from_parts(a, r))));
        Ok(())
    }
    // Search prices a closed application as one leaf. Recover its actual
    // coordinates before any lattice contramap, keeping the definition named.
    fn bind(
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
