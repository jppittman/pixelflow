//! Resolve local definitions against one entry environment, in dependency order.
use super::LinkRegistry;
use crate::codegen::error::CompileError;
use crate::ir::{ExprData, KernelKey, LatticeShape, Term};
use crate::ir::{Kernel, KernelRef, KernelStore};
use crate::search::{
    egraph::decision::SearchModel,
    runtime::{
        RowSearch,
        tiles::invocation::{Inputs, LinkOracle, Protocol, RefContract},
    },
};
use alloc::collections::{BTreeMap, BTreeSet};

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
    /// Only the work estimate sees an expansion. Emission retains the selected edges.
    pub(crate) fn quote(
        self,
        arena: &crate::ir::ExprArena,
        root: crate::ir::ExprId,
    ) -> Result<(crate::ir::ExprArena, crate::ir::ExprId), CompileError> {
        use super::{InliningLinker, StaticLinkScope, StaticLinker};
        let mut quote = arena.clone();
        let value = InliningLinker::new()
            .link(&mut quote, root, StaticLinkScope::All)
            .map_err(|_| CompileError::Legalize("unresolved definition in sweep quote"))?;
        Ok((quote, value))
    }

    pub(crate) fn resolve(
        self,
        program: &mut crate::search::runtime::ColumnProgram,
        model: &SearchModel,
        shape: LatticeShape,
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
        Graph {
            entry,
            resolved: BTreeSet::new(),
        }
        .walk(entry, &mut emit)
    }
}

struct Selection<'a> {
    model: &'a SearchModel,
    shape: LatticeShape,
    definitions: BTreeMap<KernelKey, Option<KernelRef>>,
}

impl Selection<'_> {
    fn resolve(&mut self, k: &KernelRef) -> Result<(), CompileError> {
        let key = k.key();
        if let Some(existing) = self.definitions.get(&key) {
            assert!(existing.is_some(), "cyclic definition {key:?}");
            return Ok(());
        }
        if Resolver.contract(key).is_some_and(|c| !c.inlineable) {
            return Err(crate::search::runtime::OptimizationError::OpaqueRef(key).into());
        }
        self.definitions.insert(key, None);
        let mut body = RowSearch::for_kernel(k.kernel(), self.shape)
            .with_search(self.model)
            .with_oracle(&Resolver)
            .extract(None)?;
        self.bind(&mut body)?;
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
        for n in arena.at(*root).descendants() {
            if let ExprData::Ref(k) = n.get()
                && Resolver.contract(k.key()).is_some_and(|c| !c.inlineable)
            {
                return Err(crate::search::runtime::OptimizationError::OpaqueRef(k.key()).into());
            }
        }
        *root = rebuild_arena(arena, *root, |a, n, _| {
            let ExprData::Ref(site) = n else { return None };
            let body = site.kernel().term();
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

struct Graph<'a> {
    entry: Term<'a>,
    resolved: BTreeSet<KernelKey>,
}

impl Graph<'_> {
    fn walk(
        &mut self,
        term: Term<'_>,
        emit: &mut impl FnMut(u64, Term<'_>) -> Result<(), CompileError>,
    ) -> Result<(), CompileError> {
        for node in term.node().descendants() {
            let (ExprData::Ref(name) | ExprData::Apply(name)) = node.get() else {
                continue;
            };
            let key = name.key();
            if self.resolved.contains(&key) {
                continue;
            }
            let env = self.entry.env();
            let mut arena = crate::ir::ExprArena::new();
            let root = arena.splice_term(name.kernel().term());
            let (arena, root) = arena.relink(root, &env.buffers, &env.uniforms);
            let body = arena.term(root);
            self.walk(body, emit)?;
            emit(key.bits(), body)?;

            self.resolved.insert(key);
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::codegen::{backend::Backend, msl};
    use crate::ir::{Kernel, Uniform};

    pub(crate) fn nested(gain: Uniform) -> Kernel {
        let x = Kernel::x();
        let y = Kernel::y();
        let leaf = Kernel::sum_over(64, |i| x.mul(i).add(&gain.kernel()));
        let parent = leaf
            .by_ref()
            .at(&y, &x)
            .add(&Kernel::sum_over(32, |i| x.mul(i).add(&gain.kernel())));
        parent
            .by_ref()
            .at(y.add(&Kernel::constant(1.)), x.add(&Kernel::constant(1.)))
            .add(&leaf.by_ref())
    }

    pub(crate) fn held(model: &SearchModel) -> SearchModel {
        let mut held = model.clone();
        held.boundary.invoke = crate::search::runtime::tiles::invocation::Weights::ZERO;
        held
    }

    #[test]
    fn nested_definitions_share_a_leaf() {
        let gain = Uniform::new(2.);
        let k = nested(gain);
        let shape = LatticeShape::new([16, 2]);
        let model = held(msl::metal_search_model());
        let (metal, _) = msl::Linked::new(&k, &msl::Metal::indices(), None)
            .unwrap()
            .compile_with_search(&k, shape, &model)
            .unwrap();
        let term = crate::codegen::schedule::Rows::independent(core::num::NonZeroU32::MIN, &model)
            .extract(&k, shape)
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
        for (text, signature) in [(&metal, "static uint kernel_"), (&wgsl, "fn kernel_")] {
            assert_eq!(text.matches(signature).count(), 2, "{text}");
            assert_eq!(text.matches("kernel_").count(), 5, "{text}");
        }
    }
}
