//! Row extraction, layout pricing, and scheduling of the winning entry and its callees.
use super::{CompileError, Native, Pass, Ready, schedule_for_batches};
use crate::ir::{ExprArena, ExprData, ExprId, LatticeShape, Term};
use crate::search::runtime::ProductFold;
use crate::search::{
    egraph::decision::SearchModel,
    runtime::{ColumnProgram, RowSearch, RowTarget},
};

#[derive(Clone, Copy)]
pub(crate) struct Rows<'m> {
    pub target: RowTarget,
    pub model: &'m SearchModel,
    pub projections: Option<Native>,
}
// A precision quote already ran the front end. Emit exactly that schedule
// if it wins, with its original prices and caller ABI.
pub(crate) struct Prepared<'m> {
    pub schedule: Ready,
    pub model: std::borrow::Cow<'m, crate::search::egraph::decision::SearchModel>,
    pub tables: usize,
    /// Batch callee definitions in topological order (callees before callers).
    pub definitions: Vec<(u64, Ready, std::borrow::Cow<'m, SearchModel>)>,
}

pub(crate) struct Choice<'m> {
    pub program: ColumnProgram,
    pub prepared: Option<Prepared<'m>>,
    pub key: Option<crate::search::representation::JointKey>,
}

/// A product certificate belongs to the exact term selected by row search.
pub(crate) struct RowBody<'a> {
    pub term: Term<'a>,
    pub product: Option<ProductFold>,
}

impl<'a> From<Term<'a>> for RowBody<'a> {
    fn from(term: Term<'a>) -> Self {
        Self {
            term,
            product: None,
        }
    }
}

struct Narrow<'m> {
    prepared: std::rc::Rc<Prepared<'m>>,
    index: usize,
    plan: crate::codegen::program::half::Plan,
}

impl<'m> Narrow<'m> {
    fn finish(self) -> Prepared<'m> {
        let mut ready =
            std::rc::Rc::into_inner(self.prepared).expect("only the winning schedule survives");
        ready.schedule.0.folds[self.index].analysis.narrow = Some(Box::new(self.plan));
        ready
    }
}

impl<'m> Rows<'m> {
    /// Independent samples have no cross-batch calls or packed projections.
    pub(crate) fn independent(lanes: core::num::NonZeroU32, model: &'m SearchModel) -> Self {
        Self {
            target: RowTarget {
                lanes,
                product: false,
                calls: None,
            },
            model,
            projections: None,
        }
    }

    pub(crate) fn extract(
        self,
        kernel: &crate::ir::Kernel,
        shape: LatticeShape,
    ) -> Result<std::sync::Arc<(ExprArena, ExprId)>, CompileError> {
        let mut search = RowSearch::for_kernel(kernel, shape).with_search(self.model);
        let choice = self.select(
            &mut search,
            None,
            (&kernel.link_signature().expanded).into(),
        )?;
        assert!(
            choice.key.is_none() && choice.prepared.is_none() && choice.program.product.is_none(),
            "an independent entry cannot discard a selected row layout"
        );
        Ok(choice.program.term)
    }

    pub(crate) fn select(
        self,
        search: &mut RowSearch<'_>,
        origin: Option<[f32; 2]>,
        link: crate::codegen::backend::Slots<'_>,
    ) -> Result<Choice<'m>, CompileError> {
        let shape = search.shape();
        let selection = search.select_rows(self.target, |candidate, _| {
            self.layouts(candidate, shape, link)
        })?;
        let key = origin
            .filter(|_| link.uniforms.is_empty() && link.buffers.is_empty())
            .and_then(|origin| selection.joint_key(origin, self.model));
        let (program, narrow) = selection.into_parts();
        let prepared = narrow.map(Narrow::finish);
        Ok(Choice {
            program,
            prepared,
            key,
        })
    }
    fn layouts(
        self,
        candidate: &crate::search::runtime::ColumnProgram,
        shape: LatticeShape,
        link: crate::codegen::backend::Slots<'_>,
    ) -> Result<Vec<crate::search::runtime::LaneLayout<Narrow<'m>>>, CompileError> {
        use crate::codegen::program::half;
        use crate::search::runtime::LaneLayout;
        use std::sync::LazyLock;
        // NEON is the only target with this projection dictionary.
        static ROUTES: LazyLock<Vec<half::route::Route>> =
            LazyLock::new(|| half::route::compile(half::projections::dictionary()));
        let root = candidate.term.0.at(candidate.term.1);
        let Some(native) = self.projections else {
            return Ok(Vec::new());
        };
        if candidate.product.is_some()
            || root.names_a_kernel()
            || !root
                .descendants()
                .any(|n| n.kind() == crate::ir::OpKind::TruncToInt)
        {
            return Ok(Vec::new());
        }
        let term = crate::codegen::backend::linked(&candidate.term, link);
        let prepared = std::rc::Rc::new(self.prepare(native, term.0.term(term.1).into(), shape)?);
        let layouts = half::layouts(&prepared.schedule, shape, &ROUTES);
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

    pub(crate) fn prepare(
        self,
        native: Native,
        body: RowBody<'_>,
        shape: LatticeShape,
    ) -> Result<Prepared<'m>, CompileError> {
        let RowBody { term, product } = body;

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
        let lanes = self.target.lanes.get();
        let mut definitions = Vec::new();
        let linked = term.node().names_a_kernel() && self.target.calls.is_some();
        let model = self
            .model
            .focused(if linked { "caller" } else { "emit" }, term);
        let entry = schedule_for_batches(shape, lanes, native, model.as_ref());
        let schedule = if linked {
            assert!(product.is_none(), "a retained call cannot carry a product");
            let mut collector = DefinitionCollector {
                rows: self,
                buffers: &term.env().buffers,
                uniforms: &term.env().uniforms,
                lanes,
                native,
                seen: alloc::collections::BTreeSet::new(),
                visiting: alloc::collections::BTreeSet::new(),
                definitions,
            };
            collector.collect(term)?;
            definitions = collector.definitions;
            assert!(!definitions.is_empty(), "missing batch definitions");
            entry.caller().run(term)?
        } else {
            entry.product(product).run(term)?
        };
        Ok(Prepared {
            schedule,
            model,
            tables: term.env().buffers.len(),
            definitions,
        })
    }
}

struct DefinitionCollector<'a, 'm> {
    rows: Rows<'m>,
    buffers: &'a [crate::ir::arena::BufferDecl],
    uniforms: &'a [crate::ir::arena::UniformDecl],
    lanes: u32,
    native: Native,
    seen: alloc::collections::BTreeSet<u64>,
    visiting: alloc::collections::BTreeSet<u64>,
    definitions: Vec<(u64, Ready, std::borrow::Cow<'m, SearchModel>)>,
}

impl DefinitionCollector<'_, '_> {
    fn collect(&mut self, caller: Term<'_>) -> Result<(), CompileError> {
        for node in caller.node().descendants() {
            let (ExprData::Ref(name) | ExprData::Apply(name)) = node.get() else {
                continue;
            };
            let key = name.key().bits();
            if self.seen.contains(&key) {
                continue;
            }
            assert!(
                self.visiting.insert(key),
                "cyclic kernel reference {key:#x} in nested native calls"
            );
            let mut arena = ExprArena::new();
            let root = arena.splice_term(name.kernel().term());
            let (body, root) = arena.relink(root, self.buffers, self.uniforms);
            if body.at(root).names_a_kernel() {
                self.collect(body.term(root))?;
            }
            let local = self.rows.model.focused("definition", body.term(root));
            let callee = schedule_for_batches(
                LatticeShape::new([self.lanes, 1]),
                self.lanes,
                self.native,
                local.as_ref(),
            )
            .definition()
            .run(body.term(root))?;
            self.visiting.remove(&key);
            self.seen.insert(key);
            self.definitions.push((key, callee, local));
        }
        Ok(())
    }
}
