//! Inserting a term into an e-graph.
//!
//! One function, over a [`Term`] of either phase. It replaces two hand-rolled
//! arena→e-graph conversions (`EGraph::add_arena` and `runtime::arena_to_egraph`)
//! that disagreed about panicking, about which ops were representable, and
//! about whether unreachable nodes were inserted — see
//! docs/archive/plans/2026-09-04-ir-as-a-trait.md §2 — and then the generic
//! walk over an `Ir` trait that replaced those (one-term-two-phases U7).

use alloc::vec::Vec;

use crate::ir::fold::{Bound, FoldHeader};
use crate::ir::{ExprData, Lit, Node, SideTable, Term};

use super::decision::{SearchModel, Site, expansion};
use super::derivative;
use super::graph::EGraph;
use super::node::{EClassId, ENode};
use super::ops::Vocabulary;
use super::provenance::ENodeId;
use super::shift::{self, ShiftDirection};

/// Why a term could not be admitted to optimization.
///
/// Covers both insertion refusals (constructs the [`Vocabulary`] cannot hold)
/// and terms whose inserted class count already exceeds the saturation run's
/// class cap ([`Declined::OverCap`]). Callers that can fall back (such as the
/// macro tier's [`Optimize`](crate::ir::optimize::Optimize) pass) see
/// [`Rewritten::Declined`](crate::ir::optimize::Rewritten::Declined); the
/// mandatory runtime optimizer turns it into
/// [`OptimizationError::Admission`](crate::search::runtime::OptimizationError::Admission).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Declined {
    /// An op this [`Vocabulary`] may not hold.
    Op(crate::ir::OpKind),
    /// An op applied to a number of operands other than its arity.
    ///
    /// An arena's n-ary builder (`push_nary`) checks no arity, so a term can
    /// carry one; a node cannot, and building it would abort the build for a
    /// term the caller could have compiled unoptimized.
    Arity {
        /// The operation.
        op: crate::ir::OpKind,
        /// How many operands the term gave it.
        operands: usize,
    },
    /// A shift whose count is not a `Const` holding a
    /// [`ShiftCount`](crate::ir::ShiftCount).
    ///
    /// A count outside that range has a different answer on each target, and
    /// a count that is not a literal is not a parameter of the shift but an
    /// operand, which a shift node cannot hold. The term compiles
    /// unoptimized, and the emitter refuses it there: a literal that is not a
    /// `ShiftCount` as such, a count that is not a literal as "must be a
    /// Const".
    ShiftCount(ShiftDirection),
    /// A derivative whose axis is not a `Const` naming an
    /// [`Axis`](crate::ir::arena::Axis).
    ///
    /// The axis is a parameter of the derivative, not an operand, and a
    /// derivative node cannot hold one that is not a coordinate.
    DerivativeAxis,
    /// An unbound scalar slot, under a [`Vocabulary`] that may not hold one.
    ///
    /// Only [`Vocabulary::Runtime`] declines it: the term then compiles as
    /// written, and the JIT emitter panics on the slot. [`Vocabulary::Templates`]
    /// still holds one as [`ENode::Param`]: nothing has deleted it
    /// (the-language-is-kernel D2).
    Param(u8),
    /// A kernel named by content, which the graph was not told is a unit.
    ///
    /// The runtime tier holds a reference as an opaque leaf when its unit
    /// walk has admitted it (`EGraph::admit_unit`): the unit is optimized by
    /// itself and linked after extraction
    /// (docs/language/2026-09-25-the-language-is-kernel.md §4, O1). Anything
    /// else — the macro tier, a research tool, a reference no walk admitted —
    /// meets a name with no structure to rewrite and no variance to read,
    /// and declines it: inlining inside saturation is a rule that does not
    /// exist (docs/language/2026-09-09-composition-is-linking.md §3).
    Ref(crate::ir::KernelKey),
    /// A kernel named by content and read at a warp. A unit is a closed
    /// term read at its own coordinates, and an `Apply` is not one: nothing
    /// in the graph may hold it until a pass has chosen to expand it
    /// (`crate::ir::passes::expand_applies`), which the runtime tier does
    /// before it inserts.
    Apply(crate::ir::KernelKey),
    /// The inserted term already exceeds the saturation run's class cap, so
    /// no rewrite can fire.
    ///
    /// Letting saturation exit immediately on iteration zero would silently
    /// return the unrewritten term as if optimization had run. Split a large
    /// runtime program into named [`Kernel::by_ref`](crate::ir::Kernel::by_ref)
    /// units so each unit saturates within the cap.
    OverCap {
        /// E-classes the term inserted to.
        classes: usize,
        /// The minted-id cap the saturation run is held to.
        cap: usize,
    },
}

/// Insert the subgraph reachable from `term`'s node into `egraph`, returning
/// the e-class the root lands in. The term is read straight from its
/// [`Node`]s, so nothing is copied, and either phase's term goes in the same
/// way — an open arena's `term(id)` or a kernel's `term()`
/// (docs/compiler/2026-12-14-one-term-two-phases.md §2).
///
/// Memoized on the node (a [`SideTable`] over the term's graph, on top of the
/// e-graph's own hash-consing by node shape) so a DAG-shared term is walked
/// once per node, not once per reference. Iterative: term depth is unbounded
/// in principle (`Dwrt` chain-rule expansion, deep composition), so this must
/// not blow the Rust stack.
///
/// `Buffer` and `Uniform` leaves insert as themselves, carrying their
/// declarations, and under [`Vocabulary::Templates`] so does `Param`. Under
/// [`Vocabulary::Runtime`] a `Param` declines: the term then compiles as
/// written, and the JIT emitter panics on the slot. Which vocabulary may hold
/// which leaf is the job `Vocabulary` exists for. A `Ref` inserts as an
/// opaque [`ENode::Ref`] leaf under [`Vocabulary::Runtime`] when the graph has
/// admitted it as a unit (`EGraph::admit_unit`, which carries the variance its
/// body is not here to give), and declines otherwise.
///
/// **Reachable-only.** A term's graph may hold nodes no longer reached from
/// its root — an arena accumulates construction garbage — and inserting those
/// would spend `max_minted`, a budget dimension, on nodes the budget's own
/// `node_count` never counted.
///
/// # Errors
///
/// [`Declined`], naming the node that cannot be held.
///
/// # Panics
///
/// On a fold index that escaped its builder (a placeholder), and on a value
/// bound that is a mask literal.
pub fn insert(
    term: Term<'_>,
    egraph: &mut EGraph,
    vocab: Vocabulary,
) -> Result<EClassId, Declined> {
    insert_root(
        term,
        egraph,
        vocab,
        &mut term.node().dag().side_table(None),
        None,
    )
}

/// Exact source-to-e-graph correspondence captured at the [`insert_with_witness`]
/// boundary: the inserted root e-class plus the exact `(EClassId, ENodeId, ENode)`
/// entry for every reachable node in bottom-up post-order.
///
/// Preserves exact operation, typed literal, uniform, buffer, kernel, ordered
/// child, and DAG-sharing identities so downstream extractors can track the
/// programmer's original factorization across unions without heuristic
/// `(tag, arity)` recovery.
#[derive(Clone, Debug)]
#[cfg(feature = "native-api")]
pub struct InsertedWitness {
    /// Root e-class returned by insertion.
    pub root: EClassId,
    /// Exact `(class_id, node_tag, inserted_canonical_enode)` per reachable node.
    pub entries: Vec<(EClassId, ENodeId, ENode)>,
}

/// Insert `term` into `egraph` while recording the exact [`InsertedWitness`]
/// correspondence `(EClassId, ENodeId, ENode)` for every reachable source node.
///
/// Shares [`insert`]'s exact traversal and refusal logic.
#[cfg(feature = "native-api")]
pub fn insert_with_witness(
    term: Term<'_>,
    egraph: &mut EGraph,
    vocab: Vocabulary,
) -> Result<InsertedWitness, Declined> {
    let mut entries = Vec::new();
    let root = insert_root(
        term,
        egraph,
        vocab,
        &mut term.node().dag().side_table(None),
        Some(&mut entries),
    )?;
    Ok(InsertedWitness { root, entries })
}

struct ExpansionInput<'a> {
    term: Term<'a>,
    choices: &'a [(Node<'a, ExprData>, Node<'a, ExprData>)],
}

impl<'a> ExpansionInput<'a> {
    fn insert(
        self,
        graph: &mut EGraph,
        witness: Option<&mut Vec<(EClassId, ENodeId, ENode)>>,
    ) -> Result<EClassId, Declined> {
        let mut memo = self.term.node().dag().side_table(None);
        for &(leaf, body) in self.choices {
            let named = insert_root(
                self.term.at(leaf),
                graph,
                Vocabulary::Runtime,
                &mut memo,
                None,
            )?;
            let inline = insert_root(
                self.term.at(body),
                graph,
                Vocabulary::Runtime,
                &mut memo,
                None,
            )?;
            graph.union(named, inline);
            assert_eq!(
                graph.find(named),
                graph.find(inline),
                "call and implementation must share an e-class"
            );
        }
        let root = insert_root(self.term, graph, Vocabulary::Runtime, &mut memo, witness)?;
        Ok(graph.find(root))
    }
}

/// All exact alternatives and their caller share a DAG and its bindings.
/// Remember each insertion once. Union can change a saved representative,
/// so the graph canonicalizes children on add and the final root on return.
pub(crate) fn with_expansions<'a>(
    term: Term<'a>,
    choices: &[(Node<'a, ExprData>, Node<'a, ExprData>)],
    graph: &mut EGraph,
) -> Result<EClassId, Declined> {
    ExpansionInput { term, choices }.insert(graph, None)
}

/// Like [`with_expansions`], additionally recording the source-node
/// [`InsertedWitness`] during the exact same insertion traversal.
#[cfg(feature = "native-api")]
pub(crate) fn with_expansions_witness<'a>(
    term: Term<'a>,
    choices: &[(Node<'a, ExprData>, Node<'a, ExprData>)],
    graph: &mut EGraph,
) -> Result<InsertedWitness, Declined> {
    let mut entries = Vec::new();
    let root = ExpansionInput { term, choices }.insert(graph, Some(&mut entries))?;
    Ok(InsertedWitness { root, entries })
}

fn add_node_maybe_record(
    egraph: &mut EGraph,
    node: ENode,
    witness: &mut Option<&mut Vec<(EClassId, ENodeId, ENode)>>,
) -> EClassId {
    if let Some(entries) = witness.as_deref_mut() {
        let canon_node = egraph.canonical_node(node);
        let class = egraph.add(canon_node);
        let canon_class = egraph.find(class);
        let tag = egraph
            .tags(canon_class)
            .zip(egraph.nodes(canon_class))
            .find(|(_, n)| **n == canon_node)
            .map(|(t, _)| t)
            .expect("inserted e-node must exist in its canonical class");
        entries.push((canon_class, tag, canon_node));
        canon_class
    } else {
        egraph.add(node)
    }
}

/// Validate the runtime vocabulary even for a definition held opaque.
/// Admission is independent of whether a body is selected for expansion.
pub(crate) fn validate_runtime_body(term: Term<'_>) -> Result<(), Declined> {
    for n in term.node().descendants() {
        match *n {
            ExprData::Param(id) => return Err(Declined::Param(id)),
            ExprData::Placeholder(id) => panic!("escaped fold index {id}"),
            ExprData::Op(kind) => validate_op(n, kind, Vocabulary::Runtime)?,
            _ => {}
        }
    }
    Ok(())
}

fn validate_op(
    n: Node<'_, ExprData>,
    kind: crate::ir::OpKind,
    vocab: Vocabulary,
) -> Result<(), Declined> {
    if !vocab.admits(kind) {
        return Err(Declined::Op(kind));
    }
    if n.child_count() != kind.arity() {
        return Err(Declined::Arity {
            op: kind,
            operands: n.child_count(),
        });
    }
    if let Some(direction) = ShiftDirection::of(kind)
        && shift::spelled(n).is_none()
    {
        return Err(Declined::ShiftCount(direction));
    }
    if kind == crate::ir::OpKind::Dwrt && derivative::spelled(n).is_none() {
        return Err(Declined::DerivativeAxis);
    }
    Ok(())
}

/// Retain the class for each source node so physical alternatives attach to
/// the same DAG without re-inserting all of their overlapping subtrees.
pub(super) fn storage_classes(
    term: Term<'_>,
    graph: &mut EGraph,
) -> Result<(EClassId, SideTable<Option<EClassId>>), Declined> {
    let mut memo = term.node().dag().side_table(None);
    let root = insert_root(term, graph, Vocabulary::Runtime, &mut memo, None)?;
    Ok((root, memo))
}

fn insert_root(
    term: Term<'_>,
    egraph: &mut EGraph,
    vocab: Vocabulary,
    memo: &mut SideTable<Option<EClassId>>,
    mut witness: Option<&mut Vec<(EClassId, ENodeId, ENode)>>,
) -> Result<EClassId, Declined> {
    enum Task<'a> {
        /// Resolve children first, then build this node.
        Visit(Node<'a, ExprData>),
        /// Children are on the result stack; pop and build.
        Complete(Node<'a, ExprData>),
    }

    let root = term.node();
    let mut tasks: Vec<Task<'_>> = alloc::vec![Task::Visit(root)];
    let mut built: Vec<EClassId> = Vec::new();

    while let Some(task) = tasks.pop() {
        match task {
            Task::Visit(n) => {
                if let Some(class) = memo[n] {
                    built.push(class);
                    continue;
                }
                let class = match n.get() {
                    ExprData::Precision(_) => {
                        panic!("resolve precision before exact e-graph insertion")
                    }
                    ExprData::Var(i) => add_node_maybe_record(egraph, ENode::Var(*i), &mut witness),
                    ExprData::Placeholder(identity) => {
                        panic!("insert: fold index scope {identity} escaped without its binder")
                    }
                    ExprData::Const(v) => {
                        add_node_maybe_record(egraph, ENode::Const(*v), &mut witness)
                    }
                    ExprData::Param(i) => match vocab {
                        Vocabulary::Templates => {
                            add_node_maybe_record(egraph, ENode::Param(*i), &mut witness)
                        }
                        Vocabulary::Runtime => return Err(Declined::Param(*i)),
                    },
                    ExprData::Ref(referent) => {
                        let key = referent.key();
                        match (vocab, egraph.unit_variance(key)) {
                            (Vocabulary::Runtime, Some(_)) => {
                                add_node_maybe_record(egraph, ENode::Ref { key }, &mut witness)
                            }
                            _ => return Err(Declined::Ref(key)),
                        }
                    }
                    ExprData::Apply(referent) => return Err(Declined::Apply(referent.key())),
                    ExprData::Buffer(b) => {
                        let decl = term.env().buffers.get(usize::from(b.0)).unwrap_or_else(|| {
                            panic!("insert: Buffer({}) is not declared by its term", b.0)
                        });
                        add_node_maybe_record(egraph, ENode::Buffer(*decl), &mut witness)
                    }
                    ExprData::Uniform(u) => {
                        let decl = usize::try_from(u.0)
                            .ok()
                            .and_then(|slot| term.env().uniforms.get(slot))
                            .unwrap_or_else(|| {
                                panic!("insert: Uniform({}) is not declared by its term", u.0)
                            });
                        add_node_maybe_record(egraph, ENode::Uniform(*decl), &mut witness)
                    }
                    ExprData::Op(kind) => {
                        let kind = *kind;
                        // Check before descending so an unrepresentable op
                        // is reported at the node that carries it.
                        validate_op(n, kind, vocab)?;
                        tasks.push(Task::Complete(n));
                        // A shift's count is the shift's own parameter, not
                        // a term to visit: only its operand is.
                        if ShiftDirection::of(kind).is_some() {
                            let (operand, _) = shift::spelled(n).expect("validated shift");
                            tasks.push(Task::Visit(operand));
                            continue;
                        }
                        // A derivative's axis likewise.
                        if kind == crate::ir::OpKind::Dwrt {
                            let (operand, _) =
                                derivative::spelled(n).expect("validated derivative");
                            tasks.push(Task::Visit(operand));
                            continue;
                        }
                        // Reverse, so children pop in operand order.
                        let children: Vec<_> = n.children().collect();
                        tasks.extend(children.into_iter().rev().map(Task::Visit));
                        continue;
                    }
                    // No vocabulary check: a fold is not an op, so there is
                    // nothing for a vocabulary to admit or refuse. It enters
                    // as itself, under either.
                    ExprData::Fold(header) => {
                        let header = *header;
                        let (init, step, lo, hi) = fold_parts(n, header);
                        let (lo, hi) = Bound::discover(lo, hi, node_literal)
                            .unwrap_or_else(|refusal| panic!("{refusal}: {:?}", header.fold()));
                        tasks.push(Task::Complete(n));
                        // Reverse, so children pop in `[init, step, lo?, hi?]` order.
                        for child in [hi.value(), lo.value()].into_iter().flatten() {
                            tasks.push(Task::Visit(child));
                        }
                        tasks.push(Task::Visit(step));
                        tasks.push(Task::Visit(init));
                        continue;
                    }
                };
                memo[n] = Some(class);
                built.push(class);
            }
            Task::Complete(n) => {
                if let Some(class) = memo[n] {
                    built.push(class);
                    continue;
                }
                let class = match *n.get() {
                    ExprData::Op(kind) => match ShiftDirection::of(kind) {
                        Some(direction) => {
                            let (_, count) = shift::spelled(n)
                                .expect("the count was checked when the shift was visited");
                            let operand = built.pop().expect("the operand was visited first");
                            add_node_maybe_record(
                                egraph,
                                ENode::Shift {
                                    direction,
                                    count,
                                    operand,
                                },
                                &mut witness,
                            )
                        }
                        None if kind == crate::ir::OpKind::Dwrt => {
                            let (_, axis) = derivative::spelled(n)
                                .expect("the axis was checked when the derivative was visited");
                            let operand = built.pop().expect("the operand was visited first");
                            add_node_maybe_record(
                                egraph,
                                ENode::Derivative { axis, operand },
                                &mut witness,
                            )
                        }
                        None => {
                            let start = built.len() - n.child_count();
                            let node = ENode::apply(kind, &built[start..]);
                            built.truncate(start);
                            add_node_maybe_record(egraph, node, &mut witness)
                        }
                    },
                    ExprData::Fold(header) => {
                        let (_, _, lo, hi) = fold_parts(n, header);
                        let (lo, hi) = Bound::discover(lo, hi, node_literal)
                            .expect("a fold's bounds were discovered when it was visited");
                        let header = FoldHeader::new(header.fold(), lo.erased(), hi.erased());
                        let start = built.len() - header.arity();
                        let (lo, hi) = header.attach(built[start + 2..].iter().copied());
                        let node =
                            ENode::fold(header.fold(), [lo, hi], [built[start], built[start + 1]]);
                        built.truncate(start);
                        add_node_maybe_record(egraph, node, &mut witness)
                    }
                    _ => unreachable!("Complete is scheduled only for compound shapes"),
                };
                memo[n] = Some(class);
                built.push(class);
            }
        }
    }

    Ok(built.pop().expect("insert: root produced no e-class"))
}

type FoldParts<'a> = (
    Node<'a, ExprData>,
    Node<'a, ExprData>,
    Bound<Node<'a, ExprData>>,
    Bound<Node<'a, ExprData>>,
);

/// A fold node's body and its bounds, each a literal or the child that
/// computes it: the node's children after the body are the value bounds, in
/// the header's order.
fn fold_parts<'a>(n: Node<'a, ExprData>, header: FoldHeader) -> FoldParts<'a> {
    let mut children = n.children();
    let init = children.next().expect("a Fold node has init as child 0");
    let step = children.next().expect("a Fold node has step as child 1");
    let (lo, hi) = header.attach(children);
    (init, step, lo, hi)
}

/// The literal `n` is, if it is one: how a fold's value bound is read for
/// the count it may name (`Bound::discover`).
fn node_literal(n: Node<'_, ExprData>) -> Option<Lit> {
    match *n.get() {
        ExprData::Const(lit) => Some(lit),
        _ => None,
    }
}

/// The classes [`insert`] makes from `term`, without making them — the size
/// measure saturation budgets key on.
///
/// Shares [`insert`]'s reachability so a budget cannot be picked from one node
/// set while the graph is built from another. That is not the count of nodes
/// in the term: a shift's count is read, not visited, so its literal is
/// counted only if something else reaches it. A measure of the term itself
/// is a walk of the term.
#[must_use]
#[cfg(feature = "native-api")]
pub fn inserted_class_count(term: Term<'_>) -> usize {
    let mut seen = term.node().dag().side_table(false);
    let mut count = 0;
    visit(term.node(), &mut seen, |_| count += 1);
    count
}

// Report each newly visited node once, so declining an optional group
// can undo only its own marks. A shift count and literal fold bounds have
// the same treatment as in insertion, even across several roots.
fn visit<'a>(
    root: Node<'a, ExprData>,
    seen: &mut SideTable<bool>,
    mut record: impl FnMut(Node<'a, ExprData>),
) {
    let mut stack = alloc::vec![root];
    while let Some(n) = stack.pop() {
        if core::mem::replace(&mut seen[n], true) {
            continue;
        }
        record(n);
        match *n.get() {
            // A shift's count is read, not visited, as in `insert`.
            ExprData::Op(kind) if ShiftDirection::of(kind).is_some() => match shift::spelled(n) {
                Some((operand, _)) => stack.push(operand),
                None => stack.extend(n.children()),
            },
            // A derivative's axis likewise.
            ExprData::Op(crate::ir::OpKind::Dwrt) => match derivative::spelled(n) {
                Some((operand, _)) => stack.push(operand),
                None => stack.extend(n.children()),
            },
            ExprData::Op(_) => stack.extend(n.children()),
            // A value bound's class counts, as `insert` makes it; one read as
            // a literal makes none. A mask, which `insert` refuses, counts as
            // the class it would be: a measure, not a check.
            ExprData::Fold(header) => {
                let (init, step, lo, hi) = fold_parts(n, header);
                stack.push(init);
                stack.push(step);
                let (lo, hi) = Bound::discover(lo, hi, node_literal).unwrap_or((lo, hi));
                stack.extend(lo.value());
                stack.extend(hi.value());
            }
            _ => {}
        }
    }
}

/// Limit optional equalities to the caller's insertion budget. The mandatory
/// root always survives. An arm is relevant only once one end is reachable,
/// including a nested application exposed by an accepted expansion.
/// Default priority is smaller bodies first, ties in source order. The charge is marginal
/// in the common interned DAG. Congruence can reduce it further.
/// Return the reached nodes so extraction only projects admitted calls.
#[cfg(test)]
pub(crate) fn budget_expansions<'a>(
    term: Term<'a>,
    choices: &mut Vec<(Node<'a, ExprData>, Node<'a, ExprData>)>,
    model: &SearchModel,
    limit: impl FnOnce(usize) -> usize,
) -> SideTable<bool> {
    Expansions { term, choices }.rank(model, |_| false, limit)
}

pub(crate) struct Expansions<'a, 'm> {
    pub term: Term<'a>,
    pub choices: &'m mut Vec<(Node<'a, ExprData>, Node<'a, ExprData>)>,
}

impl<'a> Expansions<'a, '_> {
    pub(crate) fn rank(
        self,
        model: &SearchModel,
        deferred: impl Fn(Node<'a, ExprData>) -> bool,
        limit: impl FnOnce(usize) -> usize,
    ) -> SideTable<bool> {
        let Self { term, choices } = self;
        let dag = term.node().dag();
        let mut seen = dag.side_table(false);
        if choices.is_empty() {
            visit(term.node(), &mut seen, |_| {});
            return seen;
        }
        let mut waiting = dag.side_table(Vec::<usize>::new());
        let mut added = Vec::new();
        let mut rows = Vec::with_capacity(choices.len());
        let weights = model.exploration.expansion;
        for (i, &(leaf, body)) in choices.iter().enumerate() {
            waiting[leaf].push(i);
            waiting[body].push(i);
            let mut input = expansion::Inputs {
                deferred: u128::from(deferred(leaf)),
                ..Default::default()
            };
            visit(body, &mut seen, |n| {
                added.push(n);
                input.calls += u128::from(matches!(n.get(), ExprData::Ref(_) | ExprData::Apply(_)));
                input.folds += u128::from(matches!(n.get(), ExprData::Fold(_)));
                input.operands += n.child_count() as u128;
            });
            input.nodes = added.len() as u128;
            let site = Site::Expansion(i);
            let local = model.evaluator().local("explore", &|path| {
                crate::search::egraph::decision::focus::token(term.at(body), path)
            });
            rows.push((
                site,
                input.row(),
                local.row(site, expansion::COLUMNS, weights.row()),
            ));
            for n in added.drain(..) {
                seen[n] = false;
            }
        }
        let ranks = model.evaluator().schedule(expansion::COLUMNS, &rows);
        let mut ready = std::collections::BTreeSet::new();
        let mut offered = vec![false; choices.len()];
        let mut accepted = Vec::new();
        visit(term.node(), &mut seen, |n| added.push(n));
        let mut remaining = limit(added.len()).saturating_sub(added.len());
        loop {
            for n in added.drain(..) {
                for &i in &waiting[n] {
                    if !core::mem::replace(&mut offered[i], true) {
                        ready.insert((ranks[i], i));
                    }
                }
            }
            let Some((_, i)) = ready.pop_first() else {
                break;
            };
            let (leaf, body) = choices[i];
            visit(leaf, &mut seen, |n| added.push(n));
            visit(body, &mut seen, |n| added.push(n));
            if let Some(left) = remaining.checked_sub(added.len()) {
                remaining = left;
                accepted.push((leaf, body));
            } else {
                for n in added.drain(..) {
                    seen[n] = false;
                }
            }
        }
        *choices = accepted;
        seen
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::arena::{UniformDecl, UniformIdentity};
    use crate::ir::fold::{Binder, Monoid};
    use crate::ir::{Bound, ExprArena, ExprId, Kernel, KernelKey, KernelStore, OpKind, Variance};

    /// `Ref(named)·Y` over a fresh arena, the reference, and the key it names.
    fn named_times_y() -> (ExprArena, ExprId, ExprId, KernelKey) {
        let named = Kernel::x().mul(&Kernel::constant(5.5));
        let referent = KernelStore::intern(&named);
        let key = referent.key();
        let mut arena = ExprArena::new();
        let reference = arena.push_ref(referent);
        let y = arena.push_var(1);
        let root = arena.push_binary(OpKind::Mul, reference, y);
        (arena, root, reference, key)
    }

    #[test]
    fn admission_charges_only_new_classes_and_keeps_the_smallest_bodies() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let c = a.push_const(17.);
        let pair = a.push_binary(OpKind::Mul, x, y);
        let root = a.push_binary(OpKind::Add, pair, c);
        let shared = a.push_unary(OpKind::Sin, x);
        let cheap = a.push_unary(OpKind::Abs, shared);
        let sibling = a.push_unary(OpKind::Floor, shared);
        let costly = a.push_unary(OpKind::Sqrt, cheap);
        let mut choices = vec![
            (a.at(c), a.at(costly)),
            (a.at(x), a.at(cheap)),
            (a.at(y), a.at(sibling)),
        ];
        budget_expansions(
            a.term(root),
            &mut choices,
            SearchModel::production(),
            |base| {
                assert_eq!(base, inserted_class_count(a.term(root)));
                base + 3
            },
        );
        assert_eq!(choices.len(), 2);
        assert_eq!(a.id_of(choices[0].1), cheap);
        assert_eq!(a.id_of(choices[1].1), sibling);
    }

    #[test]
    fn a_declined_body_cannot_make_a_disconnected_child_reachable() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let child = a.push_unary(OpKind::Abs, y);
        let parent = a.push_unary(OpKind::Sin, child);
        let both = vec![(a.at(x), a.at(parent)), (a.at(y), a.at(child))];
        let mut choices = both.clone();
        budget_expansions(a.term(x), &mut choices, SearchModel::production(), |base| {
            base + 2
        });
        assert!(choices.is_empty());
        choices = both;
        budget_expansions(a.term(x), &mut choices, SearchModel::production(), |base| {
            base + 3
        });
        assert_eq!(choices.len(), 2);
    }

    /// **One walk, either phase.** `insert` reads a kernel's layout in place
    /// and the arena spliced from it the same way; a graph that took the first
    /// finds the second already there — the same class, no class added — and a
    /// term one declines the other declines the same way.
    #[test]
    fn a_kernel_and_its_spliced_arena_insert_as_one_class() {
        let n = crate::ir::Uniform::new(8.0);
        let shared = Kernel::x().mul(&Kernel::y());
        let kernels = [
            shared
                .add(&shared)
                .mul_add(&Kernel::constant(2.5), &Kernel::x()),
            Kernel::sum_over(4, |i| Kernel::x().mul(i)),
            Kernel::over_values(
                crate::ir::Monoid::SUM,
                &Kernel::constant(0.0),
                &n.kernel(),
                |i| Kernel::x().mul(i),
            ),
            Kernel::x().mul(&n.kernel()).sqrt(),
        ];
        for kernel in &kernels {
            let mut arena = ExprArena::new();
            let root = arena.splice_term(kernel.term());
            let mut eg = EGraph::new();
            let by_term = insert(kernel.term(), &mut eg, Vocabulary::Runtime).expect("term");
            let classes = eg.num_classes();
            let by_arena = insert(arena.term(root), &mut eg, Vocabulary::Runtime).expect("arena");
            assert_eq!(eg.find(by_term), eg.find(by_arena));
            assert_eq!(eg.num_classes(), classes, "the arena added nothing new");
        }

        let named = Kernel::x().mul(&Kernel::constant(5.5));
        let key = KernelStore::intern(&named);
        for declining in [named.by_ref().add(&Kernel::y()), Kernel::x().by_ref().dx()] {
            let mut arena = ExprArena::new();
            let root = arena.splice_term(declining.term());
            for vocab in [Vocabulary::Runtime, Vocabulary::Templates] {
                let by_arena = insert(arena.term(root), &mut EGraph::new(), vocab);
                let by_term = insert(declining.term(), &mut EGraph::new(), vocab);
                assert_eq!(by_term, by_arena);
                assert!(by_term.is_err(), "{key:?} was never admitted");
            }
        }
    }

    /// A unit the graph admitted inserts as one opaque leaf, its key and
    /// nothing else, and varies as it was admitted — so the product over it
    /// varies with X as well as Y, which nothing could have learned from the
    /// name.
    #[test]
    fn an_admitted_unit_is_a_leaf_varying_as_it_was_admitted() {
        let (arena, root, reference, key) = named_times_y();
        let mut eg = EGraph::new();
        eg.admit_unit(key, Variance::X);
        let product = insert(arena.term(root), &mut eg, Vocabulary::Runtime).expect("admitted");
        let leaf = insert(arena.term(reference), &mut eg, Vocabulary::Runtime).expect("admitted");
        assert!(
            eg.nodes(leaf)
                .any(|n| matches!(n, ENode::Ref { key: k } if *k == key)),
            "the leaf names the unit"
        );
        assert_eq!(eg.variance(leaf), Variance::X);
        assert_eq!(eg.variance(product), Variance::X.union(Variance::Y));
    }

    /// A `Ref` is only a key, so a graph that was never told what the key
    /// varies as has nothing to give it: adding one is refused rather than
    /// answered with a guess.
    #[test]
    #[should_panic(expected = "which no unit walk admitted")]
    fn a_ref_to_an_unadmitted_unit_is_refused() {
        let (_, _, _, key) = named_times_y();
        EGraph::new().add(ENode::Ref { key });
    }

    /// Admission is the runtime tier's: under the macro tier's vocabulary a
    /// reference still declines, admitted or not, as it does in a graph no
    /// one told about it.
    #[test]
    fn only_the_runtime_vocabulary_holds_a_unit() {
        let (arena, root, _, key) = named_times_y();
        let mut admitted = EGraph::new();
        admitted.admit_unit(key, Variance::X);
        assert_eq!(
            insert(arena.term(root), &mut admitted, Vocabulary::Templates),
            Err(Declined::Ref(key))
        );
        let mut untold = EGraph::new();
        assert_eq!(
            insert(arena.term(root), &mut untold, Vocabulary::Runtime),
            Err(Declined::Ref(key))
        );
    }

    /// `push_nary` takes any op and any count. A term that gives an op the
    /// wrong number of operands is declined, naming both, and leaves the
    /// graph untouched, where building the node would abort.
    #[test]
    fn an_op_with_the_wrong_operand_count_is_declined_not_built() {
        for (op, operands) in [
            (OpKind::Add, 1),
            (OpKind::Add, 3),
            (OpKind::Neg, 2),
            (OpKind::MulAdd, 4),
        ] {
            let mut arena = ExprArena::new();
            let x = arena.push_var(0);
            let root = arena.push_nary(op, &alloc::vec![x; operands]);
            let mut eg = EGraph::new();
            assert_eq!(
                insert(arena.term(root), &mut eg, Vocabulary::Runtime),
                Err(Declined::Arity { op, operands }),
            );
            assert_eq!(eg.num_classes(), 0, "{op:?}: nothing was built");
        }
    }

    /// `Shl(x, 3)` over the arena's literal count inserts as one shift node
    /// over `x`'s class, and no class is made for the count: two classes,
    /// not three. A literal that is also an ordinary operand elsewhere is
    /// made there, once, and the shift's count does not mention it.
    #[test]
    fn a_shift_inserts_its_count_as_a_parameter_not_a_class() {
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let w = arena.push_unary(OpKind::Bits, x);
        let three = arena.push_const(3.0);
        let shifted = arena.push_binary(OpKind::Shl, w, three);
        let mut eg = EGraph::new();
        let class =
            insert(arena.term(shifted), &mut eg, Vocabulary::Runtime).expect("a valid shift");
        assert_eq!(eg.num_classes(), 3);
        assert_eq!(inserted_class_count(arena.term(shifted)), 3);
        assert!(matches!(
            eg.nodes(class).collect::<Vec<_>>().as_slice(),
            [ENode::Shift {
                direction: ShiftDirection::Left,
                count,
                ..
            }] if count.bits() == 3
        ));

        let scaled = arena.push_binary(OpKind::Mul, x, three);
        let shifted_f = arena.push_unary(OpKind::Float, shifted);
        let both = arena.push_binary(OpKind::Add, shifted_f, scaled);
        let mut eg = EGraph::new();
        insert(arena.term(both), &mut eg, Vocabulary::Runtime).expect("valid");
        assert_eq!(
            eg.num_classes(),
            7,
            "x, bits(x), the shift, float(shift), the literal (made by the Mul), the Mul, the Add"
        );
        assert_eq!(inserted_class_count(arena.term(both)), 7);
    }

    /// A derivative's axis is a parameter of its node: `Dwrt(e, Const(1))`
    /// is one node over `e`'s class, and no class is made for the axis. A
    /// literal `1.0` that is an ordinary operand elsewhere is made there,
    /// once, and the derivative does not mention it.
    #[test]
    fn a_derivative_inserts_its_axis_as_a_parameter_not_a_class() {
        use crate::ir::arena::Axis;
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let one = arena.push_const(1.0);
        let slope = arena.push_binary(OpKind::Dwrt, x, one);
        let mut eg = EGraph::new();
        let class =
            insert(arena.term(slope), &mut eg, Vocabulary::Runtime).expect("a valid derivative");
        assert_eq!(eg.num_classes(), 2);
        assert_eq!(inserted_class_count(arena.term(slope)), 2);
        assert!(matches!(
            eg.nodes(class).collect::<Vec<_>>().as_slice(),
            [ENode::Derivative { axis: Axis::Y, .. }]
        ));

        let scaled = arena.push_binary(OpKind::Mul, x, one);
        let both = arena.push_binary(OpKind::Add, slope, scaled);
        let mut eg = EGraph::new();
        insert(arena.term(both), &mut eg, Vocabulary::Runtime).expect("valid");
        assert_eq!(
            eg.num_classes(),
            5,
            "x, the derivative, the literal (made by the Mul), the Mul, the Add"
        );
        assert_eq!(inserted_class_count(arena.term(both)), 5);
    }

    /// Two derivatives of one operand along one axis are one node; along two
    /// axes, two. `-0.0` names the axis `0.0` names.
    #[test]
    fn a_derivative_is_hash_consed_on_its_axis() {
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let (zero, neg_zero, one) = (
            arena.push_const(0.0),
            arena.push_const(-0.0),
            arena.push_const(1.0),
        );
        let along_x = arena.push_binary(OpKind::Dwrt, x, zero);
        let again = arena.push_binary(OpKind::Dwrt, x, neg_zero);
        let along_y = arena.push_binary(OpKind::Dwrt, x, one);
        let same = arena.push_binary(OpKind::Add, along_x, again);
        let root = arena.push_binary(OpKind::Add, same, along_y);
        let mut eg = EGraph::new();
        insert(arena.term(root), &mut eg, Vocabulary::Runtime).expect("valid");
        assert_eq!(eg.num_classes(), 5, "x, two derivatives, two sums");
    }

    /// An axis that is not a literal naming a coordinate is declined, under
    /// either vocabulary: a derivative node cannot hold it.
    #[test]
    fn a_derivative_whose_axis_is_not_a_coordinate_is_declined() {
        for vocabulary in [Vocabulary::Templates, Vocabulary::Runtime] {
            let mut arena = ExprArena::new();
            let x = arena.push_var(0);
            let two = arena.push_const(2.0);
            let not_an_axis = arena.push_binary(OpKind::Dwrt, x, two);
            let moving = arena.push_binary(OpKind::Dwrt, x, x);
            for root in [not_an_axis, moving] {
                assert!(matches!(
                    insert(arena.term(root), &mut EGraph::new(), vocabulary),
                    Err(Declined::DerivativeAxis)
                ));
            }
        }
    }

    /// Two shifts of one operand by one count are one node; by two counts,
    /// two.
    #[test]
    fn a_shift_is_hash_consed_on_its_count() {
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let w = arena.push_unary(OpKind::Bits, x);
        let (two, three) = (arena.push_const(2.0), arena.push_const(3.0));
        let a = arena.push_binary(OpKind::Shr, w, two);
        let b = arena.push_binary(OpKind::Shr, w, three);
        let root = arena.push_binary(OpKind::IAdd, a, b);
        let mut eg = EGraph::new();
        insert(arena.term(root), &mut eg, Vocabulary::Runtime).expect("valid");
        assert_eq!(eg.num_classes(), 5, "x, bits(x), two shifts, the sum");
    }

    /// `-0.0` is the integer 0, so a shift by it is a shift by the count 0:
    /// the same node as a shift by `+0.0`, not a declined one.
    #[test]
    fn a_shift_by_negative_zero_is_a_shift_by_the_count_zero() {
        for op in [OpKind::Shl, OpKind::Shr, OpKind::Sar] {
            let mut arena = ExprArena::new();
            let x = arena.push_var(0);
            let w = arena.push_unary(OpKind::Bits, x);
            let (negative, positive) = (arena.push_const(-0.0), arena.push_const(0.0));
            let by_negative = arena.push_binary(op, w, negative);
            let by_positive = arena.push_binary(op, w, positive);
            let mut eg = EGraph::new();
            let class = insert(arena.term(by_negative), &mut eg, Vocabulary::Runtime)
                .expect("-0.0 is a count");
            assert_eq!(
                eg.num_classes(),
                3,
                "x, bits(x), and the shift, no class for the count"
            );
            assert!(matches!(
                eg.nodes(class).collect::<Vec<_>>().as_slice(),
                [ENode::Shift { count, .. }] if count.bits() == 0
            ));
            let same = insert(arena.term(by_positive), &mut eg, Vocabulary::Runtime)
                .expect("+0.0 is a count");
            assert_eq!(same, class, "{op:?}: one node, whichever zero spelled it");
            assert_eq!(eg.num_classes(), 3);
        }
    }

    /// A count that is not a `Const` holding a `ShiftCount` is
    /// declined, naming the direction, before anything is built: a graph cannot
    /// hold what the emitter would refuse, and the term compiles unoptimized.
    #[test]
    fn a_shift_by_anything_but_a_valid_literal_is_declined() {
        for op in [OpKind::Shl, OpKind::Shr, OpKind::Sar] {
            let direction = ShiftDirection::of(op).expect("a shift");
            for count in [-1.0, 0.5, 32.0, 33.0, 256.0, f32::NAN, f32::INFINITY] {
                let mut arena = ExprArena::new();
                let x = arena.push_var(0);
                let w = arena.push_unary(OpKind::Bits, x);
                let count_node = arena.push_const(count);
                let root = arena.push_binary(op, w, count_node);
                let mut eg = EGraph::new();
                assert_eq!(
                    insert(arena.term(root), &mut eg, Vocabulary::Runtime),
                    Err(Declined::ShiftCount(direction)),
                    "{op:?} by {count}"
                );
                assert_eq!(eg.num_classes(), 0, "nothing was built");
            }

            // A count that is arithmetic, or a leaf that is not a literal, is
            // an operand and not a parameter.
            for count_node in [
                {
                    let mut arena = ExprArena::new();
                    let x = arena.push_var(0);
                    let w = arena.push_unary(OpKind::Bits, x);
                    let (a, b) = (arena.push_const(1.0), arena.push_const(2.0));
                    let sum = arena.push_binary(OpKind::Add, a, b);
                    (arena, w, sum)
                },
                {
                    let mut arena = ExprArena::new();
                    let x = arena.push_var(0);
                    let w = arena.push_unary(OpKind::Bits, x);
                    let y = arena.push_var(1);
                    (arena, w, y)
                },
            ] {
                let (mut arena, x, count) = count_node;
                let root = arena.push_binary(op, x, count);
                let mut eg = EGraph::new();
                assert_eq!(
                    insert(arena.term(root), &mut eg, Vocabulary::Runtime),
                    Err(Declined::ShiftCount(direction)),
                );
                assert_eq!(eg.num_classes(), 0, "nothing was built");
            }
        }
    }

    /// A `Tuple` has no fixed arity, so no vocabulary holds one: it is
    /// declined as an op before its operand count is asked about.
    #[test]
    fn a_tuple_is_declined_by_every_vocabulary() {
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let root = arena.push_nary(OpKind::Tuple, &[x, x]);
        for vocabulary in [Vocabulary::Templates, Vocabulary::Runtime] {
            assert_eq!(
                insert(arena.term(root), &mut EGraph::new(), vocabulary),
                Err(Declined::Op(OpKind::Tuple)),
            );
        }
    }

    /// A unit is optimized out of its context, which is sound only for a
    /// closed term: one reading a binder is refused at the door.
    #[test]
    #[should_panic(expected = "a unit must be")]
    fn an_open_unit_is_refused() {
        let key = KernelStore::intern(&Kernel::y().add(&Kernel::constant(0.75))).key();
        EGraph::new().admit_unit(key, Variance::Y.union(Variance::BINDERS));
    }

    /// A fold over X, `lo` a uniform and `hi` the literal 4: the arena and
    /// the fold's root.
    fn over_a_uniform() -> (ExprArena, ExprId) {
        let mut arena = ExprArena::new();
        let slot = arena.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(3.0),
        });
        let lo = arena.push_uniform(slot);
        let body = arena.push_var(0);
        let root = arena.push_monoid_fold(
            (Monoid::SUM, Binder::from_slot(0).expect("a binder")),
            [Bound::Value(lo), Bound::Lit(4)],
            body,
        );
        (arena, root)
    }

    /// The fold `class` holds, and the class of its step.
    fn the_fold(eg: &EGraph, class: EClassId) -> (ENode, EClassId) {
        let node = eg
            .nodes(class)
            .find(|node| node.as_fold().is_some())
            .expect("the class holds a fold");
        let (_, _, _, _, step) = node.as_fold().expect("a fold");
        (*node, step)
    }

    /// A value bound that is not a literal stays a child, and its class
    /// counts.
    #[test]
    fn a_value_bound_is_a_child_of_the_fold() {
        let (arena, root) = over_a_uniform();
        let mut eg = EGraph::new();
        let class = insert(arena.term(root), &mut eg, Vocabulary::Runtime).expect("a fold inserts");
        let (node, step) = the_fold(&eg, class);
        let (_, lo, hi, _, _) = node.as_fold().expect("a fold");
        assert!(matches!(lo, Bound::Value(_)), "a uniform is no literal");
        assert_eq!(hi, Bound::Lit(4));
        assert_eq!(node.children_slice().len(), 3);
        assert_ne!(node.children_slice()[2], step);
        assert_eq!(inserted_class_count(arena.term(root)), eg.num_classes());
    }

    /// A key names one referent, so it has one variance: admitting it again
    /// as the same is idempotent, and as another is refused rather than left
    /// to give the graph two `Ref` nodes that disagree about one unit.
    #[test]
    fn a_unit_is_admitted_with_one_variance() {
        let key = KernelStore::intern(&Kernel::x().add(&Kernel::constant(0.75))).key();
        let mut eg = EGraph::new();
        eg.admit_unit(key, Variance::X);
        eg.admit_unit(key, Variance::X);
        assert_eq!(eg.unit_variance(key), Some(Variance::X));
    }

    #[test]
    #[should_panic(expected = "is admitted again as")]
    fn a_unit_admitted_with_two_variances_is_refused() {
        let key = KernelStore::intern(&Kernel::x().add(&Kernel::constant(0.75))).key();
        let mut eg = EGraph::new();
        eg.admit_unit(key, Variance::X);
        eg.admit_unit(key, Variance::Y);
    }
}
