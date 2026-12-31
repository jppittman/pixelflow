//! Compile the occurrence projection once. The shape of the declaration
//! determines the join. Guards and admissible symmetries constrain that join.
//! No old matcher is called to preselect an operand or validate a result.
use super::*;
use crate::search::egraph::decision::binding::{Inputs, Member, Order};
use std::sync::LazyLock;

mod products;
#[cfg(feature = "provenance-journal")]
mod pullback;
type Choice = (Inputs, RewriteAction);

/// An evaluation borrows one snapshot. Its binding order and journal
/// are valid only until the runner commits the next mutation.
#[derive(Clone, Copy)]
struct Evaluation<'a> {
    schema: &'a Schema,
    graph: &'a EGraph,
    order: Order<'a>,
}

struct Compiled {
    declaration: Box<dyn Rewrite>,
    program: Option<(Schema, Join)>,
}

impl Compiled {
    fn new(declaration: Box<dyn Rewrite>) -> Self {
        let program = Schema::derive(declaration.as_ref()).and_then(|schema| {
            schema.rhs.as_ref()?;
            let join = Join::lower(&schema.lhs, declaration.name());
            Some((schema, join))
        });
        if program.is_none() {
            assert!(
                matches!(
                    declaration.name(),
                    "power-recurrence"
                        | "constant-fold"
                        | "differentiate"
                        | "halve-fold"
                        | "peel-fold"
                        | "empty-fold"
                        | "factor-fold"
                        | "known-bound"
                        | "unique-fiber"
                        | "prune-proven-compare"
                        | "prune-constant-if"
                        | "factor-decomposition"
                        // A guard on a constant's value (`c >= 0`), which a
                        // declaration cannot state.
                        | "abs-bound-fusion"
                ),
                "missing paired declaration for {}",
                declaration.instance_name()
            );
        }
        Self {
            declaration,
            program,
        }
    }
}

struct Dispatch {
    compiled: Arc<Compiled>,
    #[cfg(feature = "native-api")]
    audit: Option<Arc<Counters>>,
}

impl Rewrite for Dispatch {
    #[cfg(feature = "provenance-journal")]
    fn uses_registered_matrix(&self) -> bool {
        self.compiled.program.is_some()
    }

    fn name(&self) -> &str {
        self.compiled.declaration.name()
    }
    fn instance_name(&self) -> &str {
        self.compiled.declaration.instance_name()
    }
    fn declaration(&self) -> Option<&crate::search::egraph::template::TemplateRewrite> {
        self.compiled.declaration.declaration()
    }
    fn specialization(&self) -> Option<OpKind> {
        self.compiled.declaration.specialization()
    }
    fn root_shapes(&self) -> RootShapes {
        self.compiled.declaration.root_shapes()
    }
    fn lhs_template(&self, a: &mut ExprArena) -> Option<ExprId> {
        self.compiled.declaration.lhs_template(a)
    }
    fn rhs_template(&self, a: &mut ExprArena) -> Option<ExprId> {
        self.compiled.declaration.rhs_template(a)
    }
    fn apply(&self, g: &EGraph, class: EClassId, node: &ENode) -> Option<RewriteAction> {
        self.scheduled(g, Member { class, node }, Order::FIRST)
    }
    fn scheduled(&self, g: &EGraph, member: Member<'_>, order: Order<'_>) -> Option<RewriteAction> {
        let Some((schema, join)) = &self.compiled.program else {
            let action = self.compiled.declaration.scheduled(g, member, order)?;
            #[cfg(feature = "native-api")]
            if let Some(a) = &self.audit {
                a.unpaired.fetch_add(1, Ordering::Relaxed);
            }
            return Some(action);
        };
        let evaluation = Evaluation {
            schema,
            graph: g,
            order,
        };
        let choice = join.evaluate(evaluation, member.node)?;
        #[cfg(feature = "native-api")]
        if let Some(a) = &self.audit {
            let row = choice.0;
            let counter = if row.swap_root | row.swap_left | row.swap_right | row.swap_both != 0 {
                &a.transposed
            } else {
                &a.ordered
            };
            counter.fetch_add(1, Ordering::Relaxed);
        }
        Some(choice.1)
    }
}

struct Programs {
    math_count: usize,
    rules: Vec<Arc<Compiled>>,
    /// The fusions only the runtime tier offers.
    runtime_fusions: Vec<Arc<Compiled>>,
}

static PROGRAMS: LazyLock<Programs> = LazyLock::new(|| {
    let compile = |rules: Vec<Box<dyn Rewrite>>| {
        rules
            .into_iter()
            .map(|r| Arc::new(Compiled::new(r)))
            .collect()
    };
    let (math_count, rules) = crate::search::math::declarations();
    Programs {
        math_count,
        rules: compile(rules),
        runtime_fusions: compile(crate::search::math::fusion::absolute_fusion_rules()),
    }
});

impl RuleSet {
    pub(crate) fn compiled_math() -> Vec<Box<dyn Rewrite>> {
        Self::dispatch(&PROGRAMS.rules[..PROGRAMS.math_count])
    }

    pub(crate) fn compiled_rules() -> Vec<Box<dyn Rewrite>> {
        Self::dispatch(&PROGRAMS.rules)
    }

    pub(crate) fn compiled_runtime_fusions() -> Vec<Box<dyn Rewrite>> {
        Self::dispatch(&PROGRAMS.runtime_fusions)
    }

    fn dispatch(rules: &[Arc<Compiled>]) -> Vec<Box<dyn Rewrite>> {
        rules
            .iter()
            .map(|r| {
                Box::new(Dispatch {
                    compiled: Arc::clone(r),
                    #[cfg(feature = "native-api")]
                    audit: None,
                }) as Box<dyn Rewrite>
            })
            .collect()
    }
    #[cfg(test)]
    pub(crate) fn reference_runtime() -> Self {
        let (_, mut rules) = crate::search::math::declarations();
        rules.extend(crate::search::math::fusion::absolute_fusion_rules());
        rules.extend(crate::search::egraph::fold_rules::fold_rules());
        Self::new(rules)
    }

    #[cfg(feature = "native-api")]
    /// Attach routing counters to the same programs used in normal compilation.
    /// No second match, preview or reference comparison takes place.
    pub fn checked_runtime_matrices() -> (Self, MatrixAudit) {
        let mut rows = Vec::new();
        let mut rules = Vec::new();
        let folds = crate::search::egraph::fold_rules::fold_rules()
            .into_iter()
            .map(|r| Arc::new(Compiled::new(r)));
        let programs = PROGRAMS.rules.iter().chain(&PROGRAMS.runtime_fusions);
        for compiled in programs.cloned().chain(folds) {
            let c = Arc::new(Counters::default());
            let rule =
                crate::search::egraph::native::rules::rule_label(compiled.declaration.as_ref());
            rows.push((rule, compiled.program.is_some(), Arc::clone(&c)));
            rules.push(Box::new(Dispatch {
                compiled,
                audit: Some(c),
            }) as Box<dyn Rewrite>);
        }
        let result = Self::new(rules);
        assert_eq!(
            result.ids(),
            Self::runtime().ids(),
            "matrix instrumentation changed rule identity"
        );
        (result, MatrixAudit(rows))
    }
}

#[derive(Clone, Copy)]
struct Gate {
    op: OpKind,
    arity: usize,
}
impl Gate {
    fn read(side: &Side, i: usize) -> Self {
        let Column::Gate(op, ports) = &side.cols[i] else {
            panic!("expected a declared gate")
        };
        Self {
            op: *op,
            arity: ports.len(),
        }
    }
    fn members(self, g: &EGraph, c: EClassId) -> impl Iterator<Item = (u128, &[EClassId])> {
        g.may_hold(c, self.op)
            .then(|| g.nodes(c))
            .into_iter()
            .flatten()
            .enumerate()
            .filter_map(move |(i, n)| {
                if n.op() != Some(self.op) {
                    return None;
                }
                let ids = n.children_slice();
                (ids.len() == self.arity).then_some((i as u128, ids))
            })
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Symmetry {
    Ordered,
    Root,
    Cancel,
    Ports,
    Half,
    ReciprocalRoot,
    Distinct,
}
enum Walk {
    Direct,
    Nested(usize, Gate),
    Pair([Gate; 2]),
    Products(products::Pattern),
}
struct Join {
    root: Gate,
    walk: Walk,
    symmetry: Symmetry,
    literal: Option<(usize, Lit)>,
}
fn ordered() -> Inputs {
    Inputs {
        ordered: 1,
        ..Inputs::default()
    }
}

impl Join {
    fn lower(side: &Side, name: &str) -> Self {
        let root = Gate::read(side, side.root());
        let Column::Gate(_, ports) = &side.cols[side.root()] else {
            unreachable!()
        };
        let symmetry = match name {
            "commutative" => Symmetry::Distinct,
            "identity"
            | "inverse-annihilation"
            | "annihilator"
            | "halving"
            | "fma-fusion"
            | "pythagorean" => Symmetry::Root,
            "factor" | "reverse-angle-addition" => Symmetry::Ports,
            "cancellation" => Symmetry::Cancel,
            "half-angle-product" => Symmetry::Half,
            "recip-sqrt" => Symmetry::ReciprocalRoot,
            _ => Symmetry::Ordered,
        };
        let mut literal = None;
        let mut gated = Vec::new();
        for (i, &slot) in ports.iter().enumerate() {
            match &side.cols[slot] {
                Column::Input(_) => {}
                Column::Literal(lit) => assert!(
                    literal.replace((i, *lit)).is_none(),
                    "multiple root literals in {name}"
                ),
                Column::Gate(..) => gated.push((i, slot)),
            }
        }
        let leaf_gate = |slot| {
            let Column::Gate(_, p) = &side.cols[slot] else {
                unreachable!()
            };
            p.iter().all(|&p| matches!(side.cols[p], Column::Input(_)))
        };
        let walk = match gated.as_slice() {
            [] => Walk::Direct,
            &[(i, j)] if leaf_gate(j) => Walk::Nested(i, Gate::read(side, j)),
            &[(0, l), (1, r)] if leaf_gate(l) && leaf_gate(r) => {
                Walk::Pair([Gate::read(side, l), Gate::read(side, r)])
            }
            &[(0, l), (1, r)] => Walk::Products(products::Pattern::lower(side, [l, r])),
            _ => panic!("unsupported declaration shape for {name}"),
        };
        Self {
            root,
            walk,
            symmetry,
            literal,
        }
    }

    fn evaluate(&self, eval: Evaluation<'_>, node: &ENode) -> Option<Choice> {
        let Evaluation {
            schema: s,
            graph: g,
            order,
        } = eval;
        let children = node.children_slice();
        if self.symmetry == Symmetry::ReciprocalRoot && node.op() == Some(OpKind::Div) {
            let &[one, denom] = children else { return None };
            if !g.contains_const(one, 1.) {
                return None;
            }
            let Walk::Nested(_, gate) = self.walk else {
                unreachable!()
            };
            return order.select_row(
                g,
                gate.members(g, denom).map(|(right_member, b)| {
                    (
                        Inputs {
                            right_member,
                            ..ordered()
                        },
                        s.production_action(b),
                    )
                }),
            );
        }
        if node.op() != Some(self.root.op) || children.len() != self.root.arity {
            return None;
        }
        match self.walk {
            Walk::Direct => {
                if self.symmetry == Symmetry::Distinct && children[0] == children[1] {
                    return None;
                }
                if let Some((at, lit)) = self.literal {
                    let swapped = if g.contains_lit(children[at], lit) {
                        0
                    } else if self.symmetry == Symmetry::Root
                        && g.contains_lit(children[at ^ 1], lit)
                    {
                        1
                    } else {
                        return None;
                    };
                    let row = if swapped == 0 {
                        ordered()
                    } else {
                        Inputs {
                            swap_root: 1,
                            ..Inputs::default()
                        }
                    };
                    Some((row, s.production_action(&[children[at ^ 1 ^ swapped]])))
                } else {
                    s.offer(g, ordered(), children)
                }
            }
            Walk::Nested(pos, gate) => {
                if let Some((at, lit)) = self.literal
                    && !g.contains_lit(children[at], lit)
                {
                    return None;
                }
                let choices = (0..=usize::from(self.symmetry == Symmetry::Root)).flat_map(|swap| {
                    let at = pos ^ swap;
                    gate.members(g, children[at])
                        .filter_map(move |(member, inner)| {
                            let mut row = Inputs {
                                ordered: (1 - swap) as u128,
                                swap_root: swap as u128,
                                ..Inputs::default()
                            };
                            if at == 0 {
                                row.left_member = member;
                            } else {
                                row.right_member = member;
                            }
                            if self.root.arity == 1 || self.literal.is_some() {
                                return s.offer(g, row, inner);
                            }
                            let outer = children[at ^ 1];
                            match (pos, inner) {
                                (0, &[a]) => s.offer(g, row, &[a, outer]),
                                (0, &[a, b]) => s.offer(g, row, &[a, b, outer]).or_else(|| {
                                    if self.symmetry != Symmetry::Cancel
                                        || !gate.op.is_commutative()
                                    {
                                        return None;
                                    }
                                    s.offer(
                                        g,
                                        Inputs {
                                            ordered: 0,
                                            swap_left: 1,
                                            ..row
                                        },
                                        &[b, a, outer],
                                    )
                                }),
                                (1, &[a, b]) => s.offer(g, row, &[outer, a, b]),
                                (1, &[a]) => s.offer(g, row, &[outer, a]),
                                _ => panic!("unsupported nested binding"),
                            }
                        })
                });
                order.select_row(g, choices)
            }
            Walk::Pair(gates) => eval.pair(children, gates, self.symmetry),
            Walk::Products(ref p) => p.select(eval, children),
        }
    }
}

impl Schema {
    /// PW = W on one-hot canonical producers. Keep occurrence ids in
    /// the action so a not-yet-rebuilt class retains its original spelling.
    fn offer(&self, g: &EGraph, row: Inputs, wiring: &[EClassId]) -> Option<Choice> {
        assert_eq!(wiring.len(), self.ports.fixed.len());
        for (i, &j) in self.ports.fixed.iter().enumerate() {
            if i != j && g.find(wiring[i]) != g.find(wiring[j]) {
                return None;
            }
        }
        let action = self.production_action(wiring);
        if let Some((template, _)) = &self.declaration {
            let RewriteAction::Instantiate { bindings, .. } = &action else {
                unreachable!("declaration must project its bound variables")
            };
            if !template.permits(g, bindings) {
                return None;
            }
        }
        Some((row, action))
    }
}

impl Evaluation<'_> {
    fn pair(self, ids: &[EClassId], gates: [Gate; 2], symmetry: Symmetry) -> Option<Choice> {
        let Self {
            schema,
            graph: g,
            order,
        } = self;
        let [l, r] = gates;
        if symmetry == Symmetry::Half {
            let pairs = |[left, right]: [Gate; 2], orientation: Inputs| {
                left.members(g, ids[0]).flat_map(move |(left_member, a)| {
                    right.members(g, ids[1]).map(move |(right_member, b)| {
                        let row = Inputs {
                            left_member,
                            right_member,
                            ..orientation
                        };
                        schema.offer(g, row, &[g.find(a[0]), g.find(b[0])])
                    })
                })
            };
            let mut direct = pairs([l, r], ordered());
            let mut reverse = pairs(
                [r, l],
                Inputs {
                    swap_root: 1,
                    ..Inputs::default()
                },
            );
            let heads = [direct.next(), reverse.next()];
            return order.select_row(
                g,
                heads
                    .into_iter()
                    .flatten()
                    .chain(direct)
                    .chain(reverse)
                    .flatten(),
            );
        }
        if !g.may_hold(ids[0], l.op) || !g.may_hold(ids[1], r.op) {
            return None;
        }
        let choices = l.members(g, ids[0]).flat_map(|(left_member, a)| {
            r.members(g, ids[1]).flat_map(move |(right_member, b)| {
                let row = Inputs {
                    left_member,
                    right_member,
                    ..Inputs::default()
                };
                // The port permutations are separate choices even if
                // two columns carry the same producer.
                let end = if symmetry == Symmetry::Ports { 4 } else { 1 };
                (0..end).filter_map(move |k| {
                    let (i, j) = (k >> 1, k & 1);
                    let row = Inputs {
                        ordered: u128::from(k == 0),
                        swap_right: u128::from(k == 1),
                        swap_left: u128::from(k == 2),
                        swap_both: u128::from(k == 3),
                        ..row
                    };
                    match (a, b) {
                        (&[x], &[y]) => schema.offer(g, row, &[x, y]),
                        (&[_, _], &[_, _]) => {
                            schema.offer(g, row, &[a[i], a[i ^ 1], b[j], b[j ^ 1]])
                        }
                        _ => panic!("unsupported paired arities"),
                    }
                })
            })
        });
        order.select_row(g, choices)
    }
}
