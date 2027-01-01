//! Factor a family of masked reductions by simultaneous quotient of
//! the demand and binder. For distinct quotient classes, comparison is
//! independent of both remainders. Coincident classes retain the predicate.
pub(crate) mod keys;
pub mod polynomial;
pub mod pricing;
use super::{EClassId, EGraph, ENode, Vocabulary, insert};
use crate::ir::{ExprArena, ExprData, Fold, Kernel, Monoid, OpKind};

/// Three possible order cells, indexed by the sign of binder minus demand.
/// Union and intersection of masks act on cells, with no value inspection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cells(u8);
impl Cells {
    #[must_use]
    pub fn contains(self, left: u32, right: u32) -> bool {
        self.0
            & (if left < right {
                1
            } else if left == right {
                2
            } else {
                4
            })
            != 0
    }
    /// Compare the high digits first. Only equality can consult the
    /// low digits, whose *order type* has three values for every radix.
    /// Meet the three occurrence bags, retaining multiplicity without
    /// constructing a square table (or even one bit per digit).
    #[must_use]
    pub fn split(self) -> Split {
        let orders = [1, 2, 4];
        let groups = orders.map(|low| {
            let bag = orders
                .into_iter()
                .filter(|&high| {
                    let relation = if high == 2 { low } else { high };
                    self.0 & relation != 0
                })
                .map(|bit| (bit, 1))
                .collect();
            (Some(()), bag)
        });
        let (shared, rests) = super::occurrences::match_groups(groups.into());
        let common = shared[&()].iter().fold(0, |bits, (order, _)| bits | order);
        let mut residual = 0;
        for (order, rest) in orders.into_iter().zip(rests) {
            if !rest.is_empty() {
                assert_eq!(rest, [(2, 1)], "only coincident blocks can be partial");
                residual |= order;
            }
        }
        Split {
            common: Cells(common),
            residual: Cells(residual),
        }
    }

    /// Project the relation onto its left digit. A strict comparison
    /// has no witness at one endpoint. Every interior digit has one.
    #[must_use]
    pub fn support(self, radix: u32) -> core::ops::Range<u32> {
        assert!(radix > 1);
        if self.0 == 0 {
            return 0..0;
        }
        u32::from(self.0 & 3 == 0)..radix - u32::from(self.0 & 6 == 0)
    }

    /// Specialize an order predicate without a finite mask representation.
    #[must_use]
    pub fn select(self, i: &Kernel, x: &Kernel, value: &Kernel, unit: &Kernel) -> Kernel {
        let mask = match self.0 {
            0 => return unit.clone(),
            1 => i.lt(x),
            2 => i.le(x).and(&i.ge(x)),
            3 => i.le(x),
            4 => i.gt(x),
            5 => i.lt(x).or(&i.gt(x)),
            6 => i.ge(x),
            7 => return value.clone(),
            _ => unreachable!("three comparison cells"),
        };
        mask.select(value, unit)
    }
}

pub struct Split {
    pub common: Cells,
    pub residual: Cells,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_preserves_each_occurrence_exactly_once() {
        for bits in 0..8 {
            let source = Cells(bits);
            let split = source.split();
            for r in [2, 3, 5, 7, 16, 17, 32, 61, 257, 1 << 20] {
                for i in [0, 1, r / 2, r - 1, r, r + 1, 2 * r - 1, 2 * r] {
                    for j in [0, 1, r / 2, r - 1, r, r + 1, 2 * r - 1, 2 * r] {
                        if i < r && j < r && split.residual.contains(i, j) {
                            assert!(split.residual.support(r).contains(&i));
                        }
                        let shared = split.common.contains(i / r, j / r);
                        let extra = i / r == j / r && split.residual.contains(i % r, j % r);
                        assert_eq!(
                            u8::from(shared) + u8::from(extra),
                            u8::from(source.contains(i, j))
                        );
                    }
                }
            }
        }
    }
}

impl Cells {
    fn reverse(self) -> Self {
        Self((self.0 & 1) << 2 | (self.0 & 2) | (self.0 & 4) >> 2)
    }
}

/// A set of order cells on one pair of expressions. Both exact preimages
/// and product decomposition use this proof. Combining predicates on
/// different operands would lose correlations and is never allowed.
pub(super) struct Comparison {
    operands: [EClassId; 2],
    cells: Cells,
}

impl Comparison {
    pub(super) fn read(g: &EGraph, mask: EClassId) -> Option<Self> {
        // An e-class can refer back to itself after a merge. Bound both
        // depth and total visits even on cyclic or heavily shared masks.
        Self::visit(g, mask, 12, &mut 128)
    }

    fn visit(g: &EGraph, mask: EClassId, depth: u8, fuel: &mut u16) -> Option<Self> {
        let next = depth.checked_sub(1)?;
        g.nodes(mask).find_map(|n| {
            *fuel = fuel.checked_sub(1)?;
            let (a, b) = n.binary_operands()?;
            let op = n.op()?;
            if matches!(op, OpKind::BitAnd | OpKind::BitOr) {
                let mut left = Self::visit(g, a, next, fuel)?;
                let right = Self::visit(g, b, next, fuel)?;
                let cells = right.orient(left.operands)?;
                if op == OpKind::BitAnd {
                    left.cells.0 &= cells.0;
                } else {
                    left.cells.0 |= cells.0;
                }
                return Some(left);
            }
            let cells = Cells(match op {
                OpKind::Lt => 1,
                OpKind::Eq => 2,
                OpKind::Gt => 4,
                OpKind::Le => 3,
                OpKind::Ne => 5,
                OpKind::Ge => 6,
                _ => return None,
            });
            Some(Self {
                operands: [g.find(a), g.find(b)],
                cells,
            })
        })
    }

    fn orient(self, [a, b]: [EClassId; 2]) -> Option<Cells> {
        if self.operands == [a, b] {
            Some(self.cells)
        } else if self.operands == [b, a] {
            Some(self.cells.reverse())
        } else {
            None
        }
    }

    fn axes(self, graph: &EGraph, index: u8) -> Option<Cells> {
        let [a, b] = self.operands;
        if variable(graph, a, index) && variable(graph, b, 0) {
            Some(self.cells)
        } else if variable(graph, a, 0) && variable(graph, b, index) {
            Some(self.cells.reverse())
        } else {
            None
        }
    }

    /// The operands, if the mask is true exactly where they are equal.
    pub(super) fn equal(self) -> Option<[EClassId; 2]> {
        (self.cells == Cells(2)).then_some(self.operands)
    }

    /// The operands, if the mask is true exactly where they differ.
    pub(super) fn unequal(self) -> Option<[EClassId; 2]> {
        (self.cells == Cells(5)).then_some(self.operands)
    }
}

pub(super) fn variable(g: &EGraph, id: EClassId, var: u8) -> bool {
    g.nodes(id).any(|n| matches!(n,ENode::Var(j) if *j==var))
}

/// Common operands are identified by the same binder-only expression.
/// A reduction's domain and the selected occurrence set remain separate.
pub struct Family {
    pub op: Monoid,
    pub selected: Cells,
    pub values: Kernel,
    pub width: usize,
    pub terms: usize,
    products: Products,
}
impl Family {
    /// Bind a certified demand. A non-matching field or a proof larger
    /// than the graph budget leaves the direct traversal available.
    #[must_use]
    pub fn derive(k: &Kernel, width: usize) -> Option<Self> {
        if !(2..=Fold::EXACT_BOUND as usize).contains(&width) {
            return None;
        }
        // A name at the root has no kind. The fold it may stand for does.
        let linked = k.linked();
        // Product discovery has only traversal prices. Leave an unresolved
        // field intact for the row selector, including obligations nested in
        // the predicate or either arm. Exact insertion requires a settled DAG.
        if !matches!(linked.root().get(), ExprData::Fold(_)) || linked.term().has_precision() {
            return None;
        }
        let mut arena = ExprArena::new();
        let root = arena.splice_term(linked.term());
        let ExprData::Fold(header) = *arena.at(root) else {
            return None;
        };
        let range = header.known_range()?;
        let fold = header.fold();
        let init_node = arena.at(root).kids()[0];
        let step_node = arena.at(root).kids()[1];
        let acc_var = fold.acc().var();
        let (op, body) = match (step_node.get(), &*step_node.kids()) {
            (ExprData::Op(kind), &[l, r]) if *l == ExprData::Var(acc_var) => {
                (crate::ir::internal::monoid_of(*kind)?, r)
            }
            (ExprData::Op(kind), &[l, r]) if *r == ExprData::Var(acc_var) => {
                (crate::ir::internal::monoid_of(*kind)?, l)
            }
            _ => return None,
        };
        if *init_node != ExprData::Const(op.identity()) {
            return None;
        }
        let unit = op.identity().real()?;
        let binder = fold.binder().var();
        let bounds = range.range();
        if range.stride() != 1 || range.is_empty() || bounds.end > Fold::EXACT_BOUND {
            return None;
        }
        if body.kind() != OpKind::If {
            return None;
        }
        let mut pieces = body.children();
        let _predicate = pieces.next()?;
        let value = pieces.next()?;
        let other = pieces.next()?;
        let (value, invert) = if *other == ExprData::Const(op.identity()) {
            (value, false)
        } else if *value == ExprData::Const(op.identity()) {
            (other, true)
        } else {
            return None;
        };
        // Prevent capture when turning the free reduction index into X.
        if value.descendants().any(|n| {
            matches!(
                *n,
                ExprData::Fold(_) | ExprData::Var(0 | 1) | ExprData::Param(_)
            )
        }) {
            return None;
        }
        let mut graph = Products::graph();
        let scalar = insert(arena.term(root), &mut graph, Vocabulary::Runtime).ok()?;
        let (_, _, _, init_c, step_c) = graph
            .nodes(scalar)
            .next()
            .expect("inserted fold")
            .as_fold()?;
        let (_, _, body) =
            crate::search::egraph::fold_rules::monoid_step(&graph, fold.acc(), [init_c, step_c])?;
        let mask = graph
            .nodes(body)
            .next()
            .expect("inserted predicate")
            .children_slice()[0];
        let mut selected = Comparison::read(&graph, mask)?.axes(&graph, binder)?;
        if invert {
            selected.0 ^= 7;
        }
        if selected.split().common.0 == 0 || selected.0 == 7 {
            return None;
        }
        let value = arena.id_of(value);
        let x = arena.push_var(0);
        let source = arena.substitute_vars_with(value, &[(binder, x)]);
        let (arena, root) = arena.compact(source);
        let mut values = Kernel::from_parts(arena, root);
        for (id, data) in linked.buffer_data() {
            values = values.with_buffer_data(id, data.clone());
        }
        let extent = width.max(bounds.end as usize);
        if bounds.start > 0 || bounds.end < extent as u64 {
            let x = Kernel::x();
            let inside = x
                .ge(&Kernel::constant(bounds.start as f32))
                .and(&x.lt(&Kernel::constant(bounds.end as f32)));
            values = inside.select(values, Kernel::constant(unit));
        }
        let padding = if extent.is_power_of_two() {
            Padding::Exact
        } else {
            Padding::Identity
        };
        let products = Products::bind(graph, scalar, extent as u32, width as u32, padding)?;
        Some(Self {
            products,
            op,
            selected,
            values,
            width: extent,
            terms: range.len() as usize,
        })
    }
}

pub use super::traversal::products::ProductCost;
use super::traversal::products::{Padding, Products};

/// Price repeated collapses separately from a first use that pays for compilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Use {
    Once,
    Prepared,
}

/// Relative work in units of one term of the unfactored field. The
/// target supplies these values. They affect preference only, never
/// which products are lawful. Each charge is per emitted lattice.
#[derive(Clone, Copy, Debug)]
pub struct Rates {
    /// Fixed first-use compilation cost.
    pub setup: u64,
    /// Extra first-use cost from specializing a small finite loop.
    pub expansion: u32,
    /// Fixed cost of dispatching a prepared program.
    pub launch: u32,
    /// Equivalent unused lanes of a short dispatch.
    pub occupancy: u32,
    /// Cost per visited low digit, including load and comparison.
    pub digit: u32,
    /// Per-output indexing work.
    pub index: u32,
    /// Relative cost of aggregating one source sample.
    pub group: u32,
}

impl Rates {
    /// Reference prices for a SIMD lattice with a native JIT.
    pub const SIMD: Self = Self {
        setup: 0,
        expansion: 2_600_000,
        launch: 500,
        occupancy: 0,
        digit: 5,
        index: 10,
        group: 6,
    };
}

impl Family {
    /// The direct traversal has no factors.
    #[must_use]
    pub fn schedule(&self, usage: Use) -> Vec<u32> {
        self.at_rates(usage, Rates::SIMD)
    }

    /// Compare all orders including setup only for first-use decisions.
    #[must_use]
    pub fn at_rates(&self, usage: Use, rates: Rates) -> Vec<u32> {
        self.at_matrix(usage, rates.matrix())
    }

    /// Price a previously admitted family with alternate coefficients.
    /// Terms and demand belong to the proof and cannot be changed by a fit.
    #[must_use]
    pub fn at_matrix(&self, usage: Use, matrix: pricing::Matrix) -> Vec<u32> {
        self.choose(&matrix.masked(usage, self.terms as u64, self.products.demand()))
    }

    /// Reprice the same saturated traversal without rebuilding its domain.
    #[must_use]
    pub fn choose<P: ProductCost + ?Sized>(&self, prices: &P) -> Vec<u32> {
        self.products.choose(prices)
    }
}

#[cfg(test)]
mod plans {
    use super::*;
    #[test]
    fn product_discovery_leaves_precision_to_the_row_selector() {
        use crate::ir::{
            Uniform,
            requirement::{Domain, Requirement},
        };
        let mut a = ExprArena::new();
        let input = Uniform::new(7.);
        let slot = a.declare_uniform(input.decl());
        let x = a.push_uniform(slot);
        let sum = a.push_binary(OpKind::Add, x, x);
        let req = Requirement {
            output: None,
            inputs: vec![Domain::Count([0, 255])],
            scheduled: 0,
            abs_error: (0, 1.try_into().unwrap()),
        };
        let (arena, id) = crate::search::representation::defer(&a, sum, &req).unwrap();
        let field = Kernel::from_parts(arena, id);
        assert!(field.term().has_precision());
        assert!(Family::derive(&field, 8).is_none());
        let masked = Kernel::sum_over(8, |i| {
            i.lt(&Kernel::x())
                .select(field.by_ref(), Kernel::constant(0.))
        });
        assert!(masked.term().has_precision());
        assert!(Family::derive(&masked, 8).is_none());
    }

    fn family(n: u32, d: u32) -> Family {
        let k = Kernel::sum_over(n, |i| i.lt(&Kernel::x()).select(i, Kernel::constant(0.)));
        Family::derive(&k, d as usize).unwrap()
    }
    struct Objective;
    impl ProductCost for Objective {
        fn direct(&self) -> Option<u64> {
            None
        }
        fn factor(&self, n: u32, d: u32, r: u32) -> u64 {
            u64::from(500 + d * (5 * r + 10) + if n > r { 500 + n * 6 } else { 0 })
        }
    }
    // Enumerate ordered divisors in the oracle only. No rewrite, e-class or
    // implementation factor generator is used as the reference.
    fn oracle(n: u32, d: u32) -> u64 {
        (2..=n)
            .filter(|r| n.is_multiple_of(*r))
            .map(|r| {
                Objective.factor(n, d, r)
                    + if n == r {
                        0
                    } else {
                        oracle(n / r, d.div_ceil(r))
                    }
            })
            .min()
            .unwrap()
    }
    #[test]
    fn a_frozen_family_accepts_new_prices_without_changing_its_legal_products() {
        let family = family(60, 60);
        let mut model = Rates::SIMD.matrix();
        assert!(family.at_matrix(Use::Once, model).is_empty());
        model.partition = pricing::Weights {
            visits: 1,
            ..pricing::Weights::ZERO
        };
        let cheap = family.at_matrix(Use::Once, model);
        assert!(cheap.len() > 1);
        assert!([60, 64].contains(&cheap.iter().product::<u32>()));
        assert!(family.schedule(Use::Once).is_empty());
    }

    #[test]
    fn extraction_matches_all_factorizations() {
        for n in [2u32, 3, 7, 9, 17, 45, 60, 64, 77, 90, 257, 1025] {
            for d in [n, (n / 3).max(2)] {
                let f = family(n, d);
                let factors = f.choose(&Objective);
                let mut w = factors.iter().product::<u32>();
                assert!(w == n || w == n.next_power_of_two());
                let mut width = d;
                let mut actual = 0;
                for r in factors {
                    actual += Objective.factor(w, width, r);
                    width = width.div_ceil(r);
                    w /= r;
                }
                assert_eq!(w, 1);
                assert_eq!(
                    actual,
                    oracle(n, d).min(oracle(n.next_power_of_two(), d)),
                    "{n}x{d}"
                );
                assert!(f.schedule(Use::Once).is_empty());
            }
        }
        let f = family(65536, 65536);
        let cold = f.schedule(Use::Once);
        assert!(!cold.is_empty());
        assert_ne!(cold, f.schedule(Use::Prepared));
    }
}
