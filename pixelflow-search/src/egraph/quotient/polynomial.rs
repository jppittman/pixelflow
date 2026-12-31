//! A finite difference of an integral polynomial in the input and the
//! query. Coefficients count occurrences in the cyclic group of an action.
//! Only syntax is visited here. The input and all its values remain opaque.
use super::super::occurrences;
use super::{ExprData, Fold, Kernel, OpKind, Padding, ProductCost, Products, Vocabulary, insert};
use std::collections::BTreeMap;

type Powers = [u32; 3]; // lower input, current digit, retained query
type Terms = BTreeMap<Powers, u64>;

/// An index expression over integers modulo the order of a supplied action.
/// X names the source index, Y the queried index.
#[derive(Debug)]
pub struct Polynomial {
    modulus: u32,
    terms: Terms,
}

// No expanded expression can exceed the bounded search language. Decline
// oversized syntax before constructing a product or emitting any field.
const MAX_TERMS: usize = 256;
type Error = &'static str;

struct Monomial {
    powers: Powers,
    count: u64,
}

fn add(a: &mut Terms, more: Monomial, m: u64) -> Result<(), Error> {
    let powers = more.powers;
    let count = (a.get(&powers).copied().unwrap_or(0) + more.count) % m;
    if count == 0 {
        a.remove(&powers);
    } else {
        a.insert(powers, count);
    }
    if a.len() > MAX_TERMS {
        return Err("too many monomials in periodic index");
    }
    Ok(())
}

fn times(a: &Terms, b: &Terms, m: u64) -> Result<Terms, Error> {
    let mut product = Terms::new();
    for (left, k) in a {
        for (right, j) in b {
            let mut key = [0; 3];
            for i in 0..3 {
                key[i] = left[i]
                    .checked_add(right[i])
                    .ok_or("index degree overflow")?;
            }
            add(
                &mut product,
                Monomial {
                    powers: key,
                    count: k * j,
                },
                m,
            )?;
        }
    }
    Ok(product)
}

impl Polynomial {
    /// Read a polynomial in two indices. Only exact integer literals and
    /// ring operations are admitted. Degree overflow is an error.
    pub fn new(index: &Kernel, modulus: u32) -> Result<Self, Error> {
        if !(1..=Fold::EXACT_BOUND).contains(&u64::from(modulus)) {
            return Err("period outside the exact index domain");
        }
        let m = u64::from(modulus);
        let index = index.linked();
        let root = index.root();
        let dag = root.dag();
        let mut table = dag.side_table(Terms::new());
        let mut reached = dag.side_table(false);
        for node in root.descendants() {
            reached[node] = true;
        }
        for n in dag.iter().filter(|&n| reached[n]) {
            let mut out = Terms::new();
            match (n.get(), &*n.kids()) {
                (ExprData::Var(0), []) => add(
                    &mut out,
                    Monomial {
                        powers: [0, 1, 0],
                        count: 1,
                    },
                    m,
                )?,
                (ExprData::Var(1), []) => add(
                    &mut out,
                    Monomial {
                        powers: [0, 0, 1],
                        count: 1,
                    },
                    m,
                )?,
                (ExprData::Const(lit), []) => {
                    let v = lit.real().ok_or("only a real can serve as an index")?;
                    if v.abs() > Fold::EXACT_BOUND as f32 || (v as i64) as f32 != v {
                        return Err("expected an exact integer coefficient");
                    }
                    add(
                        &mut out,
                        Monomial {
                            powers: [0; 3],
                            count: (v as i64).rem_euclid(m as i64) as u64,
                        },
                        m,
                    )?;
                }
                (ExprData::Op(OpKind::Neg), [x]) => {
                    for (&key, &v) in &table[*x] {
                        add(
                            &mut out,
                            Monomial {
                                powers: key,
                                count: m - v,
                            },
                            m,
                        )?;
                    }
                }
                (ExprData::Op(op @ (OpKind::Add | OpKind::Sub)), [x, y]) => {
                    out = table[*x].clone();
                    for (&key, &v) in &table[*y] {
                        add(
                            &mut out,
                            Monomial {
                                powers: key,
                                count: if *op == OpKind::Add { v } else { m - v },
                            },
                            m,
                        )?;
                    }
                }
                (ExprData::Op(OpKind::Mul), [x, y]) => out = times(&table[*x], &table[*y], m)?,
                (ExprData::Op(op), args)
                    if op.meaning().is_some_and(|m| {
                        m.all_ops(|p| matches!(p, OpKind::Add | OpKind::Sub | OpKind::Mul))
                    }) =>
                {
                    let mut error: Option<&'static str> = None;
                    let computed = op.meaning().and_then(|meaning| {
                        meaning.eval(
                            |i| args.get(i).map(|&kid| table[kid].clone()),
                            |_, _| None,
                            |prim, mut lhs, rhs| {
                                let res = match prim {
                                    OpKind::Add | OpKind::Sub => {
                                        for (&key, &v) in &rhs {
                                            if let Err(e) = add(
                                                &mut lhs,
                                                Monomial {
                                                    powers: key,
                                                    count: if prim == OpKind::Add {
                                                        v
                                                    } else {
                                                        m - v
                                                    },
                                                },
                                                m,
                                            ) {
                                                error = Some(e);
                                                return None;
                                            }
                                        }
                                        Ok(lhs)
                                    }
                                    OpKind::Mul => times(&lhs, &rhs, m),
                                    _ => unreachable!(),
                                };
                                match res {
                                    Ok(v) => Some(v),
                                    Err(e) => {
                                        error = Some(e);
                                        None
                                    }
                                }
                            },
                        )
                    });
                    if let Some(e) = error {
                        return Err(e);
                    }
                    out = computed.expect("compound polynomial op evaluated");
                }
                _ => return Err("expected an integral polynomial in X and Y"),
            }
            table[n] = out;
        }
        Ok(Self {
            modulus,
            terms: std::mem::take(&mut table[root]),
        })
    }

    #[must_use]
    pub fn modulus(&self) -> u32 {
        self.modulus
    }

    /// For each mixed monomial k i^s x^t, the difference under shifts
    /// b of i and n/b of x has factor k n. If the action kills that
    /// multiple, the input difference is independent of the omitted query
    /// digits. Univariate terms have zero mixed difference for every n.
    fn independent(&self, n: u32) -> bool {
        self.terms.iter().all(|(&[_, i, x], &k)| {
            i == 0 || x == 0 || (k * u64::from(n)).is_multiple_of(u64::from(self.modulus))
        })
    }

    /// Bind a proof to the ordinary scalar fold and ordered collection.
    /// Only exact products preserve the exponent law. The empty path
    /// always means a direct reduction, including for a singleton axis.
    #[must_use]
    pub fn choose<P: ProductCost + ?Sized>(&self, scalar: &Kernel, n: u32, cost: &P) -> Vec<u32> {
        // Each i^d term expands to at most d+1 terms. A larger expression
        // remains a valid direct reduction, outside the product vocabulary.
        let expansion: u64 = self.terms.keys().map(|&[_, d, _]| u64::from(d) + 1).sum();
        if n < 2 || !self.independent(n) || expansion > MAX_TERMS as u64 {
            return vec![];
        }
        let mut graph = Products::graph();
        let linked = scalar.linked();
        // A declined term has no e-class. Preserve the ordinary, unoptimized
        // program so the standard compiler retains ownership of legalization.
        let root = match insert(linked.term(), &mut graph, Vocabulary::Runtime) {
            Ok(root) => root,
            Err(_declined) => return vec![],
        };
        let Some(options) = Products::bind(graph, root, n, n, Padding::Exact) else {
            return vec![];
        };
        options.choose(cost)
    }

    /// Apply P(a + b d, x) − P(a, x) when the new input digit has
    /// weight b. For the last contraction a is zero and we retain P(0,x)
    /// exactly once. The ordinary occurrence matcher subtracts the common
    /// terms. No field value participates in finding a common part.
    pub fn difference(&self, b: u32) -> Result<Vec<(Powers, u32)>, Error> {
        assert!(b > 0);
        if b == 1 {
            return Ok(self
                .terms
                .iter()
                .map(|(&powers, &k)| (powers, k as u32))
                .collect());
        }
        let m = u64::from(self.modulus);
        let linear = Terms::from([([1, 0, 0], 1), ([0, 1, 0], u64::from(b) % m)]);
        let mut full = Terms::new();
        let mut base = Terms::new();
        for (&[_, i, x], &k) in &self.terms {
            add(
                &mut base,
                Monomial {
                    powers: [i, 0, x],
                    count: k,
                },
                m,
            )?;
            let mut term = Terms::from([([0, 0, x], k)]);
            let mut power = linear.clone();
            let mut degree = i;
            while degree > 0 {
                if degree & 1 == 1 {
                    term = times(&term, &power, m)?;
                }
                degree >>= 1;
                if degree > 0 {
                    power = times(&power, &power, m)?;
                }
            }
            for (powers, count) in term {
                add(&mut full, Monomial { powers, count }, m)?;
            }
        }
        let [_, residual, missing] =
            occurrences::split(&Vec::from_iter(full), &Vec::from_iter(base));
        assert!(
            missing.is_empty(),
            "base is a subbag of the translated polynomial"
        );
        Ok(residual
            .into_iter()
            .map(|(powers, k)| (powers, k as u32))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::ExprArena;

    #[test]
    fn an_unrelated_root_cannot_invalidate_the_polynomial() {
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let sin = arena.push_nary(OpKind::Sin, &[x]);
        let roots = Kernel::from_roots(arena, &[sin, x]);
        assert!(Polynomial::new(&roots[0], 5).is_err());
        let p = Polynomial::new(&roots[1], 5).unwrap();
        assert_eq!(p.difference(2).unwrap(), vec![([0, 1, 0], 2)]);
    }

    #[test]
    fn a_degree_that_cannot_be_represented_is_an_error() {
        let mut x = Kernel::x();
        for _ in 0..32 {
            x = x.mul(&x);
        }
        assert_eq!(Polynomial::new(&x, 7).unwrap_err(), "index degree overflow");
    }
}
