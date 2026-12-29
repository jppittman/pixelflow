//! Independent per-factor equality saturation across a variance cut.
//!
//! Given `(arena, root)` and an inner variance set `inner` (e.g. `Var(0)` for
//! `X`, or a `Collapse` column binder), [`factor_and_saturate`] finds the
//! maximal `inner`-invariant non-leaf subtrees `g_0, ..., g_{k-1}` that feed
//! into `inner`-varying consumers:
//!
//! 1. Abstract `root` into `H(u_0, ..., u_{k-1})` by replacing each `g_i` with
//!    a fresh port uniform `u_i`.
//! 2. Saturate and extract each `g_i` **independently**, exporting its proven
//!    [`super::enclosure::Enclosure`] `enc_i`.
//! 3. Saturate and extract `H` **independently**, seeding each port `u_i`'s
//!    e-class with `enc_i` so proven-branch pruning (`PruneProvenCompare` /
//!    `PruneConstantIf`) still fires across the cut boundary.
//! 4. Splice each optimized `g_i` back into `H` in place of `u_i`.

use super::enclosure::Enclosure;
use super::{Declined, ENode, Optimizer, RuleSet, Saturation, Vocabulary, insert};
use pixelflow_ir::arena::{ExprArena, ExprId, UniformDecl, UniformIdentity};
use pixelflow_ir::{ExprData, Variance};

/// Summary of one independent per-factor saturation run.
#[derive(Clone)]
pub struct FactoredSaturation {
    /// The re-spliced optimized arena.
    pub arena: ExprArena,
    /// The root expression in `arena`.
    pub root: ExprId,
    /// Number of independent invariant factors saturated separately.
    #[cfg(test)]
    pub factors: usize,
    /// Exported [`Enclosure`] of each factor, in cut order.
    #[cfg(test)]
    pub factor_enclosures: Vec<Enclosure>,
}

fn is_trivial_leaf(data: &ExprData) -> bool {
    matches!(
        data,
        ExprData::Const(_)
            | ExprData::Var(_)
            | ExprData::Uniform(_)
            | ExprData::Buffer(_)
            | ExprData::Param(_)
    )
}

/// Expression to factor and saturate.
#[derive(Copy, Clone)]
pub(crate) struct FactorTarget<'a> {
    pub(crate) arena: &'a ExprArena,
    pub(crate) root: ExprId,
}

/// Whether `(arena, root)` has at least one maximal `inner`-invariant non-leaf
/// factor worth cutting out for independent saturation.
pub(crate) fn has_invariant_cuts(arena: &ExprArena, root: ExprId, inner: Variance) -> bool {
    !find_invariant_cuts(arena, root, inner).is_empty()
}

/// Saturate `target` using the production optimizer for `shape`,
/// cutting maximal `inner`-invariant non-leaf factors `g_i` and saturating
/// each independently with cross-cut [`Enclosure`] propagation.
///
/// # Errors
/// Propagates [`Declined`] if insertion of any factor or `H` is declined.
pub(crate) fn factor_and_saturate(
    target: FactorTarget<'_>,
    inner: Variance,
    shape: pixelflow_ir::LatticeShape,
) -> Result<FactoredSaturation, Declined> {
    factor_and_saturate_with(target, inner, || Optimizer::production().for_lattice(shape))
}

fn find_invariant_cuts(arena: &ExprArena, root: ExprId, inner: Variance) -> Vec<ExprId> {
    let dag = arena.dag();
    let variance = pixelflow_ir::variance::table(dag);

    let mut live = dag.side_table(false);
    let mut under_dwrt = dag.side_table(false);
    let mut fed_to_varying = dag.side_table(false);
    let root_node = arena.at(root);
    live[root_node] = true;
    for n in dag.iter().rev() {
        if !live[n] {
            continue;
        }
        let n_varies = !variance[n].intersection(inner).is_const();
        let n_dwrt = under_dwrt[n] || matches!(*n.get(), ExprData::Op(pixelflow_ir::OpKind::Dwrt));
        for c in n.children() {
            live[c] = true;
            under_dwrt[c] |= n_dwrt;
            if n_varies {
                fed_to_varying[c] = true;
            }
        }
    }

    let coords = Variance::X.union(Variance::Y);
    let mut cut_ids: Vec<ExprId> = Vec::new();
    for n in dag.iter() {
        if !live[n] || under_dwrt[n] || !fed_to_varying[n] {
            continue;
        }
        // Require BOTH invariance in `inner` AND closure over all fold binders:
        // cutting a node that reads an enclosing fold binder (`Var(4..63)`) into
        // a minted uniform would erase its binder dependency and let fold rules
        // produce a dangling free index.
        let v = variance[n];
        if !v.intersection(inner).is_const()
            || (v.bits() & !coords.bits()) != 0
            || is_trivial_leaf(n.get())
        {
            continue;
        }
        // Skip Ref/Apply so named unit boundaries keep their own contracts.
        if matches!(*n.get(), ExprData::Ref(_) | ExprData::Apply(_)) {
            continue;
        }
        cut_ids.push(arena.id_of(n));
    }
    cut_ids
}

/// Like [`factor_and_saturate`], with a caller-supplied optimizer builder.
///
/// Runs the full **factor → saturate/extract → recompose → factor → recompose**
/// pipeline:
/// 1. Cut maximal `inner`-invariant factors `g_i`, saturate & extract each `g_i`
///    and `H(u_0, ...)` independently (propagating `Enclosure` and `const_fact`).
/// 2. Recompose `opt_g_i` into `opt_H`.
/// 3. Cut again on the recomposed arena to catch newly exposed `inner`-invariant
///    factors created by `H`'s expansion (e.g. `exp(X + log(Y))` →
///    `exp(X) * exp(log(Y))`), saturate those factors (cancelling `exp(log(Y)) → Y`),
///    and recompose once more.
///
/// # Errors
/// Propagates [`Declined`] if insertion of any factor or `H` is declined.
pub(crate) fn factor_and_saturate_with(
    target: FactorTarget<'_>,
    inner: Variance,
    make_optimizer: impl Fn() -> Optimizer,
) -> Result<FactoredSaturation, Declined> {
    let FactorTarget { arena, root } = target;
    let cut_ids = find_invariant_cuts(arena, root, inner);

    let (recomposed_arena, recomposed_root, _first_factors, factor_enclosures) =
        if cut_ids.is_empty() {
            let (opt_arena, opt_root, _enc, _lit) =
                saturate_one(arena.term(root), &[], &make_optimizer)?;
            (opt_arena, opt_root, 0, Vec::new())
        } else {
            // 1. Saturate each independent factor `g_i` and export its proven Enclosure
            //    and any proven constant literal (`Lit::Real`, `Lit::Mask`, `Lit::Int`).
            let mut opt_factors: Vec<(ExprArena, ExprId, Option<pixelflow_ir::Lit>)> =
                Vec::with_capacity(cut_ids.len());
            let mut factor_enclosures: Vec<Enclosure> = Vec::with_capacity(cut_ids.len());
            for &cut_id in &cut_ids {
                let mut factor_arena = ExprArena::new();
                let factor_root = factor_arena.splice(arena, cut_id);
                let (opt_f, opt_f_root, enc, const_lit) =
                    saturate_one(factor_arena.term(factor_root), &[], &make_optimizer)?;
                opt_factors.push((opt_f, opt_f_root, const_lit));
                factor_enclosures.push(enc);
            }

            // 2. Abstract `root` into `H(u_0, ..., u_{k-1})` with fresh port uniforms
            //    (or directly splice proven constant literals like `Lit::Mask(true)`).
            let mut h_arena = ExprArena::new();
            let mut port_decls: Vec<Option<UniformDecl>> = Vec::with_capacity(cut_ids.len());
            let mut replacements: Vec<(ExprId, ExprId)> = Vec::with_capacity(cut_ids.len());
            for (idx, &cut_id) in cut_ids.iter().enumerate() {
                if let Some(lit) = opt_factors[idx].2 {
                    let lit_expr = h_arena.push_lit(lit);
                    port_decls.push(None);
                    replacements.push((cut_id, lit_expr));
                } else {
                    let decl = UniformDecl {
                        id: UniformIdentity::mint(),
                        default: None,
                    };
                    let slot = h_arena.declare_uniform(decl);
                    let port_expr = h_arena.push_uniform(slot);
                    port_decls.push(Some(decl));
                    replacements.push((cut_id, port_expr));
                }
            }
            let h_root = h_arena.splice_replacing(arena, root, &replacements);

            // 3. Saturate `H` independently, seeding each port uniform with its factor's Enclosure.
            let port_facts: Vec<(UniformDecl, Enclosure)> = port_decls
                .iter()
                .zip(factor_enclosures.iter().copied())
                .filter_map(|(decl, enc)| decl.map(|d| (d, enc)))
                .collect();
            let (opt_h, opt_h_root, _, _) =
                saturate_one(h_arena.term(h_root), &port_facts, &make_optimizer)?;

            // 4. Recompose: splice each optimized `g_i` back into `opt_h`.
            let mut mid_arena = ExprArena::new();
            let mut back_replacements: Vec<(ExprId, ExprId)> = Vec::new();
            let h_uniforms = opt_h.uniforms();
            for n in opt_h.dag().iter() {
                let ExprData::Uniform(slot) = *n.get() else {
                    continue;
                };
                let decl = h_uniforms[slot.0 as usize];
                if let Some(factor_idx) = port_decls
                    .iter()
                    .position(|d| d.is_some_and(|p| p.id == decl.id))
                {
                    let (ref f_arena, f_root, _) = opt_factors[factor_idx];
                    let spliced_factor = mid_arena.splice(f_arena, f_root);
                    back_replacements.push((opt_h.id_of(n), spliced_factor));
                }
            }
            let mid_root = mid_arena.splice_replacing(&opt_h, opt_h_root, &back_replacements);
            (mid_arena, mid_root, cut_ids.len(), factor_enclosures)
        };

    // 5. Second factor & recompose pass: saturate any newly exposed maximal
    //    `inner`-invariant factors (e.g. `exp(log(Y))` created when `H` expanded
    //    `exp(X + u_0) -> exp(X) * exp(u_0)`) and splice them back.
    let post_cuts = find_invariant_cuts(&recomposed_arena, recomposed_root, inner);
    if post_cuts.is_empty() {
        return Ok(FactoredSaturation {
            arena: recomposed_arena,
            root: recomposed_root,
            #[cfg(test)]
            factors: _first_factors,
            #[cfg(test)]
            factor_enclosures,
        });
    }

    let mut final_arena = ExprArena::new();
    let mut final_replacements: Vec<(ExprId, ExprId)> = Vec::with_capacity(post_cuts.len());
    #[cfg(test)]
    let mut final_enclosures = factor_enclosures;
    #[cfg(not(test))]
    let _ = factor_enclosures;
    for &cut_id in &post_cuts {
        let mut factor_arena = ExprArena::new();
        let factor_root = factor_arena.splice(&recomposed_arena, cut_id);
        let (opt_f, opt_f_root, _enc, const_lit) =
            saturate_one(factor_arena.term(factor_root), &[], &make_optimizer)?;
        let replacement = match const_lit {
            Some(lit) => final_arena.push_lit(lit),
            None => final_arena.splice(&opt_f, opt_f_root),
        };
        final_replacements.push((cut_id, replacement));
        #[cfg(test)]
        final_enclosures.push(_enc);
    }
    let final_root =
        final_arena.splice_replacing(&recomposed_arena, recomposed_root, &final_replacements);

    Ok(FactoredSaturation {
        arena: final_arena,
        root: final_root,
        #[cfg(test)]
        factors: final_enclosures.len(),
        #[cfg(test)]
        factor_enclosures: final_enclosures,
    })
}

fn saturate_one(
    term: pixelflow_ir::Term<'_>,
    port_facts: &[(UniformDecl, Enclosure)],
    make_optimizer: &impl Fn() -> Optimizer,
) -> Result<(ExprArena, ExprId, Enclosure, Option<pixelflow_ir::Lit>), Declined> {
    let mut opt = make_optimizer();
    let mut sat = Saturation::over(RuleSet::new(crate::math::all_rules()));
    // Seed port enclosures BEFORE bottom-up insertion so every parent e-node
    // built during `insert()` inherits the port's proven bounds immediately.
    for &(decl, enc) in port_facts {
        let port_class = sat.add(ENode::Uniform(decl));
        sat.assert_enclosure(port_class, enc);
    }
    let root_class = insert::insert(term, &mut sat, Vocabulary::Runtime)?;
    opt.saturate_term(&mut sat);
    let enc = sat.enclosure(root_class);
    let const_lit = sat.const_fact(root_class);
    let (out_arena, out_root) = opt.extract_prefix(&sat, root_class);
    Ok((out_arena, out_root, enc, const_lit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph::Budget;
    use pixelflow_ir::OpKind;
    use pixelflow_ir::arena::{Admits, Parameter};

    static Y_BYTE: Parameter = Parameter {
        of: "cut_test",
        name: "y_byte",
        admits: Admits::Count([0, 255]),
    };

    #[test]
    fn independent_factor_saturation_propagates_enclosure_across_cut_and_prunes_if() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y_slot = a.declare_uniform(UniformDecl {
            id: UniformIdentity::of(&Y_BYTE),
            default: None,
        });
        let y_byte = a.push_uniform(y_slot);
        let two = a.push_const(2.0);
        // X-invariant factor: g = y_byte * 2 in [0, 510].
        let g = a.push_binary(OpKind::Mul, y_byte, two);
        // X-varying consumer: if g < 530 { x + g } else { 0 }.
        let c530 = a.push_const(530.0);
        let zero = a.push_const(0.0);
        let cond = a.push_binary(OpKind::Lt, g, c530);
        let sum = a.push_binary(OpKind::Add, x, g);
        let root = a.push_ternary(OpKind::If, cond, sum, zero);

        let res = factor_and_saturate_with(FactorTarget { arena: &a, root }, Variance::X, || {
            Optimizer::production().budget(Budget::Applications(64))
        })
        .expect("factored saturation succeeds");

        assert_eq!(res.factors, res.factor_enclosures.len());
        assert!(res.factors >= 2);
        assert_eq!(res.factor_enclosures[0].lo, 0.0);
        assert_eq!(res.factor_enclosures[0].hi, 510.0);
        // `If` and `Lt` were eliminated across the cut boundary!
        assert!(
            !res.arena
                .dag()
                .iter()
                .any(|n| matches!(n.get(), ExprData::Op(OpKind::If | OpKind::Lt))),
            "expected If and Lt to be eliminated across the cut boundary"
        );
        // No leaked port uniforms: only the original Y_BYTE uniform remains.
        assert_eq!(res.arena.uniforms().len(), 1);
        assert_eq!(res.arena.uniforms()[0].id, a.uniforms()[0].id);
    }

    #[test]
    fn bilinear_factor_in_h_exposes_new_invariant_factor_for_second_pass() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let one = a.push_const(1.0);
        let two = a.push_const(2.0);
        // Two X-invariant factors: (Y + 1) and (Y + 2).
        let y1 = a.push_binary(OpKind::Add, y, one);
        let y2 = a.push_binary(OpKind::Add, y, two);
        // H = X * u_0 + X * u_1  -> factors to X * (u_0 + u_1) in pass 1,
        // then recomposes X * ((Y + 1) + (Y + 2)), exposing `(Y + 1) + (Y + 2)`
        // as a single X-invariant factor for pass 2!
        let p1 = a.push_binary(OpKind::Mul, x, y1);
        let p2 = a.push_binary(OpKind::Mul, x, y2);
        let root = a.push_binary(OpKind::Add, p1, p2);

        let shape = pixelflow_ir::LatticeShape::new([64, 64]);
        let res = factor_and_saturate(FactorTarget { arena: &a, root }, Variance::X, shape)
            .expect("two-pass factored saturation succeeds");

        // The recomposed expression has at most one X-varying multiply!
        let dag = res.arena.dag();
        let variance = pixelflow_ir::variance::table(dag);
        let x_muls = dag
            .iter()
            .filter(|&n| {
                matches!(*n.get(), ExprData::Op(OpKind::Mul))
                    && !variance[n].intersection(Variance::X).is_const()
            })
            .count();
        assert!(
            x_muls <= 1,
            "expected at most 1 X-varying Mul after two-pass factoring, got {x_muls} in {}",
            res.arena.display(res.root)
        );
        assert_eq!(res.factors, res.factor_enclosures.len());
    }

    #[test]
    fn port_facts_propagate_into_parent_expressions_and_respect_tight_bound() {
        let make_h = |threshold: f32| {
            let mut a = ExprArena::new();
            let decl = UniformDecl {
                id: UniformIdentity::mint(),
                default: None,
            };
            let slot = a.declare_uniform(decl);
            let p = a.push_uniform(slot);
            let two = a.push_const(2.0);
            let one = a.push_const(1.0);
            let thresh = a.push_const(threshold);
            let x = a.push_var(0);
            let y = a.push_var(1);
            let two_p = a.push_binary(OpKind::Mul, two, p);
            let lhs = a.push_binary(OpKind::Add, two_p, one);
            let cond = a.push_binary(OpKind::Lt, lhs, thresh);
            let root = a.push_ternary(OpKind::If, cond, x, y);
            (a, root, decl)
        };

        let make_opt = || Optimizer::production().budget(Budget::Applications(64));

        // p in [0, 10] => 2*p + 1 in [1, 21] < 22 is proven true -> prunes to X.
        let (a_true, root_true, decl_true) = make_h(22.0);
        let (out_true, out_root_true, _, _) = saturate_one(
            a_true.term(root_true),
            &[(decl_true, Enclosure::integer(0.0, 10.0))],
            &make_opt,
        )
        .expect("saturate_one succeeds");
        assert!(
            !out_true
                .dag()
                .iter()
                .any(|n| matches!(n.get(), ExprData::Op(OpKind::If | OpKind::Lt))),
            "expected 2*p + 1 < 22 to prune with p in [0, 10], got {}",
            out_true.display(out_root_true)
        );

        // Tight negative case: 2*p + 1 < 21 can be false at p = 10 -> must NOT prune.
        let (a_tight, root_tight, decl_tight) = make_h(21.0);
        let (out_tight, out_root_tight, _, _) = saturate_one(
            a_tight.term(root_tight),
            &[(decl_tight, Enclosure::integer(0.0, 10.0))],
            &make_opt,
        )
        .expect("saturate_one succeeds");
        assert!(
            out_tight
                .dag()
                .iter()
                .any(|n| matches!(n.get(), ExprData::Op(OpKind::If))),
            "2*p + 1 < 21 must NOT prune when p = 10 is in [0, 10], got {}",
            out_tight.display(out_root_tight)
        );
    }

    #[test]
    fn cuts_never_sever_enclosing_fold_binder_dependencies() {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

        // sum(i = 0..2, (i + 1) * X): `(i + 1)` is X-invariant, NOT binder-closed!
        // It must NEVER be cut out across the fold boundary.
        let mut a = ExprArena::new();
        let binder = Binder::from_slot(0).expect("slot 0");
        let i = a.push_var(binder.var());
        let one = a.push_const(1.0);
        let i_plus_1 = a.push_binary(OpKind::Add, i, one);
        let x = a.push_var(0);
        let body = a.push_binary(OpKind::Mul, i_plus_1, x);
        let root = a.push_reduce(
            Fold::new(Monoid::SUM, binder),
            Bound::Lit(0),
            Bound::Lit(2),
            body,
        );

        assert!(
            find_invariant_cuts(&a, root, Variance::X).is_empty(),
            "binder-dependent (i + 1) must not be cut as an X-invariant port"
        );
        let shape = pixelflow_ir::LatticeShape::new([16, 16]);
        let res = factor_and_saturate(FactorTarget { arena: &a, root }, Variance::X, shape)
            .expect("closed fold succeeds");
        assert_eq!(res.arena.at(res.root).free_index(), None);
    }
}
