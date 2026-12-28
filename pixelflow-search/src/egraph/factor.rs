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
    pub factors: usize,
    /// Exported [`Enclosure`] of each factor, in cut order.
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

/// Saturate `(arena, root)` using the production optimizer for `shape`,
/// cutting maximal `inner`-invariant non-leaf factors `g_i` and saturating
/// each independently with cross-cut [`Enclosure`] propagation.
///
/// # Errors
/// Propagates [`Declined`] if insertion of any factor or `H` is declined.
pub fn factor_and_saturate(
    arena: &ExprArena,
    root: ExprId,
    inner: Variance,
    shape: pixelflow_ir::LatticeShape,
) -> Result<FactoredSaturation, Declined> {
    factor_and_saturate_with(arena, root, inner, || {
        Optimizer::production().for_lattice(shape)
    })
}

/// Like [`factor_and_saturate`], with a caller-supplied optimizer builder.
///
/// # Errors
/// Propagates [`Declined`] if insertion of any factor or `H` is declined.
pub(crate) fn factor_and_saturate_with(
    arena: &ExprArena,
    root: ExprId,
    inner: Variance,
    make_optimizer: impl Fn() -> Optimizer,
) -> Result<FactoredSaturation, Declined> {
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

    // Collect maximal `inner`-invariant non-leaf cut nodes fed to `inner`-varying consumers.
    let mut cut_ids: Vec<ExprId> = Vec::new();
    for n in dag.iter() {
        if !live[n] || under_dwrt[n] || !fed_to_varying[n] {
            continue;
        }
        if !variance[n].intersection(inner).is_const() || is_trivial_leaf(n.get()) {
            continue;
        }
        // Skip Ref/Apply so named unit boundaries keep their own contracts.
        if matches!(*n.get(), ExprData::Ref(_) | ExprData::Apply(_)) {
            continue;
        }
        cut_ids.push(arena.id_of(n));
    }

    if cut_ids.is_empty() {
        let (opt_arena, opt_root, _enc, _lit) = saturate_one(arena, root, &[], &make_optimizer)?;
        return Ok(FactoredSaturation {
            arena: opt_arena,
            root: opt_root,
            factors: 0,
            factor_enclosures: Vec::new(),
        });
    }

    // 1. Saturate each independent factor `g_i` and export its proven Enclosure
    //    and any proven constant literal (`Lit::Real`, `Lit::Mask`, `Lit::Int`).
    let mut opt_factors: Vec<(ExprArena, ExprId, Option<pixelflow_ir::Lit>)> =
        Vec::with_capacity(cut_ids.len());
    let mut factor_enclosures: Vec<Enclosure> = Vec::with_capacity(cut_ids.len());
    for &cut_id in &cut_ids {
        let mut factor_arena = ExprArena::new();
        let factor_root = factor_arena.splice(arena, cut_id);
        let (opt_f, opt_f_root, enc, const_lit) =
            saturate_one(&factor_arena, factor_root, &[], &make_optimizer)?;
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
    let (opt_h, opt_h_root, _, _) = saturate_one(&h_arena, h_root, &port_facts, &make_optimizer)?;

    // 4. Re-splice each optimized `g_i` back into `opt_h` in place of port `u_i`.
    let mut final_arena = ExprArena::new();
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
            let spliced_factor = final_arena.splice(f_arena, f_root);
            back_replacements.push((opt_h.id_of(n), spliced_factor));
        }
    }
    let final_root = final_arena.splice_replacing(&opt_h, opt_h_root, &back_replacements);

    Ok(FactoredSaturation {
        arena: final_arena,
        root: final_root,
        factors: cut_ids.len(),
        factor_enclosures,
    })
}

fn saturate_one(
    arena: &ExprArena,
    root: ExprId,
    port_facts: &[(UniformDecl, Enclosure)],
    make_optimizer: &impl Fn() -> Optimizer,
) -> Result<(ExprArena, ExprId, Enclosure, Option<pixelflow_ir::Lit>), Declined> {
    let mut opt = make_optimizer();
    let mut sat = Saturation::over(RuleSet::new(crate::math::all_rules()));
    let root_class = insert::insert(arena.term(root), &mut sat, Vocabulary::Runtime)?;
    for &(decl, enc) in port_facts {
        let port_class = sat.add(ENode::Uniform(decl));
        sat.assert_enclosure(port_class, enc);
    }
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

        let res = factor_and_saturate_with(&a, root, Variance::X, || {
            Optimizer::production().budget(Budget::Applications(64))
        })
        .expect("factored saturation succeeds");

        assert_eq!(res.factors, 2);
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
}
