//! Exact integer implementations of a quantized consumer. The e-graph may
//! share either side with its other readers. This rule spends no error budget.
use super::{EClassId, EGraph, ENode, OpKind as O};
use crate::ir::{Lit, ShiftCount};
use crate::search::egraph::ShiftDirection;

struct Conversion {
    source: EClassId,
    gain: i32,
    bits: u32,
}

fn children<const N: usize>(graph: &EGraph, id: EClassId, op: O) -> Option<[EClassId; N]> {
    graph.nodes(graph.find(id)).find_map(|n| {
        if n.op() != Some(op) {
            return None;
        }
        Some(n.children_slice().try_into().expect("conversion arity"))
    })
}

fn real(graph: &EGraph, id: EClassId) -> Option<f32> {
    graph
        .nodes(graph.find(id))
        .find_map(|n| n.literal()?.real())
}

fn scaled(graph: &EGraph, id: EClassId) -> Option<(EClassId, f32)> {
    let [a, b] = children(graph, id, O::Mul)?;
    real(graph, b)
        .map(|k| (a, k))
        .or_else(|| real(graph, a).map(|k| (b, k)))
}

// trunc(clamp(float(z) * (m / 2^p), 0, m)).
// Outside [0,2^p] both computations saturate by monotonicity. Inside,
// z, m and z*m are exact binary32 integers. A power-of-two rescaling
// is exact here even when the source expresses the two factors separately.
fn recognize(graph: &EGraph, id: EClassId) -> Option<Conversion> {
    let [clamp] = children(graph, id, O::TruncToInt)?;
    let [lower, hi] = children(graph, clamp, O::Min)?;
    let [value, lo] = children(graph, lower, O::Max)?;
    if real(graph, lo)? != 0.0 {
        return None;
    }
    let m = real(graph, hi)?;
    if !(1.0..=16_777_216.0).contains(&m) || m.fract() != 0.0 {
        return None;
    }
    let (x, k) = scaled(graph, value)?;
    let (source, scale) = if let Some([z]) = children(graph, x, O::IntToFloat) {
        (z, f64::from(k))
    } else {
        let (inner, factor) = scaled(graph, x)?;
        let [z] = children(graph, inner, O::IntToFloat)?;
        if k != m && factor != m {
            return None;
        }
        (z, f64::from(k) * f64::from(factor))
    };
    let bits = (0..=24).find(|p| scale * f64::from(1u32 << p) == f64::from(m))?;
    let gain = m as i32;
    if (i64::from(gain) << bits) > 1 << 24 {
        return None;
    }
    Some(Conversion { source, gain, bits })
}

impl Conversion {
    fn integer(&self, g: &mut EGraph) -> EClassId {
        let zero = g.add(ENode::Const(Lit::Int(0)));
        let top = g.add(ENode::Const(Lit::Int(1 << self.bits)));
        let gain = g.add(ENode::Const(Lit::Int(self.gain)));
        let lower = g.add(ENode::apply(O::IMax, &[self.source, zero]));
        let sat = g.add(ENode::apply(O::IMin, &[lower, top]));
        let result = g.add(ENode::apply(O::IMul, &[sat, gain]));
        if self.bits == 0 {
            return result;
        }
        g.add(ENode::Shift {
            direction: ShiftDirection::Right,
            operand: result,
            count: ShiftCount::from_literal(self.bits as f32).expect("proved bit count"),
        })
    }
}

pub(super) fn seed(graph: &mut EGraph, heads: &[EClassId]) -> bool {
    let mut changed = false;
    for &id in heads {
        if let Some(c) = recognize(graph, id) {
            let integer = c.integer(graph);
            graph.union(id, integer);
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::egraph::EGraph;

    #[derive(Clone, Copy)]
    enum Scale {
        Combined,
        Split,
    }

    fn construct(bits: u32, gain: f32, scale: Scale) -> Option<Conversion> {
        let split = matches!(scale, Scale::Split);
        let mut g = EGraph::new();
        let x = g.add(ENode::Var(0));
        let v = g.add(ENode::apply(O::TruncToInt, &[x]));
        let real = g.add(ENode::apply(O::IntToFloat, &[v]));
        let k = g.add(ENode::constant(gain));
        let zero = g.add(ENode::constant(0.0));
        let factor = g.add(ENode::constant(
            (if split { 1. } else { gain }) / (1u32 << bits) as f32,
        ));
        let value = g.add(ENode::apply(O::Mul, &[real, factor]));
        let scaled = if split {
            g.add(ENode::apply(O::Mul, &[value, k]))
        } else {
            value
        };
        let lower = g.add(ENode::apply(O::Max, &[scaled, zero]));
        let sat = g.add(ENode::apply(O::Min, &[lower, k]));
        let id = g.add(ENode::apply(O::TruncToInt, &[sat]));
        recognize(&g, id)
    }
    #[test]
    fn display_conversion_preserves_integer_thresholds() {
        for scale in [Scale::Combined, Scale::Split] {
            for p in [0, 1, 8, 12, 14, 16] {
                let c = construct(p, 255., scale).unwrap();
                let n = 1i32 << p;
                for x in (-1..=n + 1).chain([i32::MIN, i32::MAX]) {
                    let reference = ((x as f32 / n as f32) * 255.).clamp(0., 255.) as i32;
                    let got = (x.clamp(0, 1 << c.bits) * c.gain) >> c.bits;
                    assert_eq!(got, reference);
                }
            }
            assert!(construct(17, 255., scale).is_none());
            assert!(construct(12, 255.25, scale).is_none());
            assert!(construct(12, -1., scale).is_none());
        }
    }
}
