//! Linear maps on the bits of one signed fixed-point word. A column is
//! the image of one input bit, packed least-significant bit first. Compose
//! only proven linear operations. In particular, an ordinary integer
//! multiply with carries cannot be learned from its basis images.
use super::{ExprArena, ExprData, ExprId, Lit, O};
use crate::ir::passes::rebuild_arena;
use crate::search::contraction::rows::Panel;

type Columns = [u32; u32::BITS as usize];

#[derive(Clone, Copy)]
struct Map(O, Lit);

impl Map {
    fn read(a: &ExprArena, op: O, [input, arg]: [ExprId; 2]) -> Option<(ExprId, Self)> {
        let literal = |id| match *a.at(id) {
            ExprData::Const(lit) => Some(lit),
            _ => None,
        };
        match op {
            O::IMul => {
                let scale = |id| {
                    let k = literal(id)?.int()? as u32;
                    k.is_power_of_two()
                        .then(|| Self(O::Shl, Lit::Real(k.trailing_zeros() as f32)))
                };
                scale(arg)
                    .map(|m| (input, m))
                    .or_else(|| scale(input).map(|m| (arg, m)))
            }
            O::Shl | O::Sar | O::BitAnd => Some((input, Self(op, literal(arg)?))),
            _ => None,
        }
    }

    fn columns(self) -> Columns {
        std::array::from_fn(|bit| {
            self.0
                .eval_binary(Lit::Int(1 << bit), self.1)
                .and_then(Lit::int)
                .expect("invalid fixed-point projection") as u32
        })
    }

    /// The shared packed GF(2) product, transposed so each column fits
    /// one word. The resulting map must be realizable by one exact op.
    fn then(self, after: Self) -> Option<Self> {
        let rhs = after.columns();
        let panel = Panel::new(&rhs, 1, 1);
        let product = self.columns().map(|column| {
            let mut out = [0];
            panel.parity(&[column], &mut out);
            out[0]
        });
        let mask = product.iter().fold(0, |a, b| a | b);
        let candidate = if product[0].is_power_of_two() && product[0] != 1 {
            Self(O::Shl, Lit::Real(product[0].trailing_zeros() as f32))
        } else if product[31].count_ones() > 1 {
            Self(O::Sar, Lit::Real((product[31].count_ones() - 1) as f32))
        } else {
            Self(O::BitAnd, Lit::Int(mask as i32))
        };
        (candidate.columns() == product).then_some(candidate)
    }

    fn apply(self, a: &mut ExprArena, x: ExprId) -> ExprId {
        match self {
            Self(O::Shl | O::Sar, Lit::Real(0.)) | Self(O::BitAnd, Lit::Int(-1)) => x,
            Self(O::BitAnd, Lit::Int(0)) => a.push_lit(Lit::Int(0)),
            Self(op, rhs) => {
                let arg = a.push_lit(rhs);
                a.push_binary(op, x, arg)
            }
        }
    }
}

/// Build an exact alternative in the same arena, keeping the original
/// root available for pricing. Never change the numerical certificate.
pub(super) fn alternative(a: &mut ExprArena, root: ExprId) -> ExprId {
    rebuild_arena(a, root, |a, data, kids| {
        let (ExprData::Op(op), &[x, y]) = (data, kids) else {
            return None;
        };
        let (input, map) = Map::read(a, *op, [x, y])?;
        let n = a.at(input);
        if let ExprData::Op(inner) = *n
            && n.child_count() == 2
            && let Some((base, first)) =
                Map::read(a, inner, [a.id_of(n.kids()[0]), a.id_of(n.kids()[1])])
            && let Some(composed) = first.then(map)
        {
            return Some(composed.apply(a, base));
        }
        Some(map.apply(a, input))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compose_signed_projections_without_losing_sign_or_carries() {
        for p in 1..32 {
            let down = Map(O::Sar, Lit::Real(p as f32));
            let up = Map(O::Shl, Lit::Real(p as f32));
            assert!(up.then(down).is_none(), "sign extension is not identity");
            for next in [up, down] {
                let fused = down.then(next).unwrap();
                for x in [i32::MIN, -1, -97, 0, 1, 97, i32::MAX] {
                    let v = down.0.eval_binary(Lit::Int(x), down.1).unwrap();
                    assert_eq!(
                        fused.0.eval_binary(Lit::Int(x), fused.1),
                        next.0.eval_binary(v, next.1)
                    );
                }
            }
        }
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let k = a.push_lit(Lit::Int(3));
        assert!(Map::read(&a, O::IMul, [x, k]).is_none());
    }
}
