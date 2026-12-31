//! Exact semantics for fixed halfword projections. No entry/exit pairings,
//! sample layout, lookup masks or prices are specified by this catalogue.
use crate::codegen::packed::register_map::{BITS, Matrix};
use crate::codegen::program::HalfOp as Op;

pub(crate) fn dictionary() -> impl IntoIterator<Item = (Op, Matrix)> {
    const H: usize = u16::BITS as usize;
    const W: usize = u32::BITS as usize;
    let uzp1 = Matrix::new(|i| Some(i / H * W + i % H));
    let trn1 = Matrix::new(|i| Some((i / H % 2) * BITS + i / W * W + i % H));
    let zip = |base| Matrix::new(|i| Some(i / H % 2 * BITS + base + i / W * H + i % H));
    let extend = |base| Matrix::new(|i| (i % W < H).then_some(base + i / W * H + i % H));
    let and_lo = Matrix::new(|i| (i % W < H).then_some(i));
    let shift_hi = Matrix::new(|i| (i % W < H).then_some(i + H));
    [
        (Op::Gather, uzp1),
        (Op::Transpose, trn1),
        (Op::Lower, extend(0)),
        (Op::Upper, extend(BITS / 2)),
        (Op::Even, and_lo),
        (Op::Odd, shift_hi),
        (Op::ZipLow, zip(0)),
        (Op::ZipHigh, zip(BITS / 2)),
    ]
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_same_problem_offers_shuffles_and_lookup_implementations() {
        let routes = crate::codegen::program::half::route::compile(dictionary());
        for fill in [false, true] {
            let mut direct = false;
            let mut all_tables = false;
            let mut mixed = false;
            for r in routes.iter().filter(|r| r.with_constant == fill) {
                let n = [r.enter, r.exit[0], r.exit[1]]
                    .iter()
                    .filter(|op| matches!(op, Op::Tables(_)))
                    .count();
                direct |= n == 0;
                all_tables |= n == 3;
                mixed |= n == 1 || n == 2;
            }
            assert!(
                direct && all_tables && mixed,
                "missing an implementation family for fill={fill}"
            );
        }
    }
}
