//! Factor a product of projections relative to the arguments of one call.
//! A port is a variable here, even if computing its value reads time.
//! The word kernel runs during planning. Only the chosen readers reach a frame.
extern crate std;

use super::{BTreeSet, ExprArena, ExprData, ExprId, Kernel, OpKind, Vec};
use crate::{Bits, Manifold, PlaneRegion, WordParam, WordValues};
use pixelflow_ir::Lit;

// Flags travel in the data plane. One word describes a node and the three
// incoming edges of a scalar primitive. No arena or projection IDs are packed.
const OPEN: u32 = 1;
const EXACT: u32 = 2;
const X: u32 = 4;
const Y: u32 = 8;
const CLOSED: u32 = 16;
const SURFACE: u32 = 32;
const PROFILE: u32 = 64;
const CUT: u32 = CLOSED | SURFACE | PROFILE;

// Tiling only controls scratch space. A level can occupy any number of tiles.
const TILE: usize = 64;
struct Transfer {
    input: WordParam,
    program: Manifold,
}

impl Transfer {
    fn compile() -> Self {
        let extent = [TILE as u32, 1];
        let input = WordParam::new([extent[0], 4]);
        let field = |row| input.at(&Kernel::x(), &Kernel::constant(row));
        let operands = [field(1.), field(2.), field(3.)];
        let joined = operands
            .iter()
            .fold(field(0.), |s, c| s.or(c))
            .and(&Bits::constant(OPEN | EXACT | X | Y));
        let bit = |shift| joined.shr(shift).and(&Bits::constant(1));
        let x = bit(2);
        let y = bit(3);
        let closed = x.or(&y).and(&bit(0).xor(&Bits::constant(1)));
        let surface = closed.and(&bit(1).xor(&Bits::constant(1)));
        let profile = surface.and(&x.xor(&y));
        let classes = closed.shl(4).or(&surface.shl(5)).or(&profile.shl(6));
        // A shared child may cross a boundary on just one of its uses.
        // Compute every difference before combining the readers.
        let outside = classes.xor(&Bits::constant(CUT));
        let mut result = joined.or(&classes);
        for (child, offset) in operands.iter().zip([8, 16, 24]) {
            result = result.or(&child.and(&outside).shl(offset));
        }
        let program = Manifold::compile_regions(&result.into_kernel(), extent, []);
        Self { input, program }
    }
}

static PASS: std::sync::LazyLock<Transfer> = std::sync::LazyLock::new(Transfer::compile);

fn seed(node: &ExprData) -> u32 {
    use OpKind::*;
    match *node {
        ExprData::Const(Lit::Real(_)) => 0,
        ExprData::Op(Add | Sub | Neg | Mul | MulAdd | Abs | Min | Max | Sin | Cos) => 0,
        ExprData::Op(Dwrt | RawGather | Gather | RawLookup | Lookup) => OPEN,
        // A discrete operation may still be invariant. Keep the expression
        // exact and continue to look for continuous factors below it.
        ExprData::Op(_) | ExprData::Const(_) => EXACT,
        _ => OPEN,
    }
}

/// The maximal product in local coordinates and the subset of candidates
/// (including interior cuts) that admit continuous reconstruction.
pub(super) fn factor(
    a: &ExprArena,
    roots: &[ExprId],
    args: [ExprId; 2],
) -> (BTreeSet<ExprId>, BTreeSet<ExprId>) {
    let dag = a.dag();
    let mut needed = dag.side_table(false);
    let mut flags = dag.side_table(0u32);
    let mut exposed = dag.side_table(0u32);
    let mut depth = dag.side_table(0usize);
    let mut levels = Vec::<Vec<_>>::new();
    for &root in roots {
        needed[a.at(root)] = true;
    }
    for n in dag.iter().rev() {
        if needed[n] && !args.contains(&a.id_of(n)) {
            for c in n.children() {
                needed[c] = true;
            }
        }
    }
    for n in dag.iter().filter(|n| needed[*n]) {
        let id = a.id_of(n);
        if args.contains(&id) {
            flags[n] = if id == args[0] { X } else { Y };
        } else if n.kids().is_empty() {
            flags[n] = seed(n.get());
        } else {
            let level = n.children().map(|c| depth[c]).max().expect("operand");
            depth[n] = level + 1;
            levels.resize_with(levels.len().max(level + 1), Vec::new);
            levels[level].push(n);
        }
    }

    let mut words = WordValues::new(&[0; TILE * 4]);
    let mut result = [0; TILE];
    for level in levels {
        for batch in level.chunks(TILE) {
            for (i, &n) in batch.iter().enumerate() {
                let kids = n.kids();
                if kids.len() > 3 {
                    // Variadic records and binders are opaque. Their individual
                    // operands are still roots of the product.
                    for c in n.children() {
                        exposed[c] |= flags[c] & CUT;
                    }
                }
                words.set(i, if kids.len() > 3 { OPEN } else { seed(n.get()) });
                for port in 0..3 {
                    let arg = kids.get(port).map_or(0, |&child| flags[child]);
                    words.set((port + 1) * TILE + i, arg);
                }
            }
            PASS.program
                .with_inputs(&[PASS.input.snapshot(&words)])
                .collapse_int_rows(PlaneRegion::rows(TILE, 0, 1), &mut result, TILE);
            for (&n, &out) in batch.iter().zip(&result) {
                flags[n] = out & 0xff;
                for (child, offset) in n.children().zip([8, 16, 24]) {
                    exposed[child] |= (out >> offset) & CUT;
                }
            }
        }
    }
    for &r in roots {
        exposed[a.at(r)] |= flags[a.at(r)] & CUT;
    }
    let mut closed = BTreeSet::new();
    let mut samples = BTreeSet::new();
    for n in dag.iter().filter(|n| exposed[*n] != 0) {
        if exposed[n] & CLOSED != 0 {
            closed.insert(a.id_of(n));
        }
        if exposed[n] & (SURFACE | PROFILE) != 0 {
            samples.insert(a.id_of(n));
        }
    }
    (closed, samples)
}

/// A piecewise continuous producer can use the smooth reconstruction only
/// inside one piece. Compare the exact floor tuple at the query and the
/// clamped texel centers. Otherwise the original formula owns this pixel.
pub(super) fn guard(local: &Kernel, read: Kernel, bounds: [[i64; 2]; 2]) -> Kernel {
    let mut a = ExprArena::new();
    let root = a.splice_term(local.term());
    let labels: Vec<_> = a
        .at(root)
        .descendants()
        .filter(|n| n.kind() == OpKind::Floor)
        .map(|n| a.id_of(n))
        .collect();
    if labels.is_empty() {
        return read;
    }
    let mut agreement = None::<ExprId>;
    let zero = a.push_const(0.);
    let one = a.push_const(1.);
    let port = [a.push_var(0), a.push_var(1)];
    let taps = [0, 1].map(|axis| {
        let [first, last] = bounds[axis];
        let offset = a.push_const(first as f32 + 0.5);
        let q = a.push_binary(OpKind::Sub, port[axis], offset);
        let lo = a.push_unary(OpKind::Floor, q);
        let hi = a.push_binary(OpKind::Add, lo, one);
        let end = a.push_const((last - first) as f32);
        [lo, hi].map(|i| {
            let i = a.push_binary(OpKind::Max, i, zero);
            let i = a.push_binary(OpKind::Min, i, end);
            a.push_binary(OpKind::Add, i, offset)
        })
    });
    for label in labels {
        for x in taps[0] {
            for y in taps[1] {
                let tap = a.warp(label, [x, y]);
                let same = a.push_binary(OpKind::Eq, label, tap);
                agreement = Some(match agreement {
                    None => same,
                    Some(prior) => a.push_binary(OpKind::BitAnd, prior, same),
                });
            }
        }
    }
    let sample = a.splice_term(read.term());
    let result = a.push_ternary(OpKind::If, agreement.expect("missing labels"), sample, root);
    Kernel::from_parts(a, result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Uniform;

    #[test]
    fn seams_keep_exact_labels_even_if_the_taps_agree_with_each_other() {
        // A narrow stripe contains the query but neither sample center.
        let x = Kernel::x();
        let stripe = x
            .sub(&Kernel::constant(1.))
            .abs()
            .add(&Kernel::constant(0.75))
            .min(&Kernel::constant(1.))
            .floor();
        let local = stripe.add(&Kernel::y());
        let reader = guard(&local, Kernel::constant(42.), [[-1, 4]; 2]);
        let program = Manifold::compile(&reader, [4, 4]);
        assert_eq!(program.eval_at(1., 1.), 1.);
        assert_eq!(program.eval_at(2., 1.), 42.);
    }

    #[test]
    fn local_product_includes_partial_highlights_and_preserves_seams() {
        let t = Uniform::new(0.).kernel();
        let u = Kernel::x().add(&t.sin());
        let v = Kernel::y().sub(&u.add(&t).cos());
        let label = v.floor();
        let edge = u.sub(&u.floor());
        let grain = label.sin().mul(&edge);
        let height = u.mul(&Kernel::constant(0.01)).sin();
        let gloss = height.add(&t).cos();
        let moving = grain.mul(&gloss);
        let fade = height.mul(&v);
        let mut a = ExprArena::new();
        let [x, y, g, h, m, f] =
            [&u, &v, &grain, &height, &moving, &fade].map(|k| a.splice_term(k.term()));
        let (closed, smooth) = factor(&a, &[m, f], [x, y]);
        assert_eq!(closed, BTreeSet::from([g, h, f]));
        assert_eq!(smooth, BTreeSet::from([h, f]));
    }

    #[test]
    fn every_shared_edge_and_every_tile_gets_a_vote() {
        let mut a = ExprArena::new();
        let args = [a.push_var(0), a.push_var(1)];
        let xy = a.push_binary(OpKind::Add, args[0], args[1]);
        let time = a.splice_term(Uniform::new(0.).kernel().term());
        let mut expected = BTreeSet::new();
        let mut roots = Vec::new();
        for i in 0..2 * TILE + 1 {
            let offset = a.push_const((i + 1) as f32);
            let s = a.push_binary(OpKind::Mul, xy, offset);
            expected.insert(s);
            roots.push(a.push_ternary(OpKind::MulAdd, time, offset, s));
        }
        let (closed, smooth) = factor(&a, &roots, args);
        assert_eq!(closed, expected);
        assert_eq!(smooth, expected);
    }
}
