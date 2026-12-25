//! A bounded rank-two experiment in real expression algebra. The journal
//! is always enabled in this crate. The production optimizer is used
//! only by the optional timing experiment after discovery.
#[path = "separation/callers.rs"]
mod callers;
use pixelflow_ir::{ExprData, Kernel as K, Node, OpKind, Variance};
use pixelflow_search::math::separation::{LIMITS, Refusal, discover};

fn commutative(a: Node<'_, ExprData>, b: Node<'_, ExprData>) -> bool {
    if a.get() != b.get() || a.child_count() != b.child_count() {
        return false;
    }
    if a.children()
        .zip(b.children())
        .all(|(x, y)| commutative(x, y))
    {
        return true;
    }
    matches!(a.get(), ExprData::Op(OpKind::Add | OpKind::Mul))
        && a.children()
            .zip(b.children().rev())
            .all(|(x, y)| commutative(x, y))
}

#[test]
fn discover_before_consulting_the_oracle() {
    let x = K::x();
    let y = K::y();
    let input = x.add(&y).sin();
    // Neither proof has access to the expected formula.
    let a = discover(&input, LIMITS).expect("direct certificate");
    let b = discover(&input.by_ref(), LIMITS).expect("named certificate");
    println!("both certificates emitted, consulting the test oracle now");
    let oracle = x.sin().mul(&y.cos()).add(&x.cos().mul(&y.sin()));
    for proof in [a, b] {
        println!(
            "J[{},:] = -J[{},:] globally. {} audited applications of AddNeg involution. Minor {:?}. Inverse {:?}.",
            proof.rows.0, proof.rows.1, proof.applications, proof.anchor, proof.inverse
        );
        let show = |k: &K| {
            let mut a = pixelflow_ir::ExprArena::new();
            let r = a.splice_term(k.term());
            a.display(r).to_string()
        };
        println!(
            "U = {:?}, V = {:?}, U A^-1 V = {}",
            proof.u.each_ref().map(show),
            proof.v.each_ref().map(show),
            show(&proof.reconstructed)
        );
        assert!(proof.applications > 0);
        assert_eq!(proof.rows, (2, 0));
        assert_eq!(proof.anchor, [[0, 1], [1, 0]]);
        assert_eq!(proof.inverse, proof.anchor);
        for value in proof.u {
            assert_eq!(value.root().variance(), Variance::X);
        }
        for value in proof.v.into_iter().chain(proof.basis) {
            assert_eq!(value.root().variance(), Variance::Y);
        }
        assert!(commutative(proof.reconstructed.root(), oracle.root()));
    }
}

#[test]
fn controls() {
    let x = K::x();
    let y = K::y();
    let cube = |v: &K| v.mul(v).mul(v);
    let expected = [[1, 0, 0], [0, 1, 0], [0, 0, 2]];
    let cases = [
        (
            x.mul(&y).exp(),
            LIMITS,
            Refusal::RankAtLeastThree(expected, 2),
        ),
        // A nonsingular 2x2 minor and a zero 3x3 determinant at ONE
        // point still do not prove a global row relation.
        (
            K::constant(1.)
                .add(&x.mul(&y))
                .add(&cube(&x).mul(&cube(&y))),
            LIMITS,
            Refusal::UnknownRelation,
        ),
        (cube(&x).mul(&cube(&y)), LIMITS, Refusal::UnknownAnchor),
        (
            x.add(&y).floor(),
            LIMITS,
            Refusal::NonAnalyticOrUnsupported(OpKind::Floor),
        ),
        (
            x.add(&y).sin(),
            pixelflow_search::egraph::native::Limits {
                applications: Some(0),
                ..LIMITS
            },
            Refusal::UnknownBudget,
        ),
        (
            x.add(&y).sin(),
            pixelflow_search::egraph::native::Limits {
                minted: 2,
                ..LIMITS
            },
            Refusal::UnknownBudget,
        ),
    ];
    for (f, limits, expected) in cases {
        let Err(reason) = discover(&f, limits) else {
            panic!("unexpected certificate for {expected:?}")
        };
        println!("control = {reason:?}");
        assert_eq!(reason, expected);
    }
}
