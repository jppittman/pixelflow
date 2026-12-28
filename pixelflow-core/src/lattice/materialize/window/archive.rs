//! Retain the already projected demand program. Rebuilding it would
//! require a linked source graph on every receiving host.
use super::{Fixed, Interval, Lit, OpKind, Step, Window};
use crate::lattice::manifold::archive::{Archive, Loader};

impl Window {
    pub(crate) fn write(&self, w: &mut Archive) {
        w.word(self.nodes);
        w.slots(&self.slots);
        w.word(self.fixed.len());
        for &(id, f) in &self.fixed {
            w.word(id);
            match f {
                Fixed::Const(Lit::Real(x)) => {
                    w.word(0);
                    w.bits(x.to_bits())
                }
                Fixed::Const(Lit::Int(x)) => {
                    w.word(1);
                    w.bits(x as u32)
                }
                Fixed::Const(Lit::Mask(x)) => {
                    w.word(2);
                    w.word(x.into())
                }
                Fixed::Uniform(i) => {
                    w.word(3);
                    w.word(i)
                }
                Fixed::Unary(op, x) => {
                    w.word(4);
                    w.op(op);
                    w.word(x)
                }
                Fixed::Binary(op, x, y) => {
                    w.word(5);
                    w.op(op);
                    w.word(x);
                    w.word(y)
                }
                Fixed::Ternary(op, x, y, z) => {
                    w.word(6);
                    w.op(op);
                    w.word(x);
                    w.word(y);
                    w.word(z)
                }
                Fixed::Opaque => w.word(7),
            }
        }
        w.word(self.moving.len());
        for &(id, ref step) in &self.moving {
            w.word(id);
            match *step {
                Step::X => w.word(0),
                Step::Y => w.word(1),
                Step::Binary(op, x, y) => {
                    w.word(2);
                    w.op(op);
                    w.word(x);
                    w.word(y)
                }
                Step::Floor(x) => {
                    w.word(3);
                    w.word(x)
                }
                Step::Neg(x) => {
                    w.word(4);
                    w.word(x)
                }
                Step::Compound(OpKind::MulAdd, [x, y, z]) => {
                    w.word(5);
                    w.word(x);
                    w.word(y);
                    w.word(z)
                }
                Step::Compound(op, [x, y, z]) => {
                    w.word(6);
                    w.op(op);
                    w.word(x);
                    w.word(y);
                    w.word(z)
                }
            }
        }
        w.word(self.tests.len());
        for &(id, range) in &self.tests {
            w.word(id);
            for end in range.endpoints().expect("demand requires finite bounds") {
                w.bits(end.to_bits())
            }
        }
        w.word(self.reads.len());
        for &[x, y] in &self.reads {
            w.word(x);
            w.word(y)
        }
    }
    pub(crate) fn read(r: &mut Loader<'_>) -> Self {
        let nodes = r.word();
        let slots = r.slots();
        let fixed = (0..r.word())
            .map(|_| {
                (
                    r.word(),
                    match r.word() {
                        0 => Fixed::Const(Lit::Real(f32::from_bits(r.bits()))),
                        1 => Fixed::Const(Lit::Int(r.bits() as i32)),
                        2 => Fixed::Const(Lit::Mask(match r.word() {
                            0 => false,
                            1 => true,
                            _ => panic!("invalid mask"),
                        })),
                        3 => Fixed::Uniform(r.word()),
                        4 => Fixed::Unary(r.op(), r.word()),
                        5 => Fixed::Binary(r.op(), r.word(), r.word()),
                        6 => Fixed::Ternary(r.op(), r.word(), r.word(), r.word()),
                        7 => Fixed::Opaque,
                        tag => panic!("invalid fixed demand opcode {tag}"),
                    },
                )
            })
            .collect();
        let moving = (0..r.word())
            .map(|_| {
                (
                    r.word(),
                    match r.word() {
                        0 => Step::X,
                        1 => Step::Y,
                        2 => Step::Binary(r.op(), r.word(), r.word()),
                        3 => Step::Floor(r.word()),
                        4 => Step::Neg(r.word()),
                        5 => Step::Compound(OpKind::MulAdd, [r.word(), r.word(), r.word()]),
                        6 => Step::Compound(r.op(), [r.word(), r.word(), r.word()]),
                        tag => panic!("invalid spatial demand opcode {tag}"),
                    },
                )
            })
            .collect();
        let tests = (0..r.word())
            .map(|_| {
                let pos = r.word();
                let a = Interval::point(f32::from_bits(r.bits()));
                let b = Interval::point(f32::from_bits(r.bits()));
                (pos, a.hull(b))
            })
            .collect();
        let reads = (0..r.word()).map(|_| [r.word(), r.word()]).collect();
        Self {
            fixed,
            moving,
            slots,
            nodes,
            tests,
            reads,
        }
    }
}

#[test]
fn archive_retains_spatial_tests_and_fixed_bindings() {
    let src = Window {
        fixed: alloc::vec![
            (0, Fixed::Const(Lit::Real(-0.25))),
            (1, Fixed::Uniform(2)),
            (2, Fixed::Binary(OpKind::Add, 0, 1))
        ],
        moving: alloc::vec![
            (3, Step::X),
            (4, Step::Compound(OpKind::MulAdd, [2, 3, 0])),
            (5, Step::Compound(OpKind::NegMulAdd, [2, 3, 0])),
        ],
        nodes: 6,
        slots: alloc::vec![1, 2, 4],
        tests: alloc::vec![(4, Interval::point(-3.).hull(Interval::point(11.)))],
        reads: alloc::vec![[4, 3]],
    };
    let mut w = Archive::default();
    src.write(&mut w);
    let bytes = w.take_layout();
    let (tables, code) = w.finish();
    assert!(Loader::tables(&tables).is_empty());
    assert!(code.is_empty());
    // SAFETY: data is the original output above and contains no executable code.
    let mut r = unsafe { Loader::new(&bytes, &[], &|_, _| panic!("unexpected machine entry")) };
    assert_eq!(src, Window::read(&mut r));
    r.finish();
}
