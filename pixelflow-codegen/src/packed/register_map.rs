//! Specialization of A X for a constant partial permutation A. A row may
//! select one bit or emit zero. A is a real packed GF(2) operand. It acts
//! on basis labels so a contraction produces selectors, including on hosts
//! where the target instruction set is unavailable.
use super::{PackedRows, Program};
use pixelflow_ir::arena::{BufferDecl, BufferIdentity};

const WORD: usize = u32::BITS as usize;
pub(crate) const BITS: usize = 128;
const INPUTS: usize = BITS * 2;
pub(crate) const BYTES: usize = BITS / 8;
pub(crate) type Mask = [u8; BYTES];
pub(crate) const ZERO_BYTE: u8 = 0x80;
pub(crate) type Wires = [Option<usize>; BITS];

/// A 128 by 256 constant left operand. Rows are destination bits.
/// Only the constructor can write the operand. The one-hot invariant is
/// necessary for distinct wire labels to be an exact symbolic evaluation.
pub(crate) struct Matrix([[u32; INPUTS / WORD]; BITS]);
impl Matrix {
    pub(crate) fn new(mut source: impl FnMut(usize) -> Option<usize>) -> Self {
        let mut rows = [[0; INPUTS / WORD]; BITS];
        for (i, row) in rows.iter_mut().enumerate() {
            if let Some(j) = source(i) {
                assert!(j < INPUTS, "source bit outside both registers");
                row[j / WORD] = 1 << (j % WORD);
            }
        }
        Self(rows)
    }
}

/// One lookup per contributing operand. The masks have disjoint support.
/// An unused operand needs neither a selector load nor a lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tables([Option<Mask>; 2]);

impl Tables {
    pub(crate) fn masks(self) -> [Option<Mask>; 2] {
        self.0
    }
    pub(crate) fn count(self) -> u64 {
        self.0.iter().flatten().count() as u64
    }

    fn synthesize(wires: &Wires) -> Option<Self> {
        let mut operands = [None; 2];
        for (j, byte) in wires.as_chunks::<8>().0.iter().enumerate() {
            if byte.iter().all(Option::is_none) {
                continue;
            }
            let first = byte[0]?;
            if first % 8 != 0
                || byte
                    .iter()
                    .enumerate()
                    .any(|(bit, &src)| src != Some(first + bit))
            {
                return None;
            }
            let selector = operands[first / BITS].get_or_insert([ZERO_BYTE; BYTES]);
            selector[j] = (first % BITS / 8) as u8;
        }
        // The zero map has no table inputs. Let the caller supply its
        // own zero primitive if it needs that map.
        operands
            .iter()
            .any(Option::is_some)
            .then_some(Self(operands))
    }
}

/// Compact, exact lowering of a product with a register-sized left operand.
pub(crate) struct Compiler<T> {
    contraction: Program,
    dictionary: Vec<(T, Wires)>,
}
impl<T: Copy> Compiler<T> {
    pub(crate) fn new(dictionary: impl IntoIterator<Item = (T, Matrix)>) -> Self {
        let decl = |height: usize, width: usize| BufferDecl {
            id: BufferIdentity::mint(),
            width: width.try_into().unwrap(),
            height: height.try_into().unwrap(),
        };
        let shape = PackedRows::new(decl(BITS, INPUTS / WORD), decl(INPUTS, 1))
            .expect("selector product dimensions");
        let mut compiler = Self {
            contraction: Program::compile(shape),
            dictionary: Vec::new(),
        };
        for (opcode, matrix) in dictionary {
            let image = compiler.image(&matrix);
            compiler.dictionary.push((opcode, image));
        }
        compiler
    }

    // Zero denotes an absent source. A X is the exact bit source map for
    // ALL values of X because each row of A has at most one set bit.
    fn image(&mut self, matrix: &Matrix) -> Wires {
        let labels: [u32; INPUTS] = core::array::from_fn(|i| (i + 1) as u32);
        let mut out = [0u32; BITS];
        self.contraction
            .execute([matrix.0.as_flattened(), &labels], &mut out)
            .expect("projection label contraction");
        out.map(|tag| (tag as usize).checked_sub(1))
    }

    /// Factor a projection around an elementwise computation. Reordering
    /// whole elements is legal iff every input uses the same order and
    /// every result uses its inverse. Derive that inverse by transposition.
    /// The second register of an exit is an optional broadcast element.
    pub(crate) fn factor(
        &mut self,
        projection: &Matrix,
        element: usize,
        table: fn(Tables) -> T,
    ) -> Vec<(T, [T; 2], bool, Vec<usize>)> {
        assert!(element >= 8 && element.is_power_of_two() && element <= BITS);
        let wanted = self.image(projection);
        let mut chosen = [false; INPUTS];
        for src in wanted {
            let i = src.expect("compression drops a payload bit");
            assert!(!chosen[i], "cannot invert a duplicated source bit");
            chosen[i] = true;
        }
        fn elements(w: &Wires, element: usize) -> Vec<&[Option<usize>]> {
            let mut sorted = w.chunks_exact(element).collect::<Vec<_>>();
            sorted.sort_unstable();
            sorted
        }
        let canonical = elements(&wanted, element);
        let mut orders = vec![wanted];
        // A byte product is independent of the order of the elements.
        // Search distinct permutations exposed by exact machine factors.
        // The canonical order covers the unconstrained all-table case.
        for (_, map) in &self.dictionary {
            if elements(map, element) == canonical && !orders.contains(map) {
                orders.push(*map);
            }
        }
        let mut plans = Vec::new();
        for order in orders {
            // The seed of a generated stream must have the same physical
            // placement as an actual compressed vector.
            let permutation: Vec<_> = order
                .chunks_exact(element)
                .map(|bits| {
                    wanted
                        .chunks_exact(element)
                        .position(|v| v == bits)
                        .expect("element is in the canonical projection")
                })
                .collect();
            let enter = self.lower(&Matrix::new(|i| order[i]), None, table);
            let mut inverse = [None; INPUTS];
            for (physical, source) in order.iter().enumerate() {
                inverse[source.expect("validated element order")] = Some(physical);
            }
            for fill in [false, true] {
                let broadcast = fill.then_some(element);
                let exits: [Vec<T>; 2] = core::array::from_fn(|j| {
                    let transpose = Matrix::new(|i| {
                        inverse[j * BITS + i].or_else(|| broadcast.map(|e| BITS + i % e))
                    });
                    self.lower(&transpose, broadcast, table)
                });
                for &before in &enter {
                    for &lo in &exits[0] {
                        for &hi in &exits[1] {
                            plans.push((before, [lo, hi], fill, permutation.clone()));
                        }
                    }
                }
            }
        }
        assert!(
            !plans.is_empty(),
            "target cannot implement the requested projection and inverse"
        );
        plans
    }

    /// Enumerate exact native substitutions and independently synthesize
    /// byte-index programs. A broadcast input aliases all its copies.
    fn lower(
        &mut self,
        matrix: &Matrix,
        broadcast: Option<usize>,
        table: fn(Tables) -> T,
    ) -> Vec<T> {
        let wanted = self.image(matrix);
        let alias = |wire: Option<usize>| {
            wire.map(|i| match broadcast {
                Some(bits) if i >= BITS => BITS + (i - BITS) % bits,
                _ => i,
            })
        };
        let mut found = Vec::new();
        for (opcode, source) in &self.dictionary {
            if source
                .iter()
                .copied()
                .map(alias)
                .eq(wanted.iter().copied().map(alias))
            {
                found.push(*opcode);
            }
        }
        if let Some(program) = Tables::synthesize(&wanted) {
            found.push(table(program));
        }
        found
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    // Model TBL's byte selection independently of the packed product.
    fn execute(t: Tables, a: [u8; BYTES], b: [u8; BYTES]) -> [u8; BYTES] {
        let mut dst = [0; BYTES];
        for (mask, src) in t.masks().into_iter().zip([a, b]) {
            if let Some(mask) = mask {
                for (v, index) in dst.iter_mut().zip(mask) {
                    if usize::from(index) < BYTES {
                        *v ^= src[usize::from(index)];
                    } else {
                        assert_eq!(index, ZERO_BYTE);
                    }
                }
            }
        }
        dst
    }

    #[test]
    fn empty_instruction_dictionary_reconstructs_every_payload_bit() {
        // Deliberately cross the register boundary in an irregular order.
        let order = [6, 1, 0, 5, 2, 7, 3, 4];
        let matrix = Matrix::new(|i| Some(order[i / 16] * 32 + i % 16));
        let mut compiler = Compiler::<Tables>::new([]);
        let plans = compiler.factor(&matrix, 16, core::convert::identity);
        assert_eq!(plans.len(), 2);
        for (enter, exit, fill, perm) in plans {
            assert_eq!(perm, (0..8).collect::<Vec<_>>());
            assert_eq!(enter.count(), 2);
            for bit in 0..INPUTS {
                let mut data = [0u8; 32];
                data[bit / 8] = 1 << (bit % 8);
                let compact = execute(
                    enter,
                    data[..BYTES].try_into().unwrap(),
                    data[BYTES..].try_into().unwrap(),
                );
                for (j, &lane) in order.iter().enumerate() {
                    assert_eq!(compact[j * 2..j * 2 + 2], data[lane * 4..lane * 4 + 2]);
                }
                let upper = [0x69u8, 0xa5].repeat(8).try_into().unwrap();
                for (batch, op) in exit.into_iter().enumerate() {
                    assert_eq!(op.count(), 1 + u64::from(fill));
                    let wide = execute(op, compact, upper);
                    for i in 0..BYTES {
                        let expected = if i % 4 < 2 {
                            data[batch * BYTES + i]
                        } else if fill {
                            upper[i]
                        } else {
                            0
                        };
                        assert_eq!(wide[i], expected, "{bit} -> {i} in {batch}");
                    }
                }
            }
        }
    }

    #[test]
    fn matrix_labels_are_exact_for_zeros_and_repeated_sources() {
        let source = |i: usize| (!i.is_multiple_of(7)).then_some((i % 19) * 13);
        let mut compiler = Compiler::<Tables>::new([]);
        let m = Matrix::new(source);
        assert_eq!(compiler.image(&m), core::array::from_fn(source));
        assert!(
            compiler.lower(&m, None, core::convert::identity).is_empty(),
            "sub-byte wiring cannot be guessed as a shuffle"
        );
    }

    #[test]
    #[should_panic(expected = "duplicated source")]
    fn compression_with_no_inverse_fails() {
        Compiler::<Tables>::new([]).factor(
            &Matrix::new(|i| Some(i % 16)),
            16,
            core::convert::identity,
        );
    }
}
