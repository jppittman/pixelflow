//! Denotation of the representation boundary. Strip the high bits of
//! range-proven words. The packed compiler derives the sample order,
//! the inverse and instruction alternatives from this single matrix.
use super::Op;
use crate::codegen::packed::register_map::{BITS, Compiler, Matrix};

pub(super) const HALF: usize = u16::BITS as usize;
const WORD: usize = u32::BITS as usize;
pub(super) const SAMPLES: usize = BITS / HALF;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Route {
    pub order: [usize; SAMPLES],
    pub enter: Op,
    pub exit: [Op; 2],
    pub with_constant: bool,
}

pub(crate) fn compile(dictionary: impl IntoIterator<Item = (Op, Matrix)>) -> Vec<Route> {
    let compress = Matrix::new(|dst| Some(dst / HALF * WORD + dst % HALF));
    Compiler::new(dictionary)
        .factor(&compress, HALF, Op::Tables)
        .into_iter()
        .map(|(enter, exit, with_constant, order)| Route {
            order: order.try_into().expect("one slot per sample"),
            enter,
            exit,
            with_constant,
        })
        .collect()
}
