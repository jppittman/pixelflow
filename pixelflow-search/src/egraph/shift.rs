//! A shift's place in the e-graph: which way it moves the bits, and how the
//! arena's spelling of it is read.
//!
//! A shift is an operator with a parameter, not a binary operation: its count
//! is a [`ShiftCount`] that no rule may rewrite, no class holds, and nothing
//! repairs after extraction. The arena spells the count as a `Const` operand
//! (`Shl(x, Const)`), and that spelling is where the count can be anything an
//! `f32` can be. [`spelled`] checks the spelling, so a node built from it is
//! already a valid shift.

use pixelflow_ir::{ExprData, Lit, Node, OpKind, ShiftCount};

/// Which way a shift moves the bits of a word, and what it fills with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ShiftDirection {
    /// Toward the high bits: [`OpKind::Shl`].
    Left,
    /// Toward the low bits, zeros shifted in: [`OpKind::Shr`].
    Right,
    /// Toward the low bits, the sign bit shifted in: [`OpKind::Sar`].
    SignedRight,
}

impl ShiftDirection {
    /// The direction `op` shifts in, if it is a shift.
    #[must_use]
    pub fn of(op: OpKind) -> Option<Self> {
        match op {
            OpKind::Shl => Some(Self::Left),
            OpKind::Shr => Some(Self::Right),
            OpKind::Sar => Some(Self::SignedRight),
            _ => None,
        }
    }

    /// The operation this direction names.
    #[must_use]
    pub fn op(self) -> OpKind {
        match self {
            Self::Left => OpKind::Shl,
            Self::Right => OpKind::Shr,
            Self::SignedRight => OpKind::Sar,
        }
    }
}

#[cfg(test)]
impl ShiftDirection {
    /// Every direction, for a test that must cover each.
    pub(crate) const ALL: [Self; 3] = [Self::Left, Self::Right, Self::SignedRight];
}

/// The operand and count of the shift at `n` as a term spells it,
/// `Shl(x, Const)`: the operand's node, and the count the second child's
/// literal names. `None` if that child is not a `Const` holding a valid
/// [`ShiftCount`].
///
/// The one reading of the spelling, for everything that carries a term into a
/// graph: the count is read here and never visited, so no class is made for
/// it.
pub(crate) fn spelled(n: Node<'_, ExprData>) -> Option<(Node<'_, ExprData>, ShiftCount)> {
    let mut children = n.children();
    let (operand, count) = (children.next()?, children.next()?);
    let ExprData::Const(Lit::Real(literal)) = *count.get() else {
        return None;
    };
    Some((operand, ShiftCount::from_literal(literal)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the shifts have a direction, and each names its own op.
    #[test]
    fn a_direction_names_its_op_and_only_shifts_have_one() {
        for direction in ShiftDirection::ALL {
            assert_eq!(ShiftDirection::of(direction.op()), Some(direction));
        }
        assert_eq!(ShiftDirection::of(OpKind::Add), None);
        assert_eq!(ShiftDirection::of(OpKind::Const), None);
    }
}
