//! Mixed-basis checks use two arms (wires 0 and 1) and a link (wire 2).
use bloq_circuit::GateType;
use bloq_graph::Basis;

pub(super) const SLOTS: usize = 5;
pub(super) const LINK: usize = 2;

/// Couple the arm control to a data qubit in the given basis.
pub(super) fn controlled_pauli(basis: Basis) -> GateType {
    match basis {
        Basis::X => GateType::CX,
        Basis::Z => GateType::CZ,
    }
}

/// Each link in a multi-arm junction is a parity meter between two arms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum TwoArmCheck {
    ParityMeter,
    FlaggedCat,
}

impl TwoArmCheck {
    pub(super) fn reset_basis(self, wire: usize) -> Basis {
        match (self, wire == LINK) {
            (Self::ParityMeter, false) | (Self::FlaggedCat, true) => Basis::X,
            _ => Basis::Z,
        }
    }

    /// The nominal order on the link. Parity CNOTs commute with one
    /// another and with each arm's controlled data couplings. Flagged
    /// fanouts bracket the data couplings on their respective arms.
    pub(super) fn cx(self) -> &'static [(usize, usize)] {
        match self {
            Self::ParityMeter => &[(0, LINK), (1, LINK)],
            Self::FlaggedCat => &[(LINK, 0), (LINK, 1), (LINK, 0), (LINK, 1)],
        }
    }
}
