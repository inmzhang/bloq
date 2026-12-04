//! Ancilla circuits shared by the static wall and the retiring wall. Wires
//! 0 and 1 are the two check arms. Wire 2 is the link between them.
use bloq_graph::Basis;

pub(super) const SLOTS: usize = 5;
pub(super) const LINK: usize = 2;

/// Arm 0 carries the parity-meter byproduct on all its data couplings.
/// On the flagged color its flag folds into the adjacent wall detector.
/// Arm 1 uses a last-site frame and folds into the interior detector.
pub(super) const SEAM_ARM: usize = 0;

#[derive(Clone, Copy)]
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
