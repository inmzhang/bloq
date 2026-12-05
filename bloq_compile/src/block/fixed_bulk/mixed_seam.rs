//! Shared two-arm ancilla layout for mixed X|Z domain-wall checks.
//! Wires 0 and 1 are the two check arms; wire 2 is the link between them.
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
}

impl TwoArmCheck {
    pub(super) fn reset_basis(self, wire: usize) -> Basis {
        match (self, wire == LINK) {
            (Self::ParityMeter, false) => Basis::X,
            (Self::ParityMeter, true) => Basis::Z,
        }
    }

    /// Nominal link CNOT order for the commuting two-CNOT parity meter.
    pub(super) fn cx(self) -> &'static [(usize, usize)] {
        match self {
            Self::ParityMeter => &[(0, LINK), (1, LINK)],
        }
    }
}
