//! Five-slot mixed-basis checks shared by Hadamard walls and moving Y seams.
//! Arms are numbered first, followed by the links joining them.
use bloq_circuit::GateType;
use bloq_graph::Basis;
use std::ops::Range;

pub(super) const SLOTS: usize = 5;
/// Link index for a two-arm check.
pub(super) const LINK: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Extraction {
    ParityMeter,
    FlaggedCat,
}

impl Extraction {
    /// X readouts give the syndrome. Z readouts give either parity-meter
    /// byproducts or the flags on the two arms of a cat.
    pub(super) fn syndrome_wires(self, arms: usize) -> Range<usize> {
        match self {
            Self::ParityMeter => 0..arms,
            Self::FlaggedCat => {
                debug_assert_eq!(arms, 2);
                LINK..LINK + 1
            }
        }
    }

    pub(super) fn wire_basis(self, arms: usize, wire: usize) -> Basis {
        if self.syndrome_wires(arms).contains(&wire) {
            Basis::X
        } else {
            Basis::Z
        }
    }
}

/// Slot, control and target for each link CNOT. The two arms start one
/// slot apart so each can visit both data sites before uncomputing.
pub(super) fn flagged_links(early: usize) -> [(usize, usize, usize); 4] {
    let late = 1 - early;
    [
        (0, LINK, early),
        (1, LINK, late),
        (3, LINK, early),
        (4, LINK, late),
    ]
}

pub(super) fn controlled_pauli(basis: Basis) -> GateType {
    match basis {
        Basis::X => GateType::CX,
        Basis::Z => GateType::CZ,
    }
}
