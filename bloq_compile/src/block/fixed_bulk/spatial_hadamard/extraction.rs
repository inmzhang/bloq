//! Five-slot ancilla couplings for a wall check.
use super::super::mixed_seam::{LINK, SLOTS};

/// Each entry gives the slot, control wire, and target wire of a CNOT.
pub(super) type AncillaSchedule = Vec<(usize, usize, usize)>;

/// Each arm drives its incident parity meters. All these CNOTs commute with
/// each other and with the controlled data Paulis, so disjoint pairs can share a slot.
pub(super) fn parity_meter(data: &[u8], edges: &[[usize; 2]]) -> Option<AncillaSchedule> {
    let mut busy = data.to_vec();
    busy.resize(data.len() + edges.len(), 0);
    let mut gates = Vec::with_capacity(2 * edges.len());
    for (edge, endpoints) in edges.iter().enumerate() {
        let link = data.len() + edge;
        for &arm in endpoints {
            let occupied = busy[arm] | busy[link];
            let slot = (0..SLOTS).rev().find(|t| occupied & (1 << t) == 0)?;
            gates.push((slot, arm, link));
            busy[arm] |= 1 << slot;
            busy[link] |= 1 << slot;
        }
    }
    Some(gates)
}

/// A protected arm needs a fanout, two data couplings, then an uncompute.
/// Stagger the two windows by one slot to share the link. Both Z flags then
/// live on their respective arms and the link alone carries the X syndrome.
pub(super) fn flagged(data: &[u8]) -> Option<AncillaSchedule> {
    let (early, late) = match data {
        [0b00110, 0b01100] => (0, 1),
        [0b01100, 0b00110] => (1, 0),
        _ => return None,
    };
    Some(vec![
        (0, LINK, early),
        (1, LINK, late),
        (3, LINK, early),
        (4, LINK, late),
    ])
}
