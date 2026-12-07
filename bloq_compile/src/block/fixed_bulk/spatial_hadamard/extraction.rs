//! Five-slot ancilla couplings for a wall check.
use super::super::mixed_seam::{LINK, SLOTS};

/// Each entry gives the slot, control wire, and target wire of a CNOT.
pub(super) type AncillaSchedule = Vec<(usize, usize, usize)>;

/// Each arm drives its incident parity meters. All these CNOTs commute with
/// each other and with the controlled data Paulis, so disjoint pairs can share a slot.
///
/// In fixed-bulk layout (block stride `2d + 2`), each physical arm ancilla can
/// touch at most one X-axis wall and one Y-axis wall, so every arm has link
/// degree `<= 2` and `<= 2` data couplings (`<= 3` excluded slots before any
/// link gate, leaving at least one of the 5 slots free). Under this geometric
/// bound, latest-slot greedy packing is complete; the debug assertion guards
/// that invariant if the junction geometry is ever generalized.
pub(super) fn parity_meter(data: &[u8], edges: &[[usize; 2]]) -> Option<AncillaSchedule> {
    if cfg!(debug_assertions) {
        let mut degree = vec![0usize; data.len()];
        for &[a, b] in edges {
            degree[a] += 1;
            degree[b] += 1;
        }
        debug_assert!(
            degree.iter().all(|&deg| deg <= 2),
            "fixed-bulk parity_meter assumes arm degree <= 2, got {degree:?}"
        );
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parity_meter_packs_all_degree_two_chain_corner_shapes() {
        // Three-arm elbow / four-arm corner chain (each arm has <= 2 data gates
        // and <= 2 incident tree links): greedy latest-slot packing succeeds.
        for data in [[0b00011, 0b00011, 0b00011], [0b11000, 0b01010, 0b00101]] {
            let schedule = parity_meter(&data, &[[0, 1], [1, 2]])
                .expect("degree-<=2 three-arm tree packs in five slots");
            assert_eq!(schedule.len(), 4);
        }
        let four_arm = parity_meter(
            &[0b00001, 0b00010, 0b00100, 0b01000],
            &[[0, 1], [1, 2], [2, 3]],
        )
        .expect("degree-<=2 four-arm chain packs in five slots");
        assert_eq!(four_arm.len(), 6);
    }
}
