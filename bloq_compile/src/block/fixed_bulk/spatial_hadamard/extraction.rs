//! Five-slot ancilla couplings for a wall check.
use super::SLOTS;

/// Each entry gives the slot, control wire, and target wire of a CNOT.
pub(super) type AncillaSchedule = Vec<(usize, usize, usize)>;

/// Each arm drives its incident parity meters. All these CNOTs commute with
/// each other and with the controlled data Paulis, so disjoint pairs can share a slot.
///
/// An arm touches at most two data sites and one link on each spatial axis.
/// At most three slots are busy on the arm and one on the link, so the
/// latest free slot always exists.
pub(super) fn parity_meter(
    data: &[u8],
    edges: impl ExactSizeIterator<Item = [usize; 2]>,
) -> Option<AncillaSchedule> {
    let mut busy = data.to_vec();
    busy.resize(data.len() + edges.len(), 0);
    let mut gates = Vec::with_capacity(2 * edges.len());
    for (edge, endpoints) in edges.enumerate() {
        let link = data.len() + edge;
        for arm in endpoints {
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
    let link = 2;
    Some(vec![
        (0, link, early),
        (1, link, late),
        (3, link, early),
        (4, link, late),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corner_links_avoid_data_and_each_other() {
        let edges = [[0, 1], [1, 2], [2, 3]];
        for data in [vec![0b00011; 3], vec![0b11000, 0b01010, 0b00101, 0b00011]] {
            let n = data.len();
            let gates = parity_meter(&data, edges[..n - 1].iter().copied()).unwrap();
            let mut busy = data;
            busy.resize(2 * n - 1, 0);
            assert_eq!(gates.len(), 2 * (n - 1));
            for (slot, arm, link) in gates {
                assert!(slot < SLOTS);
                assert_eq!((busy[arm] | busy[link]) & (1 << slot), 0);
                busy[arm] |= 1 << slot;
                busy[link] |= 1 << slot;
            }
        }
    }
}
