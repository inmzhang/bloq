//! Local extraction schedules on the bipartite graph of wall arms and seam links.
use super::super::mixed_seam::LINK;
use super::{Basis, SLOTS};

#[derive(Clone, Copy)]
pub(super) enum Readout {
    /// The X product of the arms. Each link measures the relative Z parity.
    Meter,
    /// The link carries the syndrome and each arm supplies a deterministic flag.
    Flagged,
    /// The X product of the links. The direct leaf returns zero. The other
    /// leaf and hub both record the relative Z parity of the two initial links.
    Repeated {
        direct: usize,
        relative: usize,
        hub: usize,
    },
}

impl Readout {
    pub(super) fn basis(self, wire: usize, arms: usize) -> Basis {
        if matches!(self, Self::Meter) == (wire < arms) {
            Basis::X
        } else {
            Basis::Z
        }
    }
}

#[derive(Clone)]
pub(super) struct Extraction {
    pub readout: Readout,
    pub gates: [Vec<(usize, usize)>; SLOTS],
}

impl Extraction {
    fn new(readout: Readout) -> Self {
        Self {
            readout,
            gates: Default::default(),
        }
    }

    /// The meter CNOTs commute with one another and with all data gates.
    pub(super) fn meter(data: &[Vec<usize>], edges: &[[usize; 2]]) -> Option<Self> {
        let mut schedule = Self::new(Readout::Meter);
        for (e, arms) in edges.iter().enumerate() {
            let link = data.len() + e;
            for &arm in arms {
                let slot = (0..SLOTS).rev().find(|&t| {
                    !data[arm].contains(&t)
                        && schedule.gates[t]
                            .iter()
                            .all(|&(a, l)| a != arm && l != link)
                })?;
                schedule.gates[slot].push((arm, link));
            }
        }
        Some(schedule)
    }

    /// Each arm needs two data slots strictly between its fanout and uncompute.
    /// With five slots this fixes all four link CNOTs up to exchanging the arms.
    pub(super) fn flagged(data: &[Vec<usize>]) -> Option<Self> {
        for (first, second) in [(0, 1), (1, 0)] {
            if data[first] == [1, 2] && data[second] == [2, 3] {
                let mut schedule = Self::new(Readout::Flagged);
                for (slot, arm) in [(0, first), (1, second), (3, first), (4, second)] {
                    schedule.gates[slot].push((LINK, arm));
                }
                return Some(schedule);
            }
        }
        None
    }

    /// Start the two inward links in X with computational bits a,b. The hub
    /// copies a, drives its data, then XORs in b. Feeding that parity back to
    /// the second link changes b to a. Uncomputing the second leaf now writes
    /// a XOR b there too. Their equal Z readouts verify the random frame.
    pub(super) fn repeated(data: &[Vec<usize>], edges: &[[usize; 2]]) -> Option<Self> {
        let hub = *edges[0].iter().find(|i| edges[1].contains(i))?;
        if data[hub] != [1] {
            return None;
        }
        for (e, f) in [(0, 1), (1, 0)] {
            let direct = *edges[e].iter().find(|&&arm| arm != hub)?;
            let relative = *edges[f].iter().find(|&&arm| arm != hub)?;
            let direct_last = *data[direct].last()?;
            if data[direct][0] <= 1
                || direct_last >= 4
                || data[relative][0] == 0
                || *data[relative].last()? >= 4
            {
                continue;
            }
            let left = data.len() + e;
            let right = data.len() + f;
            let mut schedule = Self::new(Readout::Repeated {
                direct,
                relative,
                hub,
            });
            for (t, a, b) in [
                (0, left, hub),
                (2, right, hub),
                (3, hub, right),
                (0, right, relative),
                (4, right, relative),
                (1, left, direct),
                (direct_last + 1, left, direct),
            ] {
                schedule.gates[t].push((a, b));
            }
            return Some(schedule);
        }
        None
    }
}
