//! Local five-slot clock for plaquettes and mixed checks on Hadamard seams.
mod junction;
mod meter_first;
use super::extraction::{self, AncillaSchedule};
use super::{Extraction, Pipe, SLOTS, WallCheck};
use crate::FxMap;
use bloq_graph::{Basis, UDirection};
use glam::IVec2;
use smallvec::SmallVec;

/// A rotation fixes both the sweep diagonal and its time direction.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Sweep {
    Automatic,
    Transverse,
    Directed { mirror: bool, reverse: bool },
}

#[derive(Default)]
pub(super) struct Clock {
    data: Vec<IVec2>,
}

/// Visits in compact hook order, including gaps at missing corners.
pub(super) struct RimCheck {
    pub(super) center: IVec2,
    pub(super) basis: Basis,
    pub(super) events: SmallVec<[usize; 4]>,
    pub(super) slots: SmallVec<[u8; 4]>,
}

impl Clock {
    pub(super) fn add(&mut self, data: IVec2) -> usize {
        let id = self.data.len();
        self.data.push(data);
        id
    }

    pub(super) fn schedule<'a>(
        &self,
        seams: &[WallCheck],
        pipes: &[Pipe],
        plaquettes: impl Iterator<Item = &'a RimCheck>,
        distance: u32,
        sweep: Sweep,
        members: &[super::Member<'_>],
    ) -> Result<(Vec<usize>, Vec<AncillaSchedule>), crate::CompileError> {
        let plaquettes: Vec<_> = plaquettes.collect();
        let mut times = vec![0; self.data.len()];
        let pos = members[0].block.pos();
        if let Some(frame) = meter_first::Frame::new(members, pipes, seams) {
            let schedules = frame.place(&plaquettes, seams, &self.data, &mut times);
            if !valid(&plaquettes, seams, &self.data, &times) {
                return Err(crate::CompileError::SpatialWallSchedule { pos });
            }
            return Ok((times, schedules));
        }
        if !matches!(sweep, Sweep::Directed { .. })
            && strip(&plaquettes, seams, pipes, &self.data, &mut times)
            && let Some(schedules) = finish(&plaquettes, seams, &self.data, &times)
        {
            return Ok((times, schedules));
        }
        let schedules = junction::place(
            &plaquettes,
            seams,
            &self.data,
            &mut times,
            distance == 3,
            sweep,
            pos,
        )?;
        Ok((times, schedules))
    }
}

/// A clock is complete only if the data orders agree and both flag
/// windows fit on their common link.
fn finish(
    plaquettes: &[&RimCheck],
    seams: &[WallCheck],
    data: &[IVec2],
    times: &[usize],
) -> Option<Vec<AncillaSchedule>> {
    if !valid(plaquettes, seams, data, times) {
        return None;
    }
    seams
        .iter()
        .map(|seam| {
            let masks: SmallVec<[u8; 4]> = seam
                .arms
                .iter()
                .map(|arm| {
                    arm.events
                        .iter()
                        .fold(0u8, |mask, &e| mask | (1 << times[e]))
                })
                .collect();
            match seam.extraction {
                Extraction::FlaggedCat => extraction::flagged(&masks),
                Extraction::ParityMeter => {
                    extraction::parity_meter(&masks, seam.links.iter().map(|m| m.endpoints))
                }
            }
        })
        .collect()
}

/// Inspect the completed clock once. A reversed pair of opposite-basis
/// visits contributes a phase between meters. Count it for the whole check,
/// including contacts on different arms of a turn.
fn valid(plaquettes: &[&RimCheck], seams: &[WallCheck], data: &[IVec2], times: &[usize]) -> bool {
    let mut sites = FxMap::<IVec2, SmallVec<[(usize, Basis, usize); 4]>>::default();
    let mut parity = FxMap::<(usize, usize), bool>::default();
    let mut visit = |check: usize, basis: Basis, events: &[usize]| {
        let mut busy = 0u8;
        for &event in events {
            let slot = times[event];
            if busy & (1 << slot) != 0 {
                return false;
            }
            busy |= 1 << slot;
            let site = sites.entry(data[event]).or_default();
            for &(other, color, prev) in site.iter() {
                if prev == slot {
                    return false;
                }
                if color != basis && prev > slot {
                    *parity.entry((other, check)).or_default() ^= true;
                }
            }
            site.push((check, basis, slot));
        }
        true
    };
    // The last pair of a full check must still lie along its compact
    // hook axis, even when a narrow junction reverses the sweep.
    let hook_preserved = |c: &RimCheck| {
        let &[a, b, c, d] = c.events.as_slice() else {
            return true;
        };
        times[a].max(times[b]) < times[c].min(times[d])
            || times[c].max(times[d]) < times[a].min(times[b])
    };
    plaquettes
        .iter()
        .enumerate()
        .all(|(i, c)| hook_preserved(c) && visit(i, c.basis, &c.events))
        && seams.iter().enumerate().all(|(i, s)| {
            s.arms
                .iter()
                .all(|arm| visit(plaquettes.len() + i, arm.basis, &arm.events))
        })
        && !parity.values().any(|&odd| odd)
}

/// The straight-wall clock extends through an elbow by treating the shared
/// corner as a single end. Data on each arm run north to south or west to east.
/// The west arm of an X pipe and the north arm of a Y pipe start first.
fn strip(
    plaquettes: &[&RimCheck],
    seams: &[WallCheck],
    pipes: &[Pipe],
    data: &[IVec2],
    times: &mut [usize],
) -> bool {
    // An end shares its data with the last full parity check. Identify that
    // check by incidence, independent of the patch origin or distance.
    let mut ends = FxMap::default();
    for seam in seams {
        if !seam.arms.iter().all(|arm| arm.events.len() == 1) {
            continue;
        }
        let key = pipes[seam.owner].key;
        let along_x = key.axis == UDirection::X;
        let early = usize::from(!along_x);
        let at_finish = along_x != (key.boundary_basis == Basis::X);
        for (i, arm) in seam.arms.iter().enumerate() {
            let slot = match seam.arms.len() {
                2 if at_finish && i != early => 1,
                3 if seam.links.iter().all(|m| m.endpoints.contains(&i)) => 0,
                2 | 3 => 2,
                _ => return false,
            };
            times[arm.events[0]] = slot;
            ends.insert(arm.data[0], slot);
        }
    }

    for seam in seams {
        if seam.arms.iter().all(|arm| arm.events.len() == 1) {
            continue;
        }
        let [first, second] = seam.arms.as_slice() else {
            return false;
        };
        let ([a, b], [c, d]) = (first.events.as_slice(), second.events.as_slice()) else {
            return false;
        };
        let (early, late) = match pipes[seam.owner].key.axis {
            UDirection::X => ([*a, *b], [*c, *d]),
            UDirection::Y => ([*c, *d], [*a, *b]),
            UDirection::Z => return false,
        };
        let [u, v] = early.map(|event| ends.get(&data[event]).copied());
        let slots = match (seam.extraction, u, v) {
            (Extraction::FlaggedCat, _, _) => [1, 2, 2, 3],
            (_, None, None) => [0, 3, 2, 4],
            (_, Some(0), None) => [1, 3, 3, 4],
            (_, Some(_), None) => [3, 4, 3, 4],
            (_, None, Some(_)) => [3, 4, 4, 3],
            _ => return false,
        };
        for (event, slot) in early.into_iter().chain(late).zip(slots) {
            times[event] = slot;
        }
    }

    // Preserve compact hook order. Full plaquettes take the first available
    // slot. Shortened plaquettes prefer their original gaps around those visits.
    let mut busy = FxMap::<IVec2, u8>::default();
    for seam in seams {
        for arm in &seam.arms {
            for &event in &arm.events {
                *busy.entry(data[event]).or_default() |= 1 << times[event];
            }
        }
    }
    for full in [true, false] {
        for plaquette in plaquettes.iter().filter(|c| (c.events.len() == 4) == full) {
            let mut next = 0;
            for (&event, &preferred) in plaquette.events.iter().zip(&plaquette.slots) {
                let occupied = busy.entry(data[event]).or_default();
                let Some(slot) = (next..SLOTS)
                    .filter(|t| *occupied & (1 << t) == 0)
                    .min_by_key(|t| t.abs_diff(usize::from(preferred)))
                else {
                    return false;
                };
                times[event] = slot;
                *occupied |= 1 << slot;
                next = slot + 1;
            }
        }
    }
    true
}
