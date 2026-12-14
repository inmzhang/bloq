//! Sweep the component in the diagonal frame selected by its flagged turns.
use super::{AncillaSchedule, Extraction, FxMap, IVec2, RimCheck, Sweep, WallCheck};
use crate::CompileError;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cell {
    Empty,
    Horizontal,
    Vertical,
    Cut,
    Flag,
    Parity,
}

use Cell::*;

struct Arm<'a> {
    center: IVec2,
    visits: &'a [usize],
    cell: Cell,
    corners: u16,
}

impl Arm<'_> {
    fn set_slots(&self, mut slots: u16, times: &mut [usize]) -> Option<()> {
        for &event in self.visits.iter().rev() {
            times[event] = usize::from((slots % 10).checked_sub(1)?);
            slots /= 10;
        }
        (slots == 0).then_some(())
    }
}

const OFFSETS: [IVec2; 8] = [
    IVec2::X,
    IVec2::Y,
    IVec2::NEG_X,
    IVec2::NEG_Y,
    IVec2::new(1, 1),
    IVec2::new(-1, 1),
    IVec2::new(-1, -1),
    IVec2::new(1, -1),
];

/// Corner numbers are NW=1, NE=2, SW=3, SE=4. Read them in the
/// compact hook order on a plaquette and along the seam on an arm.
fn corners(center: IVec2, events: &[usize], data: &[IVec2]) -> u16 {
    events.iter().fold(0, |acc, &i| {
        let q = data[i];
        10 * acc + 1 + u16::from(q.x > center.x) + 2 * u16::from(q.y < center.y)
    })
}

pub(super) fn place(
    plaquettes: &[&RimCheck],
    seams: &[WallCheck],
    data: &[IVec2],
    times: &mut [usize],
    small: bool,
    mode: Sweep,
    pos: glam::IVec3,
) -> Result<Vec<AncillaSchedule>, CompileError> {
    let mut arms = Vec::new();
    for &plaquette in plaquettes {
        let corners = corners(plaquette.center, &plaquette.events, data);
        arms.push(Arm {
            center: plaquette.center,
            visits: &plaquette.events,
            cell: match corners {
                1234 => Horizontal,
                1324 => Vertical,
                _ => Cut,
            },
            corners,
        });
    }
    for seam in seams {
        for arm in &seam.arms {
            let (center, visits) = (arm.anc, arm.events.as_slice());
            arms.push(Arm {
                center,
                visits,
                cell: match seam.extraction {
                    Extraction::FlaggedCat => Flag,
                    Extraction::ParityMeter => Parity,
                },
                corners: corners(center, visits, data),
            });
        }
    }
    let sites: FxMap<_, _> = arms.iter().map(|a| (a.center, a)).collect();
    let neighbor = |a: &Arm, delta: IVec2| sites.get(&a.center.checked_add(delta * 2)?).copied();
    let contacts: FxMap<_, _> = arms
        .iter()
        .map(|a| {
            let ring = OFFSETS.map(|delta| {
                neighbor(a, delta)
                    .filter(|b| {
                        a.visits
                            .iter()
                            .any(|&e| b.visits.iter().any(|&f| data[e] == data[f]))
                    })
                    .map_or(Empty, |b| b.cell)
            });
            (a.center, ring)
        })
        .collect();
    let invalid = || CompileError::SpatialWallSchedule { pos };
    match mode {
        Sweep::Transverse => {
            for arm in &arms {
                transverse(arm.cell, arm.corners, contacts[&arm.center])
                    .and_then(|slots| arm.set_slots(slots, times))
                    .ok_or_else(invalid)?;
            }
        }
        Sweep::Directed { mirror, reverse } => {
            if let Some(center) = blocked(&arms, &contacts, small, mirror) {
                return Err(CompileError::SpatialHadamardRotationBlocked { center });
            }
            sweep(&arms, &contacts, data, times, mirror).ok_or_else(invalid)?;
            if reverse {
                for slot in times.iter_mut() {
                    *slot = super::SLOTS - 1 - *slot;
                }
            }
        }
        Sweep::Automatic => {
            let rising = blocked(&arms, &contacts, small, false);
            if let Some(rising) = rising
                && let Some(falling) = blocked(&arms, &contacts, small, true)
            {
                return Err(CompileError::SpatialHadamardCornerConflict { rising, falling });
            }
            sweep(&arms, &contacts, data, times, rising.is_some()).ok_or_else(invalid)?;
        }
    }
    super::finish(plaquettes, seams, data, times).ok_or_else(invalid)
}

type Contacts = FxMap<IVec2, [Cell; 8]>;

/// Read both slopes in the same frame. Reflect the directions and the
/// corners of each check together, keeping the hook axis unchanged.
fn neighbors(contacts: &Contacts, p: IVec2, mirror: bool) -> [Cell; 8] {
    let [e, n, w, s, ne, nw, sw, se] = contacts[&p];
    if mirror {
        [w, n, e, s, nw, ne, se, sw]
    } else {
        [e, n, w, s, ne, nw, sw, se]
    }
}

fn southwest(p: IVec2, mirror: bool) -> Option<IVec2> {
    p.checked_add(IVec2::new(if mirror { 2 } else { -2 }, -2))
}

/// Two flags on a rising diagonal both need slot 3 at their common site.
/// At d=3 two full checks can also carry a conflict from one flag to the
/// other. In the reflected frame the same two tests cover the other slope.
fn blocked(arms: &[Arm<'_>], contacts: &Contacts, small: bool, mirror: bool) -> Option<IVec2> {
    for arm in arms {
        let p = arm.center;
        let [e, n, _, _, ne, _, sw, _] = neighbors(contacts, p, mirror);
        if arm.cell == Flag && ne == Flag {
            return Some(p);
        }
        if small {
            let side = match (arm.cell, sw, e, n) {
                (Horizontal, Vertical, Flag, _) => 3, // south of the vertical check
                (Vertical, Horizontal, _, Flag) => 2, // west of the horizontal check
                _ => continue,
            };
            if neighbors(contacts, southwest(p, mirror)?, mirror)[side] == Flag {
                return Some(p);
            }
        }
    }
    None
}

/// Adjacent checks with opposite hook axes can both request slot 2 or
/// both request slot 4. Carry the shift one step northeast, then put a
/// terminating parity arm's inside visit in slot 3.
fn sweep(
    arms: &[Arm<'_>],
    contacts: &Contacts,
    data: &[IVec2],
    times: &mut [usize],
    mirror: bool,
) -> Option<()> {
    let near = |p| neighbors(contacts, p, mirror);
    let shifted = |p, cell| {
        let [_, _, w, s, ne, _, sw, _] = near(p);
        ne != Flag
            && match cell {
                Horizontal => w == Flag || (s == Flag && sw == Parity),
                Vertical => s == Flag || (w == Flag && sw == Parity),
                _ => false,
            }
    };
    let carry = |p, cell| {
        let sw = near(p)[6];
        matches!((cell, sw), (Horizontal, Vertical) | (Vertical, Horizontal))
            && southwest(p, mirror).is_some_and(|q| shifted(q, sw))
    };
    for arm in arms {
        let p = arm.center;
        let [e, n, _, _, ne, _, sw, _] = near(p);
        let follows = |hook| sw == hook && southwest(p, mirror).is_some_and(|q| carry(q, hook));
        let corner = |i: usize| {
            let q = data[i];
            usize::from((q.x > arm.center.x) ^ mirror) + 2 * usize::from(q.y < arm.center.y)
        };
        let support = arm.visits.iter().fold(0u8, |m, &i| m | 1 << corner(i));
        // Bits 0..3 and array entries are NW, NE, SW, SE.
        let slots: [usize; 4] = match (arm.cell, support) {
            (Horizontal, _) if ne == Flag => [1, 2, 4, 5],
            (Horizontal, _) if shifted(p, Horizontal) || carry(p, Horizontal) => [1, 2, 3, 5],
            (Horizontal, _) => [1, 3, 4, 5],
            (Vertical, _) if ne == Flag => [1, 4, 2, 5],
            (Vertical, _) if shifted(p, Vertical) || carry(p, Vertical) => [1, 4, 3, 5],
            (Vertical, _) | (Cut, 0b1011 | 0b1110) => [1, 3, 2, 5],
            (Flag, 0b0011) => [2, 3, 0, 0],
            (Flag, 0b0101) => [2, 0, 3, 0],
            (Flag, 0b1010) => [0, 3, 0, 4],
            (Flag, 0b1100) => [0, 0, 3, 4],
            (Parity, 0b0011) => [1, if e == Flag { 4 } else { 3 }, 0, 0],
            (Parity, 0b1010) => [0, if n == Flag { 2 } else { 3 }, 0, 5],
            (Parity, 1 | 2 | 4 | 8) => [1, 3, 2, 4],
            (Parity, 0b0101) if follows(Vertical) => [1, 0, 3, 0],
            (Parity, 0b1100) if follows(Horizontal) => [0, 0, 3, 5],
            (Cut | Parity, 0b0101) => [1, 0, 4, 0],
            (Cut | Parity, 0b1100) => [0, 0, 2, 5],
            // At a rotation boundary the full check to the northeast can
            // put its SW visit in the cut's usual slot (2 or 4). The cut
            // then takes the free middle slot on their shared data site.
            (Cut, 0b0011) if ne == Vertical => [1, 3, 0, 0],
            (Cut, 0b1010) if ne == Horizontal => [0, 3, 0, 5],
            (Cut, 0b0011 | 0b0111) => [1, 2, 4, 0],
            (Cut, 0b1010) => [0, 4, 0, 5],
            (Cut, 0b1101) => [1, 0, 2, 4],
            _ => return None,
        };
        for &event in arm.visits {
            times[event] = slots[corner(event)].checked_sub(1)?;
        }
    }
    Some(())
}

/// Open ends with an ordinary transverse arm can have three data sites.
/// Keep both flagged arms aligned, even at the last row. The padded bulk
/// sweep skips the middle slot where a west or south arm occupies it.
fn transverse(cell: Cell, corners: u16, near: [Cell; 8]) -> Option<u16> {
    let [e, n, w, s, _, _, sw, _] = near;
    Some(match (cell, corners) {
        (Horizontal | Vertical, _) if sw == Flag || w == Parity => 1245,
        (Horizontal, _) if e != Flag => 1235,
        (Vertical, _) if s == Parity => 1245,
        (Horizontal | Vertical, _) => 1345,
        (Cut | Parity, 12) => 14,
        (Cut, 13) => 12,
        (Cut, 24) => 24,
        (Cut, 34) if sw == Flag => 25,
        (Cut | Parity, 34) => 35,
        (Cut, 124) => 124,
        (Cut, 132) => 123,
        (Cut, 134) => 134,
        (Cut, 324) => 345,
        (Flag, 12 | 13) => 23,
        (Flag, 24 | 34) => 34,
        (Parity, 1) => 2,
        (Parity, 2 | 3) => 3,
        (Parity, 4) => 4,
        (Parity, 13) => 13,
        (Parity, 24) => match n {
            Flag => 25,
            Parity => 35,
            Cut => 54,
            _ => 45,
        },
        _ => return None,
    })
}
