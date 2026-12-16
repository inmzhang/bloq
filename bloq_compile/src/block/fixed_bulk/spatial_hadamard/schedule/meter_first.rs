//! Put the full parity meters first on a single wall or a shared XXZ elbow.
//! Work in the frame of a horizontal pipe or an east/north turn. Coordinates
//! are relative to the end arm (the shared arm at a turn), in physical units.

use super::super::{Member, Pipe, WallCheck};
use super::{AncillaSchedule, Extraction, RimCheck};
use crate::block::fixed_bulk::mixed_seam::{LINK, flagged_links};
use bloq_graph::{Basis, BlockKind, CubeKind, UDirection};
use glam::IVec2;

pub(super) struct Frame {
    origin: IVec2,
    east: IVec2,
    north: IVec2,
    boundary: Basis,
    elbow: bool,
}

impl Frame {
    pub(super) fn new(members: &[Member<'_>], pipes: &[Pipe], walls: &[WallCheck]) -> Option<Self> {
        // Both layouts end on two ordinary patches. Extra arms, planar
        // rotations and longer chains keep the component-wide scheduler.
        let regular = members
            .iter()
            .filter(|m| matches!(m.block.kind(), BlockKind::Cube(kind) if !kind.is_spatial()))
            .count();
        if regular != 2 {
            return None;
        }
        match (members.len(), pipes) {
            (2, [pipe]) => {
                let end = walls.iter().find(|w| w.arms[0].events.len() == 1)?;
                let (east, north) = match pipe.key.axis {
                    UDirection::X => (IVec2::X, IVec2::Y),
                    UDirection::Y => (IVec2::Y, IVec2::X),
                    UDirection::Z => unreachable!("spatial pipe"),
                };
                let boundary = pipe.key.boundary_basis;
                Some(Self {
                    origin: end.arms[0].anc,
                    east,
                    north: if boundary == Basis::X { north } else { -north },
                    boundary,
                    elbow: false,
                })
            }
            (3, [_, _])
                if members
                    .iter()
                    .any(|m| m.block.kind() == BlockKind::Cube(CubeKind::XXZ)) =>
            {
                let corner = walls.iter().find(|w| w.arms.len() == 3)?;
                let hub = (0..3).find(|i| corner.links.iter().all(|m| m.endpoints.contains(i)))?;
                // Reflect a southwest elbow across the anti-diagonal. This
                // exchanges row and column hooks on the hub's dividing line.
                let (east, north) = if pipes[0].key.boundary_basis == Basis::X {
                    (IVec2::X, IVec2::Y)
                } else {
                    (IVec2::NEG_Y, IVec2::NEG_X)
                };
                Some(Self {
                    origin: corner.arms[hub].anc,
                    east,
                    north,
                    boundary: Basis::X,
                    elbow: true,
                })
            }
            _ => None,
        }
    }

    fn local(&self, site: IVec2) -> IVec2 {
        let delta = site - self.origin;
        IVec2::new(delta.dot(self.east), delta.dot(self.north))
    }

    pub(super) fn place(
        &self,
        plaquettes: &[&RimCheck],
        walls: &[WallCheck],
        data: &[IVec2],
        times: &mut [usize],
    ) -> Vec<AncillaSchedule> {
        for check in plaquettes {
            let center = self.local(check.center);
            let slots = self.bulk_slots(center, check.basis);
            for &e in &check.events {
                let q = self.local(data[e]);
                let corner = usize::from(q.x > center.x) + 2 * usize::from(q.y < center.y);
                times[e] = slots[corner];
            }
        }
        walls.iter().map(|w| self.wall(w, data, times)).collect()
    }

    /// NW, NE, SW, SE in zero-based slots. The outer patch starts opposite
    /// the inner patch. At a turn two hub diagonals must advance some visits
    /// to keep that zigzag without colliding across the change of hook axis.
    fn bulk_slots(&self, p: IVec2, basis: Basis) -> [usize; 4] {
        let outer = p.x > 0 || p.y > 0;
        let (rows, first) = if self.elbow {
            if !outer && p.x == p.y {
                return [1, 4, 0, 2];
            }
            if !outer && p.x == p.y - 2 {
                return [3, 4, 0, 1];
            }
            let rows = (basis == Basis::X) == ((p.x > p.y) ^ outer);
            (rows, if outer { 1 } else { 2 }) // NE outside, SW inside
        } else {
            ((basis == self.boundary) ^ outer, if outer { 3 } else { 0 }) // SE or NW
        };
        let order = if rows { [1, 2, 3, 4] } else { [1, 3, 2, 4] };
        std::array::from_fn(|i| order[i ^ first])
    }

    fn wall(&self, wall: &WallCheck, data: &[IVec2], times: &mut [usize]) -> AncillaSchedule {
        if wall.arms.len() == 3 {
            return self.corner(wall, times);
        }
        let a = self.local(wall.arms[0].anc);
        let b = self.local(wall.arms[1].anc);
        let vertical = a.x != b.x;
        let along = if vertical { self.north } else { self.east };
        let inner = usize::from(if vertical { a.x > b.x } else { a.y > b.y });
        let outer = 1 - inner;
        for (i, arm) in wall.arms.iter().enumerate() {
            // At a turn meters visit the corner side first, except on the
            // horizontal hub arm. Otherwise both meters hit one site at once.
            let toward_first = self.elbow && (vertical || i == outer);
            for &e in &arm.events {
                let toward = (data[e] - arm.anc).dot(along) > 0;
                times[e] = match wall.extraction {
                    // The outer arm starts first. A straight wall visits the
                    // north site first, an elbow visits the corner side last.
                    Extraction::FlaggedCat => {
                        1 + usize::from(i == inner) + usize::from(toward == self.elbow)
                    }
                    Extraction::ParityMeter if arm.events.len() == 1 => 3,
                    Extraction::ParityMeter => usize::from(toward != toward_first),
                };
            }
        }
        match wall.extraction {
            Extraction::FlaggedCat => flagged_links(outer).into(),
            Extraction::ParityMeter if self.elbow => vec![(2, outer, LINK), (3, inner, LINK)],
            Extraction::ParityMeter => vec![(2, inner, LINK), (4, outer, LINK)],
        }
    }

    /// Both links straddle the three simultaneous data visits. The shared
    /// arm controls the north link first and the east link last.
    fn corner(&self, wall: &WallCheck, times: &mut [usize]) -> AncillaSchedule {
        for arm in &wall.arms {
            times[arm.events[0]] = 3;
        }
        let mut gates = Vec::with_capacity(4);
        for (i, link) in wall.links.iter().enumerate() {
            let east = self.local(link.site).x > 0;
            for arm in link.endpoints {
                let hub = wall.arms[arm].anc == self.origin;
                let slot = if east == hub { 4 } else { 2 };
                gates.push((slot, arm, wall.arms.len() + i));
            }
        }
        gates
    }
}
