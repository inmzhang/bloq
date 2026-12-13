//! The east-facing canonical patch and its cardinal orientation on a host.
use std::collections::BTreeMap;

use bloq_graph::{Basis, Direction, Pauli};
use glam::IVec2;

use super::super::utils::checkerboard_basis;
use crate::signature::Connectivity;

/// In the canonical frame the cap points east and (0, 0) checks X.
/// All template geometry is local: d <= 255 and width <= d + 1 bound
/// even doubled coordinates to 1022. Only component placement touches
/// arbitrary graph coordinates, via checked translations.
pub(super) struct Face {
    pub(super) normal: IVec2,
    pub(super) tangent: IVec2,
    pub(super) temporal: Basis,
    pub(super) d: i32,
}

impl Face {
    pub(super) fn new(dir: Direction, temporal: Basis, distance: u32) -> Self {
        let normal = dir.to_ivec3().truncate();
        let mut tangent = IVec2::new(-normal.y, normal.x);
        let d = distance as i32;
        // Choose the reflection for which the native checkerboard agrees
        // with the canonical X plaquette at the origin, including duality.
        let corner = IVec2::splat(d) - d * (normal + tangent);
        if checkerboard_basis(corner) != temporal {
            tangent = -tangent;
        }
        Self {
            normal,
            tangent,
            temporal,
            d,
        }
    }

    pub(super) fn local(&self, p: IVec2) -> IVec2 {
        let v = p - IVec2::splat(self.d);
        IVec2::splat(self.d) + v.x * self.normal + v.y * self.tangent
            - (2 * self.d + 2) * self.normal
    }

    pub(super) fn to_canonical(&self, cube_local: IVec2) -> IVec2 {
        let v = cube_local - IVec2::splat(self.d);
        IVec2::new(self.d + v.dot(self.normal), self.d + v.dot(self.tangent))
    }

    pub(super) fn basis(&self, b: Basis) -> Basis {
        if b == Basis::X {
            self.temporal
        } else {
            self.temporal.flip()
        }
    }
}

pub(super) type Point = (i32, i32);

pub(super) struct Check {
    pub(super) pos: Point,
    pub(super) terms: BTreeMap<Point, Pauli>,
    pub(super) wall: bool,
}

pub(super) fn checker(x: i32, y: i32) -> Basis {
    if (x + y) % 2 == 0 { Basis::X } else { Basis::Z }
}

/// Visit checks in column-major order, the physical measurement order.
/// At the tip only the data at (d, k-1) belongs to both seam plaquettes.
/// Their product acts as Y there and nowhere else on the retiring column.
pub(super) fn checks(d: i32, k: i32, end: i32, open_y0: bool) -> Vec<Check> {
    let mut checks = Vec::new();
    for x in 0..=end {
        for y in 0..=d {
            let b = checker(x, y);
            let joined = (k..d).contains(&y);
            if y == 0 && b != Basis::Z
                || y == d && b != if x <= d { Basis::Z } else { Basis::X }
                || x == 0 && b != Basis::X
                // The outer column stays Z. An X at the top corner
                // would overlap its Z neighbor below on just one site.
                || x == end && b != Basis::Z
                || x == d + 1 && joined
            {
                continue;
            }
            let wall = x == d && joined;
            let mut terms = BTreeMap::new();
            for column in x..=x + i32::from(wall) {
                let term = Pauli::from(checker(column, y));
                for u in [column - 1, column] {
                    for v in [y - 1, y] {
                        if (0..end).contains(&u) && (0..d).contains(&v) && (u != d || v < k) {
                            terms
                                .entry((u, v))
                                .and_modify(|p| *p = Pauli::Y)
                                .or_insert(term);
                        }
                    }
                }
            }
            if open_y0 && x == d && y == 0 {
                // The three-body corner also touches the transverse arm.
                terms.insert((d - 1, -1), Pauli::Z);
            }
            if terms.len() >= 2 || x == end {
                checks.push(Check {
                    pos: (x, y),
                    terms,
                    wall,
                });
            }
        }
    }
    checks
}

pub(super) fn data((x, y): Point) -> IVec2 {
    IVec2::new(2 * x + 1, 2 * y + 1)
}

/// Orient an opposed pair so a single transverse arm lies at the high
/// end of the primary cap. With both arms, keep the positive axis first.
pub(super) fn host_faces(
    caps: Connectivity,
    conn: Connectivity,
    temporal: Basis,
    d: u32,
) -> Option<(Face, Option<Face>)> {
    let mut dirs = caps.spatial_pipes();
    let mut primary = Face::new(dirs.next()?, temporal, d);
    let mut opposite = dirs.next().map(|dir| Face::new(dir, temporal, d));
    if let Some(other) = &mut opposite
        && conn.has_open_edge(dir_from_unit_2d(-primary.tangent))
        && !conn.has_open_edge(dir_from_unit_2d(primary.tangent))
    {
        std::mem::swap(&mut primary, other);
    }
    Some((primary, opposite))
}

pub(super) fn dir_from_unit_2d(v: IVec2) -> Direction {
    Direction::try_from(v.extend(0)).expect("unit vector in the cap frame")
}
