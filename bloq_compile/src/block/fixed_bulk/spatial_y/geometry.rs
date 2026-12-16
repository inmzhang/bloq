//! The east-facing canonical patch and its cardinal orientation on a host.
use bloq_circuit::PauliMap;
use bloq_graph::{Basis, Direction, Pauli};
use glam::IVec2;

use super::super::mixed_seam::Extraction;
use super::super::utils::checkerboard_basis;

/// In the canonical frame the cap points east and (0, 0) checks X.
/// All template geometry is local: d <= 255 and width <= d + 1 bound
/// even doubled coordinates to 1022. Only component placement touches
/// arbitrary graph coordinates, via checked translations.
#[derive(Clone, Copy)]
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

    /// Round the middle data row up to a complete boundary pair.
    pub(super) fn middle_cut(self) -> i32 {
        (self.d / 2 + 1) & !1
    }

    pub(super) fn local(&self, p: IVec2) -> IVec2 {
        let v = p - IVec2::splat(self.d);
        IVec2::splat(self.d) + v.x * self.normal + v.y * self.tangent
            - (2 * self.d + 2) * self.normal
    }

    pub(super) fn to_canonical(self, cube_local: IVec2) -> IVec2 {
        let center = IVec2::splat(self.d);
        center + self.canonical_delta(cube_local - center)
    }

    pub(super) fn canonical_delta(&self, delta: IVec2) -> IVec2 {
        IVec2::new(delta.dot(self.normal), delta.dot(self.tangent))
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
    pub(super) terms: PauliMap,
    pub(super) wall: Option<Extraction>,
}

pub(super) fn checker(x: i32, y: i32) -> Basis {
    if (x + y) % 2 == 0 { Basis::X } else { Basis::Z }
}

/// Visit checks in column-major order, the physical measurement order.
/// At the tip only the data at (d, k-1) belongs to both seam plaquettes.
/// Their product acts as Y there and nowhere else on the retiring column.
pub(super) fn checks(d: i32, k: i32, end: i32, transverse: bool) -> Vec<Check> {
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
            let mut terms = PauliMap::empty();
            let last = x + i32::from(wall);
            for u in (x - 1).max(0)..=last.min(end - 1) {
                // The two wall arms overlap only at the retiring qubit.
                let term = if wall && u == d {
                    Pauli::Y
                } else if u > x {
                    Pauli::from(b.flip())
                } else {
                    Pauli::from(b)
                };
                let height = if u == d { k } else { d };
                for v in (y - 1).max(0)..=y.min(height - 1) {
                    terms.insert(IVec2::new(u, v), term);
                }
            }
            if transverse && (x, y) == (d, 0) {
                // The three-body corner shares its third site with the
                // perpendicular arm. Its reset and readout belong to the cube.
                terms.insert(IVec2::new(d - 1, -1), Pauli::Z);
            }
            if terms.len() >= 2 || x == end {
                checks.push(Check {
                    pos: (x, y),
                    terms,
                    wall: wall.then_some(match b {
                        Basis::X => Extraction::ParityMeter,
                        Basis::Z => Extraction::FlaggedCat,
                    }),
                });
            }
        }
    }
    checks
}

pub(super) fn data(site: impl Into<IVec2>) -> IVec2 {
    site.into() * 2 + IVec2::ONE
}
