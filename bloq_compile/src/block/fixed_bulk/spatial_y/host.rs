//! Cube-side extraction in the canonical frame of the nearest cap.
use std::borrow::Cow;
use std::sync::Arc;

use bloq_circuit::ChunkOrLoop;
use bloq_graph::{Basis, CubeKind};
use glam::IVec2;

use super::super::build_cube_patch;
use super::super::observable::{
    build_gateway_from_patch, cube_operator_faces, resolve_gateway_measurements_at,
};
use super::super::utils::{CXSchedule, make_surface_code_chunk, make_surface_code_cube_chunks};
use super::geometry::{Face, dir_from_unit_2d, host_faces};
use super::{SLOTS, schedule};
use crate::CompileError;
use crate::block::patch::{Patch, Tile};
use crate::block::{CompiledTemplate, LoweringTemplate};
use crate::signature::Connectivity;

/// At a spatial junction the opening sweep continues into the regular
/// arms. Transport their native padded words into the same frame as the
/// hub. The leading corner is the one with both coordinates smallest.
fn arm_tile(tile: &Tile, face: &Face, kind: CubeKind) -> Tile {
    let m = tile.measure_qubit();
    let normal_basis = if face.normal.x != 0 {
        kind.x()
    } else {
        kind.y()
    };
    let order = if tile.basis() == normal_basis {
        CXSchedule::Vertical
    } else {
        CXSchedule::Horizontal
    };
    let slots = order.schedule().map(|step| {
        let delta = step?.to_ivec2();
        let q = m + delta.x * face.normal - delta.y * face.tangent;
        tile.data_slots().contains(&Some(q)).then_some(q)
    });
    Tile::new(tile.basis(), m, slots)
}

/// Schedule a host in the frame of its nearest cap. A straight continuation
/// uses the same bulk order with no moving tip (k is absent). In an
/// opposed pair the two frames differ by a half-turn. Odd distance puts
/// every check strictly on one side of the bisector.
fn host_tile(
    tile: &Tile,
    primary: &Face,
    opposite: Option<&Face>,
    k: Option<i32>,
    junction: Option<Junction>,
) -> Tile {
    let m = tile.measure_qubit();
    let reflected = opposite.filter(|_| (m - IVec2::splat(primary.d)).dot(primary.normal) < 0);
    let face = reflected.unwrap_or(primary);
    let a = face.to_canonical(m);
    let basis = face.basis(tile.basis());
    let clock = k.map(|k| schedule::Round {
        d: face.d,
        k,
        reflected: reflected.is_some(),
    });
    let mut slots = [None; SLOTS];
    for &q in tile.data_slots().iter().flatten() {
        let delta = face.to_canonical(q) - a;
        let slot = match clock {
            Some(clock) => clock.host(a.x / 2 - face.d, a.y / 2, basis, delta, opposite.is_some()),
            None => schedule::bulk(basis, delta),
        };
        debug_assert!(slots[slot].is_none());
        slots[slot] = Some(q);
    }
    if let Some(junction) = junction
        && slots.iter().flatten().count() == 4
    {
        junction.align_junction_hook(&mut slots, tile, primary, face, opposite.is_some());
    }
    Tile::new(tile.basis(), m, slots)
}

#[derive(Clone, Copy)]
struct Junction {
    connectivity: Connectivity,
    turn_ties: bool,
}

impl Junction {
    /// A full plaquette inherits its quadrant's hook. When the first
    /// pair points along the wrong axis, reflect the visits through
    /// the diagonal containing the transverse seam corner.
    fn align_junction_hook(
        self,
        slots: &mut [Option<IVec2>; SLOTS],
        tile: &Tile,
        primary: &Face,
        face: &Face,
        opposed: bool,
    ) {
        let m = tile.measure_qubit();
        let vertical_hook = |slots: &[Option<IVec2>]| {
            let mut visits = slots.iter().flatten();
            let a = visits.next().expect("full plaquette");
            let b = visits.next().expect("full plaquette");
            (*a - *b).dot(face.normal) == 0
        };
        // On the low half, assign ties to the transverse arm at y=0,
        // on the high half to the axial arms. Hosts joined along the
        // cap axis have independent sweeps and keep their native ties.
        let v = primary.to_canonical(m) - IVec2::splat(face.d);
        let vertical = if self.turn_ties && v.x.abs() == v.y.abs() {
            let axial = v.y > 0;
            let dir = if axial {
                v.x.signum() * primary.normal
            } else {
                -primary.tangent
            };
            let open = self.connectivity.has_pipe(dir_from_unit_2d(dir));
            (face.basis(tile.basis()) == Basis::X) == (axial == open)
        } else {
            vertical_hook(tile.data_slots())
        };
        if vertical_hook(slots) != vertical {
            let high = self
                .connectivity
                .has_open_edge(dir_from_unit_2d(face.tangent));
            let a = face.to_canonical(m);
            for q in slots.iter_mut().flatten() {
                let delta = face.to_canonical(*q) - a;
                let reflected = delta.y * face.normal + delta.x * face.tangent;
                *q = if high || opposed {
                    m - reflected
                } else {
                    m + reflected
                };
            }
        }
    }
}

/// A cube is either a stationary patch, an arm borrowing the host's sweep,
/// or a host following the retiring tip. Only the last case changes every round.
enum Sweep {
    Stationary,
    Arm {
        patch: Patch,
        /// Last k using the transported arm clock, inclusive. k counts
        /// down from d to 1, then the seam is fully retired.
        through: i32,
    },
    Host {
        primary: Face,
        opposite: Option<Face>,
        junction: Option<Junction>,
    },
}

impl Sweep {
    fn for_cube(
        kind: CubeKind,
        conn: Connectivity,
        d: u32,
        faces: Connectivity,
        rims: Connectivity,
        junction: Connectivity,
        regular: &Patch,
    ) -> Self {
        let paired = junction.spatial_pipes().count() == 2;
        if !kind.is_spatial()
            && faces.is_isolated()
            && let Some(dir) = junction.spatial_pipes().next()
        {
            // With one cap, match through the first advance then restore
            // the native order before any temporal Y readout. An opposed
            // hub transports its nearer frame for the entire sweep.
            let mut face = Face::new(dir, kind.z(), d);
            if paired && conn.has_pipe(dir_from_unit_2d(face.tangent)) {
                face = Face::new(dir.negate(), kind.z(), d);
            }
            let patch = Patch::from_sorted_tiles(
                regular
                    .tiles()
                    .iter()
                    .map(|tile| arm_tile(tile, &face, kind))
                    .collect(),
            );
            return Self::Arm {
                patch,
                through: if paired { 1 } else { d as i32 - 1 },
            };
        }
        let Some((primary, opposite)) = host_faces(faces, conn, kind.z(), d) else {
            return Self::Stationary;
        };
        if kind.is_spatial() {
            // Competing rims at a four-way crossing retain their native
            // quadrant hooks until reconciliation after placement.
            let crossing = rims != faces && conn.spatial_pipes().count() == 4;
            let transverse = conn
                .spatial_pipes()
                .any(|p| p.to_ivec3().truncate().dot(primary.normal) == 0);
            if crossing || !transverse || (opposite.is_some() && !paired) {
                return Self::Stationary;
            }
        }
        let turn_ties = !junction.is_isolated() || rims != faces;
        Self::Host {
            primary,
            opposite,
            junction: kind.is_spatial().then_some(Junction {
                connectivity: conn,
                turn_ties,
            }),
        }
    }

    fn patch_at<'a>(&'a self, regular: &'a Patch, k: i32) -> Cow<'a, Patch> {
        match self {
            Self::Arm { patch, through } if k >= *through => Cow::Borrowed(patch),
            Self::Stationary | Self::Arm { .. } => Cow::Borrowed(regular),
            Self::Host {
                primary,
                opposite,
                junction,
            } => Cow::Owned(Patch::from_sorted_tiles(
                regular
                    .tiles()
                    .iter()
                    .map(|tile| host_tile(tile, primary, opposite.as_ref(), Some(k), *junction))
                    .collect(),
            )),
        }
    }
}

pub(in crate::block::fixed_bulk) fn cube(
    kind: CubeKind,
    conn: Connectivity,
    d: u32,
    faces: Connectivity,
    rims: Connectivity,
    junction: Connectivity,
) -> Result<CompiledTemplate, CompileError> {
    let di = d as i32;
    let (regular, mut init, mut meas) =
        build_cube_patch(kind, conn, d, crate::signature::LayerSchedule::Padded);
    let cube_owns = |q: IVec2| {
        faces
            .spatial_pipes()
            .all(|dir| (q - IVec2::splat(di)).dot(dir.to_ivec3().truncate()) < di)
    };
    // On a straight X-temporal chain, continue the same sweep across the
    // join. A Z-temporal arm needs its native order at the far readout:
    // turning it with the cap can join two final-round hooks to that readout.
    let continuation = rims
        .spatial_pipes()
        .find(|&dir| {
            faces.is_isolated() && !kind.is_spatial() && kind.z() == Basis::X && conn.has_pipe(dir)
        })
        .map(|dir| Face::new(dir, kind.z(), d));
    let regular = Patch::from_sorted_tiles(
        regular
            .tiles()
            .iter()
            .filter(|tile| cube_owns(tile.measure_qubit()))
            .map(|tile| match &continuation {
                None => tile.clone(),
                Some(face) => host_tile(tile, face, None, None, None),
            })
            .collect(),
    );
    init.retain(|&q, _| cube_owns(q));
    meas.retain(|&q, _| cube_owns(q));

    let sweep = Sweep::for_cube(kind, conn, d, faces, rims, junction, &regular);
    let mut chunks = Vec::with_capacity(d as usize);
    let first = make_surface_code_cube_chunks(&sweep.patch_at(&regular, di), Some(&init), &meas)?;
    let (initial, first_ids) = first.init.expect("init map supplied");
    chunks.push(ChunkOrLoop::Single(Box::new(initial)));
    for k in (2..di).rev() {
        let chunk = if matches!(sweep, Sweep::Stationary) {
            first.bulk.clone()
        } else {
            make_surface_code_chunk(&sweep.patch_at(&regular, k), None, None)?
        };
        chunks.push(ChunkOrLoop::Single(Box::new(chunk)));
    }
    let (readout, readout_ids) = if matches!(sweep, Sweep::Stationary) {
        (first.meas, first.meas_ids)
    } else {
        let last = make_surface_code_cube_chunks(&sweep.patch_at(&regular, 1), None, &meas)?;
        (last.meas, last.meas_ids)
    };
    let last = chunks.len();
    chunks.push(ChunkOrLoop::Single(Box::new(readout)));
    let mut selected = build_gateway_from_patch(kind, conn, d, &regular);
    selected.retain_qubits(cube_owns);
    let gateway = resolve_gateway_measurements_at(
        selected,
        &chunks,
        last,
        [(0, first_ids), (last, readout_ids)].into_iter().collect(),
        |key| cube_operator_faces(kind, d, key),
    );
    Ok(Arc::new(LoweringTemplate::from_chunks(chunks, gateway)?))
}
