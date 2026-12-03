//! Syndrome extraction around a dislocation retiring the shared seam.
//! The canonical coordinates describe an east-facing cap, including its
//! neighbouring cube. The cap owns the two boundary check columns flanking the seam and the extension.
mod clock;
mod relation;
pub(crate) use clock::align;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use bloq_circuit::{Chunk, ChunkOrLoop, CoordCircuit, Flow, GateType, Op, PauliBasis, PauliMap};
use bloq_graph::{Basis, Direction, Pauli};
use glam::IVec2;

use super::observable::{
    build_gateway_from_patch, cube_operator_faces, resolve_gateway_measurements_at,
};
use super::utils::{make_surface_code_chunk, make_surface_code_cube_chunks};
use crate::CompileError;
use crate::block::gateway::{ChunkMeasurements, GatewayEntry, LocalStabilizer, ObservableGateway};
use crate::block::patch::{Patch, Tile};
use crate::block::{CompiledTemplate, LoweringTemplate};
use crate::signature::Connectivity;
use relation::{Parity, Relations};

pub(super) struct Face {
    normal: IVec2,
    tangent: IVec2,
    temporal: Basis,
    d: i32,
}

impl Face {
    pub(super) fn new(dir: Direction, temporal: Basis, distance: u32) -> Self {
        let normal = dir.to_ivec3().truncate();
        let mut tangent = IVec2::new(-normal.y, normal.x);
        let d = distance as i32;
        // Choose the reflection for which the native checkerboard agrees
        // with the canonical X plaquette at the origin, including duality.
        let corner = IVec2::splat(d) - d * (normal + tangent);
        if super::utils::checkerboard_basis(corner) != temporal {
            tangent = -tangent;
        }
        Self {
            normal,
            tangent,
            temporal,
            d,
        }
    }
    fn local(&self, p: IVec2) -> IVec2 {
        let v = p - IVec2::splat(self.d);
        IVec2::splat(self.d) + v.x * self.normal + v.y * self.tangent
            - (2 * self.d + 2) * self.normal
    }
    fn to_canonical(&self, cube_local: IVec2) -> IVec2 {
        let v = cube_local - IVec2::splat(self.d);
        IVec2::new(self.d + v.dot(self.normal), self.d + v.dot(self.tangent))
    }
    fn basis(&self, b: Basis) -> Basis {
        if b == Basis::X {
            self.temporal
        } else {
            self.temporal.flip()
        }
    }
}

type Point = (i32, i32);

struct Check {
    pos: Point,
    terms: BTreeMap<Point, Pauli>,
    wall: bool,
}

fn checker(x: i32, y: i32) -> Basis {
    if (x + y) % 2 == 0 { Basis::X } else { Basis::Z }
}

// Include the seam column that is converted into wall meters.
fn cap_width(d: i32) -> i32 {
    d / 2 + 2
}

// On a four-column strip, taper the lower corner on a straight seam
// and both corners where two seams share the cube.
fn clipped_corner(d: i32, (x, y): Point, orthogonal: bool) -> bool {
    let width = cap_width(d);
    width == 4 && x == d + width - 1 && (y == 0 || (orthogonal && y == d - 1))
}

fn geometry(d: i32, k: i32, f: i32) -> Vec<Check> {
    let g = d;
    let end = d + cap_width(d);
    let mut checks = BTreeMap::new();
    for x in 0..=end {
        for y in 0..=d {
            let b = checker(x, y);
            if y == 0 && b != Basis::Z
                || y == d && b != if x <= g { Basis::Z } else { Basis::X }
                || x == 0 && b != Basis::X
                || x == end && b != if y < f { Basis::Z } else { Basis::X }
            {
                continue;
            }
            let mut terms = BTreeMap::new();
            for u in [x - 1, x] {
                for v in [y - 1, y] {
                    if (0..end).contains(&u) && (0..d).contains(&v) && (u != g || v < k) {
                        terms.insert((u, v), Pauli::from(b));
                    }
                }
            }
            if !terms.is_empty() {
                checks.insert((x, y), terms);
            }
        }
    }
    for y in k..=d {
        if let Some(right) = checks.remove(&(g + 1, y)) {
            let left = checks.entry((g, y)).or_default();
            for (p, b) in right {
                left.entry(p).and_modify(|v| *v = Pauli::Y).or_insert(b);
            }
        }
    }
    let mut out: Vec<Check> = Vec::new();
    for ((x, y), terms) in checks {
        if terms.len() < 2 && x != end {
            continue;
        }
        if x == end
            && out.iter().any(|c| {
                c.pos.0 == end
                    && terms
                        .iter()
                        .filter(|(p, b)| c.terms.get(p).is_some_and(|v| v.anticommutes(**b)))
                        .count()
                        % 2
                        == 1
            })
        {
            continue;
        }
        out.push(Check {
            pos: (x, y),
            terms,
            wall: x == g && y >= k && y < d,
        });
    }
    out
}

fn data((x, y): Point) -> IVec2 {
    IVec2::new(2 * x + 1, 2 * y + 1)
}

fn axis(b: Basis) -> PauliBasis {
    PauliBasis::from(b)
}

fn cp(b: Basis) -> GateType {
    if b == Basis::X {
        GateType::CX
    } else {
        GateType::CZ
    }
}

struct PackedRound {
    k: i32,
    next: i32,
    checks: Vec<Check>,
    width: usize,
    data_slots: BTreeMap<([i32; 2], [i32; 2]), usize>,
    cat_gates: Vec<(usize, IVec2, IVec2)>,
}

fn tip_height(d: i32, s: usize, rounds: usize) -> i32 {
    if rounds as i32 > d {
        if s == 0 { d } else { (d + 1 - s as i32).max(0) }
    } else {
        d - ((s as i64 * i64::from(d)) / rounds as i64) as i32
    }
}

/// Deterministic joint slot packing on canonical coordinates `(0..=2d) x (0..=d)`
/// using the dynamic light-cone hook rule (`cone_x_strict`).
fn pack_round(
    d: i32,
    t: usize,
    rounds: usize,
    has_opposite: bool,
    is_orth_hub: bool,
) -> PackedRound {
    let k = tip_height(d, t, rounds);
    let next = if t + 1 < rounds {
        tip_height(d, t + 1, rounds)
    } else {
        0
    };
    let narrow = cap_width(d) == 4;
    let f = if narrow { d - k } else { d - next };
    let mut checks = geometry(d, k, f);
    let end = d + cap_width(d);
    // The two rightmost check columns share one column of meters. Near
    // the moving boundary switch sample the outer check. Elsewhere keep
    // the interior plaquette, including when the outer parity is already
    // fixed by preparation or will be measured by the terminal Z readout.
    let boundary_rows: BTreeSet<_> = checks
        .iter()
        .filter_map(|check| {
            let (x, y) = check.pos;
            (x == end
                && t > 0
                && (y - f).abs() <= 3
                // At the short orthogonal corner, stagger outer checks by
                // row and round to keep sampling the interior plaquettes.
                && (!narrow || !is_orth_hub || (t as i32 + y) % 2 != 0)
                && !(t + 1 == rounds && checker(x, y) == Basis::Z))
                .then_some(y)
        })
        .collect();
    checks.retain(|check| {
        let (x, y) = check.pos;
        (x != end || boundary_rows.contains(&y)) && (x != end - 1 || !boundary_rows.contains(&y))
    });
    for (row, basis) in [(0, Pauli::Z), (d - 1, Pauli::X)] {
        let corner = (end - 1, row);
        if clipped_corner(d, corner, is_orth_hub) {
            // If two opposite checks meet at the cut, keep the one matching
            // the adjacent horizontal boundary. Their truncated supports
            // would otherwise anticommute.
            let on_boundary = checks.iter().any(|c| c.terms.get(&corner) == Some(&basis));
            checks.retain_mut(|c| match c.terms.remove(&corner) {
                Some(p) => (!on_boundary || p == basis) && !c.terms.is_empty(),
                None => true,
            });
        }
    }
    let has_wall = k < d;
    let mut moments: [Vec<(bool, IVec2, IVec2)>; 10] = std::array::from_fn(|_| Vec::new());

    let cone_hor_x = |h: i32, y: i32| -> bool {
        y < k && ((h == d - 1 && t >= 2) || (y == k - 1 && 2 * h > d && h > d - y && h >= k))
    };

    // Schedule wall checks first so wall right-arm uncompute never spills past slot 5.
    let ordered_checks: Vec<&Check> = checks
        .iter()
        .filter(|c| c.wall)
        .chain(checks.iter().filter(|c| !c.wall))
        .collect();

    for check in ordered_checks {
        let (x, y) = check.pos;
        let b = checker(x, y);
        // At t == 0, all extension data (x >= d) are reset in X, so extension-only
        // X plaquettes (x > d) are already +1; skipping them packs t == 0 into 4 slots.
        if t == 0 && x > d && b == Basis::X {
            continue;
        }
        let mut halves = Vec::with_capacity(2);
        halves.push((x.min(end - 1), b));
        if check.wall {
            halves.push((d + 1, b.flip()));
            let root = data((x, y));
            let a_l = IVec2::new(2 * x, 2 * y);
            let a_r = IVec2::new(2 * (d + 1), 2 * y);
            moments[0].push((true, root, a_l));
            moments[1].push((true, root, a_r));
            moments[4].push((true, root, a_l));
            moments[5].push((true, root, a_r));
        }
        for (h, bh) in halves {
            let corners = if t == 0 {
                if h < d || (!has_opposite && !is_orth_hub && h == d) {
                    if bh == Basis::Z {
                        [(-1, 1), (1, 1), (-1, -1), (1, -1)]
                    } else {
                        [(-1, 1), (-1, -1), (1, 1), (1, -1)]
                    }
                } else if h == d || (h - d) <= (d - y) {
                    [(-1, 1), (1, 1), (-1, -1), (1, -1)]
                } else {
                    [(-1, -1), (-1, 1), (1, -1), (1, 1)]
                }
            } else {
                let hor = if h < d {
                    bh == Basis::Z || cone_hor_x(h, y)
                } else if h == d || (h == d + 1 && y >= k) {
                    true
                } else if h >= d + 2 {
                    // A vertical hook cannot span two extension columns.
                    false
                } else if bh == Basis::X {
                    (h - d) < y
                } else {
                    (h - d) <= (d - y) && (t < 2 || h - d == 1 || y < k)
                };
                if hor {
                    if has_opposite && h == d - 1 && bh == Basis::X && t >= 2 {
                        // Seam-side first, interior second: blocks Y(interior)*X(seam_adj)
                        // column-skipping hook chains on opposed spatial-Y pairs.
                        [(1, 1), (-1, 1), (1, -1), (-1, -1)]
                    } else {
                        [(-1, 1), (1, 1), (-1, -1), (1, -1)]
                    }
                } else {
                    [(-1, 1), (-1, -1), (1, 1), (1, -1)]
                }
            };
            let anc = IVec2::new(2 * h, 2 * y);
            for (s, (dx, dy)) in corners.into_iter().enumerate() {
                let q = anc + IVec2::new(dx, dy);
                let dp = ((q.x - 1).div_euclid(2), (q.y - 1).div_euclid(2));
                if !check.terms.contains_key(&dp) {
                    continue;
                }
                if check.wall && y == k && dp == (d, k - 1) {
                    continue;
                }
                let slot = if has_wall { s + 1 } else { s };
                moments[slot].push((false, anc, q));
            }
        }
    }

    let mut busy = BTreeMap::<[i32; 2], usize>::new();
    let mut width = 0usize;
    let mut data_slots = BTreeMap::new();
    let mut cat_gates = Vec::new();
    for moment in moments {
        for (is_cat, a, b) in moment {
            let ka = a.to_array();
            let kb = b.to_array();
            let slot = busy
                .get(&ka)
                .copied()
                .unwrap_or(0)
                .max(busy.get(&kb).copied().unwrap_or(0));
            busy.insert(ka, slot + 1);
            busy.insert(kb, slot + 1);
            width = width.max(slot + 1);
            if is_cat {
                cat_gates.push((slot, a, b));
            } else {
                data_slots.insert((ka, kb), slot);
            }
        }
    }

    PackedRound {
        k,
        next,
        checks,
        width,
        data_slots,
        cat_gates,
    }
}

pub(super) fn cube(
    kind: bloq_graph::CubeKind,
    conn: Connectivity,
    d: u32,
    rounds: u32,
    faces: Connectivity,
) -> Result<CompiledTemplate, CompileError> {
    let primary_dir = faces
        .spatial_pipes()
        .next()
        .ok_or(CompileError::SpatialYRelation)?;
    let has_opposite = faces.has_pipe(primary_dir.negate());
    let face = Face::new(primary_dir, kind.z(), d);
    let (regular, mut init, mut meas) =
        super::build_cube_patch(kind, conn, d, crate::signature::LayerSchedule::Compact);
    let cube_owns = |q: IVec2| {
        faces
            .spatial_pipes()
            .all(|dir| (q - IVec2::splat(face.d)).dot(dir.to_ivec3().truncate()) < face.d)
    };
    let regular = Patch::from_sorted_tiles(
        regular
            .tiles()
            .iter()
            .filter(|tile| cube_owns(tile.measure_qubit()))
            .cloned()
            .collect(),
    );
    init.retain(|&q, _| cube_owns(q));
    meas.retain(|&q, _| cube_owns(q));

    let mut selected = build_gateway_from_patch(kind, conn, d, &regular);
    selected.retain_qubits(cube_owns);
    let spatial_dirs: Vec<Direction> = faces.spatial_pipes().collect();
    let is_orth_hub = spatial_dirs.len() == 2 && !has_opposite;
    let face_opp = has_opposite.then(|| Face::new(primary_dir.negate(), kind.z(), d));
    let n_rounds = rounds as usize;
    let mut chunks = Vec::with_capacity(n_rounds);
    let mut first_ids = None;
    let mut last_ids = None;
    for t in 0..n_rounds {
        let packed = pack_round(d as i32, t, n_rounds, has_opposite, is_orth_hub);
        let round_width = if has_opposite || is_orth_hub {
            packed.width.max(if t < 2 { 5 } else { 6 })
        } else {
            packed.width
        };
        let patch_t = if is_orth_hub {
            // Spatial hub cube (e.g. XXZ with two orthogonal Y caps):
            // orient boundary-basis hooks perpendicular to the nearer open spatial face,
            // and greedy-pack into round_width slots so intra-cube collisions are zero.
            let dir1 = spatial_dirs[0].to_ivec3().truncate();
            let dir2 = spatial_dirs[1].to_ivec3().truncate();
            let face1 = Face::new(spatial_dirs[0], kind.z(), d);
            let face2 = Face::new(spatial_dirs[1], kind.z(), d);
            let boundary_basis = kind.z().flip();
            let di = d as i32;
            let k = packed.k;
            let in_cone = |face_i: &Face, m: IVec2| -> bool {
                let c = face_i.to_canonical(m);
                let h = c.x / 2;
                let y = c.y / 2;
                y < k
                    && ((h == di - 1 && t >= 2)
                        || (y == k - 1 && 2 * h > di && h > di - y && h >= k))
            };
            let mut moments: [Vec<(IVec2, IVec2)>; 6] = std::array::from_fn(|_| Vec::new());
            for tile in regular.tiles() {
                let m = tile.measure_qubit();
                let dist1 = di + (m - IVec2::splat(di)).dot(dir1);
                let dist2 = di + (m - IVec2::splat(di)).dot(dir2);
                // Nearer open face normal is -dir1 (if dist1 <= dist2) else -dir2.
                let near_x_face = if dist1 <= dist2 {
                    dir1.x != 0
                } else {
                    dir2.x != 0
                };
                // Boundary-basis hooks run parallel to the nearer open face; temporal-basis
                // hooks run perpendicular, except inside each cap's dynamic light-cone where
                // temporal-basis hooks flip perpendicular to that cap's seam.
                let mut hor = (tile.basis() == boundary_basis) ^ near_x_face;
                if tile.basis() == kind.z() {
                    if in_cone(&face1, m) {
                        hor = dir1.x != 0;
                    } else if in_cone(&face2, m) {
                        hor = dir2.x != 0;
                    }
                }
                let corners = if hor {
                    [(-1, 1), (1, 1), (-1, -1), (1, -1)]
                } else {
                    [(-1, 1), (-1, -1), (1, 1), (1, -1)]
                };
                let act: std::collections::BTreeSet<[i32; 2]> = tile
                    .active_data_qubits()
                    .into_iter()
                    .map(|q| q.to_array())
                    .collect();
                for (s, (dx, dy)) in corners.into_iter().enumerate() {
                    let q = m + IVec2::new(dx, dy);
                    if act.contains(&q.to_array()) {
                        moments[s].push((m, q));
                    }
                }
            }
            let mut busy = BTreeMap::<[i32; 2], usize>::new();
            let mut hub_slots = BTreeMap::<([i32; 2], [i32; 2]), usize>::new();
            for moment in moments {
                for (a, b) in moment {
                    let ka = a.to_array();
                    let kb = b.to_array();
                    let slot = busy
                        .get(&ka)
                        .copied()
                        .unwrap_or(0)
                        .max(busy.get(&kb).copied().unwrap_or(0));
                    busy.insert(ka, slot + 1);
                    busy.insert(kb, slot + 1);
                    hub_slots.insert((ka, kb), slot);
                }
            }
            let w = round_width
                .max(if t < 2 { 5 } else { 6 })
                .max(busy.values().copied().max().unwrap_or(0));
            Patch::from_sorted_tiles(
                regular
                    .tiles()
                    .iter()
                    .map(|tile| {
                        let m_local = tile.measure_qubit();
                        let mut slots = vec![None; w];
                        for q_local in tile.active_data_qubits() {
                            let slot = hub_slots[&(m_local.to_array(), q_local.to_array())];
                            slots[slot] = Some(q_local);
                        }
                        Tile::new(tile.basis(), m_local, slots)
                    })
                    .collect(),
            )
        } else if let Some(ref opp) = face_opp {
            // Opposed spatial-Y pair: split the cube symmetrically at the centerline so each
            // half matches its adjacent cap's exact canonical schedule, and stitch the centerline
            // via SAT with all 4-body hooks locked and even commutation parity.
            let di = d as i32;
            let specs: Vec<_> = regular
                .tiles()
                .iter()
                .map(|tile| {
                    let m_local = tile.measure_qubit();
                    let f = if (m_local - IVec2::splat(di)).dot(face.normal) > 0 {
                        &face
                    } else {
                        opp
                    };
                    let m_can = f.to_canonical(m_local);
                    let gates: Vec<(usize, IVec2)> = tile
                        .active_data_qubits()
                        .into_iter()
                        .map(|q_local| {
                            let q_can = f.to_canonical(q_local);
                            let slot = packed
                                .data_slots
                                .get(&(m_can.to_array(), q_can.to_array()))
                                .copied()
                                .unwrap_or_else(|| {
                                    let dlt = q_can - m_can;
                                    let side = usize::from(dlt.x > 0);
                                    let bottom = usize::from(dlt.y < 0);
                                    let b = if tile.basis() == f.temporal {
                                        Basis::X
                                    } else {
                                        Basis::Z
                                    };
                                    let j = if b == Basis::Z {
                                        2 * bottom + side
                                    } else {
                                        2 * side + bottom
                                    };
                                    (j + usize::from(packed.k < di)).min(round_width - 1)
                                });
                            (slot, q_local)
                        })
                        .collect();
                    (tile.basis(), m_local, gates)
                })
                .collect();
            let tiles = clock::schedule_patch(&specs, round_width, face.normal, di, t == 0)
                .ok_or(CompileError::SpatialYRelation)?;
            Patch::from_sorted_tiles(tiles)
        } else {
            Patch::from_sorted_tiles(
                regular
                    .tiles()
                    .iter()
                    .map(|tile| {
                        let m_local = tile.measure_qubit();
                        let m_can = face.to_canonical(m_local);
                        let mut slots = vec![None; round_width];
                        for q_local in tile.active_data_qubits() {
                            let q_can = face.to_canonical(q_local);
                            let slot = packed
                                .data_slots
                                .get(&(m_can.to_array(), q_can.to_array()))
                                .copied()
                                .unwrap_or_else(|| {
                                    let dlt = q_can - m_can;
                                    let side = usize::from(dlt.x > 0);
                                    let bottom = usize::from(dlt.y < 0);
                                    let b = if tile.basis() == face.temporal {
                                        Basis::X
                                    } else {
                                        Basis::Z
                                    };
                                    let j = if b == Basis::Z {
                                        2 * bottom + side
                                    } else {
                                        2 * side + bottom
                                    };
                                    (j + usize::from(packed.k < d as i32)).min(round_width - 1)
                                });
                            slots[slot] = Some(q_local);
                        }
                        Tile::new(tile.basis(), m_local, slots)
                    })
                    .collect(),
            )
        };
        if t == 0 {
            let built = make_surface_code_cube_chunks(&patch_t, Some(&init), &meas)?;
            let (chunk, ids) = built.init.expect("init chunk built when init map provided");
            first_ids = Some(ids);
            chunks.push(ChunkOrLoop::Single(Box::new(chunk)));
        } else if t + 1 == n_rounds {
            let mut inferred = Vec::new();
            let final_patch = if is_orth_hub && cap_width(face.d) == 4 {
                // Near either narrow seam, use the parity of the terminal
                // data measurements to close a compatible cube check. This
                // removes its hook without changing any selected gateway.
                let mut sampled = Vec::new();
                for tile in patch_t.tiles() {
                    let m = tile.measure_qubit();
                    let near_seam = spatial_dirs.iter().any(|dir| {
                        (m - IVec2::splat(face.d)).dot(dir.to_ivec3().truncate()) >= face.d - 2
                    });
                    if near_seam
                        && !selected.uses_qubit(m)
                        && tile
                            .active_data_qubits()
                            .iter()
                            .all(|q| meas.get(q) == Some(&tile.basis()))
                    {
                        inferred.push(tile.clone());
                    } else {
                        sampled.push(tile.clone());
                    }
                }
                Patch::from_sorted_tiles(sampled)
            } else {
                patch_t
            };
            let mut built = make_surface_code_cube_chunks(&final_patch, None, &meas)?;
            for tile in inferred {
                let parity = tile
                    .active_data_qubits()
                    .into_iter()
                    .map(|q| built.meas_ids.expect_measurement(q));
                built.meas.flows.push(
                    Flow::new(tile.pauli_map(), PauliMap::empty())
                        .with_measurements(parity)
                        .with_center(tile.measure_qubit()),
                );
            }
            last_ids = Some(built.meas_ids);
            chunks.push(ChunkOrLoop::Single(Box::new(built.meas)));
        } else {
            let chunk = make_surface_code_chunk(&patch_t, None, None)?;
            chunks.push(ChunkOrLoop::Single(Box::new(chunk)));
        }
    }
    let last = chunks.len() - 1;
    let gateway = resolve_gateway_measurements_at(
        selected,
        &chunks,
        last,
        [
            (
                0,
                first_ids.expect("first round builds init measurement ids"),
            ),
            (
                last,
                last_ids.expect("final round builds meas measurement ids"),
            ),
        ]
        .into_iter()
        .collect(),
        |key| cube_operator_faces(kind, d, key),
    );
    Ok(Arc::new(LoweringTemplate::from_chunks(chunks, gateway)?))
}

pub(super) fn compile(
    dir: Direction,
    temporal: Basis,
    distance: u32,
    rounds: u32,
    schedule: crate::signature::LayerSchedule,
) -> Result<CompiledTemplate, CompileError> {
    let face = Face::new(dir.negate(), temporal, distance);
    let crate::signature::LayerSchedule::SpatialY(faces) = schedule else {
        return Err(CompileError::SpatialYRelation);
    };
    let has_opposite = faces.spatial_pipes().any(|p| faces.has_pipe(p.negate()));
    let is_orth_hub = faces.spatial_pipes().count() == 2 && !has_opposite;
    let d = distance as i32;
    let g = d;
    let end = d + cap_width(d);
    let num = (end * d + 1 + d / 2) as usize;
    let reference = num - 1;
    let index = |(x, y): Point| (x * d + y) as usize;
    let mut rel = Relations::new(num);
    let middle = d / 2;
    let mut input = BTreeMap::new();
    for i in 0..d {
        input.insert((middle, i), Pauli::Z);
        input.insert((i, middle), Pauli::X);
    }
    input.insert((middle, middle), Pauli::Y);
    rel.assume(
        input
            .into_iter()
            .map(|(p, b)| (index(p), b))
            .chain([(reference, Pauli::Z)]),
    );
    let mut c = CoordCircuit::new();
    let mut flows = Vec::new();
    let boundaries: Vec<_> = (1..d)
        .filter(|&y| checker(d, y) == Basis::X)
        .enumerate()
        .map(|(j, y)| {
            let ends = [(d - 1, y - 1), (d - 1, y)];
            let bit = (end * d) as usize + j;
            rel.assume(
                ends.into_iter()
                    .map(|p| (index(p), Pauli::X))
                    .chain([(bit, Pauli::Z)]),
            );
            let op = PauliMap::from_unique_entries(
                ends.map(|p| (face.local(data(p)), Pauli::from(temporal))),
            );
            (y, bit, op)
        })
        .collect();
    for x in d..end {
        for y in 0..d {
            if clipped_corner(d, (x, y), is_orth_hub) {
                continue;
            }
            rel.assume([(index((x, y)), Pauli::X)]);
            c.do_gate(
                super::utils::reset_gate(temporal),
                [face.local(data((x, y)))],
            )?;
        }
    }
    let mut conjugation_ops = Vec::new();
    let mut frames = Vec::new();
    // A shared meter may first visit an X check several rounds after
    // preparation. Seed its known parity and retain that parity only as
    // long as the intervening measurements commute with it.
    let mut previous = BTreeMap::new();
    for x in [end - 1, end] {
        for y in 0..=d {
            if checker(x, y) == Basis::X {
                let mut terms = BTreeMap::new();
                for u in x - 1..=x {
                    for v in y - 1..=y {
                        if u < end && (0..d).contains(&v) && !clipped_corner(d, (u, v), is_orth_hub)
                        {
                            terms.insert((u, v), Pauli::X);
                        }
                    }
                }
                previous.insert((x, y), (terms, Parity::default()));
            }
        }
    }
    let mut previous_flags = BTreeMap::new();
    let mut terminal_detectors = Vec::new();
    let mut final_measured = BTreeMap::new();
    let mut final_results = BTreeMap::new();
    let n_rounds = rounds as usize;
    for t in 0..n_rounds {
        if t > 0 {
            c.tick();
        }
        let packed = pack_round(d, t, n_rounds, has_opposite, is_orth_hub);
        let round_width = if has_opposite || is_orth_hub {
            // Multi-cap cubes need 5 slots at t<2 and 6 at t>=2 for centerline/diagonal stitching.
            packed.width.max(if t < 2 { 5 } else { 6 })
        } else {
            packed.width
        };
        let k = packed.k;
        let next = packed.next;
        let checks = packed.checks;
        let mut ops = vec![Vec::new(); round_width];
        for &(slot, root, arm) in &packed.cat_gates {
            ops[slot].push((GateType::CX, root, arm));
        }
        let mut read = Vec::new();
        let mut arm_targets = BTreeMap::<Point, Vec<(usize, IVec2, PauliBasis)>>::new();
        for check in &checks {
            let (x, y) = check.pos;
            if x < d {
                continue;
            }
            let b = checker(x, y);
            if t == 0 && x > d && b == Basis::X {
                continue;
            }
            let left = IVec2::new(2 * x.min(end - 1), 2 * y);
            let link = data((x, y));
            let right = left + IVec2::new(2, 0);
            let syndrome = if check.wall { link } else { left };
            if check.wall {
                for (q, b) in [(link, Basis::X), (left, Basis::Z), (right, Basis::Z)] {
                    c.do_gate(super::utils::reset_gate(b), [face.local(q)])?;
                }
            } else {
                c.do_gate(GateType::RX, [face.local(left)])?;
            }
            for (&p, &term) in &check.terms {
                if check.wall && term == Pauli::Y {
                    continue;
                }
                let effective = if Pauli::from(b) == term { b } else { b.flip() };
                let anc = if check.wall && effective != b {
                    right
                } else {
                    left
                };
                let q = data(p);
                let slot = packed
                    .data_slots
                    .get(&(anc.to_array(), q.to_array()))
                    .copied()
                    .expect("cap gate must exist in canonical round packing");
                if check.wall {
                    arm_targets.entry((anc.x, anc.y)).or_default().push((
                        slot,
                        face.local(q),
                        axis(face.basis(effective)),
                    ));
                }
                ops[slot].push((cp(face.basis(effective)), anc, q));
            }
            read.push((check.pos, syndrome, check.wall));
        }
        c.tick();
        // Complex conjugation flips each retiring Y eigenvalue. The real
        // check product and flags retain their signs. Place a transverse
        // Pauli in an idle slot before the final Y measurement.
        let mut conjugate = vec![Vec::new(); ops.len()];
        for y in next..k {
            let q = data((g, y));
            let mut last = None;
            for (slot, layer) in ops.iter().enumerate().rev() {
                if let Some(&(gate, _, _)) = layer.iter().find(|&&(_, a, b)| a == q || b == q) {
                    last = Some(gate);
                } else {
                    conjugate[slot].push((
                        if last == Some(GateType::CZ) {
                            GateType::Z
                        } else {
                            GateType::X
                        },
                        face.local(q),
                    ));
                    break;
                }
            }
        }
        for (layer, paulis) in ops.into_iter().zip(conjugate) {
            for (gate, q) in paulis {
                let pos = c
                    .body(c.entry_body())
                    .expect("circuit entry body exists")
                    .ops()
                    .len();
                conjugation_ops.push((
                    pos,
                    Op::Gate {
                        gate,
                        qubits: vec![q],
                    },
                ));
            }
            for (gate, a, b) in layer {
                c.do_gate(gate, [face.local(a), face.local(b)])?;
            }
            c.tick();
        }
        let mut results = BTreeMap::new();
        let mut flags = BTreeMap::new();
        for (p, anc, wall) in read {
            let id = c.measure(PauliBasis::X, [face.local(anc)])[0];
            results.insert(p, id);
            if wall {
                let left = IVec2::new(2 * p.0, 2 * p.1);
                for arm in [left, left + IVec2::new(2, 0)] {
                    let local = face.local(arm);
                    let flag = c.measure(PauliBasis::Z, [local])[0];
                    flags.insert((arm.x / 2, arm.y / 2), flag);
                    // A two-data arm can turn a control fault into a hook.
                    // The returned Z flag selects the Pauli on its last data site.
                    if let Some(targets) = arm_targets.get(&(arm.x, arm.y))
                        && targets.len() == 2
                    {
                        let (_, target, pauli) = *targets
                            .iter()
                            .max_by_key(|e| e.0)
                            .expect("two-target arm is non-empty");
                        frames.push(bloq_ir::lowering::ReadoutFrame {
                            flag,
                            ancilla: local,
                            target,
                            pauli,
                        });
                    }
                    flows.push(
                        Flow::new(PauliMap::empty(), PauliMap::empty())
                            .with_measurements([flag])
                            .with_center(local),
                    );
                }
            }
        }
        let mut retired = BTreeMap::new();
        for y in next..k {
            retired.insert(y, c.measure(PauliBasis::Y, [face.local(data((g, y)))])[0]);
        }
        let mut current = BTreeMap::new();
        for check in &checks {
            let (x, y) = check.pos;
            let p = rel.pauli(check.terms.iter().map(|(&coord, &b)| (index(coord), b)));
            if x < d {
                rel.forget(
                    p,
                    t == 0 && 2 * x > d && checker(x, y) == Basis::Z,
                    reference,
                );
            } else {
                if t == 0 && x > d && checker(x, y) == Basis::X {
                    continue;
                }
                let mut value = Parity::record(results[&check.pos]);
                if check.wall
                    && y == k
                    && let Some(&m) = retired.get(&(k - 1))
                {
                    value.toggle(m);
                }
                // Only overlapping checks on the shared meter columns can
                // invalidate a saved boundary parity.
                for u in (x - 1).max(end - 1)..=(x + 1).min(end) {
                    for v in y - 1..=y + 1 {
                        if let Some((terms, _)) = previous.get(&(u, v))
                            && terms
                                .iter()
                                .filter(|(q, b)| {
                                    check.terms.get(q).is_some_and(|p| p.anticommutes(**b))
                                })
                                .count()
                                % 2
                                != 0
                        {
                            previous.remove(&(u, v));
                        }
                    }
                }
                if let Some(mut result) = rel.measure(p, value.clone()) {
                    // Compare successive outcomes directly when the operator
                    // survives the intervening tip retirement. This keeps a
                    // persistent data fault local in the detector model.
                    if t == 1 && x > d && x < end - 1 && checker(x, y) == Basis::X {
                        result = value.clone();
                    } else if let Some((old_terms, old_value)) = previous.get(&check.pos)
                        && old_terms == &check.terms
                    {
                        result = value.clone();
                        result.xor(old_value);
                    }
                    // A flag on the preceding wall round distinguishes a
                    // branch hook from a fault on just its last data site.
                    let neighbor = match x {
                        x if x == g => Some((g, y + 1)),
                        x if x == g + 2 => Some((g + 1, y)),
                        _ => None,
                    };
                    if let Some(flag) = neighbor.and_then(|pos| previous_flags.get(&pos)) {
                        result.toggle(*flag);
                    }
                    flows.push(result.flow(face.local(IVec2::new(2 * x, 2 * y))));
                }
                current.insert(check.pos, (check.terms.clone(), value));
            }
        }
        previous.retain(|&(x, _), _| x >= end - 1);
        previous.extend(current);
        if t == 0 {
            for (y, bit, op) in &boundaries {
                if let Some(v) = rel.resolve(&rel.pauli([(*bit, Pauli::Z)])) {
                    let mut f = v.flow(face.local(IVec2::new(2 * d, 2 * y)));
                    if faces.has_pipe(Direction::ZMINUS) {
                        f.start = op.clone();
                    }
                    flows.push(f);
                }
            }
        }
        for (y, id) in retired {
            let p = rel.pauli([(index((g, y)), Pauli::Y)]);
            if let Some(v) = rel.measure(p, Parity::record(id)) {
                flows.push(v.flow(face.local(data((g, y)))));
            }
        }
        rel.refresh();
        if t + 1 == n_rounds {
            // Each surviving Z plaquette wholly inside the readout region
            // closes against its own data measurements. Use its last data
            // record as pivot in the terminal detector basis.
            let mut closures = BTreeMap::new();
            for (&center, (terms, syndrome)) in &previous {
                if terms.iter().all(|(&(x, _), &p)| x > g && p == Pauli::Z)
                    && let Some((&last, _)) = terms.last_key_value()
                {
                    closures.insert(last, (center, terms, syndrome));
                }
            }
            let mut measured = BTreeMap::new();
            for x in d..end {
                if x == g {
                    continue;
                }
                for y in 0..d {
                    if clipped_corner(d, (x, y), is_orth_hub) {
                        continue;
                    }
                    let b = Basis::Z;
                    let q = face.local(data((x, y)));
                    let id = c.measure(axis(face.basis(b)), [q])[0];
                    measured.insert((x, y), id);
                    let p = rel.pauli([(index((x, y)), Pauli::from(b))]);
                    if let Some(mut v) = rel.measure(p, Parity::record(id)) {
                        if let Some((center, terms, syndrome)) = closures.get(&(x, y)) {
                            v = (*syndrome).clone();
                            for point in terms.keys() {
                                v.toggle(measured[point]);
                            }
                            if center.0 == g + 2
                                && let Some(&flag) = flags.get(&(g + 1, center.1))
                            {
                                v.toggle(flag);
                            }
                        }
                        terminal_detectors.push(v.clone());
                        flows.push(v.flow(q));
                    }
                }
            }
            final_measured = measured;
            // A shortened cube height can retire several seam sites in
            // the last round. Only the joined wall checks admit the
            // three-record closure below.
            results.retain(|&(x, y), _| x == g && y >= k && y < d);
            final_results = results;
        }
        previous_flags = flags;
    }
    let future = faces.has_pipe(Direction::ZPLUS);
    let edge_readout: Vec<_> = if future {
        Vec::new()
    } else {
        (0..d)
            .map(|y| c.measure(axis(temporal), [face.local(data((d - 1, y)))])[0])
            .collect()
    };
    for (y, _, op) in &boundaries {
        let terms = [(d - 1, y - 1), (d - 1, *y)].map(|p| (index(p), Pauli::X));
        if let Some(mut v) = rel.resolve(&rel.pauli(terms)) {
            // In the final round, the raw wall-check measurement at (g, y)
            // directly measures X(d-1, y-1) X(d-1, y) Z(d+1, y-1) Z(d+1, y), so
            // closing its right arm against the terminal Z readouts yields an exact
            // 3-record local boundary detector (keeping strict matching decomposition).
            if let Some(&syndrome) = final_results.get(&(g, *y))
                && let (Some(&m0), Some(&m1)) = (
                    final_measured.get(&(g + 1, y - 1)),
                    final_measured.get(&(g + 1, *y)),
                )
            {
                v = Parity::record(syndrome);
                v.toggle(m0);
                v.toggle(m1);
            } else {
                loop {
                    let current = v.ids.len();
                    let best = terminal_detectors
                        .iter()
                        .map(|other| {
                            let mut next = v.clone();
                            next.xor(other);
                            next
                        })
                        .min_by_key(|p| p.ids.len());
                    match best {
                        Some(p) if p.ids.len() < current => v = p,
                        _ => break,
                    }
                }
            }
            if let Some(&flag) = previous_flags.get(&(g, y + 1)) {
                v.toggle(flag);
            }
            if !future {
                v.toggle(edge_readout[*y as usize - 1]);
                v.toggle(edge_readout[*y as usize]);
            }
            let mut f = v.flow(face.local(IVec2::new(2 * d, 2 * y)));
            if future {
                f.end = op.clone();
            }
            flows.push(f);
        }
    }
    let output = rel.pauli(
        (0..d)
            .map(|x| (index((x, middle)), Pauli::X))
            .chain([(reference, Pauli::Z)]),
    );
    let v = rel.resolve(&output).ok_or(CompileError::SpatialYRelation)?;
    // The signed cap relation fixes whether its retiring Y eigenstates
    // must be complex conjugated to realize the graph's Y effect.
    if v.negative {
        let entry = c.entry_body();
        let ops = c
            .body_mut(entry)
            .expect("circuit entry body exists")
            .ops_mut();
        for (index, op) in conjugation_ops.into_iter().rev() {
            ops.insert(index, op);
        }
    }
    let mut gateway = ObservableGateway::new();
    gateway.insert(
        LocalStabilizer::new(Pauli::Y, Connectivity::ISOLATED.with_pipe(dir)),
        GatewayEntry {
            measurements: vec![ChunkMeasurements {
                chunk_index: 0,
                measurements: v.ids.into_iter().collect(),
            }],
            operator_in: PauliMap::empty(),
            operator_out: PauliMap::empty(),
        },
    );
    let mut cap = LoweringTemplate::from_chunks_with_commuting_feedback(
        vec![ChunkOrLoop::Single(Box::new(Chunk { circuit: c, flows }))],
        gateway,
    )?;
    Arc::make_mut(&mut cap.program_template).readout_frames = frames;
    Ok(Arc::new(cap))
}
