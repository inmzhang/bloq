//! Syndrome extraction around a dislocation retiring the shared seam.
//! The canonical coordinates describe an east-facing cap, including its
//! neighbouring cube. The cap owns the extension and the two check columns
//! flanking the seam.
mod relation;
mod schedule;

use std::collections::BTreeMap;
use std::sync::Arc;

use bloq_circuit::{Chunk, ChunkOrLoop, CoordCircuit, Flow, GateType, PauliBasis, PauliMap};
use bloq_graph::{Basis, Direction, Pauli};
use glam::IVec2;

use super::mixed_seam::{LINK, SLOTS, TwoArmCheck, controlled_pauli};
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

/// Cube and cap templates use the same unrolled physical slot clock. At
/// assembly, every member of the spatial-Y group must be repeat-free and share
/// the same tick count so their round boundaries coincide.
pub(crate) fn align(parts: &[&LoweringTemplate]) -> Option<()> {
    let ticks = |part: &LoweringTemplate| -> Option<usize> {
        let c = &part.program_template.circuit;
        if c.has_repeats() {
            return None;
        }
        let body = c.body(c.entry_body())?;
        Some(
            body.ops()
                .iter()
                .filter(|op| matches!(op, bloq_circuit::Op::Tick))
                .count(),
        )
    };
    let expected = ticks(parts.first()?)?;
    parts
        .iter()
        .all(|part| ticks(part) == Some(expected))
        .then_some(())
}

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

fn geometry(d: i32, k: i32, width: i32) -> Vec<Check> {
    let g = d;
    // Keep the configured extension width (`d` by default) with separate
    // interior and outer check meters.
    let end = d + width;
    let mut checks = BTreeMap::new();
    for x in 0..=end {
        for y in 0..=d {
            let b = checker(x, y);
            if y == 0 && b != Basis::Z
                || y == d && b != if x <= g { Basis::Z } else { Basis::X }
                || x == 0 && b != Basis::X
                // Keep the exterior Z boundary fixed as the interior tip retires.
                || x == end && y < d && b != Basis::Z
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
    for y in k..d {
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

fn wall_check(cube_basis: Basis) -> TwoArmCheck {
    match cube_basis {
        Basis::X => TwoArmCheck::ParityMeter,
        Basis::Z => TwoArmCheck::FlaggedCat,
    }
}

/// First unretired seam row `k` at zero-based round `s`.
///
/// When `rounds > d`, surplus rounds wait at the full opening (`k = d`) before
/// retiring one seam site per round so active rounds always satisfy `1 <= k <= d`
/// and the last site retires on the final round.
fn tip_height(d: i32, s: usize, rounds: usize) -> i32 {
    if rounds as i32 > d {
        (d - (s as i32 - (rounds as i32 - d)).max(0)).max(0)
    } else {
        d - ((s as i64 * i64::from(d)) / rounds as i64) as i32
    }
}

pub(super) fn cube(
    kind: bloq_graph::CubeKind,
    conn: Connectivity,
    d: u32,
    rounds: u32,
    faces: Connectivity,
) -> Result<CompiledTemplate, CompileError> {
    debug_assert!(rounds >= 2, "spatial_y::cube requires at least 2 rounds");
    if rounds < 2 {
        return Err(CompileError::SpatialYRelation);
    }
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

    let face_opp = has_opposite.then(|| Face::new(primary_dir.negate(), kind.z(), d));
    let n_rounds = rounds as usize;
    let mut chunks = Vec::with_capacity(n_rounds);
    let mut first_ids = None;
    let mut last_ids = None;
    for t in 0..n_rounds {
        let k = tip_height(face.d, t, n_rounds);
        let patch_t = Patch::from_sorted_tiles(
            regular
                .tiles()
                .iter()
                .map(|tile| {
                    let m = tile.measure_qubit();
                    let opposite = face_opp
                        .as_ref()
                        .filter(|_| (m - IVec2::splat(face.d)).dot(face.normal) < 0);
                    let f = opposite.unwrap_or(&face);
                    let a = f.to_canonical(m);
                    let mut slots = vec![None; SLOTS];
                    for q in tile.active_data_qubits() {
                        let delta = f.to_canonical(q) - a;
                        let b = if tile.basis() == f.temporal {
                            Basis::X
                        } else {
                            Basis::Z
                        };
                        let slot = schedule::Round {
                            d: face.d,
                            k,
                            reflected: opposite.is_some(),
                        }
                        .css(a.x / 2 - face.d, a.y / 2, b, delta);
                        slots[slot] = Some(q);
                    }
                    Tile::new(tile.basis(), m, slots)
                })
                .collect(),
        );
        if t == 0 {
            let built = make_surface_code_cube_chunks(&patch_t, Some(&init), &meas)?;
            let (chunk, ids) = built.init.expect("init chunk built when init map provided");
            first_ids = Some(ids);
            chunks.push(ChunkOrLoop::Single(Box::new(chunk)));
        } else if t + 1 == n_rounds {
            let built = make_surface_code_cube_chunks(&patch_t, None, &meas)?;
            last_ids = Some(built.meas_ids);
            chunks.push(ChunkOrLoop::Single(Box::new(built.meas)));
        } else {
            let chunk = make_surface_code_chunk(&patch_t, None, None)?;
            chunks.push(ChunkOrLoop::Single(Box::new(chunk)));
        }
    }
    let last = chunks.len() - 1;
    let mut selected = build_gateway_from_patch(kind, conn, d, &regular);
    selected.retain_qubits(cube_owns);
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
    width: u32,
) -> Result<CompiledTemplate, CompileError> {
    let face = Face::new(dir.negate(), temporal, distance);
    let crate::signature::LayerSchedule::SpatialY(faces) = schedule else {
        return Err(CompileError::SpatialYRelation);
    };
    let d = distance as i32;
    let width = width as i32;
    let g = d;
    let end = d + width;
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
            rel.assume([(index((x, y)), Pauli::X)]);
            c.do_gate(
                super::utils::reset_gate(temporal),
                [face.local(data((x, y)))],
            )?;
        }
    }
    let mut frames = Vec::new();
    let mut previous = BTreeMap::new();
    let mut previous_flags = BTreeMap::<i32, Parity>::new();
    let mut terminal_detectors = Vec::new();
    let mut final_measured = BTreeMap::new();
    let mut final_results = BTreeMap::new();
    let n_rounds = rounds as usize;
    let reverse = Some(dir.negate()) != faces.spatial_pipes().next();
    for t in 0..n_rounds {
        if t > 0 {
            c.tick();
        }
        let k = tip_height(d, t, n_rounds);
        let clock = schedule::Round {
            d,
            k,
            reflected: reverse,
        };
        let next = tip_height(d, t + 1, n_rounds);
        let checks = geometry(d, k, width);
        let mut ops = vec![Vec::new(); SLOTS];
        let mut read = Vec::new();
        let mut parity_targets = BTreeMap::<i32, Vec<IVec2>>::new();
        for check in &checks {
            let (x, y) = check.pos;
            if x < d {
                continue;
            }
            let b = checker(x, y);

            let left = IVec2::new(2 * x, 2 * y);
            let link = data((x, y));
            let right = left + IVec2::new(2, 0);
            let syndrome = if check.wall { link } else { left };
            if check.wall {
                let kind = wall_check(b);
                for (step, &(a, dest)) in kind.cx().iter().enumerate() {
                    let wires = [left, right, link];
                    let arm = if a == LINK { dest } else { a };
                    let slot = clock.link(y, b, arm, step >= 2);
                    ops[slot].push((GateType::CX, wires[a], wires[dest]));
                }
                for (wire, q) in [(LINK, link), (0, left), (1, right)] {
                    let b = kind.reset_basis(wire);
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
                let slot = if check.wall {
                    clock.wall(y, b, usize::from(anc == right), q.y < anc.y)
                } else {
                    clock.css(x - d, y, b, q - anc)
                };
                if check.wall && b == Basis::X && anc == left {
                    parity_targets.entry(y).or_default().push(face.local(q));
                }
                ops[slot].push((controlled_pauli(face.basis(effective)), anc, q));
            }
            read.push((check.pos, syndrome, check.wall));
        }
        c.tick();
        for layer in ops {
            for (gate, a, b) in layer {
                c.do_gate(gate, [face.local(a), face.local(b)])?;
            }
            c.tick();
        }
        let mut results = BTreeMap::new();
        let mut flags = BTreeMap::<i32, Parity>::new();
        for (p, anc, wall) in read {
            if wall && checker(p.0, p.1) == Basis::X {
                // The link records the XOR of the two arm controls. For odd
                // parity the left arm applies the complement of the right
                // control, leaving its data Pauli as a known byproduct.
                // The product of the two X readouts measures the joined check.
                let left = IVec2::new(2 * p.0, 2 * p.1);
                let right = left + IVec2::new(2, 0);
                let parity = c.measure(PauliBasis::Z, [face.local(anc)])[0];
                let arms = c.measure(PauliBasis::X, [face.local(left), face.local(right)]);
                let mut syndrome = Parity::record(arms[0]);
                syndrome.toggle(arms[1]);
                results.insert(p, syndrome);
                for &target in &parity_targets[&p.1] {
                    frames.push(bloq_ir::lowering::ReadoutFrame {
                        flag: parity,
                        ancilla: face.local(left),
                        target,
                        pauli: axis(temporal),
                    });
                }
                continue;
            }
            let id = c.measure(PauliBasis::X, [face.local(anc)])[0];
            results.insert(p, Parity::record(id));
            if wall {
                let left = IVec2::new(2 * p.0, 2 * p.1);
                for arm in [left, left + IVec2::new(2, 0)] {
                    let local = face.local(arm);
                    let flag = c.measure(PauliBasis::Z, [local])[0];
                    // Both arms visit their southern site after the opposite-basis
                    // neighbor has crossed it. Fold the hook into that neighbor's
                    // next comparison, including a newly joined check at the tip.
                    flags.entry(p.1 - 1).or_default().toggle(flag);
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
                let mut value = results[&check.pos].clone();
                if check.wall
                    && y == k
                    && let Some(&m) = retired.get(&(k - 1))
                {
                    value.toggle(m);
                }
                if let Some(mut result) = rel.measure(p, value.clone()) {
                    // Compare successive outcomes directly when the operator
                    // survives the intervening tip retirement. This keeps a
                    // persistent data fault local in the detector model.
                    // Each extension-only X check has its own known opening sign.
                    if t == 0 && x > d && checker(x, y) == Basis::X {
                        result = value.clone();
                    } else if let Some((old_terms, old_value)) = previous.get(&check.pos)
                        && old_terms == &check.terms
                    {
                        result = value.clone();
                        result.xor(old_value);
                    }
                    if x == g
                        && let Some(flags) = previous_flags.get(&y)
                    {
                        result.xor(flags);
                    }
                    flows.push(result.flow(face.local(IVec2::new(2 * x, 2 * y))));
                }
                current.insert(check.pos, (check.terms.clone(), value));
            }
        }
        previous = current;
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
                    let b = Basis::Z;
                    let q = face.local(data((x, y)));
                    let id = c.measure(axis(face.basis(b)), [q])[0];
                    measured.insert((x, y), id);
                    let p = rel.pauli([(index((x, y)), Pauli::from(b))]);
                    if let Some(mut v) = rel.measure(p, Parity::record(id)) {
                        if let Some((_center, terms, syndrome)) = closures.get(&(x, y)) {
                            v = (*syndrome).clone();
                            for point in terms.keys() {
                                v.toggle(measured[point]);
                            }
                        }
                        terminal_detectors.push(v.clone());
                        flows.push(v.flow(q));
                    }
                }
            }
            final_measured = measured;
            // A shortened layer can retire several sites in its final round.
            // Only joined checks close against the two right-arm data readouts.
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
            // closing the syndrome against the two right-arm readouts gives a local detector.
            if let Some(syndrome) = final_results.get(&(g, *y))
                && let (Some(&m0), Some(&m1)) = (
                    final_measured.get(&(g + 1, y - 1)),
                    final_measured.get(&(g + 1, *y)),
                )
            {
                v = syndrome.clone();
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
            if let Some(flags) = previous_flags.get(y) {
                v.xor(flags);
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
    let mut gateway = ObservableGateway::new();
    // Conjugating all retiring Y eigenvalues flips only the logical parity.
    gateway.spatial_y_sign = v.negative;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tip_height_holds_opening_for_extended_rounds_and_preserves_nominal() {
        for d in [3, 5, 7] {
            // R = d: k = d, d-1, ..., 1, next = 0.
            let nom: Vec<i32> = (0..=d as usize)
                .map(|s| tip_height(d, s, d as usize))
                .collect();
            assert_eq!(nom, (0..=d).rev().collect::<Vec<_>>());
            // R = d + 1: holds k = d once at s = 0, 1, then descends to 0.
            let plus1: Vec<i32> = (0..=(d + 1) as usize)
                .map(|s| tip_height(d, s, (d + 1) as usize))
                .collect();
            assert_eq!(plus1[0], d);
            assert_eq!(plus1[1], d);
            assert_eq!(*plus1.last().unwrap(), 0);
            // R = d + 3: holds k = d for s = 0..=3, active rounds stay >= 1.
            let r = (d + 3) as usize;
            for s in 0..r {
                let k = tip_height(d, s, r);
                assert!((1..=d).contains(&k), "d={d} R={r} s={s} gave k={k}");
            }
            assert_eq!(tip_height(d, r, r), 0);
        }
    }

    #[test]
    fn align_rejects_repeated_template_even_with_same_top_level_ticks() {
        let mut flat = CoordCircuit::new();
        flat.tick();
        let flat_tpl = LoweringTemplate::from_chunks(
            vec![ChunkOrLoop::Single(Box::new(Chunk {
                circuit: flat,
                flows: Vec::new(),
            }))],
            ObservableGateway::new(),
        )
        .unwrap();

        let mut body = CoordCircuit::new();
        body.tick();
        let looped_tpl = LoweringTemplate::from_chunks(
            vec![ChunkOrLoop::Loop {
                body: vec![Chunk {
                    circuit: body,
                    flows: Vec::new(),
                }],
                repetitions: 2,
            }],
            ObservableGateway::new(),
        )
        .unwrap();

        assert!(align(&[&flat_tpl, &flat_tpl]).is_some());
        assert!(align(&[&flat_tpl, &looped_tpl]).is_none());
    }
}
