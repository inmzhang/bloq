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

use super::mixed_seam::{LINK, TwoArmCheck, controlled_pauli};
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
    // Match the X-prepared floor until the midpoint and the Z readout
    // thereafter. The wider and small-distance schedules retain a static
    // Z edge. At most one basis is measured on the exterior in each round.
    let outer = if schedule::slots(d) == 4 && width < d && d - k < d / 2 {
        Basis::X
    } else {
        Basis::Z
    };
    let end = d + width;
    let mut checks = BTreeMap::new();
    for x in 0..=end {
        for y in 0..=d {
            let b = checker(x, y);
            if y == 0 && b != Basis::Z
                || y == d && b != if x <= g { Basis::Z } else { Basis::X }
                || x == 0 && b != Basis::X
                || x == end && b != outer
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

fn wall_check(clock: schedule::Round, b: Basis) -> TwoArmCheck {
    if b == Basis::Z && !clock.short() {
        TwoArmCheck::FlaggedCat
    } else {
        TwoArmCheck::ParityMeter
    }
}

pub(super) fn cube(
    kind: bloq_graph::CubeKind,
    conn: Connectivity,
    d: u32,
    rounds: u32,
    faces: Connectivity,
) -> Result<CompiledTemplate, CompileError> {
    if rounds != d {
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
        let k = face.d - t as i32;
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
                    let mut slots = vec![None; schedule::slots(face.d)];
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
                            opposed: has_opposite,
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
    if rounds != distance {
        return Err(CompileError::SpatialYRelation);
    }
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
    let mut final_measured = BTreeMap::new();
    let mut final_results = BTreeMap::new();
    let n_rounds = rounds as usize;
    let reverse = Some(dir.negate()) != faces.spatial_pipes().next();
    for t in 0..n_rounds {
        if t > 0 {
            c.tick();
        }
        let k = d - t as i32;
        let clock = schedule::Round {
            d,
            k,
            reflected: reverse,
            opposed: faces.has_pipe(dir),
        };
        let checks = geometry(d, k, width);
        let mut ops = vec![Vec::new(); schedule::slots(d)];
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
                let kind = wall_check(clock, b);
                if clock.short() {
                    // A fresh |0> link leaves the ideal arm unchanged. An X
                    // on the link now propagates to just the second data
                    // site and cancels out of the subsequent parity readout.
                    let early = [left, right][clock.early_arm()];
                    ops[1].push((GateType::CX, link, early));
                }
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
                c.do_gate(super::utils::reset_gate(face.basis(b)), [face.local(left)])?;
            }
            for (&p, &term) in &check.terms {
                if check.wall && term == Pauli::Y {
                    if clock.reversed() {
                        // In the reversed sweep the right arm reaches the
                        // retiring site before its two unjoined neighbors.
                        // Include Y in the check before crossing them.
                        ops[0].push((GateType::CY, right, data(p)));
                    }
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
                let phys_basis = face.basis(effective);
                if check.wall
                    && anc == left
                    && matches!(wall_check(clock, b), TwoArmCheck::ParityMeter)
                {
                    parity_targets.entry(y).or_default().push(face.local(q));
                }
                if check.wall {
                    ops[slot].push((controlled_pauli(phys_basis), anc, q));
                } else {
                    debug_assert_eq!(effective, b);
                    let (ctrl, targ) = match phys_basis {
                        Basis::X => (anc, q),
                        Basis::Z => (q, anc),
                    };
                    ops[slot].push((GateType::CX, ctrl, targ));
                }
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
            if wall
                && matches!(
                    wall_check(clock, checker(p.0, p.1)),
                    TwoArmCheck::ParityMeter
                )
            {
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
                        pauli: axis(face.basis(checker(p.0, p.1))),
                    });
                }
                continue;
            }
            let meas_basis = if wall {
                PauliBasis::X
            } else {
                axis(face.basis(checker(p.0, p.1)))
            };
            let id = c.measure(meas_basis, [face.local(anc)])[0];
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
        let retired_y = k - 1;
        let retired = c.measure(PauliBasis::Y, [face.local(data((g, retired_y)))])[0];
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
                if check.wall && y == k && !clock.reversed() {
                    value.toggle(retired);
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
        let p = rel.pauli([(index((g, retired_y)), Pauli::Y)]);
        if let Some(v) = rel.measure(p, Parity::record(retired)) {
            flows.push(v.flow(face.local(data((g, retired_y)))));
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
                        flows.push(v.flow(q));
                    }
                }
            }
            final_measured = measured;
            results.retain(|&(x, y), _| x == g && y >= 1 && y < d);
            // Closing against the two arms requires their bare product,
            // without the tip Y recorded by the reversed sweep.
            if clock.reversed() {
                results.get_mut(&(g, k)).expect("last tip").toggle(retired);
            }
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
        if rel.resolve(&rel.pauli(terms)).is_some() {
            // In the final round (k = 1), every boundary wall check (g, y)
            // directly measures X(d-1, y-1) X(d-1, y) Z(d+1, y-1) Z(d+1, y), so
            // closing the syndrome against the two right-arm readouts gives a local detector.
            let mut v = final_results[&(g, *y)].clone();
            v.toggle(final_measured[&(g + 1, y - 1)]);
            v.toggle(final_measured[&(g + 1, *y)]);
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

    #[test]
    fn both_faces_retire_one_site_per_six_tick_round() {
        use bloq_circuit::Op;

        let d = 9;
        let faces = Connectivity::ISOLATED
            .with_pipe(Direction::XPLUS)
            .with_pipe(Direction::XMINUS);
        for dir in faces.spatial_pipes() {
            let tpl = compile(
                dir,
                Basis::X,
                d,
                d,
                crate::signature::LayerSchedule::SpatialY(faces),
                d - 1,
            )
            .unwrap();
            let c = &tpl.program_template.circuit;
            let face = Face::new(dir.negate(), Basis::X, d);
            let mut outer_checks = vec![0; d as usize];
            let mut tick = 0;
            let mut retirements = Vec::new();
            let mut occupied = crate::FxSet::default();
            for op in c.body(c.entry_body()).unwrap().ops() {
                match op {
                    Op::Tick => {
                        assert!(!occupied.is_empty());
                        tick += 1;
                        occupied.clear();
                    }
                    Op::Gate { gate, qubits } => {
                        match gate {
                            GateType::RX | GateType::RZ => assert_eq!(tick % 6, 0),
                            GateType::CX | GateType::CZ | GateType::CY => {
                                assert!((1..=4).contains(&(tick % 6)));
                                for pair in qubits.as_chunks::<2>().0 {
                                    assert_eq!((pair[0] - pair[1]).abs(), IVec2::ONE);
                                }
                            }
                            _ => panic!("unexpected gate {gate}"),
                        }
                        assert!(qubits.iter().all(|q| occupied.insert(*q)));
                    }
                    Op::Measure { basis, qubits, .. } => {
                        assert_eq!(tick % 6, 5);
                        assert!(qubits.iter().all(|q| occupied.insert(*q)));
                        let t = tick / 6;
                        for q in qubits {
                            let a = face.to_canonical(*q + (2 * face.d + 2) * face.normal);
                            if a.x == 2 * (2 * face.d - 1) {
                                let outer = if t < d / 2 {
                                    PauliBasis::X
                                } else {
                                    PauliBasis::Z
                                };
                                assert_eq!(*basis, outer);
                                outer_checks[t as usize] += 1;
                            }
                        }
                        if *basis == PauliBasis::Y {
                            retirements.extend(qubits.iter().map(|_| tick));
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!(tick + 1, 6 * d);
            assert!(outer_checks.iter().all(|&n| n > 0));
            assert_eq!(retirements, (0..d).map(|t| 6 * t + 5).collect::<Vec<_>>());
        }
    }

    #[test]
    fn non_wall_z_checks_use_rz_mz_and_cx_in_both_temporal_bases() {
        let d = 3u32;
        for temporal in [Basis::X, Basis::Z] {
            let faces = Connectivity::ISOLATED
                .with_pipe(Direction::XPLUS)
                .with_pipe(Direction::ZMINUS)
                .with_pipe(Direction::ZPLUS);
            let tpl = compile(
                Direction::XMINUS,
                temporal,
                d,
                d,
                crate::signature::LayerSchedule::SpatialY(faces),
                d,
            )
            .unwrap();
            let face = Face::new(Direction::XPLUS, temporal, d);
            let circuit = &tpl.program_template.circuit;
            let body = circuit.body(circuit.entry_body()).unwrap();

            // Check that every CZ touches a mixed-wall arm ancilla (canonical x in {2d, 2d+2}
            // and retired y >= 2*k_t) and that non-wall Z ancillas strictly use RZ/M and CX(data->anc).
            let mut round = 0usize;
            let mut ticks_in_round = 0usize;
            for op in body.ops() {
                match op {
                    bloq_circuit::Op::Tick => {
                        ticks_in_round += 1;
                        if ticks_in_round == schedule::slots(d as i32) + 2 {
                            round += 1;
                            ticks_in_round = 0;
                        }
                    }
                    bloq_circuit::Op::Gate {
                        gate: GateType::CZ,
                        qubits,
                    } => {
                        let k = d as i32 - round as i32;
                        for pair in qubits.as_chunks::<2>().0 {
                            let anc = pair[0];
                            // Convert cap-local coordinate back to canonical coordinate
                            let a = face.to_canonical(anc + (2 * d as i32 + 2) * face.normal);
                            let x = a.x / 2;
                            let y = a.y / 2;
                            assert!(
                                (x == d as i32 || x == d as i32 + 1) && y >= k && y < d as i32,
                                "unexpected non-wall CZ at canonical ({x}, {y}) in round {round} (k={k}, temporal={temporal:?})"
                            );
                        }
                    }
                    bloq_circuit::Op::Gate {
                        gate: gate @ (GateType::RX | GateType::RZ),
                        qubits,
                    } => {
                        let k = d as i32 - round as i32;
                        for &q in qubits {
                            let a = face.to_canonical(q + (2 * d as i32 + 2) * face.normal);
                            // Ancillas have even canonical coords
                            if a.x % 2 == 0 && a.y % 2 == 0 {
                                let (x, y) = (a.x / 2, a.y / 2);
                                let is_wall_arm =
                                    (x == d as i32 || x == d as i32 + 1) && y >= k && y < d as i32;
                                if !is_wall_arm {
                                    let expected =
                                        super::super::utils::reset_gate(face.basis(checker(x, y)));
                                    assert_eq!(
                                        *gate, expected,
                                        "non-wall check ({x},{y}) reset mismatch in round {round} (temporal={temporal:?})"
                                    );
                                }
                            }
                        }
                    }
                    bloq_circuit::Op::Gate {
                        gate: GateType::CX,
                        qubits,
                    } => {
                        let k = d as i32 - round as i32;
                        for pair in qubits.as_chunks::<2>().0 {
                            let ca = face.to_canonical(pair[0] + (2 * d as i32 + 2) * face.normal);
                            let cb = face.to_canonical(pair[1] + (2 * d as i32 + 2) * face.normal);
                            let a_even = ca.x % 2 == 0 && ca.y % 2 == 0;
                            let b_even = cb.x % 2 == 0 && cb.y % 2 == 0;
                            if a_even ^ b_even {
                                let anc = if a_even { ca } else { cb };
                                let (x, y) = (anc.x / 2, anc.y / 2);
                                let is_wall_arm =
                                    (x == d as i32 || x == d as i32 + 1) && y >= k && y < d as i32;
                                if !is_wall_arm {
                                    let phys = face.basis(checker(x, y));
                                    assert_eq!(
                                        a_even,
                                        phys == Basis::X,
                                        "non-wall check ({x},{y}) CX direction mismatch in round {round} (temporal={temporal:?})"
                                    );
                                }
                            }
                        }
                    }
                    bloq_circuit::Op::Measure { basis, qubits, .. } => {
                        let k = d as i32 - round as i32;
                        for &q in qubits {
                            let a = face.to_canonical(q + (2 * d as i32 + 2) * face.normal);
                            if a.x % 2 == 0 && a.y % 2 == 0 {
                                let (x, y) = (a.x / 2, a.y / 2);
                                let is_wall_arm =
                                    (x == d as i32 || x == d as i32 + 1) && y >= k && y < d as i32;
                                if !is_wall_arm {
                                    assert_eq!(
                                        *basis,
                                        axis(face.basis(checker(x, y))),
                                        "non-wall check ({x},{y}) measurement basis mismatch in round {round} (temporal={temporal:?})"
                                    );
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}
