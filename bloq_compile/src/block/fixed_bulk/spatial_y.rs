//! Syndrome extraction around a dislocation retiring the shared seam.
//! The canonical coordinates describe an east-facing cap, including its
//! neighbouring cube. The cap owns the extension and the two check columns
//! flanking the seam.
mod relation;
mod schedule;

use std::collections::BTreeMap;
use std::sync::Arc;

use bloq_circuit::{Chunk, ChunkOrLoop, CoordCircuit, GateType, PauliBasis, PauliMap};
use bloq_graph::{Basis, Direction, Pauli};
use glam::IVec2;

use super::diagonal;
use super::mixed_seam::{LINK, SLOTS, TwoArmCheck, controlled_pauli};
use super::observable::{
    build_gateway_from_patch, cube_operator_faces, resolve_gateway_measurements_at,
};
use super::utils::make_surface_code_cube_chunks;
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

impl diagonal::Seam {
    /// The two CSS checks straddling the live seam have to finish before
    /// their ancillas become the next pair of arms. Count columns toward
    /// the seam on both sides. The far end of the cap closes separately.
    fn retiring(self, host: bool, b: Basis, bottom: bool, v: IVec2) -> usize {
        let inward = (v.x > 0) == host;
        let north = v.y > 0;
        let forward = self.early == 1;
        if bottom {
            return if north {
                1 + usize::from(inward != forward)
            } else {
                3
            };
        }
        match (host, b) {
            (true, Basis::X) => 4 + self.early + 2 * usize::from(!inward) + usize::from(north),
            (true, Basis::Z) => 2 + 2 * usize::from(!north) + usize::from(inward == forward),
            (false, Basis::Z) => {
                1 + usize::from(inward)
                    + usize::from(inward != north)
                        * (1 + usize::from(inward == forward) + usize::from(!inward))
            }
            (false, Basis::X) if forward => 4 + 2 * usize::from(inward) + usize::from(!north),
            (false, Basis::X) if inward => 6 + usize::from(north),
            (false, Basis::X) => 5 + 3 * usize::from(!north),
        }
    }
}

struct Check {
    pos: Point,
    terms: BTreeMap<Point, Pauli>,
    wall: bool,
}

fn checker(x: i32, y: i32) -> Basis {
    if (x + y) % 2 == 0 { Basis::X } else { Basis::Z }
}

fn geometry(d: i32, k: i32, width: i32, open_y0: bool) -> Vec<Check> {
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
            if open_y0 && x == g && y == 0 {
                // When the host cube has an open transverse spatial pipe on the
                // cap's `y = 0` side, `(g, 0)` is the shared 3-body corner check
                // touching `(d - 1, -1)` in the transverse neighbor.
                terms.insert((d - 1, -1), Pauli::Z);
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

/// Build one cube tile in a spatial-Y component: standard `LayerSchedule::Padded`
/// in the bulk, or the static 0/1/2-column rim adapter on any stripe in `rim_faces`.
pub(super) fn make_host_tile(
    spec: &super::grid::TileSpec,
    pos: IVec2,
    d: u32,
    temporal: Basis,
    cap_faces: Connectivity,
    rim_faces: Connectivity,
) -> Tile {
    let mut rim_iter = rim_faces.spatial_pipes();
    let rims = [rim_iter.next(), rim_iter.next()];
    debug_assert!(
        rim_iter.next().is_none(),
        "valid spatial-Y cubes have at most two opposite rim stripes"
    );
    let opposed = rims[1].is_some();
    let to_canon_vertical = |face: &Face| {
        if face.normal.x != 0 {
            spec.is_vertical
        } else {
            !spec.is_vertical
        }
    };
    let direct_cap_cv = |base_cv: bool, is_fam_a: bool, interior_y: bool| -> bool {
        if spec.basis == temporal {
            true
        } else if is_fam_a && interior_y {
            false
        } else {
            base_cv
        }
    };
    let build_from_word = |face: &Face, a: IVec2, word: [usize; 4]| {
        let mut slots = vec![None; SLOTS];
        for &corner in &spec.active {
            let q = pos + corner.to_ivec2();
            let delta = face.to_canonical(q) - a;
            slots[word[schedule::CapClock::corner_index(delta)]] = Some(q);
        }
        Tile::new(spec.basis, pos, slots)
    };

    // At d == 3 with opposed rim stripes, the cube has only two interior
    // columns (h = -2, -1 in the FAM_A cap's canonical frame), bridged directly.
    if opposed && d == 3 {
        let fam_a_dir = rims
            .into_iter()
            .flatten()
            .find(|&dir| schedule::CapClock::new(dir, temporal).is_fam_a())
            .expect("opposed spatial-Y rims always contain one Family::A direction");
        let face = Face::new(fam_a_dir, temporal, d);
        let a = face.to_canonical(pos);
        let h = a.x / 2 - face.d;
        let mut cv = to_canon_vertical(&face);
        let on_direct_cap = (h == -1 && cap_faces.has_pipe(fam_a_dir))
            || (h == -2 && cap_faces.has_pipe(fam_a_dir.negate()));
        if on_direct_cap {
            cv = direct_cap_cv(cv, h == -1, a.y > 0 && a.y < 2 * face.d);
        }
        if let Some(word) = schedule::CapClock::opposed_d3_word(h, cv) {
            return build_from_word(&face, a, word);
        }
    }

    // For single rims (any d) and opposed rims at d >= 5 (whose rim widths sum
    // to at most 3 <= d - 1 and never overlap), check each active rim stripe.
    for dir in rims.into_iter().flatten() {
        let face = Face::new(dir, temporal, d);
        let a = face.to_canonical(pos);
        let h = a.x / 2 - face.d;
        let clock = schedule::CapClock::new(dir, temporal);
        let interior_y = a.y > 0 && a.y < 2 * face.d;
        let is_direct_cap = cap_faces.has_pipe(dir);
        let base_cv = to_canon_vertical(&face);
        let mut cv = base_cv;
        if is_direct_cap && h == -1 {
            cv = direct_cap_cv(base_cv, clock.is_fam_a(), interior_y);
        } else if d <= 5
            && is_direct_cap
            && h == -2
            && clock.is_fam_a()
            && spec.basis == temporal
            && interior_y
            && schedule::CapClock::rim_width(dir, temporal) == 2
        {
            // At d <= 5, `h = -2` directly borders `h = -1` across the 2-col
            // bridge; keep canonical-X vertical so it cannot collide `(H, H)`.
            cv = true;
        }
        if let Some(word) = schedule::CapClock::host_rim_word(dir, temporal, d, h, cv) {
            return build_from_word(&face, a, word);
        }
        // Even on 0-column exact-match caps ((X, +X) and (Z, +Y)), an interior
        // `h = -1` tile on a spatial cube whose hook was adjusted above must
        // emit the adjusted `Padded` hook.
        if is_direct_cap && h == -1 && cv != base_cv {
            let phys_vertical = if face.normal.x != 0 { cv } else { !cv };
            return super::utils::make_cube_tile(
                spec.basis,
                pos,
                &spec.active,
                phys_vertical,
                crate::signature::LayerSchedule::Padded,
            );
        }
    }

    super::utils::make_cube_tile(
        spec.basis,
        pos,
        &spec.active,
        spec.is_vertical,
        crate::signature::LayerSchedule::Padded,
    )
}

pub(super) fn cube(
    kind: bloq_graph::CubeKind,
    conn: Connectivity,
    d: u32,
    rounds: u32,
    cap_faces: Connectivity,
    rim_faces: Connectivity,
    diagonal: bool,
) -> Result<CompiledTemplate, CompileError> {
    if rounds != d {
        return Err(CompileError::SpatialYRelation);
    }
    let di = d as i32;
    let (regular, mut init, mut meas) = super::build_cube_patch(
        kind,
        conn,
        d,
        if diagonal {
            crate::signature::LayerSchedule::Compact
        } else {
            crate::signature::LayerSchedule::SpatialY {
                cap_faces,
                rim_faces,
            }
        },
    );
    let cube_owns = |q: IVec2| {
        cap_faces
            .spatial_pipes()
            .all(|dir| (q - IVec2::splat(di)).dot(dir.to_ivec3().truncate()) < di)
    };
    let patch = Patch::from_sorted_tiles(
        regular
            .tiles()
            .iter()
            .filter(|tile| cube_owns(tile.measure_qubit()))
            .cloned()
            .collect(),
    );
    init.retain(|&q, _| cube_owns(q));
    meas.retain(|&q, _| cube_owns(q));

    let patch = if diagonal {
        // Fix the bulk frame once for the host, including an opposed pair.
        let along_x = rim_faces
            .spatial_pipes()
            .next()
            .map_or(kind.x() == kind.z(), |dir| dir.to_ivec3().x != 0);
        let frame = Face::new(
            if along_x {
                Direction::XPLUS
            } else {
                Direction::YPLUS
            },
            kind.z(),
            d,
        );
        diagonal::map_patch(&patch, |b, v| {
            diagonal::Layer::SpatialY.offset()
                + diagonal::bulk(
                    frame.basis(b),
                    IVec2::new(v.dot(frame.normal), v.dot(frame.tangent)),
                )
        })
    } else {
        patch
    };
    let n_rounds = rounds as usize;
    let built = make_surface_code_cube_chunks(&patch, Some(&init), &meas)?;
    let (init_chunk, first_ids) = built.init.expect("init chunk built when init map provided");
    let mut chunks = Vec::with_capacity(n_rounds);
    chunks.push(ChunkOrLoop::Single(Box::new(init_chunk)));
    for _ in 1..n_rounds.saturating_sub(1) {
        chunks.push(ChunkOrLoop::Single(Box::new(built.bulk.clone())));
    }
    chunks.push(ChunkOrLoop::Single(Box::new(built.meas)));
    let last = chunks.len() - 1;
    let mut selected = build_gateway_from_patch(kind, conn, d, &patch);
    selected.retain_qubits(cube_owns);
    let gateway = resolve_gateway_measurements_at(
        selected,
        &chunks,
        last,
        [(0, first_ids), (last, built.meas_ids)]
            .into_iter()
            .collect(),
        |key| cube_operator_faces(kind, d, key),
    );
    let mut tpl = LoweringTemplate::from_chunks(chunks, gateway)?;
    if diagonal {
        diagonal::pipeline(
            &mut tpl,
            diagonal::Layer::SpatialY,
            &[diagonal::Round {
                dual: kind.z() == Basis::Z,
                ..Default::default()
            }],
        );
    }
    Ok(Arc::new(tpl))
}

fn dir_from_unit_2d(v: IVec2) -> Direction {
    match (v.x, v.y) {
        (1, 0) => Direction::XPLUS,
        (-1, 0) => Direction::XMINUS,
        (0, 1) => Direction::YPLUS,
        (0, -1) => Direction::YMINUS,
        _ => unreachable!("unit 2D vector must be a cardinal spatial direction"),
    }
}

pub(super) fn compile(
    dir: Direction,
    temporal: Basis,
    distance: u32,
    rounds: u32,
    schedule: crate::signature::LayerSchedule,
    width: u32,
    diagonal: bool,
) -> Result<CompiledTemplate, CompileError> {
    if rounds != distance {
        return Err(CompileError::SpatialYRelation);
    }
    let face = Face::new(dir.negate(), temporal, distance);
    let crate::signature::LayerSchedule::SpatialY {
        cap_faces: faces, ..
    } = schedule
    else {
        return Err(CompileError::SpatialYRelation);
    };
    let open_y0 = faces.has_open_edge(dir_from_unit_2d(-face.tangent));
    let d = distance as i32;
    let width = width as i32;
    let g = d;
    let end = d + width;
    let extra_y0 = (end * d) as usize;
    let num = (end * d + 1 + d / 2) as usize;
    let index = |(x, y): Point| {
        if y == -1 {
            debug_assert_eq!(x, d - 1);
            extra_y0
        } else {
            (x * d + y) as usize
        }
    };
    let mut rel = Relations::new(num);
    let middle = d / 2;
    let y_rx = middle + (middle & 1);
    let mut c = CoordCircuit::new();
    let mut flows = Vec::new();
    let boundaries: Vec<_> = (1..d)
        .filter(|&y| checker(d, y) == Basis::X)
        .enumerate()
        .map(|(j, y)| {
            let ends = [(d - 1, y - 1), (d - 1, y)];
            let bit = extra_y0 + 1 + j;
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
    // Construct the spatial-Y observable gateway (Y_L -> X_L) algebraically:
    // 1. Multiply upper-seam RX initializations `y in [y_rx, d)` (+1) and all
    //    Round-0 Z checks with `2*x > d` (host cube supplies `x < d`, cap supplies
    //    seam `x == g`). This sweeps Z_L onto the seam, leaving X_L on the host,
    //    `Y` on upper seam `[y_rx, d)`, and `Z` on lower seam `[0, y_rx)` with
    //    phase `(+i) * (-i)^(d - y_rx) = (-1)^(middle - y_rx / 2)`.
    // 2. Upper seam qubits `[y_rx, d)` cancel directly in their retiring MY (+1).
    // 3. Each lower seam pair `{y-1, y}` (`y in {1, 3, ..., y_rx - 1}`, checker X)
    //    retires before the final round (`rounds == d`): seam X check `(g, y)` in
    //    `y`'s retirement round turns `Z Z -> -Y Y` (-1 phase, absorbed by both
    //    retiring MYs) and places `X(g-1, y-1) X(g-1, y)` on the host, cancelled
    //    in the final round by the mixed-wall parity meter `(g, y)` plus terminal
    //    Z readouts on `(g+1, y-1..=y)`.
    // Total phase is `(-1)^middle`, invariant under `X <-> Z` duality because
    // the `1 + d` Y-operators involved are always even in number.
    let mut gateway_parity = Parity {
        ids: Default::default(),
        negative: (middle as usize % 2) == 1,
    };
    let clock = schedule::CapClock::new(dir.negate(), temporal);
    let seam = diagonal::Seam {
        early: usize::from(face.normal.x + face.normal.y > 0),
    };
    let mut timing = Vec::new();
    for t in 0..n_rounds {
        if t > 0 {
            c.tick();
        }
        let k = d - t as i32;
        let checks = geometry(d, k, width, open_y0);
        let mut ops = vec![Vec::new(); if diagonal { diagonal::SLOTS } else { SLOTS }];
        let mut wave = diagonal::Round {
            dual: temporal == Basis::Z,
            ..Default::default()
        };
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
            if check.wall && diagonal {
                let kind = wall_check(b);
                let wires = [left, right, link];
                for (slot, a, dest) in seam.cap_gates(kind, wires.map(|q| face.local(q)), &mut wave)
                {
                    ops[slot].push((GateType::CX, wires[a], wires[dest]));
                }
                for (i, q) in wires.into_iter().enumerate() {
                    c.do_gate(
                        super::utils::reset_gate(seam.reset(kind, i)),
                        [face.local(q)],
                    )?;
                }
            } else if check.wall {
                let kind = wall_check(b);
                for (step, &(a, dest)) in kind.cx().iter().enumerate() {
                    let wires = [left, right, link];
                    let arm = if a == LINK { dest } else { a };
                    let slot = clock.link(b, arm, step >= 2);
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
                    continue;
                }
                let effective = if Pauli::from(b) == term { b } else { b.flip() };
                let anc = if check.wall && effective != b {
                    right
                } else {
                    left
                };
                let q = data(p);
                let slot = if diagonal && check.wall {
                    diagonal::Layer::SpatialY.offset()
                        + seam.data(wall_check(b), usize::from(anc == right), q.y < anc.y)
                } else if diagonal && x <= d + 1 {
                    let t = seam.retiring(x == d, b, y == 0, q - anc);
                    wave.record(face.local(anc), t);
                    t
                } else if diagonal {
                    diagonal::Layer::SpatialY.offset()
                        + diagonal::bulk(b, if seam.early == 1 { q - anc } else { anc - q })
                } else if check.wall {
                    clock.wall(b, usize::from(anc == right), q.y < anc.y)
                } else {
                    clock.css(d, k, x - d, y, b, q - anc)
                };
                if !diagonal && check.wall && b == Basis::X && anc == left {
                    parity_targets.entry(y).or_default().push(face.local(q));
                }
                let phys_basis = face.basis(effective);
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
            if wall && checker(p.0, p.1) == Basis::X {
                // The link records the XOR of the two arm controls. For odd
                // parity the left arm applies the complement of the right
                // control, leaving its data Pauli as a known byproduct.
                // The wave instead corrects the late control before its
                // data gates. Both clocks use the product of the X readouts.
                let left = IVec2::new(2 * p.0, 2 * p.1);
                let right = left + IVec2::new(2, 0);
                let parity = c.measure(PauliBasis::Z, [face.local(anc)])[0];
                let arms = c.measure(PauliBasis::X, [face.local(left), face.local(right)]);
                let mut syndrome = Parity::record(arms[0]);
                syndrome.toggle(arms[1]);
                results.insert(p, syndrome);
                for &target in parity_targets.get(&p.1).into_iter().flatten() {
                    frames.push(bloq_ir::lowering::ReadoutFrame {
                        flag: parity,
                        ancilla: face.local(left),
                        target,
                        pauli: axis(temporal),
                    });
                }
                continue;
            }
            if wall {
                let left = IVec2::new(2 * p.0, 2 * p.1);
                let arms = [left, left + IVec2::new(2, 0)];
                let (syndrome, flag_wires) = if diagonal {
                    (arms[1 - seam.early], [arms[seam.early], anc])
                } else {
                    (anc, arms)
                };
                let id = c.measure(PauliBasis::X, [face.local(syndrome)])[0];
                results.insert(p, Parity::record(id));
                for arm in flag_wires {
                    let local = face.local(arm);
                    let flag = c.measure(PauliBasis::Z, [local])[0];
                    // Fold the hook into the southern neighbor's next
                    // comparison, including a newly joined check at the tip.
                    flags.entry(p.1 - 1).or_default().toggle(flag);
                    flows.push(Parity::record(flag).flow(local));
                }
            } else {
                let basis = axis(face.basis(checker(p.0, p.1)));
                let id = c.measure(basis, [face.local(anc)])[0];
                results.insert(p, Parity::record(id));
            }
        }
        let retired_y = k - 1;
        let retired = c.measure(PauliBasis::Y, [face.local(data((g, retired_y)))])[0];
        if t == 0 {
            for y in 0..=d {
                if checker(g, y) == Basis::Z
                    && let Some(syndrome) = results.get(&(g, y))
                {
                    gateway_parity.xor(syndrome);
                }
            }
        }
        gateway_parity.toggle(retired);
        if retired_y < y_rx
            && checker(g, retired_y) == Basis::X
            && let Some(syndrome) = results.get(&(g, retired_y))
        {
            gateway_parity.xor(syndrome);
        }
        let mut current = BTreeMap::new();
        for check in &checks {
            let (x, y) = check.pos;
            let p = rel.pauli(check.terms.iter().map(|(&coord, &b)| (index(coord), b)));
            if x < d {
                rel.dephase(&p);
            } else {
                let mut value = results[&check.pos].clone();
                if check.wall && y == k {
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
            for y in (1..y_rx).step_by(2) {
                if let Some(syndrome) = results.get(&(g, y))
                    && let (Some(&m0), Some(&m1)) = (
                        final_measured.get(&(g + 1, y - 1)),
                        final_measured.get(&(g + 1, y)),
                    )
                {
                    gateway_parity.xor(syndrome);
                    gateway_parity.toggle(m0);
                    gateway_parity.toggle(m1);
                }
            }
            results.retain(|&(x, y), _| x == g && y >= 1 && y < d);
            final_results = results;
        }
        previous_flags = flags;
        if diagonal {
            timing.push(wave);
        }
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
    let mut gateway = ObservableGateway::new();
    // Conjugating all retiring Y eigenvalues flips only the logical parity.
    gateway.spatial_y_sign = gateway_parity.negative;
    gateway.insert(
        LocalStabilizer::new(Pauli::Y, Connectivity::ISOLATED.with_pipe(dir)),
        GatewayEntry {
            measurements: vec![ChunkMeasurements {
                chunk_index: 0,
                measurements: gateway_parity.ids.into_iter().collect(),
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
    if diagonal {
        diagonal::pipeline(&mut cap, diagonal::Layer::SpatialY, &timing);
    }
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
                crate::signature::LayerSchedule::SpatialY {
                    cap_faces: faces,
                    rim_faces: Connectivity::ISOLATED,
                },
                d,
                false,
            )
            .unwrap();
            let face = Face::new(Direction::XPLUS, temporal, d);
            let circuit = &tpl.program_template.circuit;
            let body = circuit.body(circuit.entry_body()).unwrap();

            // Check that every CZ touches a mixed-wall arm ancilla (canonical x in {2d, 2d+2}
            // and retired y >= 2*k_t) and that non-wall Z ancillas strictly use RZ/M and CX(data->anc).
            let is_wall_arm = |x: i32, y: i32, round: usize| {
                let k = d as i32 - round as i32;
                (x == d as i32 || x == d as i32 + 1) && y >= k && y < d as i32
            };
            let mut round = 0usize;
            let mut ticks_in_round = 0usize;
            for op in body.ops() {
                match op {
                    bloq_circuit::Op::Tick => {
                        ticks_in_round += 1;
                        if ticks_in_round == SLOTS + 2 {
                            round += 1;
                            ticks_in_round = 0;
                        }
                    }
                    bloq_circuit::Op::Gate {
                        gate: GateType::CZ,
                        qubits,
                    } => {
                        for &[anc, _] in qubits.as_chunks::<2>().0 {
                            // Convert cap-local coordinate back to canonical coordinate
                            let a = face.to_canonical(anc + (2 * d as i32 + 2) * face.normal);
                            let (x, y) = (a.x / 2, a.y / 2);
                            assert!(
                                is_wall_arm(x, y, round),
                                "unexpected non-wall CZ at canonical ({x}, {y}) in round {round} (temporal={temporal:?})"
                            );
                        }
                    }
                    bloq_circuit::Op::Gate {
                        gate: gate @ (GateType::RX | GateType::RZ),
                        qubits,
                    } => {
                        for &q in qubits {
                            let a = face.to_canonical(q + (2 * d as i32 + 2) * face.normal);
                            // Ancillas have even canonical coords
                            if a.x % 2 == 0 && a.y % 2 == 0 {
                                let (x, y) = (a.x / 2, a.y / 2);
                                if !is_wall_arm(x, y, round) {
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
                        for &[q0, q1] in qubits.as_chunks::<2>().0 {
                            let ca = face.to_canonical(q0 + (2 * d as i32 + 2) * face.normal);
                            let cb = face.to_canonical(q1 + (2 * d as i32 + 2) * face.normal);
                            let a_even = ca.x % 2 == 0 && ca.y % 2 == 0;
                            let b_even = cb.x % 2 == 0 && cb.y % 2 == 0;
                            if a_even ^ b_even {
                                let anc = if a_even { ca } else { cb };
                                let (x, y) = (anc.x / 2, anc.y / 2);
                                if !is_wall_arm(x, y, round) {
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
                        for &q in qubits {
                            let a = face.to_canonical(q + (2 * d as i32 + 2) * face.normal);
                            if a.x % 2 == 0 && a.y % 2 == 0 {
                                let (x, y) = (a.x / 2, a.y / 2);
                                if !is_wall_arm(x, y, round) {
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

    /// Multiply `phase * pauli` (with `phase in {0, 1, 2, 3}` encoding `i^phase`)
    /// on the right by `rhs` on a single qubit, updating `(phase, pauli)`.
    fn mul_single(phase: &mut u8, lhs: &mut Pauli, rhs: Pauli) {
        let (dp, prod) = match (*lhs, rhs) {
            (Pauli::I, r) => (0, r),
            (l, Pauli::I) => (0, l),
            (l, r) if l == r => (0, Pauli::I),
            (Pauli::X, Pauli::Y) => (1, Pauli::Z),
            (Pauli::Y, Pauli::Z) => (1, Pauli::X),
            (Pauli::Z, Pauli::X) => (1, Pauli::Y),
            (Pauli::Y, Pauli::X) => (3, Pauli::Z),
            (Pauli::Z, Pauli::Y) => (3, Pauli::X),
            (Pauli::X, Pauli::Z) => (3, Pauli::Y),
            _ => unreachable!(),
        };
        *phase = (*phase + dp) & 3;
        *lhs = prod;
    }

    /// Conjugate a phased Pauli string by a self-inverse Clifford `CX(c, t)` or `CZ(c, t)`.
    fn conj_two_qubit(
        phase: &mut u8,
        paulis: &mut BTreeMap<[i32; 2], Pauli>,
        gate: GateType,
        c: [i32; 2],
        t: [i32; 2],
    ) {
        let pc = paulis.get(&c).copied().unwrap_or(Pauli::I);
        let pt = paulis.get(&t).copied().unwrap_or(Pauli::I);
        let (nc, nt, flip_sign) = match gate {
            GateType::CX => {
                let mut ph = 0u8;
                let mut rc = Pauli::I;
                let mut rt = Pauli::I;
                let apply_c = |ph: &mut u8, rc: &mut Pauli, rt: &mut Pauli, p: Pauli| match p {
                    Pauli::I => {}
                    Pauli::X => {
                        mul_single(ph, rc, Pauli::X);
                        mul_single(ph, rt, Pauli::X);
                    }
                    Pauli::Z => mul_single(ph, rc, Pauli::Z),
                    Pauli::Y => {
                        mul_single(ph, rc, Pauli::Y);
                        mul_single(ph, rt, Pauli::X);
                    }
                };
                let apply_t = |ph: &mut u8, rc: &mut Pauli, rt: &mut Pauli, p: Pauli| match p {
                    Pauli::I => {}
                    Pauli::X => mul_single(ph, rt, Pauli::X),
                    Pauli::Z => {
                        mul_single(ph, rc, Pauli::Z);
                        mul_single(ph, rt, Pauli::Z);
                    }
                    Pauli::Y => {
                        mul_single(ph, rc, Pauli::Z);
                        mul_single(ph, rt, Pauli::Y);
                    }
                };
                apply_c(&mut ph, &mut rc, &mut rt, pc);
                apply_t(&mut ph, &mut rc, &mut rt, pt);
                (rc, rt, ph)
            }
            GateType::CZ => {
                let mut ph = 0u8;
                let mut rc = Pauli::I;
                let mut rt = Pauli::I;
                let apply_c = |ph: &mut u8, rc: &mut Pauli, rt: &mut Pauli, p: Pauli| match p {
                    Pauli::I => {}
                    Pauli::X => {
                        mul_single(ph, rc, Pauli::X);
                        mul_single(ph, rt, Pauli::Z);
                    }
                    Pauli::Z => mul_single(ph, rc, Pauli::Z),
                    Pauli::Y => {
                        mul_single(ph, rc, Pauli::Y);
                        mul_single(ph, rt, Pauli::Z);
                    }
                };
                let apply_t = |ph: &mut u8, rc: &mut Pauli, rt: &mut Pauli, p: Pauli| match p {
                    Pauli::I => {}
                    Pauli::X => {
                        mul_single(ph, rc, Pauli::Z);
                        mul_single(ph, rt, Pauli::X);
                    }
                    Pauli::Z => mul_single(ph, rt, Pauli::Z),
                    Pauli::Y => {
                        mul_single(ph, rc, Pauli::Z);
                        mul_single(ph, rt, Pauli::Y);
                    }
                };
                apply_c(&mut ph, &mut rc, &mut rt, pc);
                apply_t(&mut ph, &mut rc, &mut rt, pt);
                (rc, rt, ph)
            }
            other => panic!("unexpected two-qubit gate {other:?}"),
        };
        *phase = (*phase + flip_sign) & 3;
        if nc == Pauli::I {
            paulis.remove(&c);
        } else {
            paulis.insert(c, nc);
        }
        if nt == Pauli::I {
            paulis.remove(&t);
        } else {
            paulis.insert(t, nt);
        }
    }

    #[test]
    fn algebraic_spatial_y_gateway_propagates_exact_signed_y_to_x() {
        use bloq_circuit::Op;
        for d in [3u32, 5, 7, 9] {
            for width in [d, d + 2] {
                for temporal in [Basis::X, Basis::Z] {
                    for dir in [
                        Direction::XPLUS,
                        Direction::XMINUS,
                        Direction::YPLUS,
                        Direction::YMINUS,
                    ] {
                        let host_faces = Connectivity::ISOLATED
                            .with_pipe(Direction::ZMINUS)
                            .with_pipe(Direction::ZPLUS)
                            .with_pipe(dir.negate());
                        let template = compile(
                            dir,
                            temporal,
                            d,
                            d,
                            crate::signature::LayerSchedule::SpatialY {
                                cap_faces: host_faces,
                                rim_faces: Connectivity::ISOLATED,
                            },
                            width,
                            false,
                        )
                        .unwrap_or_else(|e| {
                            panic!("compile failed for d={d} width={width} temporal={temporal:?} dir={dir:?}: {e:?}")
                        });
                        let entry = template
                            .observable_gateway
                            .lookup_ref(LocalStabilizer::new(
                                Pauli::Y,
                                Connectivity::ISOLATED.with_pipe(dir),
                            ))
                            .expect("spatial-Y gateway entry exists");
                        let selected: std::collections::BTreeSet<u32> = entry
                            .measurements
                            .iter()
                            .flat_map(|cm| cm.measurements.iter().copied())
                            .collect();
                        let face = Face::new(dir.negate(), temporal, d);
                        let di = d as i32;
                        let middle = di / 2;

                        let mut paulis = BTreeMap::<[i32; 2], Pauli>::new();
                        for x in 0..di {
                            paulis.insert(
                                face.local(data((x, middle))).to_array(),
                                Pauli::from(temporal),
                            );
                        }
                        let mut phase: u8 = 0;

                        let circuit = &template.program_template.circuit;
                        let ops = circuit.body(circuit.entry_body()).unwrap().ops();
                        for op in ops.iter().rev() {
                            match op {
                                Op::Tick => {}
                                Op::Gate { gate, qubits } => match gate {
                                    GateType::CX | GateType::CZ => {
                                        for &[c, t] in qubits.as_chunks::<2>().0.iter().rev() {
                                            conj_two_qubit(
                                                &mut phase,
                                                &mut paulis,
                                                *gate,
                                                c.to_array(),
                                                t.to_array(),
                                            );
                                        }
                                    }
                                    GateType::RX | GateType::RY | GateType::RZ => {
                                        let rb = match gate {
                                            GateType::RX => Pauli::X,
                                            GateType::RY => Pauli::Y,
                                            GateType::RZ => Pauli::Z,
                                            _ => unreachable!(),
                                        };
                                        for &q in qubits {
                                            let key = q.to_array();
                                            let cur = paulis.get(&key).copied().unwrap_or(Pauli::I);
                                            assert!(
                                                cur == Pauli::I || cur == rb,
                                                "d={d} width={width} temporal={temporal:?} dir={dir:?}: reset {gate:?} on {q:?} anticommutes with {cur:?}"
                                            );
                                            paulis.remove(&key);
                                        }
                                    }
                                    other => panic!("unexpected gate {other:?}"),
                                },
                                Op::Measure {
                                    basis,
                                    qubits,
                                    measurements,
                                    ..
                                } => {
                                    let mb = match basis {
                                        PauliBasis::X => Pauli::X,
                                        PauliBasis::Y => Pauli::Y,
                                        PauliBasis::Z => Pauli::Z,
                                    };
                                    for (&q, &id) in qubits.iter().zip(measurements.iter()).rev() {
                                        let key = q.to_array();
                                        let cur = paulis.get(&key).copied().unwrap_or(Pauli::I);
                                        assert!(
                                            !cur.anticommutes(mb),
                                            "d={d} width={width} temporal={temporal:?} dir={dir:?}: measurement {id} ({basis:?} on {q:?}) anticommutes with {cur:?}"
                                        );
                                        if selected.contains(&id) {
                                            let mut p = cur;
                                            mul_single(&mut phase, &mut p, mb);
                                            if p == Pauli::I {
                                                paulis.remove(&key);
                                            } else {
                                                paulis.insert(key, p);
                                            }
                                        }
                                    }
                                }
                                other => panic!("unexpected op {other:?}"),
                            }
                        }

                        let host_z = Pauli::from(temporal.flip());
                        for y in 0..di {
                            for x in [middle, di - 1] {
                                let key = face.local(data((x, y))).to_array();
                                let mut p = paulis.get(&key).copied().unwrap_or(Pauli::I);
                                mul_single(&mut phase, &mut p, host_z);
                                if p == Pauli::I {
                                    paulis.remove(&key);
                                } else {
                                    paulis.insert(key, p);
                                }
                            }
                        }

                        let mut expected = BTreeMap::new();
                        for i in 0..di {
                            expected.insert(face.local(data((middle, i))).to_array(), host_z);
                            expected.insert(
                                face.local(data((i, middle))).to_array(),
                                Pauli::from(temporal),
                            );
                        }
                        expected.insert(face.local(data((middle, middle))).to_array(), Pauli::Y);
                        assert_eq!(
                            paulis, expected,
                            "d={d} width={width} temporal={temporal:?} dir={dir:?}: Pauli support mismatch"
                        );
                        let expected_phase = if template.observable_gateway.spatial_y_sign {
                            2
                        } else {
                            0
                        };
                        assert_eq!(
                            phase, expected_phase,
                            "d={d} width={width} temporal={temporal:?} dir={dir:?}: phase mismatch (got {phase}, expected {expected_phase})"
                        );
                    }
                }
            }
        }
    }
}
