//! Plan the cube and pipe circuits of one spatial component containing Hadamard walls together.
//! Members retain separate translated templates and a common entangling clock.

mod extraction;
mod geometry;
pub(crate) use geometry::{SpatialHadamardKey, WallSide};
mod schedule;
mod wave;

use bloq_circuit::{
    BodyId, Chunk, ChunkOrLoop, CoordCircuit, Flow, GateType, Op, PauliBasis, PauliMap,
};
use bloq_graph::{Basis, CubeKind, Pauli, UDirection};
use bloq_ir::lowering::ReadoutFrame;
use glam::{IVec2, IVec3};
use std::sync::Arc;

use super::diagonal;
use super::mixed_seam::{SLOTS, TwoArmCheck};
use super::utils::{reset_gate, sorted_batches};
use super::{build_cube_patch, compile_scheduled_cube, cube_bulk_repetitions};
use crate::block::gateway::{ChunkMeasurements, ComponentCorner, GatewayEntry};
use crate::block::measurements::MeasurementIndex;
use crate::block::patch::{Patch, Tile};
use crate::block::{CompiledTemplate, LoweringTemplate, ObservableGateway};
use crate::lower::SpatialPipeRef;
use crate::signature::{Connectivity, LayerSchedule};
use crate::{CompileError, FxMap};
use extraction::AncillaSchedule;
use geometry::{Face, collapse_map, crossing_key, wall_tiles};
use schedule::Clock;

pub(crate) struct Cube {
    pub position: IVec3,
    pub origin: IVec2,
    pub kind: CubeKind,
    pub connectivity: Connectivity,
    pub rounds: u32,
}
pub(crate) struct Pipe {
    pub id: SpatialPipeRef,
    pub origin: IVec2,
    pub key: SpatialHadamardKey,
}

#[derive(Clone)]
struct Branch {
    anc: IVec2,
    basis: Basis,
    data: Vec<IVec2>,
    owner: usize,
    events: Vec<usize>,
}

struct WallCheck {
    arms: Vec<Branch>,
    // One entry per incident wall, in that wall's crossing basis.
    pipes: Vec<(usize, Basis)>,
    links: Vec<Meter>,
    protected: bool,
    hub: Option<IVec3>,
    // Only the period-six cat transports the syndrome from arm 1 to arm 0.
    traveling: bool,
    // Walls whose first-round seam parity contributes to a crossing surface.
    crossings: Vec<(SpatialPipeRef, Pauli)>,
}

struct Meter {
    site: IVec2,
    endpoints: [usize; 2],
    // Branches on the smaller-weight side of the spanning-tree cut for this meter.
    byproduct: u16,
}

impl WallCheck {
    fn wires(&self) -> std::ops::Range<usize> {
        0..self.arms.len() + self.links.len()
    }

    fn syndrome_wires(&self) -> std::ops::Range<usize> {
        if self.traveling {
            0..1
        } else if self.protected {
            self.arms.len()..self.arms.len() + self.links.len()
        } else {
            0..self.arms.len()
        }
    }

    fn wire_basis(&self, i: usize) -> Basis {
        if self.syndrome_wires().contains(&i) {
            Basis::X
        } else {
            Basis::Z
        }
    }

    fn wire(&self, i: usize) -> IVec2 {
        if let Some(arm) = self.arms.get(i) {
            arm.anc
        } else {
            self.links[i - self.arms.len()].site
        }
    }

    /// Use one parity meter per edge of the spanning tree. Either component of
    /// an edge cut gives the same correction modulo the measured stabilizer;
    /// applying the frame on the smaller-weight side minimizes its Pauli weight.
    fn choose_byproducts(&mut self) {
        let all = (1u16 << self.arms.len()) - 1;
        for cut in 0..self.links.len() {
            let mut parts = petgraph::unionfind::UnionFind::new(self.arms.len());
            for (i, meter) in self.links.iter().enumerate() {
                if i != cut {
                    let [a, b] = meter.endpoints;
                    parts.union(a, b);
                }
            }
            let mut side = 0u16;
            let mut weight = [0usize; 2];
            for (i, arm) in self.arms.iter().enumerate() {
                if parts.equiv(i, self.links[cut].endpoints[0]) {
                    side |= 1 << i;
                    weight[0] += arm.data.len();
                } else {
                    weight[1] += arm.data.len();
                }
            }
            self.links[cut].byproduct = if weight[1] < weight[0] {
                all ^ side
            } else {
                side
            };
        }
    }

    fn boundary(&self, collapse: &FxMap<IVec2, Basis>) -> Option<(PauliMap, Vec<IVec2>)> {
        let mut remaining = PauliMap::empty();
        let mut records = Vec::new();
        for arm in &self.arms {
            for &q in &arm.data {
                if let Some(&basis) = collapse.get(&q) {
                    if basis != arm.basis {
                        return None;
                    }
                    records.push(q);
                } else {
                    remaining.insert(q, Pauli::from(arm.basis));
                }
            }
        }
        Some((remaining, records))
    }
}

pub(crate) struct Templates {
    pub cubes: Vec<(IVec3, CompiledTemplate)>,
    pub pipes: Vec<(SpatialPipeRef, CompiledTemplate)>,
}

pub(crate) fn compile(
    distance: u32,
    cubes: &[Cube],
    pipes: &[Pipe],
    cancellation: Option<&bloq_graph::CancellationToken>,
    diagonal: bool,
) -> Result<Templates, CompileError> {
    let mut clock = Clock::default();
    if diagonal {
        let mut geometry = wall_geometry(distance, pipes, &mut clock)?;
        return wave::compile(cubes, pipes, distance, &mut geometry, clock.data.len());
    }
    let mut patches = Vec::new();
    for cube in cubes {
        let (patch, init, meas) = build_cube_patch(
            cube.kind,
            cube.connectivity,
            distance,
            LayerSchedule::Compact,
        );
        let events: Vec<(Vec<usize>, Vec<u8>)> = patch
            .tiles()
            .iter()
            .map(|tile| {
                let mut ids = Vec::new();
                let mut preferred = Vec::new();
                for (slot, data) in tile.data_slots().iter().enumerate() {
                    if let Some(&q) = data.as_ref() {
                        ids.push(clock.add(q + cube.origin));
                        preferred.push(slot as u8);
                    }
                }
                (ids, preferred)
            })
            .collect();
        patches.push((patch, init, meas, events));
    }
    let geometry = wall_geometry(distance, pipes, &mut clock)?;
    let walls = &geometry.walls;
    let checks = patches.iter().flat_map(|(patch, _, _, events)| {
        patch
            .tiles()
            .iter()
            .zip(events)
            .map(|(tile, (ids, preferred))| (tile.basis(), ids.as_slice(), preferred.as_slice()))
    });
    let solution = clock.solve(walls, pipes, checks, cancellation);
    if let Some(token) = cancellation {
        token.check()?;
    }
    let (times, schedules) = solution.ok_or_else(|| CompileError::SpatialWallSchedule {
        pos: cubes[0].position,
    })?;
    let protected_flags = arm_flags(walls, &times);
    let mut compiled = Templates {
        cubes: Vec::new(),
        pipes: Vec::new(),
    };
    for (cube, (patch, init, meas, events)) in cubes.iter().zip(patches) {
        let tiles = patch
            .tiles()
            .iter()
            .zip(events)
            .map(|(tile, (events, _))| {
                let mut data = vec![None; SLOTS];
                for id in events {
                    data[times[id]] = Some(clock.data[id] - cube.origin);
                }
                Tile::new(tile.basis(), tile.measure_qubit(), data)
            })
            .collect();
        let patch = Patch::from_sorted_tiles(tiles);
        let template = compile_scheduled_cube(
            cube.kind,
            cube.connectivity,
            distance,
            cube.rounds,
            (patch, init, meas),
            false,
        )?;
        compiled.cubes.push((cube.position, template));
    }
    bind_shared_corners(&geometry, cubes, &mut compiled);
    for (p, pipe) in pipes.iter().enumerate() {
        let round = PipeRound {
            p,
            pipe,
            walls,
            schedules: &schedules,
            protected_flags: &protected_flags,
            times: &times,
            wave: None,
        };
        compiled
            .pipes
            .push((pipe.id, round.compile(&geometry.init, &geometry.meas)?));
    }
    Ok(compiled)
}

struct FlagSite {
    wire: IVec2,
    slot: usize,
}

#[derive(Default)]
struct ProtectedFlags {
    // Index by last data site and the anticommuting neighboring basis.
    wall: FxMap<(IVec2, Basis), Vec<FlagSite>>,
    wires: Vec<(usize, IVec2)>,
}

fn arm_flags(walls: &[WallCheck], times: &[usize]) -> ProtectedFlags {
    let mut flags = ProtectedFlags::default();
    for wall in walls.iter().filter(|s| s.protected) {
        for arm in &wall.arms {
            let wire = if wall.traveling && arm.anc == wall.arms[0].anc {
                wall.links[0].site
            } else {
                arm.anc
            };
            let (&data, &event) = arm
                .data
                .iter()
                .zip(&arm.events)
                .max_by_key(|(_, e)| times[**e])
                .expect("protected arm has two data sites");
            flags
                .wall
                .entry((data, arm.basis.flip()))
                .or_default()
                .push(FlagSite {
                    wire,
                    slot: times[event],
                });
            flags.wires.push((arm.owner, wire));
        }
    }
    flags
}

struct WallGeometry {
    walls: Vec<WallCheck>,
    init: FxMap<IVec2, Basis>,
    meas: FxMap<IVec2, Basis>,
}

/// Merge tile halves that share a corner ancilla and establish a compatible
/// interaction order at every cube and wall data qubit.
fn wall_geometry(
    distance: u32,
    pipes: &[Pipe],
    clock: &mut Clock,
) -> Result<WallGeometry, CompileError> {
    let mut joint_checks = Vec::with_capacity(pipes.len());
    let mut groups = petgraph::unionfind::UnionFind::<usize>::new(0);
    let mut anchors = FxMap::default();
    let mut rows = Vec::new();
    let mut init = FxMap::default();
    let mut meas = FxMap::default();
    for (owner, pipe) in pipes.iter().enumerate() {
        let tiles = wall_tiles(distance, pipe.key);
        let local_init = collapse_map(distance, pipe.key, &tiles, Face::Init);
        joint_checks.push(pipe.key.introduces_joint_checks(&local_init));
        init.extend(local_init.into_iter().map(|(q, b)| (q + pipe.origin, b)));
        meas.extend(
            collapse_map(distance, pipe.key, &tiles, Face::Meas)
                .into_iter()
                .map(|(q, b)| (q + pipe.origin, b)),
        );
        for tile in tiles {
            let i = rows.len();
            groups.new_set();
            for anc in [tile.minus, tile.plus] {
                if let Some(j) = anchors.insert(anc + pipe.origin, i) {
                    groups.union(i, j);
                }
            }
            rows.push((owner, tile));
        }
    }
    let mut grouped = std::collections::BTreeMap::<usize, Vec<_>>::new();
    for (i, row) in rows.into_iter().enumerate() {
        grouped.entry(groups.find(i)).or_default().push(row);
    }
    let mut walls = Vec::new();
    for mut group in grouped.into_values() {
        group.sort_by_key(|(p, _)| (pipes[*p].key.axis != UDirection::X, *p));
        let mut wall = WallCheck {
            arms: Vec::new(),
            pipes: Vec::new(),
            links: Vec::new(),
            protected: false,
            hub: None,
            traveling: false,
            crossings: Vec::new(),
        };
        for (owner, tile) in group {
            wall.pipes.push((owner, tile.basis));
            let offset = pipes[owner].origin;
            let mut endpoints = [0; 2];
            for (index, (anc, basis, qubits)) in [
                (tile.minus, tile.basis, tile.minus_data),
                (tile.plus, tile.basis.flip(), tile.plus_data),
            ]
            .into_iter()
            .enumerate()
            {
                let anc = anc + offset;
                if let Some(i) = wall.arms.iter().position(|a| a.anc == anc) {
                    let common = &wall.arms[i];
                    endpoints[index] = i;
                    if common.basis != basis
                        || common.data.len() != qubits.len()
                        || !qubits.iter().all(|q| common.data.contains(&(*q + offset)))
                    {
                        return Err(CompileError::SpatialWallSchedule {
                            pos: pipes[owner].id.src,
                        });
                    }
                    continue;
                }
                endpoints[index] = wall.arms.len();
                wall.arms.push(Branch {
                    anc,
                    basis,
                    data: qubits.iter().map(|q| *q + offset).collect(),
                    owner,
                    events: Vec::new(),
                });
            }
            wall.links.push(Meter {
                site: tile.link + offset,
                endpoints,
                byproduct: 0,
            });
        }
        // Keep one spanning tree of inward links (a no-op except on closed cycles).
        let mut tree = petgraph::unionfind::UnionFind::new(wall.arms.len());
        wall.links
            .retain(|m| tree.union(m.endpoints[0], m.endpoints[1]));
        let (pipe, basis) = wall.pipes[0];
        wall.protected = wall.arms.len() == 2
            && wall.arms.iter().all(|a| a.data.len() == 2)
            && basis == pipes[pipe].key.boundary_basis;
        wall.choose_byproducts();
        for arm in &mut wall.arms {
            // Both halves index data in the same direction along the seam.
            arm.data.sort_by_key(|q| (std::cmp::Reverse(q.y), q.x));
            arm.events = arm.data.iter().map(|&q| clock.add(q)).collect();
        }
        let first = pipes[wall.pipes[0].0].id;
        wall.hub = [first.src, first.dst].into_iter().find(|pos| {
            wall.pipes.iter().all(|&(p, _)| {
                let id = pipes[p].id;
                *pos == id.src || *pos == id.dst
            })
        });
        let open = wall.boundary(&init).is_none();
        wall.crossings = wall
            .pipes
            .iter()
            .filter_map(|&(p, b)| {
                let pipe = &pipes[p];
                (open || (joint_checks[p] && b == pipe.key.boundary_basis))
                    .then_some((pipe.id, Pauli::from(b)))
            })
            .collect();
        walls.push(wall);
    }
    Ok(WallGeometry { walls, init, meas })
}

/// Attach the physical corner record to the hub's first-round observable gateway.
fn bind_shared_corners(geometry: &WallGeometry, cubes: &[Cube], compiled: &mut Templates) {
    for wall in geometry.walls.iter().filter(|s| s.pipes.len() > 1) {
        // The hub sees both arms even when the compiler binds one source
        // position at a time (guarded readouts, module linking and proxies).
        let Some(hub) = wall.hub else {
            // A square of walls has no single incident cube. Its primary pipe
            // exposes one readout to the complete component surface.
            continue;
        };
        let mut arms = Vec::new();
        for &(wall, basis) in &wall.crossings {
            let (minus, plus) = wall.arm_directions();
            arms.push(if hub == wall.src {
                (plus, basis)
            } else {
                (minus, basis.flip())
            });
        }
        if arms.is_empty() {
            continue;
        }
        let index = cubes
            .iter()
            .position(|c| c.position == hub)
            .expect("wall hub cube");
        let t = Arc::make_mut(&mut compiled.cubes[index].1);
        let c = &mut Arc::make_mut(&mut t.program_template).circuit;
        for wire in wall.syndrome_wires() {
            let q = wall.wire(wire) - cubes[index].origin;
            let id = c.reserve_measurement_id(q);
            let ops = c.body_mut(c.entry_body()).expect("cube entry").ops_mut();
            let index = ops
                .iter()
                .position(|op| matches!(op, Op::Measure { .. }))
                .expect("cube first readout");
            ops.insert(
                index,
                Op::Measure {
                    basis: PauliBasis::X,
                    qubits: vec![q],
                    measurements: vec![id],
                    flip_probability: 0.0,
                },
            );
            t.observable_gateway.bind_wall_corner(&arms, id);
        }
    }
}

struct PipeRound<'a> {
    p: usize,
    pipe: &'a Pipe,
    walls: &'a [WallCheck],
    schedules: &'a [AncillaSchedule],
    times: &'a [usize],
    protected_flags: &'a ProtectedFlags,
    wave: Option<&'a diagonal::Round>,
}

/// Link wire to its controlled Pauli-frame targets on each branch.
type BranchFrames = FxMap<IVec2, Vec<(IVec2, IVec2, PauliBasis)>>;

impl PipeRound<'_> {
    fn compile(
        &self,
        init: &FxMap<IVec2, Basis>,
        meas: &FxMap<IVec2, Basis>,
    ) -> Result<CompiledTemplate, CompileError> {
        let empty = FxMap::default();
        let (first, index, frames) = self.chunk(init, &empty)?;
        let key = self.pipe.key;
        let mut gateway = ObservableGateway::new();
        let syndrome = |wall: &WallCheck| {
            wall.syndrome_wires()
                .map(|i| index.expect_measurement(self.wire(wall, i)))
                .collect::<Vec<_>>()
        };
        for wall in self.walls {
            if wall.hub.is_none() && wall.pipes[0].0 == self.p && !wall.crossings.is_empty() {
                gateway.component_corners.push(ComponentCorner {
                    crossings: wall.crossings.clone(),
                    readout: ChunkMeasurements {
                        chunk_index: 0,
                        measurements: syndrome(wall),
                    },
                });
            }
        }
        for basis in [Basis::X, Basis::Z] {
            let mut entry = GatewayEntry::default();
            let mut records = Vec::new();
            for wall in self.walls {
                if wall.pipes.len() == 1
                    && wall.crossings.contains(&(self.pipe.id, Pauli::from(basis)))
                {
                    records.extend(syndrome(wall));
                }
            }
            if !records.is_empty() {
                entry.measurements.push(ChunkMeasurements {
                    chunk_index: 0,
                    measurements: records,
                });
            }
            gateway.insert(crossing_key(key.axis, Pauli::from(basis)), entry);
        }
        let (last, _, _) = self.chunk(&empty, meas)?;
        let mut chunks = vec![ChunkOrLoop::Single(Box::new(first))];
        let repetitions = cube_bulk_repetitions(key.rounds);
        if repetitions > 0 {
            let (bulk, _, _) = self.chunk(&empty, &empty)?;
            super::append_bulk(&mut chunks, bulk, repetitions, self.wave.is_some());
        }
        chunks.push(ChunkOrLoop::Single(Box::new(last)));
        let mut result = LoweringTemplate::from_chunks(chunks, gateway)?;
        if let Some(wave) = self.wave {
            wave::pipeline(
                &mut result,
                wave,
                self.pipe.origin,
                self.walls
                    .iter()
                    .filter(|wall| wall.pipes[0].0 == self.p)
                    .flat_map(|wall| wall.links.iter().map(|link| link.site)),
            );
            return Ok(Arc::new(result));
        }
        let template = Arc::make_mut(&mut result.program_template);
        for i in 0..template.circuit.body_count() {
            let body = template
                .circuit
                .body(BodyId(i as u32))
                .expect("allocated body");
            for op in body.ops() {
                if let Op::Measure {
                    qubits,
                    measurements,
                    basis: PauliBasis::Z,
                    ..
                } = op
                {
                    for (q, &flag) in qubits.iter().zip(measurements) {
                        for &(ancilla, target, pauli) in frames.get(q).into_iter().flatten() {
                            template.readout_frames.push(ReadoutFrame {
                                flag,
                                ancilla,
                                target,
                                pauli,
                            });
                        }
                    }
                }
            }
        }
        Ok(Arc::new(result))
    }

    fn wire(&self, s: &WallCheck, index: usize) -> IVec2 {
        s.wire(index) - self.pipe.origin
    }

    fn chunk(
        &self,
        init: &FxMap<IVec2, Basis>,
        meas: &FxMap<IVec2, Basis>,
    ) -> Result<(Chunk, MeasurementIndex, BranchFrames), CompileError> {
        let mut c = CoordCircuit::new();
        let mut reads = MeasurementIndex::default();
        let mut ops = vec![
            Vec::new();
            if self.wave.is_some() {
                diagonal::SLOTS
            } else {
                SLOTS
            }
        ];
        let mut anc_measure = Vec::new();
        let mut frames = BranchFrames::default();
        let mut init_data = FxMap::default();
        let mut meas_data = FxMap::default();
        let mut owned = Vec::new();
        for (wall, gates) in self.walls.iter().zip(self.schedules) {
            if !wall.pipes.iter().any(|(p, _)| *p == self.p) {
                continue;
            }
            let primary = wall.pipes[0].0;
            let syndrome: Vec<_> = wall.syndrome_wires().map(|i| self.wire(wall, i)).collect();
            if primary == self.p {
                owned.push((wall, syndrome));
            }
            for i in wall.wires() {
                let q = self.wire(wall, i);
                let owner = wall.arms.get(i).map_or(primary, |a| a.owner);
                let basis = wall.wire_basis(i);
                if owner == self.p {
                    let reset = if wall.traveling {
                        diagonal::Seam { early: 1 }.reset(TwoArmCheck::FlaggedCat, i)
                    } else {
                        basis
                    };
                    c.do_gate(reset_gate(reset), [q])?;
                }
                // Participating instances alias the same physical readout.
                // The hub owns the shared corner gateway.
                anc_measure.push((q, PauliBasis::from(basis)));
            }
            for &(slot, a, b) in gates {
                let arm = a.min(b);
                if wall.arms[arm].owner == self.p {
                    ops[slot].push((GateType::CX, self.wire(wall, a), self.wire(wall, b)));
                }
            }
            for (i, arm) in wall.arms.iter().enumerate() {
                for (&q, &event) in arm.data.iter().zip(&arm.events) {
                    let local = q - self.pipe.origin;
                    if self.wave.is_none() && !wall.protected && arm.owner == self.p {
                        for meter in wall.links.iter().filter(|m| m.byproduct & (1 << i) != 0) {
                            frames
                                .entry(meter.site - self.pipe.origin)
                                .or_default()
                                .push((
                                    arm.anc - self.pipe.origin,
                                    local,
                                    PauliBasis::from(arm.basis),
                                ));
                        }
                    }
                    if primary == self.p || arm.owner == self.p {
                        if let Some(b) = init.get(&q) {
                            init_data.insert(local, *b);
                        }
                        if let Some(b) = meas.get(&q) {
                            meas_data.insert(local, *b);
                        }
                    }
                    if arm.owner == self.p {
                        ops[self.times[event]].push((
                            super::mixed_seam::controlled_pauli(arm.basis),
                            arm.anc - self.pipe.origin,
                            local,
                        ));
                    }
                }
            }
        }
        for (basis, qs) in sorted_batches(Some(&init_data), [Basis::X, Basis::Z]) {
            c.do_gate(reset_gate(basis), qs)?;
        }
        c.tick();
        for moment in ops {
            for (gate, a, b) in moment {
                c.do_gate(gate, [a, b])?;
            }
            c.tick();
        }
        let mut folds = FxMap::<IVec2, Vec<(IVec2, bool)>>::default();
        let mut measured: crate::FxSet<_> = anc_measure.iter().map(|&(q, _)| q).collect();
        for (wall, _) in &owned {
            for arm in &wall.arms {
                for (&q, &event) in arm.data.iter().zip(&arm.events) {
                    for flag in self
                        .protected_flags
                        .wall
                        .get(&(q, arm.basis))
                        .into_iter()
                        .flatten()
                    {
                        let wire = flag.wire - self.pipe.origin;
                        folds
                            .entry(wall.links[0].site)
                            .or_default()
                            .push((wire, flag.slot < self.times[event]));
                        if measured.insert(wire) {
                            anc_measure.push((wire, PauliBasis::Z));
                        }
                    }
                }
            }
        }
        for (q, b) in anc_measure {
            let id = c.measure(b, [q])[0];
            reads.record(q, id);
        }
        for (b, qs) in sorted_batches(Some(&meas_data), [Basis::X, Basis::Z]) {
            for (&q, id) in qs
                .iter()
                .zip(c.measure(PauliBasis::from(b), qs.iter().copied()))
            {
                reads.record(q, id);
            }
        }
        let mut flows = Vec::new();
        for &(owner, flag) in &self.protected_flags.wires {
            if owner == self.p {
                let q = flag - self.pipe.origin;
                flows.push(
                    Flow::new(PauliMap::empty(), PauliMap::empty())
                        .with_center(q)
                        .with_measurements([reads.expect_measurement(q)]),
                );
            }
        }
        for (wall, syndrome) in owned {
            let extra = |incoming| {
                folds
                    .get(&wall.links[0].site)
                    .into_iter()
                    .flatten()
                    .filter_map(move |&(flag, now)| (now == incoming).then_some(flag))
            };
            let ids: Vec<_> = syndrome
                .into_iter()
                .map(|q| reads.expect_measurement(q))
                .collect();
            let center = wall.links[0].site - self.pipe.origin;
            if let Some((start, _)) = wall.boundary(init) {
                flows.push(
                    Flow::new(start.translated(-self.pipe.origin), PauliMap::empty())
                        .with_measurements(
                            ids.iter()
                                .copied()
                                .chain(extra(true).map(|q| reads.expect_measurement(q))),
                        )
                        .with_center(center),
                );
            }
            if let Some((end, collapsed)) = wall.boundary(meas) {
                flows.push(
                    Flow::new(PauliMap::empty(), end.translated(-self.pipe.origin))
                        .with_measurements(
                            collapsed
                                .into_iter()
                                .map(|q| reads.expect_measurement(q - self.pipe.origin))
                                .chain(ids)
                                .chain(extra(false).map(|q| reads.expect_measurement(q))),
                        )
                        .with_center(center),
                );
            }
        }
        Ok((Chunk { circuit: c, flows }, reads, frames))
    }
}
