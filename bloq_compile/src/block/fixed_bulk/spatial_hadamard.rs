//! Plan the cube and pipe circuits of one spatial component containing Hadamard walls together.
//! Members retain separate translated templates and a common entangling clock.

mod byproducts;
mod extraction;
mod geometry;
mod schedule;

use bloq_circuit::{
    Chunk, CoordCircuit, Flow, GateType, Op, PauliBasis, PauliMap, checked_translate_coordinate,
};
use bloq_graph::{Basis, Block, BlockKind, Pauli, UDirection};
use glam::{IVec2, IVec3};
use std::sync::Arc;

use super::utils::{record_measurements, reset_gate, sorted_batches, with_data_resets};
use super::{build_cube_patch, compile_scheduled_cube, syndrome_chunks};
use crate::block::gateway::{ChunkMeasurements, ComponentCorner, GatewayEntry};
use crate::block::measurements::MeasurementIndex;
use crate::block::patch::{Patch, Tile};
use crate::block::{CompiledTemplate, LoweringTemplate, ObservableGateway};
use crate::lower::SpatialPipeRef;
use crate::signature::{Connectivity, LayerSchedule, WALL_CX_SLOTS as SLOTS};
use crate::{CompileError, FxMap};
use extraction::AncillaSchedule;
use geometry::{Face, SpatialHadamardKey, WallTile, collapse_map, crossing_key, wall_tiles};
use schedule::{Clock, RimCheck, SeamCheck};

pub(crate) struct Member<'a> {
    pub block: &'a Block,
    pub origin: IVec2,
    pub connectivity: Connectivity,
    pub rounds: u32,
}

struct Pipe {
    id: SpatialPipeRef,
    origin: IVec2,
    key: SpatialHadamardKey,
    idle_slots: usize,
}

struct WallArm {
    anc: IVec2,
    basis: Basis,
    data: Vec<IVec2>,
    owner: usize,
    events: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum TwoArmCheck {
    ParityMeter,
    FlaggedCat,
}

struct WallCheck {
    arms: Vec<WallArm>,
    // One entry per incident wall, in that wall's crossing basis.
    pipes: Vec<(usize, Basis)>,
    links: Vec<Meter>,
    extraction: TwoArmCheck,
    hub: Option<IVec3>,
    // Walls whose first-round seam parity contributes to a crossing surface.
    crossings: Vec<(SpatialPipeRef, Pauli)>,
}

struct Meter {
    site: IVec2,
    endpoints: [usize; 2],
    // Arms on the smaller-weight side of the spanning-tree cut for this meter.
    byproduct: u16,
}

impl WallCheck {
    fn wires(&self) -> std::ops::Range<usize> {
        0..self.arms.len() + self.links.len()
    }

    fn syndrome_wires(&self) -> std::ops::Range<usize> {
        match self.extraction {
            TwoArmCheck::FlaggedCat => self.arms.len()..self.wires().end,
            TwoArmCheck::ParityMeter => 0..self.arms.len(),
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
        debug_assert!(self.arms.len() <= 15);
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

    fn boundary(
        &self,
        collapse: &FxMap<IVec2, Basis>,
        offset: IVec2,
    ) -> Result<Option<(PauliMap, Vec<IVec2>)>, CompileError> {
        let mut remaining = PauliMap::empty();
        let mut records = Vec::new();
        for arm in &self.arms {
            for &q in &arm.data {
                // Subtract directly: a valid origin can itself be i32::MIN.
                let local =
                    q.checked_sub(offset)
                        .ok_or(CompileError::LogicalBoundaryRebaseOverflow {
                            coordinate: q,
                            offset,
                        })?;
                if let Some(&basis) = collapse.get(&q) {
                    if basis != arm.basis {
                        return Ok(None);
                    }
                    records.push(local);
                } else {
                    remaining.insert(local, Pauli::from(arm.basis));
                }
            }
        }
        Ok(Some((remaining, records)))
    }
}

#[derive(Default)]
pub(crate) struct Templates {
    pub blocks: Vec<(IVec3, CompiledTemplate)>,
    pub pipes: FxMap<SpatialPipeRef, CompiledTemplate>,
}

pub(crate) fn compile(
    distance: u32,
    members: &[Member<'_>],
    walls: &[SpatialPipeRef],
    schedule: LayerSchedule,
    cancellation: Option<&bloq_graph::CancellationToken>,
) -> Result<Templates, CompileError> {
    // A rotation owns both endpoints. Keep the pipe's physical cut separate
    // from the anchor where the rotation template will be placed.
    let mut sites = FxMap::default();
    for member in members {
        let pos = member.block.pos();
        sites.insert(pos, member);
        if let BlockKind::PatchRotation(kind) = member.block.kind() {
            sites.insert(kind.end_position(pos), member);
        }
    }
    let layout = crate::BlockLayout::new(distance);
    let idle_slots = schedule.wall_idle_slots();
    let endpoint = |pos| {
        sites
            .get(&pos)
            .copied()
            .ok_or(CompileError::SpatialHadamardUnsupportedEndpoint { pos })
    };
    let pipes = walls
        .iter()
        .map(|&id| {
            let minus = endpoint(id.src)?;
            let plus = endpoint(id.dst)?;
            Ok(Pipe {
                id,
                origin: layout.offset(id.src)?,
                key: SpatialHadamardKey::new(id, minus, plus)?,
                idle_slots,
            })
        })
        .collect::<Result<Vec<_>, CompileError>>()?;
    let mut clock = Clock::default();
    let mut patches = Vec::new();
    for member in members {
        let BlockKind::Cube(kind) = member.block.kind() else {
            continue;
        };
        let (patch, init, meas) =
            build_cube_patch(kind, member.connectivity, distance, LayerSchedule::Compact);
        let mut checks = Vec::with_capacity(patch.len());
        for tile in patch.tiles() {
            let mut check = RimCheck {
                basis: tile.basis(),
                events: Vec::new(),
                slots: Vec::new(),
            };
            for (slot, &data) in tile.data_slots().iter().enumerate() {
                if let Some(q) = data {
                    let site = checked_translate_coordinate(q, member.origin)?;
                    check.events.push(clock.add(site));
                    check.slots.push(slot as u8);
                }
            }
            checks.push(check);
        }
        patches.push((patch, init, meas, checks));
    }
    let geometry = wall_geometry(distance, &pipes, &mut clock)?;
    let walls = &geometry.walls;
    let checks = patches.iter().flat_map(|(_, _, _, checks)| checks);
    let seams = walls.iter().map(|wall| SeamCheck {
        arms: wall
            .arms
            .iter()
            .map(|arm| (arm.basis, arm.events.as_slice()))
            .collect(),
        edges: wall.links.iter().map(|link| link.endpoints).collect(),
        extraction: wall.extraction,
        axis: pipes[wall.pipes[0].0].key.axis,
    });
    let solution = clock.solve_rims(seams, checks, cancellation);
    if let Some(token) = cancellation {
        token.check()?;
    }
    let (times, schedules) = solution.ok_or_else(|| CompileError::SpatialWallSchedule {
        pos: members[0].block.pos(),
    })?;
    let mut compiled = Templates::default();
    let mut patches = patches.into_iter();
    for member in members {
        let pos = member.block.pos();
        let kind = match member.block.kind() {
            BlockKind::Cube(kind) => kind,
            BlockKind::PatchRotation(kind) => {
                let template =
                    super::planar_rotation::compile(kind, member.connectivity, distance, schedule)?;
                compiled.blocks.push((pos, template));
                continue;
            }
            _ => unreachable!("spatial component member"),
        };
        let (patch, init, meas, checks) = patches.next().expect("one patch per cube");
        let tiles = patch
            .tiles()
            .iter()
            .zip(checks)
            .map(|(tile, check)| {
                let mut data = [None; SLOTS];
                for (id, &q) in check
                    .events
                    .into_iter()
                    .zip(tile.data_slots().iter().flatten())
                {
                    data[times[id]] = Some(q);
                }
                Tile::new(
                    tile.basis(),
                    tile.measure_qubit(),
                    data.into_iter()
                        .chain(std::iter::repeat_n(None, idle_slots)),
                )
            })
            .collect();
        let patch = Patch::from_sorted_tiles(tiles);
        let template = compile_scheduled_cube(
            kind,
            member.connectivity,
            distance,
            member.rounds,
            (patch, init, meas),
        )?;
        compiled.blocks.push((pos, template));
    }
    bind_shared_corners(&geometry, members, &mut compiled);
    let (rounds, flags) = index_checks(&pipes, walls, &schedules, &times);
    for round in rounds {
        let template = round.compile(&geometry, &times, &flags)?;
        compiled.pipes.insert(round.pipe.id, template);
    }
    byproducts::resolve(
        &mut compiled,
        members,
        &pipes,
        walls,
        &times,
        SLOTS + idle_slots,
    )?;
    Ok(compiled)
}

struct FlagSite {
    wire: IVec2,
    slot: usize,
}

// Last data site and the anticommuting neighboring basis.
type ProtectedFlags = FxMap<(IVec2, Basis), Vec<FlagSite>>;

/// Preserve check order for shared measurements, owned flows and flag detectors.
fn index_checks<'a>(
    pipes: &'a [Pipe],
    walls: &'a [WallCheck],
    schedules: &'a [AncillaSchedule],
    times: &[usize],
) -> (Vec<PipeRound<'a>>, ProtectedFlags) {
    let mut rounds: Vec<_> = pipes
        .iter()
        .enumerate()
        .map(|(pipe_index, pipe)| PipeRound {
            pipe_index,
            pipe,
            participating: Vec::new(),
            primary: Vec::new(),
            flag_wires: Vec::new(),
        })
        .collect();
    let mut flags = ProtectedFlags::default();
    debug_assert_eq!(walls.len(), schedules.len());
    for (wall, gates) in walls.iter().zip(schedules) {
        for &(owner, _) in &wall.pipes {
            rounds[owner].participating.push((wall, gates));
        }
        rounds[wall.pipes[0].0].primary.push(wall);
        if wall.extraction != TwoArmCheck::FlaggedCat {
            continue;
        }
        for arm in &wall.arms {
            let (&data, &event) = arm
                .data
                .iter()
                .zip(&arm.events)
                .max_by_key(|(_, e)| times[**e])
                .expect("protected arm has two data sites");
            flags
                .entry((data, arm.basis.flip()))
                .or_default()
                .push(FlagSite {
                    wire: arm.anc,
                    slot: times[event],
                });
            rounds[arm.owner]
                .flag_wires
                .push(arm.anc - pipes[arm.owner].origin);
        }
    }
    (rounds, flags)
}

struct WallGeometry {
    walls: Vec<WallCheck>,
    init: FxMap<IVec2, Basis>,
    meas: FxMap<IVec2, Basis>,
}

/// Merge tile halves that share a corner ancilla before scheduling their data visits.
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
        for (q, basis) in local_init {
            init.insert(checked_translate_coordinate(q, pipe.origin)?, basis);
        }
        for (q, basis) in collapse_map(distance, pipe.key, &tiles, Face::Meas) {
            meas.insert(checked_translate_coordinate(q, pipe.origin)?, basis);
        }
        for mut tile in tiles {
            tile.place(pipe.origin)?;
            let i = rows.len();
            groups.new_set();
            for anc in [tile.minus, tile.plus] {
                if let Some(j) = anchors.insert(anc, i) {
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
    let walls = grouped
        .into_values()
        .map(|group| assemble_wall(group, pipes, &joint_checks, &init, clock))
        .collect::<Result<_, _>>()?;
    Ok(WallGeometry { walls, init, meas })
}

fn assemble_wall(
    mut group: Vec<(usize, WallTile)>,
    pipes: &[Pipe],
    joint_checks: &[bool],
    init: &FxMap<IVec2, Basis>,
    clock: &mut Clock,
) -> Result<WallCheck, CompileError> {
    group.sort_by_key(|(p, _)| (pipes[*p].key.axis != UDirection::X, *p));
    let mut wall = WallCheck {
        arms: Vec::new(),
        pipes: Vec::new(),
        links: Vec::new(),
        extraction: TwoArmCheck::ParityMeter,
        hub: None,
        crossings: Vec::new(),
    };
    for (owner, tile) in group {
        wall.pipes.push((owner, tile.basis));
        let mut endpoints = [0; 2];
        for (index, (anc, basis, qubits)) in [
            (tile.minus, tile.basis, tile.minus_data),
            (tile.plus, tile.basis.flip(), tile.plus_data),
        ]
        .into_iter()
        .enumerate()
        {
            if let Some(i) = wall.arms.iter().position(|a| a.anc == anc) {
                let common = &wall.arms[i];
                endpoints[index] = i;
                if common.basis != basis
                    || common.data.len() != qubits.len()
                    || !qubits.iter().all(|q| common.data.contains(q))
                {
                    return Err(CompileError::SpatialWallSchedule {
                        pos: pipes[owner].id.src,
                    });
                }
                continue;
            }
            endpoints[index] = wall.arms.len();
            wall.arms.push(WallArm {
                anc,
                basis,
                data: qubits.into_vec(),
                owner,
                events: Vec::new(),
            });
        }
        wall.links.push(Meter {
            site: tile.link,
            endpoints,
            byproduct: 0,
        });
    }
    // Keep one spanning tree of inward links (a no-op except on closed cycles).
    let mut tree = petgraph::unionfind::UnionFind::new(wall.arms.len());
    wall.links
        .retain(|m| tree.union(m.endpoints[0], m.endpoints[1]));
    let (pipe, basis) = wall.pipes[0];
    if wall.arms.len() == 2
        && wall.arms.iter().all(|a| a.data.len() == 2)
        && basis == pipes[pipe].key.boundary_basis
    {
        wall.extraction = TwoArmCheck::FlaggedCat;
    } else {
        wall.choose_byproducts();
    }
    for arm in &mut wall.arms {
        // Both halves index data in the same direction along the seam.
        arm.data.sort_by_key(|q| (std::cmp::Reverse(q.y), q.x));
        arm.events = arm.data.iter().map(|&q| clock.add(q)).collect();
    }
    let first = pipes[pipe].id;
    wall.hub = [first.src, first.dst].into_iter().find(|pos| {
        wall.pipes.iter().all(|&(p, _)| {
            let id = pipes[p].id;
            *pos == id.src || *pos == id.dst
        })
    });
    let open = wall.boundary(init, pipes[pipe].origin)?.is_none();
    wall.crossings = wall
        .pipes
        .iter()
        .filter_map(|&(p, b)| {
            let pipe = &pipes[p];
            (open || (joint_checks[p] && b == pipe.key.boundary_basis))
                .then_some((pipe.id, Pauli::from(b)))
        })
        .collect();
    Ok(wall)
}

/// Attach the physical corner record to the hub's first-round observable gateway.
fn bind_shared_corners(geometry: &WallGeometry, members: &[Member<'_>], compiled: &mut Templates) {
    for wall in geometry.walls.iter().filter(|s| s.pipes.len() > 1) {
        // The hub sees both arms even when the compiler binds one source
        // position at a time (guarded readouts, module linking and proxies).
        let Some(hub) = wall.hub else {
            // A square of walls has no single incident cube. Its primary pipe
            // exposes one readout to the complete component surface.
            continue;
        };
        let mut arms = Vec::new();
        for &(pipe, basis) in &wall.crossings {
            let (minus, plus) = pipe.arm_directions();
            arms.push(if hub == pipe.src {
                (plus, basis)
            } else {
                (minus, basis.flip())
            });
        }
        if arms.is_empty() {
            continue;
        }
        let index = members
            .iter()
            .position(|c| c.block.pos() == hub)
            .expect("wall hub cube");
        let template = Arc::make_mut(&mut compiled.blocks[index].1);
        let circuit = &mut Arc::make_mut(&mut template.program_template).circuit;
        let entry = circuit.entry_body();
        let first = circuit
            .body(entry)
            .expect("cube entry")
            .ops()
            .iter()
            .position(|op| matches!(op, Op::Measure { .. }))
            .expect("cube first readout");
        for wire in wall.syndrome_wires() {
            let q = wall.wire(wire) - members[index].origin;
            let id = circuit.reserve_measurement_id(q);
            circuit
                .body_mut(entry)
                .expect("cube entry")
                .ops_mut()
                .insert(
                    first,
                    Op::Measure {
                        basis: PauliBasis::X,
                        qubits: vec![q],
                        measurements: vec![id],
                        flip_probability: 0.0,
                    },
                );
            template.observable_gateway.bind_wall_corner(&arms, id);
        }
    }
}

struct PipeRound<'a> {
    pipe_index: usize,
    pipe: &'a Pipe,
    participating: Vec<(&'a WallCheck, &'a AncillaSchedule)>,
    primary: Vec<&'a WallCheck>,
    flag_wires: Vec<IVec2>,
}

type HookFolds = FxMap<IVec2, Vec<(IVec2, bool)>>;

impl PipeRound<'_> {
    fn compile(
        &self,
        geometry: &WallGeometry,
        times: &[usize],
        flags: &ProtectedFlags,
    ) -> Result<CompiledTemplate, CompileError> {
        let mut circuit = CoordCircuit::new();
        let mut anc_measure = Vec::new();
        self.emit_gates(&mut circuit, &mut anc_measure, times)?;
        let folds = self.collect_hook_folds(&mut anc_measure, times, flags);
        let mut reads = MeasurementIndex::default();
        for (q, basis) in anc_measure {
            record_measurements(&mut circuit, basis, &[q], &mut reads);
        }
        let gateway = self.gateway(&reads);
        let resets = self.collapse_batches(&geometry.init);
        let mut last = circuit.clone();
        for (basis, qubits) in self.collapse_batches(&geometry.meas) {
            record_measurements(&mut last, PauliBasis::from(basis), &qubits, &mut reads);
        }
        // All three rounds share the ancilla measurement IDs. Only the last
        // appends data records, so the same index suffices for every flow.
        let empty = FxMap::default();
        let chunk = |circuit, init, meas| {
            Ok(Chunk {
                circuit,
                flows: self.build_flows(&reads, &folds, init, meas)?,
            })
        };
        let first = chunk(
            with_data_resets(circuit.clone(), &resets),
            &geometry.init,
            &empty,
        )?;
        let last = chunk(last, &empty, &geometry.meas)?;
        let chunks = syndrome_chunks(
            self.pipe.key.rounds,
            first,
            || chunk(circuit, &empty, &empty),
            last,
        )?;
        Ok(Arc::new(LoweringTemplate::from_chunks(chunks, gateway)?))
    }

    fn wire(&self, s: &WallCheck, index: usize) -> IVec2 {
        s.wire(index) - self.pipe.origin
    }

    fn gateway(&self, index: &MeasurementIndex) -> ObservableGateway {
        let key = self.pipe.key;
        let mut gateway = ObservableGateway::new();
        let syndrome = |wall: &WallCheck| {
            wall.syndrome_wires()
                .map(|i| index.expect_measurement(self.wire(wall, i)))
                .collect::<Vec<_>>()
        };
        for &wall in &self.primary {
            if wall.hub.is_none() && !wall.crossings.is_empty() {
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
            for &wall in &self.primary {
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
        gateway
    }

    fn collapse_batches(&self, collapse: &FxMap<IVec2, Basis>) -> super::utils::DataBatches {
        let mut data = FxMap::default();
        for &(wall, _) in &self.participating {
            for arm in &wall.arms {
                if wall.pipes[0].0 == self.pipe_index || arm.owner == self.pipe_index {
                    for &q in &arm.data {
                        if let Some(&basis) = collapse.get(&q) {
                            data.insert(q - self.pipe.origin, basis);
                        }
                    }
                }
            }
        }
        sorted_batches(Some(&data), [Basis::X, Basis::Z])
    }

    fn emit_gates(
        &self,
        c: &mut CoordCircuit,
        anc_measure: &mut Vec<(IVec2, PauliBasis)>,
        times: &[usize],
    ) -> Result<(), CompileError> {
        let mut ops = vec![Vec::new(); SLOTS];
        for &(wall, gates) in &self.participating {
            let primary = wall.pipes[0].0;
            for i in wall.wires() {
                let q = self.wire(wall, i);
                let owner = wall.arms.get(i).map_or(primary, |a| a.owner);
                let basis = wall.wire_basis(i);
                if owner == self.pipe_index {
                    c.do_gate(reset_gate(basis), [q])?;
                }
                // Participating instances alias the same physical readout.
                // The hub owns the shared corner gateway.
                anc_measure.push((q, PauliBasis::from(basis)));
            }
            for &(slot, a, b) in gates {
                let arm = a.min(b);
                if wall.arms[arm].owner == self.pipe_index {
                    ops[slot].push((GateType::CX, self.wire(wall, a), self.wire(wall, b)));
                }
            }
            for arm in &wall.arms {
                if arm.owner == self.pipe_index {
                    for (&q, &event) in arm.data.iter().zip(&arm.events) {
                        ops[times[event]].push((
                            match arm.basis {
                                Basis::X => GateType::CX,
                                Basis::Z => GateType::CZ,
                            },
                            arm.anc - self.pipe.origin,
                            q - self.pipe.origin,
                        ));
                    }
                }
            }
        }
        c.tick();
        for moment in ops {
            for (gate, a, b) in moment {
                c.do_gate(gate, [a, b])?;
            }
            c.tick();
        }
        for _ in 0..self.pipe.idle_slots {
            c.tick();
        }
        Ok(())
    }

    fn collect_hook_folds(
        &self,
        anc_measure: &mut Vec<(IVec2, PauliBasis)>,
        times: &[usize],
        flags: &ProtectedFlags,
    ) -> HookFolds {
        // A hook before the neighboring coupling changes its incoming comparison.
        // A later hook changes the outgoing comparison, including final readout.
        let mut folds = HookFolds::default();
        let mut measured: crate::FxSet<_> = anc_measure.iter().map(|&(q, _)| q).collect();
        for &wall in &self.primary {
            for arm in &wall.arms {
                for (&q, &event) in arm.data.iter().zip(&arm.events) {
                    for flag in flags.get(&(q, arm.basis)).into_iter().flatten() {
                        let wire = flag.wire - self.pipe.origin;
                        folds
                            .entry(wall.links[0].site)
                            .or_default()
                            .push((wire, flag.slot < times[event]));
                        if measured.insert(wire) {
                            anc_measure.push((wire, PauliBasis::Z));
                        }
                    }
                }
            }
        }
        folds
    }

    fn build_flows(
        &self,
        reads: &MeasurementIndex,
        folds: &HookFolds,
        init: &FxMap<IVec2, Basis>,
        meas: &FxMap<IVec2, Basis>,
    ) -> Result<Vec<Flow>, CompileError> {
        let mut flows = Vec::new();
        for &q in &self.flag_wires {
            flows.push(
                Flow::new(PauliMap::empty(), PauliMap::empty())
                    .with_center(q)
                    .with_measurements([reads.expect_measurement(q)]),
            );
        }
        for &wall in &self.primary {
            let extra = |incoming| {
                folds
                    .get(&wall.links[0].site)
                    .into_iter()
                    .flatten()
                    .filter_map(move |&(flag, now)| (now == incoming).then_some(flag))
            };
            let ids: Vec<_> = wall
                .syndrome_wires()
                .map(|i| reads.expect_measurement(self.wire(wall, i)))
                .collect();
            let center = wall.links[0].site - self.pipe.origin;
            if let Some((start, _)) = wall.boundary(init, self.pipe.origin)? {
                flows.push(
                    Flow::new(start, PauliMap::empty())
                        .with_measurements(
                            ids.iter()
                                .copied()
                                .chain(extra(true).map(|q| reads.expect_measurement(q))),
                        )
                        .with_center(center),
                );
            }
            if let Some((end, collapsed)) = wall.boundary(meas, self.pipe.origin)? {
                flows.push(
                    Flow::new(PauliMap::empty(), end)
                        .with_measurements(
                            collapsed
                                .into_iter()
                                .map(|q| reads.expect_measurement(q))
                                .chain(ids)
                                .chain(extra(false).map(|q| reads.expect_measurement(q))),
                        )
                        .with_center(center),
                );
            }
        }
        Ok(flows)
    }
}

#[cfg(test)]
mod tests {
    use crate::{CompileConfig, CompileContext, CompileError};
    use bloq_graph::BlockGraph;
    use glam::IVec2;

    fn translated_pipe(axis: IVec2, start: i32) -> BlockGraph {
        let [x, y] = (axis * start).to_array();
        let [u, v] = (axis * (start + 1)).to_array();
        BlockGraph::from_blog_text(&format!(
            "BLOG 1.0
             0: Port [{x},{y},0]
             1: ZXZ [{x},{y},1]
             2: XZX [{u},{v},1]
             3: Port [{u},{v},2]
             0 -> +Z
             1 -H> 2
             2 -> +Z"
        ))
        .unwrap()
    }

    #[test]
    fn spatial_wall_at_minimum_origin_preserves_layout() {
        let context = CompileContext::new(CompileConfig::new(3));
        for axis in [IVec2::X, IVec2::Y] {
            let layout = |start| {
                context
                    .compile_and_validate(&translated_pipe(axis, start))
                    .unwrap()
                    .bloq
                    .sorted_layout_coords()
                    .unwrap()
                    .to_vec()
            };
            let expected = layout(0);
            let placed = layout(i32::MIN / 8);
            let offset = axis * i32::MIN;
            assert_eq!(
                placed,
                expected.iter().map(|&q| q + offset).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn spatial_wall_reports_overflow_when_only_the_origin_fits() {
        let context = CompileContext::new(CompileConfig::new(5));
        for axis in [IVec2::X, IVec2::Y] {
            // Both d5 block origins fit, but the last patch extends beyond i32::MAX.
            let graph = translated_pipe(axis, i32::MAX / 12 - 1);
            assert!(matches!(
                context.compile_and_validate(&graph),
                Err(CompileError::CoordinateOverflow(_))
            ));
        }
    }
}
