use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::fmt;
use std::ops::Bound::{Excluded, Unbounded};

use bloq_graph::{
    Basis, Block, BlockGraph, BlockKind, Direction, PatchRotationKind, PortRole,
    checked_add_position,
};

use crate::CompileError;
use glam::{IVec2, IVec3};

pub(crate) type BlockSignatureMap = crate::FxMap<IVec3, BlockSignature>;

/// Four CNOTs per check, with the X and Z schedules sharing two layers.
pub(crate) const PLANAR_CX_SLOTS: usize = 6;

/// Connected faces reported by [`CompileError::InvalidConnectivity`].
///
/// Inspect which faces have pipes and Hadamard walls. Author connections using
/// [`BlockGraph`] and [`bloq_graph::Pipe`]; the compiler derives this diagnostic.
// Each face uses two bits in Direction::index() order: pipe, then Hadamard.
// A Hadamard wall always implies a pipe.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Connectivity(u16);

impl Connectivity {
    /// No connections on any face.
    pub(crate) const ISOLATED: Self = Self(0);

    /// Whether the given face has a pipe.
    pub const fn has_pipe(self, dir: Direction) -> bool {
        self.0 & (1 << (dir.index() * 2)) != 0
    }

    /// Whether the given face has a hadamard pipe.
    /// Only meaningful when [`has_pipe(dir)`](Self::has_pipe) is true.
    pub const fn has_hadamard(self, dir: Direction) -> bool {
        self.0 & (2 << (dir.index() * 2)) != 0
    }

    /// Set a pipe on the given face.
    pub(crate) const fn with_pipe(self, dir: Direction) -> Self {
        Self(self.0 | (1 << (dir.index() * 2)))
    }

    /// Set a plain pipe and clear any Hadamard bit on the face.
    pub(crate) const fn with_plain_pipe(self, dir: Direction) -> Self {
        let shift = dir.index() * 2;
        Self((self.0 & !(0b11 << shift)) | (1 << shift))
    }

    pub(crate) fn has_spatial_hadamard(self) -> bool {
        self.spatial_pipes().any(|dir| self.has_hadamard(dir))
    }

    /// Set a hadamard pipe on the given face (implies pipe).
    pub(crate) const fn with_hadamard(self, dir: Direction) -> Self {
        Self(self.0 | (0b11 << (dir.index() * 2)))
    }

    /// Iterate over spatial directions that have a pipe connection.
    pub fn spatial_pipes(self) -> impl Iterator<Item = Direction> {
        Direction::iter().filter(move |d| d.is_spatial() && self.has_pipe(*d))
    }

    /// Iterate over all directions that have a pipe connection.
    pub fn pipe_dirs(self) -> impl Iterator<Item = Direction> {
        Direction::iter().filter(move |d| self.has_pipe(*d))
    }

    /// Whether this block has no connections on any face.
    pub const fn is_isolated(self) -> bool {
        self.0 == 0
    }

    /// Whether the given face continues the block's own lattice.
    ///
    /// A spatial Hadamard *cedes* its face to the wall pipe, which owns the
    /// seam-facing cell column outright, so the cube must treat that face as
    /// closed everywhere a plain pipe would open it.
    pub(crate) const fn has_open_edge(self, dir: Direction) -> bool {
        self.has_pipe(dir) && !self.has_hadamard(dir)
    }
}

impl fmt::Debug for Connectivity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Self::ISOLATED {
            return write!(f, "Connectivity(ISOLATED)");
        }
        write!(f, "Connectivity(")?;
        let mut first = true;
        for dir in Direction::iter() {
            if self.has_pipe(dir) {
                if !first {
                    write!(f, " ")?;
                }
                first = false;
                if self.has_hadamard(dir) {
                    write!(f, "{dir}H")?;
                } else {
                    write!(f, "{dir}")?;
                }
            }
        }
        write!(f, ")")
    }
}

/// The CNOT order shared by cubes and planar rotations in a spatial component.
///
/// Merged patches drive shared data qubits. Each syndrome round must align
/// their gate slots and use compatible hook orientations across their seams.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum LayerSchedule {
    /// 4 slots — the compact schedule, for components of regular cubes only.
    #[default]
    Compact,
    /// 5 slots — the padded schedule a spatial cube's quadrant hooks need.
    Padded,
    /// Five shared slots for walls, cubes and planar rotations.
    Wall(PlanarFrames),
    /// Reflected hook order shared with a planar rotation. A spatial cube
    /// in the component requires a fifth slot to turn its quadrant hooks.
    PlanarHooks {
        flip_x: bool,
        flip_y: bool,
        padded: bool,
    },
    /// Six diagonal-hook slots shared by rotations with different displacements.
    Planar,
    /// A capped component shares five slots. Only the cap faces are local.
    SpatialY(Connectivity),
}

impl LayerSchedule {
    /// A wall without a rotation can choose either sweep diagonal.
    pub(crate) const WALL: Self = Self::Wall(PlanarFrames::None);

    pub(crate) fn planar_hooks(movement: IVec2, padded: bool) -> Self {
        Self::PlanarHooks {
            flip_x: movement.x < 0,
            flip_y: movement.y > 0,
            padded,
        }
    }
}

/// All members of a spatial component must use one CNOT order on shared data.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum PlanarFrames {
    #[default]
    None,
    One([i32; 2]),
    Mixed,
}

impl PlanarFrames {
    pub(crate) fn include(&mut self, kind: PatchRotationKind) {
        let movement = kind.movement().to_array();
        match *self {
            Self::None => *self = Self::One(movement),
            Self::One(previous) if previous != movement => *self = Self::Mixed,
            _ => {}
        }
    }

    pub(crate) fn apply(self, base: LayerSchedule) -> LayerSchedule {
        match (self, base) {
            (_, LayerSchedule::Wall(_)) => LayerSchedule::Wall(self),
            (Self::None, _) => base,
            (Self::One(movement), _) => {
                LayerSchedule::planar_hooks(movement.into(), base == LayerSchedule::Padded)
            }
            (Self::Mixed, _) => LayerSchedule::Planar,
        }
    }
}

/// Standalone schedules worth retaining before linking a definition.
pub(crate) fn definition_layer_schedules(
    kind: BlockKind,
    connectivity: Connectivity,
    may_join_planar: bool,
) -> Vec<LayerSchedule> {
    use LayerSchedule::{Compact, Padded};
    if connectivity.has_spatial_hadamard() {
        return Vec::new();
    }
    let mut schedules = if kind.is_planar_rotation() {
        Vec::new()
    } else {
        vec![Compact, Padded]
    };
    if !may_join_planar {
        return schedules;
    }
    schedules.push(LayerSchedule::Planar);
    for padded in [false, true] {
        if !padded && needs_padded_schedule(kind) {
            continue;
        }
        if let BlockKind::PatchRotation(rotation) = kind {
            schedules.push(LayerSchedule::planar_hooks(rotation.movement(), padded));
        } else {
            for x in [-1, 1] {
                for y in [-1, 1] {
                    schedules.push(LayerSchedule::planar_hooks(IVec2::new(x, y), padded));
                }
            }
        }
    }
    schedules
}

/// Local template cache key. Wall components are rescheduled after linking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct BlockSignature {
    pub kind: BlockKind,
    /// For cube blocks: the syndrome-extraction rounds the cube's
    /// [`CubeHeight`](bloq_graph::CubeHeight) resolves to at this compilation's
    /// distance. `None` for every other kind.
    ///
    /// The *resolved* count, not the symbolic height: two heights resolving
    /// alike at one distance compile to one template. The footprint half
    /// (`cells`) is deliberately absent — a cube's template is one patch
    /// replayed in time, and which faces are open is already in `connectivity`.
    /// `cube_templates_may_share_rounds_across_different_footprints` pins that.
    pub rounds: Option<u32>,
    pub connectivity: Connectivity,
    /// For Y, Measurement, Port, Selective, and T blocks: the top boundary basis
    /// of the neighboring cube's surface code patch. Determined by the adjacent
    /// cube's y-face basis. `None` for block kinds that do not attach to a
    /// temporal cube seam, except a spatial Y cap inherits the host's Z face.
    pub boundary_basis: Option<Basis>,
    /// The component's CNOT schedule for a cube or planar rotation.
    pub layer_schedule: Option<LayerSchedule>,
    /// The adjoining cube's open faces determine a spatial Y cap's gateway.
    pub spatial_y_host: Option<SpatialYHost>,
    /// For T blocks: the spatial side whose neighbor cell is reserved for the
    /// Steane cultivation spill — picked deterministically from graph
    /// occupancy by `t_surgery_sides`, so it is part of the signature (and thus
    /// the template cache key: the surgery geometry is a rigid transform per
    /// side). Ideal T sources use the canonical side without reserving a cell.
    /// `None` for every other kind.
    pub surgery_side: Option<Direction>,
}

impl BlockSignature {
    /// These cubes and rotations can only be compiled in their linked component.
    pub(crate) fn wall_schedule(&self) -> Option<PlanarFrames> {
        match self.layer_schedule {
            Some(LayerSchedule::Wall(frames)) => Some(frames),
            _ => None,
        }
    }

    /// Patch boundary basis for a Y, Measurement, Port, Selective, or T block,
    /// inherited from its single temporal cube neighbour's top-boundary basis
    /// (`kind.y()`), flipped across a Hadamard pipe.
    pub(crate) fn temporal_neighbor_boundary_basis(
        block: &Block,
        graph: &BlockGraph,
    ) -> Option<Basis> {
        let block_pos = block.pos();
        for dir in [Direction::ZPLUS, Direction::ZMINUS] {
            let Ok(neighbor_endpoint) = checked_add_position(block_pos, dir.to_ivec3()) else {
                continue;
            };
            let pipe = graph.get_pipe(block_pos, neighbor_endpoint);
            if let Some(neighbor) = graph.get_endpoint_block(neighbor_endpoint)
                && let BlockKind::Cube(kind) = neighbor.kind()
                && let Some(pipe) = pipe
            {
                let basis = kind.y();
                return Some(if pipe.is_hadamard() {
                    basis.flip()
                } else {
                    basis
                });
            }
            if let Some(pipe) = pipe {
                return graph.infer_pipe_basis_from_endpoint(pipe, block_pos)[1];
            }
        }
        None
    }

    pub(crate) fn template_connectivity(block: &Block, graph: &BlockGraph) -> Connectivity {
        Self::connectivity(block, graph, false)
    }

    pub(crate) fn graph_connectivity(block: &Block, graph: &BlockGraph) -> Connectivity {
        Self::connectivity(block, graph, true)
    }

    fn connectivity(block: &Block, graph: &BlockGraph, preserve_hadamard: bool) -> Connectivity {
        if let BlockKind::Walking(kind) = block.kind() {
            return Self::two_layer_endpoint_connectivity(
                block.pos(),
                kind.end_position(block.pos()),
                graph,
                preserve_hadamard,
            );
        }
        if let BlockKind::PatchRotation(kind) = block.kind()
            && !kind.is_planar()
        {
            return Self::two_layer_endpoint_connectivity(
                block.pos(),
                kind.end_position(block.pos()),
                graph,
                preserve_hadamard,
            );
        }

        let mut connectivity = Connectivity::ISOLATED;
        for dir in Direction::iter() {
            let endpoint = block.endpoint_for_direction(dir);
            let Ok(neighbor_pos) = checked_add_position(endpoint, dir.to_ivec3()) else {
                continue;
            };
            if let Some(pipe) = graph.get_pipe(endpoint, neighbor_pos) {
                // Templates only need the H flag when the cube cedes
                // its seam to a wall. Temporal realignment and the Y
                // endpoint sign are handled separately during lowering.
                connectivity =
                    if (preserve_hadamard && pipe.is_hadamard()) || is_spatial_wall(graph, pipe) {
                        connectivity.with_hadamard(dir)
                    } else {
                        connectivity.with_pipe(dir)
                    };
            }
        }
        connectivity
    }

    fn two_layer_endpoint_connectivity(
        start: IVec3,
        end: IVec3,
        graph: &BlockGraph,
        preserve_hadamard: bool,
    ) -> Connectivity {
        let mut connectivity = Connectivity::ISOLATED;
        for (endpoint, dir) in [(start, Direction::ZMINUS), (end, Direction::ZPLUS)] {
            let Ok(neighbor_pos) = checked_add_position(endpoint, dir.to_ivec3()) else {
                continue;
            };
            if let Some(pipe) = graph.get_pipe(endpoint, neighbor_pos) {
                connectivity = if preserve_hadamard && pipe.is_hadamard() {
                    connectivity.with_hadamard(dir)
                } else {
                    connectivity.with_pipe(dir)
                };
            }
        }
        connectivity
    }
}

/// The syndrome rounds a cube compiles to at `distance`, rejecting a height that
/// cannot produce a usable cube.
///
/// A cube's template is an initialization stage, a bulk loop and a measurement
/// stage, so it needs at least two rounds before the loop is even empty; the
/// bulk repetition count is `rounds - 2`. A height like `height=d/2` at `d = 3`
/// clears that, but `height=d-3` at `d = 3` does not.
pub(crate) fn cube_rounds(block: &Block, distance: u32) -> Result<u32, CompileError> {
    let height = block.height();
    let rounds = height.rounds(distance);
    match u32::try_from(rounds) {
        Ok(rounds) if rounds >= 2 => Ok(rounds),
        _ => Err(CompileError::CubeHeightTooShort {
            pos: block.pos(),
            height,
            distance,
            rounds,
        }),
    }
}

/// A cap depends on the host's open faces, the opposite cap and the
/// clock shared by the connected component.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SpatialYHost {
    pub(crate) faces: Connectivity,
    pub(crate) junction: bool,
}

impl SpatialYHost {
    pub(crate) fn new(kind: bloq_graph::CubeKind, faces: Connectivity, caps: Connectivity) -> Self {
        // A regular isolated host has a dedicated one- or two-cap
        // schedule. All other hosts use the same padded junction clock.
        let junction = kind.is_spatial() || faces.spatial_pipes().any(|d| !caps.has_pipe(d));
        Self { faces, junction }
    }

    pub(crate) fn opposed(self) -> bool {
        !self.junction && self.faces.spatial_pipes().count() == 2
    }

    pub(crate) fn closed_memory(self) -> bool {
        self.opposed()
            && !self.faces.has_pipe(Direction::ZMINUS)
            && !self.faces.has_pipe(Direction::ZPLUS)
    }
}

/// Direct spatial-Y cap directions attached to `cube` (pointing host -> cap).
fn cube_spatial_y_caps(graph: &BlockGraph, cube: &Block) -> Connectivity {
    let mut caps = Connectivity::ISOLATED;
    for dir in Direction::iter().filter(|d| d.is_spatial()) {
        let Ok(p) = checked_add_position(cube.pos(), dir.to_ivec3()) else {
            continue;
        };
        if graph.get_pipe(cube.pos(), p).is_some()
            && graph.get_block(p).is_some_and(|b| b.kind() == BlockKind::Y)
        {
            caps = caps.with_pipe(dir);
        }
    }
    caps
}

/// In a physical copy only, commute H through the degree-two wire
/// terminating at Y. Its active surfaces carry Y throughout, so the
/// source Pauli labels are unchanged. Each cube color change toggles
/// both incident H flags. Only the net sign remains on the cap.
pub(crate) fn fold_y_wires(
    graph: &mut std::borrow::Cow<'_, BlockGraph>,
    ports: &crate::port::PortExpansionMap,
    source: &BlockGraph,
) -> Result<(), CompileError> {
    use bloq_graph::{Action, MeasureTarget};

    let mut leaves: Vec<_> = graph
        .positions()
        .filter(|&p| is_spatial_y(graph, p))
        .collect();
    if leaves.is_empty() {
        return Ok(());
    }
    // A projected reference can omit the branch declarations. Protect both
    // arms and their cuts in the source, and only their spatial components.
    let mut pending = Vec::new();
    for action in source.action_graph().ordered_nodes() {
        match &action.action {
            Action::Measure {
                target: MeasureTarget::Node(pos),
                ..
            }
            | Action::Resolve { target: pos, .. } => pending.push(*pos),
            Action::Measure {
                target: MeasureTarget::Edge { src, dir },
                ..
            } => {
                pending.push(*src);
                pending.extend(checked_add_position(*src, dir.to_ivec3()).ok());
            }
            Action::Feedback { targets, .. } => pending.extend(targets.iter().map(|t| t.target)),
            Action::Let { .. } | Action::Branch { .. } | Action::DiscardIf(_) => {}
        }
    }
    for region in source.branch_definitions() {
        for arm in [false, true] {
            pending.extend(region.arm(arm).blocks().map(Block::pos));
            pending.extend(region.arm_incoming(arm).iter().map(|cut| cut.past));
        }
    }
    let mut protected = crate::FxSet::default();
    while let Some(endpoint) = pending.pop() {
        let Some(block) = graph.get_endpoint_block(endpoint) else {
            continue;
        };
        let pos = block.pos();
        if protected.insert(pos) {
            pending.extend(
                graph
                    .neighbors(pos)
                    .into_iter()
                    .map(Block::pos)
                    .filter(|neighbor| neighbor.z == pos.z),
            );
        }
    }
    leaves.sort_unstable_by_key(IVec3::to_array);
    for leaf in leaves {
        if protected.contains(&leaf) {
            continue;
        }
        let host = graph.neighbors(leaf)[0].pos();
        let (mut prev, mut pos) = (leaf, host);
        let mut wire = Vec::new();
        while let Some(block) = graph.get_block(pos) {
            let BlockKind::Cube(cube) = block.kind() else {
                break;
            };
            let neighbors = graph.neighbors(pos);
            let [a, b] = neighbors.as_slice() else { break };
            let other = if a.pos() == prev { *b } else { *a };
            let next = other.pos();
            if next.z != leaf.z || ports.contains_key(&next) {
                break;
            }
            if other.kind().is_y() {
                // With two Y ends on a lone bend both sign changes
                // cancel. Choose the frame without a shared check.
                if prev == leaf && caps_share_check(cube.z(), cube_spatial_y_caps(graph, block)) {
                    graph
                        .to_mut()
                        .set_block_kind(pos, BlockKind::Cube(cube).flip_xz_basis())?;
                }
                break;
            }
            if !other.kind().is_cube() {
                break;
            }
            wire.push((pos, next, block.kind()));
            (prev, pos) = (pos, next);
        }
        let mut flip = false;
        for (pos, next, kind) in wire.into_iter().rev() {
            if graph.get_pipe(pos, next).expect("wire edge").is_hadamard() {
                graph.to_mut().set_pipe_hadamard(pos, next, false)?;
                flip = !flip;
            }
            if flip {
                graph.to_mut().set_block_kind(pos, kind.flip_xz_basis())?;
            }
        }
        if flip {
            let h = graph.get_pipe(leaf, host).expect("cap edge").is_hadamard();
            graph.to_mut().set_pipe_hadamard(leaf, host, !h)?;
        }
    }
    Ok(())
}

/// Both sweeps would own the three-body check at this corner.
/// Reflect the corners for a dual checkerboard.
fn caps_share_check(temporal: Basis, caps: Connectivity) -> bool {
    let (south, north) = if temporal == Basis::X {
        (Direction::YMINUS, Direction::YPLUS)
    } else {
        (Direction::YPLUS, Direction::YMINUS)
    };
    (caps.has_pipe(Direction::XPLUS) && caps.has_pipe(south))
        || (caps.has_pipe(Direction::XMINUS) && caps.has_pipe(north))
}

fn validate_capped_cube(
    block: &Block,
    distance: u32,
    schedule: LayerSchedule,
) -> Result<(), CompileError> {
    let pos = block.pos();
    let LayerSchedule::SpatialY(caps) = schedule else {
        return Ok(());
    };
    if let BlockKind::Cube(kind) = block.kind()
        && caps_share_check(kind.z(), caps)
    {
        return Err(CompileError::PerpendicularSpatialYCaps { pos });
    }
    if block.height().rounds(distance) != i64::from(distance) {
        return Err(CompileError::UnsupportedSpatialYHost {
            pos,
            reason: "all cubes sharing a spatial Y component must resolve to exactly d rounds",
        });
    }
    Ok(())
}

pub(crate) fn derive_block_signature(
    graph: &BlockGraph,
    block: &Block,
    distance: u32,
    layer_schedule: LayerSchedule,
    surgery_side: Option<Direction>,
) -> Result<BlockSignature, CompileError> {
    let kind = block.kind();
    let connectivity = BlockSignature::template_connectivity(block, graph);
    if kind == BlockKind::Y
        && let Some(dir) = connectivity.spatial_pipes().next()
        && let Some(host) =
            graph.get_endpoint_block(checked_add_position(block.pos(), dir.to_ivec3())?)
        && let BlockKind::Cube(cube) = host.kind()
    {
        let faces = BlockSignature::template_connectivity(host, graph);
        return Ok(BlockSignature {
            kind,
            rounds: None,
            connectivity,
            boundary_basis: Some(cube.z()),
            layer_schedule: None,
            spatial_y_host: Some(SpatialYHost::new(
                cube,
                faces,
                cube_spatial_y_caps(graph, host),
            )),
            surgery_side: None,
        });
    }
    let is_cube = kind.is_cube();
    if is_cube {
        if matches!(
            layer_schedule,
            LayerSchedule::Wall(_) | LayerSchedule::Planar | LayerSchedule::PlanarHooks { .. }
        ) && !cube_spatial_y_caps(graph, block).is_isolated()
        {
            return Err(CompileError::UnsupportedSpatialYHost {
                pos: block.pos(),
                reason: if matches!(layer_schedule, LayerSchedule::Wall(_)) {
                    "a spatial Y cap cannot share a component with a spatial Hadamard wall"
                } else {
                    "a spatial Y cap cannot share a component with a planar rotation"
                },
            });
        }
        validate_capped_cube(block, distance, layer_schedule)?;
    }
    let boundary_basis = matches!(
        kind,
        BlockKind::Y
            | BlockKind::Measurement(_)
            | BlockKind::Port
            | BlockKind::Selective(_)
            | BlockKind::T
    )
    .then(|| BlockSignature::temporal_neighbor_boundary_basis(block, graph))
    .flatten();
    Ok(BlockSignature {
        kind,
        rounds: is_cube.then(|| cube_rounds(block, distance)).transpose()?,
        connectivity,
        boundary_basis,
        layer_schedule: (is_cube || kind.is_planar_rotation()).then_some(layer_schedule),
        spatial_y_host: None,
        surgery_side,
    })
}

pub(crate) fn block_signatures(
    graph: &BlockGraph,
    layer_schedules: &LayerScheduleMap,
    config: crate::CompileConfig,
) -> Result<BlockSignatureMap, CompileError> {
    let t_surgery_sides = t_surgery_sides(graph, config.prepare_t_with_mpps())?;

    graph
        .blocks()
        .map(|block| {
            let signature = derive_block_signature(
                graph,
                block,
                config.code_distance(),
                layer_schedule_at(layer_schedules, block.pos()),
                t_surgery_sides.get(&block.pos()).copied(),
            )?;
            Ok((block.pos(), signature))
        })
        .collect()
}

/// Per-site signatures used to build relocatable definition objects before global
/// component schedules and T-spill allocation are known. The module compiler
/// retains standalone variants. Spatial walls take their clock from the
/// connected geometry after linking.
pub(crate) fn relocatable_block_signatures(
    graph: &BlockGraph,
    positions: &crate::FxSet<IVec3>,
    distance: u32,
) -> Result<BlockSignatureMap, CompileError> {
    let schedules = join_component_layer_schedules(graph);
    graph
        .blocks()
        .filter(|block| positions.contains(&block.pos()))
        .map(|block| {
            let kind = block.kind();
            let signature = derive_block_signature(
                graph,
                block,
                distance,
                layer_schedule_at(&schedules, block.pos()),
                (kind == BlockKind::T)
                    .then_some(crate::block::fixed_bulk::t::SurgeryLayout::SIDE_PRIORITY[0]),
            )?;
            Ok((block.pos(), signature))
        })
        .collect()
}

/// Pick each T block's Steane-spill side: a side in
/// [`SurgeryLayout::SIDE_PRIORITY`] whose neighbor cell is neither occupied by a
/// block nor claimed as another T block's spill. The whole neighbor cell is
/// reserved — conservative (the spill is only a margin strip), but it keeps two
/// adjacent T blocks from silently sharing spill space.
/// Ideal preparations need no spill and use one canonical signature side.
///
/// Free sides are ranked by what the factory would wait for, using source
/// occupancy because the side selects templates before any node exists:
///
/// 1. Avoid a column holding an earlier output, whose patch is never released
///    before the program ends in the dynamic VM.
/// 2. Prefer the earliest release across the whole footprint. The T's own
///    column counts, so a side wins only if it lets the factory start sooner.
/// 3. Among equal releases, prefer the spill column whose next use is latest,
///    with no later use best. This is a geometric heuristic, not a deadline:
///    retries stay unbounded, and ownership edges enforce safety.
///
/// Remaining ties keep [`SurgeryLayout::SIDE_PRIORITY`]. Source z only ranks
/// sides here. Occupancy order edges enforce the execution order.
///
/// Assignment is deterministic bipartite matching. An augmenting path may move
/// an earlier T off its first choice when a later T needs that cell; unlike
/// backtracking, work stays polynomial in the linked layout size.
pub(crate) fn t_surgery_sides(
    graph: &BlockGraph,
    prepare_t_with_mpps: bool,
) -> Result<crate::FxMap<IVec3, Direction>, CompileError> {
    let t_positions: Vec<IVec3> = graph
        .blocks()
        .filter(|block| block.kind() == BlockKind::T)
        .map(Block::pos)
        .collect();
    if prepare_t_with_mpps {
        // Compact preparation occupies only the normal patch; the side is a cache identity.
        return Ok(t_positions
            .into_iter()
            .map(|position| {
                (
                    position,
                    crate::block::fixed_bulk::t::SurgeryLayout::SIDE_PRIORITY[0],
                )
            })
            .collect());
    }
    let mut earliest_output = crate::FxMap::<IVec2, i32>::default();
    for block in graph.blocks().filter(|block| block.port_role().is_some()) {
        // A multiplex output is private and leaves no live patch behind.
        if crate::lower::resolved_port_role(graph, block.pos()) == PortRole::Output {
            let earliest = earliest_output
                .entry(block.pos().truncate())
                .or_insert(block.pos().z);
            *earliest = (*earliest).min(block.pos().z);
        }
    }
    assign_linked_t_surgery_sides(
        t_positions,
        occupied_branch_positions(graph)?,
        earliest_output,
    )
}

/// Shared templates must leave room for every authored branch arm.
pub(crate) fn occupied_branch_positions(
    graph: &BlockGraph,
) -> Result<crate::FxSet<IVec3>, CompileError> {
    let mut occupied = graph.occupied_positions().collect::<crate::FxSet<_>>();
    for region in graph.branch_regions()? {
        for block in region.on_false().blocks().chain(region.on_true().blocks()) {
            occupied.extend(
                block
                    .reserved_offsets()
                    .into_iter()
                    .map(|offset| block.pos() + offset),
            );
        }
    }
    Ok(occupied)
}

pub(crate) fn assign_linked_t_surgery_sides(
    mut t_positions: Vec<IVec3>,
    reserved: crate::FxSet<IVec3>,
    earliest_output: crate::FxMap<IVec2, i32>,
) -> Result<crate::FxMap<IVec3, Direction>, CompileError> {
    if t_positions.is_empty() {
        return Ok(crate::FxMap::default());
    }
    t_positions.sort_by_key(|pos| (pos.z, pos.x, pos.y));

    // Source layers occupied per column, grown by each T's matched spill so
    // that later T blocks see earlier cultivation space as occupied.
    let mut occupancy = crate::FxMap::<IVec2, BTreeSet<i32>>::default();
    for cell in &reserved {
        occupancy.entry(cell.truncate()).or_default().insert(cell.z);
    }

    let mut candidates = Vec::with_capacity(t_positions.len());
    let mut owner = crate::FxMap::<IVec3, usize>::default();
    for (index, &position) in t_positions.iter().enumerate() {
        let release_of = |column: IVec2| {
            occupancy
                .get(&column)
                .and_then(|layers| layers.range(..position.z).next_back().copied())
        };
        let own_release = release_of(position.truncate());
        let mut sides = crate::block::fixed_bulk::t::SurgeryLayout::SIDE_PRIORITY
            .into_iter()
            .filter_map(|side| {
                let cell = checked_add_position(position, side.to_ivec3()).ok()?;
                (!reserved.contains(&cell)).then_some((cell, side))
            })
            .collect::<Vec<_>>();
        // The sort is stable, so equal ranks keep the side priority.
        sides.sort_by_cached_key(|(cell, _)| {
            let column = cell.truncate();
            let holds_output = earliest_output
                .get(&column)
                .is_some_and(|&earliest| earliest < position.z);
            let next_use = occupancy.get(&column).and_then(|layers| {
                layers
                    .range((Excluded(position.z), Unbounded))
                    .next()
                    .copied()
            });
            (
                holds_output,
                own_release.max(release_of(column)),
                Reverse(next_use.unwrap_or(i32::MAX)),
            )
        });
        candidates.push(sides);
        if !augment_surgery_matching(
            index,
            &candidates,
            &mut crate::FxSet::default(),
            &mut owner,
            &mut occupancy,
        ) {
            return Err(CompileError::TBlockNeedsFreeNeighbor { pos: position });
        }
    }
    Ok(owner
        .into_iter()
        .map(|(cell, index)| {
            let side = candidates[index]
                .iter()
                .find_map(|&(candidate, side)| (candidate == cell).then_some(side))
                .expect("matched spill cell belongs to its T candidate set");
            (t_positions[index], side)
        })
        .collect())
}

fn augment_surgery_matching(
    index: usize,
    candidates: &[Vec<(IVec3, Direction)>],
    visited: &mut crate::FxSet<IVec3>,
    owner: &mut crate::FxMap<IVec3, usize>,
    occupancy: &mut crate::FxMap<IVec2, BTreeSet<i32>>,
) -> bool {
    // A free side comes before displacing another T from its ranked choice.
    if let Some(&(cell, _)) = candidates[index]
        .iter()
        .find(|(cell, _)| !owner.contains_key(cell))
    {
        owner.insert(cell, index);
        occupancy.entry(cell.truncate()).or_default().insert(cell.z);
        return true;
    }
    for &(cell, _) in &candidates[index] {
        if visited.insert(cell)
            && augment_surgery_matching(owner[&cell], candidates, visited, owner, occupancy)
        {
            owner.insert(cell, index);
            return true;
        }
    }
    false
}

pub(crate) type LayerScheduleMap = crate::FxMap<IVec3, LayerSchedule>;

/// The component schedule at `pos`. An omitted position uses the compact schedule.
pub(crate) fn layer_schedule_at(schedules: &LayerScheduleMap, pos: IVec3) -> LayerSchedule {
    schedules.get(&pos).copied().unwrap_or_default()
}

/// Schedule a pinned component with the same wall and rotation rules as the
/// guarded planner. All spatial pipes connect their owners, including a
/// rotation's second corner.
pub(crate) fn join_component_layer_schedules(graph: &BlockGraph) -> LayerScheduleMap {
    let mut schedules = LayerScheduleMap::default();
    let has_caps = graph.blocks().any(|block| is_spatial_y(graph, block.pos()));
    for members in graph.spatial_layer_components().into_values().flatten() {
        let mut base = LayerSchedule::Compact;
        let mut frames = PlanarFrames::default();
        for &pos in &members {
            let block = graph.get_block(pos).expect("component member");
            if let BlockKind::PatchRotation(kind) = block.kind() {
                frames.include(kind);
            }
            if graph.pipes_at(pos).any(|pipe| is_spatial_wall(graph, pipe)) {
                base = LayerSchedule::WALL;
            } else if needs_padded_schedule(block.kind()) {
                base = base.max(LayerSchedule::Padded);
            }
        }
        let schedule = frames.apply(base);
        if schedule != LayerSchedule::Compact {
            schedules.extend(members.iter().map(|&pos| (pos, schedule)));
        }
        if has_caps {
            assign_spatial_y_schedules(graph, &members, &mut schedules);
        }
    }
    schedules
}

pub(crate) fn needs_padded_schedule(kind: BlockKind) -> bool {
    matches!(kind, BlockKind::Cube(cube) if cube.is_spatial())
}

/// H conjugates a terminal Y to -Y. Only a nonterminal spatial H
/// needs its own physical check schedule and seam template.
pub(crate) fn is_spatial_wall(graph: &BlockGraph, pipe: &bloq_graph::Pipe) -> bool {
    pipe.is_hadamard() && pipe.dir().is_spatial() && !has_y_endpoint(graph, pipe.src(), pipe.dst())
}

pub(crate) fn has_y_endpoint(graph: &BlockGraph, a: IVec3, b: IVec3) -> bool {
    [a, b].into_iter().any(|pos| {
        graph
            .get_block(pos)
            .is_some_and(|block| block.kind().is_y())
    })
}

pub(crate) fn is_spatial_y(graph: &BlockGraph, pos: IVec3) -> bool {
    graph
        .get_block(pos)
        .is_some_and(|b| b.kind() == BlockKind::Y)
        && graph.pipes_at(pos).any(|p| p.dir().is_spatial())
}

/// Keep every member of a capped component on the same five slots.
pub(crate) fn assign_spatial_y_schedules(
    graph: &BlockGraph,
    members: &[IVec3],
    schedules: &mut LayerScheduleMap,
) {
    if !matches!(
        layer_schedule_at(schedules, members[0]),
        LayerSchedule::Compact | LayerSchedule::Padded
    ) {
        return;
    }
    let caps = |pos| cube_spatial_y_caps(graph, graph.get_block(pos).expect("component cube"));
    if members.iter().any(|&pos| !caps(pos).is_isolated()) {
        for &pos in members {
            schedules.insert(pos, LayerSchedule::SpatialY(caps(pos)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bloq_graph::{Pipe, WalkingBoundaryKind, WalkingKind};
    use rstest::rstest;

    use crate::CompileConfig;

    #[test]
    fn measured_temporal_edge_protects_both_y_wire_layers_in_either_orientation() {
        let mut graph = BlockGraph::new();
        for z in [0, 1] {
            graph.add_block(Block::new(IVec3::new(-1, 0, z), BlockKind::Y));
            graph.add_block(cube(IVec3::new(0, 0, z), bloq_graph::CubeKind::ZXZ));
            graph.add_block(cube(IVec3::new(1, 0, z), bloq_graph::CubeKind::XZX));
            graph.add_pipe(Pipe::new(IVec3::new(-1, 0, z), Direction::XPLUS));
            graph.add_pipe(Pipe::new(IVec3::new(0, 0, z), Direction::XPLUS));
            graph
                .set_pipe_hadamard(IVec3::new(0, 0, z), IVec3::new(1, 0, z), true)
                .unwrap();
        }
        graph.add_pipe(Pipe::new(IVec3::X, Direction::ZPLUS));
        for (z, dir) in [(0, Direction::ZPLUS), (1, Direction::ZMINUS)] {
            let mut source = graph.clone();
            source
                .set_actions_lenient(vec![bloq_graph::Action::Measure {
                    target: bloq_graph::MeasureTarget::Edge {
                        src: IVec3::new(1, 0, z),
                        dir,
                    },
                    name: "m".into(),
                }])
                .unwrap();
            let mut folded = std::borrow::Cow::Borrowed(&graph);
            fold_y_wires(&mut folded, &Default::default(), &source).unwrap();
            for layer in [0, 1] {
                assert!(
                    folded
                        .get_pipe(IVec3::new(0, 0, layer), IVec3::new(1, 0, layer))
                        .unwrap()
                        .is_hadamard()
                );
            }
        }
    }

    #[test]
    fn spatial_cube_pads_its_whole_component() {
        let mut graph = BlockGraph::new();
        graph.add_block(Block::new(
            IVec3::new(0, 0, 0),
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        ));
        graph.add_block(Block::new(
            IVec3::new(1, 0, 0),
            BlockKind::Cube(bloq_graph::CubeKind::ZZX),
        ));
        graph.add_block(Block::new(IVec3::new(2, 0, 0), BlockKind::Y));
        graph.add_block(Block::new(
            IVec3::new(1, 1, 0),
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        ));
        graph.add_pipe(Pipe::new(IVec3::new(1, 0, 0), Direction::YPLUS));

        let regular = IVec3::new(0, 0, 0);
        let spatial = IVec3::new(1, 0, 0);
        let connected_regular = IVec3::new(1, 1, 0);
        let y = IVec3::new(2, 0, 0);

        // Exercise the production signature path rather than a per-block helper,
        // so the test covers the same spatial-component set the compiler uses.
        let signatures = block_signatures(
            &graph,
            &join_component_layer_schedules(&graph),
            CompileConfig::new(3),
        )
        .expect("valid graph");

        assert_eq!(
            signatures
                .get(&regular)
                .expect("regular cube signature")
                .layer_schedule,
            Some(LayerSchedule::Compact)
        );
        assert_eq!(
            signatures
                .get(&spatial)
                .expect("spatial cube signature")
                .layer_schedule,
            Some(LayerSchedule::Padded)
        );
        assert_eq!(
            signatures
                .get(&connected_regular)
                .expect("spatial-connected regular cube signature")
                .layer_schedule,
            Some(LayerSchedule::Padded)
        );
        assert_eq!(
            signatures
                .get(&y)
                .expect("Y block signature")
                .layer_schedule,
            None
        );
    }

    /// A cube at `pos` in the z = 0 layer.
    fn cube(pos: IVec3, kind: bloq_graph::CubeKind) -> Block {
        Block::new(pos, BlockKind::Cube(kind))
    }

    #[test]
    fn spatial_hadamard_extends_its_whole_component() {
        use bloq_graph::CubeKind::{XZX, ZXZ};

        let mut graph = BlockGraph::new();
        // A wall between two regular cubes, one of which merges on further.
        graph.add_block(cube(IVec3::ZERO, XZX));
        graph.add_block(cube(IVec3::new(1, 0, 0), XZX));
        graph.add_block(cube(IVec3::new(1, 1, 0), ZXZ));
        // A second component in the same layer, out of the wall's reach.
        graph.add_block(cube(IVec3::new(5, 0, 0), ZXZ));
        graph.add_pipe(Pipe::new(IVec3::new(1, 0, 0), Direction::YPLUS));
        assert!(join_component_layer_schedules(&graph).is_empty());
        graph.add_pipe(Pipe::new(IVec3::ZERO, Direction::XPLUS).with_hadamard());

        let schedules = join_component_layer_schedules(&graph);
        for pos in [IVec3::ZERO, IVec3::new(1, 0, 0), IVec3::new(1, 1, 0)] {
            assert_eq!(
                layer_schedule_at(&schedules, pos),
                LayerSchedule::WALL,
                "{pos} shares the wall's component"
            );
        }
        assert_eq!(
            layer_schedule_at(&schedules, IVec3::new(5, 0, 0)),
            LayerSchedule::Compact
        );
    }

    #[test]
    fn spatial_hadamard_outranks_a_spatial_cube_in_the_same_component() {
        use bloq_graph::CubeKind::{XXZ, XZX};

        let mut graph = BlockGraph::new();
        graph.add_block(cube(IVec3::ZERO, XZX));
        graph.add_block(cube(IVec3::new(1, 0, 0), XXZ));
        graph.add_pipe(Pipe::new(IVec3::ZERO, Direction::XPLUS).with_hadamard());

        let schedules = join_component_layer_schedules(&graph);
        assert_eq!(
            layer_schedule_at(&schedules, IVec3::new(1, 0, 0)),
            LayerSchedule::WALL,
            "the spatial cube's padded demand must not win over the wall's"
        );
        assert_eq!(
            layer_schedule_at(&schedules, IVec3::ZERO),
            LayerSchedule::WALL
        );
    }

    /// Rounds resolve as `ceil(k*d) + n` on integers, and a cube that lands
    /// below two rounds is rejected by name rather than compiled into a
    /// template with no measurement stage.
    #[rstest]
    #[case("d/2", 3, 2)]
    #[case("d/2", 7, 4)]
    #[case("3d/2", 7, 11)]
    #[case("3d+2", 7, 23)]
    #[case("d-1", 7, 6)]
    fn cube_rounds_resolve_the_height_at_the_code_distance(
        #[case] height: &str,
        #[case] distance: u32,
        #[case] expected: u32,
    ) {
        let cube = Block::new(IVec3::ZERO, BlockKind::Cube(bloq_graph::CubeKind::ZXZ))
            .with_height(height.parse().expect("valid height"))
            .expect("cube accepts a height");

        assert_eq!(
            cube_rounds(&cube, distance).expect("height resolves"),
            expected
        );
    }

    #[rstest]
    #[case("d-2", 3)]
    #[case("d/2-1", 3)]
    #[case("d-9", 7)]
    fn cube_rounds_reject_a_height_below_two_rounds(#[case] height: &str, #[case] distance: u32) {
        let cube = Block::new(
            IVec3::new(1, 2, 3),
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        )
        .with_height(height.parse().expect("valid height"))
        .expect("cube accepts a height");

        let error = cube_rounds(&cube, distance).expect_err("too short to compile");
        let CompileError::CubeHeightTooShort { pos, rounds, .. } = error else {
            panic!("expected a too-short height error, got {error}");
        };
        assert_eq!(pos, IVec3::new(1, 2, 3));
        assert!(rounds < 2, "{rounds}");
    }

    #[test]
    fn tall_cube_signature_checks_top_temporal_endpoint() {
        let mut graph = BlockGraph::new();
        graph.add_block(
            Block::new(
                IVec3::new(0, 0, 0),
                BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
            )
            .with_height("2d".parse().expect("valid height"))
            .unwrap(),
        );
        graph.add_block(Block::new(IVec3::new(0, 0, 2), BlockKind::Port));
        graph.add_pipe(Pipe::new(IVec3::new(0, 0, 1), Direction::ZPLUS));

        let signature = block_signatures(
            &graph,
            &join_component_layer_schedules(&graph),
            CompileConfig::new(3),
        )
        .expect("valid graph")[&IVec3::ZERO];

        assert_eq!(signature.rounds, Some(6));
        assert!(signature.connectivity.has_pipe(Direction::ZPLUS));
    }

    #[test]
    fn tall_spatial_cube_does_not_mark_unconnected_overlapping_layer_cube() {
        let mut graph = BlockGraph::new();
        graph.add_block(Block::new(
            IVec3::new(0, 0, 1),
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        ));
        graph.add_block(
            Block::new(
                IVec3::new(1, 0, 0),
                BlockKind::Cube(bloq_graph::CubeKind::ZZX),
            )
            .with_height("2d".parse().expect("valid height"))
            .unwrap(),
        );

        let signatures = block_signatures(
            &graph,
            &join_component_layer_schedules(&graph),
            CompileConfig::new(3),
        )
        .expect("valid graph");

        assert_eq!(
            signatures[&IVec3::new(0, 0, 1)].layer_schedule,
            Some(LayerSchedule::Compact)
        );
        assert_eq!(
            signatures[&IVec3::new(1, 0, 0)].layer_schedule,
            Some(LayerSchedule::Padded)
        );
    }

    #[test]
    fn y_boundary_basis_flips_across_hadamard_edge() {
        let mut graph = BlockGraph::new();
        graph.add_block(Block::new(IVec3::new(0, 0, 0), BlockKind::Y));
        graph.add_block(Block::new(
            IVec3::new(0, 0, 1),
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        ));
        graph.add_pipe(Pipe::new(IVec3::new(0, 0, 0), Direction::ZPLUS).with_hadamard());

        assert_eq!(
            block_signatures(
                &graph,
                &join_component_layer_schedules(&graph),
                CompileConfig::new(3)
            )
            .expect("valid graph")[&IVec3::new(0, 0, 0)]
                .boundary_basis,
            Some(Basis::Z)
        );
    }

    #[test]
    fn measurement_signature_inherits_boundary_basis_across_hadamard_edge() {
        let mut graph = BlockGraph::new();
        graph.add_block(Block::new(
            IVec3::ZERO,
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        ));
        graph.add_block(Block::new(IVec3::Z, BlockKind::Measurement(Basis::X)));
        graph.add_pipe(Pipe::new(IVec3::ZERO, Direction::ZPLUS).with_hadamard());

        let signatures = block_signatures(
            &graph,
            &join_component_layer_schedules(&graph),
            CompileConfig::new(3),
        )
        .expect("valid graph");
        assert_eq!(signatures[&IVec3::Z].boundary_basis, Some(Basis::Z));
        assert!(
            signatures[&IVec3::Z]
                .connectivity
                .has_pipe(Direction::ZMINUS)
        );
    }

    #[test]
    fn y_boundary_basis_resolves_tall_cube_top_endpoint() {
        let mut graph = BlockGraph::new();
        graph.add_block(
            Block::new(
                IVec3::new(0, 0, 0),
                BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
            )
            .with_height("2d".parse().expect("valid height"))
            .unwrap(),
        );
        graph.add_block(Block::new(IVec3::new(0, 0, 2), BlockKind::Y));
        graph.add_pipe(Pipe::new(IVec3::new(0, 0, 1), Direction::ZPLUS));

        assert_eq!(
            block_signatures(
                &graph,
                &join_component_layer_schedules(&graph),
                CompileConfig::new(3)
            )
            .expect("valid graph")[&IVec3::new(0, 0, 2)]
                .boundary_basis,
            Some(Basis::X)
        );
    }

    #[test]
    fn y_boundary_basis_ignores_adjacent_unpiped_cube() {
        let mut graph = BlockGraph::new();
        graph.add_block(Block::new(IVec3::ZERO, BlockKind::Y));
        graph.add_block(Block::new(
            IVec3::Z,
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        ));

        assert_eq!(
            block_signatures(
                &graph,
                &join_component_layer_schedules(&graph),
                CompileConfig::new(3)
            )
            .expect("valid graph")[&IVec3::ZERO]
                .boundary_basis,
            None
        );
    }

    #[test]
    fn y_boundary_basis_falls_back_to_graph_pipe_inference() {
        let mut graph = BlockGraph::new();
        graph.add_block(Block::new(IVec3::ZERO, BlockKind::Y));
        graph.add_block(Block::new(IVec3::Z, BlockKind::Y));
        graph.add_pipe(Pipe::new(IVec3::ZERO, Direction::ZPLUS));

        assert_eq!(
            graph.infer_pipe_basis(graph.pipes().next().unwrap())[1],
            Some(Basis::Z)
        );
        assert_eq!(
            block_signatures(
                &graph,
                &join_component_layer_schedules(&graph),
                CompileConfig::new(3)
            )
            .expect("valid graph")[&IVec3::ZERO]
                .boundary_basis,
            Some(Basis::Z)
        );
    }

    #[test]
    fn walking_connectivity_checks_virtual_end_endpoint() {
        let mut graph = BlockGraph::new();
        let walking = WalkingKind::new(WalkingBoundaryKind::ZXZ, glam::ivec2(1, 1)).unwrap();
        graph.add_block(Block::new(IVec3::ZERO, BlockKind::Walking(walking)));
        graph.add_block(Block::new(IVec3::new(1, 1, 2), BlockKind::Port));
        graph.add_pipe(Pipe::new(
            walking.end_position(IVec3::ZERO),
            Direction::ZPLUS,
        ));

        let signature = block_signatures(
            &graph,
            &join_component_layer_schedules(&graph),
            CompileConfig::new(3),
        )
        .expect("valid graph")[&IVec3::ZERO];

        assert!(signature.connectivity.has_pipe(Direction::ZPLUS));
        assert!(!signature.connectivity.has_pipe(Direction::ZMINUS));
    }

    /// A T block at `pos` under a ZXZ cube, optionally with same-layer neighbor
    /// cubes boxing it in.
    fn t_graph(pos: IVec3, neighbors: &[IVec3]) -> BlockGraph {
        let mut graph = BlockGraph::new();
        graph.add_block(Block::new(pos, BlockKind::T));
        graph.add_block(Block::new(
            pos + IVec3::Z,
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        ));
        graph.add_pipe(Pipe::new(pos, Direction::ZPLUS));
        for &neighbor in neighbors {
            graph.add_block(Block::new(
                neighbor,
                BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
            ));
        }
        graph
    }

    fn t_side(graph: &BlockGraph, pos: IVec3) -> Option<Direction> {
        block_signatures(
            graph,
            &join_component_layer_schedules(graph),
            CompileConfig::new(3),
        )
        .expect("valid graph")[&pos]
            .surgery_side
    }

    #[test]
    fn t_surgery_side_picks_first_free_in_priority_order() {
        let pos = IVec3::ZERO;
        // All four sides free: -y wins.
        assert_eq!(t_side(&t_graph(pos, &[]), pos), Some(Direction::YMINUS));
        // -y occupied: falls through to +x.
        assert_eq!(
            t_side(&t_graph(pos, &[IVec3::new(0, -1, 0)]), pos),
            Some(Direction::XPLUS)
        );
        // -y and +x occupied: +y.
        assert_eq!(
            t_side(
                &t_graph(pos, &[IVec3::new(0, -1, 0), IVec3::new(1, 0, 0)]),
                pos
            ),
            Some(Direction::YPLUS)
        );
    }

    #[test]
    fn t_surgery_side_ranks_by_output_then_release_then_next_use() {
        let at = IVec3::new;
        let pos = at(0, 0, 4);
        let (plus_y, minus_x) = (at(0, 1, 4), at(-1, 0, 4));
        for (occupied, side) in [
            // A free column beats occupied ones, whatever the priority.
            (vec![at(0, -1, 3), at(1, 0, 2)], Direction::YPLUS),
            // Among occupied columns, the earliest release wins.
            (
                vec![at(0, -1, 3), at(1, 0, 2), plus_y, minus_x],
                Direction::XPLUS,
            ),
            // Moving the spill cannot start the T before its own column releases.
            (vec![at(0, 0, 3), at(0, -1, 2)], Direction::YMINUS),
            // Equal releases go to the latest next use.
            (
                vec![at(0, -1, 5), at(1, 0, 7), plus_y, minus_x],
                Direction::XPLUS,
            ),
            // An earlier release beats a later next use.
            (
                vec![at(0, -1, 1), at(0, -1, 5), at(1, 0, 3), plus_y, minus_x],
                Direction::YMINUS,
            ),
        ] {
            let graph = t_graph(pos, &occupied);
            assert_eq!(t_side(&graph, pos), Some(side), "{occupied:?}");
        }

        // An earlier output loses to any later release.
        let mut graph = t_graph(pos, &[at(1, 0, 3), at(0, 1, 3), at(-1, 0, 3)]);
        graph.add_block(
            Block::new(at(0, -1, 1), BlockKind::Port)
                .with_port_role(PortRole::Output)
                .unwrap(),
        );
        assert_eq!(t_side(&graph, pos), Some(Direction::XPLUS));

        // A later T avoids an earlier T's spill, in the first case below, and
        // takes a free side rather than displace its choice, in the second.
        for (first, blocked, second) in [
            (at(-1, 0, 0), at(-1, -1, 0), at(0, 1, 2)),
            (at(-1, -1, 4), at(-1, -2, 4), at(0, 0, 4)),
        ] {
            let mut graph = t_graph(first, &[blocked]);
            graph.add_block(Block::new(second, BlockKind::T));
            graph.add_block(Block::new(
                second + IVec3::Z,
                BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
            ));
            graph.add_pipe(Pipe::new(second, Direction::ZPLUS));
            assert_eq!(t_side(&graph, first), Some(Direction::XPLUS));
            assert_eq!(t_side(&graph, second), Some(Direction::XPLUS));
        }
    }

    #[test]
    fn signature_neighbor_steps_do_not_wrap_at_coordinate_limits() {
        let pos = IVec3::new(i32::MAX, i32::MIN, 0);
        let graph = t_graph(pos, &[]);

        assert_eq!(
            t_side(&graph, pos),
            Some(Direction::YPLUS),
            "-Y and +X overflow, so +Y is the first available spill side"
        );

        let isolated = Block::new(IVec3::new(i32::MAX, 0, 0), BlockKind::Port);
        assert!(BlockSignature::template_connectivity(&isolated, &BlockGraph::new()).is_isolated());
    }

    #[test]
    fn t_surgery_side_reservation_is_exclusive_between_t_blocks() {
        // Two T blocks whose only mutually free side is the single cell between
        // them: the left T (first in sorted (z, x, y) order) reserves it as its
        // +x spill, so the right T finds every side occupied or reserved.
        let mut graph = t_graph(IVec3::ZERO, &[IVec3::new(0, -1, 0), IVec3::new(2, -1, 0)]);
        graph.add_block(Block::new(IVec3::new(2, 0, 0), BlockKind::T));
        graph.add_block(Block::new(
            IVec3::new(2, 0, 1),
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        ));
        graph.add_pipe(Pipe::new(IVec3::new(2, 0, 0), Direction::ZPLUS));
        // Box the left T's remaining sides except +x, and the right T's +x/+y,
        // so the shared cell (1, 0, 0) is the decisive one.
        for boxed in [
            IVec3::new(0, 1, 0),
            IVec3::new(-1, 0, 0),
            IVec3::new(3, 0, 0),
            IVec3::new(2, 1, 0),
        ] {
            graph.add_block(Block::new(
                boxed,
                BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
            ));
        }

        assert!(matches!(
            block_signatures(&graph, &join_component_layer_schedules(&graph), CompileConfig::new(3)).unwrap_err(),
            CompileError::TBlockNeedsFreeNeighbor { pos } if pos == IVec3::new(2, 0, 0)
        ));
    }

    #[test]
    fn t_surgery_matching_reassigns_for_a_later_blocks_only_option() {
        // The left T has two free sides (+x, +y); the right T's only free side
        // is the shared middle cell (1, 0, 0) — the left T's +x. A greedy
        // first-fit would grab it for the left T (priority: -y blocked, then
        // +x) and reject the graph; an augmenting path moves the left T to +y
        // and satisfies both.
        let mut graph = t_graph(IVec3::ZERO, &[IVec3::new(0, -1, 0)]);
        graph.add_block(Block::new(IVec3::new(2, 0, 0), BlockKind::T));
        graph.add_block(Block::new(
            IVec3::new(2, 0, 1),
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        ));
        graph.add_pipe(Pipe::new(IVec3::new(2, 0, 0), Direction::ZPLUS));
        for boxed in [
            IVec3::new(2, -1, 0),
            IVec3::new(3, 0, 0),
            IVec3::new(2, 1, 0),
        ] {
            graph.add_block(Block::new(
                boxed,
                BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
            ));
        }

        assert_eq!(t_side(&graph, IVec3::ZERO), Some(Direction::YPLUS));
        assert_eq!(t_side(&graph, IVec3::new(2, 0, 0)), Some(Direction::XMINUS));
    }

    #[test]
    fn t_block_boxed_on_all_sides_needs_free_neighbor() {
        let pos = IVec3::ZERO;
        let graph = t_graph(
            pos,
            &[
                IVec3::new(0, -1, 0),
                IVec3::new(1, 0, 0),
                IVec3::new(0, 1, 0),
                IVec3::new(-1, 0, 0),
            ],
        );
        assert!(matches!(
            block_signatures(&graph, &join_component_layer_schedules(&graph), CompileConfig::new(3)).unwrap_err(),
            CompileError::TBlockNeedsFreeNeighbor { pos: p } if p == pos
        ));
    }

    #[test]
    fn t_boundary_basis_inherits_and_flips_across_hadamard_edge() {
        let plain = t_graph(IVec3::ZERO, &[]);
        assert_eq!(
            block_signatures(
                &plain,
                &join_component_layer_schedules(&plain),
                CompileConfig::new(3)
            )
            .expect("valid graph")[&IVec3::ZERO]
                .boundary_basis,
            Some(Basis::X) // ZXZ cube's y-face basis
        );

        let mut hadamard = BlockGraph::new();
        hadamard.add_block(Block::new(IVec3::ZERO, BlockKind::T));
        hadamard.add_block(Block::new(
            IVec3::Z,
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        ));
        hadamard.add_pipe(Pipe::new(IVec3::ZERO, Direction::ZPLUS).with_hadamard());
        assert_eq!(
            block_signatures(
                &hadamard,
                &join_component_layer_schedules(&hadamard),
                CompileConfig::new(3)
            )
            .expect("valid graph")[&IVec3::ZERO]
                .boundary_basis,
            Some(Basis::Z)
        );
    }
}
