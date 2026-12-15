//! Compile local realizations on a common component schedule.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use bloq_graph::{
    Block, BlockGraph, BlockKind, Direction, GuardedProjection, GuardedTopology, PatchRotationKind,
};
use bloq_ir::Bloq;
use bloq_utils::boolean::{
    BooleanDecisionDiagram, BooleanOp, DECISION_FALSE as ZERO, DECISION_TRUE as ONE, DecisionId,
};
use glam::IVec3;
use petgraph::unionfind::UnionFind;

use crate::block::{LoweringTemplateId, LoweringTemplatePool};
use crate::compile::{CompileContext, CompiledTemplateMap};
use crate::lower::{LinkedPlanInput, LowerPlan, PlacedPlan, SpatialPipeRef};
use crate::port::PortExpansionMap;
use crate::signature::{
    BlockSignatureMap, LayerSchedule, LayerScheduleMap, PlanarFrames, YBoundaryMode,
};
use crate::{BlockLayout, CompileError, check_resource};

#[path = "anchors.rs"]
mod anchors;
pub(super) use anchors::GuardedDynamicAnchors;

/// Port-expanded geometry shared by scheduling, template selection, and local
/// physical gateways. It has no selector or readout semantics.
pub(super) struct PhysicalGeometry {
    pub graph: Arc<BlockGraph>,
    pub ports: PortExpansionMap,
    /// Complete sites eligible for emission. Remaining blocks are lookup halo.
    positions: Vec<IVec3>,
}

fn geometry(
    cache: &mut crate::FxMap<(usize, IVec3), Arc<PhysicalGeometry>>,
    source: &Arc<BlockGraph>,
    center: IVec3,
    reference_source: &Arc<BlockGraph>,
    reference: &PhysicalGeometry,
) -> Result<Arc<PhysicalGeometry>, CompileError> {
    // Local source views stay alive in GuardedTopology for this preparation.
    let entry = cache.entry((Arc::as_ptr(source) as usize, center));
    let geometry = match entry {
        std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
        std::collections::hash_map::Entry::Vacant(entry) => {
            let mut positions = source
                .neighbors(center)
                .into_iter()
                .map(Block::pos)
                .collect::<Vec<_>>();
            positions.push(center);
            positions.sort_unstable_by_key(glam::IVec3::to_array);
            positions.dedup();
            let (graph, ports) = if Arc::ptr_eq(source, reference_source) {
                // The source Arc can serve many local cases, including Ports.
                // Expand it once globally, never clone it for each local Port.
                let ports = positions
                    .iter()
                    .filter_map(|position| {
                        reference.ports.get(position).map(|port| (*position, *port))
                    })
                    .collect();
                (Arc::clone(&reference.graph), ports)
            } else {
                let (graph, ports) =
                    crate::port::expand_port_context(source, &positions, &reference.ports)?;
                let graph = match graph {
                    std::borrow::Cow::Borrowed(_) => Arc::clone(source),
                    std::borrow::Cow::Owned(graph) => Arc::new(graph),
                };
                (graph, ports)
            };
            entry.insert(Arc::new(PhysicalGeometry {
                graph,
                ports,
                positions,
            }))
        }
    };
    Ok(Arc::clone(geometry))
}

type GeometryVariant = (Vec<IVec3>, DecisionId, Arc<PhysicalGeometry>);

pub(super) struct ScheduledGeometry {
    geometry: Arc<PhysicalGeometry>,
    schedules: LayerScheduleMap,
    capped_hosts: Arc<crate::FxSet<IVec3>>,
    incoming_cuts: crate::FxMap<IVec3, bool>,
}

impl ScheduledGeometry {
    fn signatures(
        &self,
        distance: u32,
        t_sides: &crate::FxMap<IVec3, Direction>,
    ) -> Result<BlockSignatureMap, CompileError> {
        let PhysicalGeometry {
            graph,
            ports,
            positions,
        } = self.geometry.as_ref();
        let mut signatures = BlockSignatureMap::default();
        for &position in positions {
            let mut signature = crate::compile::linked_block_signature(
                graph,
                ports,
                graph.get_block(position).expect("complete site exists"),
                distance,
                self.schedules[&position],
                t_sides.get(&position).copied(),
            )?;
            // A preparation can start before a later selector resolves. Use
            // the longer clock in both arms if either can cap its host.
            if signature.kind == BlockKind::Y
                && signature.connectivity.has_pipe(Direction::ZPLUS)
                && self
                    .capped_hosts
                    .contains(&bloq_graph::checked_add_position(position, IVec3::Z)?)
            {
                signature.y_boundary = Some(YBoundaryMode::CappedPreparation);
            }
            signatures.insert(position, signature);
        }
        Ok(signatures)
    }
}

/// Completed physical planning: local registrations refer to realizations on
/// one common schedule. Temporary expansion and assignment indices end here.
pub(super) struct ScheduledFamily {
    pub cases: Vec<ScheduledGeometry>,
    pub sites: Vec<(IVec3, DecisionId, usize)>,
    pub t_sides: crate::FxMap<IVec3, Direction>,
    pub reference: Arc<PhysicalGeometry>,
    pub anchors: GuardedDynamicAnchors,
}

fn reference_geometry(
    topology: &mut GuardedTopology,
    distance: u32,
) -> Result<(Arc<BlockGraph>, Arc<PhysicalGeometry>), CompileError> {
    let source = topology.project(ONE)?;
    let (graph, mut ports) = crate::port::expand_port_topology(&source, distance)?;
    crate::port::allocate_private_port_qubits(&topology.source, distance, &mut ports)?;
    let graph = match graph {
        std::borrow::Cow::Borrowed(_) => Arc::clone(&source),
        std::borrow::Cow::Owned(graph) => Arc::new(graph),
    };
    let mut positions = graph.positions().collect::<Vec<_>>();
    positions.sort_unstable_by_key(glam::IVec3::to_array);
    Ok((
        source,
        Arc::new(PhysicalGeometry {
            graph,
            ports,
            positions,
        }),
    ))
}

impl ScheduledFamily {
    pub(super) fn new(
        topology: &mut GuardedTopology,
        config: crate::CompileConfig,
    ) -> Result<Self, CompileError> {
        let distance = config.code_distance();
        let limits = config.certification_limits();
        let anchors = GuardedDynamicAnchors::new(topology, limits)?;
        let (source, reference) = reference_geometry(topology, distance)?;
        let mut expanded = crate::FxMap::default();
        let envelope = ScheduleEnvelope::new(
            topology,
            limits.max_witness_nodes,
            &mut expanded,
            &source,
            &reference,
            config.prepare_t_with_mpps(),
        )?;
        let variables = topology
            .witness(ONE)?
            .expect("source has a reachable reference");
        let (schedules, incoming_cuts) = envelope.select(&reference, |root| {
            topology.diagram.evaluate(root, |index| {
                variables.get(&index).copied().unwrap_or(false)
            })
        });
        // Common declarations are emitted once. Only local deviations need a
        // separate bounded context, never another complete source program.
        let mut cases = vec![ScheduledGeometry {
            geometry: Arc::clone(&reference),
            capped_hosts: Arc::clone(&envelope.capped_hosts),
            schedules,
            incoming_cuts,
        }];
        // With no branch, every site uses the reference clock. There is
        // no second geometry to expand, compare or bind at module seams.
        if topology.branches.is_empty() {
            let sites = reference
                .positions
                .iter()
                .map(|&pos| (pos, ONE, 0))
                .collect();
            return Ok(Self {
                cases,
                sites,
                t_sides: envelope.t_sides,
                reference,
                anchors,
            });
        }
        let mut sites = Vec::new();
        let variants =
            envelope.collect_coupled_variants(topology, &mut expanded, &source, &reference)?;
        for (positions, guard, geometry) in variants {
            let roots = envelope.selectors(&geometry);
            for (values, guard) in topology.cases(&roots, guard)? {
                let values = roots
                    .iter()
                    .copied()
                    .zip(values)
                    .collect::<crate::FxMap<_, _>>();
                let (schedules, incoming_cuts) = envelope.select(&geometry, |root| {
                    if root == ZERO {
                        false
                    } else if root == ONE {
                        true
                    } else {
                        values[&root]
                    }
                });
                let case = if same_local_geometry(&reference, &geometry)
                    && schedules.iter().all(|(position, schedule)| {
                        cases[0].schedules.get(position) == Some(schedule)
                    })
                    && incoming_cuts.iter().all(|(position, incoming)| {
                        cases[0].incoming_cuts.get(position) == Some(incoming)
                    }) {
                    0
                } else {
                    let case = cases.len();
                    cases.push(ScheduledGeometry {
                        geometry: Arc::clone(&geometry),
                        capped_hosts: Arc::clone(&envelope.capped_hosts),
                        schedules,
                        incoming_cuts,
                    });
                    case
                };
                sites.extend(positions.iter().map(|&p| (p, guard, case)));
            }
        }
        sites.sort_by_key(|(p, _, _)| p.to_array());
        Ok(Self {
            cases,
            sites,
            t_sides: envelope.t_sides,
            reference,
            anchors,
        })
    }
}

/// Coalesce before taking a joint decision product. A site's guard can
/// mention changes to a neighboring layer even when its own incidence is
/// fixed. Mirror `coupled_geometry`: owners also supply the full incidence of
/// neighbors outside the context. Within it, each neighbor supplies its own.
/// Clock and incoming-cut predicates are still selected separately.
fn component_arms(
    topology: &mut GuardedTopology,
    context: &BTreeSet<[i32; 3]>,
    owners: &[IVec3],
) -> Result<BTreeMap<[i32; 3], Vec<GuardedProjection>>, CompileError> {
    let mut alternatives = BTreeMap::new();
    for &pos in context {
        let arms = &topology.sites[&pos];
        if arms.len() < 2 {
            continue;
        }
        let center = IVec3::from_array(pos);
        let owner = owners.contains(&center);
        let mut indices = crate::FxMap::default();
        let mut merged = Vec::<GuardedProjection>::new();
        for arm in arms {
            let graph = &arm.graph;
            let mut blocks = vec![graph.get_block(center).expect("selected center")];
            if owner {
                blocks.extend(
                    graph
                        .neighbors(center)
                        .into_iter()
                        .filter(|b| !context.contains(&b.pos().to_array())),
                );
                blocks.sort_unstable_by_key(|b| b.pos().to_array());
            }
            let mut pipes = blocks
                .iter()
                .flat_map(|b| graph.pipes_at(b.pos()))
                .map(|pipe| {
                    let ends = [pipe.src(), pipe.dst()]
                        .map(|q| graph.get_endpoint_block(q).expect("incident endpoint"));
                    (pipe, ends)
                })
                .collect::<Vec<_>>();
            pipes.sort_unstable_by_key(|(p, _)| (p.src().to_array(), p.dst().to_array()));
            let i = *indices.entry((blocks, pipes)).or_insert(merged.len());
            if i == merged.len() {
                merged.push(arm.clone());
            } else {
                merged[i].guard =
                    topology
                        .diagram
                        .apply(BooleanOp::Or, merged[i].guard, arm.guard)?;
            }
        }
        alternatives.insert(pos, merged);
    }
    Ok(alternatives)
}

/// Join the complete incidence of each selected site and its immediate neighbors.
fn coupled_geometry(
    owners: &[IVec3],
    selected: BTreeMap<[i32; 3], &Arc<BlockGraph>>,
    source: &Arc<BlockGraph>,
    reference: &PhysicalGeometry,
) -> Result<Arc<PhysicalGeometry>, CompileError> {
    let mut complete = BTreeMap::new();
    for &center in owners {
        let local = selected[&center.to_array()];
        for p in local.neighbors(center).into_iter().map(Block::pos) {
            complete.entry(p.to_array()).or_insert(local);
        }
    }
    complete.extend(selected);
    let positions = complete
        .keys()
        .copied()
        .map(IVec3::from_array)
        .collect::<Vec<_>>();
    if complete.values().all(|local| Arc::ptr_eq(local, source)) {
        let ports = positions
            .iter()
            .filter_map(|p| reference.ports.get(p).map(|v| (*p, *v)))
            .collect();
        return Ok(Arc::new(PhysicalGeometry {
            graph: Arc::clone(&reference.graph),
            positions,
            ports,
        }));
    }
    let mut blocks = BTreeMap::new();
    let mut pipes = BTreeMap::new();
    for (&pos, local) in &complete {
        for pipe in local.pipes_at(IVec3::from_array(pos)) {
            let (a, b) = (pipe.src().to_array(), pipe.dst().to_array());
            pipes.insert((a.min(b), a.max(b)), pipe);
            for q in [pipe.src(), pipe.dst()] {
                let block = local.get_endpoint_block(q).expect("incident endpoint");
                blocks.entry(block.pos().to_array()).or_insert(block);
            }
        }
    }
    for (pos, local) in complete {
        blocks.insert(
            pos,
            local
                .get_block(IVec3::from_array(pos))
                .expect("selected block"),
        );
    }
    let mut graph = BlockGraph::new();
    for block in blocks.into_values() {
        graph.try_add_block(block.clone())?;
    }
    for pipe in pipes.into_values() {
        graph.try_add_pipe(pipe.clone())?;
    }
    let (expanded, ports) = crate::port::expand_port_context(&graph, &positions, &reference.ports)?;
    let graph = match expanded {
        std::borrow::Cow::Borrowed(_) => graph,
        std::borrow::Cow::Owned(expanded) => expanded,
    };
    Ok(Arc::new(PhysicalGeometry {
        graph: Arc::new(graph),
        ports,
        positions,
    }))
}

fn same_local_geometry(reference: &PhysicalGeometry, local: &PhysicalGeometry) -> bool {
    local.positions.iter().all(|&position| {
        local.graph.get_block(position) == reference.graph.get_block(position)
            && local.ports.get(&position) == reference.ports.get(&position)
            && local.graph.pipes_at(position).count() == reference.graph.pipes_at(position).count()
            && local
                .graph
                .pipes_at(position)
                .all(|pipe| reference.graph.get_pipe(pipe.src(), pipe.dst()) == Some(pipe))
    })
}

pub(super) struct PhysicalProjection {
    pub geometry: Arc<PhysicalGeometry>,
    pub compiled: CompiledTemplateMap,
    pub port_templates: CompiledTemplateMap,
    pub pipe_templates: crate::FxMap<bloq_ir::TemporalPipeRef, LoweringTemplateId>,
    pub wall_templates: crate::FxMap<SpatialPipeRef, LoweringTemplateId>,
    pub pool: LoweringTemplatePool,
    pub placements: crate::lower::PhysicalPlacements,
}

impl PhysicalProjection {
    pub(super) fn new(
        context: &CompileContext,
        scheduled: &ScheduledGeometry,
        t_sides: &crate::FxMap<IVec3, Direction>,
        definitions: &[Arc<crate::compile::PreparedDefinitionObject>],
        sites: &std::collections::HashMap<IVec3, bloq_graph::MaterializedModuleSite>,
    ) -> Result<(Self, Bloq), CompileError> {
        let PhysicalGeometry {
            graph,
            ports,
            positions,
        } = scheduled.geometry.as_ref();
        let graph = graph.as_ref();
        let signatures = scheduled.signatures(context.config.code_distance(), t_sides)?;
        let compiled = if definitions.is_empty() {
            let blocks = positions
                .iter()
                .map(|&position| {
                    graph
                        .get_block(position)
                        .expect("physical geometry positions belong to the graph")
                })
                .collect::<Vec<_>>();
            context.compile_blocks(graph, &blocks, &signatures)?
        } else {
            let relocations = crate::compile::relocate_definition_sites(
                definitions,
                positions.iter().copied(),
                sites,
            );
            crate::compile::select_module_link_templates_with_schedule(
                context,
                graph,
                ports,
                definitions,
                &relocations,
                &signatures,
            )?
        };
        let input = LinkedPlanInput::from_module_graph(graph, ports, positions.iter().copied());
        let templates = context.prepare_templates(graph, ports, &input, &signatures, compiled)?;
        let mut plan = LowerPlan::from_linked_input(&input);
        plan.set_incoming_cuts(&scheduled.incoming_cuts);
        let pipe_templates = plan
            .node_by_temporal_pipe()
            .iter()
            .map(|(&pipe, &node)| {
                (
                    pipe,
                    templates.temporal_templates
                        [&plan.graph()[node].template.expect("temporal pipe template")],
                )
            })
            .collect();
        let physical = PlacedPlan::new(templates.physical_input(
            graph,
            ports,
            &plan,
            BlockLayout::new(context.config.code_distance()),
        ))?
        .emit(0)?;
        let mut bloq = physical.bloq;
        let placements = physical.placements;
        let padding = context.cache.padding.prepare(
            plan.graph().edge_count() != 0,
            context.config.code_distance(),
        )?;
        crate::padding::record_edge_padding(
            &padding,
            &mut bloq,
            graph,
            context.config.code_distance(),
        )?;
        Ok((
            Self {
                geometry: Arc::clone(&scheduled.geometry),
                compiled: templates.compiled,
                port_templates: templates.port_templates,
                pipe_templates,
                wall_templates: templates.wall_templates,
                pool: templates.pool,
                placements,
            },
            bloq,
        ))
    }
}

#[derive(Clone, Copy)]
struct ScheduleChoice {
    schedule: LayerSchedule,
    wall: DecisionId,
    incoming: DecisionId,
}

struct CoupledGroup {
    positions: Vec<IVec3>,
    capped: bool,
}

/// All realizations of a potential spatial component use a common depth.
/// Tall cubes propagate the guarded presence of incoming temporal cuts.
struct ScheduleEnvelope {
    choices: crate::FxMap<IVec3, ScheduleChoice>,
    coupled_groups: Vec<CoupledGroup>,
    capped_hosts: Arc<crate::FxSet<IVec3>>,
    pub t_sides: crate::FxMap<IVec3, Direction>,
}

struct ScheduleIncidence {
    positions: Vec<IVec3>,
    indices: crate::FxMap<IVec3, usize>,
    groups: UnionFind<usize>,
    wall_checks: UnionFind<usize>,
    wall: Vec<DecisionId>,
    edges: BTreeMap<(usize, usize), DecisionId>,
    schedules: Vec<LayerSchedule>,
    incoming: Vec<DecisionId>,
    tall: Vec<bool>,
    planar_sites: BTreeSet<(usize, PatchRotationKind)>,
    capped: Vec<bool>,
}

impl ScheduleIncidence {
    fn new(positions: Vec<IVec3>) -> Self {
        let indices = positions
            .iter()
            .enumerate()
            .map(|(index, &position)| (position, index))
            .collect();
        let count = positions.len();
        Self {
            positions,
            indices,
            groups: UnionFind::new(count),
            wall_checks: UnionFind::new(count),
            wall: vec![ZERO; count],
            edges: BTreeMap::new(),
            schedules: vec![LayerSchedule::Compact; count],
            incoming: vec![ZERO; count],
            tall: vec![false; count],
            planar_sites: BTreeSet::new(),
            capped: vec![false; count],
        }
    }

    fn add_variant(
        &mut self,
        diagram: &mut BooleanDecisionDiagram,
        position: IVec3,
        guard: DecisionId,
        geometry: &PhysicalGeometry,
    ) -> Result<(), CompileError> {
        let index = self.indices[&position];
        let graph = &geometry.graph;
        let block = graph
            .get_block(position)
            .expect("local block exists after Port expansion");
        if guard != ZERO
            && let BlockKind::PatchRotation(kind) = block.kind()
            && kind.is_planar()
        {
            self.planar_sites.insert((index, kind));
        }
        self.tall[index] |= block.kind().is_cube() && block.height_cells() > 1;
        if geometry
            .ports
            .get(&position)
            .is_some_and(|port| port.is_spatial() && port.has_future_pipe())
            || graph.pipes_at(position).any(|pipe| {
                !pipe.dir().is_spatial()
                    && [pipe.src(), pipe.dst()].into_iter().any(|endpoint| {
                        graph
                            .get_endpoint_block(endpoint)
                            .is_some_and(|other| other.pos().z < position.z)
                    })
            })
        {
            self.incoming[index] = diagram.apply(BooleanOp::Or, self.incoming[index], guard)?;
        }
        if guard != ZERO && crate::signature::needs_padded_schedule(block.kind()) {
            self.schedules[index] = self.schedules[index].max(LayerSchedule::Padded);
        }
        for pipe in graph
            .pipes_at(position)
            .filter(|pipe| pipe.dir().is_spatial())
        {
            let source = graph
                .get_endpoint_block(pipe.src())
                .expect("graph pipe source endpoint exists")
                .pos();
            let target = graph
                .get_endpoint_block(pipe.dst())
                .expect("graph pipe target endpoint exists")
                .pos();
            let source = self.indices[&source];
            let target = self.indices[&target];
            self.groups.union(source, target);
            if guard != ZERO && block.kind() == BlockKind::Y {
                let host = if source == index { target } else { source };
                self.capped[host] = true;
                // The other arm may already require the wall clock here.
                self.schedules[index] = self.schedules[index].max(LayerSchedule::Padded);
            }
            let edge = self
                .edges
                .entry((source.min(target), source.max(target)))
                .or_insert(ZERO);
            *edge = diagram.apply(BooleanOp::Or, *edge, guard)?;
            if guard != ZERO && pipe.is_hadamard() {
                self.schedules[index] = LayerSchedule::WALL;
                self.wall_checks.union(source, target);
                self.wall[index] = diagram.apply(BooleanOp::Or, self.wall[index], guard)?;
            }
        }
        Ok(())
    }
}

impl ScheduleEnvelope {
    pub(super) fn new(
        topology: &mut GuardedTopology,
        limit: usize,
        expanded: &mut crate::FxMap<(usize, IVec3), Arc<PhysicalGeometry>>,
        reference_source: &Arc<BlockGraph>,
        reference: &PhysicalGeometry,
        prepare_t_with_mpps: bool,
    ) -> Result<Self, CompileError> {
        let positions = topology
            .sites
            .keys()
            .copied()
            .map(IVec3::from_array)
            .collect::<Vec<_>>();
        let mut incidence = ScheduleIncidence::new(positions);
        for (&position, variants) in &topology.sites {
            let position = IVec3::from_array(position);
            for variant in variants {
                let geometry = geometry(
                    expanded,
                    &variant.graph,
                    position,
                    reference_source,
                    reference,
                )?;
                incidence.add_variant(&mut topology.diagram, position, variant.guard, &geometry)?;
            }
        }
        Self::from_incidence(topology, incidence, limit, prepare_t_with_mpps)
    }

    fn from_incidence(
        topology: &mut GuardedTopology,
        incidence: ScheduleIncidence,
        limit: usize,
        prepare_t_with_mpps: bool,
    ) -> Result<Self, CompileError> {
        let ScheduleIncidence {
            positions,
            indices: _,
            groups,
            wall_checks,
            mut wall,
            edges,
            schedules,
            mut incoming,
            tall,
            planar_sites,
            capped,
        } = incidence;
        // A guarded spatial join can bring a different diagonal into the same
        // component. All realizations must use a frame compatible with both.
        let mut planar_frames = crate::FxMap::<usize, PlanarFrames>::default();
        for (site, kind) in planar_sites {
            planar_frames
                .entry(groups.find(site))
                .or_default()
                .include(kind);
        }
        let mut required = vec![LayerSchedule::Compact; positions.len()];
        let mut capped_components = vec![false; positions.len()];
        let mut tall_components = vec![false; positions.len()];
        for (index, schedule) in schedules.into_iter().enumerate() {
            let group = groups.find(index);
            tall_components[group] |= tall[index];
            capped_components[group] |= capped[index];
            required[group] = required[group].max(schedule);
            // A rotation fixes the sweep even for a local projection
            // that cannot see it or an arm that removes the last wall.
            if wall[index] != ZERO && planar_frames.contains_key(&group) {
                wall[index] = ZERO;
            }
        }
        for (group, frames) in planar_frames {
            required[group] = frames.apply(required[group]);
        }
        let mut neighbors = vec![Vec::new(); positions.len()];
        for ((source, target), guard) in edges {
            neighbors[source].push((target, guard));
            neighbors[target].push((source, guard));
        }
        let mut pending = (0..positions.len())
            .filter(|&index| tall_components[groups.find(index)] || wall[index] != ZERO)
            .collect::<VecDeque<_>>();
        let mut queued = vec![false; positions.len()];
        for &index in &pending {
            queued[index] = true;
        }
        while let Some(source) = pending.pop_front() {
            queued[source] = false;
            for &(target, edge) in &neighbors[source] {
                // Only propagate predicates. A remote wall changes the common
                // clock, but its exact incidence is local to its endpoints.
                let mut changed = false;
                for values in [&mut wall, &mut incoming] {
                    if values[source] == ZERO || values[target] == ONE {
                        continue;
                    }
                    let contribution =
                        topology
                            .diagram
                            .apply(BooleanOp::And, edge, values[source])?;
                    let next =
                        topology
                            .diagram
                            .apply(BooleanOp::Or, values[target], contribution)?;
                    changed |= next != values[target];
                    values[target] = next;
                }
                if changed && !std::mem::replace(&mut queued[target], true) {
                    pending.push_back(target);
                }
            }
            check_resource(
                "component schedule Boolean nodes",
                topology.diagram.nodes().len(),
                limit,
            )?;
        }
        let mut choices = crate::FxMap::default();
        let mut coupled_groups = BTreeMap::new();
        let mut capped_hosts = crate::FxSet::default();
        for (index, &position) in positions.iter().enumerate() {
            let group = groups.find(index);
            let schedule = required[group];
            if capped[index] {
                capped_hosts.insert(position);
            }
            // A cap can change the clock at the far end of a chain. Collect
            // the selected incidence of this component alone. Static walls
            // still couple only across their Hadamard edges.
            if capped_components[group] || matches!(schedule, LayerSchedule::Wall(_)) {
                let key = if capped_components[group] {
                    group
                } else {
                    wall_checks.find(index)
                };
                coupled_groups
                    .entry((capped_components[group], key))
                    .or_insert_with(|| CoupledGroup {
                        positions: Vec::new(),
                        capped: capped_components[group],
                    })
                    .positions
                    .push(position);
            }
            choices.insert(
                position,
                ScheduleChoice {
                    schedule,
                    wall: wall[index],
                    incoming: incoming[index],
                },
            );
        }
        // Cultivation reserves one spill cell valid in both source arms.
        let t_sides = crate::signature::t_surgery_sides(&topology.source, prepare_t_with_mpps)?;
        Ok(Self {
            choices,
            t_sides,
            coupled_groups: coupled_groups.into_values().collect(),
            capped_hosts: Arc::new(capped_hosts),
        })
    }

    /// A static wall registers its checks together. For a moving rim, split
    /// owners by the groups they actually touch. Otherwise one wide component
    /// would multiply choices from independent layers along its temporal faces.
    fn neighborhoods(&self, topology: &GuardedTopology) -> Vec<(BTreeSet<usize>, Vec<IVec3>)> {
        let coupled_group: crate::FxMap<_, _> = self
            .coupled_groups
            .iter()
            .enumerate()
            .flat_map(|(i, group)| group.positions.iter().map(move |&p| (p, i)))
            .collect();
        let adjacent = |p: IVec3| {
            let mut groups = BTreeSet::new();
            if let Some(&group) = coupled_group.get(&p) {
                groups.insert(group);
            }
            for arm in &topology.sites[&p.to_array()] {
                for neighbor in arm.graph.neighbors(p) {
                    if let Some(&group) = coupled_group.get(&neighbor.pos()) {
                        groups.insert(group);
                    }
                }
            }
            groups
        };
        let mut result = Vec::new();
        for group in &self.coupled_groups {
            let mut walls = BTreeSet::new();
            let mut fixed = Vec::new();
            let mut moving = BTreeMap::<_, Vec<IVec3>>::new();
            for &p in &group.positions {
                let groups = adjacent(p);
                if groups.iter().any(|&i| self.coupled_groups[i].capped) {
                    moving.entry(groups).or_default().push(p);
                } else {
                    walls.extend(groups);
                    fixed.push(p);
                }
            }
            if !fixed.is_empty() {
                result.push((walls, fixed));
            }
            result.extend(moving);
        }
        // Register independent sites last, in stable source order.
        for &position in topology.sites.keys() {
            let p = IVec3::from_array(position);
            if !coupled_group.contains_key(&p) {
                result.push((adjacent(p), vec![p]));
            }
        }
        result
    }

    /// Specialize coupled checks and their immediate neighbors.
    /// Ordinary pipes share a clock, without sharing every structural choice.
    fn collect_coupled_variants(
        &self,
        topology: &mut GuardedTopology,
        expanded: &mut crate::FxMap<(usize, IVec3), Arc<PhysicalGeometry>>,
        source: &Arc<BlockGraph>,
        reference: &PhysicalGeometry,
    ) -> Result<Vec<GeometryVariant>, CompileError> {
        let mut variants = Vec::new();
        for (groups, owners) in self.neighborhoods(topology) {
            if groups.is_empty() {
                let p = owners[0];
                for arm in &topology.sites[&p.to_array()] {
                    let local = geometry(expanded, &arm.graph, p, source, reference)?;
                    variants.push((vec![p], arm.guard, local));
                }
                continue;
            }
            let context: BTreeSet<_> = owners
                .iter()
                .chain(
                    groups
                        .iter()
                        .flat_map(|&i| &self.coupled_groups[i].positions),
                )
                .map(IVec3::to_array)
                .collect();
            let alternatives = if groups.iter().any(|&i| self.coupled_groups[i].capped) {
                component_arms(topology, &context, &owners)?
            } else {
                BTreeMap::new()
            };
            let roots = context
                .iter()
                .flat_map(|p| {
                    alternatives
                        .get(p)
                        .unwrap_or(&topology.sites[p])
                        .iter()
                        .map(|v| v.guard)
                })
                .filter(|&r| r != ONE)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>();
            for (values, guard) in topology.cases(&roots, ONE)? {
                let selected: BTreeMap<_, _> = context
                    .iter()
                    .filter_map(|p| {
                        alternatives
                            .get(p)
                            .unwrap_or(&topology.sites[p])
                            .iter()
                            .find(|v| {
                                v.guard == ONE
                                    || values
                                        [roots.binary_search(&v.guard).expect("component guard")]
                            })
                            .map(|v| (*p, &v.graph))
                    })
                    .collect();
                let active: Vec<_> = owners
                    .iter()
                    .copied()
                    .filter(|p| selected.contains_key(&p.to_array()))
                    .collect();
                if !active.is_empty() {
                    let geometry = coupled_geometry(&active, selected, source, reference)?;
                    variants.push((active, guard, geometry));
                }
            }
        }
        Ok(variants)
    }

    fn selectors(&self, geometry: &PhysicalGeometry) -> Vec<DecisionId> {
        geometry
            .positions
            .iter()
            .flat_map(|position| {
                let choice = self.choices[position];
                let block = geometry
                    .graph
                    .get_block(*position)
                    .expect("physical geometry positions belong to the graph");
                let tall = block.kind().is_cube() && block.height_cells() > 1;
                [choice.wall, if tall { choice.incoming } else { ZERO }]
            })
            .filter(|&root| root != ZERO && root != ONE)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    fn select(
        &self,
        geometry: &PhysicalGeometry,
        mut value: impl FnMut(DecisionId) -> bool,
    ) -> (LayerScheduleMap, crate::FxMap<IVec3, bool>) {
        let mut schedules = LayerScheduleMap::default();
        let mut incoming = crate::FxMap::default();
        for &position in &geometry.positions {
            let choice = self.choices[&position];
            let schedule = if choice.schedule == LayerSchedule::WALL && !value(choice.wall) {
                LayerSchedule::Padded
            } else {
                choice.schedule
            };
            schedules.insert(position, schedule);
            let block = geometry
                .graph
                .get_block(position)
                .expect("physical geometry positions belong to the graph");
            if block.kind().is_cube() && block.height_cells() > 1 {
                incoming.insert(position, value(choice.incoming));
            }
        }
        let graph = &geometry.graph;
        if geometry
            .positions
            .iter()
            .any(|&p| crate::signature::is_spatial_y(graph, p))
        {
            for members in graph.cube_layer_components().into_values().flatten() {
                if schedules.contains_key(&members[0]) {
                    crate::signature::assign_spatial_y_schedules(graph, &members, &mut schedules);
                }
            }
        }
        (schedules, incoming)
    }
}

#[cfg(test)]
mod tests {
    use bloq_graph::ModuleCertificationLimits;

    use super::*;

    #[test]
    fn opposite_authored_directions_share_one_physical_pipe() {
        use bloq_graph::{CubeKind, Direction, Pipe};
        let local = |pos, dir| {
            let mut graph = BlockGraph::new();
            for p in [IVec3::ZERO, IVec3::X] {
                graph.add_block(Block::new(p, BlockKind::Cube(CubeKind::ZXZ)));
            }
            graph.add_pipe(Pipe::new(pos, dir));
            Arc::new(graph)
        };
        let a = local(IVec3::ZERO, Direction::XPLUS);
        let b = local(IVec3::X, Direction::XMINUS);
        let reference = PhysicalGeometry {
            graph: a.clone(),
            ports: Default::default(),
            positions: vec![IVec3::ZERO, IVec3::X],
        };
        let selected = BTreeMap::from([(IVec3::ZERO.to_array(), &a), (IVec3::X.to_array(), &b)]);
        let joined = coupled_geometry(&reference.positions, selected, &a, &reference).unwrap();
        assert_eq!(joined.graph.pipes().count(), 1);
    }

    #[test]
    fn independent_branches_keep_only_one_full_physical_context() {
        let graph = bloq_test::benchmark::structural_branch_workload(40);
        let mut topology =
            GuardedTopology::new(&graph, bloq_graph::ModuleCertificationLimits::DEFAULT).unwrap();
        let family = ScheduledFamily::new(&mut topology, crate::CompileConfig::new(3)).unwrap();
        assert!(family.cases.len() > 1);
        assert!(family.reference.positions.len() > 40);
        assert!(Arc::ptr_eq(&family.cases[0].geometry, &family.reference));
        for case in &family.cases[1..] {
            assert!(case.geometry.positions.len() <= 7);
            assert!(case.geometry.graph.block_count() <= 31);
        }
    }

    #[test]
    fn guarded_rotation_shares_its_schedule_with_the_alternative_arm() {
        let turn = |dy, tail| {
            format!("5: rotate X [0,0,0] -> [1,{dy},0]\n6: {tail} [2,{dy},0]\n1 -> 5\n5 -> 6")
        };
        let frame = glam::ivec2(1, -1);
        for (alternative, expected) in [
            (turn(-1, "ZXZ"), LayerSchedule::planar_hooks(frame, false)),
            (turn(-1, "XXZ"), LayerSchedule::planar_hooks(frame, true)),
            (turn(1, "ZXZ"), LayerSchedule::Planar),
            (
                "5: ZXZ [0,0,0]\n1 -H> 5".into(),
                LayerSchedule::Wall(PlanarFrames::One(frame.to_array())),
            ),
        ] {
            let graph = BlockGraph::from_text(&format!(
                "BLOG 1.0
module main {{
  0: XZX [-2,0,0]
  1: XZX [-1,0,0]
  2: ZXZ [5,0,0]
  0 -> 1
  branch b {{
    false {{
      3: rotate X [0,0,0] -> [1,-1,0]
      4: ZXZ [2,-1,0]
      1 -> 3
      3 -> 4
    }}
    true {{
      {alternative}
    }}
  }}
  m = measure 2
  resolve b if m
}}"
            ))
            .unwrap()
            .flatten()
            .unwrap();
            let mut topology =
                GuardedTopology::new(&graph, ModuleCertificationLimits::DEFAULT).unwrap();
            let family = ScheduledFamily::new(&mut topology, crate::CompileConfig::new(3)).unwrap();
            for case in family.cases {
                for (pos, schedule) in case.schedules {
                    if pos == IVec3::new(5, 0, 0) {
                        assert_eq!(schedule, LayerSchedule::Compact);
                    } else {
                        assert_eq!(schedule, expected, "site {pos}, arm {alternative}");
                    }
                }
            }
        }
    }

    #[test]
    fn shared_reference_contexts_reuse_the_expanded_spatial_port_graph() {
        let graph = bloq_graph::GalleryItem::CCZGateTeleport
            .build()
            .flatten()
            .expect("gallery graph expands");
        let mut topology =
            GuardedTopology::new(&graph, ModuleCertificationLimits::DEFAULT).unwrap();
        let source = topology.project(ONE).unwrap();
        let family = ScheduledFamily::new(&mut topology, crate::CompileConfig::new(3)).unwrap();
        assert!(!family.reference.ports.is_empty());
        let mut cache = crate::FxMap::default();
        for &position in family.reference.ports.keys() {
            let local =
                geometry(&mut cache, &source, position, &source, &family.reference).unwrap();
            assert!(Arc::ptr_eq(&local.graph, &family.reference.graph));
            assert!(local.positions.len() <= 7);
            assert!(
                local
                    .ports
                    .keys()
                    .all(|position| local.positions.contains(position))
            );
            assert_eq!(local.ports[&position], family.reference.ports[&position]);
            let repeated =
                geometry(&mut cache, &source, position, &source, &family.reference).unwrap();
            assert!(Arc::ptr_eq(&local, &repeated));
        }
    }
}
