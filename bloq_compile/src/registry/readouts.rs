//! One guarded readout DAG shared by selectors, feedback, and terminal frames.

#[path = "readouts/bindings.rs"]
mod bindings;
#[path = "readouts/emission.rs"]
mod emission;

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::num::NonZeroUsize;
use std::sync::Arc;

use bloq_graph::{
    Action, Expr, GuardedReadoutPlan, GuardedSurfaceKind, PauliBasis, StabilizerRowKind,
};
use bloq_ir::lowering::{InstanceBoundaryOperator, InstanceMeasurement, TemplateInstanceId};
use bloq_ir::{
    BloqEdge, BloqNode, BloqNodeId, ClassicalExpr, ClassicalNode, NodeProvenance, ValueRole,
};
use bloq_utils::boolean::{BooleanOp, DECISION_FALSE as ZERO, DECISION_TRUE as ONE, DecisionId};
use glam::IVec3;
use smallvec::SmallVec;

use super::assembly::{Assembly, BooleanProgram, Profile};
use super::physical::{GuardedDynamicAnchors, PhysicalProjection};
use crate::block::LoweringTemplateId;
use crate::lower::{ChunkSiteSource, FrameExprBuilder};
use crate::{CompileError, FxMap as HashMap, check_resource};
use bindings::{BindingRow, GatewayBindings};
use emission::{Input, ReadoutEmission};

// Emitted predicates keep their decision roots live in BooleanProgram::values.
// Their IR identities survive collection; None denotes an unconditional value.
type MeasurementCache = HashMap<(ParityPacket, Option<BloqNodeId>), Input>;
type BoundaryCache = HashMap<(InstanceBoundaryOperator, Option<BloqNodeId>), Input>;
// Most instances contribute a single parity. Keep that common case inline
// and combine overlaps only within the same physical record namespace.
type PendingPackets = HashMap<TemplateInstanceId, SmallVec<[(ParityPacket, DecisionId); 1]>>;

// Bound reclamation headroom separately from the caller's witness quota.
const READOUT_COLLECTION_TARGET: usize = 1_000_000;

fn next_readout_collection(retained: usize, limit: usize) -> usize {
    let floor = (limit.min(READOUT_COLLECTION_TARGET) / 4).max(1);
    let growth = (READOUT_COLLECTION_TARGET / 4).max(retained / 4);
    let headroom = (limit.saturating_sub(retained) / 4).min(growth);
    retained.saturating_add(headroom).max(floor)
}

/// An exact, sorted parity belonging to one instance. Reusing a packet hashes
/// only its fingerprint; equality still compares content after hash collisions.
#[derive(Clone, Debug)]
struct ParityPacket {
    records: Arc<[InstanceMeasurement]>,
    hash: u64,
}

impl ParityPacket {
    fn new(
        records: &[InstanceMeasurement],
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<Self, CompileError> {
        debug_assert!(!records.is_empty());
        debug_assert!(records.windows(2).all(|pair| pair[0] < pair[1]));
        debug_assert!(
            records
                .iter()
                .all(|record| record.instance == records[0].instance)
        );
        diagram.charge(records.len().saturating_mul(2).saturating_add(1))?;
        let mut hasher = rustc_hash::FxHasher::default();
        records.hash(&mut hasher);
        Ok(Self {
            records: Arc::from(records),
            hash: hasher.finish(),
        })
    }

    fn instance(&self) -> TemplateInstanceId {
        self.records[0].instance
    }
}

impl Hash for ParityPacket {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

impl PartialEq for ParityPacket {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash
            && (Arc::ptr_eq(&self.records, &other.records) || self.records == other.records)
    }
}

impl Eq for ParityPacket {}

fn accumulate_packet(
    pending: &mut PendingPackets,
    packet: &ParityPacket,
    guard: DecisionId,
    diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
) -> Result<(), CompileError> {
    diagram.charge(1)?;
    let group = pending.entry(packet.instance()).or_default();
    diagram.charge(group.len())?;
    if let Some((_, previous)) = group.iter_mut().find(|(other, _)| other == packet) {
        *previous = diagram.apply(BooleanOp::Xor, *previous, guard)?;
    } else {
        group.push((packet.clone(), guard));
    }
    Ok(())
}

/// A fragment's exact contribution to a source query. It retains record owners,
/// boundary operators, guards, and exact gateway transport. Each consumer still
/// constructs its own complete decoder equation and corrected-parity folds.
struct FragmentBinding {
    packets: PendingPackets,
    operators: HashMap<InstanceBoundaryOperator, DecisionId>,
    // Query fragments share a transport policy as well as their support.
    sign: DecisionId,
}

impl Default for FragmentBinding {
    fn default() -> Self {
        Self {
            packets: PendingPackets::default(),
            operators: HashMap::default(),
            sign: ZERO,
        }
    }
}

impl FragmentBinding {
    fn guards_mut(&mut self) -> impl Iterator<Item = &mut DecisionId> {
        self.packets
            .values_mut()
            .flatten()
            .map(|(_, guard)| guard)
            .chain(self.operators.values_mut())
            .chain(std::iter::once(&mut self.sign))
    }
}

fn merge_fragment(
    pending: &mut PendingPackets,
    operators: &mut HashMap<InstanceBoundaryOperator, DecisionId>,
    fragment: &FragmentBinding,
    diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
) -> Result<(), CompileError> {
    for (packet, guard) in fragment.packets.values().flatten() {
        accumulate_packet(pending, packet, *guard, diagram)?;
    }
    for (operator, &guard) in &fragment.operators {
        diagram.charge(operator.operator.len())?;
        let previous = operators.entry(operator.clone()).or_insert(ZERO);
        *previous = diagram.apply(BooleanOp::Xor, *previous, guard)?;
    }
    Ok(())
}

/// A fixed source fragment is reusable as a unit only when its measurement
/// records never mix with another packet from the same instance, and when
/// its boundary operators form a contiguous range in the original product.
fn order_independent_fragments(
    fixed: &mut [(usize, Arc<FragmentBinding>)],
    visited: &mut [usize],
    query: usize,
    diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
) -> Result<bool, CompileError> {
    if fixed.len() < 2 {
        return Ok(false);
    }
    diagram.charge(fixed.len().saturating_mul(fixed.len().ilog2() as usize + 2))?;
    for (_, fragment) in fixed.iter() {
        diagram.charge(fragment.packets.len() + fragment.operators.len())?;
        for instance in fragment.packets.keys() {
            if std::mem::replace(&mut visited[instance.0 as usize], query) == query {
                return Ok(false);
            }
        }
    }
    fixed.sort_by_cached_key(|(_, fragment)| fragment.operators.keys().map(|op| op.instance).min());
    let mut last = None;
    for (_, fragment) in fixed {
        if fragment
            .operators
            .keys()
            .any(|op| Some(op.instance) <= last)
        {
            return Ok(false);
        }
        last = fragment.operators.keys().map(|op| op.instance).max();
    }
    Ok(true)
}

/// Escape-gateway lookup for the T blocks among a profile set, keyed by block
/// position: the owning projection, its observable template, and the template
/// instance carrying the escape measurement.
pub(super) type TSourceGateways = HashMap<
    IVec3,
    (
        Arc<PhysicalProjection>,
        LoweringTemplateId,
        TemplateInstanceId,
    ),
>;

/// Resolve every T block in `profiles` to its escape gateway.
///
/// Only T blocks carry an escape gateway, so a non-T profile contributes
/// nothing. Shared with the binding tests so they bind against the same
/// gateways production lowering does rather than a parallel copy.
pub(super) fn t_source_gateways(profiles: &[Profile]) -> TSourceGateways {
    profiles
        .iter()
        .filter_map(|profile| {
            let physical = &profile.projection.physical;
            let block = physical.geometry.graph.get_block(profile.position)?;
            if !block.kind().is_t() {
                return None;
            }
            let template = physical.compiled[&profile.position]
                .template
                .observable_template()
                .expect("T source has an escape gateway");
            Some((
                profile.position,
                (
                    Arc::clone(physical),
                    template,
                    profile.projection.sites[&ChunkSiteSource::Block(profile.position)],
                ),
            ))
        })
        .collect()
}

#[cfg(test)]
thread_local! {
    static FORCE_COLLECTION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static COLLECT_DURING_BATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static KEEP_QUERY_COEFFICIENTS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static COLLECTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static FORCE_UNCACHED_BINDINGS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FORCE_INLINE_RECORDS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FRAGMENT_CACHE_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BINDING_CACHE_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn row_kind(kind: &GuardedSurfaceKind) -> StabilizerRowKind {
    match kind {
        GuardedSurfaceKind::Readout { name, .. } => {
            StabilizerRowKind::Measurement { name: name.clone() }
        }
        GuardedSurfaceKind::LogicalReadout | GuardedSurfaceKind::OutputFrame { .. } => {
            StabilizerRowKind::Logical
        }
    }
}

type FixedFragments = Vec<(usize, Arc<FragmentBinding>)>;

/// Serial binding keeps reusable fragment images across equations and can
/// reclaim Boolean nodes in the middle of an arbitrarily wide equation.
struct StreamingBindings<'a> {
    profiles_at: &'a HashMap<[i32; 3], SmallVec<[usize; 2]>>,
    last_fragment_use: HashMap<usize, usize>,
    gateways: GatewayBindings<'a>,
    fragments: HashMap<usize, Arc<FragmentBinding>>,
    fragment_terms: usize,
    witness_limit: usize,
    next_collection: usize,
}

impl StreamingBindings<'_> {
    fn collect<'a>(
        &mut self,
        plan: &mut GuardedReadoutPlan,
        profiles: &mut [Profile],
        anchors: &mut GuardedDynamicAnchors,
        assembly: &mut Assembly,
        boolean: &mut BooleanProgram,
        pending: impl Iterator<Item = &'a mut DecisionId>,
    ) -> Result<(), CompileError> {
        // Fragment images own live guards. Their stable ids can be rebound.
        self.fragments.clear();
        self.fragment_terms = 0;
        collect_boolean_garbage(plan, profiles, anchors, assembly, boolean, pending)?;
        let retained = plan.topology.diagram.nodes().len();
        check_resource(
            "live physical readout Boolean nodes",
            retained,
            self.witness_limit,
        )?;
        self.next_collection = next_readout_collection(retained, self.witness_limit);
        Ok(())
    }

    fn remember(
        &mut self,
        id: Option<usize>,
        index: usize,
        fragment: &Arc<FragmentBinding>,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<(), CompileError> {
        let terms = fragment
            .packets
            .values()
            .flatten()
            .map(|(packet, _)| packet)
            .fold(1usize, |sum, packet| {
                sum.saturating_add(packet.records.len()).saturating_add(1)
            })
            .saturating_add(fragment.operators.keys().fold(0usize, |sum, operator| {
                sum.saturating_add(operator.operator.len())
                    .saturating_add(1)
            }));
        diagram.charge(terms)?;

        // Shared payloads are optional. Oversized responses bind with
        // the same topology and cumulative resource budget.
        const MAX_FRAGMENT_TERMS: usize = 262_144;
        // A response with no future consumer cannot produce a cache
        // hit. Keep capacity for reusable fragments instead.
        if let Some(id) = id.filter(|id| {
            self.gateways.cache && terms <= MAX_FRAGMENT_TERMS && self.last_fragment_use[id] > index
        }) {
            if terms > MAX_FRAGMENT_TERMS.saturating_sub(self.fragment_terms) {
                diagram.charge(self.fragment_terms)?;
                self.fragments.clear();
                self.fragment_terms = 0;
            }
            if self.fragments.len() == self.fragments.capacity() {
                diagram.charge(self.fragment_terms)?;
            }
            self.fragments.insert(id, Arc::clone(fragment));
            self.fragment_terms += terms;
        }
        Ok(())
    }

    fn bind(
        &mut self,
        index: usize,
        plan: &mut GuardedReadoutPlan,
        profiles: &mut [Profile],
        anchors: &mut GuardedDynamicAnchors,
        assembly: &mut Assembly,
        boolean: &mut BooleanProgram,
    ) -> Result<(FixedFragments, FragmentBinding), CompileError> {
        // Named values and terminal frames compare the same source instrument.
        // Removing H/Y transport here would change that instrument's branch.
        // Only closed logical observables normalize their known offset.
        let normalize_transport = matches!(
            plan.surfaces[index].kind,
            GuardedSurfaceKind::LogicalReadout
        );
        let mut fixed = Vec::new();
        let mut row = FragmentBinding::default();
        let profiles_at = self.profiles_at;
        let row_kind = row_kind(&plan.surfaces[index].kind);
        #[cfg(test)]
        let queries = if self.gateways.cache {
            plan.query_fragments(index)
                .iter()
                .map(|&id| (Some(id), plan.query_fragment(id)))
                .collect::<Vec<_>>()
        } else {
            vec![(
                None,
                (
                    index,
                    plan.support_sites(index).into_iter().collect::<Arc<[_]>>(),
                ),
            )]
        };
        #[cfg(not(test))]
        let queries = plan
            .query_fragments(index)
            .iter()
            .map(|&id| (Some(id), plan.query_fragment(id)))
            .collect::<Vec<_>>();
        for (id, (representative, sites)) in queries {
            let fragment = if let Some(fragment) = id.and_then(|id| self.fragments.get(&id)) {
                #[cfg(test)]
                FRAGMENT_CACHE_HITS.set(FRAGMENT_CACHE_HITS.get() + 1);
                Arc::clone(fragment)
            } else {
                // A last-use adaptive fragment can write directly into its consumer.
                let direct = !plan.topology.variables.is_empty()
                    && id.is_none_or(|id| self.last_fragment_use[&id] == index);
                let mut fragment = if direct {
                    std::mem::take(&mut row)
                } else {
                    FragmentBinding::default()
                };
                for &profile_index in sites
                    .iter()
                    .flat_map(|position| profiles_at.get(position).into_iter().flatten())
                {
                    bloq_graph::CancellationToken::checkpoint()?;
                    let collect = plan.topology.diagram.nodes().len() > self.next_collection;
                    #[cfg(test)]
                    let collect = collect || FORCE_COLLECTION.get();
                    if collect {
                        self.collect(
                            plan,
                            profiles,
                            anchors,
                            assembly,
                            boolean,
                            row.guards_mut().chain(fragment.guards_mut()),
                        )?;
                    }
                    self.gateways.bind(
                        &mut plan.local_queries(),
                        (profile_index, &profiles[profile_index]),
                        anchors,
                        BindingRow {
                            representative,
                            index,
                            kind: &row_kind,
                            normalize_transport,
                        },
                        &mut fragment,
                    )?;
                }
                if direct {
                    row = fragment;
                    continue;
                }
                let fragment = Arc::new(fragment);
                self.remember(id, index, &fragment, &mut plan.topology.diagram)?;
                fragment
            };
            if let Some(id) = id.filter(|_| plan.topology.variables.is_empty()) {
                fixed.push((id, Arc::clone(&fragment)));
            } else {
                merge_fragment(
                    &mut row.packets,
                    &mut row.operators,
                    &fragment,
                    &mut plan.topology.diagram,
                )?;
            }
            if fragment.sign != ZERO {
                row.sign = plan
                    .topology
                    .diagram
                    .apply(BooleanOp::Xor, row.sign, fragment.sign)?;
            }
        }
        Ok((fixed, row))
    }
}

pub(super) fn lower(
    plan: &mut GuardedReadoutPlan,
    profiles: &mut [Profile],
    assembly: &mut Assembly,
    boolean: &mut BooleanProgram,
    jobs: NonZeroUsize,
    context: &crate::CompileContext,
) -> Result<(), CompileError> {
    let distance = context.config.code_distance();
    let witness_limit = context.config.certification_limits().max_witness_nodes;
    check_resource("readout IDs", plan.surfaces.len(), u32::MAX as usize)?;
    let mut profiles_at = HashMap::<_, SmallVec<[usize; 2]>>::default();
    for (index, profile) in profiles.iter().enumerate() {
        profiles_at
            .entry(profile.position.to_array())
            .or_default()
            .push(index);
    }
    // Only an isolated ZX center on a piped physical block can reach
    // LocalSurfaceContext::needs_dynamic_anchor. Avoid solving global
    // connectivity and T lineage for every ordinary connected graph.
    let needs_anchors = plan.isolated_sites().any(|position| {
        profiles_at
            .get(&position.to_array())
            .into_iter()
            .flatten()
            .any(|&index| {
                profiles[index]
                    .projection
                    .physical
                    .compiled
                    .get(&position)
                    .is_some_and(|site| !site.graph_connectivity.is_isolated())
            })
    });
    let (mut anchors, t_sources) = if needs_anchors {
        (
            GuardedDynamicAnchors::new(&mut plan.topology, context.config.certification_limits())?,
            t_source_gateways(profiles),
        )
    } else {
        (GuardedDynamicAnchors::default(), TSourceGateways::default())
    };
    let anchors = &mut anchors;
    let actions = plan.topology.source.actions();
    let named_actions = actions
        .iter()
        .enumerate()
        .filter_map(|(ordinal, action)| match action {
            Action::Measure { name, .. } => Some((name.as_str(), ordinal as u32)),
            _ => None,
        })
        .collect::<HashMap<_, _>>();
    let mut accumulates = MeasurementCache::default();
    let mut emission = ReadoutEmission::default();
    let mut includes = BoundaryCache::default();
    #[cfg(test)]
    let cache_bindings = !FORCE_UNCACHED_BINDINGS.get();
    #[cfg(not(test))]
    let cache_bindings = true;
    let mut readouts = HashMap::default();
    let mut frames = HashMap::default();
    let mut pending_frames = Vec::new();
    // A representative can outlive its own readout when later queries reuse
    // one of its fragments. Keep it until the last such consumer has finished.
    plan.topology
        .diagram
        .charge(plan.surfaces.len().saturating_mul(3))?;
    let mut last_use = (0..plan.surfaces.len()).collect::<Vec<_>>();
    let mut last_fragment_use = HashMap::default();
    for consumer in 0..plan.surfaces.len() {
        plan.topology
            .diagram
            .charge(plan.query_fragments(consumer).len().saturating_mul(3))?;
        for &fragment in plan.query_fragments(consumer) {
            let representative = plan.query_fragment(fragment).0;
            last_use[representative] = last_use[representative].max(consumer);
            last_fragment_use.insert(fragment, consumer);
        }
    }
    let mut releases = vec![Vec::new(); plan.surfaces.len()];
    for (surface, consumer) in last_use.into_iter().enumerate() {
        releases[consumer].push(surface);
    }
    let mut batch = bindings::bind_adaptive(
        plan,
        profiles,
        &profiles_at,
        &t_sources,
        anchors,
        jobs,
        context,
    )?
    .into_iter();
    let mut streaming = StreamingBindings {
        profiles_at: &profiles_at,
        last_fragment_use,
        gateways: GatewayBindings::new(&t_sources, distance, cache_bindings),
        fragments: HashMap::default(),
        fragment_terms: 0,
        witness_limit,
        next_collection: next_readout_collection(0, witness_limit),
    };
    let mut fixed_recipes = HashMap::<usize, (Option<Input>, Vec<(Input, ValueRole)>)>::default();
    let mut visited = vec![usize::MAX; assembly.members.len()];
    for (index, finished_queries) in releases.into_iter().enumerate() {
        context.check_cancellation()?;
        let (mut fixed, mut pending, mut normalized) = if let Some(row) = batch.next() {
            (
                Vec::new(),
                FragmentBinding {
                    packets: PendingPackets::default(),
                    operators: row.operators,
                    sign: row.sign,
                },
                Some(row.packets),
            )
        } else {
            let (fixed, pending) =
                streaming.bind(index, plan, profiles, anchors, assembly, boolean)?;
            (fixed, pending, None)
        };
        // Cache hits can also allocate XOR guards. Remap every not-yet-emitted
        // equation, including rows imported from independent decision arenas.
        let collect = plan.topology.diagram.nodes().len() > streaming.next_collection;
        #[cfg(test)]
        let collect =
            collect || (!batch.as_slice().is_empty() && COLLECT_DURING_BATCH.replace(false));
        if collect {
            streaming.collect(
                plan,
                profiles,
                anchors,
                assembly,
                boolean,
                pending
                    .guards_mut()
                    .chain(normalized.iter_mut().flatten().map(|(_, guard)| guard))
                    .chain(
                        batch
                            .as_mut_slice()
                            .iter_mut()
                            .flat_map(bindings::BoundReadout::guards_mut),
                    ),
            )?;
        }
        let FragmentBinding {
            mut packets,
            mut operators,
            sign: reference_offset,
        } = pending;
        let mut values = Vec::new();
        let share = order_independent_fragments(
            &mut fixed,
            &mut visited,
            index,
            &mut plan.topology.diagram,
        )?;
        if share {
            let mut boundaries = Vec::new();
            for (id, fragment) in fixed {
                if let Some((input, ops)) = fixed_recipes.get(&id) {
                    if let Some(input) = input {
                        values.push((*input, ValueRole::Data));
                    }
                    boundaries.extend_from_slice(ops);
                } else {
                    let inputs = emit_accumulates(
                        normalize_packets(
                            fragment.packets.clone(),
                            &mut plan.topology.diagram,
                            plan.topology.domain,
                        )?,
                        &mut accumulates,
                        &mut plan.topology,
                        assembly,
                        boolean,
                        &mut emission,
                    )?;
                    let mut ops = Vec::new();
                    emit_operators(
                        fragment.operators.clone(),
                        &mut ops,
                        &mut includes,
                        &mut plan.topology,
                        assembly,
                        boolean,
                    )?;
                    if streaming.last_fragment_use[&id] == index {
                        values.extend(inputs);
                        boundaries.extend(ops);
                        continue;
                    }
                    let input = match inputs.as_slice() {
                        [] => None,
                        [(input, _)] => Some(*input),
                        _ => Some(emission.fragment(assembly, None, inputs)?),
                    };
                    if let Some(input) = input {
                        values.push((input, ValueRole::Data));
                    }
                    boundaries.extend_from_slice(&ops);
                    fixed_recipes.insert(id, (input, ops));
                }
            }
            values.extend(boundaries);
        } else {
            for (_, fragment) in fixed {
                merge_fragment(
                    &mut packets,
                    &mut operators,
                    &fragment,
                    &mut plan.topology.diagram,
                )?;
            }
            values = emit_accumulates(
                match normalized {
                    Some(normalized) => normalized,
                    None => normalize_packets(
                        packets,
                        &mut plan.topology.diagram,
                        plan.topology.domain,
                    )?,
                },
                &mut accumulates,
                &mut plan.topology,
                assembly,
                boolean,
                &mut emission,
            )?;
            emit_operators(
                operators,
                &mut values,
                &mut includes,
                &mut plan.topology,
                assembly,
                boolean,
            )?;
        }
        let surface = &plan.surfaces[index];
        for &(ordinal, guard) in &surface.feedbacks {
            let node = boolean.emit(guard, &plan.topology.diagram, &mut assembly.bloq);
            values.push((node.into(), ValueRole::FeedbackFold { action: ordinal }));
        }
        if reference_offset != ZERO {
            values.push((
                boolean
                    .emit(reference_offset, &plan.topology.diagram, &mut assembly.bloq)
                    .into(),
                ValueRole::Data,
            ));
        }
        match &surface.kind {
            GuardedSurfaceKind::Readout { name, folds } => {
                for (predecessor, guard) in folds {
                    let value = plan.topology.condition(&Expr::Var(predecessor.clone()));
                    let value = plan.topology.diagram.apply(BooleanOp::And, *guard, value)?;
                    values.push((
                        boolean
                            .emit(value, &plan.topology.diagram, &mut assembly.bloq)
                            .into(),
                        ValueRole::ReadoutFold,
                    ));
                }
                let observable = emission.readout(assembly, values)?;
                let ordinal = named_actions[name.as_str()];
                assembly
                    .bloq
                    .node_mut(observable)
                    .expect("newly emitted readout node exists")
                    .provenance = NodeProvenance::Action { ordinal };
                readouts.insert(name.clone(), observable);
            }
            &GuardedSurfaceKind::OutputFrame {
                port,
                basis,
                ref folds,
            } => {
                // Allocate the decoder before its frame to preserve node order.
                let input = if surface.activation() != ZERO {
                    Some(emission.readout(assembly, values)?)
                } else {
                    // A prepared output can lack an axis relation.
                    debug_assert!(values.is_empty());
                    None
                };
                let axis = if basis == PauliBasis::X {
                    bloq_ir::Basis::X
                } else {
                    bloq_ir::Basis::Z
                };
                let mut frame = FrameExprBuilder::new(&mut assembly.bloq, port, axis);
                frames.insert((port, basis), frame.node);
                if let Some(input) = input {
                    frame.add(&mut assembly.bloq, input, false);
                    if folds.is_empty() && surface.activation() == ONE {
                        frame.finish(&mut assembly.bloq, None);
                    } else {
                        pending_frames.push((index, frame));
                    }
                }
            }
            GuardedSurfaceKind::LogicalReadout => {
                emission.readout(assembly, values)?;
            }
        }
        #[cfg(test)]
        let release = !KEEP_QUERY_COEFFICIENTS.get();
        #[cfg(not(test))]
        let release = true;
        if release {
            for surface in finished_queries {
                plan.release_query_coefficients(surface)?;
            }
        }
    }
    // Pending leaves own the packet references they still need. Release lookup
    // keys and binding images before allocating final concatenated payloads.
    drop((accumulates, includes, streaming, fixed_recipes));
    drop(profiles_at);
    // Each physical equation retains its own raw/corrected decoder pair.
    // Back-substitute output dependencies as shared classical values instead
    // of expanding their physical witnesses into every preceding equation.
    for (index, mut frame) in pending_frames.into_iter().rev() {
        let GuardedSurfaceKind::OutputFrame { folds, .. } = &plan.surfaces[index].kind else {
            unreachable!()
        };
        plan.topology.diagram.charge(folds.len())?;
        let mut predicate = |guard, bloq: &mut bloq_ir::Bloq| {
            (guard != ONE).then(|| boolean.emit(guard, &plan.topology.diagram, bloq))
        };
        for &(port, basis, guard) in folds {
            let guard = predicate(guard, &mut assembly.bloq);
            frame.fold(&mut assembly.bloq, frames[&(port, basis)], guard);
        }
        let active = predicate(plan.surfaces[index].activation(), &mut assembly.bloq);
        frame.finish(&mut assembly.bloq, active);
    }
    // Conditions may introduce outcomes used only by postselection.
    let mut discards = Vec::new();
    for action in &actions {
        if let Action::DiscardIf(expr) = action {
            discards.push(boolean.emit(
                plan.topology.condition(expr),
                &plan.topology.diagram,
                &mut assembly.bloq,
            ));
        }
    }
    context.check_cancellation()?;
    // Resolve placeholders before emission distinguishes Value from Compose.
    boolean.bind(&plan.topology, &readouts, &mut assembly.bloq)?;
    // All shared fragments must precede the VM's implicit discard barrier.
    emission.finish(&mut assembly.bloq)?;
    for value in discards {
        let discard = assembly
            .bloq
            .add_node(BloqNode::classical(ClassicalNode::Discard {
                condition: ClassicalExpr::In(0),
            }));
        assembly.bloq.add_edge(value, discard, BloqEdge::value(0));
    }
    Ok(())
}

/// The physical readout stage owns every decision handle below. Emitted-predicate
/// cache keys are stable IR identities; their guards already live in `values`.
fn collect_boolean_garbage<'a>(
    plan: &mut GuardedReadoutPlan,
    profiles: &mut [Profile],
    anchors: &mut GuardedDynamicAnchors,
    assembly: &mut Assembly,
    boolean: &mut BooleanProgram,
    pending: impl Iterator<Item = &'a mut DecisionId>,
) -> Result<(), CompileError> {
    #[cfg(test)]
    COLLECTIONS.set(COLLECTIONS.get() + 1);
    let mut pending = pending
        .map(|root| {
            plan.topology.diagram.charge(1)?;
            Ok(root)
        })
        .collect::<Result<Vec<_>, bloq_utils::boolean::BooleanResourceError>>()?;
    let copied_roots = boolean
        .values
        .len()
        .saturating_add(profiles.len())
        .saturating_add(anchors.decisions_mut().count())
        .saturating_add(assembly.decisions_mut().count());
    let owned_work = plan.collection_work();
    plan.topology
        .diagram
        .charge(owned_work.saturating_add(copied_roots))?;
    let mut values = std::mem::take(&mut boolean.values)
        .into_iter()
        .collect::<Vec<_>>();
    plan.collect_garbage(
        values
            .iter_mut()
            .map(|(guard, _)| guard)
            .chain(profiles.iter_mut().map(|profile| &mut profile.guard))
            .chain(anchors.decisions_mut())
            .chain(assembly.decisions_mut())
            .chain(pending.iter_mut().map(|guard| &mut **guard)),
    );
    boolean.values = values.into_iter().collect();
    Ok(())
}

// Equal complete packets combine their guards before touching records. Distinct
// packets from one instance may overlap, so only that instance needs the full
// record-level cancellation. Constrain the final coefficient, after every XOR.
fn normalize_packets(
    pending: PendingPackets,
    diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    domain: DecisionId,
) -> Result<Vec<(ParityPacket, DecisionId)>, CompileError> {
    let mut groups = Vec::with_capacity(pending.len());
    for mut packets in pending.into_values() {
        diagram.charge(packets.len())?;
        packets.retain(|(_, guard)| *guard != ZERO);
        #[cfg(test)]
        let reuse_packet = !FORCE_UNCACHED_BINDINGS.get();
        #[cfg(not(test))]
        let reuse_packet = true;
        if reuse_packet && packets.len() == 1 {
            let (packet, guard) = packets.pop().expect("one nonzero packet");
            let guard = diagram.constrain(guard, domain)?;
            if guard != ZERO {
                groups.push((packet, guard));
            }
            continue;
        }
        let mut records = BTreeMap::<InstanceMeasurement, DecisionId>::new();
        for (packet, guard) in packets {
            diagram.charge(packet.records.len())?;
            for &record in packet.records.iter() {
                let previous = records.entry(record).or_insert(ZERO);
                *previous = diagram.apply(BooleanOp::Xor, *previous, guard)?;
            }
        }
        let mut by_guard = BTreeMap::<DecisionId, Vec<InstanceMeasurement>>::new();
        diagram.charge(records.len())?;
        for (record, guard) in records {
            let guard = diagram.constrain(guard, domain)?;
            if guard != ZERO {
                by_guard.entry(guard).or_default().push(record);
            }
        }
        for (guard, records) in by_guard {
            groups.push((ParityPacket::new(&records, diagram)?, guard));
        }
    }
    // Boolean allocation ids change during collection; physical records keep
    // the emitted readout's XOR operand order stable across that remapping.
    diagram.charge(
        groups
            .len()
            .saturating_mul(groups.len().max(1).ilog2() as usize + 1),
    )?;
    groups.sort_unstable_by(|left, right| left.0.records.cmp(&right.0.records));
    Ok(groups)
}

fn emit_operators(
    operators: HashMap<InstanceBoundaryOperator, DecisionId>,
    values: &mut Vec<(Input, ValueRole)>,
    includes: &mut BoundaryCache,
    topology: &mut bloq_graph::GuardedTopology,
    assembly: &mut Assembly,
    boolean: &mut BooleanProgram,
) -> Result<(), CompileError> {
    let mut operators = operators.into_iter().collect::<Vec<_>>();
    operators.sort_by_cached_key(|(operator, _)| {
        (
            operator.instance.0,
            format!("{:?}", operator.face),
            format!("{}", operator.operator),
        )
    });
    for (operator, guard) in operators {
        let guard = topology.diagram.constrain(guard, topology.domain)?;
        if guard == ZERO {
            continue;
        }
        let predicate = emitted_predicate(boolean, guard);
        let mut key = (operator, predicate.flatten());
        let node = if predicate.is_some()
            && let Some(&node) = includes.get(&key)
        {
            node
        } else if guard == ONE {
            let owner = (key.0.face == bloq_ir::BoundaryFace::Output)
                .then(|| assembly.owners[&key.0.instance]);
            let recipe = assembly.bloq.add_recipe(bloq_ir::ReadoutRecipe {
                measurements: Vec::new(),
                operators: vec![key.0.clone()],
            });
            let input = Input::Boundary(recipe, owner);
            includes.insert(key, input);
            input
        } else {
            let node = emit_guarded_value(
                assembly,
                boolean,
                topology,
                guard,
                ClassicalNode::observable_fragment(vec![], vec![key.0.clone()]),
            );
            key.1 = emitted_predicate(boolean, guard).expect("guard was emitted");
            let operator = &key.0;
            if operator.face == bloq_ir::BoundaryFace::Output {
                assembly
                    .bloq
                    .add_edge(assembly.owners[&operator.instance], node, BloqEdge::Order);
            }
            includes.insert(key, node.into());
            node.into()
        };
        values.push((node, ValueRole::Data));
    }
    Ok(())
}

// Share each instance's exact, fully cancelled physical parity across readouts.
fn emit_accumulates(
    packets: Vec<(ParityPacket, DecisionId)>,
    accumulates: &mut MeasurementCache,
    topology: &mut bloq_graph::GuardedTopology,
    assembly: &mut Assembly,
    boolean: &mut BooleanProgram,
    emission: &mut ReadoutEmission,
) -> Result<Vec<(Input, ValueRole)>, CompileError> {
    let mut values = Vec::new();
    let mut groups = Vec::<(BloqNodeId, Vec<(Input, ValueRole)>)>::new();
    let mut by_guard = HashMap::default();
    for (packet, guard) in packets {
        // Retain the native selector on the physical leaf. The remaining
        // condition can then gate a whole shared parity at the consumer.
        let owner = assembly
            .members
            .get(packet.instance().0 as usize)
            .map_or(guard, |member| member.guard);
        let (guard, outer) = if guard == ONE || guard == owner {
            (guard, ONE)
        } else {
            let remaining = topology.diagram.constrain(guard, owner)?;
            if topology.diagram.apply(BooleanOp::And, owner, remaining)? == guard {
                (owner, remaining)
            } else {
                (guard, ONE)
            }
        };
        let predicate = emitted_predicate(boolean, guard);
        let mut key = (packet, predicate.flatten());
        // An unseen guard cannot hit. Charge the payload and request its guard
        // at the original cache miss, before any later query can emit guards.
        let cached = predicate.and_then(|_| accumulates.get(&key).copied());
        let node = if let Some(node) = cached {
            node
        } else {
            topology.diagram.charge(key.0.records.len())?;
            let owner = assembly.owners[&key.0.instance()];
            let node =
                emission.measurement(assembly, boolean, topology, guard, &key.0.records, owner)?;
            key.1 = emitted_predicate(boolean, guard).expect("guard was emitted");
            accumulates.insert(key, node);
            node
        };
        if outer == ONE {
            values.push((node, ValueRole::Data));
        } else {
            let id = *by_guard.entry(outer).or_insert_with(|| {
                let index = groups.len();
                let predicate = boolean.emit(outer, &topology.diagram, &mut assembly.bloq);
                groups.push((predicate, Vec::new()));
                index
            });
            groups[id].1.push((node, ValueRole::Data));
        }
    }
    for (predicate, inputs) in groups {
        values.push((
            emission.fragment(assembly, Some(predicate), inputs)?,
            ValueRole::Data,
        ));
    }
    Ok(values)
}

/// Cache predicate for an already emitted guard; `None` means it cannot hit yet.
fn emitted_predicate(boolean: &BooleanProgram, guard: DecisionId) -> Option<Option<BloqNodeId>> {
    if guard == ONE {
        Some(None)
    } else {
        boolean.values.get(&guard).copied().map(Some)
    }
}

fn emit_guarded_value(
    assembly: &mut Assembly,
    boolean: &mut BooleanProgram,
    topology: &bloq_graph::GuardedTopology,
    guard: DecisionId,
    value: ClassicalNode,
) -> BloqNodeId {
    let mut node = BloqNode::classical(value);
    if guard != ONE {
        // SEM-ACTIVATE gates both record reads and boundary bindings.
        node.activation = Some(0);
    }
    let node = assembly.bloq.add_node(node);
    if guard != ONE {
        let predicate = boolean.emit(guard, &topology.diagram, &mut assembly.bloq);
        assembly.bloq.add_edge(predicate, node, BloqEdge::value(0));
    }
    node
}

#[cfg(test)]
mod tests {
    use super::*;
    use bloq_circuit::CoordCircuit;
    use bloq_graph::{BlockGraph, GuardedTopology, GuardedVariable, ModuleCertificationLimits};
    use bloq_ir::lowering::{BloqTemplate, TemplateInstance};
    use glam::ivec2;

    #[test]
    fn unindexed_observable_folds_remain_boolean() {
        for role in [
            ValueRole::ReadoutFold,
            ValueRole::FeedbackFold { action: 0 },
        ] {
            let mut assembly = Assembly::new();
            let mut emission = ReadoutEmission::default();
            let fragment = assembly
                .bloq
                .add_node(BloqNode::classical(ClassicalNode::fragment()));
            let observable = emission
                .readout(&mut assembly, vec![(fragment.into(), role.clone())])
                .unwrap();
            emission.finish(&mut assembly.bloq).unwrap();
            assembly.bloq.validate().unwrap();
            let input = assembly.bloq.value_inputs(observable).next().unwrap();
            assert_eq!(*input.role, role);
            assert_eq!(input.output, Some(bloq_ir::ObservableOutput::Corrected));
        }
    }

    #[test]
    fn exhausted_observable_ids_fail_before_readout_emission() {
        let mut assembly = Assembly::new();
        let mut emission = ReadoutEmission::default();
        assembly.next_observable = u32::MAX - 1;
        let observable = emission.readout(&mut assembly, Vec::new()).unwrap();
        assert!(matches!(
            assembly.bloq[observable].try_classical(),
            Some(ClassicalNode::Observable { index, .. }) if *index == Some(u32::MAX - 1)
        ));
        let nodes = assembly.bloq.node_count();
        assert!(matches!(
            emission.readout(&mut assembly, Vec::new()),
            Err(CompileError::BooleanResource(error))
                if error.resource == "observable IDs" && error.limit == u32::MAX as usize
        ));
        assert_eq!(assembly.next_observable, u32::MAX);
        assert_eq!(assembly.bloq.node_count(), nodes);
    }

    #[test]
    fn output_frames_keep_decode_availability_and_later_folds() {
        let program = bloq_graph::GalleryItem::ThreeBitAdder.build();
        let config = crate::CompileConfig::new(3);
        let bloq = crate::CompileContext::new(config)
            .compile(&program)
            .unwrap()
            .bloq;
        let mut decoded_frames = 0;
        let mut later_folds = 0;
        for (id, node) in bloq.top().nodes() {
            if !matches!(node.provenance, NodeProvenance::OutputFrame { .. }) {
                continue;
            }
            let Some(ClassicalNode::Compute { expr }) = node.try_classical() else {
                panic!("output frame stays a Compute");
            };
            let mut decode_slot = None;
            let mut fold_slots = Vec::new();
            for input in bloq.top().value_inputs(id) {
                match bloq[input.producer].try_classical() {
                    Some(ClassicalNode::Observable { index: Some(_), .. }) => {
                        assert_eq!(input.output, Some(bloq_ir::ObservableOutput::Corrected));
                        assert!(decode_slot.replace(input.slot).is_none());
                    }
                    Some(ClassicalNode::Observable { index: None, .. }) => {
                        panic!("frame reads parity outside its complete Observable")
                    }
                    _ => {}
                }
                if matches!(
                    bloq[input.producer].provenance,
                    NodeProvenance::OutputFrame { .. }
                ) {
                    fold_slots.push(input.slot);
                }
            }
            if let Some(slot) = decode_slot {
                decoded_frames += 1;
                assert_eq!(
                    expr.eval(&mut |input| (input != slot).then_some(false)),
                    None,
                    "a missing Observable stays unavailable with other inputs false"
                );
                let eval = |changed, value| {
                    expr.eval(&mut |input| Some(if input == changed { value } else { true }))
                        .unwrap()
                };
                if eval(slot, false) != eval(slot, true) {
                    for fold in fold_slots {
                        assert_ne!(eval(fold, false), eval(fold, true));
                        later_folds += 1;
                    }
                }
            }
        }
        assert!(decoded_frames > 0);
        assert!(later_folds > 0);
    }

    #[test]
    fn t_gate_readout_branches_retain_measurements_and_boundary_operators() {
        use bloq_ir::ClassicalAssignment;

        let program = crate::compile(&bloq_graph::GalleryItem::T.build(), 3).unwrap();
        program.validate().unwrap();
        let (selective, _) = program
            .quantum_nodes()
            .find(|(_, quantum)| quantum.instances.len() == 2 && !quantum.guards.is_empty())
            .expect("T gate has a selective measurement");
        let input_value = |node, slot, assignment| {
            let input = program
                .value_inputs(node)
                .find(|input| input.slot == slot)
                .unwrap();
            program
                .classical_ref_value(input.value_ref().unwrap(), assignment)
                .unwrap()
        };
        let arms = [false, true].map(|control| {
            let assignment = ClassicalAssignment::Uniform(control);
            let selected = program[selective]
                .select_quantum_members(|slot| Some(input_value(selective, slot, assignment)))
                .unwrap();
            assert_eq!(selected.expect_quantum().instances.len(), 1);
            selected.expect_quantum().instances[0].id
        });
        assert_ne!(
            arms[0], arms[1],
            "the selector chooses distinct physical arms"
        );
        let mut boundary_bases = std::collections::BTreeSet::new();
        for control in [false, true] {
            let assignment = ClassicalAssignment::Uniform(control);
            let active_arm = arms[usize::from(control)];
            let inactive_arm = arms[usize::from(!control)];
            let mut readouts = 0;
            for (observable, _) in program.nodes().filter(|(_, node)| {
                matches!(
                    node.try_classical(),
                    Some(ClassicalNode::Observable { index: Some(_), .. })
                )
            }) {
                let records = program
                    .measurement_dependencies(observable, assignment)
                    .unwrap();
                assert!(
                    !records.iter().any(|record| record.instance == inactive_arm),
                    "no readout may access the unselected measurement arm"
                );
                if !records.iter().any(|record| record.instance == active_arm) {
                    continue;
                }
                readouts += 1;
                let mut pending = vec![(observable, false)];
                let mut branch_records = std::collections::BTreeSet::new();
                let mut operators = Vec::new();
                while let Some((id, mut conditional)) = pending.pop() {
                    let node = &program[id];
                    if let Some(slot) = node.activation {
                        if !input_value(id, slot, assignment) {
                            continue;
                        }
                        conditional = true;
                    }
                    if conditional {
                        let recipe = node
                            .try_classical()
                            .expect("Compose producer is observable");
                        branch_records.extend(recipe.readout_measurements(program.recipes()));
                        operators.extend(recipe.readout_operators(program.recipes()));
                    }
                    // Shared unconditional recipes may lead to activated leaves,
                    // so inspect every Compose occurrence rather than one level.
                    pending.extend(
                        program
                            .top()
                            .data_inputs(id)
                            .filter(|input| input.output.is_none())
                            .map(|input| (input.producer, conditional)),
                    );
                }
                assert!(
                    branch_records
                        .iter()
                        .any(|record| record.instance == active_arm)
                );
                assert!(
                    !operators.is_empty(),
                    "selected readout retains its boundary contribution"
                );
                assert!(
                    operators
                        .iter()
                        .all(|operator| operator.face == bloq_ir::BoundaryFace::Input)
                );
                let bases = operators
                    .iter()
                    .flat_map(|operator| operator.operator.iter().map(|(_, basis)| *basis))
                    .collect::<Vec<_>>();
                boundary_bases.insert(
                    if bases.iter().all(|&basis| basis == bloq_circuit::Pauli::X) {
                        "X"
                    } else {
                        assert!(
                            bases.contains(&bloq_circuit::Pauli::Y),
                            "other branch retains its logical Y operator"
                        );
                        "Y"
                    },
                );
            }
            assert_eq!(
                readouts, 1,
                "one complete observable reads the selected arm"
            );
        }
        assert_eq!(boundary_bases, ["X", "Y"].into_iter().collect());
    }

    #[test]
    fn fixed_yoke_sharing_preserves_flat_instructions_through_both_codecs() {
        let graph = bloq_test::benchmark::yoked_memory(32);
        FORCE_UNCACHED_BINDINGS.set(true);
        let reference = crate::compile(&graph, 3);
        FORCE_UNCACHED_BINDINGS.set(false);
        let reference = reference.unwrap();
        let shared = crate::compile(&graph, 3).unwrap();
        let instructions = |ir: &bloq_ir::Bloq| {
            bloq_stim::emit_bloq_stim(ir)
                .unwrap()
                .lines()
                .filter(|line| !line.starts_with('#'))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let expected = instructions(&reference);
        let expanded = shared
            .nodes()
            .filter(|(_, node)| {
                matches!(
                    node.try_classical(),
                    Some(ClassicalNode::Observable { index: Some(_), .. })
                )
            })
            .map(|(id, _)| {
                shared
                    .resolve_classical(id, bloq_ir::ClassicalAssignment::Uniform(false))
                    .unwrap()
                    .measurements
                    .len()
            })
            .sum::<usize>();
        let stored = shared
            .nodes()
            .filter_map(|(_, node)| node.try_classical())
            .map(|node| node.measurements().len())
            .chain(
                shared
                    .recipes()
                    .iter()
                    .map(|(_, recipe)| recipe.measurements.len()),
            )
            .sum::<usize>();
        assert!(!shared.recipes().is_empty());
        assert!(
            stored * 5 < expanded,
            "{stored} stored terms, {expanded} expanded"
        );
        for ir in [
            bloq_ir::Bloq::from_binary(&shared.to_binary()).unwrap(),
            bloq_ir::Bloq::from_text(&shared.to_text()).unwrap(),
            shared,
        ] {
            ir.validate().unwrap();
            assert!(
                instructions(&ir) == expected,
                "factored readout changed Stim instructions"
            );
        }
    }

    #[test]
    fn shared_packets_before_discard_preserve_unrelated_readouts() {
        use bloq_graph::{Block, BlockKind, CubeKind, MeasureTarget};
        // Open outputs add VM terminal holds. Neither those holds nor the
        // shared measurement packets may move the readouts past the discard.
        for closed in [true, false] {
            let mut graph = bloq_graph::GalleryItem::GHZ.build().flatten().unwrap();
            if closed {
                for port in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y] {
                    graph
                        .set_block_kind(
                            port + IVec3::Z,
                            BlockKind::Cube(if port.x == 0 {
                                CubeKind::XZZ
                            } else {
                                CubeKind::ZXZ
                            }),
                        )
                        .unwrap();
                }
            }
            let site = glam::ivec3(3, 0, 0);
            graph.add_block(Block::new(site, BlockKind::Cube(CubeKind::ZXZ)));
            graph
                .add_action(Action::Measure {
                    target: MeasureTarget::Node(site),
                    name: "flag".into(),
                })
                .unwrap();
            graph
                .add_action(Action::DiscardIf(Expr::Not(Box::new(Expr::Var(
                    "flag".into(),
                )))))
                .unwrap();
            let config = crate::CompileConfig::new(3).with_prepare_t_with_mpps(true);
            let compile = || crate::CompileContext::new(config).compile(&graph);
            FORCE_INLINE_RECORDS.set(true);
            let flat = compile();
            FORCE_INLINE_RECORDS.set(false);
            let flat = flat.unwrap().bloq;
            let shared = compile().unwrap().bloq;
            let discard = shared
                .nodes()
                .find(|(_, n)| matches!(n.try_classical(), Some(ClassicalNode::Discard { .. })))
                .unwrap()
                .0;
            // Unconditional record packets now live in the recipe pool.
            // Require two independent users unrelated to the discard.
            assert!(shared.recipes().iter().any(|(recipe, payload)| {
                !payload.measurements.is_empty()
                    && shared
                        .nodes()
                        .filter(|(id, node)| {
                            node.activation.is_none()
                                && node
                                    .try_classical()
                                    .is_some_and(|data| data.recipes().contains(&recipe))
                                && !shared.has_path(*id, discard)
                        })
                        .count()
                        > 1
            }));
            assert_eq!(
                shared.deterministic_emit_order().unwrap().last(),
                Some(&discard)
            );
            let run = |ir: &bloq_ir::Bloq| {
                let options = bloq_vm::LoweringConfig::default();
                let program = bloq_vm::lower(ir, &options).unwrap();
                let artifact = program.run(options.runtime_config(42)).unwrap().artifact;
                assert_eq!(
                    artifact.stop_reason,
                    Some(bloq_vm::runtime::StopReason::Discard)
                );
                let mut readouts = artifact
                    .observables
                    .iter()
                    .map(|o| (o.index, o.raw, o.value, o.time, o.committed))
                    .collect::<Vec<_>>();
                readouts.sort_by_key(|o| o.0);
                assert!(readouts.len() > 1);
                (readouts, artifact.finished_at)
            };
            assert_eq!(run(&shared), run(&flat));
        }
    }

    #[test]
    fn shared_packets_preserve_seeded_vm_measurements_and_boundary_order() {
        let graph = bloq_test::benchmark::yoked_memory(16);
        let config = crate::CompileConfig::new(3).with_prepare_t_with_mpps(true);
        let compile = || crate::CompileContext::new(config).compile(&graph);
        FORCE_UNCACHED_BINDINGS.set(true);
        FORCE_INLINE_RECORDS.set(true);
        let flat = compile();
        FORCE_UNCACHED_BINDINGS.set(false);
        FORCE_INLINE_RECORDS.set(false);
        let flat = flat.unwrap().bloq;
        let shared = compile().unwrap().bloq;
        let noise = bloq_circuit::NoiseModel::uniform_depolarizing(0.001);
        let options = bloq_vm::LoweringConfig {
            noise: Some(&noise),
            ..Default::default()
        };
        let run = |ir: &bloq_ir::Bloq| {
            let program = bloq_vm::lower(ir, &options).unwrap();
            let result = program.run(options.runtime_config(42)).unwrap();
            assert_eq!(result.artifact.stop_reason, None);
            let outputs = program
                .outputs
                .iter()
                .map(|op| result.logical_bloch(op).unwrap())
                .collect::<Vec<_>>();
            (result.artifact, outputs)
        };
        let (expected, outputs) = run(&flat);
        for ir in [
            bloq_ir::Bloq::from_binary(&shared.to_binary()).unwrap(),
            bloq_ir::Bloq::from_text(&shared.to_text()).unwrap(),
            shared,
        ] {
            let (actual, observed) = run(&ir);
            assert!(
                actual.measurements == expected.measurements,
                "actor RNG streams changed"
            );
            assert!(
                actual.detectors == expected.detectors,
                "seam evidence changed"
            );
            assert_eq!(actual.observables, expected.observables);
            assert_eq!(observed, outputs);
            assert_eq!(actual.finished_at, expected.finished_at);
        }
    }

    #[test]
    fn query_retirement_preserves_shared_fragment_replay() {
        let source = bloq_test::benchmark::controlled_adder(10);
        let compile =
            || crate::CompileContext::new(crate::CompileConfig::default()).compile(&source);
        KEEP_QUERY_COEFFICIENTS.set(true);
        let expected = compile();
        KEEP_QUERY_COEFFICIENTS.set(false);
        let actual = compile().unwrap().bloq;
        assert_eq!(actual.to_binary(), expected.unwrap().bloq.to_binary());
    }

    #[test]
    fn collecting_imported_guards_preserves_later_adaptive_readouts() {
        let source = bloq_test::benchmark::controlled_adder(16);
        let compile = |jobs| {
            let context = crate::CompileContext::new(crate::CompileConfig::default());
            super::super::compile_hierarchy(&context, &source, NonZeroUsize::new(jobs).unwrap())
                .unwrap()
                .bloq
        };
        let serial = compile(1);
        COLLECT_DURING_BATCH.set(true);
        let parallel = compile(4);
        assert!(
            !COLLECT_DURING_BATCH.replace(false),
            "no outstanding adaptive batch"
        );
        assert!(
            serial.to_binary() == parallel.to_binary(),
            "collection changed IR"
        );
    }

    #[test]
    fn collection_between_every_local_binding_preserves_compiled_recipes() {
        BINDING_CACHE_HITS.set(0);
        FRAGMENT_CACHE_HITS.set(0);
        for gallery in [
            bloq_graph::GalleryItem::THTH,
            bloq_graph::GalleryItem::CCZGateTeleport,
            bloq_graph::GalleryItem::ThreeBitAdder,
        ] {
            let program = gallery.build();
            let compile = || {
                let config = crate::CompileConfig::default();
                crate::CompileContext::new(config).compile(&program)
            };
            FORCE_UNCACHED_BINDINGS.set(true);
            let expected = compile();
            FORCE_UNCACHED_BINDINGS.set(false);
            let expected = expected.unwrap().bloq;
            let shared = compile().unwrap().bloq;
            assert!(
                shared.to_binary() == expected.to_binary(),
                "{gallery:?}: fragment sharing changed IR"
            );
            COLLECTIONS.set(0);
            FORCE_COLLECTION.set(true);
            let actual = compile();
            FORCE_COLLECTION.set(false);
            let actual = actual.unwrap().bloq;
            assert!(COLLECTIONS.get() > 2);
            assert!(
                actual.to_binary() == expected.to_binary(),
                "{gallery:?}: collection changed IR"
            );
        }
        assert!(BINDING_CACHE_HITS.get() > 0);
        assert!(FRAGMENT_CACHE_HITS.get() > 0);
    }

    #[test]
    fn overlapping_packets_cancel_exact_guards_and_keep_hash_collisions_distinct() {
        let mut topology =
            GuardedTopology::new(&BlockGraph::new(), ModuleCertificationLimits::DEFAULT).unwrap();
        for name in ["a", "b"] {
            topology
                .variables
                .push(GuardedVariable::Outcome(name.into()));
        }
        let a = topology.diagram.make_node(0, ZERO, ONE).unwrap();
        let b = topology.diagram.make_node(1, ZERO, ONE).unwrap();
        let record = |instance, measurement| InstanceMeasurement {
            instance: TemplateInstanceId(instance),
            measurement,
        };
        let left = ParityPacket::new(&[record(0, 0), record(0, 1)], &mut topology.diagram).unwrap();
        let mut right =
            ParityPacket::new(&[record(0, 1), record(0, 2)], &mut topology.diagram).unwrap();
        right.hash = left.hash;
        assert_ne!(left, right, "a fingerprint is not packet identity");
        let other_owner =
            ParityPacket::new(&[record(1, 0), record(1, 1)], &mut topology.diagram).unwrap();
        let mut pending = PendingPackets::default();
        // Three equal contributions retain one; the other packet overlaps only
        // at record 1, whose final coefficient must be a XOR b.
        for _ in 0..3 {
            accumulate_packet(&mut pending, &left, a, &mut topology.diagram).unwrap();
        }
        accumulate_packet(&mut pending, &right, b, &mut topology.diagram).unwrap();
        accumulate_packet(&mut pending, &other_owner, a, &mut topology.diagram).unwrap();
        assert_eq!(pending[&TemplateInstanceId(0)].len(), 2);
        let restricted = topology.diagram.apply(BooleanOp::Or, a, b).unwrap();
        for domain in [ONE, restricted] {
            topology.domain = domain;
            let groups =
                normalize_packets(pending.clone(), &mut topology.diagram, topology.domain).unwrap();
            for assignment in 0..4 {
                let evaluate = |root| {
                    topology
                        .diagram
                        .evaluate(root, |variable| assignment & (1 << variable) != 0)
                };
                if !evaluate(domain) {
                    continue;
                }
                let mut actual = BTreeMap::<_, bool>::new();
                for (packet, guard) in &groups {
                    for &record in packet.records.iter() {
                        *actual.entry(record).or_default() ^= evaluate(*guard);
                    }
                }
                for (record, expected) in [
                    (record(0, 0), evaluate(a)),
                    (record(0, 1), evaluate(a) ^ evaluate(b)),
                    (record(0, 2), evaluate(b)),
                    (record(1, 0), evaluate(a)),
                    (record(1, 1), evaluate(a)),
                ] {
                    assert_eq!(actual.get(&record).copied().unwrap_or(false), expected);
                }
            }
        }
    }

    #[test]
    fn readouts_share_instance_parities_after_cancellation_with_exact_activation() {
        let mut topology =
            GuardedTopology::new(&BlockGraph::new(), ModuleCertificationLimits::DEFAULT).unwrap();
        topology
            .variables
            .push(GuardedVariable::Outcome("enabled".into()));
        let guard = topology.diagram.make_node(0, ZERO, ONE).unwrap();
        let mut assembly = Assembly::new();
        let mut circuit = CoordCircuit::new();
        circuit.measure(bloq_circuit::PauliBasis::Z, [ivec2(0, 0), ivec2(1, 0)]);
        let template = assembly.bloq.add_template(BloqTemplate::new(circuit));
        let mut source = BloqNode::from_members(Vec::new());
        for instance in 0..2 {
            source
                .expect_quantum_mut()
                .instances
                .push(TemplateInstance::new(
                    TemplateInstanceId(instance),
                    template,
                    ivec2(instance as i32 * 10, 0),
                ));
        }
        let source = assembly.bloq.add_node(source);
        for instance in 0..2 {
            assembly.owners.insert(TemplateInstanceId(instance), source);
        }
        let enabled = assembly
            .bloq
            .add_node(BloqNode::classical(ClassicalNode::Compute {
                expr: ClassicalExpr::Const(false),
            }));
        let mut boolean = assembly.build(&mut topology).unwrap();
        let mut cache = HashMap::default();
        let mut emission = ReadoutEmission::default();
        let record = |instance, measurement| InstanceMeasurement {
            instance: TemplateInstanceId(instance),
            measurement,
        };
        let mut observables = Vec::new();
        for last in 0..2 {
            let mut packets = PendingPackets::default();
            for records in [
                vec![record(0, 0), record(0, 1)],
                vec![record(1, 0), record(1, 1)],
                vec![record(1, 1 - last)],
            ] {
                let packet = ParityPacket::new(&records, &mut topology.diagram).unwrap();
                accumulate_packet(&mut packets, &packet, guard, &mut topology.diagram).unwrap();
            }
            let mut values = emit_accumulates(
                normalize_packets(packets, &mut topology.diagram, topology.domain).unwrap(),
                &mut cache,
                &mut topology,
                &mut assembly,
                &mut boolean,
                &mut emission,
            )
            .unwrap();
            values.push((enabled.into(), ValueRole::ReadoutFold));
            observables.push(emission.readout(&mut assembly, values).unwrap());
        }
        emission.finish(&mut assembly.bloq).unwrap();
        boolean
            .bind(
                &topology,
                &[("enabled".into(), enabled)].into_iter().collect(),
                &mut assembly.bloq,
            )
            .unwrap();
        assembly.bloq.optimize().expect("acyclic test program");
        assembly.bloq.validate().unwrap();
        let chunks = assembly
            .bloq
            .top()
            .nodes()
            .filter_map(|(id, node)| {
                if let Some(ClassicalNode::Observable {
                    index: None,
                    measurements,
                    ..
                }) = node.try_classical()
                {
                    Some((id, node, measurements))
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(
            chunks
                .iter()
                .map(|(_, _, records)| records.len())
                .sum::<usize>(),
            4
        );
        let &(shared, node, records) = chunks
            .iter()
            .find(|(_, _, records)| records.len() == 2)
            .unwrap();
        assert_eq!(records, &[record(0, 0), record(0, 1)]);
        assert!(node.activation.is_some());
        assert_eq!(
            assembly
                .bloq
                .top()
                .outgoing(shared)
                .filter(|edge| matches!(
                    edge.edge,
                    BloqEdge::Compose {
                        role: ValueRole::Data,
                        ..
                    }
                ))
                .count(),
            2
        );
        for observable in observables {
            assert!(
                assembly
                    .bloq
                    .top()
                    .value_inputs(observable)
                    .any(|input| *input.role == ValueRole::ReadoutFold)
            );
        }
    }
}
