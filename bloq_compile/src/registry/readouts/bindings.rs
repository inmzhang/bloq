//! Bind concrete local Pauli patterns to physical parity packets.
//! The cache never contains Boolean ids, so it survives joint collections.

use std::num::NonZeroUsize;

use bloq_graph::{
    GuardedReadoutPlan, LocalSurfacePattern, LocalSurfaceQueries, StabilizerRowKind, SurfaceSupport,
};
use bloq_ir::lowering::{InstanceBoundaryOperator, TemplateInstanceId};
use bloq_utils::boolean::{BooleanDecisionDiagram, BooleanOp, DECISION_FALSE as ZERO, DecisionId};
use glam::IVec3;
use smallvec::SmallVec;

#[cfg(test)]
use super::BINDING_CACHE_HITS;
use super::{
    FragmentBinding, GuardedDynamicAnchors, ParityPacket, Profile, TSourceGateways,
    accumulate_packet,
};
use crate::{BlockLayout, CompileError, FxMap as HashMap};

/// Complete concrete gateway inputs. Profile identities and selected anchor
/// instances remain fixed when the Boolean arena is collected.
#[derive(PartialEq, Eq, Hash)]
struct LocalBindingKey {
    profile: usize,
    pattern: LocalSurfacePattern,
    logical: bool,
    anchor: Option<LocalBindingAnchor>,
}

#[derive(PartialEq, Eq, Hash)]
struct LocalBindingAnchor {
    touches_dynamic: bool,
    source_t: Option<(IVec3, bool, TemplateInstanceId)>,
}

struct LocalBinding {
    packets: Vec<ParityPacket>,
    boundaries: Vec<InstanceBoundaryOperator>,
    signs: [bool; 2],
}

pub(super) struct BindingRow<'a> {
    pub(super) representative: usize,
    pub(super) index: usize,
    pub(super) kind: &'a StabilizerRowKind,
    pub(super) normalize_transport: bool,
}

pub(super) struct GatewayBindings<'a> {
    t_sources: &'a TSourceGateways,
    layout: BlockLayout,
    pub(super) cache: bool,
    entries: HashMap<LocalBindingKey, LocalBinding>,
    terms: usize,
}

impl<'a> GatewayBindings<'a> {
    pub(super) fn new(t_sources: &'a TSourceGateways, distance: u32, cache: bool) -> Self {
        Self {
            t_sources,
            layout: BlockLayout::new(distance),
            cache,
            entries: HashMap::default(),
            terms: 0,
        }
    }

    pub(super) fn bind(
        &mut self,
        queries: &mut LocalSurfaceQueries<'_>,
        (profile_index, profile): (usize, &Profile),
        anchors: &GuardedDynamicAnchors,
        BindingRow {
            representative,
            index,
            kind: row_kind,
            normalize_transport,
        }: BindingRow<'_>,
        fragment: &mut FragmentBinding,
    ) -> Result<(), CompileError> {
        let physical = &profile.projection.physical;
        let context = crate::lower::LocalSurfaceContext {
            graph: &physical.geometry.graph,
            compiled: &physical.compiled,
            ports: &physical.geometry.ports,
            port_templates: &physical.port_templates,
            wall_templates: &physical.wall_templates,
            pipe_templates: &physical.pipe_templates,
            pool: &physical.pool,
            instances: &profile.projection.sites,
            selectives: &profile.projection.selectives,
            layout: self.layout,
        };
        for (guard, pattern) in
            queries.local_patterns(representative, profile.position, profile.guard)?
        {
            let mut surface = pattern
                .may_need_anchor()
                .then(|| queries.local_surface(profile.position, &pattern));
            let alternatives: SmallVec<[_; 1]> = if surface
                .as_ref()
                .is_some_and(|surface| context.needs_dynamic_anchor(profile.position, surface))
            {
                anchors
                    .cases(queries.diagram, queries.domain, profile.position, guard)?
                    .into_iter()
                    .map(|(guard, anchor)| (guard, Some(anchor)))
                    .collect()
            } else {
                smallvec::smallvec![(guard, None)]
            };
            for (guard, anchor) in alternatives {
                let anchor = anchor.map(|anchor| crate::lower::BoundDynamicAnchor {
                    touches_dynamic: anchor.touches_dynamic,
                    source_t: anchor.source_t.map(|(source, flipped)| {
                        let (physical, template, instance) = &self.t_sources[&source];
                        crate::lower::TSourceGateway {
                            source,
                            flipped,
                            gateway: &physical.pool[*template].observable_gateway,
                            instance: *instance,
                        }
                    }),
                });
                let key = LocalBindingKey {
                    profile: profile_index,
                    pattern: pattern.clone(),
                    logical: matches!(row_kind, StabilizerRowKind::Logical),
                    anchor: anchor.map(|anchor| LocalBindingAnchor {
                        touches_dynamic: anchor.touches_dynamic,
                        source_t: anchor
                            .source_t
                            .map(|source| (source.source, source.flipped, source.instance)),
                    }),
                };
                let fresh;
                let cached = self.cache.then(|| self.entries.get(&key)).flatten();
                let binding = if let Some(binding) = cached {
                    #[cfg(test)]
                    BINDING_CACHE_HITS.set(BINDING_CACHE_HITS.get() + 1);
                    binding
                } else {
                    // Cache successes only: errors retain this readout's
                    // original index and measurement name.
                    let resolved = context.resolve(
                        &[profile.position],
                        surface.get_or_insert_with(|| {
                            queries.local_surface(profile.position, &pattern)
                        }),
                        pattern
                            .selective
                            .map(|selected| (profile.position, selected)),
                        row_kind,
                        index as u32,
                        anchor,
                    )?;
                    queries.diagram.charge(resolved.measurements.len())?;
                    let packets = resolved
                        .measurements
                        .chunk_by(|left, right| left.instance == right.instance)
                        .map(|records| ParityPacket::new(records, queries.diagram))
                        .collect::<Result<Vec<_>, _>>()?;
                    let binding = LocalBinding {
                        packets,
                        signs: [false, true].map(|normalize| resolved.effective_sign(normalize)),
                        boundaries: resolved.boundaries,
                    };
                    let terms = 1usize
                        .saturating_add(surface.as_ref().expect("resolved surface").edges().count())
                        .saturating_add(binding.packets.iter().fold(0usize, |sum, packet| {
                            sum.saturating_add(1).saturating_add(packet.records.len())
                        }))
                        .saturating_add(binding.boundaries.iter().fold(0usize, |sum, operator| {
                            sum.saturating_add(1)
                                .saturating_add(operator.operator.len())
                        }));
                    queries.diagram.charge(terms)?;
                    // Keep an oversized result for this call only. Evict the
                    // cache at a fixed term budget, independent of graph size.
                    const MAX_BINDING_TERMS: usize = 262_144;
                    if self.cache && terms <= MAX_BINDING_TERMS {
                        if self.terms + terms > MAX_BINDING_TERMS {
                            queries.diagram.charge(self.terms)?;
                            self.entries.clear();
                            self.terms = 0;
                        }
                        if self.entries.len() == self.entries.capacity() {
                            queries.diagram.charge(self.terms)?;
                        }
                        self.terms += terms;
                        self.entries.entry(key).or_insert(binding)
                    } else {
                        fresh = binding;
                        &fresh
                    }
                };
                // Construct only the requested sign. Combining unused H/Y
                // offsets across a wide frame can build a quadratic diagram.
                if binding.signs[usize::from(normalize_transport)] {
                    fragment.sign = queries
                        .diagram
                        .apply(BooleanOp::Xor, fragment.sign, guard)?;
                }
                for packet in &binding.packets {
                    accumulate_packet(&mut fragment.packets, packet, guard, queries.diagram)?;
                }
                for operator in &binding.boundaries {
                    queries.diagram.charge(operator.operator.len())?;
                    let previous = fragment.operators.entry(operator.clone()).or_insert(ZERO);
                    *previous = queries.diagram.apply(BooleanOp::Xor, *previous, guard)?;
                }
            }
        }
        Ok(())
    }
}

pub(super) struct BoundReadout {
    pub(super) packets: Vec<(ParityPacket, DecisionId)>,
    pub(super) operators: HashMap<InstanceBoundaryOperator, DecisionId>,
    pub(super) sign: DecisionId,
}

impl BoundReadout {
    pub(super) fn guards_mut(&mut self) -> impl Iterator<Item = &mut DecisionId> {
        self.packets
            .iter_mut()
            .map(|(_, guard)| guard)
            .chain(self.operators.values_mut())
            .chain(std::iter::once(&mut self.sign))
    }
}

/// Bind independent adaptive equations in batches, balanced by
/// local support. Fixed parities keep their cross-readout fragment sharing.
/// Emission and all graph allocations remain in the original decoder order.
pub(super) fn bind_adaptive(
    plan: &mut GuardedReadoutPlan,
    profiles: &[Profile],
    profiles_at: &HashMap<[i32; 3], SmallVec<[usize; 2]>>,
    t_sources: &TSourceGateways,
    anchors: &GuardedDynamicAnchors,
    jobs: NonZeroUsize,
    context: &crate::CompileContext,
) -> Result<Vec<BoundReadout>, CompileError> {
    let limits = context.config.certification_limits();
    if jobs.get() == 1
        || plan.topology.variables.is_empty()
        || !super::super::can_fork_diagrams(limits)
        || plan.topology.diagram.nodes().len()
            > super::next_readout_collection(0, limits.max_witness_nodes) / 2
    {
        return Ok(Vec::new());
    }
    #[cfg(test)]
    if super::FORCE_UNCACHED_BINDINGS.get() || super::FORCE_COLLECTION.get() {
        return Ok(Vec::new());
    }

    let mut work = Vec::with_capacity(plan.surfaces.len());
    let mut total = 0usize;
    for index in 0..plan.surfaces.len() {
        plan.topology
            .diagram
            .charge(plan.query_fragments(index).len() + 1)?;
        let before = total;
        for &fragment in plan.query_fragments(index) {
            total = total.saturating_add(plan.query_fragment(fragment).1.len());
        }
        work.push((index, total - before));
    }
    // The streaming path can release each equation immediately and collect
    // mid-site. Bound optional materialization and amortize worker startup.
    if !(4096..=1_048_576).contains(&total) {
        return Ok(Vec::new());
    }
    let workers = jobs.get().min(plan.surfaces.len());
    // Long equations span more distinct profiles, with a higher fraction
    // of cold gateway resolutions. In the adder a full frame costs about
    // four times as much per site as a small, mostly cached equation.
    let width = profiles.len().max(1);
    plan.topology.diagram.charge(
        work.len()
            .saturating_mul(work.len().ilog2() as usize + workers + 1)
            .saturating_add(
                plan.topology
                    .diagram
                    .nodes()
                    .len()
                    .saturating_mul(workers + 1),
            ),
    )?;
    work.sort_unstable_by_key(|&(index, sites)| (std::cmp::Reverse(sites), index));
    let mut batches = vec![(0usize, Vec::new()); workers];
    for (index, sites) in work {
        let (weight, batch) = batches
            .iter_mut()
            .min_by_key(|(weight, _)| *weight)
            .expect("at least one worker");
        let cold = sites.saturating_mul(sites.min(width)) / width;
        *weight += 1 + sites + 3 * cold;
        batch.push((index, sites));
    }
    let results = bloq_graph::map_jobs(&batches, jobs, |(_, batch)| {
        plan.fork_queries(|queries| {
            let mut bindings =
                GatewayBindings::new(t_sources, context.config.code_distance(), true);
            let mut rows = Vec::with_capacity(batch.len());
            for &(index, sites) in batch {
                context.check_cancellation()?;
                // A wide scan can evict the entire hot set before any reuse.
                // Its packets already live until the ordered emission below.
                bindings.cache = sites < width.div_ceil(4);
                let kind = super::row_kind(&plan.surfaces[index].kind);
                let normalize_transport = matches!(
                    plan.surfaces[index].kind,
                    bloq_graph::GuardedSurfaceKind::LogicalReadout
                );
                let mut row = FragmentBinding::default();
                for &fragment in plan.query_fragments(index) {
                    let (representative, sites) = plan.query_fragment(fragment);
                    for &profile in sites
                        .iter()
                        .flat_map(|site| profiles_at.get(site).into_iter().flatten())
                    {
                        context.check_cancellation()?;
                        bindings.bind(
                            queries,
                            (profile, &profiles[profile]),
                            anchors,
                            BindingRow {
                                representative,
                                index,
                                kind: &kind,
                                normalize_transport,
                            },
                            &mut row,
                        )?;
                    }
                }
                rows.push((
                    index,
                    BoundReadout {
                        packets: super::normalize_packets(
                            row.packets,
                            queries.diagram,
                            queries.domain,
                        )?,
                        operators: row.operators,
                        sign: row.sign,
                    },
                ));
            }
            Ok::<_, CompileError>(rows)
        })
    });
    context.check_cancellation()?;
    join_batches(
        &mut plan.topology.diagram,
        results,
        plan.surfaces.len(),
        limits.max_witness_nodes,
    )
}

type BatchRows = Vec<(usize, BoundReadout)>;

/// Replay in decoder order if a worker fails or the combined guards exceed
/// the arena budget. A partial import must not consume the streaming budget.
fn join_batches(
    target: &mut BooleanDecisionDiagram,
    results: Vec<(Result<BatchRows, CompileError>, BooleanDecisionDiagram)>,
    count: usize,
    witness_limit: usize,
) -> Result<Vec<BoundReadout>, CompileError> {
    let mut joined = target.clone();
    let mut bound = Vec::with_capacity(count);
    for (batch, diagram) in results {
        let Ok(mut rows) = batch else {
            return Ok(Vec::new());
        };
        let roots = rows
            .iter_mut()
            .flat_map(|(_, row)| row.guards_mut())
            .collect();
        match super::super::import_decisions(diagram, target.steps(), &mut joined, roots) {
            // Leave headroom for guards built during ordered emission.
            Ok(()) if joined.nodes().len() <= witness_limit / 2 => bound.extend(rows),
            Ok(()) | Err(CompileError::BooleanResource(_)) => return Ok(Vec::new()),
            Err(error) => return Err(error),
        }
    }
    *target = joined;
    bound.sort_unstable_by_key(|&(index, _)| index);
    Ok(bound.into_iter().map(|(_, row)| row).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bloq_utils::boolean::{BooleanLimits, DECISION_TRUE as ONE};

    #[test]
    fn failed_second_import_leaves_room_for_serial_binding() {
        assert_streaming_fallback(1, usize::MAX);
    }

    #[test]
    fn combined_guards_reserve_witness_headroom_before_emission() {
        assert_streaming_fallback(100, 3);
        assert_streaming_fallback(100, 1);
    }

    fn assert_streaming_fallback(max_nodes: usize, witness_limit: usize) {
        let mut target = BooleanDecisionDiagram::with_limits(BooleanLimits {
            max_nodes,
            ..BooleanLimits::UNLIMITED
        });
        let batches = (0..2)
            .map(|index| {
                let mut worker = target.clone();
                let row = BoundReadout {
                    packets: Vec::new(),
                    operators: HashMap::default(),
                    sign: worker.make_node(index, ZERO, ONE).unwrap(),
                };
                (Ok(vec![(index, row)]), worker)
            })
            .collect();
        assert!(
            join_batches(&mut target, batches, 2, witness_limit)
                .unwrap()
                .is_empty()
        );
        assert!(target.nodes().is_empty());
        assert_eq!(target.steps(), 0);
        target.make_node(1, ZERO, ONE).unwrap();
    }
}
