//! Native compilation from one Boolean-valued correlation space.

#[path = "registry/assembly.rs"]
mod assembly;
#[path = "registry/flow_families.rs"]
mod flow_families;
#[path = "registry/flows.rs"]
mod flows;
#[path = "registry/physical.rs"]
mod physical;
#[path = "registry/readouts.rs"]
mod readouts;

use crate::FxMap as HashMap;
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::num::NonZeroUsize;

use bloq_graph::{
    BlockGraph, GuardedSurfaceSpace, GuardedTopology, MaterializedModuleSite,
    PreparedModuleRelations,
};
use bloq_ir::lowering::{InstanceMeasurement, TemplateInstanceId};
use bloq_ir::{
    Bloq, BloqEdge, BloqNode, BloqNodeId, BloqNodeKind, ClassicalNode, InstanceProvenance,
    NodeProvenance, QuantumGuard, QuantumTimeline, TemplateId,
};
use glam::IVec3;

use super::{CompileArtifacts, CompileContext, CompileError};

fn assembly(reason: impl Into<String>) -> CompileError {
    CompileError::BranchAssembly {
        reason: reason.into(),
    }
}

pub(super) fn compile_graph(
    context: &CompileContext,
    graph: &BlockGraph,
) -> Result<CompileArtifacts, CompileError> {
    compile_native(
        context,
        graph,
        &Default::default(),
        None,
        bloq_graph::default_module_jobs(),
    )
}

pub(super) fn compile_hierarchy(
    context: &CompileContext,
    program: &BlockGraph,
    jobs: NonZeroUsize,
) -> Result<CompileArtifacts, CompileError> {
    let summary = context.prepare_relations(program, jobs)?;
    context.certify_rotations(program, &summary, jobs)?;
    let linked = summary.linked();
    compile_native(context, &linked.graph, &linked.sites, Some(&summary), jobs)
}

/// Forking and joining diagrams can spend additional steps and retain more
/// intermediates than the serial path. Respect tighter budgets in one arena.
fn can_fork_diagrams(limits: bloq_graph::ModuleCertificationLimits) -> bool {
    let defaults = bloq_graph::ModuleCertificationLimits::DEFAULT;
    limits.max_witness_nodes >= defaults.max_witness_nodes
        && limits.max_boolean_nodes >= defaults.max_boolean_nodes
        && limits.max_boolean_steps == usize::MAX
}

fn compile_native(
    context: &CompileContext,
    source: &BlockGraph,
    source_sites: &std::collections::HashMap<IVec3, MaterializedModuleSite>,
    summary: Option<&PreparedModuleRelations>,
    jobs: NonZeroUsize,
) -> Result<CompileArtifacts, CompileError> {
    use bloq_utils::boolean::DECISION_TRUE;
    let started = web_time::Instant::now();
    context.report_progress(super::CompileStage::Validation)?;
    let limits = context.config.certification_limits();
    let distance = context.config.code_distance();
    source.validate_resource_limits(limits)?;
    // One origin for both arms. Subtracting the origin also handles i32::MIN,
    // whose negation cannot be represented as a translation vector.
    let low = source.spans().map_or(0, |(_, _, z)| *z.start());
    // Linked definitions already have repaired faces. Translation preserves
    // their incidence and bases. Borrow a normalized root without rebuilding
    // its graph and qualified site table.
    let graph = match (low, summary.is_some()) {
        (0, true) => Cow::Borrowed(source),
        (_, true) => Cow::Owned(source.with_zero_min_z()?),
        (0, false) => Cow::Owned(source.fix_shadowed_faces()),
        (_, false) => Cow::Owned(source.with_zero_min_z()?.fix_shadowed_faces()),
    };
    let (bloq, interface, occupancy) = {
        let sites = if low == 0 {
            Cow::Borrowed(source_sites)
        } else {
            Cow::Owned(
                source_sites
                    .iter()
                    .map(|(&position, site)| {
                        let z = position.z.checked_sub(low).ok_or_else(|| {
                            assembly("module source site normalization overflows")
                        })?;
                        Ok((IVec3::new(position.x, position.y, z), site.clone()))
                    })
                    .collect::<Result<_, CompileError>>()?,
            )
        };
        context.report_progress(super::CompileStage::Correlations)?;
        let topology = GuardedTopology::new(&graph, limits)?;
        let solve = |topology| {
            let relation = match summary {
                Some(summary) => summary.compose(topology, &sites)?,
                None => GuardedSurfaceSpace::new(topology, &sites, limits)?,
            };
            Ok::<_, CompileError>(relation.plan_readouts()?)
        };
        // Scheduling and flow binding depend on the source topology alone.
        // Spend one existing module job on the logical frontier. Each side
        // may collect its own Boolean arena until the two plans meet.
        let spare_workers = NonZeroUsize::new(jobs.get() - 1).filter(|_| {
            !cfg!(target_arch = "wasm32") && summary.is_some() && can_fork_diagrams(limits)
        });
        let (mut readout_plan, layout) = if let Some(workers) = spare_workers {
            let initial = topology.diagram.steps();
            let mut scheduling = topology.clone();
            let (mut plan, mut layout) = std::thread::scope(|scope| {
                let worker = scope.spawn(|| context.cancellable(|| solve(topology)));
                let layout = PhysicalPlan::new(context, &mut scheduling, workers);
                let plan = worker.join().expect("correlation worker panicked")?;
                Ok::<_, CompileError>((plan, layout?))
            })?;
            layout.import_guards(scheduling.diagram, initial, &mut plan.topology.diagram)?;
            crate::check_resource(
                "joined Boolean nodes",
                plan.topology.diagram.nodes().len(),
                limits.max_witness_nodes,
            )?;
            (plan, layout)
        } else {
            let mut plan = solve(topology)?;
            let layout = PhysicalPlan::new(context, &mut plan.topology, jobs)?;
            (plan, layout)
        };
        let PhysicalPlan {
            mut profiles,
            mut assembly,
            mut boolean,
            reference,
        } = layout;
        context.report_progress(super::CompileStage::Readouts)?;
        let mut bind = |assembly: &mut assembly::Assembly, workers| {
            readouts::lower(
                &mut readout_plan,
                &mut profiles,
                assembly,
                &mut boolean,
                workers,
                context,
            )
        };
        // A shared snapshot freezes quantum placement and membership slots.
        // Ordering waits for the corrected readouts and their dependencies.
        let occupancy = if let Some(workers) = spare_workers {
            let snapshot = assembly.bloq.clone();
            std::thread::scope(|scope| {
                let worker = scope.spawn(move || {
                    context.cancellable(|| {
                        crate::lower::OccupancyPlan::prepare(&snapshot, limits.boolean_limits())
                    })
                });
                bind(&mut assembly, workers)?;
                worker.join().expect("occupancy worker panicked")
            })?
        } else {
            bind(&mut assembly, jobs)?;
            crate::lower::OccupancyPlan::prepare(&assembly.bloq, limits.boolean_limits())?
        };
        let interface = {
            // A local projection includes neighboring lookup/emission context.
            // External cuts belong to the registered source site's own instance.
            let mut instances = HashMap::default();
            for profile in &profiles {
                for source in [
                    crate::lower::ChunkSiteSource::Block(profile.position),
                    crate::lower::ChunkSiteSource::SpatialPort(profile.position),
                ] {
                    let Some(&instance) = profile.projection.sites.get(&source) else {
                        continue;
                    };
                    if assembly.members[instance.0 as usize].guard == DECISION_TRUE
                        && let Some(previous) = instances.insert(source, instance)
                        && previous != instance
                    {
                        return Err(self::assembly(format!(
                            "external source site {source:?} has multiple common instances"
                        )));
                    }
                }
            }
            for port in readout_plan
                .topology
                .source
                .blocks()
                .filter(|block| block.kind().is_port())
            {
                let source = if reference
                    .ports
                    .get(&port.pos())
                    .is_some_and(|port| port.is_spatial())
                {
                    crate::lower::ChunkSiteSource::SpatialPort(port.pos())
                } else {
                    crate::lower::ChunkSiteSource::Block(port.pos())
                };
                if !instances.contains_key(&source) {
                    // WF-7: an external cut needs an always-selected owner.
                    return Err(self::assembly(format!(
                        "external Port at {} has no common physical instance",
                        port.pos()
                    )));
                }
            }
            crate::lower::LogicalInterface::bind(
                &assembly.bloq,
                &reference.graph,
                &instances,
                &reference.ports,
                distance,
            )
        };
        (assembly.bloq, interface, occupancy)
    };
    finish_native(context, started, &graph, bloq, interface, occupancy)
}

struct PhysicalPlan {
    profiles: Vec<assembly::Profile>,
    assembly: assembly::Assembly,
    boolean: assembly::BooleanProgram,
    reference: std::sync::Arc<physical::PhysicalGeometry>,
}

impl PhysicalPlan {
    fn new(
        context: &CompileContext,
        topology: &mut GuardedTopology,
        jobs: NonZeroUsize,
    ) -> Result<Self, CompileError> {
        let distance = context.config.code_distance();
        let limits = context.config.certification_limits();
        context.report_progress(super::CompileStage::Placement)?;
        let family = physical::ScheduledFamily::new(topology, context.config)?;
        let mut assembly = assembly::Assembly::new();
        let mut imported = Vec::new();
        context.report_progress(super::CompileStage::Templates)?;
        // Amortize scoped worker startup over the local projections. Bound
        // the number of physical programs awaiting import into the assembly.
        let batch_size = if jobs.get() == 1 {
            1
        } else {
            jobs.get().saturating_mul(32)
        };
        for batch in family.cases.chunks(batch_size) {
            let per_case = NonZeroUsize::new(jobs.get() / batch.len()).unwrap_or(NonZeroUsize::MIN);
            for result in bloq_graph::map_jobs(batch, jobs, |scheduled| {
                physical::PhysicalProjection::new(context, scheduled, &family.t_sides, per_case)
            }) {
                let (physical, program) = result?;
                imported.push(assembly.import(physical, program)?);
            }
        }
        drop(family.cases);
        drop(family.t_sides);
        let mut profiles = Vec::new();
        let selectors = topology.resolves.iter().copied().collect::<HashMap<_, _>>();
        for (position, guard, case) in family.sites {
            profiles.push(assembly.register(
                &imported[case],
                position,
                guard,
                selectors.get(&position).copied(),
                &mut topology.diagram,
            )?);
        }
        drop((imported, selectors));
        assembly.group_walking_choreography(topology)?;
        let mut boolean = assembly.build(topology)?;
        assembly.compose_flows(topology, &mut boolean, limits.max_witness_nodes, distance)?;
        Ok(Self {
            profiles,
            assembly,
            boolean,
            reference: family.reference,
        })
    }

    /// Both workers start with the same variable order, but collections can
    /// renumber all decision handles independently. Import live functions
    /// bottom up, including both polarities and already emitted predicates.
    fn import_guards(
        &mut self,
        source: bloq_utils::boolean::BooleanDecisionDiagram,
        initial: usize,
        target: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<(), CompileError> {
        let mut values = std::mem::take(&mut self.boolean.values)
            .into_iter()
            .collect::<Vec<_>>();
        let roots = values
            .iter_mut()
            .map(|(guard, _)| guard)
            .chain(self.profiles.iter_mut().map(|profile| &mut profile.guard))
            .chain(self.assembly.decisions_mut())
            .collect::<Vec<_>>();
        import_decisions(source, initial, target, roots)?;
        self.boolean.values = values.into_iter().collect();
        Ok(())
    }
}

/// Each worker inherits the same variable order. Only live signed functions
/// cross the join. Account for each independent traversal and the common
/// prefix once, even when either worker collected its arena.
fn import_decisions(
    mut source: bloq_utils::boolean::BooleanDecisionDiagram,
    initial: usize,
    target: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    mut roots: Vec<&mut bloq_utils::boolean::DecisionId>,
) -> Result<(), CompileError> {
    use bloq_utils::boolean::{DECISION_FALSE, DECISION_TRUE};
    target.charge(
        (source.steps() - initial)
            .saturating_add(source.nodes().len().saturating_mul(2))
            .saturating_add(roots.len().saturating_mul(2)),
    )?;
    source.collect_garbage(roots.iter_mut().map(|guard| &mut **guard));
    let mut remap = vec![DECISION_FALSE, DECISION_TRUE];
    for node in source.nodes() {
        let value = target.make_node(node.variable, remap[node.low.0], remap[node.high.0])?;
        remap.extend([value, !value]);
    }
    for guard in roots {
        *guard = remap[guard.0];
    }
    Ok(())
}

fn finish_native(
    context: &CompileContext,
    started: web_time::Instant,
    graph: &BlockGraph,
    mut bloq: Bloq,
    interface: crate::lower::LogicalInterface,
    occupancy: crate::lower::OccupancyPlan,
) -> Result<CompileArtifacts, CompileError> {
    context.report_progress(super::CompileStage::Optimization)?;
    let limits = context.config.certification_limits();
    let distance = context.config.code_distance();
    crate::lower::finish_program(
        &mut bloq,
        bloq_ir::lowering::ReadoutWiring::optimize_assembled,
        interface,
        occupancy,
        limits.boolean_limits(),
    )?;
    bloq.insert_metadata(super::CODE_DISTANCE_METADATA_KEY, distance);
    bloq.insert_metadata(super::CONVENTION_METADATA_KEY, "fixed-bulk".to_owned());
    crate::lower::validate_bloq_qubit_layout_with_limits(&bloq, graph, limits.boolean_limits())?;
    Ok(CompileArtifacts {
        bloq,
        warnings: super::closing_round_warnings(graph, distance),
        compile_duration: started.elapsed(),
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct InstanceKey {
    template: TemplateId,
    offset: glam::IVec2,
    provenance: InstanceProvenance,
    lexical: Option<String>,
}

struct Stage {
    member: usize,
    provenance: NodeProvenance,
    timeline: Option<QuantumTimeline>,
}

fn has_quantum(node: &BloqNode) -> bool {
    node.try_quantum().is_some()
        || node.try_region().is_some_and(|region| {
            region
                .bodies()
                .any(|(_, body)| body.nodes().any(|(_, node)| has_quantum(node)))
        })
}

// T region wrappers have no provenance. Their physical
// children do: use those source sites, never a projection's allocation order,
// to namespace the unchanged body's instances and observable ids.
fn physical_region_key(node: &BloqNode) -> Option<String> {
    if let Some(key) = node.stable_key() {
        return Some(key.to_string());
    }
    let region = node.try_region()?;
    let mut sites = BTreeSet::new();
    for (arm, body) in region.bodies() {
        for (_, child) in body.nodes().filter(|(_, child)| has_quantum(child)) {
            sites.insert(format!("{arm:?}/{}", physical_region_key(child)?));
        }
    }
    (!sites.is_empty()).then(|| format!("region {sites:?}"))
}

fn merge_provenance(
    target: &mut NodeProvenance,
    added: &NodeProvenance,
) -> Result<(), CompileError> {
    match (&mut *target, added) {
        (
            NodeProvenance::BlockComponent { members },
            NodeProvenance::BlockComponent { members: added },
        ) => {
            members.extend(added);
            members.sort_unstable();
            members.dedup();
        }
        (NodeProvenance::BlockComponent { members }, _) if members.is_empty() => {
            *target = added.clone()
        }
        (current, other) if current == other => {}
        _ => {
            return Err(assembly(
                "one shared member belongs to different temporal stages",
            ));
        }
    }
    Ok(())
}

fn remap_edge(edge: &mut BloqEdge, templates: &HashMap<TemplateId, TemplateId>) {
    if let BloqEdge::Quantum(quantum) = edge {
        for seam in &mut quantum.pipes {
            if let Some(padding) = &mut seam.padding {
                padding.one_round = templates[&padding.one_round];
                padding.looped = templates[&padding.looped];
            }
        }
    }
}

fn remap_node(
    node: &mut BloqNode,
    templates: &HashMap<TemplateId, TemplateId>,
    instances: &HashMap<TemplateInstanceId, TemplateInstanceId>,
) {
    let measurement = |mut term: InstanceMeasurement| {
        term.instance = instances[&term.instance];
        term
    };
    match &mut node.kind {
        BloqNodeKind::Quantum(_) => {
            let quantum = node.expect_quantum_mut();
            for instance in &mut quantum.instances {
                instance.id = instances[&instance.id];
                instance.template_id = templates[&instance.template_id];
            }
            for detector in &mut quantum.detectors {
                detector.parity = detector.parity.clone().map_measurements(measurement);
            }
            for restart in &mut quantum.restarts {
                restart.parity = restart.parity.clone().map_measurements(measurement);
            }
        }
        BloqNodeKind::Classical(data) => {
            if data.measurements().is_empty() && data.operators().is_empty() {
                return;
            }
            let (measurements, operators): (&mut [_], &mut [_]) =
                match std::sync::Arc::make_mut(data) {
                    ClassicalNode::Observable {
                        measurements,
                        operators,
                        ..
                    } => (measurements, operators),
                    _ => unreachable!("only physical readout payloads are remapped"),
                };
            for term in measurements {
                *term = measurement(*term);
            }
            for operator in operators {
                operator.instance = instances[&operator.instance];
            }
        }
        BloqNodeKind::Region(region) => {
            for (_, body) in region.bodies_mut() {
                let ids = body.node_ids().collect::<Vec<_>>();
                for id in ids {
                    remap_node(body.node_mut(id).expect("body node"), templates, instances);
                }
                body.for_each_edge_mut(|edge| remap_edge(edge, templates));
            }
        }
    }
}

fn registration(
    bloq: &mut Bloq,
    node: BloqNodeId,
    guard: BloqNodeId,
) -> Result<&mut QuantumGuard, CompileError> {
    let slot = if let Some(input) = bloq
        .top()
        .value_inputs(node)
        .find(|input| input.producer == guard)
    {
        input.slot
    } else {
        let count = crate::add_resource(
            "quantum activation slots",
            bloq.top().value_inputs(node).count(),
            1,
            u32::MAX as usize,
        )?;
        let slot = (count - 1) as u32;
        bloq.add_edge(guard, node, BloqEdge::value(slot));
        slot
    };
    let quantum = bloq
        .node_mut(node)
        .expect("registry node")
        .expect_quantum_mut();
    let index = quantum
        .guards
        .iter()
        .position(|entry| entry.input == slot)
        .unwrap_or_else(|| {
            quantum.guards.push(QuantumGuard {
                input: slot,
                ..Default::default()
            });
            quantum.guards.len() - 1
        });
    Ok(&mut quantum.guards[index])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branch_allocation_and_worker_count_preserve_binary_ir() {
        let program = |reversed| {
            // The two caps share a host. Allocate their guard functions in
            // opposite orders without changing the branch or outcome order.
            let mut aliases = ["left = a ^ c", "right = b & c"];
            if reversed {
                aliases.reverse();
            }
            BlockGraph::from_text(&format!(
                "BLOG 1.0
module main {{
  0: XZX [0,0,0]
  1: ZXZ [-1,3,-1]
  2: ZXZ [1,3,-1]
  3: ZXZ [3,3,-1]
  4: ZXZ [-1,2,-1]
  5: ZXZ [1,2,-1]
  branch west {{
    false {{
      6: ZXZ [-1,2,0]
      4 -> 6
    }}
    true {{
      7: ZXZ [-1,2,0]
      8: Y [-1,0,0]
      4 -> 7
      0 -> 8
    }}
  }}
  branch east {{
    false {{
      9: ZXZ [1,2,0]
      5 -> 9
    }}
    true {{
      10: ZXZ [1,2,0]
      11: Y [1,0,0]
      5 -> 10
      0 -> 11
    }}
  }}
  a = measure 1
  b = measure 2
  c = measure 3
  {}
  resolve west if left
  resolve east if right
}}",
                aliases.join("\n  ")
            ))
            .unwrap()
        };
        let forward = program(false);
        let reverse = program(true);
        let defaults = bloq_graph::ModuleCertificationLimits::DEFAULT;
        let guard_order = |program: &BlockGraph| {
            let topology = GuardedTopology::new(&program.flatten().unwrap(), defaults).unwrap();
            topology.branches[0].2.cmp(&topology.branches[1].2)
        };
        assert_ne!(guard_order(&forward), guard_order(&reverse));
        let compile = |program, jobs, limits| {
            let config = crate::CompileConfig::new(3).with_certification_limits(limits);
            compile_hierarchy(
                &CompileContext::new(config),
                program,
                NonZeroUsize::new(jobs).unwrap(),
            )
            .map(|artifacts| artifacts.bloq.to_binary())
        };
        let expected = compile(&forward, 1, defaults).unwrap();
        for (label, graph) in [("forward", &forward), ("reverse", &reverse)] {
            // Find the serial budget boundary without freezing a particular
            // implementation's Boolean work count in the fixture.
            let mut tight = bloq_graph::ModuleCertificationLimits {
                max_boolean_nodes: 128,
                max_witness_nodes: 4096,
                ..defaults
            };
            let (mut lo, mut hi) = (0, 100_000);
            while lo < hi {
                tight.max_boolean_steps = usize::midpoint(lo, hi);
                if compile(graph, 1, tight).is_ok() {
                    hi = tight.max_boolean_steps;
                } else {
                    lo = tight.max_boolean_steps + 1;
                }
            }
            tight.max_boolean_steps = lo;
            for limits in [defaults, tight] {
                for jobs in [1, 4] {
                    let actual = compile(graph, jobs, limits).unwrap();
                    assert!(actual == expected, "{label}, jobs={jobs}, {limits:?}");
                }
            }
        }
    }

    #[test]
    fn conditional_external_templates_cannot_silently_drop_logical_cuts() {
        let mut source = include_str!("../../docs/fixtures/conditional_cz_strip.blog")
            .replace("12: ZXZ", "12: XZX");
        for bit in 0..3 {
            source = source.replace(
                &format!("in enable{bit}"),
                &format!(
                    "{}: ZXZ [4, {bit}, -2]\n  enable{bit} = measure {}",
                    80 + bit,
                    80 + bit
                ),
            );
        }
        let program = bloq_graph::lower_blog_graph_ast_deferred(
            &bloq_graph::parse_blog_program_to_ast(&source).unwrap(),
        )
        .unwrap();
        let error = crate::CompileContext::new(crate::CompileConfig::default())
            .compile(&program)
            .unwrap_err();
        assert!(
            matches!(&error, crate::CompileError::BranchAssembly { reason }
                if reason.contains("has no common physical instance")),
            "{error:?}"
        );
    }
}
