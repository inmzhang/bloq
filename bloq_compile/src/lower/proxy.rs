//! Pinned Clifford oracle: preserve the supplied public rows and omit actions.

use bloq_graph::{RuntimeStabilizerBasis, StabilizerGenerators, StabilizerRowKind};
use bloq_ir::{Basis, Bloq, BloqEdge, BloqNode, ClassicalNode, NodeProvenance};

use super::FrameExprBuilder;
use super::observable::{
    materialize_observable_nodes, resolve_observables, stabilizer_support_positions,
};
use super::{LocalSurfaceContext, PhysicalInput, PhysicalPlacements, PhysicalProgram, PlacedPlan};
use crate::{CompileError, check_resource};

pub(crate) fn lower_clifford_proxy(
    input: PhysicalInput<'_>,
    stabilizers: &StabilizerGenerators,
    limits: bloq_utils::boolean::BooleanLimits,
) -> Result<Bloq, CompileError> {
    check_resource(
        "readout IDs",
        stabilizers.generators.len(),
        u32::MAX as usize,
    )?;
    let mut placed = PlacedPlan::new(input)?;
    placed.compose_detectors()?;
    let rows = resolve_observables(stabilizers, &placed.context())?;
    let PhysicalProgram {
        mut bloq,
        placements,
        node_map,
    } = placed.emit(stabilizers.generators.len() as u32)?;
    debug_assert!(
        placements.selectives.is_empty(),
        "proxy selectives are pinned"
    );
    let materialized = materialize_observable_nodes(rows, &mut bloq, &node_map);
    emit_frames(input, stabilizers, &placements, &materialized, &mut bloq)?;
    let interface = super::LogicalInterface::bind(
        &bloq,
        input.graph,
        &placements.instances,
        input.ports,
        input.layout.distance(),
    );
    drop((materialized, placements, node_map));
    let occupancy = super::OccupancyPlan::prepare(&bloq, limits)?;
    super::finish_program(&mut bloq, Bloq::optimize, interface, occupancy, limits)?;
    super::validate_bloq_qubit_layout_with_limits(&bloq, input.graph, limits)?;
    Ok(bloq)
}

/// The proxy retains its pinned public basis for distance tests. Complete
/// surfaces still supply private parity, including rows with no public member.
fn emit_frames(
    input: PhysicalInput<'_>,
    stabilizers: &StabilizerGenerators,
    placements: &PhysicalPlacements,
    materialized: &[bloq_ir::BloqNodeId],
    bloq: &mut Bloq,
) -> Result<(), CompileError> {
    let outputs = stabilizers.zx_graph.output_ports();
    let (rows, surfaces): (Vec<_>, Vec<_>) = RuntimeStabilizerBasis::from_generators(stabilizers)
        .with_t_nodes_as_ports()
        .into_output_correction_surfaces(&outputs)?
        .into_iter()
        .unzip();
    let correction = bloq_graph::solve_output_correction_symbolic(&outputs, &rows)?;
    let pipe_templates = input
        .plan
        .graph()
        .node_weights()
        .filter_map(|node| {
            let NodeProvenance::TemporalPipe { pipe } = node.provenance else {
                return None;
            };
            node.template
                .map(|template| (pipe, input.temporal_templates[&template]))
        })
        .collect();
    let context = LocalSurfaceContext {
        graph: input.graph,
        compiled: input.compiled,
        ports: input.ports,
        port_templates: input.port_templates,
        wall_templates: input.wall_templates,
        pipe_templates: &pipe_templates,
        pool: input.template_pool,
        instances: &placements.instances,
        selectives: &placements.selectives,
        layout: input.layout,
    };
    let owners = PhysicalPlacements::instance_owners(bloq.top());
    let mut terms = Vec::with_capacity(rows.len());
    for (index, (row, surface)) in rows.iter().zip(surfaces).enumerate() {
        let positions = stabilizer_support_positions(&surface, |_| true);
        let resolved = context.resolve(
            &positions,
            &surface,
            None,
            &StabilizerRowKind::Logical,
            index as u32,
            None,
        )?;
        let sign = resolved.effective_sign(false);
        let records = resolved.measurements;
        let predecessors = records
            .iter()
            .map(|record| owners[&record.instance])
            .collect::<crate::FxSet<_>>();
        let parity = bloq.add_node(BloqNode::classical(ClassicalNode::observable_fragment(
            records,
            vec![],
        )));
        for owner in predecessors {
            bloq.add_edge(owner, parity, BloqEdge::Order);
        }
        for (slot, &ordinal) in row.readout_ordinals.iter().enumerate() {
            bloq.add_edge(materialized[ordinal], parity, BloqEdge::flip(slot as u32));
        }
        terms.push((parity, sign));
    }
    for pair in correction.frames() {
        for (basis, rows) in [(Basis::X, &pair.x), (Basis::Z, &pair.z)] {
            let mut frame = FrameExprBuilder::new(bloq, pair.output, basis);
            for &row in rows {
                let (input, sign) = terms[row];
                frame.add(bloq, input, sign);
            }
            frame.finish(bloq, None);
        }
    }
    Ok(())
}
