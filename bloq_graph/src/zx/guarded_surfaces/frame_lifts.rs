//! Lift a full output interface through an injective causal solve.
//!
//! Splitting off the output directions first leaves the zero-output relation
//! used for causal planning. After the selective fills, the solved named
//! witnesses form a triangular basis of that relation. Clearing their tags
//! in reverse causal order therefore gives the unique terminal lift of each
//! output, with no private kernel left to normalize.

use std::cmp::Reverse;

use bloq_utils::boolean::{
    BooleanDecisionDiagram, BooleanOp, BooleanResourceError, BooleanRow, BooleanRowSpace,
    DECISION_TRUE as ONE,
};
use glam::IVec3;

use super::{GuardedSurfaceSpace, ZXGraph, spatial_axes};
use crate::{BlockGraphError, PortRole};

pub(super) struct TerminalReadouts {
    pub output_axes: Vec<(IVec3, usize, bool)>,
    pub output_rows: Vec<BooleanRow>,
    pub remaining: Vec<BooleanRow>,
}

impl GuardedSurfaceSpace {
    /// A partial output or fill pivot could constrain an exported direction.
    /// In that case retain the authored rank choices of the general planner.
    pub(super) fn lift_output_frames(
        &mut self,
        zx: &ZXGraph,
        basis: &mut Vec<BooleanRow>,
        solved: &[usize],
    ) -> Result<Option<TerminalReadouts>, BlockGraphError> {
        self.topology
            .diagram
            .charge(zx.nodes().len().saturating_add(solved.len()))?;
        if zx
            .nodes()
            .iter()
            .any(|node| node.role == PortRole::Multiplex)
            || solved.len() != self.surfaces.len()
            || solved.iter().zip(&self.surfaces).any(|(&column, surface)| {
                surface.row.active != ONE || surface.row.get(column) != ONE
            })
        {
            return Ok(None);
        }

        // Work from the far end of the long spatial axis. Adjacent rows then
        // tend to transport the same corrections across a module boundary.
        let mut ports = zx.output_ports();
        let [long, short] = spatial_axes(&self.topology.source);
        self.topology.diagram.charge(
            ports
                .len()
                .saturating_mul(ports.len().max(1).ilog2() as usize + 1),
        )?;
        ports.sort_unstable_by_key(|port| (Reverse(port[long]), port.z, port[short]));
        self.charge_row_copy(basis)?;
        let mut kernel = BooleanRowSpace::new(basis.clone(), &mut self.topology.diagram)?;
        let mut outputs = BooleanRowSpace::default();
        let mut output_axes = Vec::new();
        for port in ports {
            for (axis, terms) in self
                .node_components(port.to_array())
                .into_iter()
                .enumerate()
            {
                let pivot = kernel.eliminate_linear(&terms, &mut self.topology.diagram)?;
                if pivot.active != ONE {
                    return Ok(None);
                }
                outputs.push(pivot, &mut self.topology.diagram)?;
                output_axes.push((port, axis, true));
                self.check_terminal_roots(
                    [&mut kernel, &mut outputs],
                    [basis],
                    std::iter::empty(),
                )?;
            }
        }
        for index in 0..self.topology.resolves.len() {
            let terms = self.fill_terms(index)?;
            let pivot = kernel.eliminate_linear(&terms, &mut self.topology.diagram)?;
            if pivot.active != ONE {
                return Ok(None);
            }
            outputs.reduce_linear(&terms, &pivot, &mut self.topology.diagram)?;
            self.check_terminal_roots([&mut kernel, &mut outputs], [basis], std::iter::empty())?;
        }
        drop(kernel);
        basis.clear();

        let mut incident = Vec::new();
        for (index, &column) in solved.iter().enumerate().rev() {
            let pivot = &self.surfaces[index].row;
            let diagram = &mut self.topology.diagram;
            incident.clear();
            outputs.visit_column_rows(column, diagram, |id| incident.push(id))?;
            for (ordinal, &id) in incident.iter().enumerate() {
                cancel_shared_tag(
                    &mut outputs,
                    column,
                    pivot,
                    id,
                    &incident[ordinal + 1..],
                    diagram,
                )?;
            }
            outputs.reduce_column(column, pivot, diagram)?;
            self.check_terminal_roots([&mut outputs], [], std::iter::empty())?;
        }
        Ok(Some(TerminalReadouts {
            output_axes,
            output_rows: outputs.into_rows(&mut self.topology.diagram)?,
            remaining: Vec::new(),
        }))
    }
}

/// A later equation carrying the same tag can cancel it *before* substitution
/// would propagate a long chain of earlier names. Only add later rows into
/// earlier rows, so the raw output basis remains unit upper triangular on
/// every branch. Unmatched tags use the ordinary named pivot.
fn cancel_shared_tag(
    outputs: &mut BooleanRowSpace,
    column: usize,
    pivot: &BooleanRow,
    id: usize,
    later: &[usize],
    diagram: &mut BooleanDecisionDiagram,
) -> Result<(), BooleanResourceError> {
    #[cfg(test)]
    if super::tests::KEEP_OUTPUT_ROWS.get() {
        return Ok(());
    }
    let row = outputs.row(id).expect("indexed output");
    let bit = row.get(column);
    // Avoid exchanging a local dependency for a much larger physical row.
    let limit = row
        .terms()
        .len()
        .saturating_mul(2)
        .saturating_add(pivot.terms().len());
    for &other in later {
        diagram.charge(1)?;
        let candidate = outputs.row(other).expect("indexed output");
        if candidate.terms().len() > limit {
            continue;
        }
        diagram.charge(candidate.terms().len().max(1).ilog2() as usize + 1)?;
        let available = candidate.get(column);
        let factor = if bit == available {
            ONE
        } else if available == ONE {
            bit
        } else {
            let factor = diagram.constrain(bit, available)?;
            if diagram.apply(BooleanOp::And, available, factor)? != bit {
                continue;
            }
            factor
        };
        let mut row = outputs.take(id, diagram)?.expect("indexed output");
        row.xor_scaled(outputs.row(other).expect("later output"), factor, diagram)?;
        outputs.replace(id, row, diagram)?;
        break;
    }
    Ok(())
}
