//! Deterministic raw-moment alignment shared by circuit emitters and viewers.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use bloq_circuit::Op;
use glam::IVec2;
use thiserror::Error;

use crate::detslice::op_moment_kind;
use crate::{
    BloqEdge, BloqNodeId, CycleDetected, FxMap, FxSet, MomentKind, MomentSegment, NodeProvenance,
    QuantumTimeline, SubGraph,
};

/// One node's raw moments and whole-circuit qubit footprint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MomentLane {
    /// Node that owns this lane.
    pub node: BloqNodeId,
    /// Node-local moment kinds, with `None` for idle slots.
    pub moments: Vec<Option<MomentKind>>,
    /// Physical qubits occupied by the lane.
    pub qubits: Vec<IVec2>,
}

fn aligned_intervals(ops: &[Op]) -> Result<impl Iterator<Item = &[Op]>, MomentAlignmentError> {
    let (mut visible, mut correction) = (false, false);
    for op in ops {
        let unsupported = match op {
            Op::Measure {
                flip_probability, ..
            } if *flip_probability != 0.0 => Some("measurement flip probability"),
            Op::Gate { .. } | Op::Measure { .. } | Op::MPP { .. } => {
                visible = true;
                None
            }
            Op::ConditionalPauli(ops) => {
                correction |= !ops.is_empty();
                None
            }
            Op::Depolarize1 { .. } => Some("DEPOLARIZE1"),
            Op::Depolarize2 { .. } => Some("DEPOLARIZE2"),
            Op::PauliError { .. } => Some("Pauli error"),
            Op::Repeat { .. } => Some("REPEAT"),
            Op::Tick => None,
        };
        if let Some(operation) = unsupported {
            return Err(MomentAlignmentError::UnsupportedCircuitOperation { operation });
        }
    }
    if correction && !visible {
        return Err(MomentAlignmentError::UnsupportedCircuitOperation {
            operation: "conditional Pauli without a visible operation",
        });
    }
    // A tick closes exactly one interval and never opens a trailing idle.
    Ok(ops
        .split_inclusive(|op| matches!(op, Op::Tick))
        .map(|interval| interval.strip_suffix(&[Op::Tick]).unwrap_or(interval)))
}

/// Check the same alignment constraints as [`aligned_moment_segments`] and
/// visit the visible runs without copying gate, measurement or MPP operands.
///
/// # Errors
///
/// Returns [`MomentAlignmentError::UnsupportedCircuitOperation`] for unsupported operations.
pub fn aligned_moment_kinds(
    ops: &[Op],
) -> Result<impl Iterator<Item = MomentKind>, MomentAlignmentError> {
    Ok(aligned_intervals(ops)?.flat_map(|interval| {
        let mut last = None;
        interval
            .iter()
            .filter_map(op_moment_kind)
            .filter(move |&kind| last.replace(kind) != Some(kind))
    }))
}

/// Split a straight-line circuit into alignable kind buckets and idle gaps.
///
/// A tick closes the preceding interval; it does not open a trailing empty
/// interval. Mixed intervals become consecutive same-kind runs, while a leading
/// or between-ticks empty interval is retained as `None`. Measurement-controlled
/// corrections stay in source order inside the adjacent visible runs, matching
/// [`crate::moment_segments`]; they do not add visible moments. A correction-only
/// interval retains an idle slot and carries its corrections to the next run
/// (or the last run if trailing). Correction-only circuits have no such anchor
/// and are rejected.
///
/// # Errors
///
/// Returns [`MomentAlignmentError::UnsupportedCircuitOperation`] for an
/// operation that cannot be represented as an aligned moment.
pub fn aligned_moment_segments(
    ops: &[Op],
) -> Result<Vec<Option<MomentSegment>>, MomentAlignmentError> {
    let mut slots = Vec::new();
    let mut segmenter = crate::MomentSegmenter::default();
    for interval in aligned_intervals(ops)? {
        let segments = segmenter.extend(interval);
        if segments.is_empty() {
            slots.push(None);
        } else {
            slots.extend(segments.into_iter().map(Some));
        }
    }
    if let Some(last) = slots.iter_mut().rev().find_map(Option::as_mut) {
        segmenter.finish(std::slice::from_mut(last));
    }
    Ok(slots)
}

/// One node-local moment placed into an aligned slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AlignedMomentRef {
    /// Node that owns the moment.
    pub node: BloqNodeId,
    /// Node-local moment index.
    pub moment: usize,
}

/// Concurrent compatible moments. `None` is a real idle slot.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AlignedSlot {
    /// Shared moment kind, or `None` for an idle slot.
    pub kind: Option<MomentKind>,
    /// Node-local moments placed in this slot.
    pub entries: Vec<AlignedMomentRef>,
}

/// Serial aligned slots projected onto one doubled-z display layer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AlignedLayer {
    /// Doubled-z display layer.
    pub layer: i64,
    /// Serial slots within the layer.
    pub slots: Vec<AlignedSlot>,
}

/// Why raw node moments could not be aligned against their graph level.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum MomentAlignmentError {
    /// The graph has no causal order.
    #[error("{0}")]
    Cycle(#[from] CycleDetected),
    /// A lane names no live node in this graph level.
    #[error("moment lane references missing node {node:?}")]
    UnknownNode {
        /// Missing node id.
        node: BloqNodeId,
    },
    /// Only quantum nodes own physical moments.
    #[error("moment lane references non-quantum node {node:?}")]
    NonQuantumNode {
        /// Non-quantum node id.
        node: BloqNodeId,
    },
    /// A node has exactly one raw moment lane.
    #[error("moment lanes contain duplicate node {node:?}")]
    DuplicateLane {
        /// Duplicated node id.
        node: BloqNodeId,
    },
    /// Hand-built timeline metadata violates its cumulative-layer contract.
    #[error("node {node:?} has invalid quantum timeline metadata")]
    InvalidTimeline {
        /// Node with invalid timeline metadata.
        node: BloqNodeId,
    },
    /// Timeline cuts count logical rounds, so the descriptor count must agree.
    #[error(
        "node {node:?} timeline ends at round {expected}, but its moments mark {actual} round ends"
    )]
    TimelineRoundCountMismatch {
        /// Affected node.
        node: BloqNodeId,
        /// Round count declared by the timeline.
        expected: u32,
        /// Round count found in the moments.
        actual: usize,
    },
    /// The circuit operation cannot be represented by aligned kind buckets.
    #[error("moment alignment does not support circuit operation {operation}")]
    UnsupportedCircuitOperation {
        /// Unsupported operation name.
        operation: &'static str,
    },
    /// Layer-major emission would start a dependent node before its source ends.
    #[error(
        "node {predecessor:?} ends on aligned layer {predecessor_layer}, after dependent node {dependent:?} starts on layer {dependent_layer}"
    )]
    LayerOrderConflict {
        /// Earlier causal node.
        predecessor: BloqNodeId,
        /// Dependent node scheduled too early.
        dependent: BloqNodeId,
        /// Final predecessor layer.
        predecessor_layer: i64,
        /// Initial dependent layer.
        dependent_layer: i64,
    },
    /// The pairwise dynamic-programming table is deliberately bounded.
    #[error("moment alignment pair is too large ({left_moments} by {right_moments} moments)")]
    AlignmentTooLarge {
        /// Left sequence length.
        left_moments: usize,
        /// Right sequence length.
        right_moments: usize,
    },
}

#[derive(PartialEq)]
enum Anchor {
    Start,
    End,
}

struct LaneSlice {
    node: BloqNodeId,
    moments: Arc<Vec<Option<MomentKind>>>,
    range: Range<usize>,
    qubits: Arc<FxSet<IVec2>>,
    anchor: Anchor,
    rank: usize,
}

impl LaneSlice {
    fn len(&self) -> usize {
        self.range.len()
    }

    fn slots(&self) -> Vec<AlignedSlot> {
        self.moments[self.range.clone()]
            .iter()
            .enumerate()
            .map(|(offset, moment)| AlignedSlot {
                kind: *moment,
                entries: vec![AlignedMomentRef {
                    node: self.node,
                    moment: self.range.start + offset,
                }],
            })
            .collect()
    }
}

/// Align raw node moments into deterministic concurrent layer batches.
///
/// Timeline-bearing nodes are cut after the cumulative logical-round ends in
/// [`QuantumTimeline::layer_round_ends`]. Nodes without a timeline stay whole
/// at [`crate::BloqNode::layer`], except a temporal-Hadamard seam (and seam
/// waits beside it), which is displayed on its lower/source block layer.
/// Within a layer, qubit overlap or causal reachability forces separate serial
/// batches; compatible lanes in one batch fold by decreasing length, using a
/// shortest-common-supersequence alignment for each pair of moment-kind
/// sequences.
///
/// # Errors
///
/// Returns [`MomentAlignmentError`] for invalid lanes, timelines, graph order,
/// unsupported operations, or an alignment that exceeds its work bound.
///
/// # Panics
///
/// Panics only if a validated timeline index cannot fit the signed layer type.
pub fn align_moment_lanes(
    graph: &SubGraph,
    lanes: Vec<MomentLane>,
) -> Result<Vec<AlignedLayer>, MomentAlignmentError> {
    align_lanes(graph, lanes, false)
}

/// Align streams for causal execution, where source layers are hints.
///
/// Shift a lane as a unit when a predecessor ends above its first visible
/// layer. The returned layers group compatible moments, not release times.
/// The executor must still observe all dependencies and qubit reservations.
/// Use [`align_moment_lanes`] for fixed-layer emission.
///
/// # Errors
///
/// Returns the same lane, timeline, cycle and size errors as [`align_moment_lanes`].
pub fn align_causal_moment_lanes(
    graph: &SubGraph,
    lanes: Vec<MomentLane>,
) -> Result<Vec<AlignedLayer>, MomentAlignmentError> {
    align_lanes(graph, lanes, true)
}

fn align_lanes(
    graph: &SubGraph,
    lanes: Vec<MomentLane>,
    causal: bool,
) -> Result<Vec<AlignedLayer>, MomentAlignmentError> {
    let order = graph.deterministic_emit_order()?;
    let ranks: FxMap<_, _> = order
        .iter()
        .copied()
        .enumerate()
        .map(|(rank, node)| (node, rank))
        .collect();
    let mut seen = FxSet::default();
    let mut slices: Vec<Vec<(i64, LaneSlice)>> = (0..order.len()).map(|_| Vec::new()).collect();
    let hadamard_source_layers: FxSet<_> = graph
        .nodes()
        .filter_map(|(_, node)| match node.provenance {
            NodeProvenance::TemporalPipe { pipe } if pipe.hadamard => {
                Some(pipe.src.z.min(pipe.dst.z))
            }
            _ => None,
        })
        .collect();

    for lane in lanes {
        if !seen.insert(lane.node) {
            return Err(MomentAlignmentError::DuplicateLane { node: lane.node });
        }
        let node = graph
            .node(lane.node)
            .ok_or(MomentAlignmentError::UnknownNode { node: lane.node })?;
        let quantum = node
            .try_quantum()
            .ok_or(MomentAlignmentError::NonQuantumNode { node: lane.node })?;
        let incoming = graph
            .incoming(lane.node)
            .any(|edge| matches!(edge.edge, BloqEdge::Quantum(_)));
        let outgoing = graph
            .outgoing(lane.node)
            .any(|edge| matches!(edge.edge, BloqEdge::Quantum(_)));
        let moments = Arc::new(lane.moments);
        let qubits = Arc::new(lane.qubits.into_iter().collect());
        let rank = ranks[&lane.node];
        let base_layer = match node.provenance {
            NodeProvenance::TemporalPipe { pipe } | NodeProvenance::MemoryPadding { pipe, .. }
                if hadamard_source_layers.contains(&pipe.src.z.min(pipe.dst.z)) =>
            {
                2 * i64::from(pipe.src.z.min(pipe.dst.z))
            }
            _ => node.layer(),
        };

        match &quantum.timeline {
            Some(timeline) => {
                if !crate::validation::valid_quantum_timeline(timeline, &node.provenance) {
                    return Err(MomentAlignmentError::InvalidTimeline { node: lane.node });
                }
                let ranges = timeline_ranges(lane.node, &moments, timeline)?;
                let count = ranges.len();
                for (index, range) in ranges.into_iter().enumerate() {
                    let anchor = if index == 0 {
                        if incoming { Anchor::Start } else { Anchor::End }
                    } else if index + 1 == count && (!incoming || outgoing) {
                        Anchor::End
                    } else {
                        Anchor::Start
                    };
                    let offset = i64::try_from(index)
                        .expect("validated timeline span fits the source z range");
                    let layer = base_layer + 2 * offset;
                    slices[rank].push((
                        layer,
                        LaneSlice {
                            node: lane.node,
                            moments: Arc::clone(&moments),
                            range,
                            qubits: Arc::clone(&qubits),
                            anchor,
                            rank,
                        },
                    ));
                }
            }
            None => {
                let moment_count = moments.len();
                slices[rank].push((
                    base_layer,
                    LaneSlice {
                        node: lane.node,
                        moments,
                        range: 0..moment_count,
                        qubits,
                        anchor: if incoming { Anchor::Start } else { Anchor::End },
                        rank,
                    },
                ));
            }
        }
    }

    if causal {
        // Carry the last visible layer across classical, guarded and empty
        // nodes as well. The ordinary batching pass orders ties and still
        // validates every reachable source/reader pair.
        let mut ends = vec![i64::MIN; order.len()];
        for (rank, &node) in order.iter().enumerate() {
            let ready = graph
                .incoming(node)
                .map(|edge| ends[ranks[&edge.source]])
                .max()
                .unwrap_or(i64::MIN);
            ends[rank] = ready;
            let lane = &mut slices[rank];
            if let Some(&(first, _)) = lane.iter().find(|(_, s)| !s.range.is_empty())
                && first < ready
            {
                for (layer, _) in &mut *lane {
                    *layer = ready
                        .checked_add(*layer - first)
                        .ok_or(MomentAlignmentError::InvalidTimeline { node })?;
                }
            }
            if let Some(&(last, _)) = lane.iter().rfind(|(_, s)| !s.range.is_empty()) {
                ends[rank] = last;
            }
        }
    }
    let layers = partition_batches(graph, &order, &ranks, slices)?;
    layers
        .into_iter()
        .map(|(layer, batches)| {
            let mut slots = Vec::new();
            for batch in batches.lanes {
                slots.extend(align_batch(batch)?);
            }
            Ok(AlignedLayer { layer, slots })
        })
        .collect()
}

fn timeline_ranges(
    node: BloqNodeId,
    moments: &[Option<MomentKind>],
    timeline: &QuantumTimeline,
) -> Result<Vec<Range<usize>>, MomentAlignmentError> {
    let ends = &timeline.layer_round_ends;
    let round_ends: Vec<_> = moments
        .iter()
        .enumerate()
        .filter_map(|(index, &kind)| (kind == Some(MomentKind::Measurement)).then_some(index + 1))
        .collect();
    let expected = *ends.last().expect("timeline was validated");
    if round_ends.len() != expected as usize {
        return Err(MomentAlignmentError::TimelineRoundCountMismatch {
            node,
            expected,
            actual: round_ends.len(),
        });
    }

    let mut start = 0;
    let mut ranges = Vec::with_capacity(ends.len());
    for &end in &ends[..ends.len() - 1] {
        let cut = if end == 0 {
            0
        } else {
            round_ends[end as usize - 1]
        };
        ranges.push(start..cut);
        start = cut;
    }
    ranges.push(start..moments.len());
    Ok(ranges)
}

#[derive(Default)]
struct LayerBatches {
    lanes: Vec<Vec<LaneSlice>>,
    next_qubit_batch: FxMap<IVec2, usize>,
}

fn partition_batches(
    graph: &SubGraph,
    order: &[BloqNodeId],
    ranks: &FxMap<BloqNodeId, usize>,
    slices: Vec<Vec<(i64, LaneSlice)>>,
) -> Result<BTreeMap<i64, LayerBatches>, MomentAlignmentError> {
    // A node must finish no later than its earliest reachable reader. Empty
    // slices participate in batching, but never extend the causal interval.
    let mut earliest = vec![i64::MAX; order.len()];
    let mut active = vec![i64::MAX; order.len()];
    let mut conflict = None;
    for (rank, &node) in order.iter().enumerate().rev() {
        for edge in graph.outgoing(node) {
            let to = ranks[&edge.target];
            earliest[rank] = earliest[rank].min(earliest[to]);
            active[rank] = active[rank].min(active[to]);
        }
        if let Some((layer, _)) = slices[rank].first() {
            earliest[rank] = earliest[rank].min(*layer);
        }
        let mut visible = slices[rank]
            .iter()
            .filter(|(_, slice)| !slice.range.is_empty());
        if let Some(&(first, _)) = visible.next() {
            let last = visible.next_back().map_or(first, |&(layer, _)| layer);
            if last > active[rank] {
                conflict = Some((rank, last));
            }
            active[rank] = active[rank].min(first);
        }
    }
    // Recover the original diagnostic in topological source/target order
    // only on failure. The earliest layer need not be the first target.
    if let Some((source, predecessor_layer)) = conflict {
        let mut reached = FxSet::from_iter([order[source]]);
        for (rank, &dependent) in order.iter().enumerate().skip(source + 1) {
            if graph
                .incoming(dependent)
                .any(|edge| reached.contains(&edge.source))
            {
                if let Some(&(dependent_layer, _)) = slices[rank]
                    .iter()
                    .find(|(_, slice)| !slice.range.is_empty())
                    && dependent_layer < predecessor_layer
                {
                    return Err(MomentAlignmentError::LayerOrderConflict {
                        predecessor: order[source],
                        dependent,
                        predecessor_layer,
                        dependent_layer,
                    });
                }
                reached.insert(dependent);
            }
        }
        unreachable!("the minimum layer has a reachable witness");
    }
    drop(active);

    // Carry only layer frontiers that a descendant can still use. For
    // nonempty lanes only their last layer can overlap a successor. Keeping
    // the sparse exceptions handles zero-round slices without a V × layers table.
    let mut layers = BTreeMap::<i64, LayerBatches>::new();
    let mut pending = vec![FxMap::<i64, usize>::default(); order.len()];
    for (rank, lanes) in slices.into_iter().enumerate() {
        let mut next = std::mem::take(&mut pending[rank]);
        for (layer, lane) in lanes {
            let batches = layers.entry(layer).or_default();
            let minimum = next.entry(layer).or_default();
            for qubit in lane.qubits.iter() {
                if let Some(&batch) = batches.next_qubit_batch.get(qubit) {
                    *minimum = (*minimum).max(batch);
                }
            }
            if *minimum == batches.lanes.len() {
                batches.lanes.push(Vec::new());
            }
            for &qubit in lane.qubits.iter() {
                batches.next_qubit_batch.insert(qubit, *minimum + 1);
            }
            batches.lanes[*minimum].push(lane);
            *minimum += 1;
        }
        for edge in graph.outgoing(order[rank]) {
            let to = ranks[&edge.target];
            for (&layer, &batch) in &next {
                if layer >= earliest[to] {
                    let required = pending[to].entry(layer).or_default();
                    *required = (*required).max(batch);
                }
            }
        }
    }
    Ok(layers)
}

fn align_batch(mut slices: Vec<LaneSlice>) -> Result<Vec<AlignedSlot>, MomentAlignmentError> {
    slices.sort_unstable_by_key(|slice| (Reverse(slice.len()), slice.rank));
    let mut slices = slices.into_iter();
    let first = slices.next().expect("a batch has at least one lane");
    let mut slots = first.slots();
    for slice in slices {
        let mut lane = slice.slots();
        if slice.anchor == Anchor::End {
            slots.reverse();
            lane.reverse();
            slots = align_from_start(slots, lane)?;
            slots.reverse();
        } else {
            slots = align_from_start(slots, lane)?;
        }
    }
    for slot in &mut slots {
        slot.entries
            .sort_unstable_by_key(|entry| (entry.node, entry.moment));
    }
    Ok(slots)
}

fn align_from_start(
    mut left: Vec<AlignedSlot>,
    right: Vec<AlignedSlot>,
) -> Result<Vec<AlignedSlot>, MomentAlignmentError> {
    // Repeated memory lanes often differ only in their number of rounds.
    // If right embeds in left, len(left) is optimal. Matching the earliest
    // compatible slot leaves the largest possible suffix and agrees with
    // the diagonal-first tie rule below. No DP table is needed in this case.
    let mut available = left.iter();
    if right.len() <= left.len()
        && right
            .iter()
            .all(|b| available.any(|a| compatible(a.kind, b.kind)))
    {
        let mut slots = left.iter_mut();
        for other in right {
            let slot = slots
                .find(|a| compatible(a.kind, other.kind))
                .expect("the lane embeds");
            slot.kind = slot.kind.or(other.kind);
            slot.entries.extend(other.entries);
        }
        return Ok(left);
    }
    const MAX_ALIGNMENT_CELLS: usize = 4 * 1024 * 1024;
    let width = right
        .len()
        .checked_add(1)
        .ok_or(MomentAlignmentError::AlignmentTooLarge {
            left_moments: left.len(),
            right_moments: right.len(),
        })?;
    let cells = left
        .len()
        .checked_add(1)
        .and_then(|height| height.checked_mul(width))
        .filter(|&cells| cells <= MAX_ALIGNMENT_CELLS)
        .ok_or(MomentAlignmentError::AlignmentTooLarge {
            left_moments: left.len(),
            right_moments: right.len(),
        })?;
    // ponytail: pairwise O(n²) DP is bounded to 4M cells; use linear-memory
    // reconstruction only if real compiled lanes hit this ceiling.
    let mut costs = vec![0usize; cells];
    let at = |i: usize, j: usize| i * width + j;
    for i in (0..left.len()).rev() {
        costs[at(i, right.len())] = left.len() - i;
    }
    for j in (0..right.len()).rev() {
        costs[at(left.len(), j)] = right.len() - j;
    }
    for i in (0..left.len()).rev() {
        for j in (0..right.len()).rev() {
            let mut best = costs[at(i + 1, j)].min(costs[at(i, j + 1)]) + 1;
            if compatible(left[i].kind, right[j].kind) {
                best = best.min(costs[at(i + 1, j + 1)] + 1);
            }
            costs[at(i, j)] = best;
        }
    }

    let mut out = Vec::with_capacity(costs[0]);
    let (mut i, mut j) = (0, 0);
    let mut left = left.into_iter().peekable();
    let mut right = right.into_iter().peekable();
    while let (Some(a), Some(b)) = (left.peek(), right.peek()) {
        let best = costs[at(i, j)];
        if compatible(a.kind, b.kind) && costs[at(i + 1, j + 1)] + 1 == best {
            let mut slot = left.next().expect("peeked slot");
            let other = right.next().expect("peeked slot");
            slot.kind = slot.kind.or(other.kind);
            slot.entries.extend(other.entries);
            out.push(slot);
            i += 1;
            j += 1;
        } else if costs[at(i, j + 1)] <= costs[at(i + 1, j)] {
            // On an equal-cost choice, place the new lane first: Start lanes
            // take the earliest optimal match. End lanes run this in reverse.
            out.push(right.next().expect("peeked slot"));
            j += 1;
        } else {
            out.push(left.next().expect("peeked slot"));
            i += 1;
        }
    }
    out.extend(left);
    out.extend(right);
    Ok(out)
}

fn compatible(left: Option<MomentKind>, right: Option<MomentKind>) -> bool {
    left.is_none() || right.is_none() || left == right
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use bloq_circuit::{GateType, PauliBasis};
    use glam::{ivec2, ivec3};

    use super::*;
    use crate::{BloqNode, ClassicalExpr, RegionNode, SourceBlockRef, TemporalPipeRef};

    fn add_node(graph: &mut SubGraph, x: i32, z: i32) -> BloqNodeId {
        graph.add_node(BloqNode::from_members(vec![SourceBlockRef {
            pos: ivec3(x, 0, z),
        }]))
    }

    fn temporal_pipe(x: i32, z: i32, hadamard: bool) -> TemporalPipeRef {
        TemporalPipeRef {
            src: ivec3(x, 0, z),
            dst: ivec3(x, 0, z + 1),
            hadamard,
        }
    }

    fn rounds(count: usize) -> Vec<Option<MomentKind>> {
        (0..count)
            .flat_map(|_| {
                [
                    Some(MomentKind::Reset),
                    Some(MomentKind::Interaction),
                    Some(MomentKind::Measurement),
                ]
            })
            .collect()
    }

    fn lane(node: BloqNodeId, moments: Vec<Option<MomentKind>>, x: i32) -> MomentLane {
        MomentLane {
            node,
            moments,
            qubits: vec![ivec2(x, 0)],
        }
    }

    fn positions(slots: &[AlignedSlot], node: BloqNodeId) -> Vec<usize> {
        slots
            .iter()
            .enumerate()
            .filter_map(|(slot, aligned)| {
                aligned
                    .entries
                    .iter()
                    .any(|entry| entry.node == node)
                    .then_some(slot)
            })
            .collect()
    }

    fn nodes(slot: &AlignedSlot) -> BTreeSet<BloqNodeId> {
        slot.entries.iter().map(|entry| entry.node).collect()
    }

    #[test]
    fn circuit_segments_split_kinds_and_treat_terminal_ticks_as_closures() {
        let reset = Op::Gate {
            gate: GateType::RZ,
            qubits: vec![ivec2(0, 0)],
        };
        let interaction = Op::Gate {
            gate: GateType::CX,
            qubits: vec![ivec2(0, 0), ivec2(1, 0)],
        };

        let segments =
            aligned_moment_segments(&[reset.clone(), interaction, Op::Tick, Op::Tick]).unwrap();

        assert_eq!(segments.len(), 3);
        assert_eq!(segments[0].as_ref().unwrap().kind, MomentKind::Reset);
        assert_eq!(segments[1].as_ref().unwrap().kind, MomentKind::Interaction);
        assert!(segments[2].is_none());
        assert!(aligned_moment_segments(&[]).unwrap().is_empty());
        assert!(aligned_moment_segments(&[Op::Tick]).unwrap()[0].is_none());
        assert_eq!(
            aligned_moment_segments(&[Op::Tick, reset]).unwrap()[1]
                .as_ref()
                .unwrap()
                .kind,
            MomentKind::Reset
        );

        let source_order = aligned_moment_segments(&[
            Op::Gate {
                gate: GateType::H,
                qubits: vec![ivec2(0, 0)],
            },
            Op::Gate {
                gate: GateType::RZ,
                qubits: vec![ivec2(0, 0)],
            },
        ])
        .unwrap();
        assert_eq!(source_order[0].as_ref().unwrap().kind, MomentKind::Rotation);
        assert_eq!(source_order[1].as_ref().unwrap().kind, MomentKind::Reset);

        assert_eq!(
            aligned_moment_segments(&[Op::Depolarize1 {
                probability: 0.01,
                qubits: vec![ivec2(0, 0)],
            }]),
            Err(MomentAlignmentError::UnsupportedCircuitOperation {
                operation: "DEPOLARIZE1",
            })
        );
        assert_eq!(
            aligned_moment_segments(&[Op::Measure {
                basis: PauliBasis::Z,
                qubits: vec![ivec2(0, 0)],
                measurements: vec![0],
                flip_probability: 0.01,
            }]),
            Err(MomentAlignmentError::UnsupportedCircuitOperation {
                operation: "measurement flip probability",
            })
        );
    }

    #[test]
    fn aligned_feedforward_keeps_control_ids_order_and_tracker_moments() {
        let measure = Op::Measure {
            basis: PauliBasis::Z,
            qubits: vec![ivec2(0, 0)],
            measurements: vec![7],
            flip_probability: 0.0,
        };
        let correction = Op::ConditionalPauli(vec![bloq_circuit::ConditionalCorrection {
            pauli: PauliBasis::X,
            control: 7,
            target: ivec2(1, 0),
        }]);
        let reset = Op::Gate {
            gate: GateType::RZ,
            qubits: vec![ivec2(1, 0)],
        };
        for ops in [
            vec![measure.clone(), correction.clone(), reset.clone()],
            vec![
                measure.clone(),
                Op::Tick,
                correction.clone(),
                Op::Tick,
                reset,
            ],
            vec![
                Op::Tick,
                measure.clone(),
                correction.clone(),
                measure.clone(),
                Op::Tick,
                Op::Tick,
                measure.clone(),
            ],
            vec![measure, Op::Tick, correction.clone(), Op::Tick],
        ] {
            let aligned = aligned_moment_segments(&ops).unwrap();
            let visible: Vec<_> = aligned.into_iter().flatten().collect();
            assert_eq!(visible, crate::moment_segments(&ops));
            assert!(
                aligned_moment_kinds(&ops)
                    .unwrap()
                    .eq(visible.iter().map(|segment| segment.kind))
            );
            assert_eq!(
                visible
                    .into_iter()
                    .flat_map(|segment| segment.ops)
                    .collect::<Vec<_>>(),
                ops.into_iter()
                    .filter(|op| !matches!(op, Op::Tick))
                    .collect::<Vec<_>>(),
            );
        }
        assert_eq!(
            aligned_moment_kinds(std::slice::from_ref(&correction)).err(),
            aligned_moment_segments(std::slice::from_ref(&correction)).err(),
        );
        assert_eq!(
            aligned_moment_segments(&[correction]),
            Err(MomentAlignmentError::UnsupportedCircuitOperation {
                operation: "conditional Pauli without a visible operation",
            }),
        );
    }

    #[test]
    fn pairwise_alignment_refuses_an_oversized_dp_table() {
        let lane = |kind| {
            vec![
                AlignedSlot {
                    kind: Some(kind),
                    ..Default::default()
                };
                2048
            ]
        };

        assert_eq!(
            align_from_start(lane(MomentKind::Measurement), lane(MomentKind::Reset)),
            Err(MomentAlignmentError::AlignmentTooLarge {
                left_moments: 2048,
                right_moments: 2048,
            })
        );
    }

    #[test]
    fn long_compatible_memory_lanes_match_without_a_dp_table() {
        let mut graph = SubGraph::new();
        let a = add_node(&mut graph, 0, 0);
        let b = add_node(&mut graph, 1, 0);
        let lanes = vec![lane(a, rounds(1852), 0), lane(b, rounds(848), 1)];
        let layers = align_moment_lanes(&graph, lanes).unwrap();
        assert_eq!(layers.len(), 1);
        assert_eq!(layers[0].slots.len(), 5556);
        // Both are sources, so the shorter lane is end-anchored.
        for (i, slot) in layers[0].slots.iter().enumerate() {
            let offset = 5556 - 2544;
            assert_eq!(slot.entries.len(), if i < offset { 1 } else { 2 });
            for entry in &slot.entries {
                let shift = if entry.node == b { offset } else { 0 };
                assert_eq!(entry.moment + shift, i);
            }
        }
    }

    #[test]
    fn compact_round_aligns_with_six_slot_round_and_keeps_idle_slots() {
        let mut graph = SubGraph::new();
        let compact = add_node(&mut graph, 0, 0);
        let extended = add_node(&mut graph, 1, 0);
        let compact_moments = std::iter::once(Some(MomentKind::Reset))
            .chain((0..4).map(|_| Some(MomentKind::Interaction)))
            .chain(std::iter::once(Some(MomentKind::Measurement)))
            .collect();
        let extended_moments = vec![
            Some(MomentKind::Reset),
            Some(MomentKind::Interaction),
            None,
            Some(MomentKind::Interaction),
            Some(MomentKind::Interaction),
            Some(MomentKind::Interaction),
            None,
            Some(MomentKind::Measurement),
        ];

        let aligned = align_moment_lanes(
            &graph,
            vec![
                lane(compact, compact_moments, 0),
                lane(extended, extended_moments, 1),
            ],
        )
        .unwrap();

        assert_eq!(aligned.len(), 1);
        let slots = &aligned[0].slots;
        assert_eq!(slots.len(), 8);
        assert_eq!(slots[0].kind, Some(MomentKind::Reset));
        assert_eq!(slots[7].kind, Some(MomentKind::Measurement));
        assert_eq!(positions(slots, compact).len(), 6);
        assert_eq!(positions(slots, extended), (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn shorter_lanes_follow_input_and_output_anchors() {
        let mut graph = SubGraph::new();
        let source = add_node(&mut graph, -1, -1);
        let long = add_node(&mut graph, 0, 0);
        let start = add_node(&mut graph, 1, 0);
        let end = add_node(&mut graph, 2, 0);
        let sink = add_node(&mut graph, 3, 1);
        graph.add_edge(source, start, BloqEdge::quantum(Vec::new()));
        graph.add_edge(end, sink, BloqEdge::quantum(Vec::new()));

        let aligned = align_moment_lanes(
            &graph,
            vec![
                lane(long, rounds(3), 0),
                lane(start, rounds(2), 1),
                lane(end, rounds(2), 2),
            ],
        )
        .unwrap();
        let slots = &aligned[0].slots;

        assert_eq!(slots.len(), 9);
        assert_eq!(positions(slots, start), (0..6).collect::<Vec<_>>());
        assert_eq!(positions(slots, end), (3..9).collect::<Vec<_>>());
    }

    #[test]
    fn timeline_cuts_lane_at_cumulative_round_ends() {
        let mut graph = SubGraph::new();
        let node = add_node(&mut graph, 0, 2);
        graph.node_mut(node).unwrap().expect_quantum_mut().timeline = Some(QuantumTimeline {
            layer_round_ends: vec![1, 3],
        });
        let moments = (0..3)
            .flat_map(|_| [Some(MomentKind::Reset), Some(MomentKind::Measurement)])
            .collect();

        let aligned = align_moment_lanes(&graph, vec![lane(node, moments, 0)]).unwrap();

        assert_eq!(
            aligned.iter().map(|layer| layer.layer).collect::<Vec<_>>(),
            vec![4, 6]
        );
        assert_eq!(positions(&aligned[0].slots, node), vec![0, 1]);
        assert_eq!(
            aligned[1]
                .slots
                .iter()
                .flat_map(|slot| &slot.entries)
                .map(|entry| entry.moment)
                .collect::<Vec<_>>(),
            vec![2, 3, 4, 5]
        );
    }

    #[test]
    fn temporal_hadamard_seam_projects_into_its_source_layer() {
        let mut graph = SubGraph::new();
        let hadamard = graph.add_node(BloqNode::from_temporal_pipe(temporal_pipe(0, 0, true)));
        let wait = graph.add_node(BloqNode::memory_padding(temporal_pipe(1, 0, false), 1));
        let aligned = align_moment_lanes(
            &graph,
            vec![
                lane(hadamard, vec![Some(MomentKind::Reset)], 0),
                lane(wait, vec![Some(MomentKind::Reset)], 1),
            ],
        )
        .unwrap();

        assert_eq!(aligned.len(), 1);
        assert_eq!(aligned[0].layer, 0);
        assert_eq!(aligned[0].slots.len(), 1);
        assert_eq!(
            nodes(&aligned[0].slots[0]),
            BTreeSet::from([hadamard, wait])
        );
    }

    #[test]
    fn temporal_hadamard_follows_the_last_slice_of_a_tall_source() {
        let mut graph = SubGraph::new();
        let tall = add_node(&mut graph, 0, 0);
        graph.node_mut(tall).unwrap().expect_quantum_mut().timeline = Some(QuantumTimeline {
            layer_round_ends: vec![1, 2],
        });
        let pipe = temporal_pipe(0, 1, true);
        let hadamard = graph.add_node(BloqNode::from_temporal_pipe(pipe));
        graph.add_edge(tall, hadamard, BloqEdge::quantum(vec![pipe]));

        let aligned = align_moment_lanes(
            &graph,
            vec![
                lane(
                    tall,
                    vec![
                        Some(MomentKind::Reset),
                        Some(MomentKind::Measurement),
                        Some(MomentKind::Reset),
                        Some(MomentKind::Measurement),
                    ],
                    0,
                ),
                lane(hadamard, vec![Some(MomentKind::Rotation)], 0),
            ],
        )
        .unwrap();

        assert_eq!(
            aligned.iter().map(|layer| layer.layer).collect::<Vec<_>>(),
            vec![0, 2]
        );
        assert_eq!(positions(&aligned[1].slots, tall), vec![0, 1]);
        assert_eq!(positions(&aligned[1].slots, hadamard), vec![2]);
    }

    #[test]
    fn qubit_overlap_and_causal_reachability_serialize_lanes() {
        let mut graph = SubGraph::new();
        let overlap_a = add_node(&mut graph, 0, 0);
        let overlap_b = add_node(&mut graph, 1, 0);
        let causal_a = add_node(&mut graph, 2, 0);
        let causal_b = add_node(&mut graph, 3, 0);
        let barrier = graph.add_node(BloqNode::region(RegionNode::RepeatUntilSuccess {
            restart_source: None,
            restart_condition: ClassicalExpr::Const(false),
            body: SubGraph::new(),
        }));
        graph.add_edge(causal_a, barrier, BloqEdge::Order);
        graph.add_edge(barrier, causal_b, BloqEdge::Order);
        let one = || vec![Some(MomentKind::Reset)];

        let aligned = align_moment_lanes(
            &graph,
            vec![
                lane(overlap_a, one(), 0),
                lane(overlap_b, one(), 0),
                lane(causal_a, one(), 2),
                lane(causal_b, one(), 3),
            ],
        )
        .unwrap();

        let slots = &aligned[0].slots;
        assert_eq!(slots.len(), 2);
        assert_eq!(nodes(&slots[0]), BTreeSet::from([overlap_a, causal_a]));
        assert_eq!(nodes(&slots[1]), BTreeSet::from([overlap_b, causal_b]));
    }

    #[test]
    fn sparse_batches_match_pairwise_reachability_across_hidden_nodes() {
        // Equal one-moment lanes expose batch membership directly. Include
        // paths through nodes with no lane and independently shared qubits.
        let mut seed = 1_u64;
        let mut random = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize
        };
        for _ in 0..64 {
            let mut graph = SubGraph::new();
            let mut predecessors = Vec::new();
            let mut lanes = Vec::new();
            let mut expected = Vec::<Vec<MomentLane>>::new();
            for x in 0..24 {
                let node = add_node(&mut graph, x, 0);
                for &src in &predecessors {
                    if random() % 8 == 0 {
                        graph.add_edge(src, node, BloqEdge::Order);
                    }
                }
                predecessors.push(node);
                if random() % 3 == 0 {
                    continue;
                }
                let current = lane(node, vec![Some(MomentKind::Reset)], (random() % 9) as i32);
                let batch = expected
                    .iter()
                    .rposition(|prior| {
                        prior.iter().any(|other| {
                            current.qubits == other.qubits || graph.has_path(other.node, node)
                        })
                    })
                    .map_or(0, |i| i + 1);
                if batch == expected.len() {
                    expected.push(Vec::new());
                }
                expected[batch].push(current.clone());
                lanes.push(current);
            }
            lanes.reverse();
            let aligned = align_moment_lanes(&graph, lanes).unwrap();
            let actual = aligned
                .iter()
                .flat_map(|layer| layer.slots.iter())
                .map(nodes)
                .collect::<Vec<_>>();
            let expected = expected
                .iter()
                .map(|batch| batch.iter().map(|lane| lane.node).collect::<BTreeSet<_>>())
                .collect::<Vec<_>>();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn rejects_causality_that_descends_across_aligned_layers() {
        let mut graph = SubGraph::new();
        let source = add_node(&mut graph, 0, 1);
        let target = add_node(&mut graph, 1, 0);
        graph.add_edge(source, target, BloqEdge::quantum(Vec::new()));

        let error = align_moment_lanes(
            &graph,
            vec![
                lane(source, vec![Some(MomentKind::Reset)], 0),
                lane(target, vec![Some(MomentKind::Reset)], 1),
            ],
        )
        .unwrap_err();

        assert_eq!(
            error,
            MomentAlignmentError::LayerOrderConflict {
                predecessor: source,
                dependent: target,
                predecessor_layer: 2,
                dependent_layer: 0,
            }
        );
    }

    #[test]
    fn zero_round_timeline_tail_does_not_extend_causal_bounds() {
        let mut graph = SubGraph::new();
        let source = add_node(&mut graph, 0, 0);
        let target = add_node(&mut graph, 1, 0);
        graph
            .node_mut(source)
            .unwrap()
            .expect_quantum_mut()
            .timeline = Some(QuantumTimeline {
            layer_round_ends: vec![1, 1],
        });
        graph.add_edge(source, target, BloqEdge::quantum(Vec::new()));

        let aligned = align_moment_lanes(
            &graph,
            vec![
                lane(source, vec![Some(MomentKind::Measurement)], 0),
                lane(target, vec![Some(MomentKind::Reset)], 1),
            ],
        )
        .unwrap();

        assert_eq!(aligned[0].slots.len(), 2);
    }
}
