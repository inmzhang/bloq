//! Checked fixed native gauges and their constant causal reference basis.

use super::*;
use std::cell::Cell;

// Eliminate unknown names first, then the latest records. At an equal
// source layer eliminate a learned name before physical columns. Folding
// an equally late readout can introduce an unnecessary path through a
// patch that will be reused only after the requested cap has finished.
type ColumnPriority = (bool, std::cmp::Reverse<i64>, bool, usize);

#[derive(Clone, Copy, Default)]
enum CandidateSummary {
    #[default]
    Unchecked,
    Blocked,
    Ready(i64),
}

/// Complete constant RREF, including accepted equations and physical kernels.
pub(super) struct ConstantReadoutBasis {
    rows: BooleanRowSpace,
    // Pivot row owning each column.
    owners: Vec<Option<usize>>,
    order: Vec<ColumnPriority>,
    pending: Vec<usize>,
    physical: usize,
    // Frontier rows stay borrowed while other summaries are populated.
    summaries: Vec<Cell<CandidateSummary>>,
    queried: Cell<bool>,
}

impl ConstantReadoutBasis {
    pub(super) fn new(
        timing: &ReadoutTiming,
        names: &[(String, usize)],
        physical: usize,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<Self, BooleanResourceError> {
        diagram.charge(
            timing
                .columns
                .len()
                .saturating_mul(2)
                .saturating_add(names.len()),
        )?;
        let mut order = timing
            .columns
            .iter()
            .map(|&(time, original)| (true, std::cmp::Reverse(time), true, original.0))
            .collect::<Vec<_>>();
        for &(_, column) in names {
            order[column] = (false, std::cmp::Reverse(i64::MIN), false, column);
        }
        let mut pending = Vec::with_capacity(physical);
        pending.extend(
            timing
                .columns
                .iter()
                .take(physical)
                .enumerate()
                .filter_map(|(column, &(time, _))| (time == i64::MAX).then_some(column)),
        );
        Ok(Self {
            rows: BooleanRowSpace::default(),
            owners: vec![None; order.len()],
            order,
            pending,
            physical,
            summaries: Vec::new(),
            queried: Cell::new(false),
        })
    }

    pub(super) fn insert(
        &mut self,
        mut row: BooleanRow,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<(), BooleanResourceError> {
        diagram.charge(row.terms().len().saturating_mul(3).saturating_add(1))?;
        assert_eq!(row.active, ONE);
        assert!(row.terms().iter().all(|&(_, bit)| bit == ONE));
        let mut pivots = Vec::with_capacity(row.terms().len());
        pivots.extend(
            row.terms()
                .iter()
                .filter_map(|&(column, _)| self.owners[column]),
        );
        // Complete RREF pivots have zero on every other pivot column.
        for owner in pivots {
            row.xor_scaled(
                self.rows.row(owner).expect("pivot owner exists"),
                ONE,
                diagram,
            )?;
        }
        diagram.charge(row.terms().len())?;
        let Some(&(column, _)) = row
            .terms()
            .iter()
            .min_by_key(|&&(column, _)| self.order[column])
        else {
            return Ok(());
        };
        self.invalidate_column(column, diagram)?;
        self.rows.reduce_column(column, &row, diagram)?;
        let owner = self
            .rows
            .insert_indexed(row, diagram)?
            .expect("nonzero pivot");
        assert!(self.owners[column].replace(owner).is_none());
        diagram.charge(1)?;
        if self.summaries.len() == self.summaries.capacity() {
            diagram.charge(self.summaries.len())?;
        }
        debug_assert_eq!(owner, self.summaries.len());
        self.summaries.push(Cell::default());
        Ok(())
    }

    pub(super) fn make_known(
        &mut self,
        column: usize,
        priority: ColumnTime,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<(), BooleanResourceError> {
        diagram.charge(1)?;
        let order = (
            true,
            std::cmp::Reverse(priority.0),
            column < self.physical,
            priority.1.0,
        );
        if order == self.order[column] {
            return Ok(());
        }
        assert!(
            order >= self.order[column],
            "column priorities only move later"
        );
        self.invalidate_column(column, diagram)?;
        self.order[column] = order;
        let Some(owner) = self.owners[column] else {
            return Ok(());
        };
        let row = self.rows.row(owner).expect("pivot owner exists");
        diagram.charge(row.terms().len())?;
        let next = row
            .terms()
            .iter()
            .min_by_key(|&&(column, _)| self.order[column])
            .expect("pivot has support")
            .0;
        if next != column {
            let row = self.rows.take(owner, diagram)?.expect("pivot owner exists");
            self.invalidate_column(next, diagram)?;
            self.rows.reduce_column(next, &row, diagram)?;
            self.rows.replace(owner, row, diagram)?;
            self.owners[column] = None;
            assert!(self.owners[next].replace(owner).is_none());
        }
        Ok(())
    }

    pub(super) fn refresh(
        &mut self,
        timing: &ReadoutTiming,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<(), BooleanResourceError> {
        diagram.charge(self.pending.len())?;
        let mut remaining = 0;
        for index in 0..self.pending.len() {
            let column = self.pending[index];
            self.make_known(column, timing.columns[column], diagram)?;
            if timing.columns[column].0 == i64::MAX {
                self.pending[remaining] = column;
                remaining += 1;
            }
        }
        self.pending.truncate(remaining);
        Ok(())
    }

    fn invalidate_column(
        &self,
        column: usize,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<(), BooleanResourceError> {
        diagram.charge(1)?;
        if !self.queried.get() {
            return Ok(());
        }
        self.rows.visit_column_rows(column, diagram, |owner| {
            self.summaries[owner].set(CandidateSummary::Unchecked);
        })
    }

    pub(super) fn ready_candidate(
        &self,
        wanted: usize,
        unknown: &[bool],
        times: &[ColumnTime],
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<Option<(&BooleanRow, i64)>, BooleanResourceError> {
        diagram.charge(1)?;
        let Some(owner) = self.owners[wanted] else {
            return Ok(None);
        };
        let row = self.rows.row(owner).expect("pivot owner exists");
        let summary = &self.summaries[owner];
        let time = match summary.get() {
            CandidateSummary::Blocked => return Ok(None),
            CandidateSummary::Ready(time) => time,
            CandidateSummary::Unchecked => {
                diagram.charge(row.terms().len())?;
                self.queried.set(true);
                let mut time = i64::MIN;
                // Certified rows and feedback guards are constant; selector
                // readiness is already included in the cap-X column time.
                for &(column, _) in row.terms() {
                    if column == wanted {
                        continue;
                    }
                    if column >= self.physical && unknown[column - self.physical] {
                        summary.set(CandidateSummary::Blocked);
                        return Ok(None);
                    }
                    time = time.max(times[column].0);
                }
                summary.set(CandidateSummary::Ready(time));
                time
            }
        };
        Ok(Some((row, time)))
    }
}

#[derive(Clone, Debug)]
pub(super) struct NativeGauge {
    pub(super) lambda: usize,
    pub(super) generator: Vec<usize>,
    rephase: bool,
}

/// A gauge generator scaled by its selector's complement.
struct GaugeLift {
    flip: DecisionId,
    generator: BooleanRow,
}

impl NativeGauge {
    pub(super) fn row(&self, coordinates: &SurfaceCoordinates) -> BooleanRow {
        // Support values coalesce under an equality quotient; query terms XOR.
        let columns = self
            .generator
            .iter()
            .filter_map(|&bit| coordinates.bit(bit))
            .collect::<BTreeSet<_>>();
        BooleanRow::from_terms(ONE, columns.into_iter().map(|bit| (bit, ONE)))
    }
}

impl GuardedSurfaceSpace {
    pub(super) fn certify_native_gauges(
        &mut self,
    ) -> Result<Option<Vec<NativeGauge>>, BlockGraphError> {
        if self.topology.resolves.is_empty() {
            return Ok(None);
        }
        let actions = self.topology.source.actions();
        self.topology.diagram.charge(
            self.local
                .len()
                .saturating_add(self.topology.resolves.len())
                .saturating_add(actions.len())
                .saturating_add(self.rows.iter().fold(0usize, |work, row| {
                    work.saturating_add(row.terms().len()).saturating_add(1)
                })),
        )?;
        if self.topology.domain != ONE
            || !self.topology.branches.is_empty()
            || self
                .local
                .values()
                .any(|variants| variants.len() != 1 || variants[0].guard != ONE)
            || self
                .rows
                .iter()
                .any(|row| row.active != ONE || row.terms().iter().any(|&(_, bit)| bit != ONE))
        {
            return Ok(None);
        }
        let mut names = HashMap::new();
        let mut named_edges = BTreeSet::new();
        let mut feedback_columns = BTreeSet::new();
        let edge_key = |a, b| if a < b { (a, b) } else { (b, a) };
        for action in actions {
            match action {
                Action::Measure {
                    name,
                    target: MeasureTarget::Edge { src, dir },
                } => {
                    let owner = |p| {
                        self.topology
                            .source
                            .get_endpoint_block(p)
                            .expect("validated measurement pipe has an owner")
                            .pos()
                            .to_array()
                    };
                    let key = edge_key(owner(src), owner(src + dir.to_ivec3()));
                    names.insert(name, key);
                    named_edges.insert(key);
                }
                Action::Measure { .. } => return Ok(None),
                Action::Feedback { targets, condition } => {
                    if condition.is_some() {
                        return Ok(None);
                    }
                    self.topology.diagram.charge(targets.len())?;
                    for target in targets {
                        feedback_columns.extend(self.feedback_support(
                            &target,
                            &self.local[&self.feedback_anchor(&target)][0],
                        )?);
                    }
                }
                _ => {}
            }
        }
        let mut gauges = Vec::new();
        let mut used = BTreeSet::new();
        for &(cap, selector) in &self.topology.resolves {
            crate::CancellationToken::checkpoint()?;
            let cap = cap.to_array();
            let view = &self.local[&cap][0];
            // A ZY readout in the dual patch frame differs along X.
            // Its invariant coefficient is Z. Swapping X and Z at
            // every endpoint leaves the same protected kernel.
            let NodeKind::Selective(kind) = view.zx.nodes()[view.node].kind else {
                return Ok(None);
            };
            let dual = kind == crate::SelectiveKind::YZ;
            let prepared = kind == crate::SelectiveKind::XZ;
            let mut arms = view.native_legs();
            let (Some((mut resource, _, mut h)), None) = (arms.next(), arms.next()) else {
                return Ok(None);
            };
            let mut generator = Vec::new();
            let component = |a, b, z| 2 * self.columns[&SurfaceColumn::Edge(a, b)] + usize::from(z);
            // Own each destination once. Both half-edges are support columns,
            // with Z first on a Y arm so its paired X remains lambda.
            let mut record = |a, b, axis: Pauli, reverse: Pauli| {
                if !used.insert(b) || named_edges.contains(&edge_key(a, b)) {
                    return false;
                }
                for (u, v, pauli) in [(a, b, axis), (b, a, reverse)] {
                    if pauli != Pauli::X {
                        generator.push(component(u, v, true));
                    }
                    if pauli != Pauli::Z {
                        generator.push(component(u, v, false));
                    }
                }
                true
            };
            let mut previous = cap;
            let mut axis = if dual { Pauli::X } else { Pauli::Z };
            let mut y_phase = None;
            if prepared {
                // Inspect at most four legs per spider (a fourth rejects the
                // fork), three to distinguish the hub, and two at the Y cap.
                self.topology.diagram.charge(3 * 4 + 3 + 2)?;
                let Some([junction, ancilla, y, hub]) = self.prepared_fork(cap, resource) else {
                    return Ok(None);
                };
                for (a, b) in [
                    (cap, resource),
                    (resource, junction),
                    (junction, ancilla),
                    (ancilla, y),
                ] {
                    if !record(a, b, Pauli::Y, Pauli::Y) {
                        return Ok(None);
                    }
                }
                y_phase = self.coordinates.bit(component(y, ancilla, false));
                previous = junction;
                resource = hub;
                h = false;
            }
            // An identity center admits two equal crossing Paulis, with I
            // on the spare hub leg. A Hadamard swaps the incoming X and Z.
            let legs = loop {
                crate::CancellationToken::checkpoint()?;
                let center = &self.local[&resource][0];
                let kind = center.zx.nodes()[center.node].kind;
                let incoming = if h { axis.flip() } else { axis };
                if (!prepared && resource[2] >= previous[2])
                    || !matches!(kind, NodeKind::X | NodeKind::Z)
                    || incoming != kind.cross_pauli()
                    || !record(previous, resource, axis, incoming)
                {
                    return Ok(None);
                }
                axis = incoming;
                let legs = center.native_legs().collect::<smallvec::SmallVec<[_; 3]>>();
                self.topology.diagram.charge(legs.len())?;
                if legs.len() == 3 {
                    break legs;
                }
                if prepared || legs.len() != 2 {
                    return Ok(None);
                }
                let Some(&(next, _, flip)) = legs.iter().find(|leg| leg.0 != previous) else {
                    return Ok(None);
                };
                previous = resource;
                resource = next;
                h = flip;
            };
            let mut source = None;
            let mut data = None;
            for (pos, kind, flip) in legs {
                if pos == previous {
                    continue;
                }
                match kind {
                    NodeKind::T if (axis == Pauli::Z) ^ flip => source = Some(pos),
                    NodeKind::X | NodeKind::Z => data = Some(pos),
                    _ => return Ok(None),
                }
            }
            let (Some(source), Some(data)) = (source, data) else {
                return Ok(None);
            };
            let source_view = &self.local[&source][0];
            if source_view.native_legs().take(2).count() != 1
                || (!prepared && previous[..2] != resource[..2])
                || source[..2] != resource[..2]
                || (!prepared && resource[2].checked_add(1) != Some(previous[2]))
                || resource[2].checked_sub(1) != Some(source[2])
                || !record(resource, source, axis, Pauli::Z)
            {
                return Ok(None);
            }
            self.topology
                .diagram
                .charge(generator.len().saturating_add(2))?;
            let Some(decision) = self.topology.diagram.node(selector) else {
                return Ok(None);
            };
            let crate::GuardedVariable::Outcome(name) = &self.topology.variables[decision.variable]
            else {
                return Ok(None);
            };
            if !matches!((decision.low, decision.high), (ZERO, ONE) | (ONE, ZERO))
                || names.get(name) != Some(&edge_key(data, resource))
            {
                return Ok(None);
            }
            let Some(lambda) = self.coordinates.bit(generator[0] ^ 1) else {
                return Ok(None);
            };
            if self.node_components(cap)[usize::from(dual)] != [(lambda, ONE)] {
                return Ok(None);
            }
            // A constant Z on the terminal YZ edge accounts for HYH=-Y.
            // Its coefficient changes only along this generator and
            // is available with the selector already charged to lambda.
            let mut rephase = false;
            for &bit in &generator {
                if let Some(column) = self.coordinates.bit(bit)
                    && feedback_columns.contains(&column)
                {
                    // The prepared-Y feedback can vary on the lifted Y
                    // leg. The selector gate on lambda covers that
                    // correction as well as the cap itself.
                    if Some(column) != y_phase
                        && (!dual || Some(column) != self.coordinates.bit(generator[0]))
                    {
                        return Ok(None);
                    }
                    rephase = true;
                }
            }
            // The required temporal orientation makes the lambda arm finish last.
            gauges.push(NativeGauge {
                lambda,
                generator,
                rephase,
            });
        }
        Ok(Some(gauges))
    }

    /// With the center reconstructed, Y-Y crosses either elbow. The Y-Y-Z
    /// junction requires an X spider (broadcast Z, paired X). No internal
    /// Hadamard may swap those axes.
    fn prepared_fork(&self, cap: Position, socket: Position) -> Option<[Position; 4]> {
        let view = |p: Position| &self.local[&p][0];
        let kind = |p| view(p).zx.nodes()[view(p).node].kind;
        let children = |p, parent| {
            if !matches!(kind(p), NodeKind::X | NodeKind::Z) {
                return None;
            }
            let mut parent_seen = false;
            let mut children = smallvec::SmallVec::<[Position; 2]>::new();
            for (q, _, h) in view(p).native_legs().take(4) {
                if h {
                    return None;
                }
                if q == parent {
                    parent_seen = true;
                } else {
                    children.push(q);
                }
            }
            parent_seen.then_some(children)
        };
        let [junction] = *children(socket, cap)?.as_slice() else {
            return None;
        };
        let [mut ancilla, mut hub] = *children(junction, socket)?.as_slice() else {
            return None;
        };
        if view(ancilla).native_legs().take(3).count() != 2 {
            std::mem::swap(&mut ancilla, &mut hub);
        }
        let [y] = *children(ancilla, junction)?.as_slice() else {
            return None;
        };
        let z = socket[2];
        (kind(junction) == NodeKind::X
            && kind(y) == NodeKind::Y
            && view(y).native_legs().take(2).count() == 1
            && cap[..2] == socket[..2]
            && z.checked_add(1) == Some(cap[2])
            && y[..2] == ancilla[..2]
            && z.checked_sub(1) == Some(y[2])
            && [hub, junction, ancilla].iter().all(|p| p[2] == z))
        .then_some([junction, ancilla, y, hub])
    }

    pub(super) fn lift_native_surfaces(&mut self) -> Result<(), BlockGraphError> {
        let Some(gauges) = &self.native_gauges else {
            return Ok(());
        };
        self.topology.diagram.charge(gauges.len())?;
        // Each generator and flip is built once; flips stay collection roots below.
        let mut by_lambda = HashMap::<usize, Vec<GaugeLift>>::new();
        for (gauge, &(_, selector)) in gauges.iter().zip(&self.topology.resolves) {
            by_lambda.entry(gauge.lambda).or_default().push(GaugeLift {
                flip: self.topology.diagram.negate(selector)?,
                generator: gauge.row(&self.coordinates),
            });
        }
        let feedback = if gauges.iter().any(|g| g.rephase) {
            let actions = self.topology.source.actions();
            Some((self.index_feedbacks(&actions)?, actions))
        } else {
            None
        };
        let mut selected = Vec::new();
        for index in 0..self.surfaces.len() {
            crate::CancellationToken::checkpoint()?;
            let row = &self.surfaces[index].row;
            self.topology.diagram.charge(row.terms().len())?;
            selected.clear();
            for &(column, bit) in row.terms() {
                if let Some(lifts) = by_lambda.get(&column) {
                    assert_eq!(bit, ONE, "native reference coefficients are constant");
                    self.topology.diagram.charge(lifts.len())?;
                    selected.push(column);
                }
            }
            for lambda in &selected {
                for lift in &by_lambda[lambda] {
                    self.surfaces[index].row.xor_scaled(
                        &lift.generator,
                        lift.flip,
                        &mut self.topology.diagram,
                    )?;
                }
            }
            if let Some((columns, actions)) = &feedback
                && !selected.is_empty()
            {
                let lifted = self.surfaces[index].row.clone();
                self.surfaces[index].feedbacks =
                    self.feedbacks::<true>(&lifted, actions, columns)?;
            }
            self.check_readout_roots(by_lambda.values_mut().flatten().map(|lift| &mut lift.flip))?;
        }
        // All lifted coefficients become roots before physical consumers hold ids.
        self.collect_readout_roots(std::iter::empty())?;
        self.check_budget()
    }
}

type Position = [i32; 3];

impl SurfaceTopology {
    fn native_legs(&self) -> impl Iterator<Item = (Position, NodeKind, bool)> {
        self.zx.neighbor_edges(self.node).map(|(neighbor, edge)| {
            let node = self.zx.nodes()[neighbor];
            (
                node.pos.to_array(),
                node.kind,
                self.zx.edge_by_id(edge).hadamard,
            )
        })
    }
}

#[cfg(test)]
#[test]
fn equal_time_readouts_do_not_acquire_a_fold_just_to_cancel_a_shared_record() {
    let mut diagram = bloq_utils::boolean::BooleanDecisionDiagram::default();
    // a = p + q and b = p + r. If p pivots before a, b = a + q + r
    // requires the unrelated q, even though both forms close at layer 5.
    let timing = ReadoutTiming::new(vec![5, 4, 3, 5, i64::MAX], vec![], ONE, 0);
    let mut basis = ConstantReadoutBasis::new(
        &timing,
        &[("a".into(), 3), ("b".into(), 4)],
        3,
        &mut diagram,
    )
    .unwrap();
    let row = |cols: [usize; 3]| BooleanRow::from_terms(ONE, cols.map(|c| (c, ONE)));
    basis.insert(row([0, 1, 3]), &mut diagram).unwrap();
    basis
        .make_known(3, timing.columns[3], &mut diagram)
        .unwrap();
    basis.insert(row([0, 2, 4]), &mut diagram).unwrap();
    let (readout, time) = basis
        .ready_candidate(4, &[false, true], &timing.columns, &mut diagram)
        .unwrap()
        .unwrap();
    assert_eq!(time, 5);
    assert_eq!(readout.terms(), row([0, 2, 4]).terms());
}

#[cfg(test)]
#[test]
fn constant_rref_updates_match_fresh_reduction() {
    fn check(
        basis: &ConstantReadoutBasis,
        source: &[BooleanRow],
        timing: &mut ReadoutTiming,
        unknown: &[bool],
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) {
        let mut columns = (0..basis.order.len()).collect::<Vec<_>>();
        columns.sort_unstable_by_key(|&column| basis.order[column]);
        let expected = reduce_boolean_rows(source.to_vec(), columns, &mut Default::default())
            .unwrap()
            .into_iter()
            .map(BooleanRow::into_terms)
            .collect::<Vec<_>>();
        let mut pivots = (0..basis.owners.len())
            .filter_map(|column| Some((column, basis.owners[column]?)))
            .collect::<Vec<_>>();
        pivots.sort_unstable_by_key(|&(column, _)| basis.order[column]);
        let actual = pivots
            .into_iter()
            .map(|(_, owner)| basis.rows.row(owner).unwrap().terms().to_vec())
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
        for wanted in (6..9).filter(|&column| unknown[column - 6]) {
            let expected = basis.owners[wanted]
                .map(|owner| basis.rows.row(owner).unwrap())
                .filter(|row| {
                    !GuardedSurfaceSpace::named_terms(row, 6, 9)
                        .iter()
                        .any(|&(column, _)| column != wanted && unknown[column - 6])
                })
                .map(|row| timing.row(row, wanted, diagram).unwrap());
            let actual = basis
                .ready_candidate(wanted, unknown, &timing.columns, diagram)
                .unwrap()
                .map(|(_, time)| time);
            assert_eq!(actual, expected);
        }
    }
    for seed in 0..32u64 {
        let mut diagram = bloq_utils::boolean::BooleanDecisionDiagram::default();
        let mut timing = ReadoutTiming::new(vec![i64::MAX; 9], Vec::new(), ONE, 0);
        let names = [("a".into(), 6), ("b".into(), 7), ("c".into(), 8)];
        let mut basis = ConstantReadoutBasis::new(&timing, &names, 6, &mut diagram).unwrap();
        let mut source = Vec::new();
        let mut unknown = [true; 3];
        for (step, column) in [6, 0, 7, 1, 8, 2].into_iter().enumerate() {
            let mask =
                ((seed + 1) * 0x9e37).rotate_left((step * 7) as u32) ^ (0x51a3 * (step as u64 + 1));
            for bits in [mask, mask.rotate_right(3)] {
                let row = BooleanRow::from_terms(
                    ONE,
                    (0..9)
                        .filter_map(|column| (bits & (1 << column) != 0).then_some((column, ONE))),
                );
                basis.insert(row.clone(), &mut diagram).unwrap();
                source.push(row);
                check(&basis, &source, &mut timing, &unknown, &mut diagram);
            }
            let priority = (step as i64, std::cmp::Reverse(column));
            basis.make_known(column, priority, &mut diagram).unwrap();
            timing.columns[column] = priority;
            if column >= 6 {
                unknown[column - 6] = false;
            }
            check(&basis, &source, &mut timing, &unknown, &mut diagram);
        }
    }
}

#[cfg(test)]
#[test]
fn shared_lambda_lifts_every_native_gauge() {
    let source = crate::lower_blog_graph_ast_deferred(
        &crate::parse_blog_program_to_ast(
            r#"BLOG 1.0
module main {
    in q0: data = 0
    out q1: data = 5
    0: Port [0,0,0] role=input
    1: XZX [0,0,1]
    2: XZX [0,0,2]
    3: XZX [0,0,3]
    4: XZX [0,0,4]
    5: Port [0,0,5] role=output
    6: T [1,0,0]
    7: XZX [1,0,1]
    8: XY [1,0,2]
    9: T [1,0,3]
    10: XZX [1,0,4]
    11: XY [1,0,5]
    0 -> +Z
    1 -> +Z
    2 -> +Z
    3 -> +Z
    4 -> +Z
    1 -> +X
    4 -> +X
    6 -> +Z
    7 -> +Z
    9 -> +Z
    10 -> +Z
    t0 = measure 1 -> +X
    resolve 8 if !t0
    t1 = measure 4 -> +X
    resolve 11 if !t1
}"#,
        )
        .unwrap(),
    )
    .unwrap()
    .flatten()
    .unwrap()
    .fix_shadowed_faces();
    source.validate_source().unwrap();
    let limits = ModuleCertificationLimits::DEFAULT;
    let topology = GuardedTopology::new(&source, limits).unwrap();
    let mut actual = GuardedSurfaceSpace::new(topology.clone(), &HashMap::new(), limits).unwrap();
    let gauges = actual.certify_native_gauges().unwrap().unwrap();
    assert_eq!(gauges.len(), 2);
    assert_eq!(gauges[0].lambda, gauges[1].lambda);
    let expected =
        GuardedSurfaceSpace::build::<false>(topology, &HashMap::new(), limits, &HashMap::new())
            .unwrap();
    let mut actual = actual.plan_readouts().unwrap();
    let expected = expected.plan_readouts().unwrap();
    let scalar = super::super::super::RuntimeStabilizerBasis::for_output_frames(
        ZXGraph::from_block_graph_for_analysis(&source).unwrap(),
    )
    .unwrap();
    assert_eq!(actual.topology.variables.len(), 2);
    for values in [[false, false], [false, true], [true, false], [true, true]] {
        let fills = actual
            .topology
            .resolves
            .iter()
            .map(|&(cap, selector)| {
                let chosen = if actual
                    .topology
                    .diagram
                    .evaluate(selector, |bit| values[bit])
                {
                    PauliBasis::X
                } else {
                    PauliBasis::Y
                };
                (cap, chosen)
            })
            .collect::<Vec<_>>();
        let filled = scalar.apply_selective_fills(&fills).unwrap();
        assert_eq!(
            actual.materialize_surfaces(filled.zx_graph(), &values),
            expected.materialize_surfaces(filled.zx_graph(), &values),
            "both physical gauges and their signed branches must survive {values:?}"
        );
        actual.collect_garbage(std::iter::empty());
    }
}
