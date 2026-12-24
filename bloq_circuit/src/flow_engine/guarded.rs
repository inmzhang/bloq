//! Boundary-flow composition with Boolean coefficients instead of joint masks.

use std::collections::{BTreeMap, BTreeSet};

use super::algebra::{FlowAlgebra, Transition, Update};
use crate::{DetectorParity, FlowMarker, PauliMap};
use bloq_utils::boolean::{
    BooleanDecisionDiagram, BooleanOp, BooleanRow, BooleanRowSpace, DECISION_FALSE as ZERO,
    DECISION_TRUE as ONE, DecisionId,
};
use rustc_hash::FxHashMap;

use bloq_utils::{Pauli, boolean::BooleanResourceError};

#[derive(Debug, thiserror::Error)]
pub enum GuardedFlowError {
    #[error("{0}")]
    Invalid(&'static str),
    #[error(transparent)]
    Resource(#[from] BooleanResourceError),
}

#[derive(Debug)]
pub struct BoundaryFlow<M> {
    pub guard: DecisionId,
    pub start: PauliMap,
    pub end: PauliMap,
    pub measurements: Vec<M>,
    pub sign: bool,
    pub center: Option<[i32; 2]>,
    pub marker: FlowMarker,
    pub skip_unmatched: bool,
}

#[derive(Debug)]
pub struct GuardedCheck<M> {
    pub guard: DecisionId,
    pub parity: DetectorParity<M>,
    pub contributions: BTreeMap<DecisionId, DetectorParity<M>>,
    pub center: Option<[i32; 2]>,
    pub restart: bool,
}

#[derive(Debug, Clone)]
struct FlowRow<M> {
    body: BooleanRow,
    /// Canonical X^x Z^z phase, rather than the Hermitian-Pauli phase.
    phase: [DecisionId; 2],
    parity: BTreeMap<M, DecisionId>,
    centers: BTreeMap<[i32; 2], DecisionId>,
    discard: DecisionId,
    restart: DecisionId,
    latent: bool,
}

impl<M: Copy + Ord> FlowRow<M> {
    fn empty(active: DecisionId) -> Self {
        Self {
            body: BooleanRow::new(active),
            phase: [ZERO; 2],
            parity: BTreeMap::new(),
            centers: BTreeMap::new(),
            discard: ZERO,
            restart: ZERO,
            latent: false,
        }
    }

    fn multiply(
        &mut self,
        other: &Self,
        factor: DecisionId,
        diagram: &mut BooleanDecisionDiagram,
    ) -> Result<(), GuardedFlowError> {
        if factor == ZERO {
            return Ok(());
        }
        diagram.charge(
            other
                .body
                .terms()
                .len()
                .saturating_add(other.parity.len())
                .saturating_add(other.centers.len()),
        )?;
        let low = diagram.apply(BooleanOp::And, factor, other.phase[0])?;
        let carry = diagram.apply(BooleanOp::And, self.phase[0], low)?;
        self.phase[0] = diagram.apply(BooleanOp::Xor, self.phase[0], low)?;
        self.phase[1] = diagram.apply(BooleanOp::Xor, self.phase[1], carry)?;
        for &(column, x) in other
            .body
            .terms()
            .iter()
            .filter(|(column, _)| *column % 2 == 0)
        {
            let x = diagram.apply(BooleanOp::And, factor, x)?;
            let phase = diagram.apply(BooleanOp::And, self.body.get(column + 1), x)?;
            self.phase[1] = diagram.apply(BooleanOp::Xor, self.phase[1], phase)?;
        }
        self.body.xor_scaled(&other.body, factor, diagram)?;
        self.multiply_annotations(other, factor, diagram)
    }

    fn multiply_annotations(
        &mut self,
        other: &Self,
        factor: DecisionId,
        diagram: &mut BooleanDecisionDiagram,
    ) -> Result<(), GuardedFlowError> {
        for (&measurement, &coefficient) in &other.parity {
            let delta = diagram.apply(BooleanOp::And, factor, coefficient)?;
            let current = self.parity.get(&measurement).copied().unwrap_or(ZERO);
            let next = diagram.apply(BooleanOp::Xor, current, delta)?;
            if next == ZERO {
                self.parity.remove(&measurement);
            } else {
                self.parity.insert(measurement, next);
            }
        }
        let centered = self
            .centers
            .values()
            .copied()
            .try_fold(ZERO, |sum, bit| diagram.apply(BooleanOp::Or, sum, bit))?;
        let (markers, available) = super::algebra::fuse_labels(
            [self.phase[1], self.discard, self.restart],
            [other.phase[1], other.discard, other.restart],
            centered,
            factor,
            |op, a, b| diagram.apply(op, a, b),
        )?;
        [self.phase[1], self.discard, self.restart] = markers;
        // A row's center guards are pairwise disjoint by construction.
        for (&center, &coefficient) in &other.centers {
            let selected = diagram.apply(BooleanOp::And, available, coefficient)?;
            let previous = self.centers.get(&center).copied().unwrap_or(ZERO);
            self.centers
                .insert(center, diagram.apply(BooleanOp::Or, previous, selected)?);
        }
        Ok(())
    }

    fn close_matching(
        source: &Self,
        previous: &Self,
        selected: DecisionId,
        diagram: &mut BooleanDecisionDiagram,
    ) -> Result<Self, GuardedFlowError> {
        // Source is the raw Hermitian PauliMap from source(); its low phase bit
        // is the Y parity. Selected includes same_body, so the bodies cancel
        // and their cross phase is exactly the selected source low bit.
        diagram.charge(
            source
                .parity
                .len()
                .saturating_add(source.centers.len())
                .saturating_add(previous.parity.len())
                .saturating_add(previous.centers.len()),
        )?;
        let mut closed = Self::empty(selected);
        let source_low = diagram.apply(BooleanOp::And, selected, source.phase[0])?;
        let previous_low = diagram.apply(BooleanOp::And, selected, previous.phase[0])?;
        let carry = diagram.apply(BooleanOp::And, source_low, previous_low)?;
        closed.phase[0] = diagram.apply(BooleanOp::Xor, source_low, previous_low)?;
        closed.phase[1] = diagram.apply(BooleanOp::Xor, carry, source_low)?;
        closed.multiply_annotations(source, selected, diagram)?;
        closed.multiply_annotations(previous, selected, diagram)?;
        Ok(closed)
    }

    fn same_body(
        &self,
        other: &Self,
        diagram: &mut BooleanDecisionDiagram,
    ) -> Result<DecisionId, GuardedFlowError> {
        diagram.charge(
            self.body
                .terms()
                .len()
                .saturating_add(other.body.terms().len()),
        )?;
        if self
            .body
            .terms()
            .iter()
            .chain(other.body.terms())
            .all(|&(_, bit)| bit == ONE)
        {
            return Ok(if self.body.terms() == other.body.terms() {
                ONE
            } else {
                ZERO
            });
        }
        let mut equal = ONE;
        for &(column, _) in self.body.terms().iter().chain(other.body.terms()) {
            let difference = diagram.apply(
                BooleanOp::Xor,
                self.body.get(column),
                other.body.get(column),
            )?;
            let same = diagram.negate(difference)?;
            equal = diagram.apply(BooleanOp::And, equal, same)?;
            if equal == ZERO {
                break;
            }
        }
        Ok(equal)
    }

    fn merge_disjoint(
        &mut self,
        row: Self,
        diagram: &mut BooleanDecisionDiagram,
        domain: DecisionId,
    ) -> Result<(), GuardedFlowError> {
        let overlap = diagram.apply(BooleanOp::And, self.body.active, row.body.active)?;
        if diagram.constrain(overlap, domain)? != ZERO {
            return Err(GuardedFlowError::Invalid("duplicate open boundary flow"));
        }
        let mut selected =
            FlowRow::empty(diagram.apply(BooleanOp::Or, self.body.active, row.body.active)?);
        selected.multiply(self, self.body.active, diagram)?;
        selected.multiply(&row, row.body.active, diagram)?;
        // Equal bodies stay fixed rather than carrying their guard.
        let active = selected.body.active;
        selected.body = self.body.clone();
        selected.body.active = active;
        selected.latent = row.latent;
        *self = selected;
        Ok(())
    }
}

fn witness_terms(row: &BooleanRow, first_column: usize) -> &[(usize, DecisionId)] {
    let terms = row.terms();
    &terms[terms.partition_point(|&(column, _)| column < first_column)..]
}

#[derive(Debug)]
pub struct GuardedFlowEngine<M> {
    qubits: FxHashMap<[i32; 2], usize>,
    rows: Vec<FlowRow<M>>,
    constant: FxHashMap<Vec<(usize, DecisionId)>, Vec<usize>>,
    conditional: Vec<usize>,
    latent: Vec<usize>,
    vacant: usize,
}

impl<M> Default for GuardedFlowEngine<M> {
    fn default() -> Self {
        Self {
            qubits: FxHashMap::default(),
            rows: Vec::new(),
            constant: FxHashMap::default(),
            conditional: Vec::new(),
            latent: Vec::new(),
            vacant: 0,
        }
    }
}

impl<M: Copy + Ord> GuardedFlowEngine<M> {
    fn source_body(&mut self, paulis: &PauliMap, active: DecisionId) -> FlowRow<M> {
        let mut row = FlowRow::empty(active);
        let mut phase = 0u8;
        for (qubit, pauli) in paulis {
            let next = self.qubits.len();
            let index = *self.qubits.entry(qubit.to_array()).or_insert(next);
            for (axis, pauli_axis) in [Pauli::X, Pauli::Z].into_iter().enumerate() {
                if *pauli & pauli_axis {
                    row.body.set(2 * index + axis, ONE);
                }
            }
            phase = (phase + u8::from(*pauli == Pauli::Y)) % 4;
        }
        row.phase = [
            if phase & 1 != 0 { ONE } else { ZERO },
            if phase & 2 != 0 { ONE } else { ZERO },
        ];
        row
    }

    fn source(
        &mut self,
        flow: &BoundaryFlow<M>,
        output: bool,
        diagram: &mut BooleanDecisionDiagram,
    ) -> Result<FlowRow<M>, GuardedFlowError> {
        let paulis = if output { &flow.end } else { &flow.start };
        diagram.charge(
            paulis
                .len()
                .saturating_add(flow.measurements.len())
                .saturating_add(1),
        )?;
        let mut row = self.source_body(paulis, flow.guard);
        if flow.sign {
            row.phase[1] = diagram.negate(row.phase[1])?;
        }
        for &measurement in &flow.measurements {
            if row.parity.remove(&measurement).is_none() {
                row.parity.insert(measurement, ONE);
            }
        }
        if let Some(center) = flow.center {
            row.centers.insert(center, ONE);
        }
        match flow.marker {
            FlowMarker::Detector => {}
            FlowMarker::Discard => row.discard = ONE,
            FlowMarker::Restart => row.restart = ONE,
        }
        Ok(row)
    }

    pub fn append(
        &mut self,
        flows: &[BoundaryFlow<M>],
        diagram: &mut BooleanDecisionDiagram,
        domain: DecisionId,
    ) -> Result<Vec<GuardedCheck<M>>, GuardedFlowError> {
        let mut output = Vec::new();
        if flows.is_empty() {
            return Ok(output);
        }
        let mut active = ZERO;
        let mut incoming = Vec::new();
        let mut creators = Vec::new();
        for flow in flows {
            active = diagram.apply(BooleanOp::Or, active, flow.guard)?;
            if flow.start.is_empty() {
                creators.push(self.source(flow, true, diagram)?);
            } else {
                incoming.push((flow, self.source(flow, false, diagram)?));
            }
        }
        let mut exact = active;
        diagram.charge(self.latent.len())?;
        for &index in &self.latent {
            let absent = diagram.negate(self.rows[index].body.active)?;
            exact = diagram.apply(BooleanOp::And, exact, absent)?;
        }
        let mut incoming_guards = FxHashMap::default();
        diagram.charge(incoming.len())?;
        let mut matches = Vec::with_capacity(incoming.len());
        for (flow, row) in &incoming {
            diagram.charge(row.body.terms().len())?;
            let guard = incoming_guards.entry(row.body.terms()).or_insert(ZERO);
            let duplicate = diagram.apply(BooleanOp::And, row.body.active, *guard)?;
            if diagram.constrain(duplicate, domain)? != ZERO {
                return Err(GuardedFlowError::Invalid(
                    "incoming flow boundaries are not independent",
                ));
            }
            *guard = diagram.apply(BooleanOp::Or, *guard, row.body.active)?;
            let constant = self
                .constant
                .get(row.body.terms())
                .map(Vec::as_slice)
                .unwrap_or_default();
            diagram.charge(constant.len().saturating_add(self.conditional.len()))?;
            let mut candidates = constant
                .iter()
                .map(|&index| (index, ONE))
                .collect::<Vec<_>>();
            for &index in &self.conditional {
                let same = self.rows[index].same_body(row, diagram)?;
                if same != ZERO {
                    candidates.push((index, same));
                }
            }
            // Preserve multiplication and detector-center precedence.
            candidates.sort_unstable_by_key(|&(index, _)| index);
            if !flow.skip_unmatched {
                let mut present = ZERO;
                for &(index, same) in &candidates {
                    let old = &self.rows[index];
                    if !old.latent {
                        let matched = diagram.apply(BooleanOp::And, old.body.active, same)?;
                        present = diagram.apply(BooleanOp::Or, present, matched)?;
                    }
                }
                let absent = diagram.negate(row.body.active)?;
                let valid = diagram.apply(BooleanOp::Or, absent, present)?;
                exact = diagram.apply(BooleanOp::And, exact, valid)?;
            }
            matches.push(candidates);
        }
        exact = diagram.constrain(exact, domain)?;
        let not_exact = diagram.negate(exact)?;
        let general = diagram.apply(BooleanOp::And, active, not_exact)?;
        let general = diagram.constrain(general, domain)?;
        let transition = if general != ZERO {
            let mut transitioning = Vec::new();
            let mut measured = Vec::new();
            diagram.charge(self.rows.len())?;
            for row in &self.rows {
                let selected = diagram.apply(BooleanOp::And, row.body.active, general)?;
                if selected != ZERO {
                    let mut selected_row = row.clone();
                    selected_row.body.active = selected;
                    transitioning.push(selected_row);
                }
            }
            for (flow, row) in &incoming {
                let mut row = row.clone();
                row.body.active = diagram.apply(BooleanOp::And, row.body.active, general)?;
                if row.body.active == ZERO {
                    continue;
                }
                if !flow.end.is_empty() {
                    return Err(GuardedFlowError::Invalid(
                        "stabilizer-span transitions require boundary consumer flows",
                    ));
                }
                if flow.skip_unmatched {
                    let mut matched = ZERO;
                    for old in &transitioning {
                        let same = old.same_body(&row, diagram)?;
                        let same = diagram.apply(BooleanOp::And, same, old.body.active)?;
                        matched = diagram.apply(BooleanOp::Or, matched, same)?;
                    }
                    row.body.active = diagram.apply(BooleanOp::And, row.body.active, matched)?;
                }
                if row.body.active != ZERO {
                    measured.push(row);
                }
            }
            // Validate both spans before consuming even an exact match on
            // the complementary domain.
            Guarded {
                engine: self,
                diagram,
                domain,
            }
            .transition(transitioning, measured)?
        } else {
            Transition {
                checks: Vec::new(),
                latent: Vec::new(),
            }
        };
        // Constant consumers only change matched rows. Keep their slots stable
        // until enough are empty to amortize compaction. Relays and span changes
        // retain the full ordered path below, including detector-center order.
        let incremental = general == ZERO
            && self.conditional.is_empty()
            && self.latent.is_empty()
            && incoming.iter().all(|(flow, _)| flow.end.is_empty());
        let mut old = if incremental {
            Vec::new()
        } else {
            std::mem::take(&mut self.rows)
        };
        if exact != ZERO {
            for ((flow, row), candidates) in incoming.iter().zip(matches) {
                let mut combined = FlowRow::empty(ZERO);
                // Consuming matches changes availability, never their bodies.
                for (index, same) in candidates {
                    let previous = if incremental {
                        &mut self.rows[index]
                    } else {
                        &mut old[index]
                    };
                    let selected = diagram.apply(BooleanOp::And, exact, row.body.active)?;
                    let selected = diagram.apply(BooleanOp::And, selected, previous.body.active)?;
                    let selected = diagram.apply(BooleanOp::And, selected, same)?;
                    if selected == ZERO {
                        continue;
                    }
                    let closed = FlowRow::close_matching(row, previous, selected, diagram)?;
                    if combined.body.active == ZERO {
                        // The closed row's coefficients already imply selected.
                        combined = closed;
                    } else {
                        combined.multiply(&closed, selected, diagram)?;
                        combined.body.active =
                            diagram.apply(BooleanOp::Or, combined.body.active, selected)?;
                    }
                    let unselected = diagram.negate(selected)?;
                    previous.body.active =
                        diagram.apply(BooleanOp::And, previous.body.active, unselected)?;
                    if incremental {
                        previous.body.active = diagram.constrain(previous.body.active, domain)?;
                        if previous.body.active == ZERO {
                            diagram.charge(row.body.terms().len())?;
                            self.constant.remove(row.body.terms());
                            *previous = FlowRow::empty(ZERO);
                            self.vacant += 1;
                        }
                    }
                }
                if combined.body.active == ZERO {
                    continue;
                }
                if flow.end.is_empty() {
                    self.checks(combined, diagram, domain, &mut output)?;
                } else {
                    // The start relation owns measurements, markers, centers,
                    // and flow sign. The end adds only its canonical Y phase.
                    diagram.charge(flow.end.len().saturating_add(1))?;
                    let end = self.source_body(&flow.end, flow.guard);
                    combined.multiply(&end, combined.body.active, diagram)?;
                    self.rows.push(combined);
                }
            }
        }
        let keep = diagram.negate(general)?;
        for mut row in old {
            if general != ZERO {
                row.body.active = diagram.apply(BooleanOp::And, row.body.active, keep)?;
            }
            if row.body.active != ZERO {
                self.rows.push(row);
            }
        }
        for update in transition.updates(creators) {
            match update {
                Update::Check(row) => self.checks(row, diagram, domain, &mut output)?,
                Update::Latent(rows) => self.rows.extend(rows),
                Update::Creator(row) if row.body.terms().is_empty() => {
                    self.checks(row, diagram, domain, &mut output)?
                }
                Update::Creator(row) if incremental => {
                    self.insert_constant(row, diagram, domain)?
                }
                Update::Creator(row) => self.rows.push(row),
            }
        }
        if !incremental {
            self.compact(diagram, domain)?;
        } else if self.vacant > self.rows.len() / 2 {
            self.compact_constant(diagram, domain)?;
        }
        Ok(output)
    }

    /// End the physical lifetimes consumed by a destructive boundary.
    ///
    /// Project latent joint checks onto the kernel of both axes of every
    /// consumed input. Keep signed products that cancel there, including
    /// conditional survivors. Ordinary flows remain for the final check.
    ///
    /// # Errors
    ///
    /// Returns a resource error when projecting the signed row space
    /// exhausts the Boolean budget.
    pub fn retire(
        &mut self,
        flows: &[BoundaryFlow<M>],
        diagram: &mut BooleanDecisionDiagram,
        domain: DecisionId,
    ) -> Result<(), GuardedFlowError> {
        if self.latent.is_empty() {
            return Ok(());
        }
        let mut erased = BTreeMap::new();
        diagram.charge(flows.len())?;
        for flow in flows {
            diagram.charge(flow.start.len())?;
            for (q, _) in &flow.start {
                let Some(&index) = self.qubits.get(&q.to_array()) else {
                    continue;
                };
                let guard = erased.entry(index).or_insert(ZERO);
                *guard = diagram.apply(BooleanOp::Or, *guard, flow.guard)?;
            }
        }
        let mut affected = Vec::new();
        let mut indices = Vec::new();
        diagram.charge(self.latent.len())?;
        for &index in &self.latent {
            let row = &self.rows[index];
            let terms = row.body.terms();
            diagram.charge(terms.len())?;
            if terms
                .iter()
                .any(|&(col, _)| erased.contains_key(&(col / 2)))
            {
                diagram.charge(row.parity.len().saturating_add(row.centers.len()))?;
                affected.push(row.clone());
                indices.push(index);
            }
        }
        if affected.is_empty() {
            return Ok(());
        }
        let mut algebra = Guarded {
            engine: self,
            diagram,
            domain,
        };
        let mut space = algebra.space(&affected, &[], true)?;
        for (index, guard) in erased {
            for column in [2 * index, 2 * index + 1] {
                space.eliminate_linear(&[(column, guard)], algebra.diagram)?;
            }
        }
        let mut keep = Vec::new();
        for witness in space.into_rows(algebra.diagram)? {
            let mut product = algebra.product(&witness, &affected, &[])?;
            product.latent = true;
            keep.push(product);
        }
        for index in indices {
            self.rows[index].body.active = ZERO;
        }
        self.rows.extend(keep);
        self.compact(diagram, domain)
    }

    fn insert_constant(
        &mut self,
        mut row: FlowRow<M>,
        diagram: &mut BooleanDecisionDiagram,
        domain: DecisionId,
    ) -> Result<(), GuardedFlowError> {
        row.body.active = diagram.constrain(row.body.active, domain)?;
        if row.body.active == ZERO {
            return Ok(());
        }
        diagram.charge(row.body.terms().len().saturating_add(1))?;
        if let Some(indices) = self.constant.get(row.body.terms()) {
            self.rows[indices[0]].merge_disjoint(row, diagram, domain)?;
        } else {
            self.constant
                .insert(row.body.terms().to_vec(), vec![self.rows.len()]);
            self.rows.push(row);
        }
        Ok(())
    }

    fn compact_constant(
        &mut self,
        diagram: &mut BooleanDecisionDiagram,
        domain: DecisionId,
    ) -> Result<(), GuardedFlowError> {
        // Incremental appends keep one constant, nonlatent row per key.
        // Constrain first so a resource error cannot leave the index half remapped.
        diagram.charge(self.rows.len())?;
        let actives = self
            .rows
            .iter()
            .map(|row| diagram.constrain(row.body.active, domain))
            .collect::<Result<Vec<_>, _>>()?;
        diagram.charge(self.rows.iter().fold(0usize, |work, row| {
            if row.body.terms().is_empty() {
                work
            } else {
                work.saturating_add(row.body.terms().len().saturating_add(1))
            }
        }))?;
        let mut next = 0;
        let mut actives = actives.into_iter();
        let constant = &mut self.constant;
        self.rows.retain_mut(|row| {
            let active = actives.next().expect("one activity per boundary row");
            if active == ZERO {
                if !row.body.terms().is_empty() {
                    constant.remove(row.body.terms());
                }
                return false;
            }
            row.body.active = active;
            let indices = constant
                .get_mut(row.body.terms())
                .expect("incremental boundary row has a constant key");
            debug_assert_eq!(indices.len(), 1);
            indices[0] = next;
            next += 1;
            true
        });
        self.vacant = 0;
        Ok(())
    }

    fn compact(
        &mut self,
        diagram: &mut BooleanDecisionDiagram,
        domain: DecisionId,
    ) -> Result<(), GuardedFlowError> {
        let mut indices = FxHashMap::default();
        let mut rows: Vec<FlowRow<M>> = Vec::new();
        diagram.charge(self.rows.len())?;
        for mut row in std::mem::take(&mut self.rows) {
            row.body.active = diagram.constrain(row.body.active, domain)?;
            if row.body.active == ZERO {
                continue;
            }
            diagram.charge(row.body.terms().len())?;
            let key = (row.latent, row.body.terms().to_vec());
            if let Some(&index) = indices.get(&key) {
                let previous: &mut FlowRow<M> = &mut rows[index];
                previous.merge_disjoint(row, diagram, domain)?;
            } else {
                indices.insert(key, rows.len());
                rows.push(row);
            }
        }
        self.rows = rows;
        self.constant.clear();
        self.conditional.clear();
        self.latent.clear();
        self.vacant = 0;
        for (index, row) in self.rows.iter().enumerate() {
            diagram.charge(row.body.terms().len().saturating_add(1))?;
            if row.body.terms().iter().all(|&(_, bit)| bit == ONE) {
                self.constant
                    .entry(row.body.terms().to_vec())
                    .or_default()
                    .push(index);
            } else {
                self.conditional.push(index);
            }
            if row.latent {
                self.latent.push(index);
            }
        }
        Ok(())
    }

    fn checks(
        &self,
        row: FlowRow<M>,
        diagram: &mut BooleanDecisionDiagram,
        domain: DecisionId,
        output: &mut Vec<GuardedCheck<M>>,
    ) -> Result<(), GuardedFlowError> {
        let conflict = diagram.apply(BooleanOp::And, row.discard, row.restart)?;
        let conflict = diagram.apply(BooleanOp::And, row.body.active, conflict)?;
        if diagram.constrain(conflict, domain)? != ZERO {
            return Err(GuardedFlowError::Invalid(
                "stabilizer-span transition mixes discard and restart components",
            ));
        }
        let keep = diagram.negate(row.discard)?;
        let active = diagram.apply(BooleanOp::And, row.body.active, keep)?;
        let active = diagram.constrain(active, domain)?;
        if active == ZERO {
            return Ok(());
        }
        let imaginary = diagram.apply(BooleanOp::And, active, row.phase[0])?;
        if diagram.constrain(imaginary, domain)? != ZERO {
            return Err(GuardedFlowError::Invalid(
                "non-Hermitian completed boundary flow",
            ));
        }
        let mut centers = row
            .centers
            .iter()
            .map(|(&center, &guard)| (Some(center), guard))
            .collect::<Vec<_>>();
        let centered = row
            .centers
            .values()
            .copied()
            .try_fold(ZERO, |value, guard| {
                diagram.apply(BooleanOp::Or, value, guard)
            })?;
        centers.push((None, diagram.negate(centered)?));
        for (center, guard) in centers {
            let guard = diagram.apply(BooleanOp::And, active, guard)?;
            for restart in [false, true] {
                let kind = if restart {
                    row.restart
                } else {
                    diagram.negate(row.restart)?
                };
                let guard = diagram.apply(BooleanOp::And, guard, kind)?;
                let guard = diagram.constrain(guard, domain)?;
                if guard == ZERO {
                    continue;
                }
                let mut parity = DetectorParity::<M>::default();
                let mut contributions = BTreeMap::<DecisionId, DetectorParity<M>>::new();
                for (&measurement, &coefficient) in &row.parity {
                    let coefficient = diagram.apply(BooleanOp::And, guard, coefficient)?;
                    let coefficient = diagram.constrain(coefficient, domain)?;
                    if coefficient == ZERO {
                        continue;
                    }
                    let term = DetectorParity::<M>::from_measurements([measurement]);
                    if coefficient == guard {
                        parity.xor_assign(&term);
                    } else {
                        contributions
                            .entry(coefficient)
                            .or_default()
                            .xor_assign(&term);
                    }
                }
                let sign = diagram.apply(BooleanOp::And, guard, row.phase[1])?;
                let sign = diagram.constrain(sign, domain)?;
                if sign == guard {
                    parity = parity.with_sign(true);
                } else if sign != ZERO {
                    contributions
                        .entry(sign)
                        .or_default()
                        .xor_assign(&DetectorParity::<M>::default().with_sign(true));
                }
                if !parity.terms().is_empty() || parity.sign() || !contributions.is_empty() {
                    output.push(GuardedCheck {
                        guard,
                        parity,
                        contributions,
                        center,
                        restart,
                    });
                }
            }
        }
        Ok(())
    }

    pub fn finish(
        self,
        diagram: &mut BooleanDecisionDiagram,
        domain: DecisionId,
    ) -> Result<(), GuardedFlowError> {
        for row in &self.rows {
            if !row.latent && diagram.constrain(row.body.active, domain)? != ZERO {
                return Err(GuardedFlowError::Invalid("unterminated boundary flows"));
            }
        }
        Ok(())
    }
}

struct Guarded<'a, M> {
    engine: &'a GuardedFlowEngine<M>,
    diagram: &'a mut BooleanDecisionDiagram,
    domain: DecisionId,
}

impl<M: Copy + Ord> Guarded<'_, M> {
    // Preserve pivot priority across the two slices. Only the intersection
    // and quotient need source columns to replay the signed product.
    fn space(
        &mut self,
        old: &[FlowRow<M>],
        incoming: &[FlowRow<M>],
        witnesses: bool,
    ) -> Result<BooleanRowSpace, GuardedFlowError> {
        let mut space = BooleanRowSpace::default();
        let width = self.engine.qubits.len() * 2;
        self.diagram
            .charge(old.len().saturating_add(incoming.len()))?;
        for (index, source) in old.iter().chain(incoming).enumerate() {
            self.diagram.charge(
                source
                    .body
                    .terms()
                    .len()
                    .saturating_add(usize::from(witnesses)),
            )?;
            let mut row = source.body.clone();
            if witnesses {
                row.set(width + index, ONE);
            }
            space.push(row, self.diagram)?;
        }
        Ok(space)
    }

    fn kernel(&mut self, mut rows: BooleanRowSpace) -> Result<Vec<BooleanRow>, GuardedFlowError> {
        for column in self.columns(&rows)? {
            rows.eliminate_column(column, self.diagram)?;
        }
        Ok(rows.into_rows(self.diagram)?)
    }

    fn check_independent(&mut self, sources: &[FlowRow<M>]) -> Result<(), GuardedFlowError> {
        let space = self.space(sources, &[], false)?;
        for dependent in self.kernel(space)? {
            if self.diagram.constrain(dependent.active, self.domain)? != ZERO {
                return Err(GuardedFlowError::Invalid(
                    "boundary flow generators are not independent",
                ));
            }
        }
        Ok(())
    }

    fn columns(&mut self, rows: &BooleanRowSpace) -> Result<BTreeSet<usize>, GuardedFlowError> {
        self.diagram.charge(rows.columns().len())?;
        let width = self.engine.qubits.len() * 2;
        Ok(rows.columns().filter(|&column| column < width).collect())
    }
}

impl<M: Copy + Ord> FlowAlgebra for Guarded<'_, M> {
    type Row = FlowRow<M>;
    type Error = GuardedFlowError;
    type Witness = BooleanRow;
    type Factor = DecisionId;
    type Commuting = (BooleanRowSpace, Vec<FlowRow<M>>);

    fn check_incoming(&mut self, incoming: &[Self::Row]) -> Result<(), Self::Error> {
        self.check_independent(incoming)
    }

    fn checked_kernel(
        &mut self,
        old: &[Self::Row],
        incoming: &[Self::Row],
    ) -> Result<Vec<BooleanRow>, Self::Error> {
        self.check_independent(old)?;
        let space = self.space(old, incoming, true)?;
        self.kernel(space)
    }

    fn identity(&mut self, witness: &BooleanRow) -> Result<Self::Row, Self::Error> {
        let width = self.engine.qubits.len() * 2;
        self.diagram.charge(witness_terms(witness, width).len())?;
        Ok(FlowRow::empty(witness.active))
    }

    fn factors<'a>(
        &self,
        witness: &'a BooleanRow,
        range: std::ops::Range<usize>,
    ) -> impl Iterator<Item = (usize, DecisionId)> + 'a {
        let width = self.engine.qubits.len() * 2;
        witness_terms(witness, width + range.start)
            .iter()
            .take_while(move |&&(column, _)| column < width + range.end)
            .map(move |&(column, factor)| (column - width, factor))
    }

    fn multiply(
        &mut self,
        target: &mut Self::Row,
        source: &Self::Row,
        factor: DecisionId,
    ) -> Result<(), Self::Error> {
        let factor = self
            .diagram
            .apply(BooleanOp::And, target.body.active, factor)?;
        target.multiply(source, factor, self.diagram)
    }

    fn commutations(
        &mut self,
        old: Vec<Self::Row>,
        _: &[Self::Row],
    ) -> Result<Self::Commuting, Self::Error> {
        Ok((self.space(&old, &[], true)?, old))
    }

    fn eliminate(
        &mut self,
        space: &mut Self::Commuting,
        _: usize,
        measured: &Self::Row,
    ) -> Result<(), Self::Error> {
        // Each term of the symplectic sum is gated by the measurement.
        self.diagram.charge(measured.body.terms().len())?;
        let terms = measured
            .body
            .terms()
            .iter()
            .map(|&(column, value)| {
                self.diagram
                    .apply(BooleanOp::And, measured.body.active, value)
                    .map(|weight| (column ^ 1, weight))
            })
            .collect::<Result<Vec<_>, _>>()?;
        space.0.eliminate_linear(&terms, self.diagram)?;
        Ok(())
    }

    fn quotient(
        &mut self,
        (space, old): Self::Commuting,
        mut sources: Vec<Self::Row>,
    ) -> Result<Vec<Self::Row>, Self::Error> {
        let first_old = self.engine.qubits.len() * 2 + sources.len();
        for witness in space.into_rows(self.diagram)? {
            sources.push(self.product(&witness, &old, &[])?);
        }
        let mut rows = self.space(&sources, &[], true)?;
        let mut latent = Vec::new();
        for column in self.columns(&rows)? {
            let mut pivot = rows.eliminate_column(column, self.diagram)?;
            let witnesses = witness_terms(&pivot, first_old);
            self.diagram.charge(witnesses.len())?;
            let from_old = witnesses
                .iter()
                .try_fold(ZERO, |value, &(_, coefficient)| {
                    self.diagram.apply(BooleanOp::Or, value, coefficient)
                })?;
            pivot.active = self.diagram.apply(BooleanOp::And, pivot.active, from_old)?;
            if pivot.active != ZERO {
                let mut row = self.product(&pivot, &sources, &[])?;
                row.latent = true;
                latent.push(row);
            }
        }
        Ok(latent)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::ivec2;

    #[test]
    fn retiring_a_patch_keeps_signed_products_and_other_branches() {
        let mut diagram = BooleanDecisionDiagram::default();
        let control = diagram.make_node(0, ZERO, ONE).unwrap();
        let mut engine = GuardedFlowEngine::<usize>::default();
        let paulis = |q| PauliMap::from_unique_entries([(ivec2(q, 0), Pauli::Y)]);
        for (q, sign) in [(1, ZERO), (2, ONE)] {
            let pair =
                PauliMap::from_unique_entries([(ivec2(0, 0), Pauli::Y), (ivec2(q, 0), Pauli::Z)]);
            let mut row = engine.source_body(&pair, ONE);
            row.latent = true;
            row.parity.insert(q as usize, ONE);
            row.phase[1] = sign;
            engine.rows.push(row);
        }
        let mut unrelated = engine.source_body(&paulis(3), ONE);
        unrelated.latent = true;
        engine.rows.push(unrelated);
        engine.compact(&mut diagram, ONE).unwrap();
        let closure = BoundaryFlow {
            guard: control,
            start: paulis(0),
            end: PauliMap::default(),
            measurements: vec![],
            center: None,
            sign: false,
            marker: FlowMarker::Detector,
            skip_unmatched: false,
        };
        engine.retire(&[closure], &mut diagram, ONE).unwrap();
        // Measuring 0 leaves -Z1 Z2 and Y3. With the measurement
        // disabled the original three-dimensional span survives.
        for erased in [false, true] {
            let enabled = |bit| diagram.evaluate(bit, |_| erased);
            let mut rows = engine.rows.iter().filter(|r| enabled(r.body.active));
            assert_eq!(rows.clone().count(), if erased { 2 } else { 3 });
            if erased {
                assert!(
                    rows.clone()
                        .all(|row| !enabled(row.body.get(0)) && !enabled(row.body.get(1)))
                );
                let pair = rows.find(|row| enabled(row.body.get(3))).unwrap();
                assert!(enabled(pair.body.get(5)));
                assert!(!enabled(pair.phase[0]));
                assert!(enabled(pair.phase[1]));
                assert!(enabled(pair.parity[&1]) && enabled(pair.parity[&2]));
            }
        }
    }

    #[test]
    fn exact_closure_matches_ordered_signed_product() {
        let mut diagram = BooleanDecisionDiagram::default();
        let a = diagram.make_node(0, ZERO, ONE).unwrap();
        let b = diagram.make_node(1, ZERO, ONE).unwrap();
        let not_a = diagram.negate(a).unwrap();
        let mut engine = GuardedFlowEngine::default();
        let bodies = [
            PauliMap::from_unique_entries([(ivec2(0, 0), Pauli::X)]),
            PauliMap::from_unique_entries([(ivec2(0, 0), Pauli::Z)]),
            PauliMap::from_unique_entries([(ivec2(0, 0), Pauli::Y)]),
            PauliMap::from_unique_entries([(ivec2(0, 0), Pauli::Y), (ivec2(1, 0), Pauli::Y)]),
        ];
        let phases = [[ZERO, ZERO], [ONE, ZERO], [ZERO, ONE], [ONE, ONE], [a, b]];
        for body in &bodies {
            for source_sign in [false, true] {
                for &previous_phase in &phases {
                    for conditional in [false, true] {
                        let mut source = engine.source_body(body, ONE);
                        let mut previous = source.clone();
                        if source_sign {
                            source.phase[1] = diagram.negate(source.phase[1]).unwrap();
                        }
                        previous.phase = previous_phase;
                        source.parity.insert(0, ONE);
                        source.parity.insert(1, a);
                        previous.parity.insert(0, ONE);
                        previous.parity.insert(2, b);
                        source.centers.insert([1, 0], a);
                        previous.centers.insert([2, 0], ONE);
                        if conditional {
                            for (column, _) in previous.body.terms().to_vec() {
                                previous.body.set(column, a);
                            }
                            previous.body.set(2 * engine.qubits.len(), not_a);
                        }
                        for (discard, restart) in [(ZERO, ZERO), (a, not_a), (a, b)] {
                            source.discard = discard;
                            previous.restart = restart;
                            let selected = source.same_body(&previous, &mut diagram).unwrap();
                            let mut expected = FlowRow::empty(selected);
                            expected.multiply(&source, selected, &mut diagram).unwrap();
                            expected
                                .multiply(&previous, selected, &mut diagram)
                                .unwrap();
                            let actual =
                                FlowRow::close_matching(&source, &previous, selected, &mut diagram)
                                    .unwrap();
                            assert_eq!(actual.body.active, expected.body.active);
                            assert_eq!(actual.body.terms(), expected.body.terms());
                            assert_eq!(actual.phase, expected.phase);
                            assert_eq!(actual.parity, expected.parity);
                            assert_eq!(actual.centers, expected.centers);
                            assert_eq!(actual.discard, expected.discard);
                            assert_eq!(actual.restart, expected.restart);
                            let mut expected_checks = Vec::new();
                            let mut actual_checks = Vec::new();
                            let expected_error = engine
                                .checks(expected, &mut diagram, ONE, &mut expected_checks)
                                .err()
                                .map(|error| error.to_string());
                            let actual_error = engine
                                .checks(actual, &mut diagram, ONE, &mut actual_checks)
                                .err()
                                .map(|error| error.to_string());
                            assert_eq!(actual_error, expected_error);
                            assert_eq!(actual_checks.len(), expected_checks.len());
                            for (actual, expected) in actual_checks.iter().zip(expected_checks) {
                                assert_eq!(actual.guard, expected.guard);
                                assert_eq!(actual.parity, expected.parity);
                                assert_eq!(actual.contributions, expected.contributions);
                                assert_eq!(actual.center, expected.center);
                                assert_eq!(actual.restart, expected.restart);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn constant_compaction_matches_generic_before_relay_and_gauge() {
        let mut diagram = BooleanDecisionDiagram::default();
        let a = diagram.make_node(0, ZERO, ONE).unwrap();
        let not_a = diagram.negate(a).unwrap();
        let pair =
            |pauli| PauliMap::from_unique_entries([(ivec2(20, 0), pauli), (ivec2(21, 0), pauli)]);
        let mut fast = GuardedFlowEngine::default();
        let mut bodies = (0..6)
            .map(|index| PauliMap::from_unique_entries([(ivec2(index, 0), Pauli::X)]))
            .collect::<Vec<_>>();
        bodies.extend([
            pair(Pauli::X),
            pair(Pauli::Z),
            PauliMap::from_unique_entries([(ivec2(30, 0), Pauli::X)]),
        ]);
        for (index, body) in bodies.iter().enumerate() {
            let mut row = fast.source_body(body, if index == 8 { not_a } else { ONE });
            row.parity.insert(index as u32, ONE);
            fast.insert_constant(row, &mut diagram, ONE).unwrap();
        }
        for index in 0..6 {
            let key = fast.rows[index].body.terms().to_vec();
            fast.constant.remove(&key);
            fast.rows[index] = FlowRow::empty(ZERO);
            fast.vacant += 1;
        }
        let mut generic = GuardedFlowEngine {
            qubits: fast.qubits.clone(),
            rows: fast.rows.clone(),
            constant: fast.constant.clone(),
            conditional: fast.conditional.clone(),
            latent: fast.latent.clone(),
            vacant: fast.vacant,
        };
        let mut generic_diagram = diagram.clone();
        fast.compact_constant(&mut diagram, a).unwrap();
        generic.compact(&mut generic_diagram, a).unwrap();
        assert_eq!(fast.constant, generic.constant);
        assert_eq!(fast.vacant, generic.vacant);
        assert_eq!(fast.rows.len(), generic.rows.len());
        for (fast, generic) in fast.rows.iter().zip(&generic.rows) {
            assert_eq!(fast.body.active, generic.body.active);
            assert_eq!(fast.body.terms(), generic.body.terms());
            assert_eq!(fast.phase, generic.phase);
            assert_eq!(fast.parity, generic.parity);
            assert_eq!(fast.centers, generic.centers);
            assert_eq!(
                (fast.discard, fast.restart),
                (generic.discard, generic.restart)
            );
        }
        let flow = |start, end, record| BoundaryFlow {
            guard: a,
            start,
            end,
            measurements: vec![record],
            sign: false,
            center: Some([record as i32, 0]),
            marker: FlowMarker::Detector,
            skip_unmatched: false,
        };
        let groups = [
            vec![flow(pair(Pauli::X), pair(Pauli::X), 40)],
            vec![
                flow(pair(Pauli::Y), PauliMap::empty(), 41),
                flow(PauliMap::empty(), pair(Pauli::Y), 42),
            ],
        ];
        for group in &groups {
            let fast_checks = fast.append(group, &mut diagram, a).unwrap();
            let generic_checks = generic.append(group, &mut generic_diagram, a).unwrap();
            assert_eq!(fast_checks.len(), generic_checks.len());
            for (fast, generic) in fast_checks.iter().zip(&generic_checks) {
                assert_eq!(fast.guard, generic.guard);
                assert_eq!(fast.parity, generic.parity);
                assert_eq!(fast.contributions, generic.contributions);
                assert_eq!(fast.center, generic.center);
                assert_eq!(fast.restart, generic.restart);
            }
        }
    }

    #[test]
    fn constant_boundary_appends_scale_with_changed_rows() {
        let run = |count: u32| {
            let mut diagram = BooleanDecisionDiagram::default();
            let a = diagram.make_node(0, ZERO, ONE).unwrap();
            let not_a = diagram.negate(a).unwrap();
            let domain = diagram.make_node(1, ZERO, ONE).unwrap();
            let mut engine = GuardedFlowEngine::default();
            let flow = |index, guard, create, record, sign| {
                let body = PauliMap::from_unique_entries([(ivec2(index as i32, 0), Pauli::Y)]);
                BoundaryFlow {
                    guard,
                    start: if create {
                        PauliMap::empty()
                    } else {
                        body.clone()
                    },
                    end: if create { body } else { PauliMap::empty() },
                    measurements: vec![record],
                    sign,
                    center: Some([record as i32, 0]),
                    marker: FlowMarker::Detector,
                    skip_unmatched: false,
                }
            };
            // Disjoint creators merge under one cached body. Each first
            // consumer leaves a guarded remainder for the second pass.
            for index in 0..count {
                for (guard, offset) in [(a, 0), (not_a, count)] {
                    engine
                        .append(
                            &[flow(index, guard, true, index + offset, offset != 0)],
                            &mut diagram,
                            domain,
                        )
                        .unwrap();
                }
            }
            for (guard, offset) in [(a, 0), (not_a, count)] {
                for index in 0..count {
                    let record = 2 * count + index + offset;
                    let checks = engine
                        .append(
                            &[flow(index, guard, false, record, false)],
                            &mut diagram,
                            domain,
                        )
                        .unwrap();
                    assert_eq!(checks.len(), 1);
                    assert_eq!(checks[0].guard, guard);
                    assert_eq!(checks[0].center, Some([record as i32, 0]));
                    assert_eq!(
                        checks[0].parity,
                        DetectorParity::from_measurements([index + offset, record,])
                            .with_sign(offset != 0)
                    );
                    assert!(checks[0].contributions.is_empty());
                }
            }
            engine.finish(&mut diagram, domain).unwrap();
            diagram.steps()
        };
        let small = run(32);
        let large = run(128);
        assert!(large < 5 * small, "append work: 32={small}, 128={large}");
    }

    #[test]
    fn sparse_witness_products_preserve_signed_order_and_center_precedence() {
        let mut diagram = BooleanDecisionDiagram::default();
        let a = diagram.make_node(0, ZERO, ONE).unwrap();
        let b = diagram.make_node(1, ZERO, ONE).unwrap();
        let mut engine = GuardedFlowEngine::default();
        let sources = (0..100)
            .map(|index| {
                engine
                    .source(
                        &BoundaryFlow {
                            guard: ONE,
                            start: PauliMap::empty(),
                            end: PauliMap::from_unique_entries([(
                                ivec2(0, 0),
                                [Pauli::X, Pauli::Z, Pauli::Y][index as usize % 3],
                            )]),
                            measurements: vec![index as u32],
                            sign: index % 2 == 0,
                            center: Some([index, 0]),
                            marker: FlowMarker::Detector,
                            skip_unmatched: false,
                        },
                        true,
                        &mut diagram,
                    )
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let width = engine.qubits.len() * 2;
        let combination = BooleanRow::from_terms(
            ONE,
            [(0, a), (width + 1, ONE), (width + 47, a), (width + 95, b)],
        );
        for first in [0, 50, sources.len()] {
            let actual = Guarded {
                engine: &engine,
                diagram: &mut diagram,
                domain: ONE,
            }
            .product(&combination, &sources[..first], &sources[first..])
            .unwrap();
            let mut expected = FlowRow::empty(ONE);
            // The former replay visited every source, including zero witnesses.
            for index in (first..sources.len()).chain(0..first) {
                let factor = diagram
                    .apply(
                        BooleanOp::And,
                        combination.active,
                        combination.get(width + index),
                    )
                    .unwrap();
                expected
                    .multiply(&sources[index], factor, &mut diagram)
                    .unwrap();
            }
            assert_eq!(actual.body.active, expected.body.active);
            assert_eq!(actual.body.terms(), expected.body.terms());
            assert_eq!(actual.phase, expected.phase);
            assert_eq!(actual.parity, expected.parity);
            assert_eq!(actual.centers, expected.centers);
            assert_eq!(
                (actual.discard, actual.restart),
                (expected.discard, expected.restart)
            );
        }
    }
}
