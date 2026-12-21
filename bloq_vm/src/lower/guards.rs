//! A joint membership table is only needed where choices interact. Keep the
//! original instance order: SEM-MERGE concatenates each tick in that order.
use super::*;

impl LowerCx<'_, '_> {
    /// The joint table mints records on the first row selecting an instance.
    /// Visit just those rows, retaining common members and any aliases within
    /// the row. Instantiation orders local ids by instance, not by tick.
    pub(super) fn reserve_group_records(
        &mut self,
        q: &bloq_ir::QuantumNode,
        slots: &[u32],
        predicates: &[ValueRef],
        analysis: &mut bloq_ir::lowering::PredicateAnalysis<'_>,
    ) -> Result<(), LowerError> {
        if q.instances.iter().all(|i| {
            self.bloq.templates()[i.template_id]
                .circuit
                .num_measurements()
                == 0
        }) {
            return Ok(());
        }
        let guards = bloq_ir::lowering::QuantumGuardIndex::new(q);
        let mut common = Vec::new();
        let mut members = FxHashMap::<u32, Vec<usize>>::default();
        for (index, instance) in q.instances.iter().enumerate() {
            if self.bloq.templates()[instance.template_id]
                .circuit
                .num_measurements()
                == 0
            {
                continue;
            }
            if let Some(slot) = guards.instance(instance.id) {
                members.entry(slot).or_default().push(index);
            } else {
                common.push(index);
            }
        }
        for active in analysis.first_value_cover(predicates)? {
            let mut selected = common.clone();
            for index in active {
                if let Some(indices) = members.get(&slots[index]) {
                    selected.extend_from_slice(indices);
                }
            }
            if selected.is_empty() {
                continue;
            }
            selected.sort_unstable();
            let mut node = BloqNode::from_members(Vec::new());
            node.expect_quantum_mut().instances =
                selected.into_iter().map(|i| q.instances[i]).collect();
            let plan = node.emission_plan(self.bloq.templates())?;
            for (_, sources) in plan.grouped_measurements() {
                for source in sources {
                    self.record(source)?;
                }
            }
        }
        Ok(())
    }

    /// Partition consecutive instances at cuts crossed by neither a qubit
    /// nor a selector. Preserve authored order within each side table, and
    /// keep every parity contribution with the row it changes.
    pub(super) fn independent_groups(
        &self,
        id: BloqNodeId,
        node: &BloqNode,
        inputs: &FxHashMap<u32, BitId>,
        varying: &FxHashSet<BitId>,
    ) -> Result<Vec<BloqNode>, LowerError> {
        // Check registrations before slicing, including unreachable members.
        node.select_quantum_members(|_| Some(false))?;
        let q = node.expect_quantum();
        let tail = q.instances.len();
        let mut last: Vec<_> = (0..tail).collect();
        let mut first = FxHashMap::<BitId, usize>::default();
        let index = bloq_ir::lowering::QuantumGuardIndex::new(q);
        let mut detector = 0;
        let mut restart = 0;
        let mut qubits = FxHashMap::default();
        let mut shape = None;
        let mut checked = FxHashSet::default();
        for (i, instance) in q.instances.iter().enumerate() {
            if let Some(slot) = index.instance(instance.id) {
                let bit = self.required_slot(id, slot, inputs)?;
                let start = *first.entry(bit).or_insert(i);
                last[start] = i;
            }
            let Some(template) = self.bloq.templates().get(instance.template_id) else {
                return Ok(Vec::new());
            };
            if !template.detectors.is_empty() {
                detector = i;
            }
            if !template.restarts.is_empty() {
                restart = i;
            }
            // A common clock with one moment kind per occupied tick makes
            // component-wise concatenation identical to a single merged plan.
            // Mixed-kind ticks must go through normal joint lowering.
            if checked.insert(instance.template_id) {
                let Some(clock) = tick_clock(&template.circuit) else {
                    return Ok(Vec::new());
                };
                if *shape.get_or_insert_with(|| clock.clone()) != clock {
                    return Ok(Vec::new());
                }
            }
            for &qubit in template.qubits() {
                let qubit = self.qubit(qubit, instance.offset)?;
                let first = *qubits.entry(qubit).or_insert(i);
                last[first] = i;
            }
        }
        // Give side-only bits a position after the physical members.
        for guard in &q.guards {
            let bit = self.required_slot(id, guard.input, inputs)?;
            first.entry(bit).or_insert_with(|| {
                let pos = last.len();
                last.push(pos);
                pos
            });
        }

        // A row cannot appear before the preceding row (or any template
        // detector/restart). Join all selectors of that row at its position.
        let mut place =
            |cursor: &mut usize, enable: Option<u32>, terms: &[(u32, &NodeDetectorParity)]| {
                let mut earliest = usize::MAX;
                for slot in enable
                    .into_iter()
                    .chain(terms.iter().map(|&(slot, _)| slot))
                {
                    let pos = first[&inputs[&slot]];
                    earliest = earliest.min(pos);
                    *cursor = (*cursor).max(pos);
                }
                if earliest < *cursor {
                    last[earliest] = last[earliest].max(*cursor);
                }
                *cursor
            };
        let detectors = (0..q.detectors.len() as u32)
            .map(|i| {
                place(
                    &mut detector,
                    index.detector(i),
                    index.detector_contributions(i),
                )
            })
            .collect::<Vec<_>>();
        let bundles = (0..q.detector_bundles.len() as u32)
            .map(|i| place(&mut detector, index.bundle(i), &[]))
            .collect::<Vec<_>>();
        let restarts = (0..q.restarts.len() as u32)
            .map(|i| {
                place(
                    &mut restart,
                    index.restart(i),
                    index.restart_contributions(i),
                )
            })
            .collect::<Vec<_>>();
        // Give common members to the adjacent choice. No unconditional
        // (empty selector) table is needed in the executable.
        let mut guarded = vec![false; last.len()];
        for (&bit, &start) in &first {
            guarded[start] |= varying.contains(&bit);
        }
        let mut starts = vec![0];
        let mut end = 0;
        let mut have_guard = false;
        for i in 0..last.len() {
            if i > end && have_guard && guarded[i] {
                starts.push(i);
            }
            end = end.max(last[i]);
            have_guard |= guarded[i];
        }
        if starts.len() < 2 {
            return Ok(Vec::new());
        }
        let mut groups = Vec::with_capacity(starts.len());
        let mut offsets = Vec::with_capacity(starts.len());
        for (i, &start) in starts.iter().enumerate() {
            let end = starts.get(i + 1).copied().unwrap_or(last.len());
            let slice = |positions: &[usize]| {
                positions.partition_point(|&pos| pos < start)
                    ..positions.partition_point(|&pos| pos < end)
            };
            let (d, b, r) = (slice(&detectors), slice(&bundles), slice(&restarts));
            offsets.push((d.start as u32, b.start as u32, r.start as u32));
            let mut group = BloqNode::from_members(Vec::new());
            let part = group.expect_quantum_mut();
            part.instances
                .extend_from_slice(&q.instances[start.min(tail)..end.min(tail)]);
            part.detectors.extend_from_slice(&q.detectors[d]);
            part.detector_bundles
                .extend_from_slice(&q.detector_bundles[b]);
            part.restarts.extend_from_slice(&q.restarts[r]);
            groups.push(group);
        }
        for mut guard in q.guards.iter().cloned() {
            let pos = first[&inputs[&guard.input]];
            let index = starts.partition_point(|&start| start <= pos) - 1;
            let (d, b, r) = offsets[index];
            for row in &mut guard.detectors {
                *row -= d;
            }
            for row in &mut guard.detector_bundles {
                *row -= b;
            }
            for row in &mut guard.restarts {
                *row -= r;
            }
            for (row, _) in &mut guard.detector_parities {
                *row -= d;
            }
            for (row, _) in &mut guard.restart_parities {
                *row -= r;
            }
            groups[index].expect_quantum_mut().guards.push(guard);
        }
        Ok(groups)
    }
}

/// A lane can be aligned when the *whole* stage is guaranteed to execute,
/// even when individual tables have empty choices (common members or
/// collectively exhaustive predicates). Preserve the joint stream's clock.
pub(super) fn preserve_common_clock(
    q: &bloq_ir::QuantumNode,
    rows: &mut [QuantumAlternative],
    producers: &FxHashMap<u32, ValueRef>,
    analysis: &mut bloq_ir::lowering::PredicateAnalysis<'_>,
) -> Result<(), LowerError> {
    if !rows.iter().any(|row| row.stream.moments.is_empty()) {
        return Ok(());
    }
    let enabled_by = q.guards.iter().filter(|guard| !guard.instances.is_empty());
    let mut count = 0;
    let any_member = enabled_by
        .map(|guard| {
            count += guard.instances.len();
            vec![producers[&guard.input]]
        })
        .collect::<Vec<_>>();
    if count == q.instances.len() && analysis.coexist_without(&[], &any_member)? {
        return Ok(());
    }
    let Some(active) = rows.iter().find(|row| !row.stream.moments.is_empty()) else {
        return Ok(());
    };
    let clock: Box<[_]> = active
        .stream
        .moments
        .iter()
        .map(|moment| Moment {
            kind: moment.kind,
            duration: moment.duration,
            operations: Box::new([]),
        })
        .collect();
    for row in rows {
        if row.stream.moments.is_empty() {
            row.stream.moments.clone_from(&clock);
        }
    }
    Ok(())
}

fn tick_clock(circuit: &bloq_ir::circuit::CoordCircuit) -> Option<Vec<Option<MomentKind>>> {
    let ops = circuit.body(circuit.entry_body())?.ops();
    let mut clock = vec![None];
    for op in ops {
        if matches!(op, Op::Tick) {
            clock.push(None);
        } else {
            // Free-standing noise/feedback moments can attach across a tick.
            let kind = vm_moment_kind(op)?;
            let slot = clock.last_mut()?;
            if slot.is_some_and(|old| old != kind) {
                return None;
            }
            *slot = Some(kind);
        }
    }
    Some(clock)
}
