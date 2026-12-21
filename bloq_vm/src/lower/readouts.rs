//! Unconditional shared record packets are an implementation of a local
//! accumulation. In particular their presence must not renumber the physical
//! actors (the VM seeds each actor by task id).
use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::*;

#[derive(Default)]
pub(super) struct PacketPlan {
    packets: FxHashSet<BloqNodeId>,
    pending: Vec<(TaskId, BloqNodeId)>,
}

impl PacketPlan {
    /// Keep the ordinary order of observable, boundary and quantum tasks.
    /// Visit record packets as soon as their sources are ready, but allocate
    /// their implementation tasks after the visible tasks. This is equivalent
    /// to contracting the packet DAG without expanding its transitive edges.
    pub(super) fn schedule(
        level: &SubGraph,
        recipes: &bloq_ir::RecipePool,
        path: &LevelPath,
        waits: &DynamicWaits,
        implicit_demands: &FxHashSet<BloqNodeId>,
        order: &mut Vec<BloqNodeId>,
    ) -> Self {
        let mut plan = Self::default();
        // An attempt or a discard can own the lifetime of a record. Only
        // move data-only packet DAGs within a single unconditional scope.
        if *path != LevelPath::default()
            || level.nodes().any(|(_, node)| {
                node.activation.is_some()
                    || node.try_region().is_some()
                    || matches!(node.try_classical(), Some(ClassicalNode::Discard { .. }))
            })
        {
            return plan;
        }
        // Neither a boundary export nor a seam guard has to appear in
        // the producer's ordinary outgoing edges.
        let exports: FxHashSet<_> = level.boundary_outputs().iter().copied().collect();
        for &id in order.iter() {
            let Some(classical @ ClassicalNode::Observable { index: None, .. }) =
                level[id].try_classical()
            else {
                continue;
            };
            if classical.readout_operators(recipes).next().is_some()
                || level[id].provenance != NodeProvenance::None
            {
                continue;
            }
            let mut records = classical.readout_measurements(recipes).next().is_some();
            if level.incoming(id).all(|edge| match edge.edge {
                BloqEdge::Order => level[edge.source].try_quantum().is_some(),
                BloqEdge::Compose { .. } => {
                    records = true;
                    plan.packets.contains(&edge.source)
                }
                _ => false,
            }) && records
            {
                plan.packets.insert(id);
            }
        }
        let mut rejected = Vec::new();
        for &id in &plan.packets {
            let mut uses = level.outgoing(id).peekable();
            if uses.peek().is_none()
                || !uses.all(|edge| {
                    matches!(edge.edge, BloqEdge::Compose { .. })
                        && (plan.packets.contains(&edge.target)
                            || matches!(
                                level[edge.target].try_classical(),
                                Some(ClassicalNode::Observable { index: Some(_), .. })
                            ))
                })
                || exports.contains(&id)
                || implicit_demands.contains(&id)
                || level.value_output().is_some_and(|output| output.node == id)
            {
                rejected.push(id);
            }
        }
        // A deferred packet needs only packet inputs, and its consumers
        // must be packets or complete observables. Propagate rejection in
        // both directions, visiting each removed packet's edges just once.
        while let Some(id) = rejected.pop() {
            if !plan.packets.remove(&id) {
                continue;
            }
            let parents = level.incoming(id).map(|edge| edge.source);
            let children = level.outgoing(id).map(|edge| edge.target);
            rejected.extend(
                parents
                    .chain(children)
                    .filter(|other| plan.packets.contains(other)),
            );
        }
        if !plan
            .packets
            .iter()
            .any(|&id| level.outgoing(id).nth(1).is_some())
        {
            return Self::default();
        }

        let key = |id: BloqNodeId| {
            // Vacant graph slots need not be reused in the same order
            // after a codec round trip. Virtual waits follow original nodes
            // in their insertion order regardless of that allocation detail.
            if plan.packets.contains(&id) {
                Reverse((0, id.0 as usize, id))
            } else if let Some(wait) = waits.get(&(path.clone(), id)) {
                Reverse((2, wait.ordinal, id))
            } else {
                Reverse((1, id.0 as usize, id))
            }
        };
        let mut remaining = FxHashMap::default();
        let mut ready = BinaryHeap::new();
        for &id in order.iter() {
            let count = level.incoming(id).count();
            remaining.insert(id, count);
            if count == 0 {
                ready.push(key(id));
            }
        }
        let mut packets = Vec::with_capacity(plan.packets.len());
        order.clear();
        while let Some(Reverse((_, _, id))) = ready.pop() {
            if plan.packets.contains(&id) {
                packets.push(id);
            } else {
                order.push(id);
            }
            for edge in level.outgoing(id) {
                let count = remaining.get_mut(&edge.target).expect("scheduled target");
                *count -= 1;
                if *count == 0 {
                    ready.push(key(edge.target));
                }
            }
        }
        order.extend(packets);
        plan
    }

    pub(super) fn contains(&self, id: BloqNodeId) -> bool {
        self.packets.contains(&id)
    }

    pub(super) fn defer(&mut self, task: TaskId, id: BloqNodeId) {
        self.pending.push((task, id));
    }

    pub(super) fn finish(
        self,
        cx: &mut LowerCx<'_, '_>,
        level: &SubGraph,
        path: &LevelPath,
        nodes: &FxHashMap<BloqNodeId, LoweredNode>,
        stream: &mut Vec<TaskId>,
    ) -> Result<(), LowerError> {
        for (task, id) in self.pending {
            let mut dependencies = cx.tasks[task as usize].dependencies.to_vec();
            let mut bits = Vec::new();
            for input in level.data_inputs(id) {
                if self.packets.contains(&input.producer) {
                    let producer = nodes[&input.producer];
                    dependencies.push(producer.entry);
                    bits.push(producer.raw.expect("record packet produces a bit"));
                }
            }
            let Some(classical @ ClassicalNode::Observable { .. }) = level[id].try_classical()
            else {
                unreachable!()
            };
            if classical
                .readout_measurements(cx.bloq.recipes())
                .next()
                .is_some()
            {
                let parity = cx.readout_parity(classical)?;
                let bit = cx.alloc_bit()?;
                let local = cx.push_task(Task {
                    label: task_label(path, id, "local_packet"),
                    release: 0.0,
                    source: None,
                    dependencies: cx.tasks[task as usize].dependencies.clone(),
                    activation: None,
                    output: Some(bit),
                    qubits: Box::new([]),
                    duration: 0.0,
                    instruction: Instruction::Accumulate(parity),
                })?;
                cx.set_task_origin(
                    local,
                    task_origin(TaskFunction::Classical, std::iter::empty()),
                );
                stream.push(local);
                cx.observable_parts
                    .entry(nodes[&id].entry)
                    .or_default()
                    .push(local);
                dependencies.push(local);
                bits.push(bit);
            }
            let target = &mut cx.tasks[task as usize];
            target.dependencies = dependencies.into_boxed_slice();
            target.instruction = Instruction::ReadoutRecipe {
                bits: bits.into_boxed_slice(),
                bindings: Box::new([]),
            };
        }
        Ok(())
    }
}
