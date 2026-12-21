//! Bind circuit boundary flows to instance measurement ids and compiler errors.

use bloq_circuit::guarded_flow::{self, GuardedFlowError};
use bloq_ir::lowering::InstanceMeasurement;
use bloq_utils::boolean::{BooleanDecisionDiagram, DecisionId};

use crate::CompileError;

pub(super) type BoundaryFlow = guarded_flow::BoundaryFlow<InstanceMeasurement>;
pub(super) type GuardedCheck = guarded_flow::GuardedCheck<InstanceMeasurement>;

#[derive(Default)]
pub(super) struct GuardedFlowEngine(guarded_flow::GuardedFlowEngine<InstanceMeasurement>);

fn compile_error(error: GuardedFlowError) -> CompileError {
    match error {
        GuardedFlowError::Invalid(reason) => super::assembly(reason),
        GuardedFlowError::Resource(error) => error.into(),
    }
}

impl GuardedFlowEngine {
    pub(super) fn append(
        &mut self,
        flows: &[BoundaryFlow],
        diagram: &mut BooleanDecisionDiagram,
        domain: DecisionId,
    ) -> Result<Vec<GuardedCheck>, CompileError> {
        self.0.append(flows, diagram, domain).map_err(compile_error)
    }

    pub(super) fn finish(
        self,
        diagram: &mut BooleanDecisionDiagram,
        domain: DecisionId,
    ) -> Result<(), CompileError> {
        self.0.finish(diagram, domain).map_err(compile_error)
    }
}

#[cfg(test)]
mod tests {
    use bloq_circuit::{FlowMarker, PauliMap};
    use bloq_ir::NodeDetectorParity;
    use bloq_utils::{
        Pauli,
        boolean::{BooleanOp, DECISION_FALSE as ZERO, DECISION_TRUE as ONE},
    };
    use std::collections::BTreeMap;

    use super::*;
    use bloq_ir::lowering::TemplateInstanceId;
    use glam::ivec2;

    fn measurement(index: u32) -> InstanceMeasurement {
        InstanceMeasurement {
            instance: TemplateInstanceId(0),
            measurement: index,
        }
    }

    fn canonical(parities: Vec<NodeDetectorParity>) -> Vec<NodeDetectorParity> {
        let mut basis = BTreeMap::<InstanceMeasurement, NodeDetectorParity>::new();
        for mut parity in parities {
            loop {
                let pivot = parity.measurements().next();
                let Some(pivot) = pivot else {
                    break;
                };
                if let Some(row) = basis.get(&pivot) {
                    parity.xor_assign(row);
                } else {
                    basis.insert(pivot, parity);
                    break;
                }
            }
        }
        let pivots = basis.keys().copied().rev().collect::<Vec<_>>();
        for pivot in pivots {
            let row = basis[&pivot].clone();
            for (_, earlier) in basis.range_mut(..pivot) {
                if earlier.measurements().any(|term| term == pivot) {
                    earlier.xor_assign(&row);
                }
            }
        }
        basis.into_values().collect()
    }

    #[test]
    fn exact_joins_preserve_conditional_bodies_and_reachable_overlap() {
        for axis in [Pauli::X, Pauli::Y] {
            let mut diagram = BooleanDecisionDiagram::default();
            let a = diagram.make_node(0, ZERO, ONE).unwrap();
            let b = diagram.make_node(1, ZERO, ONE).unwrap();
            let overlap = diagram.apply(BooleanOp::And, a, b).unwrap();
            let domain = diagram.negate(overlap).unwrap();
            let x = PauliMap::from_unique_entries([(ivec2(0, 0), axis)]);
            let z = PauliMap::from_unique_entries([(ivec2(1, 0), Pauli::Z)]);
            let flow = |guard, start: &PauliMap, end: &PauliMap, record, sign| BoundaryFlow {
                guard,
                start: start.clone(),
                end: end.clone(),
                measurements: vec![measurement(record)],
                sign,
                center: Some([record as i32, 0]),
                marker: FlowMarker::Detector,
                skip_unmatched: false,
            };
            let empty = PauliMap::empty();
            let mut engine = GuardedFlowEngine::default();
            engine
                .append(
                    &[
                        flow(ONE, &empty, &x, 0, true),
                        flow(ONE, &empty, &z, 1, false),
                    ],
                    &mut diagram,
                    domain,
                )
                .unwrap();
            engine
                .append(
                    &[flow(a, &x, &x, 2, true), flow(b, &z, &z, 3, false)],
                    &mut diagram,
                    domain,
                )
                .unwrap();
            // Relays leave conditional bodies interleaved with constant bodies.
            // The two X consumers overlap only outside the reachable domain.
            let consumers = [
                flow(a, &x, &empty, 4, false),
                flow(b, &x, &empty, 5, true),
                flow(ONE, &z, &empty, 6, true),
            ];
            let mut checks = engine.append(&consumers, &mut diagram, domain).unwrap();
            let mut remainder = flow(ONE, &x, &empty, 7, false);
            remainder.skip_unmatched = true;
            checks.extend(engine.append(&[remainder], &mut diagram, domain).unwrap());
            engine.finish(&mut diagram, domain).unwrap();
            for mask in 0..3 {
                let enabled = |root| diagram.evaluate(root, |index| mask & (1 << index) != 0);
                let actual = checks
                    .iter()
                    .filter(|check| enabled(check.guard))
                    .map(|check| {
                        let mut parity = check.parity.clone();
                        for (&guard, contribution) in &check.contributions {
                            if enabled(guard) {
                                parity.xor_assign(contribution);
                            }
                        }
                        assert!(!check.restart);
                        (parity, check.center)
                    })
                    .collect::<Vec<_>>();
                let (x_records, x_sign, x_center) = match mask {
                    0 => (vec![0, 7], true, 7),
                    1 => (vec![0, 2, 4], false, 4),
                    2 => (vec![0, 5], false, 5),
                    _ => unreachable!(),
                };
                let z_records = if mask == 2 { vec![1, 3, 6] } else { vec![1, 6] };
                let expected = [
                    (
                        NodeDetectorParity::from_measurements(
                            x_records.into_iter().map(measurement),
                        )
                        .with_sign(x_sign),
                        Some([x_center, 0]),
                    ),
                    (
                        NodeDetectorParity::from_measurements(
                            z_records.into_iter().map(measurement),
                        )
                        .with_sign(true),
                        Some([6, 0]),
                    ),
                ];
                assert_eq!(actual.len(), expected.len(), "mask {mask}");
                for check in expected {
                    assert!(actual.contains(&check), "mask {mask}: {actual:?}");
                }
            }
            // The same consumer overlap must be rejected when it is reachable.
            assert!(matches!(
                GuardedFlowEngine::default().append(&consumers, &mut diagram, ONE),
                Err(CompileError::BranchAssembly { reason })
                    if reason == "incoming flow boundaries are not independent"
            ));
        }
    }

    #[test]
    fn fused_markers_conflict_only_on_reachable_arms() {
        let mut diagram = BooleanDecisionDiagram::default();
        let discard = diagram.make_node(0, ZERO, ONE).unwrap();
        let restart = diagram.make_node(1, ZERO, ONE).unwrap();
        let overlap = diagram.apply(BooleanOp::And, discard, restart).unwrap();
        let domain = diagram.negate(overlap).unwrap();
        let y = PauliMap::from_unique_entries([(ivec2(0, 0), Pauli::Y)]);
        let boundary = |guard, marker, record, create| BoundaryFlow {
            guard,
            start: if create { PauliMap::empty() } else { y.clone() },
            end: if create { y.clone() } else { PauliMap::empty() },
            measurements: vec![measurement(record)],
            sign: create,
            center: Some([record as i32, 0]),
            marker,
            skip_unmatched: false,
        };
        let creators = [
            boundary(discard, FlowMarker::Discard, 0, true),
            boundary(
                diagram.negate(discard).unwrap(),
                FlowMarker::Detector,
                1,
                true,
            ),
        ];
        let consumers = [
            boundary(restart, FlowMarker::Restart, 2, false),
            boundary(
                diagram.negate(restart).unwrap(),
                FlowMarker::Detector,
                3,
                false,
            ),
        ];
        let mut run = |domain| {
            let mut engine = GuardedFlowEngine::default();
            engine.append(&creators, &mut diagram, domain)?;
            engine.append(&consumers, &mut diagram, domain)
        };
        let checks = run(domain).unwrap();
        assert_eq!(checks.len(), 2);
        for check in checks {
            assert_eq!(check.center, Some([if check.restart { 2 } else { 3 }, 0]));
            assert!(check.parity.sign());
        }
        assert!(matches!(
            run(ONE),
            Err(CompileError::BranchAssembly { reason }) if reason.contains("mixes discard and restart")
        ));
    }

    #[test]
    fn guarded_transition_checks_each_span_before_consuming_matches() {
        let a = PauliMap::from_unique_entries([(ivec2(0, 0), Pauli::X)]);
        let b = PauliMap::from_unique_entries([(ivec2(1, 0), Pauli::X)]);
        let ab = &a ^ &b;
        let mut diagram = BooleanDecisionDiagram::default();
        let guard = diagram.make_node(0, ZERO, ONE).unwrap();
        let other = diagram.negate(guard).unwrap();
        let flow = |start, end, guard, index| BoundaryFlow {
            start,
            end,
            guard,
            measurements: vec![measurement(index)],
            sign: false,
            center: None,
            marker: FlowMarker::Detector,
            skip_unmatched: false,
        };
        let creators = [
            flow(PauliMap::empty(), a.clone(), ONE, 0),
            flow(PauliMap::empty(), b.clone(), ONE, 1),
            flow(PauliMap::empty(), ab.clone(), guard, 2),
        ];
        let consumers = [
            flow(a, PauliMap::empty(), ONE, 3),
            flow(b, PauliMap::empty(), ONE, 4),
            flow(ab, PauliMap::empty(), guard, 5),
            flow(
                PauliMap::from_unique_entries([(ivec2(2, 0), Pauli::X)]),
                PauliMap::empty(),
                guard,
                6,
            ),
        ];
        for (old, incoming) in [(2, &consumers[..3]), (3, &consumers[3..])] {
            let mut engine = GuardedFlowEngine::default();
            engine.append(&creators[..old], &mut diagram, ONE).unwrap();
            assert!(matches!(
                engine.append(incoming, &mut diagram, ONE),
                Err(CompileError::BranchAssembly { reason }) if reason.contains("not independent")
            ));
            // The unreachable third generator is harmless on the other arm.
            let checks = engine.append(&consumers[..3], &mut diagram, other).unwrap();
            assert_eq!(checks.len(), 2);
        }
    }

    #[test]
    fn guarded_gauge_transitions_match_signed_concrete_flow_spaces() {
        let pair =
            |pauli| PauliMap::from_unique_entries([(ivec2(0, 0), pauli), (ivec2(1, 0), pauli)]);
        let flow =
            |start, end, record| bloq_circuit::Flow::new(start, end).with_measurements([record]);
        let mut diagram = BooleanDecisionDiagram::default();
        let controls = (0..3)
            .map(|index| diagram.make_node(index, ZERO, ONE).unwrap())
            .collect::<Vec<_>>();
        let mut groups = vec![vec![
            (ONE, flow(PauliMap::empty(), pair(Pauli::X), 0)),
            (ONE, flow(PauliMap::empty(), pair(Pauli::Z), 1)),
        ]];
        for (index, &control) in controls.iter().enumerate() {
            let mut group = Vec::new();
            for (enabled, pauli, offset) in [
                (control, Pauli::Y, 0),
                (diagram.negate(control).unwrap(), Pauli::X, 2),
            ] {
                let record = 2 + 4 * index as u32 + offset;
                group.push((enabled, flow(pair(pauli), PauliMap::empty(), record)));
                group.push((enabled, flow(PauliMap::empty(), pair(pauli), record)));
            }
            groups.push(group);
        }
        groups.push(vec![
            (ONE, flow(pair(Pauli::X), PauliMap::empty(), 40)),
            (ONE, flow(pair(Pauli::Z), PauliMap::empty(), 41)),
        ]);
        let mut symbolic = GuardedFlowEngine::default();
        let mut checks = Vec::new();
        for group in &groups {
            let flows = group
                .iter()
                .map(|(guard, flow)| BoundaryFlow {
                    guard: *guard,
                    start: flow.start.clone(),
                    end: flow.end.clone(),
                    measurements: flow.measurements.iter().copied().map(measurement).collect(),
                    sign: flow.sign,
                    center: None,
                    marker: flow.marker,
                    skip_unmatched: false,
                })
                .collect::<Vec<_>>();
            checks.extend(symbolic.append(&flows, &mut diagram, ONE).unwrap());
        }
        symbolic.finish(&mut diagram, ONE).unwrap();
        for mask in 0..8 {
            let enabled = |root| diagram.evaluate(root, |index| mask & (1 << index) != 0);
            let selected = groups
                .iter()
                .map(|group| {
                    group
                        .iter()
                        .filter(|(guard, _)| enabled(*guard))
                        .map(|(_, flow)| flow.clone())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let mut ordinary = bloq_circuit::FlowEngine::new();
            for group in &selected {
                ordinary
                    .append_group_allowing_stabilizer_transition(
                        &[bloq_circuit::OffsetFlows::new(group, glam::IVec2::ZERO)],
                        |_, &index| measurement(index),
                    )
                    .unwrap();
            }
            let expected = ordinary
                .finish()
                .unwrap()
                .into_iter()
                .map(|flow| {
                    NodeDetectorParity::from_measurements(flow.measurements).with_sign(flow.sign)
                })
                .collect();
            let actual = checks
                .iter()
                .filter(|check| enabled(check.guard))
                .map(|check| {
                    let mut parity = check.parity.clone();
                    for (&guard, contribution) in &check.contributions {
                        if enabled(guard) {
                            parity.xor_assign(contribution);
                        }
                    }
                    parity
                })
                .collect();
            assert_eq!(canonical(actual), canonical(expected), "mask {mask}");
        }
    }
}
