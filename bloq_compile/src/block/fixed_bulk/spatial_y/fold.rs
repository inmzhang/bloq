//! Fold extension-side Pauli byproducts into measured parities on the aligned cap.
//! All affected data are measured inside this template. Only record parities
//! can carry the correction across its boundary.

use std::sync::Arc;

use bloq_circuit::{DetectorParity, GateType, Op, PauliBasis};
use glam::IVec2;

use super::relation::Parity;
use crate::block::LoweringTemplate;
use crate::{FxMap, xor_toggled_sorted};

pub(super) fn readout_frames(part: &mut LoweringTemplate) -> Option<()> {
    let template = Arc::make_mut(&mut part.program_template);
    if template.readout_frames.is_empty() {
        return Some(());
    }
    let ops = template.circuit.body(template.circuit.entry_body())?.ops();

    // The control is read at the end of the round, but its data Pauli starts
    // immediately after a specific arm interaction on the joint clock.
    let mut by_record = FxMap::<_, Vec<_>>::default();
    for frame in &template.readout_frames {
        by_record.entry(frame.flag).or_default().push(frame);
    }
    let mut edges = FxMap::default();
    let mut injections = FxMap::<_, Vec<_>>::default();
    for (index, op) in ops.iter().enumerate() {
        match op {
            Op::Gate { gate, qubits } if gate.is_two_qubit_gate() => {
                for &[a, b] in qubits.as_chunks::<2>().0 {
                    edges.insert((a, b), index);
                }
            }
            Op::Gate { gate, .. } if gate.is_reset() => edges.clear(),
            Op::Measure { measurements, .. } => {
                for id in measurements {
                    for frame in by_record.remove(id).into_iter().flatten() {
                        let index = *edges.get(&(frame.ancilla, frame.target))?;
                        injections.entry(index).or_default().push(frame);
                    }
                }
            }
            _ => {}
        }
    }
    if !by_record.is_empty() {
        return None;
    }

    let mut signs = FxMap::<IVec2, [Parity; 2]>::default();
    let mut flips = FxMap::default();
    for (index, op) in ops.iter().enumerate() {
        match op {
            Op::Gate {
                gate: gate @ (GateType::CX | GateType::CZ),
                qubits,
            } => {
                // X on the control propagates the target Pauli. A Pauli
                // anticommuting with that target propagates Z to the control.
                let target_axis = usize::from(*gate == GateType::CZ);
                for &[control, target] in qubits.as_chunks::<2>().0 {
                    let x_control = signs.get(&control).map(|p| p[0].clone());
                    let anti_target = signs.get(&target).map(|p| p[1 - target_axis].clone());
                    if let Some(x) = x_control {
                        signs.entry(target).or_default()[target_axis].xor(&x);
                    }
                    if let Some(z) = anti_target {
                        signs.entry(control).or_default()[1].xor(&z);
                    }
                }
                for frame in injections.remove(&index).into_iter().flatten() {
                    let axis = match frame.pauli {
                        PauliBasis::X => 0,
                        PauliBasis::Z => 1,
                        PauliBasis::Y => return None,
                    };
                    signs.entry(frame.target).or_default()[axis].toggle(frame.flag);
                }
            }
            Op::Gate { gate, qubits } if gate.is_reset() => {
                for q in qubits {
                    signs.remove(q);
                }
            }
            Op::Measure {
                basis,
                qubits,
                measurements,
                ..
            } => {
                for (q, &id) in qubits.iter().zip(measurements) {
                    if let Some([x, z]) = signs.get(q) {
                        let mut flip = Parity::default();
                        if *basis != PauliBasis::X {
                            flip.xor(x);
                        }
                        if *basis != PauliBasis::Z {
                            flip.xor(z);
                        }
                        if !flip.ids.is_empty() {
                            flips.insert(id, flip.ids);
                        }
                    }
                }
            }
            Op::Tick
            | Op::Gate {
                gate: GateType::X | GateType::Z,
                ..
            } => {}
            _ => return None,
        }
    }
    // The cap's Z parity and flag readouts themselves are frame invariant.
    if template
        .readout_frames
        .iter()
        .any(|frame| flips.contains_key(&frame.flag))
    {
        return None;
    }
    template.readout_frames.clear();
    let expand = |ids: &[u32]| {
        xor_toggled_sorted(ids.iter().flat_map(|id| {
            std::iter::once(*id).chain(flips.get(id).into_iter().flatten().copied())
        }))
    };
    for detector in &mut template.detectors {
        let ids: Vec<_> = detector.parity.measurements().collect();
        detector.parity =
            DetectorParity::from_measurements(expand(&ids)).with_sign(detector.parity.sign());
    }
    for flow in &mut template.boundary_flows {
        flow.measurements = expand(&flow.measurements).into();
    }
    for chunk in part.observable_gateway.measurements_mut() {
        chunk.measurements = expand(&chunk.measurements);
    }
    Some(())
}
