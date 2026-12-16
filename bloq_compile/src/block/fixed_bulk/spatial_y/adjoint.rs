//! Time reverse the cap in its own local frame. Opposite faces already
//! differ by a spatial half-turn. No global circuit or backend is needed.
use std::sync::Arc;

use bloq_circuit::{
    CoordCircuit, DetectorParity, GateType, Op, PauliBasis, SliceDetector,
    detector_slices_with_seeds,
};
use bloq_graph::CancellationToken;
use glam::IVec2;

use super::SLOTS;
use super::geometry::{Face, data};
use crate::block::CompiledTemplate;
use crate::{CompileError, FxMap};

pub(super) fn reverse(
    face: &Face,
    mut cap: CompiledTemplate,
    cancellation: Option<&CancellationToken>,
) -> Result<CompiledTemplate, CompileError> {
    let template = Arc::make_mut(&mut cap);
    let program = Arc::make_mut(&mut template.program_template);
    debug_assert!(program.boundary_flows.is_empty());
    let source = &program.circuit;
    let ops = source.body(source.entry_body()).expect("cap body").ops();
    // Cut immediately after each reset layer. Keeping a full detector
    // snapshot after every gate would multiply the working set by seven.
    let mut tick = 0;
    let segments: Vec<_> = ops
        .split_inclusive(|op| {
            if !matches!(op, Op::Tick) {
                return false;
            }
            let after_reset = tick % (SLOTS + 2) == 0;
            tick += 1;
            after_reset
        })
        .collect();
    let detectors: Vec<_> = program
        .detectors
        .iter()
        .enumerate()
        .map(|(id, d)| SliceDetector {
            id: id as u32,
            measurements: d.parity.measurements().collect(),
        })
        .collect();
    // The tracker propagates feedback into the controlling measurement
    // records. Only the Pauli support just after each reset contributes
    // to the reversed parity, at the corresponding new measurement.
    let slices = detector_slices_with_seeds(&segments, &detectors, &[])
        .map_err(|_| CompileError::SpatialYRelation)?;
    if !slices.breaks.is_empty() {
        return Err(CompileError::SpatialYRelation);
    }
    let mut circuit = CoordCircuit::new();
    let mut records = vec![Vec::new(); detectors.len()];
    let mut reads = FxMap::default();
    for (segment, regions) in segments.iter().zip(slices.slices).rev() {
        if let Some(token) = cancellation {
            token.check()?;
        }
        reads.clear();
        for op in segment.iter().rev() {
            match op {
                Op::Tick => circuit.tick(),
                Op::Measure { basis, qubits, .. } => {
                    let reset = match basis {
                        PauliBasis::X => GateType::RX,
                        PauliBasis::Y => GateType::RY,
                        PauliBasis::Z => GateType::RZ,
                    };
                    circuit.do_gate(reset, qubits.iter().copied())?;
                }
                Op::Gate {
                    gate: gate @ (GateType::CX | GateType::CZ),
                    qubits,
                } => {
                    circuit.do_gate(*gate, qubits.iter().copied())?;
                }
                Op::Gate { gate, qubits } => {
                    let basis = match gate {
                        GateType::RX => PauliBasis::X,
                        GateType::RZ => PauliBasis::Z,
                        _ => return Err(CompileError::SpatialYRelation),
                    };
                    let ids = circuit.measure(basis, qubits.iter().copied());
                    reads.extend(qubits.iter().copied().zip(ids));
                }
                Op::ConditionalPauli(_) => {}
                _ => return Err(CompileError::SpatialYRelation),
            }
        }
        for (id, terms) in regions {
            for term in terms {
                if let Some(&m) = reads.get(&term.qubit) {
                    records[id as usize].push(m);
                }
            }
        }
    }
    for (detector, ids) in program.detectors.iter_mut().zip(records) {
        detector.parity = DetectorParity::from_measurements(ids).with_sign(detector.parity.sign());
    }
    // The seam is full at closing. Measure its entire X string and
    // continue the host's Z surface through the final boundary checks.
    let d = face.d;
    let seam = (0..d).map(|y| face.local(data((d, y))));
    let checks = (0..d)
        .step_by(2)
        .map(|y| face.local(IVec2::new(2 * d, 2 * y)));
    let gateway = template
        .observable_gateway
        .measurements_mut()
        .next()
        .expect("one closed cap gateway");
    gateway.measurements = seam.chain(checks).map(|q| reads[&q]).collect();
    gateway.measurements.sort_unstable();
    program.circuit = circuit;
    Ok(cap)
}
