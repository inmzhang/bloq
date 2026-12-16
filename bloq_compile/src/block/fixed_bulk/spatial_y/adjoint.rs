//! Time reverse the cap in its own local frame. Opposite faces already
//! differ by a spatial half-turn. No global circuit or backend is needed.
use std::sync::Arc;

use bloq_circuit::{
    CoordCircuit, DetectorParity, GateType, Op, PauliBasis, RegionTerm, SliceDetector,
    SliceRegionSeed, detector_slices_with_seeds,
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
    middle: bool,
    cancellation: Option<&CancellationToken>,
) -> Result<CompiledTemplate, CompileError> {
    let template = Arc::make_mut(&mut cap);
    let program = Arc::make_mut(&mut template.program_template);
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
    let mut detectors: Vec<_> = program
        .detectors
        .iter()
        .enumerate()
        .map(|(id, d)| SliceDetector {
            id: id as u32,
            measurements: d.parity.measurements().collect(),
        })
        .collect();
    // Open flows carry a pair on the host edge. Seed that pair at
    // the corresponding cut so it participates in the same reverse
    // propagation as the internal detector parities.
    let mut seeds = Vec::new();
    for flow in &program.boundary_flows {
        let id = detectors.len() as u32;
        detectors.push(SliceDetector {
            id,
            measurements: flow.measurements.to_vec(),
        });
        for (boundary, op) in [(0, &flow.start), (segments.len(), &flow.end)] {
            if !op.is_empty() {
                seeds.push(SliceRegionSeed {
                    id,
                    boundary,
                    terms: op
                        .iter()
                        .map(|(&qubit, _)| RegionTerm {
                            qubit,
                            pauli: face.temporal.into(),
                        })
                        .collect(),
                });
            }
        }
    }
    // The tracker propagates feedback into the controlling measurement
    // records. Only the Pauli support just after each reset contributes
    // to the reversed parity, at the corresponding new measurement.
    let slices = detector_slices_with_seeds(&segments, &detectors, &seeds)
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
    let mut records = records.into_iter();
    for (detector, ids) in program.detectors.iter_mut().zip(&mut records) {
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
        .expect("one cap gateway");
    gateway.measurements = seam.chain(checks).map(|q| reads[&q]).collect();
    // An ordinary cube selects its middle row. If it ends here, move
    // the seam string to that row using the measured edge pairs.
    if middle {
        gateway
            .measurements
            .extend((0..face.middle_cut()).map(|y| reads[&face.local(data((d - 1, y)))]));
    }
    for (flow, mut ids) in program.boundary_flows.iter_mut().zip(records) {
        std::mem::swap(&mut flow.start, &mut flow.end);
        ids.sort_unstable();
        // In this half-turned frame, low rows are at the top of the host.
        let y = face
            .to_canonical(flow.center.expect("cap boundary check"))
            .y;
        if y < face.d {
            gateway.measurements.extend(&ids);
        }
        flow.measurements = ids.into();
    }
    gateway.measurements = crate::xor_toggled_sorted(std::mem::take(&mut gateway.measurements));
    program.circuit = circuit;
    Ok(cap)
}
