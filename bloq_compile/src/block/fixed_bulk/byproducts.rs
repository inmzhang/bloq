//! Propagate parity-meter byproducts through a round and fold them into readouts.
use std::sync::Arc;

use bloq_circuit::{
    BodyId, ConditionalCorrection, CoordCircuit, DetectorParity, GateType, Op, Pauli, PauliBasis,
    PauliMap, checked_translate_coordinate,
};
use glam::IVec2;

use crate::block::CompiledTemplate;
use crate::block::measurements::MeasurementIndex;
use crate::{CompileError, FxMap, xor_toggled_sorted};

/// At each physical qubit, the Pauli contributed by each Z-measured link.
pub(super) type Frames = FxMap<IVec2, PauliMap>;

pub(super) fn couple(frames: &mut Frames, gate: GateType, a: IVec2, b: IVec2) {
    let (left, right) = gate.two_qubit_bases().expect("controlled Pauli");
    spread(frames, a, left, b, right);
    spread(frames, b, right, a, left);
}

pub(super) fn toggle(frames: &mut Frames, target: IVec2, link: IVec2, p: Pauli) {
    let terms = frames.entry(target).or_default();
    let previous = terms.get(&link).copied().unwrap_or(Pauli::I);
    terms.insert(link, previous ^ p);
}

/// Conjugate one side of a controlled Pauli. Each new factor commutes with
/// the far basis, so the reverse direction can be evaluated immediately.
fn spread(frames: &mut Frames, src: IVec2, near: PauliBasis, dst: IVec2, far: PauliBasis) {
    let Some(terms) = frames.get(&src) else {
        return;
    };
    let links: smallvec::SmallVec<[_; 2]> = terms
        .iter()
        .filter_map(|(&link, &p)| p.anticommutes(near.into()).then_some(link))
        .collect();
    for link in links {
        toggle(frames, dst, link, far.into());
    }
}

/// Fold changes of measurement sign before the compiler binds any inter-template
/// detectors or logical surfaces. The loop state itself stays a state reference.
pub(super) fn lower<'a>(
    template: &mut CompiledTemplate,
    origin: IVec2,
    mut rounds: impl Iterator<Item = (&'a Frames, &'a [IVec2])>,
) -> Result<(), CompileError> {
    let template = Arc::make_mut(template);
    let program = Arc::make_mut(&mut template.program_template);
    let circuit = &mut program.circuit;
    let mut flips = FxMap::<u32, Vec<u32>>::default();
    for index in 0..circuit.body_count() {
        let id = BodyId(index as u32);
        let ops = std::mem::take(circuit.body_mut(id).expect("allocated body").ops_mut());
        let mut output = Vec::with_capacity(ops.len());
        let mut ops = ops.into_iter().peekable();
        while let Some(op) = ops.next() {
            if !matches!(op, Op::Measure { .. }) {
                output.push(op);
                continue;
            }
            let start = output.len();
            output.push(op);
            while let Some(op) = ops.next_if(|op| matches!(op, Op::Measure { .. })) {
                output.push(op);
            }
            let (frames, owned) = rounds.next().expect("one frame per readout moment");
            readout(
                circuit,
                origin,
                frames,
                owned,
                start,
                &mut flips,
                &mut output,
            )?;
        }
        *circuit.body_mut(id).expect("allocated body").ops_mut() = output;
    }
    if flips.is_empty() {
        return Ok(());
    }
    let extra = |m: u32| flips.get(&m).into_iter().flatten().copied();
    let correct = |parity: &mut DetectorParity| {
        let changes = DetectorParity::from_measurements(parity.measurements().flat_map(extra));
        if !changes.is_empty() {
            parity.xor_assign(&changes);
        }
    };
    for detector in &mut program.detectors {
        correct(&mut detector.parity);
    }
    for state in &mut program.repeat_states {
        correct(&mut state.initial);
        correct(&mut state.next);
    }
    let corrected = |ids: &[u32]| {
        xor_toggled_sorted(
            ids.iter()
                .copied()
                .chain(ids.iter().copied().flat_map(extra)),
        )
    };
    for flow in &mut program.boundary_flows {
        flow.measurements = corrected(&flow.measurements).into();
    }
    for records in template.observable_gateway.measurements_mut() {
        records.measurements = corrected(&records.measurements);
    }
    Ok(())
}

fn readout(
    circuit: &mut CoordCircuit,
    origin: IVec2,
    frames: &Frames,
    owned: &[IVec2],
    start: usize,
    flips: &mut FxMap<u32, Vec<u32>>,
    output: &mut Vec<Op>,
) -> Result<(), CompileError> {
    // Collect the whole moment first. A control can occur after its consumer
    // in the template, and the same data can be live or measured by round.
    let mut reads = MeasurementIndex::default();
    let mut pending = Vec::new();
    for op in &output[start..] {
        let Op::Measure {
            basis,
            qubits,
            measurements,
            ..
        } = op
        else {
            unreachable!("contiguous readout")
        };
        for (&q, &m) in qubits.iter().zip(measurements) {
            let q = checked_translate_coordinate(q, origin)?;
            reads.record(q, m);
            if let Some(terms) = frames.get(&q) {
                for (&link, &p) in terms {
                    if p.anticommutes((*basis).into()) {
                        pending.push((m, link));
                    }
                }
            }
        }
    }
    // Give every consumer a local name for a neighboring link. Identical
    // measurements alias one physical record when the component is merged.
    let mut control = |link: IVec2, reads: &mut MeasurementIndex| -> Result<u32, CompileError> {
        if let Some(m) = reads.get(link) {
            return Ok(m);
        }
        let q = link
            .checked_sub(origin)
            .ok_or(CompileError::LogicalBoundaryRebaseOverflow {
                coordinate: link,
                offset: origin,
            })?;
        let m = circuit.reserve_measurement_id(q);
        output.push(Op::Measure {
            basis: PauliBasis::Z,
            qubits: vec![q],
            measurements: vec![m],
            flip_probability: 0.0,
        });
        reads.record(link, m);
        Ok(m)
    };
    for (m, link) in pending {
        flips.entry(m).or_default().push(control(link, &mut reads)?);
    }
    let mut corrections = Vec::new();
    for q in owned {
        if reads.get(*q).is_some() {
            continue;
        }
        for (&link, &p) in &frames[q] {
            let pauli = match p {
                Pauli::X => PauliBasis::X,
                Pauli::Y => PauliBasis::Y,
                Pauli::Z => PauliBasis::Z,
                Pauli::I => continue,
            };
            corrections.push(ConditionalCorrection {
                control: control(link, &mut reads)?,
                target: *q - origin,
                pauli,
            });
        }
    }
    if !corrections.is_empty() {
        output.push(Op::ConditionalPauli(corrections));
    }
    Ok(())
}
