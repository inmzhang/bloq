//! Resolve parity-meter byproducts while the compiler still has the full wall schedule.
//! Each template sees the same corrected records, even when it only aliases a readout.

use std::sync::Arc;

use bloq_circuit::{
    BodyId, ConditionalCorrection, CoordCircuit, DetectorParity, Op, Pauli, PauliBasis, PauliMap,
    checked_translate_coordinate,
};
use glam::IVec2;

use super::{Extraction, Member, Pipe, Templates, WallCheck};
use crate::block::CompiledTemplate;
use crate::block::measurements::MeasurementIndex;
use crate::{CompileError, FxMap, FxSet, xor_toggled_sorted};

/// At each physical qubit, the Pauli contributed by each Z-measured link.
/// A link coordinate identifies its record independently of the owning template.
type Frames = FxMap<IVec2, PauliMap>;

pub(super) fn resolve(
    compiled: &mut Templates,
    blocks: &[Member<'_>],
    pipes: &[Pipe],
    walls: &[WallCheck],
    times: &[usize],
    slots: usize,
) -> Result<(), CompileError> {
    if walls.is_empty() {
        return Ok(());
    }
    // Introduce each factor immediately after its own data visit. Different
    // links can affect the same data. Only one pipe may update that live qubit.
    let mut seeds = vec![Vec::new(); slots];
    let mut owned = vec![Vec::new(); pipes.len()];
    let mut assigned = FxSet::default();
    for wall in walls {
        if wall.extraction != Extraction::ParityMeter {
            continue;
        }
        for (i, arm) in wall.arms.iter().enumerate() {
            for link in wall.links.iter().filter(|m| m.byproduct & (1 << i) != 0) {
                for (&q, &event) in arm.data.iter().zip(&arm.events) {
                    seeds[times[event]].push((q, link.site, Pauli::from(arm.basis)));
                    if assigned.insert(q) {
                        owned[wall.owner].push(q);
                    }
                }
            }
        }
    }
    if assigned.is_empty() {
        return Ok(());
    }
    // All rounds have identical two-qubit gates. Use the actual first round,
    // skipping preparation, so the propagation and the emitted clock agree.
    let members = blocks
        .iter()
        .zip(&compiled.blocks)
        .map(|(member, template)| (member.origin, template))
        .chain(
            pipes
                .iter()
                .zip(&compiled.pipes)
                .map(|(p, (_, t))| (p.origin, t)),
        );
    let mut layers = vec![Vec::new(); slots];
    for (origin, template) in members {
        let circuit = &template.program_template.circuit;
        let ops = circuit
            .body(circuit.entry_body())
            .expect("entry body")
            .ops();
        for (layer, ops) in layers
            .iter_mut()
            .zip(ops.split(|op| matches!(op, Op::Tick)).skip(1))
        {
            layer.push((origin, ops));
        }
    }
    let mut frames = Frames::default();
    for (layer, seeds) in layers.into_iter().zip(seeds) {
        for (origin, ops) in layer {
            for op in ops {
                let Op::Gate { gate, qubits } = op else {
                    unreachable!("wall interaction slot")
                };
                let (left, right) = gate.two_qubit_bases().expect("controlled Pauli");
                for &[a, b] in qubits.as_chunks::<2>().0 {
                    let a = checked_translate_coordinate(a, origin)?;
                    let b = checked_translate_coordinate(b, origin)?;
                    spread(&mut frames, a, left, b, right);
                    spread(&mut frames, b, right, a, left);
                }
            }
        }
        for (target, link, pauli) in seeds {
            toggle(&mut frames, target, link, pauli);
        }
    }
    for (cube, template) in blocks.iter().zip(&mut compiled.blocks) {
        lower(template, cube.origin, &frames, &[])?;
    }
    for ((pipe, (_, template)), data) in pipes.iter().zip(&mut compiled.pipes).zip(owned) {
        lower(template, pipe.origin, &frames, &data)?;
    }
    Ok(())
}

fn toggle(frames: &mut Frames, target: IVec2, link: IVec2, p: Pauli) {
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
fn lower(
    template: &mut CompiledTemplate,
    origin: IVec2,
    frames: &Frames,
    owned: &[IVec2],
) -> Result<(), CompileError> {
    // A cube with no affected readout keeps the shared cache entry.
    // Pipes can also own corrections on live, unmeasured data.
    let records = template.program_template.circuit.meas_registry().records();
    if owned.is_empty()
        && records.iter().all(|record| {
            record
                .qubit
                .checked_add(origin)
                .is_some_and(|q| !frames.contains_key(&q))
        })
    {
        return Ok(());
    }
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
