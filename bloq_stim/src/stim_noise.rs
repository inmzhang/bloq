//! Applying a `stim`-crate noise model to an emitted program, chunk by chunk.
//!
use bloq_ir::{Bloq, BloqNodeId};
use rustc_hash::{FxHashMap, FxHashSet};
use stim::{Circuit, CircuitInstruction, CircuitItem, GateTarget, noise::NoiseModel};
use thiserror::Error;

use crate::bloq::emit_bloq_stim_segments;
use crate::emit::StimEmissionError;

/// Reason a program could not be emitted with `stim`-side noise.
#[derive(Debug, Error)]
pub enum StimNoiseError {
    /// The program could not be emitted in the first place.
    #[error("{0}")]
    Emission(#[from] StimEmissionError),
    /// Stim rejected one node's chunk while parsing or noising it. The node id
    /// is carried because a whole-program message would not say which chunk.
    #[error("applying noise to node {node:?}: {source}")]
    Node {
        /// Node whose emitted chunk failed.
        node: BloqNodeId,
        /// Stim parse or noise-model failure.
        #[source]
        source: stim::StimError,
    },
}

/// Emit `program` as Stim text with `noise` applied to each node's chunk
/// separately.
///
/// Distinct from [`BloqStimOptions::with_noise`], which materializes a
/// [`bloq_circuit::NoiseModel`] into each node's *instantiated circuit* before
/// emission. This one runs stim's own noise models over the *emitted text*,
/// and it does so per chunk for a reason: a node's leading and trailing `MPP`
/// boundaries are ideal, noiseless operations (proxy ports, boundary
/// observables), and stim's `noisy_circuit_skipping_mpp_boundaries` only
/// recognizes them at the ends of the circuit it is handed. Noising the whole
/// program in one call would bury each node's boundaries in the middle and
/// noise them, and it would spread idle depolarization across qubits belonging
/// to patches that are merely coexisting in time.
///
/// Chunks are reassembled afterwards, so cross-chunk `rec[-k]` targets resolve
/// exactly as they do in [`emit_bloq_stim`](crate::emit_bloq_stim).
///
/// [`BloqStimOptions::with_noise`]: crate::BloqStimOptions::with_noise
///
/// # Errors
///
/// [`StimNoiseError::Emission`] if the program does not emit, and
/// [`StimNoiseError::Node`] if stim rejects a chunk.
///
/// # Examples
///
/// ```no_run
/// # use bloq_ir::Bloq;
/// # use bloq_stim::emit_bloq_stim_with_stim_noise;
/// # use stim::noise::UniformDepolarizing;
/// # fn example(program: &Bloq) -> Result<(), Box<dyn std::error::Error>> {
/// let noise = UniformDepolarizing::new(1e-3)?;
/// let text = emit_bloq_stim_with_stim_noise(program, &noise)?;
/// # Ok(())
/// # }
/// ```
pub fn emit_bloq_stim_with_stim_noise(
    program: &Bloq,
    noise: &impl NoiseModel,
) -> Result<String, StimNoiseError> {
    let segments = emit_bloq_stim_segments(program)?;
    let coords = program
        .sorted_layout_coords()
        .map_err(StimEmissionError::from)?;
    let layout = crate::layout::coordinate_index(coords.iter().copied())?;
    let mut out = segments.header;
    for segment in segments.segments {
        if segment.text.trim().is_empty() {
            continue;
        }
        let circuit = segment
            .text
            .parse::<Circuit>()
            .map_err(|source| StimNoiseError::Node {
                node: segment.node_id,
                source,
            })?;
        // A boundary-only node — a port `MPP` plus its boundary observables and
        // a `TICK` — is the ideal noiseless boundary itself, and has no bulk to
        // noise. stim reports that as an error (its noisy window closes empty),
        // so recognize the shape up front and pass the chunk through instead of
        // reading the failure back out of a message.
        if (&circuit)
            .into_iter()
            .all(|item| is_mpp_boundary_item(&item))
        {
            out.push_str(&segment.text);
            continue;
        }
        let mut hidden_controls = Vec::new();
        let stripped =
            hide_classical_controls(&circuit, &mut hidden_controls).map_err(|source| {
                StimNoiseError::Node {
                    node: segment.node_id,
                    source,
                }
            })?;
        let noisy = noise
            .noisy_circuit_skipping_mpp_boundaries(&stripped)
            .map_err(|source| StimNoiseError::Node {
                node: segment.node_id,
                source,
            })?;
        let noisy = restore_classical_controls(&noisy, &hidden_controls).map_err(|source| {
            StimNoiseError::Node {
                node: segment.node_id,
                source,
            }
        })?;
        let ideal = ideal_qubits(program, segment.node_id, &layout);
        let noisy = exclude_ideal_noise(&noisy, &ideal).map_err(|source| StimNoiseError::Node {
            node: segment.node_id,
            source,
        })?;
        out.push_str(&noisy.to_string());
        out.push('\n');
    }
    Ok(out)
}

fn ideal_qubits(
    program: &Bloq,
    node: BloqNodeId,
    layout: &FxHashMap<glam::IVec2, u32>,
) -> FxHashSet<u32> {
    // Spec rule SEM-SPATIAL-PORT, applied to this emitted node segment.
    let Some(quantum) = program[node].try_quantum() else {
        return FxHashSet::default();
    };
    let mut derived = FxHashSet::default();
    let mut source = FxHashSet::default();
    for instance in &quantum.instances {
        let template = program
            .templates()
            .get(instance.template_id)
            .expect("successful emission resolved every template instance");
        let owned = if instance.provenance.is_ideal_boundary() {
            &mut derived
        } else {
            &mut source
        };
        owned.extend(
            template
                .qubits()
                .iter()
                .filter_map(|qubit| layout.get(&(*qubit + instance.offset)).copied()),
        );
    }
    derived.difference(&source).copied().collect()
}

/// Remove error groups touching ideal qubits. Measurement instructions stay in
/// place, but their flip argument becomes zero for an ideal target group.
fn exclude_ideal_noise(
    circuit: &Circuit,
    ideal: &FxHashSet<u32>,
) -> Result<Circuit, stim::StimError> {
    if ideal.is_empty() {
        return Ok(circuit.clone());
    }
    let mut clean = Circuit::new();
    for item in circuit {
        match item {
            CircuitItem::Instruction(instruction) => {
                append_clean_instruction(&mut clean, &instruction, ideal)?;
            }
            CircuitItem::RepeatBlock(block) => {
                let body = exclude_ideal_noise(block.body(), ideal)?;
                clean.append_repeat_block(block.repeat_count(), &body, block.tag())?;
            }
        }
    }
    Ok(clean)
}

fn append_clean_instruction(
    clean: &mut Circuit,
    instruction: &CircuitInstruction,
    ideal: &FxHashSet<u32>,
) -> Result<(), stim::StimError> {
    if !instruction.gate().is_noisy_gate() || !touches_ideal(instruction.targets(), ideal) {
        return clean.append_operation(instruction);
    }

    let measures = instruction.gate().produces_measurements();
    let zero_args = vec![0.0; instruction.gate_args().len()];
    for mut group in instruction.target_groups() {
        let touches_ideal = touches_ideal(&group, ideal);
        if touches_ideal && !measures {
            continue;
        }
        if instruction.name() == "MPP" {
            group = intersperse_combiners(&group);
        }
        let args = if touches_ideal {
            &zero_args
        } else {
            instruction.gate_args()
        };
        clean.append_operation(CircuitInstruction::new(
            instruction.gate(),
            group,
            args.iter().copied(),
            instruction.tag(),
        )?)?;
    }
    Ok(())
}

fn touches_ideal(targets: &[GateTarget], ideal: &FxHashSet<u32>) -> bool {
    targets
        .iter()
        .filter_map(|target| target.qubit_value())
        .any(|qubit| ideal.contains(&qubit))
}

fn intersperse_combiners(group: &[GateTarget]) -> Vec<GateTarget> {
    let mut targets = Vec::with_capacity(group.len().saturating_mul(2).saturating_sub(1));
    for (index, target) in group.iter().copied().enumerate() {
        if index != 0 {
            targets.push(GateTarget::combiner());
        }
        targets.push(target);
    }
    targets
}

const CLASSICAL_CONTROL_TAG_PREFIX: &str = "__bloq_classical_control_";

fn is_classical_control_pair(pair: &[GateTarget; 2]) -> bool {
    pair[0].is_measurement_record_target()
        || pair[0].is_sweep_bit_target()
        || pair[1].is_measurement_record_target()
        || pair[1].is_sweep_bit_target()
}

/// Replace classical-control Pauli-frame pairs (`CX/CY/CZ rec[-k] q`) with
/// tagged empty `OBSERVABLE_INCLUDE` annotations before passing a circuit to
/// `stim::noise`, so the noise model does not treat classically tracked targets
/// as physically active and omit their idle depolarization — and so an
/// instruction that mixes physical and classical pairs (e.g. after Stim fusion)
/// splits cleanly instead of handing an odd physical target list to
/// `DEPOLARIZE2`. (`OBSERVABLE_INCLUDE` survives `Circuit::flattened()`, unlike
/// `SHIFT_COORDS`.)
fn hide_classical_controls(
    circuit: &Circuit,
    saved: &mut Vec<CircuitInstruction>,
) -> Result<Circuit, stim::StimError> {
    let mut out = Circuit::new();
    for item in circuit {
        match item {
            CircuitItem::Instruction(instruction) => {
                let gate = instruction.gate();
                let targets = instruction.targets();
                let (pairs, rem) = targets.as_chunks::<2>();
                if gate.is_unitary()
                    && gate.is_two_qubit_gate()
                    && !pairs.is_empty()
                    && rem.is_empty()
                    && pairs.iter().any(is_classical_control_pair)
                {
                    let mut start = 0;
                    while start < pairs.len() {
                        let classical = is_classical_control_pair(&pairs[start]);
                        let mut end = start + 1;
                        while end < pairs.len()
                            && is_classical_control_pair(&pairs[end]) == classical
                        {
                            end += 1;
                        }
                        let run_targets: Vec<GateTarget> =
                            pairs[start..end].iter().flatten().copied().collect();
                        let run = CircuitInstruction::new(
                            gate,
                            run_targets,
                            instruction.gate_args().iter().copied(),
                            instruction.tag(),
                        )?;
                        if classical {
                            let index = saved.len();
                            saved.push(run);
                            let tag = format!("{CLASSICAL_CONTROL_TAG_PREFIX}{index}");
                            out.append_operation(CircuitInstruction::new(
                                stim::Gate::OBSERVABLE_INCLUDE,
                                Vec::<GateTarget>::new(),
                                [0.0],
                                tag,
                            )?)?;
                        } else {
                            out.append_operation(run)?;
                        }
                        start = end;
                    }
                } else {
                    out.append_operation(&instruction)?;
                }
            }
            CircuitItem::RepeatBlock(block) => {
                let body = hide_classical_controls(block.body(), saved)?;
                out.append_repeat_block(block.repeat_count(), &body, block.tag())?;
            }
        }
    }
    Ok(out)
}

fn restore_classical_controls(
    circuit: &Circuit,
    saved: &[CircuitInstruction],
) -> Result<Circuit, stim::StimError> {
    if saved.is_empty() {
        return Ok(circuit.clone());
    }
    let mut out = Circuit::new();
    for item in circuit {
        match item {
            CircuitItem::Instruction(instruction) => {
                if instruction.name() == "OBSERVABLE_INCLUDE"
                    && let Some(suffix) =
                        instruction.tag().strip_prefix(CLASSICAL_CONTROL_TAG_PREFIX)
                    && let Ok(index) = suffix.parse::<usize>()
                    && let Some(original) = saved.get(index)
                {
                    out.append_operation(original)?;
                } else {
                    out.append_operation(&instruction)?;
                }
            }
            CircuitItem::RepeatBlock(block) => {
                let body = restore_classical_controls(block.body(), saved)?;
                out.append_repeat_block(block.repeat_count(), &body, block.tag())?;
            }
        }
    }
    Ok(out)
}

/// Whether an item is one stim treats as an `MPP` boundary rather than bulk.
/// Mirrors the private predicate behind
/// `NoiseModel::noisy_circuit_skipping_mpp_boundaries`.
fn is_mpp_boundary_item(item: &CircuitItem) -> bool {
    let name = match item {
        CircuitItem::Instruction(instruction) => instruction.name(),
        CircuitItem::RepeatBlock(block) => block.name(),
    };
    matches!(
        name,
        "TICK" | "OBSERVABLE_INCLUDE" | "DETECTOR" | "MPP" | "QUBIT_COORDS" | "SHIFT_COORDS"
    )
}

#[cfg(test)]
mod tests {
    use bloq_graph::{Block, BlockGraph, BlockKind, CubeKind, Direction, Pipe, PortRole};
    use glam::IVec3;

    use super::*;

    #[test]
    fn ideal_qubits_keep_measurements_but_lose_all_error_groups() {
        let circuit: Circuit = "X_ERROR(0.1) 0 1\nDEPOLARIZE2(0.1) 0 1 1 2\nM(0.1) 0 1\nREPEAT 2 {\nX_ERROR(0.1) 0 2\n}"
            .parse()
            .unwrap();

        let clean = exclude_ideal_noise(&circuit, &FxHashSet::from_iter([0])).unwrap();
        let text = clean.to_string();

        assert_eq!(
            text,
            "X_ERROR(0.1) 1\nDEPOLARIZE2(0.1) 1 2\nM(0) 0\nM(0.1) 1\nREPEAT 2 {\n    X_ERROR(0.1) 2\n}"
        );
    }

    #[test]
    fn multiplex_port_qubits_stay_ideal_in_noise_paths() {
        let mut graph = BlockGraph::new();
        graph.add_block(
            Block::new(IVec3::ZERO, BlockKind::Port)
                .with_port_role(PortRole::Multiplex)
                .unwrap(),
        );
        graph.add_block(Block::new(IVec3::X, BlockKind::Cube(CubeKind::ZXZ)));
        graph.add_pipe(Pipe::new(IVec3::ZERO, Direction::XPLUS));
        let program = bloq_compile::compile(&graph, 3).expect("compile Multiplex Port");
        let coords = program.sorted_layout_coords().unwrap();
        let layout = coords
            .iter()
            .copied()
            .enumerate()
            .map(|(index, coord)| (coord, index as u32))
            .collect::<FxHashMap<_, _>>();
        let ideal = program
            .quantum_nodes()
            .flat_map(|(node, _)| ideal_qubits(&program, node, &layout))
            .collect::<FxHashSet<_>>();
        let output = program.logical_outputs()[0].x.iter().next().unwrap().0;
        assert!(ideal.contains(&layout[output]));

        let internal = bloq_circuit::NoiseModel::uniform_depolarizing(1e-3);
        let options = crate::BloqStimOptions::new().with_noise(&internal);
        let internal_text = crate::emit_bloq_stim_with(&program, &options).unwrap();
        let aligned_text =
            crate::emit_bloq_stim_with(&program, &options.with_align_moments(true)).unwrap();
        let external = stim::noise::UniformDepolarizing::new(1e-3).unwrap();
        let external_text = emit_bloq_stim_with_stim_noise(&program, &external).unwrap();

        for text in [internal_text, aligned_text, external_text] {
            let circuit = text.parse::<Circuit>().unwrap();
            assert_noise_free(&circuit, &ideal);
        }
    }

    #[test]
    fn classical_feedback_targets_keep_idle_depolarization() {
        let circuit: Circuit = "R 0 1 2\nTICK\nM 0\nCZ rec[-1] 1\nM 2\nTICK\nM 1\nTICK"
            .parse()
            .unwrap();
        let mut hidden = Vec::new();
        let stripped = hide_classical_controls(&circuit, &mut hidden).unwrap();
        let noise = stim::noise::UniformDepolarizing::new(0.001).unwrap();
        let noisy = noise
            .noisy_circuit_skipping_mpp_boundaries(&stripped)
            .unwrap();
        let restored = restore_classical_controls(&noisy, &hidden).unwrap();
        let text = restored.to_string();

        let ticks: Vec<&str> = text.split("\nTICK").collect();
        assert!(
            ticks[1].contains("CZ rec[-1] 1"),
            "classical feedback must remain in the readout tick: {}",
            ticks[1]
        );
        let dep1_targets: Vec<u32> = ticks[1]
            .lines()
            .filter(|line| line.starts_with("DEPOLARIZE1(0.001)"))
            .flat_map(|line| {
                line.split_whitespace()
                    .skip(1)
                    .filter_map(|tok| tok.parse::<u32>().ok())
            })
            .collect();
        assert!(
            dep1_targets.contains(&1),
            "data qubit touched only by classical feedback must still receive idle noise: {}",
            ticks[1]
        );
        let m0 = ticks[1].find("M(0.001) 0").unwrap();
        let cz = ticks[1].find("CZ rec[-1] 1").unwrap();
        let m2 = ticks[1].find("M(0.001) 2").unwrap();
        assert!(
            m0 < cz && cz < m2,
            "classical feedback must stay ordered between flag and non-flag readouts: {}",
            ticks[1]
        );
    }

    #[test]
    fn mixed_physical_and_classical_two_qubit_instructions_split_cleanly() {
        let noise = stim::noise::UniformDepolarizing::new(0.001).unwrap();
        let cases = [
            "R 0 1 2 3\nTICK\nM 0\nTICK\nCX 1 2 rec[-1] 3\nTICK\nM 1 2 3\nTICK",
            "R 0 1 2 3\nTICK\nM 0\nTICK\nCX rec[-1] 3 1 2\nTICK\nM 1 2 3\nTICK",
            "R 0 1 2 3 4 5\nTICK\nM 0 5\nTICK\nCX 1 2 rec[-2] 3 4 5 rec[-1] 4\nTICK\nM 1 2 3 4\nTICK",
        ];
        for source in cases {
            let circuit: Circuit = source.parse().unwrap();
            let mut hidden = Vec::new();
            let stripped = hide_classical_controls(&circuit, &mut hidden).unwrap();
            assert!(
                !hidden.is_empty(),
                "expected classical controls in {source}"
            );
            let noisy = noise
                .noisy_circuit_skipping_mpp_boundaries(&stripped)
                .unwrap();
            let restored = restore_classical_controls(&noisy, &hidden).unwrap();
            let text = restored.to_string();
            let ticks: Vec<&str> = text.split("\nTICK").collect();
            let gate_tick = ticks[2];
            assert!(
                gate_tick.contains("DEPOLARIZE2(0.001) 1 2"),
                "physical pair must receive DEPOLARIZE2: {gate_tick}"
            );
            assert!(
                gate_tick.contains("rec[-1] 3") || gate_tick.contains("rec[-2] 3"),
                "classical pair must be restored: {gate_tick}"
            );
            let dep1_targets: Vec<u32> = gate_tick
                .lines()
                .filter(|line| line.starts_with("DEPOLARIZE1(0.001)"))
                .flat_map(|line| {
                    line.split_whitespace()
                        .skip(1)
                        .filter_map(|tok| tok.parse::<u32>().ok())
                })
                .collect();
            assert!(
                dep1_targets.contains(&3),
                "classically controlled qubit 3 must still receive idle noise: {gate_tick}"
            );
        }
    }

    #[test]
    fn stim_fused_physical_and_classical_cx_noises_cleanly() {
        // Stim fuses adjacent identical-gate instructions into one mixed instruction.
        let mut circuit = Circuit::new();
        circuit
            .append_operation(
                CircuitInstruction::new(stim::Gate::R, [0u32, 1, 2, 3], [], "").unwrap(),
            )
            .unwrap();
        circuit
            .append_operation(
                CircuitInstruction::new(stim::Gate::TICK, Vec::<GateTarget>::new(), [], "")
                    .unwrap(),
            )
            .unwrap();
        circuit
            .append_operation(CircuitInstruction::new(stim::Gate::M, [0u32], [], "").unwrap())
            .unwrap();
        circuit
            .append_operation(
                CircuitInstruction::new(stim::Gate::TICK, Vec::<GateTarget>::new(), [], "")
                    .unwrap(),
            )
            .unwrap();
        circuit
            .append_operation(CircuitInstruction::new(stim::Gate::CX, [1u32, 2], [], "").unwrap())
            .unwrap();
        circuit
            .append_operation(
                CircuitInstruction::new(
                    stim::Gate::CX,
                    [GateTarget::rec(-1).unwrap(), GateTarget::from(3u32)],
                    [],
                    "",
                )
                .unwrap(),
            )
            .unwrap();
        circuit
            .append_operation(
                CircuitInstruction::new(stim::Gate::TICK, Vec::<GateTarget>::new(), [], "")
                    .unwrap(),
            )
            .unwrap();
        circuit
            .append_operation(CircuitInstruction::new(stim::Gate::M, [1u32, 2, 3], [], "").unwrap())
            .unwrap();

        let mut hidden = Vec::new();
        let stripped = hide_classical_controls(&circuit, &mut hidden).unwrap();
        let noise = stim::noise::UniformDepolarizing::new(0.001).unwrap();
        let noisy = noise
            .noisy_circuit_skipping_mpp_boundaries(&stripped)
            .unwrap();
        let restored = restore_classical_controls(&noisy, &hidden).unwrap();
        let text = restored.to_string();
        assert!(text.contains("DEPOLARIZE2(0.001) 1 2"), "{text}");
        assert!(text.contains("rec[-1] 3"), "{text}");
        assert!(text.contains("DEPOLARIZE1(0.001) 3"), "{text}");
    }

    fn assert_noise_free(circuit: &Circuit, ideal: &FxHashSet<u32>) {
        for item in circuit {
            match item {
                CircuitItem::Instruction(instruction) => {
                    let touches_ideal = instruction
                        .targets()
                        .iter()
                        .filter_map(|target| target.qubit_value())
                        .any(|qubit| ideal.contains(&qubit));
                    if touches_ideal && instruction.gate().is_noisy_gate() {
                        assert!(
                            instruction.gate().produces_measurements()
                                && instruction.gate_args().iter().all(|&arg| arg == 0.0),
                            "{instruction:?}"
                        );
                    }
                }
                CircuitItem::RepeatBlock(block) => assert_noise_free(block.body(), ideal),
            }
        }
    }
}
