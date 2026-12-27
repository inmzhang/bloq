//! Applying a `stim`-crate noise model to an emitted program, chunk by chunk.

use bloq_ir::{Bloq, BloqNodeId};
use rustc_hash::{FxHashMap, FxHashSet};
use stim::{Circuit, CircuitInstruction, CircuitItem, Gate, GateTarget, noise::NoiseModel};
use thiserror::Error;

use crate::bloq::emit_bloq_stim_segments;
use crate::emit::StimEmissionError;

/// Reason a program could not be emitted with `stim`-side noise.
#[derive(Debug, Error)]
#[non_exhaustive]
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
    /// A noise model changed the instructions needed to restore feedback.
    #[error("noise model altered the noiseless circuit or feedback markers at node {node:?}")]
    InvalidFeedback {
        /// Node whose Pauli-frame updates could not be restored.
        node: BloqNodeId,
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
/// Software Pauli-frame updates keep their place in the measurement record
/// and leave their targets eligible for idle noise. Stim tracks active qubits
/// within each chunk. A target touched only by feedback in that chunk never
/// becomes active, even if it belongs to the Bloq circuit's idle footprint.
///
/// Stim's default [boundary handler](NoiseModel::noisy_circuit_skipping_mpp_boundaries)
/// expands repeats and resolves coordinate shifts before calling
/// [`NoiseModel::noisy_circuit`]. Custom models can override the handler to
/// process compact repeats in chunks without feedback. For chunks with
/// feedback, models must preserve the noiseless instruction stream, including the
/// tagged empty observable annotations marking the feedback positions.
///
/// Chunks are reassembled afterwards, so cross-chunk `rec[-k]` targets resolve
/// exactly as they do in [`emit_bloq_stim`](crate::emit_bloq_stim).
///
/// [`BloqStimOptions::with_noise`]: crate::BloqStimOptions::with_noise
///
/// # Errors
///
/// [`StimNoiseError::Emission`] if the program does not emit,
/// [`StimNoiseError::Node`] if Stim rejects a chunk, or
/// [`StimNoiseError::InvalidFeedback`] if a model changes a feedback position.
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
    let body_len = segments.body_len();
    let mut out = segments.header;
    out.reserve(body_len);
    for segment in segments.segments {
        if segment.text.trim().is_empty() {
            continue;
        }
        let node = segment.node_id;
        let circuit = segment
            .text
            .parse::<Circuit>()
            .map_err(|source| StimNoiseError::Node { node, source })?;
        let ideal = ideal_qubits(program, node, &layout);
        if let Some(noisy) = noisy_segment(node, &circuit, noise, &ideal)? {
            out.push_str(&noisy.to_string());
            out.push('\n');
        } else {
            out.push_str(&segment.text);
        }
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

const CLASSICAL_CONTROL_TAG_PREFIX: &str = "__bloq_classical_control_";

fn noisy_segment(
    node: BloqNodeId,
    circuit: &Circuit,
    noise: &impl NoiseModel,
    ideal: &FxHashSet<u32>,
) -> Result<Option<Circuit>, StimNoiseError> {
    let node_error = |source| StimNoiseError::Node { node, source };
    let mut saved = Vec::new();
    let mut physical = rewrite_instructions(circuit, &mut |out, op| {
        hide_classical_controls(out, op, &mut saved)
    })
    .map_err(node_error)?;
    // Stim requires a nonempty bulk. Keep ideal-only chunks verbatim,
    // even when their boundaries are nested in repeat blocks.
    if physical.iter().all(is_mpp_boundary_item) {
        return Ok(None);
    }
    if !saved.is_empty() {
        physical = physical.try_flattened().map_err(node_error)?;
    }
    let noisy = noise
        .noisy_circuit_skipping_mpp_boundaries(&physical)
        .map_err(node_error)?;
    if saved.is_empty() {
        if ideal.is_empty() {
            return Ok(Some(noisy));
        }
    } else {
        // Compare expanded streams so repeated markers must reappear in the
        // same order and at the same positions relative to gates and records.
        let restored = noisy.without_noise().try_flattened().map_err(node_error)?;
        if restored != physical.without_noise() {
            return Err(StimNoiseError::InvalidFeedback { node });
        }
    }
    rewrite_instructions(&noisy, &mut |out, op| {
        if op.gate() == Gate::OBSERVABLE_INCLUDE
            && op.targets().is_empty()
            && let Some(suffix) = op.tag().strip_prefix(CLASSICAL_CONTROL_TAG_PREFIX)
            && let Ok(index) = suffix.parse::<usize>()
            && let Some(original) = saved.get(index)
        {
            return out.append_operation(original);
        }
        append_clean_instruction(out, op, ideal)
    })
    .map(Some)
    .map_err(node_error)
}

fn rewrite_instructions(
    circuit: &Circuit,
    append: &mut impl FnMut(&mut Circuit, &CircuitInstruction) -> stim::Result<()>,
) -> stim::Result<Circuit> {
    let mut out = Circuit::new();
    for item in circuit {
        match item {
            CircuitItem::Instruction(op) => append(&mut out, &op)?,
            CircuitItem::RepeatBlock(block) => {
                let body = rewrite_instructions(block.body(), append)?;
                out.append_repeat_block(block.repeat_count(), &body, block.tag())?;
            }
        }
    }
    Ok(out)
}

/// Stim can fuse physical and feedback pairs in one instruction. Mask only
/// feedback so the physical pairs still receive two-qubit noise. Empty tagged
/// observables preserve record ordering through Stim's repeat expansion.
fn hide_classical_controls(
    out: &mut Circuit,
    op: &CircuitInstruction,
    saved: &mut Vec<CircuitInstruction>,
) -> stim::Result<()> {
    let gate = op.gate();
    let classical = |pair: &[GateTarget; 2]| pair.iter().any(|t| t.is_classical_bit_target());
    let pairs = op.targets().as_chunks::<2>().0;
    if !gate.is_unitary() || !gate.is_two_qubit_gate() || !pairs.iter().any(classical) {
        return out.append_operation(op);
    }
    for run in pairs.chunk_by(|a, b| classical(a) == classical(b)) {
        let instruction = CircuitInstruction::new(
            gate,
            run.as_flattened().iter().copied(),
            op.gate_args().iter().copied(),
            op.tag(),
        )?;
        if classical(&run[0]) {
            let tag = format!("{CLASSICAL_CONTROL_TAG_PREFIX}{}", saved.len());
            saved.push(instruction);
            out.append_operation(CircuitInstruction::new(
                Gate::OBSERVABLE_INCLUDE,
                std::iter::empty::<GateTarget>(),
                [0.0],
                tag,
            )?)?;
        } else {
            out.append_operation(instruction)?;
        }
    }
    Ok(())
}

/// Remove error groups touching ideal qubits. Measurement instructions stay in
/// place, but their flip argument becomes zero for an ideal target group.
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
        if instruction.gate() == Gate::MPP {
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

/// Whether an item is one stim treats as an `MPP` boundary rather than bulk.
/// Mirrors the private predicate behind
/// `NoiseModel::noisy_circuit_skipping_mpp_boundaries`.
fn is_mpp_boundary_item(item: CircuitItem) -> bool {
    match item {
        CircuitItem::Instruction(op) => matches!(
            op.gate(),
            Gate::TICK
                | Gate::OBSERVABLE_INCLUDE
                | Gate::DETECTOR
                | Gate::MPP
                | Gate::QUBIT_COORDS
                | Gate::SHIFT_COORDS
        ),
        CircuitItem::RepeatBlock(block) => block.body().iter().all(is_mpp_boundary_item),
    }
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

        let ideal = FxHashSet::from_iter([0]);
        let clean = rewrite_instructions(&circuit, &mut |out, op| {
            append_clean_instruction(out, op, &ideal)
        })
        .unwrap();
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
    fn classical_feedback_preserves_idle_noise_and_measurement_order() {
        let circuit: Circuit = "R 0 1 2\nTICK\nM 0\nCZ rec[-1] 1\nM 2\nTICK\nM 1"
            .parse()
            .unwrap();
        let noise = stim::noise::UniformDepolarizing::new(0.001).unwrap();
        let noisy = noisy_segment(BloqNodeId(0), &circuit, &noise, &FxHashSet::default())
            .unwrap()
            .unwrap();
        assert_eq!(noisy.without_noise(), circuit);
        let text = noisy.to_string();
        let tick = text.split("TICK").nth(1).unwrap();
        assert!(tick.contains("DEPOLARIZE1(0.001) 0 2 1"), "{tick}");
        assert!(!tick.contains("DEPOLARIZE2"), "{tick}");
    }

    #[test]
    fn fused_feedback_pairs_leave_two_qubit_noise_on_physical_pairs_only() {
        let noise = stim::noise::UniformDepolarizing::new(0.001).unwrap();
        for gate in [
            "CX 1 2 rec[-1] 3 4 5",
            "CX rec[-1] 3 1 2 4 5",
            "CX 1 2 4 5\nCX rec[-1] 3",
            "CX 1 2 rec[-1] 3 4 5 rec[-1] 4",
            "CZ 1 2 3 sweep[0] 4 5",
        ] {
            let circuit: Circuit = format!(
                "R 0 1 2 3 4 5\nTICK\nM 0\nTICK\nREPEAT 2 {{\n{gate}\nTICK\n}}\nM 1 2 3 4 5"
            )
            .parse()
            .unwrap();
            let noisy = noisy_segment(BloqNodeId(0), &circuit, &noise, &FxHashSet::default())
                .unwrap()
                .unwrap();
            assert_eq!(noisy.without_noise(), circuit.flattened());
            let text = noisy.to_string();
            for tick in text.split("TICK").skip(2).take(2) {
                let channels: Vec<_> = tick
                    .lines()
                    .filter(|line| line.starts_with("DEPOLARIZE"))
                    .collect();
                assert_eq!(
                    channels,
                    ["DEPOLARIZE2(0.001) 1 2 4 5", "DEPOLARIZE1(0.001) 3"],
                    "{tick}"
                );
            }
        }
    }

    #[test]
    fn custom_boundary_handler_can_keep_repeats_compact() {
        struct Identity;
        impl NoiseModel for Identity {
            fn noisy_circuit(&self, circuit: &Circuit) -> stim::Result<Circuit> {
                Ok(circuit.clone())
            }

            fn noisy_circuit_skipping_mpp_boundaries(
                &self,
                circuit: &Circuit,
            ) -> stim::Result<Circuit> {
                self.noisy_circuit(circuit)
            }
        }
        let circuit: Circuit = "R 0\nTICK\nREPEAT 1000 {\nH 0\nTICK\n}\nM 0"
            .parse()
            .unwrap();
        let noisy = noisy_segment(BloqNodeId(0), &circuit, &Identity, &FxHashSet::default())
            .unwrap()
            .unwrap();
        assert_eq!(noisy, circuit);
    }

    #[test]
    fn repeated_ideal_boundaries_need_no_noise_model() {
        let circuit: Circuit = "REPEAT 2 {\nMPP Z0\nTICK\n}".parse().unwrap();
        let noise = stim::noise::UniformDepolarizing::new(0.001).unwrap();
        assert!(
            noisy_segment(BloqNodeId(0), &circuit, &noise, &FxHashSet::default())
                .unwrap()
                .is_none()
        );
    }

    fn trailing_mpp() -> Bloq {
        let program = Bloq::from_text(
            "BLOQIR 2
            template t0 {
              circuit {
                R (1,0)
                TICK
                REPEAT 2 b1
                MPP Z(1,0):m1
              }
              body b1 {
                R (0,0)
                TICK
                M (0,0):m0
                CPAULI X[m0]@(1,0)
                TICK
              }
            }
            graph {
              n0 quantum {
                instance i0 t0 @ (0,0)
                from blocks (0,0,0)
              }
            }",
        )
        .unwrap();
        program.validate().unwrap();
        program
    }

    #[test]
    fn terminal_mpp_has_the_same_idle_boundary_after_a_repeat() {
        let program = trailing_mpp();
        let mut flat = program.clone();
        flat.flatten().unwrap();
        let model = stim::noise::UniformDepolarizing::new(0.001).unwrap();
        let emit = |program| emit_bloq_stim_with_stim_noise(program, &model).unwrap();
        let noisy = emit(&program);
        assert_eq!(noisy, emit(&flat));
        assert_eq!(noisy.matches("CX rec[-1] 1").count(), 2);
        // Only the first feedback ends an interior moment with idle data.
        assert_eq!(noisy.matches("DEPOLARIZE1(0.001) 0 1\n").count(), 1);
        assert!(noisy.contains("CX rec[-1] 1\nDEPOLARIZE1(0.001) 0\nTICK\nMPP Z1"));
    }

    #[test]
    fn rejects_corrupted_feedback_in_nested_repeats() {
        enum Corrupt {
            StripTags,
            Move,
            Duplicate,
        }
        impl NoiseModel for Corrupt {
            fn noisy_circuit(&self, circuit: &Circuit) -> stim::Result<Circuit> {
                if matches!(self, Self::StripTags) {
                    return Ok(circuit.without_tags());
                }
                let mut result = circuit.flattened();
                let index = (&result).into_iter().position(|item|
                    matches!(item, CircuitItem::Instruction(op) if op.name() == "OBSERVABLE_INCLUDE")
                ).unwrap() as isize;
                let CircuitItem::Instruction(marker) = result.pop(index)? else {
                    unreachable!("found marker instruction")
                };
                if matches!(self, Self::Duplicate) {
                    result.insert(index, marker.clone())?;
                }
                result.append_operation(marker)?;
                Ok(result)
            }
        }
        let circuit: Circuit = "R 1 2\nTICK\nREPEAT 2 {\nREPEAT 3 {\nR 0\nTICK\nM 0\nCX rec[-1] 1\nCZ rec[-1] 2\nTICK\n}\n}\nM 1 2".parse().unwrap();
        for model in [Corrupt::StripTags, Corrupt::Move, Corrupt::Duplicate] {
            assert!(matches!(
                noisy_segment(BloqNodeId(3), &circuit, &model, &FxHashSet::default()),
                Err(StimNoiseError::InvalidFeedback {
                    node: BloqNodeId(3)
                })
            ));
        }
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
