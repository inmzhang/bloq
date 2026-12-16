//! Shared fixtures, noise model, and distance oracle for Stim integration tests.

#![allow(dead_code, reason = "shared by independent integration-test binaries")]

use bloq_compile::{CompileConfig, CompileContext};
use bloq_graph::BlockGraph;
use bloq_ir::{Bloq, BloqEdge, BloqNodeId};
#[cfg(feature = "verify")]
use stim::{Circuit, noise::UniformDepolarizing};

/// Two ZXZ cubes stacked in time: one temporal seam and one observable.
pub(crate) fn compile_two_cubes(distance: u32) -> Bloq {
    let graph = BlockGraph::from_blog_text(
        "BLOG 1.0\n\n  0: ZXZ [0,0,0]\n  1: ZXZ [0,0,1]\n  [0,0,0] -> +Z\n",
    )
    .expect("two-cube memory graph parses");
    CompileContext::new(CompileConfig::new(distance))
        .compile(&graph)
        .expect("two-cube graph compiles")
        .bloq
}

/// The two-cube program's single quantum edge, carrying exactly one pipe.
pub(crate) fn quantum_seam(bloq: &Bloq) -> (BloqNodeId, BloqNodeId) {
    let mut seams = bloq.edges().filter_map(|edge| {
        let BloqEdge::Quantum(quantum) = edge.edge else {
            return None;
        };
        let [_seam] = quantum.pipes.as_slice() else {
            panic!("two-cube seam carries exactly one pipe");
        };
        Some((edge.source, edge.target))
    });
    let seam = seams.next().expect("two-cube program has a Quantum seam");
    assert!(seams.next().is_none(), "exactly one Quantum seam expected");
    seam
}

/// Audit the physical schedule on the same emitted circuit used for distance checks.
#[cfg(feature = "verify")]
pub(crate) fn checked_noisy_circuit(bloq: &Bloq) -> Result<Circuit, String> {
    let noisy = bloq_stim::emit_bloq_stim_with_stim_noise(bloq, &uniform_depolarizing())
        .map_err(|e| format!("emit noisy Stim: {e}"))?
        .parse()
        .map_err(|e| format!("parse noisy Stim: {e}"))?;
    check_schedule(&noisy, bloq.sorted_layout_coords().expect("emitted layout"))?;
    Ok(noisy)
}

#[cfg(feature = "verify")]
pub(crate) fn noisy_graphlike_distance(bloq: &Bloq) -> usize {
    let noisy = checked_noisy_circuit(bloq).expect("noisy circuit has a valid schedule");
    graphlike_distance(&noisy).expect("detectors are deterministic and graphlike")
}

/// The physical error rate every distance check in this suite assumes.
#[cfg(feature = "verify")]
pub(crate) fn uniform_depolarizing() -> UniformDepolarizing {
    UniformDepolarizing::new(1e-3).expect("1e-3 is a valid probability")
}

/// The same graphlike search as `Circuit::shortest_graphlike_error`, without
/// reconstructing physical error locations that distance checks never inspect.
#[cfg(feature = "verify")]
pub(crate) fn graphlike_distance(circuit: &Circuit) -> stim::Result<usize> {
    // Match the circuit helper's DEM options, including disjoint-error handling.
    circuit
        .detector_error_model_with_options(false, false, false, 1.0, false, false)?
        .shortest_graphlike_error(true)
        .map(|error| error.len())
}

/// Search the same strictly decomposed model supplied to a matching decoder.
#[cfg(feature = "verify")]
pub(crate) fn assert_graphlike_distance(circuit: &Circuit, expected: u32) {
    let dem = circuit
        .detector_error_model_with_options(true, false, false, 0.0, false, true)
        .expect("strict decomposition without remnant edges");
    let error = dem
        .shortest_graphlike_error(false)
        .expect("graphlike logical fault");
    assert_eq!(error.len(), expected as usize);
}

/// Check each emitted tick across template and repeat boundaries. In the rotated
/// square lattice, nearest neighbors differ by one in *both* coordinates.
/// Ideal MPP boundaries and record-controlled updates occupy no physical slot.
#[cfg(feature = "verify")]
pub(crate) fn check_schedule(circuit: &Circuit, coords: &[glam::IVec2]) -> Result<(), String> {
    let mut busy = vec![None; coords.len()];
    let mut measured = vec![None; coords.len()];
    let mut feedback = vec![None; coords.len()];
    let mut tick = 0;
    for item in &circuit.without_noise().flattened() {
        let stim::CircuitItem::Instruction(op) = item else {
            unreachable!("flattened circuit")
        };
        let gate = op.gate();
        let width = if gate == stim::Gate::TICK {
            tick += 1;
            continue;
        } else if gate.is_two_qubit_gate() {
            2
        } else if gate.is_single_qubit_gate() {
            1
        } else {
            continue;
        };
        // Stim can fuse physical pairs with classical corrections.
        for group in op.targets().chunks_exact(width) {
            let controlled = group.iter().any(|t| t.is_classical_bit_target());
            for q in group.iter().filter_map(|t| t.qubit_value()) {
                let i = q as usize;
                if controlled {
                    feedback[i] = Some(tick);
                } else {
                    if busy[i].replace(tick) == Some(tick) {
                        return Err(format!(
                            "tick {tick}: {} reuses qubit {q} at {}",
                            op.name(),
                            coords[i]
                        ));
                    }
                    if gate.produces_measurements() {
                        measured[i] = Some(tick);
                    }
                }
                if measured[i] == Some(tick) && feedback[i] == Some(tick) {
                    return Err(format!(
                        "tick {tick}: correction on measured qubit {q} belongs in the record parity"
                    ));
                }
            }
            if !controlled && let [a, b] = group {
                let [u, v] =
                    [a, b].map(|t| coords[t.qubit_value().expect("physical target") as usize]);
                if u.x.abs_diff(v.x) != 1 || u.y.abs_diff(v.y) != 1 {
                    return Err(format!(
                        "tick {tick}: nonlocal {} from {u} to {v}",
                        op.name()
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Stim may fuse physical pairs and frame updates into one two-qubit gate.
#[cfg(feature = "verify")]
pub(crate) fn physical_pairs(
    op: &stim::CircuitInstruction,
) -> impl Iterator<Item = [stim::GateTarget; 2]> {
    op.targets()
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .filter(|pair| !pair.iter().any(|t| t.is_classical_bit_target()))
}

#[cfg(feature = "verify")]
pub(crate) fn aligned_circuit(program: &Bloq) -> Circuit {
    use bloq_stim::{BloqStimOptions, emit_bloq_stim_with};

    let aligned: Circuit =
        emit_bloq_stim_with(program, &BloqStimOptions::new().with_align_moments(true))
            .expect("emit aligned circuit")
            .parse()
            .expect("parse aligned Stim");
    check_schedule(&aligned, program.sorted_layout_coords().expect("layout"))
        .expect("aligned schedule");
    aligned
        .detector_error_model()
        .expect("deterministic aligned circuit");
    aligned
}

/// Ignore ideal port projections and check the physical clock of every round.
#[cfg(feature = "verify")]
pub(crate) fn assert_five_slot_rounds(circuit: &Circuit, rounds: u32) {
    let mut slots = vec![None; circuit.num_ticks() as usize + 1];
    let mut tick = 0;
    for item in &circuit.flattened() {
        let stim::CircuitItem::Instruction(op) = item else {
            unreachable!("flattened circuit")
        };
        let stage = match op.name() {
            "TICK" => {
                tick += 1;
                continue;
            }
            "R" | "RX" | "RY" => "reset",
            "M" | "MX" | "MY" => "readout",
            "CX" | "CY" | "CZ" if physical_pairs(&op).next().is_some() => "gate",
            _ => continue,
        };
        assert_eq!(*slots[tick].get_or_insert(stage), stage, "tick {tick}");
    }
    let round = ["reset", "gate", "gate", "gate", "gate", "gate", "readout"];
    let start = slots
        .iter()
        .position(Option::is_some)
        .expect("physical clock");
    let end = slots
        .iter()
        .rposition(Option::is_some)
        .expect("physical clock");
    assert_eq!(slots[start..=end], round.map(Some).repeat(rounds as usize));
}
