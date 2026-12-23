//! Map circuit operands to the backend-independent VM gate vocabulary.

use bloq_ir::circuit::{GateType, Pauli as CircuitPauli, PauliBasis};

use crate::instruction::{Clifford1, Pauli, QuantumOp, QubitId};

pub(crate) fn pauli_basis(basis: PauliBasis) -> Pauli {
    pauli_map_basis(basis.into())
}

pub(crate) fn pauli_map_basis(basis: CircuitPauli) -> Pauli {
    match basis {
        CircuitPauli::X => Pauli::X,
        CircuitPauli::Y => Pauli::Y,
        CircuitPauli::Z => Pauli::Z,
        CircuitPauli::I => unreachable!("PauliMap omits identity terms"),
    }
}

/// Both executors omit the identity and translate two-qubit gates in pairs.
pub(crate) fn single_qubit_op(gate: GateType, qubit: QubitId) -> Option<QuantumOp> {
    use Clifford1 as C;
    use GateType as G;
    use Pauli::{X, Y, Z};

    let reset = |basis| QuantumOp::Reset { basis, qubit };
    let pauli = |basis| QuantumOp::Pauli { basis, qubit };
    let t = |basis, adjoint| QuantumOp::T {
        basis,
        qubit,
        adjoint,
    };
    let clifford1 = |gate| QuantumOp::Gate1 { gate, qubit };
    Some(match gate {
        G::I => return None,
        G::RX => reset(X),
        G::RY => reset(Y),
        G::RZ => reset(Z),
        G::X => pauli(X),
        G::Y => pauli(Y),
        G::Z => pauli(Z),
        G::T_YZ | G::T_YZ_DAG => t(X, gate == G::T_YZ_DAG),
        G::T_XZ | G::T_XZ_DAG => t(Y, gate == G::T_XZ_DAG),
        G::T | G::T_DAG => t(Z, gate == G::T_DAG),
        G::H => clifford1(C::H),
        G::H_XY => clifford1(C::H_XY),
        G::H_YZ => clifford1(C::H_YZ),
        G::H_NXY => clifford1(C::H_NXY),
        G::H_NXZ => clifford1(C::H_NXZ),
        G::H_NYZ => clifford1(C::H_NYZ),
        G::SQRT_X => clifford1(C::SQRT_X),
        G::SQRT_X_DAG => clifford1(C::SQRT_X_DAG),
        G::SQRT_Y => clifford1(C::SQRT_Y),
        G::SQRT_Y_DAG => clifford1(C::SQRT_Y_DAG),
        G::S => clifford1(C::S),
        G::S_DAG => clifford1(C::S_DAG),
        G::C_XYZ => clifford1(C::C_XYZ),
        G::C_ZYX => clifford1(C::C_ZYX),
        G::C_NXYZ => clifford1(C::C_NXYZ),
        G::C_XNYZ => clifford1(C::C_XNYZ),
        G::C_XYNZ => clifford1(C::C_XYNZ),
        G::C_NZYX => clifford1(C::C_NZYX),
        G::C_ZNYX => clifford1(C::C_ZNYX),
        G::C_ZYNX => clifford1(C::C_ZYNX),
        G::XCX | G::XCY | G::XCZ | G::YCX | G::YCY | G::YCZ | G::CX | G::CY | G::CZ => {
            unreachable!("two-qubit gates are handled first")
        }
    })
}

#[cfg(test)]
mod tests {
    use bloq_ir::{Bloq, circuit::CoordCircuit, lowering::BloqTemplate};
    use glam::IVec2;

    use super::GateType;
    use crate::backend::{
        Instruction, PauliBasis, PauliString, Simulator, single_qubit_instruction,
    };
    use crate::{CircuitExecutor, lower, test_support::quantum_node};

    fn execute_both_paths(circuit: CoordCircuit) -> [Simulator; 2] {
        let executor = CircuitExecutor::new(&circuit).unwrap();
        let mut direct = Simulator::with_seed(executor.qubit_count(), 0);
        executor.run_shot(&mut direct).unwrap();

        let mut bloq = Bloq::new();
        let template = bloq.add_template(BloqTemplate::new(circuit));
        bloq.add_node(quantum_node(template, 0, IVec2::ZERO));
        let program = lower(&bloq, &Default::default()).unwrap();
        let dynamic = program.run(Default::default()).unwrap();
        [direct, dynamic.simulator]
    }

    /// Both execution paths must send each +X and +Z input to the +1
    /// eigenspace of Stim's signed image of that generator.
    #[test]
    fn clifford_tableaux_match_stim() {
        for gate in GateType::iter().filter(|g| !g.is_non_clifford() && !g.is_reset()) {
            let tableau = stim::Tableau::from_named_gate(&gate.to_string()).unwrap();
            let targets = &[IVec2::ZERO, IVec2::X][..tableau.num_qubits()];
            for (q, &target) in targets.iter().enumerate() {
                for (plus, image) in [(true, tableau.x_output(q)), (false, tableau.z_output(q))] {
                    let mut circuit = CoordCircuit::new();
                    if plus {
                        circuit.do_gate(GateType::H, [target]).unwrap();
                    }
                    circuit.do_gate(gate, targets.iter().copied()).unwrap();
                    let axis: PauliString = image.to_string().parse().unwrap();
                    for sim in execute_both_paths(circuit) {
                        assert_eq!(
                            sim.peek_observable_expectation(&axis).unwrap(),
                            1.0,
                            "{gate:?} → {image}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn dedicated_single_qubit_instructions_keep_axis_and_sign() {
        use PauliBasis::{X, Y, Z};
        let reset = |basis| Some(Instruction::Reset { basis, qubit: 3 });
        let pauli = |basis| Some(Instruction::Pauli { basis, qubit: 3 });
        let t = |basis, adjoint| {
            Some(Instruction::T {
                basis,
                qubit: 3,
                adjoint,
            })
        };
        let cases = [
            (GateType::I, None),
            (GateType::X, pauli(X)),
            (GateType::Y, pauli(Y)),
            (GateType::Z, pauli(Z)),
            (GateType::RX, reset(X)),
            (GateType::RY, reset(Y)),
            (GateType::RZ, reset(Z)),
            (GateType::T, t(Z, false)),
            (GateType::T_DAG, t(Z, true)),
            (GateType::T_YZ, t(X, false)),
            (GateType::T_YZ_DAG, t(X, true)),
            (GateType::T_XZ, t(Y, false)),
            (GateType::T_XZ_DAG, t(Y, true)),
        ];
        for (gate, expected) in cases {
            assert_eq!(single_qubit_instruction(gate, 3), expected, "{gate:?}");
        }
    }
}
