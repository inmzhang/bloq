//! Translate circuit and VM operands for the tableau simulator.

use bloq_ir::circuit::{GateType, PauliBasis as CircuitBasis, PauliMap};
use glam::IVec2;
use rustc_hash::FxHashMap;

use crate::gate_table::{pauli_basis, pauli_map_basis, single_qubit_op};
use crate::instruction::{Clifford1, Pauli as VmPauli, PauliProduct, QuantumOp, QubitId};
use crate::{ExecError, RuntimeError};

pub(crate) use bloq_sim::{
    BatchOutcome, Gate1Q, Instruction, Pauli, PauliBasis, PauliString, SimError, SimRng,
    TableauSimulator as Simulator,
};

impl From<Clifford1> for Gate1Q {
    fn from(gate: Clifford1) -> Self {
        match gate {
            Clifford1::H => Self::H,
            Clifford1::H_XY => Self::Hxy,
            Clifford1::H_YZ => Self::Hyz,
            Clifford1::H_NXY => Self::Hnxy,
            Clifford1::H_NXZ => Self::Hnxz,
            Clifford1::H_NYZ => Self::Hnyz,
            Clifford1::SQRT_X => Self::SqrtX,
            Clifford1::SQRT_X_DAG => Self::SqrtXDag,
            Clifford1::SQRT_Y => Self::SqrtY,
            Clifford1::SQRT_Y_DAG => Self::SqrtYDag,
            Clifford1::S => Self::S,
            Clifford1::S_DAG => Self::SDag,
            Clifford1::C_XYZ => Self::Cxyz,
            Clifford1::C_ZYX => Self::Czyx,
            Clifford1::C_NXYZ => Self::Cnxyz,
            Clifford1::C_XNYZ => Self::Cxnyz,
            Clifford1::C_XYNZ => Self::Cxynz,
            Clifford1::C_NZYX => Self::Cnzyx,
            Clifford1::C_ZNYX => Self::Cznyx,
            Clifford1::C_ZYNX => Self::Czynx,
        }
    }
}

impl From<VmPauli> for PauliBasis {
    fn from(axis: VmPauli) -> Self {
        match axis {
            VmPauli::X => Self::X,
            VmPauli::Y => Self::Y,
            VmPauli::Z => Self::Z,
        }
    }
}

impl From<VmPauli> for Pauli {
    fn from(axis: VmPauli) -> Self {
        PauliBasis::from(axis).into()
    }
}

pub(crate) fn sim_basis(basis: CircuitBasis) -> PauliBasis {
    pauli_basis(basis).into()
}

/// The static and causal paths share the VM's single-qubit gate table.
pub(crate) fn single_qubit_instruction(gate: GateType, qubit: QubitId) -> Option<Instruction> {
    single_qubit_op(gate, qubit).as_ref().map(gate_instruction)
}

/// Convert one unconditional gate or reset. Measurements, feed-forward and
/// noise channels require separate record or operand handling.
pub(crate) fn gate_instruction(op: &QuantumOp) -> Instruction {
    match *op {
        QuantumOp::Gate1 { gate, qubit } => Instruction::Gate1 {
            gate: gate.into(),
            qubit: qubit as usize,
        },
        QuantumOp::Gate2 {
            control_basis,
            target_basis,
            control,
            target,
        } => Instruction::Gate2 {
            control: control_basis.into(),
            target: target_basis.into(),
            control_qubit: control as usize,
            target_qubit: target as usize,
        },
        QuantumOp::Pauli { basis, qubit } => Instruction::Pauli {
            basis: basis.into(),
            qubit: qubit as usize,
        },
        QuantumOp::T {
            basis,
            qubit,
            adjoint,
        } => Instruction::T {
            basis: basis.into(),
            qubit: qubit as usize,
            adjoint,
        },
        QuantumOp::Reset { basis, qubit } => Instruction::Reset {
            basis: basis.into(),
            qubit: qubit as usize,
        },
        _ => unreachable!("expected a gate or reset"),
    }
}

/// Engine probabilities are ordered X, Y, Z for both VM execution paths.
pub(crate) fn pauli_error(basis: PauliBasis, qubit: usize, probability: f64) -> Instruction {
    let probabilities = match basis {
        PauliBasis::X => [probability, 0.0, 0.0],
        PauliBasis::Y => [0.0, probability, 0.0],
        PauliBasis::Z => [0.0, 0.0, probability],
    };
    Instruction::PauliChannel1 {
        qubit,
        probabilities,
    }
}

/// Global circuit coordinates mapped to dense VM qubit IDs.
#[derive(Clone, Copy)]
pub(crate) struct LayoutCtx<'a>(pub(crate) &'a FxHashMap<IVec2, QubitId>);

impl LayoutCtx<'_> {
    pub(crate) fn qubit(self, coord: IVec2) -> Result<QubitId, ExecError> {
        self.0
            .get(&coord)
            .copied()
            .ok_or(ExecError::UnknownCoord(coord))
    }

    pub(crate) fn index(self, coord: IVec2) -> Result<usize, ExecError> {
        Ok(self.qubit(coord)? as usize)
    }

    /// Boundary maps may represent the identity.
    pub(crate) fn pauli_map(self, map: &PauliMap) -> Result<PauliString, ExecError> {
        let mut result = PauliString::new(self.0.len());
        for (&coord, &axis) in map.iter() {
            result.set(self.index(coord)?, pauli_map_basis(axis).into());
        }
        Ok(result)
    }

    pub(crate) fn observable(self, map: &PauliMap) -> Result<PauliString, ExecError> {
        if map.is_empty() {
            return Err(ExecError::EmptyMppProduct);
        }
        self.pauli_map(map)
    }
}

/// VM products may be signed. Reject duplicate and out-of-register sites.
pub(crate) fn pauli_product(
    product: &PauliProduct,
    width: usize,
) -> Result<PauliString, RuntimeError> {
    let mut out = PauliString::new(width);
    for &(qubit, axis) in &product.terms {
        let qubit = qubit as usize;
        if qubit >= width || out.get(qubit) != Pauli::I {
            return Err(RuntimeError::InvalidProgram("invalid Pauli operand"));
        }
        out.set(qubit, axis.into());
    }
    if product.negative {
        out.phase_shift(2);
    }
    Ok(out)
}

pub(crate) fn measure_product(
    product: &PauliProduct,
    width: usize,
    flip_probability: f64,
) -> Result<Instruction, RuntimeError> {
    // Negation changes the sampling threshold. Keep signed products intact
    // so the same seed selects the same branch.
    Ok(match &*product.terms {
        &[(qubit, axis)] if !product.negative && (qubit as usize) < width => {
            Instruction::MeasureBasis {
                basis: axis.into(),
                qubit: qubit as usize,
                flip_probability,
            }
        }
        _ => Instruction::MeasureWithReadoutError {
            observable: pauli_product(product, width)?,
            probability: flip_probability,
        },
    })
}

/// The frame flips the opposite axis. Form Y = iXZ after both sign changes.
pub(crate) fn framed_logical_axes(
    mut x: PauliString,
    mut z: PauliString,
    (frame_x, frame_z): (bool, bool),
) -> [PauliString; 3] {
    x.phase_shift(2 * i32::from(frame_z));
    z.phase_shift(2 * i32::from(frame_x));
    let mut y = &x * &z;
    y.phase_shift(1);
    [x, y, z]
}

pub(crate) fn logical_bloch(
    sim: &Simulator,
    [x, y, z]: &[PauliString; 3],
) -> Result<(f64, f64, f64), SimError> {
    Ok((
        sim.peek_observable_expectation(x)?,
        sim.peek_observable_expectation(y)?,
        sim.peek_observable_expectation(z)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_single_qubit_measurement_rejects_out_of_range_operand() {
        let product = PauliProduct {
            negative: false,
            terms: Box::new([(1, VmPauli::X)]),
        };
        assert!(matches!(
            measure_product(&product, 1, 0.0),
            Err(RuntimeError::InvalidProgram(_))
        ));
    }
}
