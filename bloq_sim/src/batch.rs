use crate::frame::by_width;
use crate::measurement::TOLERANCE;
use crate::pauli::Axis;
use crate::{
    Gate1Q, MeasureResult, PauliBasis, PauliString, SimError, SimRng, TableauSimulator, distinct,
};

/// One instruction for [`TableauSimulator::apply_batch`].
/// Record references are zero-based and local to this batch.
#[derive(Clone, Debug, PartialEq)]
pub enum Instruction {
    /// Named single-qubit Clifford.
    Gate1 {
        /// Clifford transformation.
        gate: Gate1Q,
        /// Operand.
        qubit: usize,
    },
    /// Two-qubit controlled Pauli.
    Gate2 {
        /// Control axis.
        control: PauliBasis,
        /// Target axis.
        target: PauliBasis,
        /// Control site.
        control_qubit: usize,
        /// Target site.
        target_qubit: usize,
    },
    /// Unconditional Pauli correction.
    Pauli {
        /// Correction axis.
        basis: PauliBasis,
        /// Operand.
        qubit: usize,
    },
    /// Single-site T or T†.
    T {
        /// Rotation axis.
        basis: PauliBasis,
        /// Operand.
        qubit: usize,
        /// Select the inverse.
        adjoint: bool,
    },
    /// T or T† about a Pauli product.
    TPauli {
        /// Signed Hermitian axis.
        axis: PauliString,
        /// Select the inverse.
        adjoint: bool,
    },
    /// Apply `exp(−i · kernel_angle · axis)`.
    PauliRotation {
        /// Signed Hermitian axis.
        axis: PauliString,
        /// Kernel angle in radians.
        kernel_angle: f64,
    },
    /// Negate only the all-ones sector of three distinct qubits.
    Ccz {
        /// First operand.
        first: usize,
        /// Second operand.
        second: usize,
        /// Third operand.
        third: usize,
    },
    /// Exchange two qubits.
    Swap {
        /// First operand.
        first: usize,
        /// Second operand.
        second: usize,
    },
    /// Exchange single excitations with a phase of i.
    ISwap {
        /// First operand.
        first: usize,
        /// Second operand.
        second: usize,
    },
    /// Adjoint of [`Self::ISwap`].
    ISwapDag {
        /// First operand.
        first: usize,
        /// Second operand.
        second: usize,
    },
    /// Record the sampled eigenvalue bit of a signed Pauli product.
    Measure(PauliString),
    /// Measure a single site without constructing a Pauli product.
    MeasureBasis {
        /// Measured axis.
        basis: PauliBasis,
        /// Operand.
        qubit: usize,
        /// Independent classical readout error probability.
        flip_probability: f64,
    },
    /// Measure a product and independently flip its classical record.
    MeasureWithReadoutError {
        /// Signed Hermitian observable.
        observable: PauliString,
        /// Readout error probability.
        probability: f64,
    },
    /// Emit a possibly noisy classical bit.
    Record {
        /// Original value.
        value: bool,
        /// Probability of reporting its complement.
        flip_probability: f64,
    },
    /// Apply one alternative at most. Unassigned probability is identity.
    RandomPauli {
        /// Absolute weights, one per alternative.
        probabilities: Vec<f64>,
        /// Pauli products in sampling order.
        alternatives: Vec<PauliString>,
        /// Record whether an alternative fired.
        heralded: bool,
    },
    /// Sample one of X, Y, Z uniformly with the given total probability.
    Depolarize1 {
        /// Operand.
        qubit: usize,
        /// Total probability of an error.
        probability: f64,
    },
    /// Sample one of the 15 nonidentity Pauli pairs uniformly.
    Depolarize2 {
        /// First operand.
        first: usize,
        /// Second operand.
        second: usize,
        /// Total probability of an error.
        probability: f64,
    },
    /// Apply at most one single-qubit Pauli error.
    PauliChannel1 {
        /// Operand.
        qubit: usize,
        /// Absolute probabilities in X, Y, Z order.
        probabilities: [f64; 3],
    },
    /// Append an expectation without measuring.
    Expectation(PauliString),
    /// Reset to a positive Pauli eigenstate.
    Reset {
        /// Reset basis.
        basis: PauliBasis,
        /// Operand.
        qubit: usize,
    },
    /// Apply a Pauli when a previous reported bit is true.
    ConditionalPauli {
        /// Correction axis.
        basis: PauliBasis,
        /// Operand.
        qubit: usize,
        /// Record index.
        control: usize,
    },
}

/// Ordered results of a successful instruction batch.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BatchOutcome {
    /// Measurements, explicit records and heralds in program order.
    pub records: Vec<MeasureResult>,
    /// Read-only queries in program order.
    pub expectation_values: Vec<f64>,
    /// Peak [`TableauSimulator::rank`] after an instruction, zero for an empty batch.
    pub max_rank: usize,
}

impl BatchOutcome {
    fn clear(&mut self) {
        self.records.clear();
        self.expectation_values.clear();
        self.max_rank = 0;
    }
}

fn check_probability(p: f64) -> Result<(), SimError> {
    if (0.0..=1.).contains(&p) {
        Ok(())
    } else {
        Err(SimError::InvalidProbability(p))
    }
}

fn check_distribution(weights: &[f64]) -> Result<(), SimError> {
    let mut total = 0.;
    for &w in weights {
        check_probability(w)?;
        total += w;
    }
    if total > 1. + TOLERANCE {
        Err(SimError::InvalidProbabilityDistribution)
    } else {
        Ok(())
    }
}

fn choose(rng: &mut SimRng, weights: &[f64]) -> Option<usize> {
    if weights.len() == 1 {
        return rng.flip(weights[0]).then_some(0);
    }
    if weights.iter().all(|&p| p == 0.) {
        return None;
    }
    let sample = rng.uniform();
    let mut cumulative = 0.;
    weights.iter().position(|&p| {
        cumulative += p;
        sample < cumulative
    })
}

/// Partition the firing interval into equal bins using the same draw.
/// Summing rounded bin widths can leave a gap even at probability one.
fn depolarizing_error(rng: &mut SimRng, probability: f64, alternatives: usize) -> Option<usize> {
    if probability == 0. {
        return None;
    }
    let draw = rng.uniform();
    (draw < probability).then(|| {
        let index = (draw / probability * alternatives as f64) as usize;
        index.min(alternatives - 1)
    })
}

fn recorded(rng: &mut SimRng, raw: MeasureResult, flip: f64) -> MeasureResult {
    if flip == 0. {
        return raw;
    }
    let changed = rng.flip(flip);
    let (a, b) = if changed {
        (flip, 1. - flip)
    } else {
        (1. - flip, flip)
    };
    let probability = raw.probability * a + (1. - raw.probability) * b;
    MeasureResult::new(raw.outcome ^ changed, probability)
}

const XYZ: [PauliBasis; 3] = [PauliBasis::X, PauliBasis::Y, PauliBasis::Z];

impl TableauSimulator {
    /// Execute a batch atomically. A failed instruction rolls back the entire
    /// batch, including measurements, pending corrections and register growth.
    ///
    /// # Errors
    /// Rejects malformed operands, axes, probabilities and record references.
    /// Propagates simulation errors such as component budget exhaustion.
    pub fn apply_batch(&mut self, instructions: &[Instruction]) -> Result<BatchOutcome, SimError> {
        let mut out = BatchOutcome::default();
        self.apply_batch_into(instructions, &mut out)?;
        Ok(out)
    }

    /// Execute a batch and reuse the output vectors. The output is empty on
    /// failure. Prevalidated Clifford batches need no simulator snapshot.
    ///
    /// # Errors
    /// Returns the same errors as [`Self::apply_batch`].
    pub fn apply_batch_into(
        &mut self,
        instructions: &[Instruction],
        out: &mut BatchOutcome,
    ) -> Result<(), SimError> {
        out.clear();
        let stage = self.validate_batch(instructions)?;
        let result = if stage {
            let mut trial = self.clone();
            let result = trial.execute(instructions, out);
            if result.is_ok() {
                *self = trial;
            }
            result
        } else {
            self.execute(instructions, out)
        };
        if result.is_err() {
            out.clear();
        }
        result
    }

    /// Validate all structural errors first. Each T can introduce at most
    /// one virtual bit. A CCZ uses at most seven rotations. Measurements
    /// can join components but cannot increase total active width.
    fn validate_batch(&self, ops: &[Instruction]) -> Result<bool, SimError> {
        use Instruction::*;
        let mut records = 0;
        let mut bound = self.active_qubits();
        let mut projected_width = 0;
        let mut stage = false;
        for op in ops {
            match op {
                Gate2 {
                    control_qubit: a,
                    target_qubit: b,
                    ..
                }
                | ISwap {
                    first: a,
                    second: b,
                }
                | ISwapDag {
                    first: a,
                    second: b,
                } => distinct(*a, *b)?,
                Ccz {
                    first: a,
                    second: b,
                    third: c,
                } => {
                    distinct(*a, *b)?;
                    distinct(*a, *c)?;
                    distinct(*b, *c)?;
                    bound = bound.saturating_add(7);
                }
                T { .. } => bound = bound.saturating_add(1),
                TPauli { axis, .. } | PauliRotation { axis, .. } => {
                    if let PauliRotation { kernel_angle, .. } = op
                        && !kernel_angle.is_finite()
                    {
                        return Err(SimError::InvalidRotationAngle(*kernel_angle));
                    }
                    axis.validate()?;
                    bound = bound.saturating_add(1);
                }
                Measure(p) | MeasureWithReadoutError { observable: p, .. } => {
                    p.validate()?;
                    if let MeasureWithReadoutError { probability: p, .. } = op {
                        check_probability(*p)?;
                    }
                    projected_width = bound;
                    records += 1;
                }
                MeasureBasis {
                    flip_probability, ..
                }
                | Record {
                    flip_probability, ..
                } => {
                    check_probability(*flip_probability)?;
                    if matches!(op, MeasureBasis { .. }) {
                        projected_width = bound;
                    }
                    records += 1;
                }
                Reset { .. } => projected_width = bound,
                RandomPauli {
                    probabilities,
                    alternatives,
                    heralded,
                } => {
                    if probabilities.len() != alternatives.len() {
                        return Err(SimError::InvalidProbabilityDistribution);
                    }
                    check_distribution(probabilities)?;
                    records += usize::from(*heralded);
                }
                Depolarize1 { probability: p, .. } => check_probability(*p)?,
                Depolarize2 {
                    first,
                    second,
                    probability: p,
                } => {
                    distinct(*first, *second)?;
                    check_probability(*p)?;
                }
                PauliChannel1 { probabilities, .. } => check_distribution(probabilities)?,
                ConditionalPauli { control, .. } if *control >= records => {
                    return Err(SimError::MissingBatchRecord { index: *control });
                }
                Expectation(p) => {
                    p.validate()?;
                    // Growth can depend on a previous conditional correction.
                    stage |= Axis::Product(p).out_of_range(self.num_qubits()).is_some();
                }
                _ => {}
            }
        }
        // Unitary dense steps preserve norm. Projecting two or more
        // coordinates can leave an arbitrarily small unnormalized slice,
        // so the rank bound alone cannot rule out a pruning error.
        stage |= projected_width > 1;
        if bound > self.active_qubits() || projected_width != 0 {
            stage |= bound > crate::amplitudes::DENSE_BITS
                || self.limits.epsilon > 1e-12
                || self.limits.cap < (1usize << bound);
        }
        Ok(stage && ops.len() > 1)
    }

    fn execute(&mut self, ops: &[Instruction], out: &mut BatchOutcome) -> Result<(), SimError> {
        // Dispatch once for a fixed-width register. New gate operands take
        // the dynamic path on growth, including conditional register growth.
        by_width!(self.frame.words, W, self.execute_width::<W>(ops, out))
    }

    fn execute_width<const W: usize>(
        &mut self,
        ops: &[Instruction],
        out: &mut BatchOutcome,
    ) -> Result<(), SimError> {
        use Instruction::*;
        for op in ops {
            match *op {
                Gate1 { gate, qubit } => {
                    self.grow(qubit + 1);
                    if W == self.frame.words {
                        self.frame.gate1::<W>(gate, qubit);
                    } else {
                        self.frame.gate1::<0>(gate, qubit);
                    }
                }
                Gate2 {
                    control,
                    target,
                    control_qubit: a,
                    target_qubit: b,
                } => {
                    self.grow(a.max(b) + 1);
                    if W == self.frame.words {
                        self.frame.gate2::<W>(control, target, a, b);
                    } else {
                        self.frame.gate2::<0>(control, target, a, b);
                    }
                }
                Pauli { basis, qubit } => self.pauli_basis(basis, qubit),
                T {
                    basis,
                    qubit,
                    adjoint,
                } => self.t_basis(basis, qubit, adjoint)?,
                TPauli { ref axis, adjoint } => self.t_pauli(axis, adjoint)?,
                PauliRotation {
                    ref axis,
                    kernel_angle,
                } => self.pauli_rotation(axis, kernel_angle)?,
                Ccz {
                    first,
                    second,
                    third,
                } => self.ccz(first, second, third)?,
                Swap { first, second } => self.swap(first, second),
                ISwap { first, second } => self.iswap(first, second)?,
                ISwapDag { first, second } => self.iswap_dag(first, second)?,
                Measure(ref p) => out.records.push(self.measure_observable(p)?),
                MeasureBasis {
                    basis,
                    qubit,
                    flip_probability,
                } => {
                    let raw = self.measure_basis(basis, qubit)?;
                    out.records
                        .push(recorded(&mut self.rng, raw, flip_probability));
                }
                MeasureWithReadoutError {
                    ref observable,
                    probability,
                } => {
                    let raw = self.measure_observable(observable)?;
                    out.records.push(recorded(&mut self.rng, raw, probability));
                }
                Record {
                    value,
                    flip_probability,
                } => {
                    let raw = MeasureResult::new(value, 1.);
                    out.records
                        .push(recorded(&mut self.rng, raw, flip_probability));
                }
                RandomPauli {
                    ref probabilities,
                    ref alternatives,
                    heralded,
                } => {
                    let selected = choose(&mut self.rng, probabilities);
                    if let Some(i) = selected {
                        self.pauli(&alternatives[i]);
                    }
                    if heralded {
                        let total = probabilities.iter().sum::<f64>().min(1.);
                        let outcome = selected.is_some();
                        let probability = if outcome { total } else { 1. - total };
                        out.records.push(MeasureResult::new(outcome, probability));
                    }
                }
                Depolarize1 { qubit, probability } => {
                    if let Some(i) = depolarizing_error(&mut self.rng, probability, 3) {
                        self.pauli_basis(XYZ[i], qubit);
                    }
                }
                Depolarize2 {
                    first,
                    second,
                    probability,
                } => {
                    if let Some(i) = depolarizing_error(&mut self.rng, probability, 15) {
                        let (a, b) = ((i + 1) / 4, (i + 1) % 4);
                        if a != 0 {
                            self.pauli_basis(XYZ[a - 1], first);
                        }
                        if b != 0 {
                            self.pauli_basis(XYZ[b - 1], second);
                        }
                    }
                }
                PauliChannel1 {
                    qubit,
                    probabilities,
                } => {
                    // A fixed single-site error consumes no draw. General
                    // multi-alternative RandomPauli channels still sample.
                    let selected = probabilities
                        .iter()
                        .position(|&p| p == 1.)
                        .or_else(|| choose(&mut self.rng, &probabilities));
                    if let Some(i) = selected {
                        self.pauli_basis(XYZ[i], qubit);
                    }
                }
                Expectation(ref p) => out
                    .expectation_values
                    .push(self.peek_observable_expectation(p)?),
                Reset { basis, qubit } => self.reset_basis(basis, qubit)?,
                ConditionalPauli {
                    basis,
                    qubit,
                    control,
                } => {
                    if out.records[control].outcome {
                        self.pauli_basis(basis, qubit);
                    }
                }
            }
            out.max_rank = out.max_rank.max(self.rank());
        }
        Ok(())
    }
}
