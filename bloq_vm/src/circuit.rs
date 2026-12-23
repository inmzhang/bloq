//! Translate a flattened [`CoordCircuit`] op stream into engine instructions,
//! and replay it.
//!
//! The IR addresses qubits by [`glam::IVec2`] coordinate and measurements by circuit-
//! local id; the engine addresses both by dense index. Nothing about that
//! translation depends on the shot, so it happens once — in [`prepare_ops`] —
//! and every shot replays the result through
//! [`Simulator::apply_batch_into`].

use bloq_ir::circuit::{ConditionalCorrection, CoordCircuit, Op};
use bloq_ir::lowering::validate_template_circuit;
use rustc_hash::FxHashMap;

use super::ExecError;
use crate::backend::{
    BatchOutcome, Instruction, LayoutCtx, Simulator, pauli_error, sim_basis,
    single_qubit_instruction,
};

/// The measurement outcomes of one shot, indexed by (global) measurement id.
///
/// Outcome `true` is the `−1` eigenvalue (a stim "1" record bit).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShotRecord {
    records: Vec<Option<bool>>,
    aliases: FxHashMap<u32, u32>,
}

impl ShotRecord {
    /// The outcome of measurement `id`, or `None` if it was not produced.
    #[must_use]
    pub fn get(&self, id: u32) -> Option<bool> {
        let id = self.aliases.get(&id).copied().unwrap_or(id);
        self.records.get(id as usize).copied().flatten()
    }

    /// The outcome of measurement `id`, erroring if it has not been produced.
    ///
    /// # Errors
    /// [`ExecError::MissingRecord`] if `id` is absent.
    pub fn require(&self, id: u32) -> Result<bool, ExecError> {
        self.get(id).ok_or(ExecError::MissingRecord(id))
    }

    pub(crate) fn set(&mut self, id: u32, value: bool) {
        let id = id as usize;
        if id >= self.records.len() {
            self.records.resize(id + 1, None);
        }
        self.records[id] = Some(value);
    }

    pub(crate) fn with_len(len: u32) -> Self {
        Self {
            records: vec![None; len as usize],
            aliases: FxHashMap::default(),
        }
    }

    /// Each selected plan maps virtual instance records directly to one
    /// physical record. RUS snapshots retain this map with the outcomes.
    pub(crate) fn select_aliases(&mut self, aliases: &[(u32, u32)]) {
        self.aliases.extend(aliases.iter().copied());
    }
}

// ==============================================================================
// Translation
// ==============================================================================

/// One op stream in engine form: the instructions, plus the global record id
/// each of its measurements produces.
///
/// The two vectors are parallel by construction — `record_ids[i]` names the
/// `i`-th measurement in `instructions`, which is exactly the
/// indexing [`crate::backend::BatchOutcome::records`] uses.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct PreparedOps {
    instructions: Vec<Instruction>,
    record_ids: Vec<u32>,
}

impl PreparedOps {
    /// Replay the stream on `sim`, binding each outcome to its global record
    /// id. Returns the largest component rank reached in the batch.
    ///
    /// # Errors
    /// Propagates engine errors without committing any records.
    pub(crate) fn run(
        &self,
        sim: &mut Simulator,
        record: &mut ShotRecord,
        outcome: &mut BatchOutcome,
    ) -> Result<usize, ExecError> {
        sim.apply_batch_into(&self.instructions, outcome)?;
        debug_assert_eq!(
            outcome.records.len(),
            self.record_ids.len(),
            "preparation counted the batch's measurements"
        );
        for (&id, result) in self.record_ids.iter().zip(&outcome.records) {
            record.set(id, result.outcome);
        }
        Ok(outcome.max_rank)
    }

    /// The global record ids this stream produces, in batch order.
    #[cfg(test)]
    pub(crate) fn record_ids(&self) -> &[u32] {
        &self.record_ids
    }
}

/// Translate `ops` into engine instructions. `remap` maps a circuit-local
/// measurement id to the id its outcome is recorded under (identity for a
/// standalone circuit).
///
/// # Errors
/// [`ExecError::UnflattenedRepeat`] if any repeat remains,
/// [`ExecError::UnknownCoord`] if an operand is outside `layout`,
/// [`ExecError::EmptyMppProduct`] for an empty MPP product, or
/// [`ExecError::MissingRecord`] if a conditional correction reads a
/// measurement the same stream has not produced yet.
pub(crate) fn prepare_ops(
    ops: &[Op],
    layout: LayoutCtx<'_>,
    remap: &impl Fn(u32) -> u32,
) -> Result<PreparedOps, ExecError> {
    let mut prepared = PreparedOps::default();
    // Circuit-local measurement id to its position in the batch's outcome
    // vector, which is how a conditional correction names its control. Only
    // ids this stream has already measured are in here, so a correction that
    // reads ahead of itself is caught during preparation rather than once per
    // shot.
    let mut produced: FxHashMap<u32, usize> = FxHashMap::default();

    for op in ops {
        match op {
            Op::Gate { gate, qubits } => {
                if let Some((control, target)) = gate.two_qubit_bases() {
                    debug_assert!(qubits.len().is_multiple_of(2), "two-qubit gate arg count");
                    for pair in qubits.as_chunks::<2>().0 {
                        prepared.instructions.push(Instruction::Gate2 {
                            control: sim_basis(control),
                            target: sim_basis(target),
                            control_qubit: layout.index(pair[0])?,
                            target_qubit: layout.index(pair[1])?,
                        });
                    }
                } else {
                    for &coord in qubits {
                        let index = layout.qubit(coord)?;
                        prepared
                            .instructions
                            .extend(single_qubit_instruction(*gate, index));
                    }
                }
            }
            Op::Measure {
                basis,
                qubits,
                measurements,
                flip_probability,
            } => {
                for (coord, &id) in qubits.iter().zip(measurements) {
                    push_measurement(
                        &mut prepared,
                        &mut produced,
                        id,
                        remap(id),
                        Instruction::MeasureBasis {
                            basis: sim_basis(*basis),
                            qubit: layout.index(*coord)?,
                            flip_probability: *flip_probability,
                        },
                    );
                }
            }
            Op::MPP {
                products,
                measurements,
            } => {
                for (product, &id) in products.iter().zip(measurements) {
                    let obs = layout.observable(product)?;
                    push_measurement(
                        &mut prepared,
                        &mut produced,
                        id,
                        remap(id),
                        Instruction::Measure(obs),
                    );
                }
            }
            Op::ConditionalPauli(corrections) => {
                for correction in corrections {
                    prepared
                        .instructions
                        .push(conditional(correction, layout, remap, &produced)?);
                }
            }
            Op::Depolarize1 {
                probability,
                qubits,
            } => {
                for &qubit in qubits {
                    prepared.instructions.push(Instruction::Depolarize1 {
                        qubit: layout.index(qubit)?,
                        probability: *probability,
                    });
                }
            }
            Op::Depolarize2 {
                probability,
                qubits,
            } => {
                debug_assert!(qubits.len().is_multiple_of(2), "two-qubit noise arg count");
                for pair in qubits.as_chunks::<2>().0 {
                    prepared.instructions.push(Instruction::Depolarize2 {
                        first: layout.index(pair[0])?,
                        second: layout.index(pair[1])?,
                        probability: *probability,
                    });
                }
            }
            Op::PauliError {
                probability,
                pauli,
                qubits,
            } => {
                for &qubit in qubits {
                    prepared.instructions.push(pauli_error(
                        sim_basis(*pauli),
                        layout.index(qubit)?,
                        *probability,
                    ));
                }
            }
            Op::Tick => {}
            Op::Repeat { .. } => return Err(ExecError::UnflattenedRepeat),
        }
    }
    Ok(prepared)
}

fn push_measurement(
    prepared: &mut PreparedOps,
    produced: &mut FxHashMap<u32, usize>,
    local: u32,
    global: u32,
    instruction: Instruction,
) {
    produced.insert(local, prepared.record_ids.len());
    prepared.record_ids.push(global);
    prepared.instructions.push(instruction);
}

fn conditional(
    correction: &ConditionalCorrection,
    layout: LayoutCtx<'_>,
    remap: &impl Fn(u32) -> u32,
    produced: &FxHashMap<u32, usize>,
) -> Result<Instruction, ExecError> {
    let control = *produced
        .get(&correction.control)
        .ok_or_else(|| ExecError::MissingRecord(remap(correction.control)))?;
    Ok(Instruction::ConditionalPauli {
        basis: sim_basis(correction.pauli),
        qubit: layout.index(correction.target)?,
        control,
    })
}

/// Require a global identity for every record produced or consumed by `ops`.
pub(crate) fn validate_record_remap(
    ops: &[Op],
    remap: &FxHashMap<u32, u32>,
) -> Result<(), ExecError> {
    for op in ops {
        let records: &[u32] = match op {
            Op::Measure { measurements, .. } | Op::MPP { measurements, .. } => measurements,
            _ => &[],
        };
        for &record in records {
            if !remap.contains_key(&record) {
                return Err(ExecError::MissingRecordRemap(record));
            }
        }
        if let Op::ConditionalPauli(corrections) = op {
            for correction in corrections {
                if !remap.contains_key(&correction.control) {
                    return Err(ExecError::MissingRecordRemap(correction.control));
                }
            }
        }
    }
    Ok(())
}

// ==============================================================================
// Flat single-circuit executor
// ==============================================================================

/// Replays a flattened [`CoordCircuit`] against a [`Simulator`].
///
/// Qubit coordinates are mapped to dense engine indices once (sorted by
/// `(x, y)`, matching [`CoordCircuit::build_coord_to_index`]); measurement ids
/// are used as-is. For whole-program execution (global layout, per-instance
/// offsets and id remaps) see [`run_bloq`](super::run_bloq).
#[derive(Debug)]
pub struct CircuitExecutor {
    qubit_count: usize,
    prepared: PreparedOps,
}

impl CircuitExecutor {
    /// Build an executor over a **flattened** circuit (no [`Op::Repeat`]),
    /// translating it to engine instructions up front.
    ///
    /// # Errors
    ///
    /// [`ExecError::UnflattenedRepeat`] if any repeat remains,
    /// [`ExecError::InvalidCircuit`] if the circuit fails the same structural
    /// preflight used by Bloq IR template emission, or any
    /// circuit-preparation error.
    ///
    /// # Panics
    ///
    /// Panics only if a validated [`CoordCircuit`] lacks its required entry body.
    pub fn new(circuit: &CoordCircuit) -> Result<Self, ExecError> {
        if circuit.has_repeats() {
            return Err(ExecError::UnflattenedRepeat);
        }
        validate_template_circuit(circuit).map_err(ExecError::InvalidCircuit)?;
        let coord_to_index = circuit.build_coord_to_index();
        let qubit_count = coord_to_index.len();
        let layout = LayoutCtx(&coord_to_index);
        let body = circuit
            .body(circuit.entry_body())
            .expect("entry body always exists on a CoordCircuit");
        let prepared = prepare_ops(body.ops(), layout, &|id| id)?;
        Ok(Self {
            qubit_count,
            prepared,
        })
    }

    /// Number of distinct qubits (engine width needed).
    #[must_use]
    pub fn qubit_count(&self) -> usize {
        self.qubit_count
    }

    /// Run one shot on `sim`. Conditional corrections read earlier records
    /// from this shot.
    ///
    /// # Errors
    /// Propagates simulator errors such as rank overflow.
    pub fn run_shot(&self, sim: &mut Simulator) -> Result<ShotRecord, ExecError> {
        let mut record = ShotRecord::default();
        self.prepared
            .run(sim, &mut record, &mut BatchOutcome::default())?;
        Ok(record)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::PauliString;
    use bloq_ir::circuit::{GateType, Pauli, PauliBasis, PauliMap};
    use bloq_ir::lowering::NodeTemplateInstanceMergeError;
    use glam::IVec2;

    /// Push a raw op onto the entry body (for ops without a `CoordCircuit`
    /// helper).
    fn push_op(circuit: &mut CoordCircuit, op: Op) {
        let entry = circuit.entry_body();
        circuit
            .body_mut(entry)
            .expect("entry body")
            .ops_mut()
            .push(op);
    }

    fn invalid_executor(op: Op) -> ExecError {
        let mut circuit = CoordCircuit::new();
        push_op(&mut circuit, op);
        match CircuitExecutor::new(&circuit) {
            Err(error) => error,
            Ok(_) => panic!("malformed circuit was accepted"),
        }
    }

    #[test]
    fn rejects_malformed_operation_arities() {
        let q = IVec2::ZERO;
        assert!(matches!(
            invalid_executor(Op::Gate {
                gate: GateType::CX,
                qubits: vec![q],
            }),
            ExecError::InvalidCircuit(NodeTemplateInstanceMergeError::OddTwoQubitTargetCount {
                gate: GateType::CX,
                targets: 1,
            })
        ));
        assert!(matches!(
            invalid_executor(Op::Measure {
                basis: PauliBasis::Z,
                qubits: vec![q],
                measurements: vec![],
                flip_probability: 0.0,
            }),
            ExecError::InvalidCircuit(NodeTemplateInstanceMergeError::MeasureOutputCountMismatch {
                qubits: 1,
                measurements: 0,
            })
        ));
        assert!(matches!(
            invalid_executor(Op::MPP {
                products: vec![[(q, Pauli::Z)].into_iter().collect()],
                measurements: vec![],
            }),
            ExecError::InvalidCircuit(
                NodeTemplateInstanceMergeError::MppMeasurementCountMismatch {
                    products: 1,
                    measurements: 0,
                },
            )
        ));
        assert!(matches!(
            invalid_executor(Op::Gate {
                gate: GateType::CX,
                qubits: vec![q, q],
            }),
            ExecError::InvalidCircuit(
                NodeTemplateInstanceMergeError::RepeatedTwoQubitGateTarget {
                    gate: GateType::CX,
                    qubit,
                }
            ) if qubit == q
        ));
        assert!(matches!(
            invalid_executor(Op::Depolarize2 {
                probability: 0.1,
                qubits: vec![q, q],
            }),
            ExecError::InvalidCircuit(
                NodeTemplateInstanceMergeError::RepeatedDepolarize2Target(qubit)
            ) if qubit == q
        ));
    }

    #[test]
    fn missing_record_remap_is_typed() {
        let ops = [Op::Measure {
            basis: PauliBasis::Z,
            qubits: vec![IVec2::ZERO],
            measurements: vec![7],
            flip_probability: 0.0,
        }];

        assert!(matches!(
            validate_record_remap(&ops, &FxHashMap::default()),
            Err(ExecError::MissingRecordRemap(7))
        ));
    }

    /// A correction whose control has not been measured yet is an out-of-order
    /// stream, and preparation is where that is caught — once, rather than on
    /// every shot that reaches the correction. The reported id is the *global*
    /// one, after applying the circuit-local record remap.
    #[test]
    fn conditional_pauli_reading_ahead_is_rejected_at_preparation() {
        let q = IVec2::ZERO;
        let coord_to_index: FxHashMap<IVec2, u32> = [(q, 0)].into_iter().collect();
        let layout = LayoutCtx(&coord_to_index);
        let correction = Op::ConditionalPauli(vec![ConditionalCorrection {
            pauli: PauliBasis::X,
            control: 4,
            target: q,
        }]);
        let measure = Op::Measure {
            basis: PauliBasis::Z,
            qubits: vec![q],
            measurements: vec![4],
            flip_probability: 0.0,
        };

        assert!(matches!(
            prepare_ops(&[correction.clone(), measure.clone()], layout, &|id| id
                + 10),
            Err(ExecError::MissingRecord(14))
        ));
        // The same two ops in emit order translate cleanly.
        let prepared = prepare_ops(&[measure, correction], layout, &|id| id + 10)
            .expect("a correction after its control resolves");
        assert_eq!(prepared.record_ids(), [14]);
    }

    /// A measurement-controlled Pauli really fires mid-stream: `H`, `MZ`, then
    /// an `X` conditioned on that record puts the qubit back in `|0⟩`, so the
    /// second `MZ` reads `0` whichever way the first one landed.
    #[test]
    fn conditional_pauli_corrects_the_measured_qubit() {
        let data = IVec2::ZERO;
        let mut circuit = CoordCircuit::new();
        circuit.do_gate(GateType::H, [data]).expect("H is valid");
        let m0 = circuit.measure(PauliBasis::Z, [data])[0];
        push_op(
            &mut circuit,
            Op::ConditionalPauli(vec![ConditionalCorrection {
                pauli: PauliBasis::X,
                control: m0,
                target: data,
            }]),
        );
        let m1 = circuit.measure(PauliBasis::Z, [data])[0];

        let executor = CircuitExecutor::new(&circuit).expect("valid circuit");
        let mut corrected_something = false;
        for seed in 0..16 {
            let mut sim = Simulator::with_seed(executor.qubit_count(), seed);
            let record = executor.run_shot(&mut sim).expect("shot runs");
            assert_eq!(record.get(m1), Some(false), "the correction restores |0>");
            corrected_something |= record.get(m0) == Some(true);
        }
        assert!(
            corrected_something,
            "the uncorrected outcome should vary across seeds"
        );
    }

    #[test]
    fn compact_channels_replay_the_seeded_pauli_mixture() {
        use crate::backend::Pauli::{I, X, Y, Z};

        let q0 = IVec2::ZERO;
        let q1 = IVec2::X;
        let coord_to_index = [(q0, 0), (q1, 1)].into_iter().collect();
        let layout = LayoutCtx(&coord_to_index);
        let prepared = prepare_ops(
            &[
                Op::Depolarize1 {
                    probability: 0.3,
                    qubits: vec![q0],
                },
                Op::Depolarize2 {
                    probability: 0.15,
                    qubits: vec![q0, q1],
                },
                Op::PauliError {
                    probability: 0.4,
                    pauli: PauliBasis::Y,
                    qubits: vec![q1],
                },
                Op::Measure {
                    basis: PauliBasis::Z,
                    qubits: vec![q0],
                    measurements: vec![0],
                    flip_probability: 0.25,
                },
            ],
            layout,
            &|id| id,
        )
        .unwrap();

        let reference = [
            Instruction::RandomPauli {
                probabilities: vec![0.3 / 3.0; 3],
                alternatives: [X, Y, Z].map(|axis| PauliString::single(2, 0, axis)).into(),
                heralded: false,
            },
            Instruction::RandomPauli {
                probabilities: vec![0.15 / 15.0; 15],
                alternatives: [I, X, Y, Z]
                    .into_iter()
                    .flat_map(|a| {
                        [I, X, Y, Z].map(|b| PauliString::from_terms(2, [(0, a), (1, b)]))
                    })
                    .skip(1)
                    .collect(),
                heralded: false,
            },
            Instruction::RandomPauli {
                probabilities: vec![0.4],
                alternatives: vec![PauliString::single(2, 1, Y)],
                heralded: false,
            },
            Instruction::MeasureWithReadoutError {
                observable: PauliString::single(2, 0, Z),
                probability: 0.25,
            },
        ];
        for seed in 0..256 {
            let mut actual = Simulator::with_seed(2, seed);
            actual.h(1);
            let mut expected = actual.clone();
            let mut record = ShotRecord::default();
            let mut outcome = BatchOutcome::default();
            prepared
                .run(&mut actual, &mut record, &mut outcome)
                .unwrap();
            let expected_outcome = expected.apply_batch(&reference).unwrap();
            assert_eq!(record.get(0), Some(expected_outcome.records[0].outcome));
            assert_eq!(actual.peek_z(0).unwrap(), expected.peek_z(0).unwrap());
            assert_eq!(actual.peek_x(1).unwrap(), expected.peek_x(1).unwrap());
            assert_eq!(actual.rng_state(), expected.rng_state());
        }
    }

    #[test]
    fn pauli_error_changes_state_while_readout_error_only_changes_record() {
        let qubit = IVec2::ZERO;
        let mut circuit = CoordCircuit::new();
        push_op(
            &mut circuit,
            Op::PauliError {
                probability: 1.0,
                pauli: PauliBasis::X,
                qubits: vec![qubit],
            },
        );
        let measurement = circuit.measure(PauliBasis::Z, [qubit])[0];
        let entry = circuit.entry_body();
        let Op::Measure {
            flip_probability, ..
        } = circuit
            .body_mut(entry)
            .expect("entry body")
            .ops_mut()
            .last_mut()
            .expect("measurement")
        else {
            panic!("last op is the measurement just appended");
        };
        *flip_probability = 1.0;

        let executor = CircuitExecutor::new(&circuit).expect("valid noisy circuit");
        let mut simulator = Simulator::with_seed(executor.qubit_count(), 7);
        let record = executor.run_shot(&mut simulator).unwrap();
        assert_eq!(record.get(measurement), Some(false));
        assert_eq!(simulator.peek_z(0).unwrap(), -1.0);
    }

    /// `MPP` measures a genuine joint observable rather than its factors: on a
    /// Bell pair `X⊗X` is a stabilizer, so it reads `+1` and agrees with a
    /// repeat, even though each single-qubit `X` is random.
    #[test]
    fn mpp_reads_a_bell_stabilizer() {
        let (d0, d1) = (IVec2::ZERO, IVec2::new(1, 0));
        let mut circuit = CoordCircuit::new();
        circuit.do_gate(GateType::H, [d0]).expect("H is valid");
        circuit
            .do_gate(GateType::CX, [d0, d1])
            .expect("CX is valid");
        let xx = || PauliMap::from_iter([(d0, Pauli::X), (d1, Pauli::X)]);
        let first = circuit.measure_pauli_products([xx()]).expect("XX product")[0];
        let again = circuit.measure_pauli_products([xx()]).expect("XX product")[0];

        let executor = CircuitExecutor::new(&circuit).expect("valid circuit");
        let mut sim = Simulator::with_seed(executor.qubit_count(), 7);
        let record = executor.run_shot(&mut sim).expect("shot runs");
        assert_eq!(record.get(first), Some(false), "XX stabilizes a Bell pair");
        assert_eq!(record.get(again), record.get(first));
    }
}
