/// Failures of an interactive operation or instruction batch.
///
/// On failure the quantum state, register width and sampling stream are unchanged.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum SimError {
    /// A stochastic operation requires a finite probability in `0..=1`.
    #[error("probability {0} must be between 0 and 1")]
    InvalidProbability(f64),
    /// The number of alternatives differs from the weights or their mass exceeds one.
    #[error("invalid Pauli channel probability distribution")]
    InvalidProbabilityDistribution,
    /// A real rotation angle is required.
    #[error("Pauli rotation angle {0} must be finite")]
    InvalidRotationAngle(f64),
    /// The string contained a character other than I, X, Y, Z or underscore.
    #[error("invalid Pauli letter {0:?}")]
    InvalidPauli(char),
    /// Pruning would leave no state to normalize.
    #[error("prune epsilon {epsilon} removed every amplitude")]
    EmptyStateAfterPruning {
        /// Configured amplitude magnitude threshold.
        epsilon: f64,
    },
    /// A single tensor factor exceeded the amplitude budget.
    #[error("component rank {rank} exceeds cap {cap}")]
    RankOverflow {
        /// Required number of amplitudes.
        rank: usize,
        /// Configured per-component limit.
        cap: usize,
    },
    /// A joint operation would need more bits than a component key can hold.
    #[error("component needs {qubits} virtual qubits, maximum 64")]
    ComponentTooWide {
        /// Width required by the joint operation.
        qubits: usize,
    },
    /// The chosen branch had zero probability within numerical precision.
    #[error("cannot post-select outcome {outcome} with probability {probability:e}")]
    PostselectImpossible {
        /// Requested eigenvalue bit.
        outcome: bool,
        /// Weight of the rejected branch.
        probability: f64,
    },
    /// Operands of a controlled gate must be distinct.
    #[error("gate received repeated qubit index {0}")]
    RepeatedQubit(usize),
    /// Two controlled Pauli products anticommute.
    #[error("controlled-Pauli axes must commute")]
    NonCommutingControlledPaulis,
    /// Control and target must have a positive real coefficient.
    #[error("controlled-Pauli axes must be positive Hermitian Paulis")]
    InvalidControlledPauli,
    /// An observable or rotation axis has an imaginary coefficient.
    #[error("measurement and rotation axes must be Hermitian Paulis")]
    NonHermitianPauli,
    /// A conditional correction reads a record before it is produced.
    #[error("conditional Pauli reads missing batch record {index}")]
    MissingBatchRecord {
        /// Zero-based index in the current batch.
        index: usize,
    },
    /// A read-only query refers to a qubit outside the current register.
    #[error("observable qubit index {index} is outside a {num_qubits}-qubit register")]
    QubitIndexOutOfRange {
        /// Unsupported position.
        index: usize,
        /// Register width at the query.
        num_qubits: usize,
    },
}
