use crate::pauli::Axis;
use crate::{PauliBasis, PauliString, SimError, TableauSimulator};

pub(crate) const TOLERANCE: f64 = 1e-12;

/// One projective measurement or recorded classical bit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeasureResult {
    /// Eigenvalue bit. False denotes +1 and true denotes −1.
    pub outcome: bool,
    /// Probability of the returned bit before observing it, including readout noise.
    pub probability: f64,
    /// Whether the bit was fixed up to numerical precision.
    pub deterministic: bool,
}

impl MeasureResult {
    pub(crate) fn new(outcome: bool, probability: f64) -> Self {
        Self {
            outcome,
            probability,
            deterministic: probability >= 1. - TOLERANCE,
        }
    }
}

impl TableauSimulator {
    /// Sample Z, projecting the quantum state and advancing the random stream.
    ///
    /// # Errors
    /// A joint projection may exceed the component budget or discard all amplitudes.
    pub fn measure(&mut self, q: usize) -> Result<MeasureResult, SimError> {
        self.measure_basis(PauliBasis::Z, q)
    }

    /// Sample a single-qubit Pauli basis.
    ///
    /// # Errors
    /// Propagates the projection errors of [`Self::measure`].
    pub fn measure_basis(
        &mut self,
        basis: PauliBasis,
        qubit: usize,
    ) -> Result<MeasureResult, SimError> {
        self.read(Axis::Basis(basis, qubit), None)
    }

    /// Sample a signed Hermitian Pauli product.
    ///
    /// # Errors
    /// Rejects imaginary coefficients and propagates projection errors.
    pub fn measure_observable(
        &mut self,
        observable: &PauliString,
    ) -> Result<MeasureResult, SimError> {
        observable.validate()?;
        self.read(Axis::Product(observable), None)
    }

    /// Project onto a chosen outcome without consuming a random draw.
    ///
    /// # Errors
    /// Returns [`SimError::PostselectImpossible`] for an unreachable outcome.
    /// Also rejects imaginary coefficients and propagates projection errors.
    pub fn postselect_observable(
        &mut self,
        observable: &PauliString,
        desired_value: bool,
    ) -> Result<MeasureResult, SimError> {
        observable.validate()?;
        self.read(Axis::Product(observable), Some(desired_value))
    }

    fn read(&mut self, axis: Axis<'_>, forced: Option<bool>) -> Result<MeasureResult, SimError> {
        self.with_width(self.width_for(axis), |sim| {
            let preimage = &mut sim.scratch[0];
            sim.frame.decompose(axis, preimage);
            // A fresh flip gives two orthogonal, equally weighted branches.
            // For a scalar, the raw i exponent alone determines the result.
            // Both paths are integer-only, even in the presence of live magic.
            if let Some(pivot) = sim.active.inactive_flip(&preimage.x) {
                let outcome = forced.unwrap_or_else(|| sim.rng.next_u64() >> 63 != 0);
                sim.frame.project_x(axis, preimage, pivot, outcome);
                return Ok(MeasureResult::new(outcome, 0.5));
            }
            if sim.active.len() == 0 || sim.active.scalar(&preimage.x, &preimage.z) {
                let outcome = preimage.phase & 2 != 0;
                match forced {
                    Some(bit) if bit != outcome => {
                        return Err(SimError::PostselectImpossible {
                            outcome: bit,
                            probability: 0.,
                        });
                    }
                    None => {
                        sim.rng.next_u64();
                    }
                    _ => {}
                }
                return Ok(MeasureResult::new(outcome, 1.));
            }

            let weights = sim.active.probabilities(preimage);
            let mut rng = sim.rng;
            let outcome = forced.unwrap_or_else(|| rng.sample(weights));
            let probability = weights[usize::from(outcome)];
            if probability == 0. {
                debug_assert!(forced.is_some());
                return Err(SimError::PostselectImpossible {
                    outcome,
                    probability,
                });
            }
            sim.active
                .project(&mut sim.frame, axis, preimage, outcome, sim.limits)?;
            sim.rng = rng;
            Ok(MeasureResult::new(outcome, probability))
        })
    }

    /// Exact expectation of a signed Pauli without modifying the state, merging
    /// components, sampling, or expanding the physical register.
    ///
    /// # Errors
    /// Rejects non-Hermitian operators and support outside the register.
    pub fn peek_observable_expectation(&self, observable: &PauliString) -> Result<f64, SimError> {
        observable.validate()?;
        self.peek(Axis::Product(observable))
    }

    fn peek(&self, axis: Axis<'_>) -> Result<f64, SimError> {
        if let Some(index) = axis.out_of_range(self.num_qubits()) {
            return Err(SimError::QubitIndexOutOfRange {
                index,
                num_qubits: self.num_qubits(),
            });
        }
        if self.active_qubits() == 0 {
            return Ok(self.frame.stabilizer_expectation(axis));
        }
        let w = self.frame.words;
        let mut stack = [0u64; 32];
        let mut heap;
        let buffer = if 2 * w <= stack.len() {
            &mut stack[..2 * w]
        } else {
            heap = vec![0; 2 * w];
            &mut heap[..]
        };
        let (x, z) = buffer.split_at_mut(w);
        let phase = self.frame.preimage(axis, x, z);
        Ok(self.active.expectation(x, z, phase).clamp(-1., 1.))
    }

    /// Reset to the computational zero state.
    ///
    /// # Errors
    /// Propagates the projection errors of [`Self::measure`].
    pub fn reset(&mut self, q: usize) -> Result<(), SimError> {
        self.reset_z(q)
    }

    /// Measure a basis and correct the negative eigenstate to the positive one.
    ///
    /// # Errors
    /// Propagates the projection errors of [`Self::measure`].
    pub fn reset_basis(&mut self, basis: PauliBasis, q: usize) -> Result<(), SimError> {
        if self.measure_basis(basis, q)?.outcome {
            let correction = if basis == PauliBasis::Z {
                PauliBasis::X
            } else {
                PauliBasis::Z
            };
            self.frame.pauli(Axis::Basis(correction, q));
        }
        Ok(())
    }
}

macro_rules! basis_methods {
    ($($basis:ident,$apply:ident,$peek:ident,$select:ident,$reset:ident;)*)=>{
        impl TableauSimulator {
            $(
                #[doc=concat!("Apply Pauli ",stringify!($basis),".")]
                pub fn $apply(&mut self,q:usize){self.pauli_basis(PauliBasis::$basis,q)}

                #[doc=concat!("Read the ",stringify!($basis)," expectation without projection.")]
                ///
                /// # Errors
                /// Returns [`SimError::QubitIndexOutOfRange`] outside the register.
                pub fn $peek(&self,q:usize)->Result<f64,SimError>{
                    self.peek(Axis::Basis(PauliBasis::$basis,q))
                }

                #[doc=concat!("Force the specified ",stringify!($basis)," eigenvalue bit.")]
                ///
                /// # Errors
                /// Rejects unreachable outcomes and propagates projection errors.
                pub fn $select(&mut self,q:usize,desired_value:bool)->Result<MeasureResult,SimError>{
                    self.read(Axis::Basis(PauliBasis::$basis,q),Some(desired_value))
                }

                #[doc=concat!("Reset to the positive ",stringify!($basis)," eigenstate.")]
                ///
                /// # Errors
                /// Propagates the projection errors of [`Self::measure`].
                pub fn $reset(&mut self,q:usize)->Result<(),SimError>{self.reset_basis(PauliBasis::$basis,q)}
            )*
        }
    }
}

basis_methods! {
    X,x,peek_x,postselect_x,reset_x;
    Y,y,peek_y,postselect_y,reset_y;
    Z,z,peek_z,postselect_z,reset_z;
}
