#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod active;
mod amplitudes;
mod batch;
mod error;
mod frame;
mod gate;
mod measurement;
mod pauli;
mod rng;

pub use batch::{BatchOutcome, Instruction};
pub use error::SimError;
pub use gate::Gate1Q;
pub use measurement::MeasureResult;
pub use pauli::{Pauli, PauliBasis, PauliString};
pub use rng::SimRng;

use std::f64::consts::{FRAC_PI_4, FRAC_PI_8};
use std::hash::{BuildHasher, Hasher, RandomState};

use active::Active;
use amplitudes::Limits;
use frame::{Frame, by_width};
use pauli::Axis;

/// An interactive pure-state simulator with an inverse Clifford tableau.
///
/// A mutable operation grows the register as needed with fresh zero qubits.
/// Read-only expectations never grow it. Cloning captures the quantum state,
/// sampling stream and resource limits, so branches can evolve independently.
///
/// The frame maps a tensor product of active states and inactive zeros to
/// physical qubits. Consequently [`Self::active_qubits`] counts virtual
/// coordinates, even when a physical Clifford entangles the entire register.
#[derive(Debug)]
pub struct TableauSimulator {
    frame: Frame,
    active: Active,
    rng: SimRng,
    limits: Limits,
    // Shared by all mutable operations. Three rows suffice for a CCZ.
    scratch: [PauliString; 3],
}

impl Clone for TableauSimulator {
    fn clone(&self) -> Self {
        self.branch(self.frame.clone())
    }
}

impl TableauSimulator {
    fn branch(&self, frame: Frame) -> Self {
        let mut active = self.active.clone();
        active.grow(frame.words);
        Self {
            frame,
            active,
            rng: self.rng,
            limits: self.limits,
            // Decomposition sizes each temporary row on first use.
            scratch: Default::default(),
        }
    }

    /// Allocate an all-zero register with a seed from the standard library.
    /// Use [`Self::with_seed`] for reproducible shots.
    #[must_use]
    pub fn new(num_qubits: usize) -> Self {
        Self::with_seed(num_qubits, RandomState::new().build_hasher().finish())
    }

    /// Allocate an all-zero register with a reproducible sampling stream.
    #[must_use]
    pub fn with_seed(num_qubits: usize, seed: u64) -> Self {
        let frame = Frame::new(num_qubits);
        Self {
            active: Active::new(frame.words),
            frame,
            rng: SimRng::new(seed),
            limits: Limits::default(),
            scratch: std::array::from_fn(|_| PauliString::new(num_qubits)),
        }
    }

    /// Physical register width.
    #[must_use]
    pub fn num_qubits(&self) -> usize {
        self.frame.num_qubits()
    }

    /// Number of live virtual qubits across independent tensor factors.
    #[must_use]
    pub fn active_qubits(&self) -> usize {
        self.active.len()
    }

    /// Number of independently stored active factors.
    #[must_use]
    pub fn component_count(&self) -> usize {
        self.active.components()
    }

    /// Width of the largest active factor, or zero on a Clifford state.
    #[must_use]
    pub fn max_component_qubits(&self) -> usize {
        self.active.max_width()
    }

    /// Largest number of nonzero amplitudes in one factor, at least one.
    /// This is a memory diagnostic rather than a minimal stabilizer rank.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.active.rank
    }

    /// Nonzero amplitudes in the expanded product, saturating at `usize::MAX`.
    #[must_use]
    pub fn effective_rank(&self) -> usize {
        self.active.effective_rank()
    }

    /// Set the maximum number of nonzero amplitudes per component, including
    /// intermediate tensor products. The default is 2²⁰. Existing components
    /// are checked on their next amplitude-changing operation.
    pub fn set_rank_cap(&mut self, cap: usize) {
        self.limits.cap = cap;
    }

    /// Discard amplitudes of magnitude at most `epsilon` during amplitude
    /// updates. The default of 10⁻¹² removes floating-point cancellation noise.
    ///
    /// # Panics
    /// Panics if the threshold is negative or non-finite.
    pub fn set_prune_epsilon(&mut self, epsilon: f64) {
        assert!(epsilon.is_finite() && epsilon >= 0.);
        self.limits.epsilon = epsilon;
    }

    /// Snapshot the eight-byte sampling stream without cloning the state.
    #[must_use]
    pub const fn rng_state(&self) -> SimRng {
        self.rng
    }

    /// Resume a saved sampling stream.
    pub const fn set_rng_state(&mut self, rng: SimRng) {
        self.rng = rng;
    }

    /// Restart sampling at `seed` while preserving the quantum state.
    pub const fn reseed_rng(&mut self, seed: u64) {
        self.rng = SimRng::new(seed);
    }

    #[inline]
    fn width_for(&self, axis: Axis<'_>) -> usize {
        let n = self.num_qubits();
        axis.out_of_range(n).map_or(n, |q| q + 1)
    }

    #[inline]
    fn grow(&mut self, n: usize) {
        if n <= self.num_qubits() {
            return;
        }
        self.extend_register(n);
    }

    #[cold]
    fn extend_register(&mut self, n: usize) {
        self.frame = self.frame.grown(n);
        self.active.grow(self.frame.words);
    }

    /// A failure after a resize must also restore the old register width.
    fn with_width<T>(
        &mut self,
        n: usize,
        op: impl FnOnce(&mut Self) -> Result<T, SimError>,
    ) -> Result<T, SimError> {
        if n <= self.num_qubits() {
            return op(self);
        }
        let mut trial = self.branch(self.frame.grown(n));
        let value = op(&mut trial)?;
        *self = trial;
        Ok(value)
    }

    // Inline through the width dispatch so named gates can specialize
    // the frame update for their fixed Clifford or control and target axes.
    /// Apply a named one-qubit Clifford.
    #[inline(always)]
    pub fn gate1(&mut self, gate: Gate1Q, qubit: usize) {
        self.grow(qubit + 1);
        by_width!(self.frame.words, W, self.frame.gate1::<W>(gate, qubit));
    }

    /// Apply the target Pauli on the negative eigenspace of the control.
    ///
    /// # Errors
    /// Returns [`SimError::RepeatedQubit`] if both operands name the same site.
    #[inline(always)]
    pub fn gate2(
        &mut self,
        control: PauliBasis,
        target: PauliBasis,
        control_qubit: usize,
        target_qubit: usize,
    ) -> Result<(), SimError> {
        distinct(control_qubit, target_qubit)?;
        self.grow(control_qubit.max(target_qubit) + 1);
        by_width!(
            self.frame.words,
            W,
            self.frame
                .gate2::<W>(control, target, control_qubit, target_qubit)
        );
        Ok(())
    }

    /// Exchange two qubits. Equal operands leave the state unchanged.
    pub fn swap(&mut self, a: usize, b: usize) {
        self.grow(a.max(b) + 1);
        self.frame.swap(a, b);
    }

    /// Exchange the single-excitation states with a factor of `i`.
    ///
    /// # Errors
    /// Returns [`SimError::RepeatedQubit`] for equal operands.
    pub fn iswap(&mut self, a: usize, b: usize) -> Result<(), SimError> {
        self.cz(a, b)?;
        self.s(a);
        self.s(b);
        self.swap(a, b);
        Ok(())
    }

    /// Exchange the single-excitation states with a factor of `−i`.
    ///
    /// # Errors
    /// Returns [`SimError::RepeatedQubit`] for equal operands.
    pub fn iswap_dag(&mut self, a: usize, b: usize) -> Result<(), SimError> {
        self.cz(a, b)?;
        self.s_dag(a);
        self.s_dag(b);
        self.swap(a, b);
        Ok(())
    }

    /// Apply a Pauli product, ignoring its global phase.
    pub fn pauli(&mut self, p: &PauliString) {
        let axis = Axis::Product(p);
        self.grow(self.width_for(axis));
        self.frame.pauli(axis);
    }

    fn pauli_basis(&mut self, basis: PauliBasis, qubit: usize) {
        self.grow(qubit + 1);
        self.frame.pauli(Axis::Basis(basis, qubit));
    }

    /// Apply `target` conditioned on the negative eigenspace of `control`.
    /// The two positive Pauli products may have overlapping support.
    ///
    /// # Errors
    /// Rejects noncommuting axes and coefficients other than +1.
    pub fn controlled_pauli(
        &mut self,
        control: &PauliString,
        target: &PauliString,
    ) -> Result<(), SimError> {
        if !control.commutes_with(target) {
            return Err(SimError::NonCommutingControlledPaulis);
        }
        if control.coefficient() != 0 || target.coefficient() != 0 {
            return Err(SimError::InvalidControlledPauli);
        }
        let (a, b) = (Axis::Product(control), Axis::Product(target));
        self.grow(self.width_for(a).max(self.width_for(b)));
        self.frame.decompose(a, &mut self.scratch[0]);
        self.frame.decompose(b, &mut self.scratch[1]);
        self.frame
            .controlled(control, target, &self.scratch[0], &self.scratch[1]);
        Ok(())
    }

    /// Apply a T gate (π/8 kernel rotation about Z).
    ///
    /// # Errors
    /// Returns a component size, rank or pruning error if the state cannot fit.
    pub fn t(&mut self, q: usize) -> Result<(), SimError> {
        self.t_basis(PauliBasis::Z, q, false)
    }

    /// Apply the inverse T gate.
    ///
    /// # Errors
    /// Returns the same resource errors as [`Self::t`].
    pub fn t_dag(&mut self, q: usize) -> Result<(), SimError> {
        self.t_basis(PauliBasis::Z, q, true)
    }

    /// Apply T or its adjoint about a single-site axis.
    ///
    /// # Errors
    /// Returns the same resource errors as [`Self::t`].
    pub fn t_basis(
        &mut self,
        basis: PauliBasis,
        qubit: usize,
        adjoint: bool,
    ) -> Result<(), SimError> {
        self.rotate(
            Axis::Basis(basis, qubit),
            if adjoint { -FRAC_PI_8 } else { FRAC_PI_8 },
        )
    }

    /// Apply T or its adjoint about a signed Pauli product.
    ///
    /// # Errors
    /// Rejects imaginary coefficients and propagates component resource errors.
    pub fn t_pauli(&mut self, axis: &PauliString, adjoint: bool) -> Result<(), SimError> {
        self.pauli_rotation(axis, if adjoint { -FRAC_PI_8 } else { FRAC_PI_8 })
    }

    /// Apply `exp(−i · kernel_angle · axis)`. The Bloch sphere rotation
    /// angle is twice the kernel angle, in radians.
    ///
    /// # Errors
    /// Rejects non-finite angles and imaginary coefficients. A joint rotation
    /// can also exceed the component budget or prune the whole state.
    pub fn pauli_rotation(
        &mut self,
        axis: &PauliString,
        kernel_angle: f64,
    ) -> Result<(), SimError> {
        if !kernel_angle.is_finite() {
            return Err(SimError::InvalidRotationAngle(kernel_angle));
        }
        axis.validate()?;
        self.rotate(Axis::Product(axis), kernel_angle)
    }

    fn rotate(&mut self, axis: Axis<'_>, angle: f64) -> Result<(), SimError> {
        self.with_width(self.width_for(axis), |sim| {
            let preimage = &mut sim.scratch[0];
            sim.frame.decompose(axis, preimage);
            if sim.active.scalar(&preimage.x, &preimage.z) {
                return Ok(());
            }
            let (s, c) = if angle.abs() == FRAC_PI_8 {
                let (sin, cos) = FRAC_PI_8.sin_cos();
                (sin.copysign(angle), cos)
            } else {
                let turns = angle / FRAC_PI_4;
                if turns.abs() <= 16. && turns == turns.trunc() {
                    sim.frame.quarter_turn(axis, preimage, turns as i32 as u8);
                    return Ok(());
                }
                angle.sin_cos()
            };
            sim.active
                .rotate(&mut sim.frame, axis, preimage, (c, s), sim.limits)
        })
    }

    /// Negate the `|111⟩` sector of three qubits.
    ///
    /// # Errors
    /// Rejects repeated operands and propagates component resource errors.
    pub fn ccz(&mut self, a: usize, b: usize, c: usize) -> Result<(), SimError> {
        distinct(a, b)?;
        distinct(a, c)?;
        distinct(b, c)?;
        self.with_width(a.max(b).max(c) + 1, |sim| {
            let sites = [a, b, c];
            for (i, &site) in sites.iter().enumerate() {
                let preimage = &mut sim.scratch[i];
                sim.frame
                    .decompose(Axis::Basis(PauliBasis::Z, site), preimage);
                if sim.active.scalar(&preimage.x, &preimage.z) {
                    if preimage.phase & 2 != 0 {
                        sim.cz(sites[(i + 1) % 3], sites[(i + 2) % 3])?;
                    }
                    return Ok(());
                }
            }
            if sim
                .active
                .ccz(&mut sim.frame, &mut sim.scratch, sim.limits)?
            {
                return Ok(());
            }
            // The seven parity rotations can take advantage of fresh
            // coordinates even when the direct reflection is too wide.
            // Commit the sequence only after every rotation has succeeded.
            let mut trial = sim.clone();
            let mut axis = PauliString::new(sim.num_qubits());
            for mask in 1u8..8 {
                for (i, &site) in sites.iter().enumerate() {
                    axis.set_zbit(site, mask & (1 << i) != 0);
                }
                trial.t_pauli(&axis, mask.count_ones() == 2)?;
            }
            *sim = trial;
            Ok(())
        })
    }
}

fn distinct(a: usize, b: usize) -> Result<(), SimError> {
    if a == b {
        Err(SimError::RepeatedQubit(a))
    } else {
        Ok(())
    }
}

macro_rules! named_gates {
    ($($name:ident => $gate:ident),*; $($two:ident => $c:ident $t:ident),*)=>{
        impl TableauSimulator {
            $(
                #[doc=concat!("Apply [`Gate1Q::",stringify!($gate),"`].")]
                pub fn $name(&mut self,q:usize){self.gate1(Gate1Q::$gate,q);}
            )*
            $(
                #[doc=concat!("Apply a ",stringify!($c),"-controlled ",stringify!($t)," gate.")]
                ///
                /// # Errors
                /// Returns [`SimError::RepeatedQubit`] for equal operands.
                pub fn $two(&mut self,control:usize,target:usize)->Result<(),SimError>{
                    self.gate2(PauliBasis::$c,PauliBasis::$t,control,target)
                }
            )*
        }
    }
}

named_gates! {
    h=>H, s=>S, s_dag=>SDag,
    sqrt_x=>SqrtX, sqrt_x_dag=>SqrtXDag, sqrt_y=>SqrtY, sqrt_y_dag=>SqrtYDag,
    h_xy=>Hxy, h_yz=>Hyz, c_xyz=>Cxyz, c_zyx=>Czyx;
    cx=>Z X, cnot=>Z X, cy=>Z Y, cz=>Z Z, xcx=>X X, xcy=>X Y,
    xcz=>X Z, ycx=>Y X, ycy=>Y Y, ycz=>Y Z, zcx=>Z X, zcy=>Z Y, zcz=>Z Z
}
