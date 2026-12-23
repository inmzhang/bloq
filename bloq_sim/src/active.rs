//! The virtual state is a tensor product. A component owns its local bit order
//! independently of both the tableau width and the positions of other factors.

mod reduce;

use std::sync::Arc;

use reduce::eigenstate;

use crate::amplitudes::{Amplitudes, Complex, DENSE_BITS, Limits, Local};
use crate::frame::Frame;
use crate::pauli::{Axis, bit, contains, ones};
use crate::{PauliString, SimError};

#[derive(Debug, Clone)]
struct Component {
    qubits: Vec<usize>,
    // Branches, retry snapshots and transactional batches share untouched
    // amplitudes. Only a write to this particular factor can detach it.
    state: Arc<Amplitudes>,
    rank: usize,
}

impl Component {
    fn single(p: usize, a: Complex, b: Complex) -> Self {
        Self {
            qubits: vec![p],
            state: Arc::new(Amplitudes::pair(a, b)),
            rank: 2,
        }
    }

    fn touches(&self, x: &[u64], z: &[u64]) -> bool {
        self.qubits
            .iter()
            .any(|&p| contains(x, p) || contains(z, p))
    }

    fn local(&self, x: &[u64], z: &[u64], phase: u8) -> Local {
        let mut op = Local {
            phase,
            ..Local::default()
        };
        for (i, &q) in self.qubits.iter().enumerate() {
            if contains(x, q) {
                op.x |= bit(i);
            }
            if contains(z, q) {
                op.z |= bit(i);
            }
        }
        op
    }

    fn axis(&self, preimage: &PauliString) -> Local {
        self.local(&preimage.x, &preimage.z, preimage.phase)
    }

    fn hermitian_part(&self, x: &[u64], z: &[u64], phase: &mut u8) -> Local {
        let mut local = self.local(x, z, 0);
        local.phase = (local.x & local.z).count_ones() as u8 & 3;
        *phase = phase.wrapping_sub(local.phase);
        local
    }

    fn join(&mut self, other: &Self, limits: Limits) -> Result<(), SimError> {
        let width = self.qubits.len() + other.qubits.len();
        if width > 64 {
            return Err(SimError::ComponentTooWide { qubits: width });
        }
        let rank = self.rank.saturating_mul(other.rank);
        limits.check(rank)?;
        self.state = Arc::new(
            self.state
                .tensor(self.qubits.len(), &other.state, width, rank),
        );
        self.qubits.extend_from_slice(&other.qubits);
        self.rank = rank;
        Ok(())
    }
}

enum Selection {
    Single(usize),
    Merged(Component),
}

#[derive(Clone, Debug)]
pub(crate) struct Active {
    mask: Vec<u64>,
    factors: Vec<Component>,
    count: usize,
    pub(crate) rank: usize,
}

impl Active {
    pub(crate) fn new(words: usize) -> Self {
        Self {
            mask: vec![0; words],
            factors: Vec::new(),
            count: 0,
            rank: 1,
        }
    }

    pub(crate) fn grow(&mut self, words: usize) {
        self.mask.resize(words, 0);
    }

    pub(crate) fn len(&self) -> usize {
        self.count
    }

    pub(crate) fn components(&self) -> usize {
        self.factors.len()
    }

    pub(crate) fn max_width(&self) -> usize {
        self.factors
            .iter()
            .map(|c| c.qubits.len())
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn effective_rank(&self) -> usize {
        self.factors.iter().fold(1, |n, c| n.saturating_mul(c.rank))
    }

    fn activate(&mut self, q: usize) {
        debug_assert!(!contains(&self.mask, q));
        self.mask[q / 64] |= bit(q);
        self.count += 1;
    }

    fn release(&mut self, q: usize) {
        debug_assert!(contains(&self.mask, q));
        self.mask[q / 64] &= !bit(q);
        self.count -= 1;
    }

    pub(crate) fn inactive_flip(&self, x: &[u64]) -> Option<usize> {
        x.iter()
            .zip(&self.mask)
            .enumerate()
            .find_map(|(i, (&x, &active))| {
                let fresh = x & !active;
                (fresh != 0).then(|| i * 64 + fresh.trailing_zeros() as usize)
            })
    }

    pub(crate) fn scalar(&self, x: &[u64], z: &[u64]) -> bool {
        x.iter()
            .zip(z)
            .zip(&self.mask)
            .all(|((&x, &z), &active)| x | (z & active) == 0)
    }

    /// Assign the implicit i per Y to its owning factor. Only a global
    /// real sign remains. No tensor product or state mutation is needed.
    pub(crate) fn expectation(&self, x: &[u64], z: &[u64], mut phase: u8) -> f64 {
        if self.inactive_flip(x).is_some() {
            return 0.;
        }
        let mut value = 1.;
        for factor in &self.factors {
            let local = factor.hermitian_part(x, z, &mut phase);
            if local.x | local.z == 0 {
                continue;
            }
            value *= factor.state.expectation(local);
            if value == 0. {
                return 0.;
            }
        }
        debug_assert_eq!(phase & 1, 0);
        if phase & 2 == 0 { value } else { -value }
    }

    /// For nearly certain outcomes, propagate the even and odd parity
    /// weights independently so neither is obtained by subtracting from one.
    pub(crate) fn probabilities(&self, preimage: &PauliString) -> [f64; 2] {
        let e = self.expectation(&preimage.x, &preimage.z, preimage.phase);
        if e.abs() < 1. - 1e-6 {
            return [1_f64.midpoint(e), 1_f64.midpoint(-e)];
        }
        let mut phase = preimage.phase;
        let [mut even, mut odd] = [1., 0.];
        for factor in &self.factors {
            let p = factor.hermitian_part(&preimage.x, &preimage.z, &mut phase);
            if p.x | p.z != 0 {
                let rare_bit = factor.state.expectation(p) >= 0.;
                let rare = factor.state.weight(p, rare_bit);
                let (a, b) = if rare_bit {
                    (1. - rare, rare)
                } else {
                    (rare, 1. - rare)
                };
                (even, odd) = (even * a + odd * b, even * b + odd * a);
            }
        }
        if phase & 2 == 0 {
            [even, odd]
        } else {
            [odd, even]
        }
    }

    /// Build a candidate only for a genuine merge. A single touched factor
    /// stays in place during the common infallible dense rotation.
    fn joined(
        &self,
        touches: impl Fn(&Component) -> bool,
        limits: Limits,
    ) -> Result<Selection, SimError> {
        if let [only] = self.factors.as_slice() {
            debug_assert!(touches(only));
            return Ok(Selection::Single(0));
        }
        let mut iter = self.factors.iter().enumerate().filter(|(_, c)| touches(c));
        let (first, a) = iter.next().expect("nonempty selection");
        let Some((_, b)) = iter.next() else {
            return Ok(Selection::Single(first));
        };
        let mut candidate = a.clone();
        candidate.join(b, limits)?;
        for (_, c) in iter {
            candidate.join(c, limits)?;
        }
        Ok(Selection::Merged(candidate))
    }

    fn selected<'a>(&'a mut self, selection: &'a mut Selection) -> &'a mut Component {
        match selection {
            Selection::Single(i) => &mut self.factors[*i],
            Selection::Merged(c) => c,
        }
    }

    fn take(&mut self, selection: Selection, touches: impl Fn(&Component) -> bool) -> Component {
        match selection {
            Selection::Single(i) => self.factors.swap_remove(i),
            Selection::Merged(c) => {
                self.factors.retain(|factor| !touches(factor));
                c
            }
        }
    }

    pub(crate) fn rotate(
        &mut self,
        frame: &mut Frame,
        physical: Axis<'_>,
        preimage: &mut PauliString,
        (c, s): (f64, f64),
        limits: Limits,
    ) -> Result<(), SimError> {
        if let Some(p) = self.inactive_flip(&preimage.x) {
            // Write Q = ± (X or Y)_p ⊗ P. The controlled P fixes the
            // original zero slice, so all older factors survive unchanged.
            let p = frame.light_pivot(&preimage.x, &self.mask, p);
            let y = preimage.zbit(p);
            preimage.set(p, crate::Pauli::I);
            let controlled = !self.scalar(&preimage.x, &preimage.z);
            let sign = if controlled {
                preimage.coefficient()
            } else {
                preimage.phase
            };
            preimage.phase ^= sign;
            let mut a = Complex::ONE * c;
            let mut b = Complex::ONE.phase(3 + u8::from(y) + sign) * s;
            let eps2 = limits.epsilon * limits.epsilon;
            if a.norm_sq() <= eps2 {
                a = Complex::ZERO;
            }
            if b.norm_sq() <= eps2 {
                b = Complex::ZERO;
            }
            if b.is_zero() {
                return limits.check(usize::from(!a.is_zero()));
            }
            let state = eigenstate(a, b);
            limits.check(if state.is_some() { 1 } else { 2 })?;
            if controlled {
                frame.controlled_from(physical, p, y, preimage);
            }
            if let Some((basis, negative)) = state {
                frame.absorb(p, basis, negative);
            } else {
                self.activate(p);
                self.factors.push(Component::single(p, a, b));
                self.rank = self.rank.max(2);
            }
            return Ok(());
        }
        // The caller already handled a scalar before computing sin and cos.
        debug_assert!(!self.scalar(&preimage.x, &preimage.z));
        let touches = |f: &Component| f.touches(&preimage.x, &preimage.z);
        let mut selection = self.joined(touches, limits)?;
        let factor = self.selected(&mut selection);
        let op = factor.axis(preimage);
        factor.rank = Arc::make_mut(&mut factor.state).rotate(op, c, s, limits)?;
        let factor = self.take(selection, touches);
        self.reduce(frame, factor, preimage);
        Ok(())
    }

    pub(crate) fn project(
        &mut self,
        frame: &mut Frame,
        physical: Axis<'_>,
        preimage: &mut PauliString,
        outcome: bool,
        limits: Limits,
    ) -> Result<(), SimError> {
        let touches = |f: &Component| f.touches(&preimage.x, &preimage.z);
        let mut selection = self.joined(touches, limits)?;
        let factor = self.selected(&mut selection);
        let op = factor.axis(preimage);
        let j = if op.x != 0 { op.x } else { op.z }.trailing_zeros() as usize;
        let pivot = factor.qubits[j];
        let k = factor.qubits.len();
        // A single-site projection has no residual state to materialize.
        let projected = if k == 1 && limits.safe(1) {
            None
        } else {
            Some(
                factor
                    .state
                    .project(k, op, j, outcome, factor.rank, limits)?,
            )
        };
        let mut factor = self.take(selection, touches);
        if op.x != 0 {
            frame.project_x(physical, preimage, pivot, outcome);
        } else {
            preimage.z[pivot / 64] ^= bit(pivot);
            frame.fan_in(pivot, &preimage.z, outcome ^ (op.phase & 2 != 0));
        }
        self.release(pivot);
        factor.qubits.remove(j);
        if let Some((state, rank)) = projected {
            factor.state = Arc::new(state);
            factor.rank = rank;
        }
        self.reduce(frame, factor, preimage);
        Ok(())
    }

    /// A native dense CCZ is a single reflection. Decline oversized joins
    /// before mutating anything so the caller can use factored rotations.
    pub(crate) fn ccz(
        &mut self,
        frame: &mut Frame,
        axes: &mut [PauliString; 3],
        limits: Limits,
    ) -> Result<bool, SimError> {
        let touches = |f: &Component| axes.iter().any(|axis| f.touches(&axis.x, &axis.z));
        let mut width: usize = self
            .factors
            .iter()
            .filter(|f| touches(f))
            .map(|f| f.qubits.len())
            .sum();
        let mut fresh = [0; 3];
        let mut count = 0;
        for (i, &mask) in self.mask.iter().enumerate() {
            for b in ones((axes[0].x[i] | axes[1].x[i] | axes[2].x[i]) & !mask) {
                if count == 3 {
                    return Ok(false);
                }
                fresh[count] = 64 * i + b;
                count += 1;
            }
        }
        let untouched = width == 0;
        width += count;
        if width > DENSE_BITS {
            return Ok(false);
        }
        let mut selection = if untouched {
            Selection::Merged(Component {
                qubits: fresh[..count].to_vec(),
                state: Arc::new(Amplitudes::unit(width)),
                rank: 1,
            })
        } else {
            self.joined(touches, limits)?
        };
        if !untouched && count != 0 {
            let mut candidate = match selection {
                Selection::Single(i) => self.factors[i].clone(),
                Selection::Merged(c) => c,
            };
            candidate.qubits.extend_from_slice(&fresh[..count]);
            candidate.state = Arc::new(candidate.state.with_zeros(width, candidate.rank));
            selection = Selection::Merged(candidate);
        }
        let factor = self.selected(&mut selection);
        let ops = std::array::from_fn(|i| factor.axis(&axes[i]));
        factor.rank = Arc::make_mut(&mut factor.state).ccz(ops, limits)?;
        let factor = self.take(selection, touches);
        for &p in &fresh[..count] {
            self.activate(p);
        }
        if untouched && count == 3 && factor.rank == 8 {
            // Three independent flips on |000> give a Clifford image of
            // CCZ|+++>, with no Pauli stabilizer or separable site.
            self.rank = self.rank.max(8);
            self.factors.push(factor);
        } else {
            self.reduce(frame, factor, &mut axes[0]);
        }
        Ok(true)
    }
}
