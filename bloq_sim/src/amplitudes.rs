//! Component-local arithmetic. Keys never carry physical tableau padding.

mod dense;
use dense::Dense;

use crate::SimError;
use crate::pauli::bit;

/// Bound contiguous working sets. Beyond this point, keep only nonzero keys.
pub(super) const DENSE_BITS: usize = 16;

/// Roundoff in a normalized vector, squared. Testing eigenspaces and
/// separability at the pruning threshold would discard weak *relative*
/// phases even when all individual amplitudes are large.
pub(super) const ROUND_OFF_SQUARED: f64 = (32. * f64::EPSILON) * (32. * f64::EPSILON);

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub(super) const ZERO: Self = Self { re: 0., im: 0. };
    pub(super) const ONE: Self = Self { re: 1., im: 0. };

    /// A tensor product can be nonzero even when its squared magnitude
    /// underflows. Pair enumeration must use the exact support.
    #[inline]
    pub(super) fn is_zero(self) -> bool {
        self.re == 0. && self.im == 0.
    }

    #[inline]
    pub(super) fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub(super) fn phase(self, p: u8) -> Self {
        match p & 3 {
            0 => self,
            1 => Self {
                re: -self.im,
                im: self.re,
            },
            2 => Self {
                re: -self.re,
                im: -self.im,
            },
            _ => Self {
                re: self.im,
                im: -self.re,
            },
        }
    }
}

impl std::ops::Mul for Complex {
    type Output = Self;
    #[inline]
    fn mul(self, b: Self) -> Self {
        Self {
            re: self.re * b.re - self.im * b.im,
            im: self.im * b.re + self.re * b.im,
        }
    }
}

impl std::ops::Mul<f64> for Complex {
    type Output = Self;
    #[inline]
    fn mul(self, b: f64) -> Self {
        Self {
            re: self.re * b,
            im: self.im * b,
        }
    }
}

impl std::ops::Add for Complex {
    type Output = Self;
    #[inline]
    fn add(self, b: Self) -> Self {
        Self {
            re: self.re + b.re,
            im: self.im + b.im,
        }
    }
}

impl std::ops::Sub for Complex {
    type Output = Self;
    #[inline]
    fn sub(self, b: Self) -> Self {
        Self {
            re: self.re - b.re,
            im: self.im - b.im,
        }
    }
}

/// A Pauli in the local qubit ordering of one component.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Local {
    pub x: u64,
    pub z: u64,
    pub phase: u8,
}

impl Local {
    #[inline]
    pub(super) fn at(self, key: u64) -> u8 {
        self.phase ^ (2 * ((self.z & key).count_ones() as u8 & 1))
    }

    /// Product in XZ order. A sign enters when the second X crosses the first Z.
    pub(super) fn times(self, other: Self) -> Self {
        Self {
            x: self.x ^ other.x,
            z: self.z ^ other.z,
            phase: (self.at(other.x) + other.phase) & 3,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Limits {
    pub cap: usize,
    pub epsilon: f64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            cap: 1 << 20,
            epsilon: 1e-12,
        }
    }
}

impl Limits {
    pub(super) fn check(self, rank: usize) -> Result<(), SimError> {
        if rank == 0 {
            return Err(SimError::EmptyStateAfterPruning {
                epsilon: self.epsilon,
            });
        }
        if rank > self.cap {
            return Err(SimError::RankOverflow {
                rank,
                cap: self.cap,
            });
        }
        Ok(())
    }

    /// A unit vector of length n must have an entry of magnitude ≥ 1/√n.
    pub(super) fn safe(self, n: usize) -> bool {
        n <= self.cap && self.epsilon * self.epsilon * (n as f64) < 0.5
    }
}

/// Sorted sparse support gives deterministic accumulation and compact clones.
/// It can represent every bit of a 64-qubit key, including on 32-bit targets.
#[derive(Clone, Debug)]
pub(super) enum Amplitudes {
    Dense(Dense),
    Sparse(Vec<(u64, Complex)>),
}

#[inline]
pub(super) fn remove_bit(key: u64, p: usize) -> u64 {
    let low = bit(p) - 1;
    (key & low) | ((key >> 1) & !low)
}

impl Amplitudes {
    pub(super) fn zeroed(k: usize, capacity: usize) -> Self {
        if k <= DENSE_BITS {
            Self::Dense(Dense::new(1 << k))
        } else {
            Self::Sparse(Vec::with_capacity(capacity))
        }
    }

    pub(super) fn unit(k: usize) -> Self {
        let mut unit = Self::zeroed(k, 1);
        unit.put(0, Complex::ONE);
        unit
    }

    pub(super) fn with_zeros(&self, k: usize, rank: usize) -> Self {
        let mut next = Self::zeroed(k, rank);
        for (key, value) in self.entries() {
            next.put(key, value);
        }
        next
    }

    pub(super) fn pair(a: Complex, b: Complex) -> Self {
        Self::Dense(Dense::Pair([a.re, b.re], [a.im, b.im]))
    }

    #[inline]
    pub(super) fn get(&self, key: u64) -> Complex {
        match self {
            Self::Dense(d) => d.get(key as usize),
            Self::Sparse(entries) => {
                // Full support has key == index even above the dense cutoff.
                // Check the key as well for holes and for 32-bit index truncation.
                if let Some(&(stored, value)) = entries.get(key as usize)
                    && stored == key
                {
                    return value;
                }
                entries
                    .binary_search_by_key(&key, |e| e.0)
                    .map_or(Complex::ZERO, |i| entries[i].1)
            }
        }
    }

    /// Visit only the nonzero support in increasing key order.
    pub(super) fn entries(&self) -> impl Iterator<Item = (u64, Complex)> + '_ {
        let (dense, sparse) = match self {
            Self::Dense(d) => (Some(d), &[][..]),
            Self::Sparse(entries) => (None, entries.as_slice()),
        };
        dense
            .into_iter()
            .flat_map(|d| {
                let (re, im) = d.parts();
                re.iter().zip(im).enumerate().filter_map(|(i, (&re, &im))| {
                    let value = Complex { re, im };
                    (!value.is_zero()).then_some((i as u64, value))
                })
            })
            .chain(sparse.iter().copied())
    }

    /// Append keys in increasing order or sort a permutation before reading it.
    fn put(&mut self, key: u64, value: Complex) {
        match self {
            Self::Dense(d) => d.set(key as usize, value),
            Self::Sparse(entries) => {
                if !value.is_zero() {
                    entries.push((key, value));
                }
            }
        }
    }

    pub(super) fn tensor(
        &self,
        low_bits: usize,
        high: &Self,
        total_bits: usize,
        rank: usize,
    ) -> Self {
        let mut next = Self::zeroed(total_bits, rank);
        if let (Self::Dense(a), Self::Dense(b), Self::Dense(out)) = (self, high, &mut next) {
            out.tensor(a, b);
            return next;
        }
        for (j, b) in high.entries() {
            for (i, a) in self.entries() {
                next.put(i | (j << low_bits), a * b);
            }
        }
        next
    }

    /// A projection changes the norm. A rotation only needs renormalizing
    /// when a nonzero amplitude was discarded.
    pub(super) fn normalize(&mut self) {
        match self {
            Self::Dense(d) => d.normalize(),
            Self::Sparse(entries) => {
                let sum = entries.iter().map(|(_, a)| a.norm_sq()).sum::<f64>();
                if sum > 0. {
                    let factor = 1. / sum.sqrt();
                    for (_, v) in entries {
                        *v = *v * factor;
                    }
                }
            }
        }
    }

    fn prune(&mut self, limits: Limits) -> Result<usize, SimError> {
        let eps2 = limits.epsilon * limits.epsilon;
        let rank = match self {
            Self::Dense(d) => d.prune(eps2),
            Self::Sparse(entries) => {
                let old = entries.len();
                entries.retain(|(_, a)| a.norm_sq() > eps2);
                let rank = entries.len();
                if old != rank {
                    self.normalize();
                }
                rank
            }
        };
        limits.check(rank)?;
        Ok(rank)
    }

    pub(super) fn expectation(&self, p: Local) -> f64 {
        match self {
            Self::Dense(d) => d.expectation(p),
            Self::Sparse(entries) => entries
                .iter()
                .map(|&(i, a)| {
                    let b = if p.x == 0 { a } else { self.get(i ^ p.x) };
                    let t = a.phase(p.at(i));
                    t.re * b.re + t.im * b.im
                })
                .sum(),
        }
    }

    /// Near an eigenstate, (1 ± ⟨P⟩) / 2 loses the small probability to
    /// cancellation. Sum its projected norm instead, once per XOR pair.
    pub(super) fn weight(&self, p: Local, outcome: bool) -> f64 {
        let sign = 2 * u8::from(outcome);
        if p.x == 0 {
            return self
                .entries()
                .filter(|(i, _)| p.at(*i) == sign)
                .map(|(_, a)| a.norm_sq())
                .sum();
        }
        let mut norm = 0.;
        for (i, a) in self.entries() {
            let j = i ^ p.x;
            let b = self.get(j);
            if i < j || b.is_zero() {
                norm += (a + b.phase(p.at(j) ^ sign)).norm_sq();
            }
        }
        if norm <= ROUND_OFF_SQUARED {
            0.
        } else {
            norm * 0.5
        }
    }

    /// For sparse support, emit one pair per occupied XOR coset. The new
    /// vector remains separate until both pruning and the budget check pass.
    pub(super) fn rotate(
        &mut self,
        p: Local,
        c: f64,
        s: f64,
        limits: Limits,
    ) -> Result<usize, SimError> {
        match &*self {
            Self::Dense(_) => self.mutate_dense(limits, |d| d.rotate(p, c, s)),
            Self::Sparse(entries) if p.x == 0 => {
                let out = entries
                    .iter()
                    .map(|&(i, a)| (i, a * c + a.phase(p.at(i) + 3) * s))
                    .collect();
                self.replace(Self::Sparse(out), limits)
            }
            Self::Sparse(entries) => {
                let mut out = Vec::with_capacity(entries.len());
                for &(key, value) in entries {
                    let other = key ^ p.x;
                    let b = self.get(other);
                    if other < key && !b.is_zero() {
                        continue;
                    }
                    out.push((key, value * c + b.phase(p.at(other) + 3) * s));
                    out.push((other, b * c + value.phase(p.at(key) + 3) * s));
                }
                out.sort_unstable_by_key(|e| e.0);
                self.replace(Self::Sparse(out), limits)
            }
        }
    }

    fn replace(&mut self, mut trial: Self, limits: Limits) -> Result<usize, SimError> {
        let rank = trial.prune(limits)?;
        *self = trial;
        Ok(rank)
    }

    /// Keep a pivot-zero slice after mapping the measured Pauli to Z.
    /// For a flip, sum the two contributors in each XOR pair. For a
    /// diagonal product, retain exactly the parity selected by the outcome.
    pub(super) fn project(
        &self,
        k: usize,
        p: Local,
        pivot: usize,
        outcome: bool,
        rank: usize,
        limits: Limits,
    ) -> Result<(Self, usize), SimError> {
        let mut next = Self::zeroed(k - 1, rank);
        let sign = 2 * u8::from(outcome);
        if p.x == 0 {
            // Removing the lowest parity bit preserves sparse key order.
            debug_assert_eq!(p.z & (bit(pivot) - 1), 0);
            for (i, v) in self.entries() {
                if p.at(i) == sign {
                    next.put(remove_bit(i, pivot), v);
                }
            }
        } else if let Self::Dense(d) = self {
            for i in 0..d.len() as u64 {
                if i & bit(pivot) != 0 {
                    continue;
                }
                let j = i ^ p.x;
                let v = d.get(i as usize) + d.get(j as usize).phase(p.at(j) ^ sign);
                next.put(remove_bit(i, pivot), v);
            }
        } else {
            for (i, a) in self.entries() {
                let j = i ^ p.x;
                let b = self.get(j);
                let (key, v) = if i & bit(pivot) == 0 {
                    (i, a + b.phase(p.at(j) ^ sign))
                } else if b.is_zero() {
                    (j, a.phase(p.at(i) ^ sign))
                } else {
                    continue;
                };
                next.put(remove_bit(key, pivot), v);
            }
            if let Self::Sparse(entries) = &mut next {
                entries.sort_unstable_by_key(|e| e.0);
            }
        }
        // Prune relative to the selected branch. An arbitrarily rare
        // outcome can still have a perfectly well-conditioned state.
        next.normalize();
        let count = next.prune(limits)?;
        Ok((next, count))
    }

    /// Drop a redundant coordinate. A fixed slice selects a product factor.
    /// With an affine constraint each compressed key already has one preimage.
    pub(super) fn discard(
        &self,
        k: usize,
        pivot: usize,
        select: Option<bool>,
        rank: usize,
    ) -> (Self, usize) {
        let mut next = Self::zeroed(k - 1, rank);
        let mut count = 0;
        for (i, a) in self.entries() {
            if select.is_none_or(|value| value == (i & bit(pivot) != 0)) {
                next.put(remove_bit(i, pivot), a);
                count += 1;
            }
        }
        if select.is_some() {
            next.normalize();
        } else if let Self::Sparse(entries) = &mut next {
            // Removing a fixed bit preserves order, a parity bit may not.
            entries.sort_unstable_by_key(|e| e.0);
        }
        (next, count)
    }

    /// Apply the reflection about the common −1 eigenspace of three
    /// commuting local Paulis. The sparse case uses the rotation fallback.
    pub(super) fn ccz(&mut self, axes: [Local; 3], limits: Limits) -> Result<usize, SimError> {
        self.mutate_dense(limits, |d| d.ccz(axes))
    }

    /// Only mutations that can fail the pruning or rank check need a copy.
    fn mutate_dense(
        &mut self,
        limits: Limits,
        apply: impl FnOnce(&mut Dense),
    ) -> Result<usize, SimError> {
        let Self::Dense(d) = self else { unreachable!() };
        if limits.safe(d.len()) {
            apply(d);
            self.prune(limits)
        } else {
            let mut trial = d.clone();
            apply(&mut trial);
            self.replace(Self::Dense(trial), limits)
        }
    }
}
