use std::fmt;
use std::ops::{Mul, MulAssign};
use std::str::FromStr;

use crate::SimError;

/// A single-qubit Pauli, encoded with X in the low bit and Z in the high bit.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum Pauli {
    /// Identity.
    I = 0,
    /// Bit flip.
    X = 1,
    /// Phase flip.
    Z = 2,
    /// The Hermitian product `iXZ`.
    Y = 3,
}

/// A nonidentity measurement, correction or rotation axis.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum PauliBasis {
    /// X basis.
    X,
    /// Y basis.
    Y,
    /// Z basis.
    Z,
}

impl From<PauliBasis> for Pauli {
    fn from(value: PauliBasis) -> Self {
        match value {
            PauliBasis::X => Self::X,
            PauliBasis::Y => Self::Y,
            PauliBasis::Z => Self::Z,
        }
    }
}

#[inline]
pub(crate) const fn bit(q: usize) -> u64 {
    1 << (q % 64)
}

#[inline]
pub(crate) fn contains(words: &[u64], q: usize) -> bool {
    words[q / 64] & bit(q) != 0
}

#[inline]
pub(crate) fn ones(mut bits: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if bits == 0 {
            return None;
        }
        let next = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        Some(next)
    })
}

pub(crate) fn support(words: &[u64]) -> impl Iterator<Item = usize> {
    words
        .iter()
        .enumerate()
        .flat_map(|(w, &word)| ones(word).map(move |b| 64 * w + b))
}

/// XOR the factors and collect Z/X crossings. Combining several products
/// needs only one parity reduction, after the final row.
#[inline]
pub(crate) fn xor_product(x: &mut [u64], z: &mut [u64], u: &[u64], v: &[u64]) -> u64 {
    let mut crossings = 0;
    for ((x, z), (&u, &v)) in x.iter_mut().zip(z).zip(u.iter().zip(v)) {
        crossings ^= *z & u;
        *x ^= u;
        *z ^= v;
    }
    crossings
}

#[inline]
pub(crate) fn product_phase(x: &mut [u64], z: &mut [u64], u: &[u64], v: &[u64]) -> u8 {
    2 * (xor_product(x, z, u, v).count_ones() as u8 & 1)
}

/// A packed Pauli product on a fixed register.
///
/// The operator is `i^phase X^x Z^z`. Qubit zero comes first in text and
/// occupies bit zero of the first word. For example, `Y` has both bits set
/// and phase one. The phase is part of equality and multiplication.
/// Text accepts an optional `+` or `-`, then an optional `i*`, followed by
/// case-insensitive factors `I`, `X`, `Y`, `Z` or `_` (identity).
///
/// ```
/// use bloq_sim::PauliString;
/// let x: PauliString = "XI".parse()?;
/// let z: PauliString = "ZI".parse()?;
/// assert_eq!((&x * &z).to_string(), "-i*YI");
/// # Ok::<(), bloq_sim::SimError>(())
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PauliString {
    n: usize,
    pub(crate) x: Vec<u64>,
    pub(crate) z: Vec<u64>,
    pub(crate) phase: u8,
}

impl PauliString {
    /// Identity on `num_qubits` qubits.
    #[must_use]
    pub fn new(num_qubits: usize) -> Self {
        let words = num_qubits.div_ceil(64);
        Self {
            n: num_qubits,
            x: vec![0; words],
            z: vec![0; words],
            phase: 0,
        }
    }

    /// Number of positions, including trailing identities.
    #[must_use]
    pub const fn num_qubits(&self) -> usize {
        self.n
    }

    /// A single factor on a register of the given width.
    ///
    /// # Panics
    /// Panics if `qubit` lies outside the register.
    #[must_use]
    pub fn single(n: usize, qubit: usize, pauli: Pauli) -> Self {
        Self::from_terms(n, [(qubit, pauli)])
    }

    /// Assign factors to positions. The last assignment at each position wins.
    ///
    /// # Panics
    /// Panics if a position lies outside the register.
    #[must_use]
    pub fn from_terms(n: usize, terms: impl IntoIterator<Item = (usize, Pauli)>) -> Self {
        let mut result = Self::new(n);
        for (q, p) in terms {
            result.set(q, p);
        }
        result
    }

    /// Copy with trailing identities added or removed.
    ///
    /// # Panics
    /// Panics if truncation would remove a nonidentity factor.
    #[must_use]
    pub fn resized(&self, n: usize) -> Self {
        assert!(n >= self.n || self.max_support().is_none_or(|q| q < n));
        let mut result = Self::new(n);
        let len = self.x.len().min(result.x.len());
        result.x[..len].copy_from_slice(&self.x[..len]);
        result.z[..len].copy_from_slice(&self.z[..len]);
        result.phase = self.phase;
        result
    }

    /// Restore identity without reallocating or changing width.
    pub fn clear(&mut self) {
        self.x.fill(0);
        self.z.fill(0);
        self.phase = 0;
    }

    /// X component of a factor.
    ///
    /// # Panics
    /// Panics if `q` lies outside the register.
    #[must_use]
    pub fn xbit(&self, q: usize) -> bool {
        assert!(q < self.n);
        contains(&self.x, q)
    }

    /// Z component of a factor.
    ///
    /// # Panics
    /// Panics if `q` lies outside the register.
    #[must_use]
    pub fn zbit(&self, q: usize) -> bool {
        assert!(q < self.n);
        contains(&self.z, q)
    }

    /// Set the raw X component, leaving the phase unchanged.
    ///
    /// # Panics
    /// Panics if `q` lies outside the register.
    pub fn set_xbit(&mut self, q: usize, value: bool) {
        if self.xbit(q) != value {
            self.x[q / 64] ^= bit(q);
        }
    }

    /// Set the raw Z component, leaving the phase unchanged.
    ///
    /// # Panics
    /// Panics if `q` lies outside the register.
    pub fn set_zbit(&mut self, q: usize, value: bool) {
        if self.zbit(q) != value {
            self.z[q / 64] ^= bit(q);
        }
    }

    /// The factor at `q`, ignoring the overall coefficient.
    ///
    /// # Panics
    /// Panics if `q` lies outside the register.
    #[must_use]
    pub fn get(&self, q: usize) -> Pauli {
        match (self.xbit(q), self.zbit(q)) {
            (false, false) => Pauli::I,
            (true, false) => Pauli::X,
            (false, true) => Pauli::Z,
            (true, true) => Pauli::Y,
        }
    }

    /// Replace one factor, preserving the signed or imaginary coefficient.
    ///
    /// # Panics
    /// Panics if `q` lies outside the register.
    #[inline]
    pub fn set(&mut self, q: usize, pauli: Pauli) {
        let before = self.get(q);
        let toggle = before as u8 ^ pauli as u8;
        if toggle & 1 != 0 {
            self.x[q / 64] ^= bit(q);
        }
        if toggle & 2 != 0 {
            self.z[q / 64] ^= bit(q);
        }
        self.phase_shift(i32::from(pauli == Pauli::Y) - i32::from(before == Pauli::Y));
    }

    /// Little-endian X words, one bit per qubit.
    #[must_use]
    pub fn x_words(&self) -> &[u64] {
        &self.x
    }

    /// Little-endian Z words, one bit per qubit.
    #[must_use]
    pub fn z_words(&self) -> &[u64] {
        &self.z
    }

    /// Raw exponent of `i` modulo four, including one per Y factor.
    #[must_use]
    pub const fn phase_exponent(&self) -> i32 {
        self.phase as i32
    }

    /// Replace the raw exponent of `i` modulo four.
    pub const fn set_phase(&mut self, phase: i32) {
        self.phase = phase as u8 & 3;
    }

    /// Add to the raw exponent of `i` modulo four.
    pub const fn phase_shift(&mut self, delta: i32) {
        self.phase = self.phase.wrapping_add(delta as u8) & 3;
    }

    pub(crate) fn coefficient(&self) -> u8 {
        let ys = self.x.iter().zip(&self.z).fold(0u8, |n, (&x, &z)| {
            n.wrapping_add((x & z).count_ones() as u8)
        });
        self.phase.wrapping_sub(ys) & 3
    }

    pub(crate) fn validate(&self) -> Result<(), SimError> {
        if self.coefficient() & 1 != 0 {
            Err(SimError::NonHermitianPauli)
        } else {
            Ok(())
        }
    }

    /// Largest nonidentity position, or `None` for a scalar.
    #[must_use]
    pub fn max_support(&self) -> Option<usize> {
        self.x
            .iter()
            .zip(&self.z)
            .enumerate()
            .rev()
            .find_map(|(w, (&x, &z))| {
                let b = x | z;
                (b != 0).then(|| w * 64 + 63 - b.leading_zeros() as usize)
            })
    }

    /// Whether any qubit has a nonidentity factor.
    #[must_use]
    pub fn has_nonidentity_body(&self) -> bool {
        self.max_support().is_some()
    }

    /// Compare widths and factors, ignoring the coefficient.
    #[must_use]
    pub fn same_body(&self, other: &Self) -> bool {
        self.n == other.n && self.x == other.x && self.z == other.z
    }

    /// Test commutation, treating missing high qubits as identity.
    #[must_use]
    pub fn commutes_with(&self, other: &Self) -> bool {
        let mut parity = 0;
        for i in 0..self.x.len().min(other.x.len()) {
            parity ^= (self.x[i] & other.z[i]) ^ (self.z[i] & other.x[i]);
        }
        parity.count_ones() & 1 == 0
    }
}

impl MulAssign<&PauliString> for PauliString {
    /// Multiply in order, commuting the right X factors past the left Z factors.
    ///
    /// # Panics
    /// Panics if the register widths differ.
    fn mul_assign(&mut self, rhs: &Self) {
        assert_eq!(self.n, rhs.n, "Pauli widths must match");
        let sign = product_phase(&mut self.x, &mut self.z, &rhs.x, &rhs.z);
        self.phase = (self.phase + rhs.phase + sign) & 3;
    }
}

impl Mul for PauliString {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self * &rhs
    }
}

impl Mul<&PauliString> for PauliString {
    type Output = Self;
    fn mul(mut self, rhs: &Self) -> Self {
        self *= rhs;
        self
    }
}

impl Mul<PauliString> for &PauliString {
    type Output = PauliString;
    fn mul(self, mut rhs: PauliString) -> PauliString {
        assert_eq!(self.n, rhs.n, "Pauli widths must match");
        // Write into the owned right operand. Swapping halves keeps the
        // crossing term left.z & right.x in the original product order.
        let sign = product_phase(&mut rhs.z, &mut rhs.x, &self.z, &self.x);
        rhs.phase = (self.phase + rhs.phase + sign) & 3;
        rhs
    }
}

impl Mul<&PauliString> for &PauliString {
    type Output = PauliString;
    fn mul(self, rhs: &PauliString) -> PauliString {
        self.clone() * rhs
    }
}

impl fmt::Display for PauliString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(["", "i*", "-", "-i*"][self.coefficient() as usize])?;
        for q in 0..self.n {
            f.write_str(match self.get(q) {
                Pauli::I => "I",
                Pauli::X => "X",
                Pauli::Y => "Y",
                Pauli::Z => "Z",
            })?;
        }
        Ok(())
    }
}

impl FromStr for PauliString {
    type Err = SimError;
    fn from_str(text: &str) -> Result<Self, SimError> {
        let sign = 2 * i32::from(text.starts_with('-'));
        let s = text.strip_prefix(['+', '-']).unwrap_or(text);
        let (phase, s) = s.strip_prefix("i*").map_or((sign, s), |s| (sign + 1, s));
        let mut p = Self::new(s.len());
        p.set_phase(phase);
        for (q, ch) in s.chars().enumerate() {
            p.set(
                q,
                match ch.to_ascii_uppercase() {
                    'I' | '_' => Pauli::I,
                    'X' => Pauli::X,
                    'Y' => Pauli::Y,
                    'Z' => Pauli::Z,
                    _ => return Err(SimError::InvalidPauli(ch)),
                },
            );
        }
        Ok(p)
    }
}

impl TryFrom<&str> for PauliString {
    type Error = SimError;
    fn try_from(text: &str) -> Result<Self, Self::Error> {
        text.parse()
    }
}

/// Borrowed physical operand. A one-site operation never builds a Pauli string.
#[derive(Clone, Copy)]
pub(crate) enum Axis<'a> {
    Basis(PauliBasis, usize),
    Product(&'a PauliString),
}

impl Axis<'_> {
    /// A product already within the register needs no support scan.
    pub(crate) fn out_of_range(self, n: usize) -> Option<usize> {
        match self {
            Self::Basis(_, q) => Some(q),
            Self::Product(p) if p.n > n => p.max_support(),
            Self::Product(_) => None,
        }
        .filter(|&q| q >= n)
    }

    pub(crate) fn phase(self) -> u8 {
        match self {
            Self::Basis(b, _) => u8::from(b == PauliBasis::Y),
            Self::Product(p) => p.phase,
        }
    }

    /// Physical factors index paired tableau rows (X then Z).
    #[inline]
    pub(crate) fn rows(self, mut visit: impl FnMut(usize)) {
        match self {
            Self::Basis(b, q) => {
                if b != PauliBasis::Z {
                    visit(2 * q);
                }
                if b != PauliBasis::X {
                    visit(2 * q + 1);
                }
            }
            Self::Product(p) => {
                for q in support(&p.x) {
                    visit(2 * q);
                }
                for q in support(&p.z) {
                    visit(2 * q + 1);
                }
            }
        }
    }
}
