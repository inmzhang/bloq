//! Remove redundant coordinates while keeping the physical state in the frame.

use super::{Active, Component};
use crate::amplitudes::{Complex, ROUND_OFF_SQUARED};
use crate::frame::Frame;
use crate::pauli::{bit, ones};
use crate::{PauliBasis, PauliString};
use std::sync::Arc;

fn xy_phase(a: Complex, b: Complex) -> Option<u8> {
    (0..4).find(|&phase| (a.phase(phase) - b).norm_sq() < ROUND_OFF_SQUARED)
}

fn xy_basis(phase: u8) -> (PauliBasis, bool) {
    let basis = if phase & 1 == 0 {
        PauliBasis::X
    } else {
        PauliBasis::Y
    };
    (basis, phase & 2 != 0)
}

pub(super) fn eigenstate(a: Complex, b: Complex) -> Option<(PauliBasis, bool)> {
    if b.norm_sq() < ROUND_OFF_SQUARED {
        Some((PauliBasis::Z, false))
    } else if a.norm_sq() < ROUND_OFF_SQUARED {
        Some((PauliBasis::Z, true))
    } else {
        xy_phase(a, b).map(xy_basis)
    }
}

impl Component {
    fn discard(&mut self, j: usize, select: Option<bool>) -> usize {
        let (state, rank) = self.state.discard(self.qubits.len(), j, select, self.rank);
        self.state = Arc::new(state);
        self.rank = rank;
        self.qubits.remove(j)
    }

    /// A pure one-site reduced state has proportional slices. Test their
    /// two-by-two minors against a normalized reference column, stopping at
    /// the first witness of entanglement. This avoids three full Pauli sweeps
    /// per qubit and the cancellation in 1 − |Bloch|² near purity.
    fn product(&self, j: usize) -> Option<(Complex, Complex)> {
        let mask = bit(j);
        let mut a = self.state.get(0);
        let mut b = self.state.get(mask);
        if a.norm_sq() + b.norm_sq() < 1e-12 {
            let (index, _) = self
                .state
                .entries()
                .max_by(|(_, u), (_, v)| u.norm_sq().total_cmp(&v.norm_sq()))?;
            a = self.state.get(index & !mask);
            b = self.state.get(index | mask);
        }
        let scale = 1. / (a.norm_sq() + b.norm_sq()).sqrt();
        let (a, b) = (a * scale, b * scale);
        let mut residual = 0.;
        for (i, value) in self.state.entries() {
            let partner = self.state.get(i ^ mask);
            if i & mask == 0 {
                residual += (a * partner - b * value).norm_sq();
            } else if partner.is_zero() {
                residual += (a * value).norm_sq();
            }
            if residual > ROUND_OFF_SQUARED {
                return None;
            }
        }
        Some((a, b))
    }

    /// Solve for one affine constraint on a component's occupied keys. The
    /// row-echelon basis spans differences from a reference key over GF(2).
    fn affine(&self) -> Option<(u64, bool)> {
        let k = self.qubits.len();
        if self.rank as u64 > bit(k - 1) {
            return None;
        }
        let mut keys = self.state.entries().map(|e| e.0);
        let origin = keys.next()?;
        let mut rows = [0u64; 64];
        let mut pivots = 0;
        for key in keys {
            let mut v = key ^ origin;
            while v != 0 {
                let j = v.trailing_zeros() as usize;
                if rows[j] == 0 {
                    rows[j] = v;
                    pivots |= bit(j);
                    if pivots.count_ones() as usize == k {
                        return None;
                    }
                    break;
                }
                v ^= rows[j];
            }
        }
        let free = pivots.trailing_ones() as usize;
        let mut mask = bit(free);
        for j in (0..free).rev() {
            if (mask & rows[j]).count_ones() & 1 != 0 {
                mask |= bit(j);
            }
        }
        Some((mask, (origin & mask).count_ones() & 1 != 0))
    }

    /// On full support, a graph vertex has a fourth-root phase times a
    /// linear sign between its two slices. Infer the edges from unit keys,
    /// then check the entire support before absorbing the vertex.
    fn graph_factor(&self) -> Option<(usize, u64, u8)> {
        let k = self.qubits.len();
        if k >= usize::BITS as usize || self.rank != 1 << k {
            return None;
        }
        let a = self.state.get(0);
        if a.norm_sq() < 1e-16 {
            return None;
        }
        (0..k).find_map(|j| {
            let pivot = bit(j);
            let phase = xy_phase(a, self.state.get(pivot))?;
            let mut edges = 0;
            for i in ones((self.rank as u64 - 1) ^ pivot) {
                let u = self.state.get(bit(i)).phase(phase);
                let v = self.state.get(bit(i) | pivot);
                if (u + v).norm_sq() < ROUND_OFF_SQUARED {
                    edges |= bit(i);
                } else if (u - v).norm_sq() >= ROUND_OFF_SQUARED {
                    return None;
                }
            }
            let mut residual = 0.;
            let mut key = 0;
            while key < self.rank as u64 {
                let sign = 2 * ((key & edges).count_ones() as u8 & 1);
                residual += (self.state.get(key).phase(phase ^ sign) - self.state.get(key | pivot))
                    .norm_sq();
                if residual > ROUND_OFF_SQUARED {
                    return None;
                }
                // Carry across the pivot bit, visiting each pair once.
                key = (key + pivot + 1) & !pivot;
            }
            Some((j, edges, phase))
        })
    }
}

impl Active {
    /// Keep removing redundant virtual coordinates until no further
    /// one-site factor or affine relation survives.
    pub(super) fn reduce(
        &mut self,
        frame: &mut Frame,
        mut factor: Component,
        scratch: &mut PauliString,
    ) {
        while !factor.qubits.is_empty() {
            let k = factor.qubits.len();
            if k == 1 {
                let p = factor.qubits[0];
                if let Some((basis, negative)) =
                    eigenstate(factor.state.get(0), factor.state.get(1))
                {
                    frame.absorb(p, basis, negative);
                    self.release(p);
                } else {
                    self.factors.push(factor);
                }
                break;
            }
            if let Some((mask, offset)) = factor.affine() {
                let j = mask.trailing_zeros() as usize;
                scratch.clear();
                for i in ones(mask ^ bit(j)) {
                    scratch.set_xbit(factor.qubits[i], true);
                }
                let p = factor.discard(j, None);
                frame.fan_in(p, &scratch.x, offset);
                self.release(p);
                continue;
            }
            if let Some((j, (a, b))) = (0..k).find_map(|j| factor.product(j).map(|pair| (j, pair)))
            {
                let p = factor.discard(j, Some(b.norm_sq() > a.norm_sq()));
                if let Some((basis, negative)) = eigenstate(a, b) {
                    frame.absorb(p, basis, negative);
                    self.release(p);
                } else {
                    self.factors.push(Component::single(p, a, b));
                }
                continue;
            }
            if let Some((pivot, mask, phase)) = factor.graph_factor() {
                scratch.clear();
                for j in ones(mask) {
                    scratch.set_zbit(factor.qubits[j], true);
                }
                let p = factor.discard(pivot, Some(false));
                let (basis, negative) = xy_basis(phase);
                frame.absorb_graph(p, basis, negative, &scratch.z);
                self.release(p);
                continue;
            }
            self.factors.push(factor);
            break;
        }
        self.rank = self.factors.iter().map(|f| f.rank).max().unwrap_or(1);
    }
}
