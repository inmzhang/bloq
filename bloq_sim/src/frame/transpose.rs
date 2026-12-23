//! Optional column indexes for the inverse tableau. A column is a bitset of
//! physical rows with a given virtual X or Z bit, padded to a full row stride.

use crate::pauli::{bit, ones};

/// Dense rows make scattering every changed bit more expensive than a scan.
const INDEX_LIMIT: u32 = 16;
/// Only consecutive right controls justify building the second transpose.
const CONTROL_THRESHOLD: u8 = 4;

#[derive(Clone, Debug, Default)]
pub(super) struct Transpose {
    // Empty before first use and after retirement. Only the former can build.
    x: Vec<u64>,
    indexed: bool,
    controls: u8,
    z: Vec<u64>,
}

impl Transpose {
    pub(super) fn new(len: usize) -> Self {
        // Reserve the first projection's workspace. Clones only copy live data.
        Self {
            x: Vec::with_capacity(len),
            ..Self::default()
        }
    }

    fn ensure_x(&mut self, rows: &[u64], w: usize) {
        if !self.indexed {
            build(&mut self.x, rows, w, 0);
            self.indexed = true;
        }
    }

    /// A structural edit ends the control run. Keep Z capacity for reuse,
    /// but drop its length so clones never copy stale columns.
    #[inline]
    fn changed(&mut self) -> &mut Vec<u64> {
        if self.controls != 0 {
            self.controls = 0;
            self.z.clear();
        }
        &mut self.x
    }

    #[inline]
    pub(super) fn on_row_xor(&mut self, row: usize, delta: &[u64]) {
        self.changed();
        self.control_xor(row, delta);
    }

    #[inline]
    pub(super) fn on_row_swap(&mut self, a: usize, b: usize, x: &[u64], y: &[u64]) {
        let delta = x.iter().zip(y).map(|(x, y)| x ^ y);
        scatter(self.changed(), 2 * x.len(), [a, b], delta);
    }

    /// Update one virtual bit across many rows, or skip a missing index.
    pub(super) fn column_mut(&mut self, pivot: usize, stride: usize) -> &mut [u64] {
        let x = self.changed();
        if x.is_empty() {
            return &mut [];
        }
        &mut x[pivot * stride..][..stride]
    }

    pub(super) fn project(&mut self, rows: &[u64], w: usize) -> &mut [u64] {
        self.ensure_x(rows, w);
        self.changed()
    }

    pub(super) fn begin_control(
        &mut self,
        rows: &[u64],
        w: usize,
    ) -> Option<(&mut [u64], &mut [u64])> {
        if self.controls < CONTROL_THRESHOLD {
            self.controls += 1;
            if self.controls == CONTROL_THRESHOLD {
                self.ensure_x(rows, w);
                if !self.x.is_empty() {
                    build(&mut self.z, rows, w, w);
                }
            }
        }
        (!self.z.is_empty()).then_some((&mut self.x, &mut self.z))
    }

    #[inline]
    pub(super) fn control_xor(&mut self, row: usize, delta: &[u64]) {
        scatter(&mut self.x, 2 * delta.len(), [row], delta.iter().copied());
    }

    /// Prefer a pivot that changes the fewest rows. This prevents chains
    /// of overlapping rotations from making the inverse tableau dense.
    pub(super) fn light_pivot(&self, x: &[u64], active: &[u64], first: usize) -> usize {
        if self.controls == 0 || self.x.is_empty() {
            return first;
        }
        let stride = 2 * x.len();
        let mut min = u32::MAX;
        let mut pivot = first;
        for (i, (&x, &mask)) in x.iter().zip(active).enumerate().skip(first / 64) {
            for j in ones(x & !mask) {
                let q = i * 64 + j;
                let weight = self.x[q * stride..][..stride]
                    .iter()
                    .map(|x| x.count_ones())
                    .sum::<u32>();
                if weight <= 1 {
                    return q;
                }
                if weight < min {
                    min = weight;
                    pivot = q;
                }
            }
        }
        pivot
    }
}

// Keep the scatter outside the vectorizable row product. A swap toggles the
// same changed bits in two rows, a product toggles them in just one.
#[inline]
fn scatter<const N: usize>(
    columns: &mut Vec<u64>,
    stride: usize,
    rows: [usize; N],
    delta: impl Iterator<Item = u64>,
) {
    if columns.is_empty() {
        return;
    }
    for (word, bits) in delta.enumerate() {
        if bits == 0 {
            continue;
        }
        if bits.count_ones() >= INDEX_LIMIT {
            columns.clear();
            return;
        }
        for offset in ones(bits) {
            let base = (word * 64 + offset) * stride;
            for row in rows {
                columns[base + row / 64] ^= bit(row);
            }
        }
    }
}

fn build(columns: &mut Vec<u64>, rows: &[u64], w: usize, offset: usize) {
    columns.resize(rows.len() / 2, 0);
    for (r, row) in rows.chunks_exact(2 * w).enumerate() {
        scatter(columns, 2 * w, [r], row[offset..][..w].iter().copied());
        if columns.is_empty() {
            break;
        }
    }
}
