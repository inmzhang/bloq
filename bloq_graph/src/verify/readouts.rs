//! Ordered elimination for single-coordinate named readouts.
//!
//! Pivot outputs, then names, then the remaining axes by decreasing layer.
//! A named pivot in RREF avoids outputs and all other names. Clearing the
//! kernel pivots minimizes its last occupied layer, since adding any kernel
//! vector would reintroduce a pivot at least as late as the bit it cancels.

use std::cmp::Reverse;
use std::collections::BTreeMap;

use crate::{Pauli, PauliString};

type Axis = (usize, Pauli);

/// Forward elimination stops at the first unowned column. During back
/// substitution only occupied pivots matter, so skip the free columns.
fn reduce(row: &mut [u64], rows: &[Option<Box<[u64]>>], mask: Option<&[u64]>) -> Option<usize> {
    for i in 0..row.len() {
        let active = mask.map_or(u64::MAX, |words| words[i]);
        while row[i] & active != 0 {
            let bit = 64 * i + (row[i] & active).trailing_zeros() as usize;
            let Some(other) = &rows[bit] else {
                return Some(bit);
            };
            for (word, &value) in row[i..].iter_mut().zip(other.iter()) {
                *word ^= value;
            }
        }
    }
    None
}

/// Returns `None` when the output-free named projection is not onto.
/// In that case the caller handles dependent names individually.
pub(super) fn independent_readouts(
    generators: &[PauliString],
    outputs: &[Axis],
    names: &[Axis],
    layers: &BTreeMap<Reverse<i32>, Vec<Axis>>,
) -> Option<Vec<PauliString>> {
    let n = generators.first()?.len();
    let mut index = vec![[usize::MAX; 2]; n];
    let mut columns = Vec::with_capacity(2 * n);
    for &(column, axis) in outputs.iter().chain(names).chain(layers.values().flatten()) {
        let slot = &mut index[column][usize::from(axis == Pauli::Z)];
        if *slot == usize::MAX {
            *slot = columns.len();
            columns.push((column, axis));
        }
    }
    // A repeated name or a name that is also an output is not independent.
    if !columns.starts_with(outputs) || !columns[outputs.len()..].starts_with(names) {
        return None;
    }
    debug_assert_eq!(columns.len(), 2 * n);
    let mut work = vec![0; columns.len().div_ceil(64)];
    let mut basis = vec![None; columns.len()];
    let mut pivots = vec![0; work.len()];
    for generator in generators {
        work.fill(0);
        for (column, pauli) in generator.iter_support() {
            for axis in pauli.iter_xz() {
                let i = index[column][usize::from(axis == Pauli::Z)];
                work[i / 64] |= 1 << (i % 64);
            }
        }
        if let Some(bit) = reduce(&mut work, &basis, None) {
            // Store only the occupied word range starting at the pivot.
            let end = work.iter().rposition(|&v| v != 0).expect("nonzero pivot");
            basis[bit] = Some(work[bit / 64..=end].into());
            pivots[bit / 64] |= 1 << (bit % 64);
        }
    }
    let mut rows = Vec::with_capacity(names.len());
    for i in outputs.len()..outputs.len() + names.len() {
        // Later rows never depend on earlier pivots. Consume just the names.
        let current = basis[i].take()?;
        pivots[i / 64] &= !(1 << (i % 64));
        work.fill(0);
        work[i / 64..][..current.len()].copy_from_slice(&current);
        let remainder = reduce(&mut work, &basis, Some(&pivots));
        debug_assert!(remainder.is_none());
        let mut row = PauliString::new(n);
        for (word, &bits) in work.iter().enumerate() {
            let mut remaining = bits;
            while remaining != 0 {
                let (column, axis) = columns[64 * word + remaining.trailing_zeros() as usize];
                row.set(column, row.get(column) ^ axis);
                remaining &= remaining - 1;
            }
        }
        rows.push(row);
    }
    Some(rows)
}
