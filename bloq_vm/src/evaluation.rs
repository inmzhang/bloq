//! Checks and folds shared by the whole-program verifier and causal VM.
//! Record ownership, activation, retry snapshots and timing stay with each caller.

use std::borrow::Cow;

use bloq_ir::circuit::{DetectorParity, DetectorTerm};
use glam::IVec2;
use rustc_hash::FxHashMap;

use crate::backend::PauliString;
use crate::instruction::{QubitId, RecordId};

pub(crate) fn index_layout(
    layout: &[IVec2],
) -> Result<(FxHashMap<IVec2, QubitId>, u32), std::num::TryFromIntError> {
    let count = u32::try_from(layout.len())?;
    Ok((layout.iter().copied().zip(0..count).collect(), count))
}

/// Resolve physical records without silently dropping residual loop state or
/// reordering aliases. The verifier retains owners for input replacement.
pub(crate) fn resolve_records<M: Copy + Ord, R, E>(
    parity: &DetectorParity<M>,
    mut lookup: impl FnMut(M) -> Result<R, E>,
    unresolved: impl FnOnce(u32) -> E,
) -> Result<Vec<R>, E> {
    let mut records = Vec::with_capacity(parity.terms().len());
    for &term in parity.terms() {
        match term {
            DetectorTerm::Measurement(m) => records.push(lookup(m)?),
            DetectorTerm::LoopState(state) => return Err(unresolved(state.0)),
        }
    }
    Ok(records)
}

/// Stored records are raw. Apply the sign once and report the first missing bit.
pub(crate) fn signed_parity<E>(
    sign: bool,
    records: impl IntoIterator<Item = RecordId>,
    mut read: impl FnMut(RecordId) -> Result<bool, E>,
) -> Result<bool, E> {
    records
        .into_iter()
        .try_fold(sign, |value, id| Ok(value ^ read(id)?))
}

/// Visit every input even when an unavailable bit makes the value unknown.
/// The causal caller still needs the latest measurement time.
pub(crate) fn readout(initial: bool, bits: impl Iterator<Item = Option<bool>>) -> Option<bool> {
    let mut value = Some(initial);
    for bit in bits {
        value = value.zip(bit).map(|(left, right)| left ^ right);
    }
    value
}

/// Borrow a single prepared face. Products must keep their full phase
/// (XX * ZZ = -YY), including a signed identity distinct from no output.
pub(crate) fn multiply_boundary<'a>(
    product: &mut Option<Cow<'a, PauliString>>,
    factor: Cow<'a, PauliString>,
) {
    *product = Some(match product.take() {
        Some(current) => Cow::Owned(current.as_ref() * factor.as_ref()),
        None => factor,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Pauli;

    #[test]
    fn unknown_readout_still_visits_later_measurements() {
        let mut latest = 0;
        let bits = [(1, Some(true)), (2, None), (5, Some(false))];
        let value = readout(
            false,
            bits.into_iter().map(|(time, bit)| {
                latest = latest.max(time);
                bit
            }),
        );
        assert_eq!(value, None);
        assert_eq!(latest, 5);
    }

    #[test]
    fn boundary_product_preserves_phase_even_for_identity() {
        let pair = |pauli| PauliString::from_terms(2, [(0, pauli), (1, pauli)]);
        let mut product = None;
        multiply_boundary(&mut product, Cow::Owned(pair(Pauli::X)));
        multiply_boundary(&mut product, Cow::Owned(pair(Pauli::Z)));
        assert_eq!(product.as_deref(), Some(&ticit::neg(pair(Pauli::Y))));

        multiply_boundary(&mut product, Cow::Owned(pair(Pauli::Y)));
        assert_eq!(product.as_deref(), Some(&ticit::neg(PauliString::new(2))));
    }

    #[test]
    fn signed_parity_reports_first_missing_record_in_input_order() {
        let result = signed_parity(true, [0, 7, 3], |id| (id == 0).then_some(true).ok_or(id));
        assert_eq!(result, Err(7));
    }
}
