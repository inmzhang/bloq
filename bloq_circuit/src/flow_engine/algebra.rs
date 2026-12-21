//! The gauge-change algorithm is independent of the coefficient representation.
//! Concrete rows use packed masks. Guarded rows use sparse Boolean witnesses.

use bloq_utils::boolean::BooleanOp;
use std::ops::{Not, Range};

/// The signed Pauli product contributes its phase separately. Fuse the
/// signs by XOR, accumulate marker flags and take the first available center.
/// Keep conflicts as two flags until the caller can check reachability.
pub(super) fn fuse_labels<B: Copy + Not<Output = B>, E>(
    [sign, discard, restart]: [B; 3],
    [other_sign, other_discard, other_restart]: [B; 3],
    centered: B,
    factor: B,
    mut apply: impl FnMut(BooleanOp, B, B) -> Result<B, E>,
) -> Result<([B; 3], B), E> {
    let delta = apply(BooleanOp::And, factor, other_sign)?;
    let sign = apply(BooleanOp::Xor, sign, delta)?;
    let discarded = apply(BooleanOp::And, factor, other_discard)?;
    let discard = apply(BooleanOp::Or, discard, discarded)?;
    let restarted = apply(BooleanOp::And, factor, other_restart)?;
    let restart = apply(BooleanOp::Or, restart, restarted)?;
    Ok((
        [sign, discard, restart],
        apply(BooleanOp::And, factor, !centered)?,
    ))
}

/// A completed reduction. No detector or boundary is published until both
/// input spans have passed their rank checks and all products are valid.
pub(super) struct Transition<R> {
    pub checks: Vec<R>,
    pub latent: Vec<R>,
}

/// The creators start the next span. Publishing one earlier would let
/// consumers from its own group see the new boundary.
pub(super) enum Update<R, C> {
    Check(R),
    Latent(Vec<R>),
    Creator(C),
}

impl<R> Transition<R> {
    pub(super) fn updates<C>(
        self,
        creators: impl IntoIterator<Item = C>,
    ) -> impl Iterator<Item = Update<R, C>> {
        self.checks
            .into_iter()
            .map(Update::Check)
            .chain(std::iter::once(Update::Latent(self.latent)))
            .chain(creators.into_iter().map(Update::Creator))
    }
}

pub(super) trait FlowAlgebra {
    type Row;
    type Error;
    type Factor;
    type Witness;
    type Commuting;

    /// Check the measured span independently. Concrete elimination also
    /// retains its pivots for the quotient.
    fn check_incoming(&mut self, incoming: &[Self::Row]) -> Result<(), Self::Error>;
    /// Check the old span and find intersection witnesses. Old rows are
    /// the prefix, so a concrete pivot failure in that prefix is one-sided.
    fn checked_kernel(
        &mut self,
        old: &[Self::Row],
        incoming: &[Self::Row],
    ) -> Result<Vec<Self::Witness>, Self::Error>;

    fn identity(&mut self, witness: &Self::Witness) -> Result<Self::Row, Self::Error>;
    fn factors<'a>(
        &self,
        witness: &'a Self::Witness,
        range: Range<usize>,
    ) -> impl Iterator<Item = (usize, Self::Factor)> + 'a;
    fn multiply(
        &mut self,
        target: &mut Self::Row,
        source: &Self::Row,
        factor: Self::Factor,
    ) -> Result<(), Self::Error>;

    fn commutations(
        &mut self,
        old: Vec<Self::Row>,
        incoming: &[Self::Row],
    ) -> Result<Self::Commuting, Self::Error>;
    fn eliminate(
        &mut self,
        space: &mut Self::Commuting,
        index: usize,
        measured: &Self::Row,
    ) -> Result<(), Self::Error>;
    fn quotient(
        &mut self,
        space: Self::Commuting,
        incoming: Vec<Self::Row>,
    ) -> Result<Vec<Self::Row>, Self::Error>;

    /// Witness columns use the elimination order (old, incoming). Replay
    /// incoming first for the phase, markers and first available center.
    fn product(
        &mut self,
        witness: &Self::Witness,
        old: &[Self::Row],
        incoming: &[Self::Row],
    ) -> Result<Self::Row, Self::Error> {
        let mut product = self.identity(witness)?;
        for (start, rows) in [(old.len(), incoming), (0, old)] {
            for (index, factor) in self.factors(witness, start..start + rows.len()) {
                self.multiply(&mut product, &rows[index - start], factor)?;
            }
        }
        Ok(product)
    }

    fn transition(
        &mut self,
        old: Vec<Self::Row>,
        incoming: Vec<Self::Row>,
    ) -> Result<Transition<Self::Row>, Self::Error> {
        // A mixed kernel basis can hide a dependency confined to one side.
        self.check_incoming(&incoming)?;
        let relations = self.checked_kernel(&old, &incoming)?;
        let mut checks = Vec::with_capacity(relations.len());
        for witness in relations {
            checks.push(self.product(&witness, &old, &incoming)?);
        }

        // Each measurement removes the anticommuting direction. Only the
        // quotient of the survivors by the measured span remains latent.
        let mut space = self.commutations(old, &incoming)?;
        for (index, measured) in incoming.iter().enumerate() {
            self.eliminate(&mut space, index, measured)?;
        }
        let latent = self.quotient(space, incoming)?;
        Ok(Transition { checks, latent })
    }
}
