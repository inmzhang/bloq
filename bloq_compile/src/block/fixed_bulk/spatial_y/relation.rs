//! Symbolic syndrome measurements on the cap. Ignoring a cube measurement
//! dephases its support.
use crate::FxMap;
use bloq_circuit::{Flow, PauliMap};
use bloq_graph::{CancellationToken, ComputationCancelled, Pauli};
use glam::IVec2;
use smallvec::SmallVec;
use std::collections::BTreeSet;

#[derive(Clone, Default)]
pub(super) struct Parity {
    pub(super) ids: BTreeSet<u32>,
    pub(super) negative: bool,
}

impl Parity {
    pub(super) fn record(id: u32) -> Self {
        Self {
            ids: [id].into(),
            negative: false,
        }
    }

    pub(super) fn toggle(&mut self, id: u32) {
        if !self.ids.insert(id) {
            self.ids.remove(&id);
        }
    }

    pub(super) fn xor(&mut self, b: &Self) {
        self.negative ^= b.negative;
        for &v in &b.ids {
            self.toggle(v);
        }
    }

    pub(super) fn flow(self, center: IVec2) -> Flow {
        Flow::new(PauliMap::empty(), PauliMap::empty())
            .with_center(center)
            .with_measurements(self.ids)
            .with_sign(self.negative)
    }
}

/// The opening has d·w independent single-qubit rows. Storing only
/// occupied sites keeps its memory proportional to the area of the cap.
/// `phase` is the exponent of i, including intermediate non-Hermitian products.
#[derive(Clone)]
struct Row {
    support: PauliMap,
    phase: u8,
    value: Parity,
}

impl Row {
    fn new(support: PauliMap, value: Parity) -> Self {
        Self {
            support,
            phase: 0,
            value,
        }
    }

    fn mul(&mut self, other: &Self) {
        self.phase = (self.phase + other.phase + self.support.product_phase(&other.support)) % 4;
        self.support = &self.support ^ &other.support;
        self.value.xor(&other.value);
    }

    // Column-major site order, X pivot before Z at a common site.
    fn pivot(&self) -> Option<Pivot> {
        self.support
            .iter()
            .next()
            .map(|(site, &b)| (site.x, site.y, !(b & Pauli::X)))
    }

    fn reduce(
        &mut self,
        pivots: &Pivots,
        token: Option<&CancellationToken>,
    ) -> Result<Option<Pivot>, ComputationCancelled> {
        while let Some(i) = self.pivot() {
            if let Some(token) = token {
                token.check()?;
            }
            let Some(row) = pivots.get(&i) else {
                return Ok(Some(i));
            };
            self.mul(row);
        }
        Ok(None)
    }
}

type Pivot = (i32, i32, bool);
type Pivots = FxMap<Pivot, Row>;
type Indices = SmallVec<[usize; 4]>;

pub(super) struct Relations<'a> {
    rows: Vec<Row>,
    /// Only rows on a measured site can anticommute or match the check.
    incident: FxMap<IVec2, Indices>,
    /// Echelon form of rows[..reduced]. Appending a row preserves this
    /// prefix. Replacing, dephasing or reordering rows invalidates it.
    pivots: Pivots,
    reduced: usize,
    cancellation: Option<&'a CancellationToken>,
}

impl<'a> Relations<'a> {
    pub(super) fn new(cancellation: Option<&'a CancellationToken>) -> Self {
        Self {
            rows: Vec::new(),
            incident: FxMap::default(),
            pivots: Pivots::default(),
            reduced: 0,
            cancellation,
        }
    }

    pub(super) fn check(&self) -> Result<(), ComputationCancelled> {
        if let Some(token) = self.cancellation {
            token.check()?;
        }
        Ok(())
    }

    fn invalidate(&mut self) {
        self.pivots.clear();
        self.reduced = 0;
    }

    fn index(&mut self, i: usize) {
        for (&site, _) in &self.rows[i].support {
            self.incident.entry(site).or_default().push(i);
        }
    }

    fn unindex(&mut self, i: usize) {
        for (site, _) in &self.rows[i].support {
            self.incident
                .get_mut(site)
                .expect("indexed row")
                .retain(|&mut row| row != i);
        }
    }

    fn push(&mut self, row: Row) {
        let i = self.rows.len();
        self.rows.push(row);
        self.index(i);
    }

    pub(super) fn assume(&mut self, terms: impl IntoIterator<Item = (IVec2, Pauli)>) {
        self.push(Row::new(
            PauliMap::from_unique_entries(terms),
            Parity::default(),
        ));
    }

    pub(super) fn dephase(&mut self, p: &PauliMap) -> Result<bool, ComputationCancelled> {
        self.check()?;
        // A pair anticommutes when an odd number of shared sites do.
        let mut conflicts = Indices::new();
        for (site, &basis) in p {
            if let Some(indices) = self.incident.get(site) {
                for &i in indices {
                    if basis.anticommutes(*self.rows[i].support.get(site).expect("indexed site")) {
                        if let Some(j) = conflicts.iter().position(|&row| row == i) {
                            conflicts.swap_remove(j);
                        } else {
                            conflicts.push(i);
                        }
                    }
                }
            }
        }
        // Preserve the first anticommuting row as the elimination pivot
        // regardless of the traversal order of the sparse index.
        let Some(&first) = conflicts.iter().min() else {
            return Ok(false);
        };
        self.invalidate();
        for i in conflicts {
            if i != first {
                self.check()?;
                self.unindex(i);
                let (before, after) = self.rows.split_at_mut(i);
                after[0].mul(&before[first]);
                self.index(i);
            }
        }
        self.unindex(first);
        let last = self.rows.len() - 1;
        if first != last {
            self.unindex(last);
        }
        self.rows.swap_remove(first);
        if first != last {
            self.index(first);
        }
        Ok(true)
    }

    fn insert_independent(&mut self, mut candidate: Row) -> Result<bool, ComputationCancelled> {
        let Some(pivot) = candidate.reduce(&self.pivots, self.cancellation)? else {
            return Ok(false);
        };
        self.pivots.insert(pivot, candidate);
        Ok(true)
    }

    pub(super) fn resolve(&mut self, p: PauliMap) -> Result<Option<Parity>, ComputationCancelled> {
        while self.reduced < self.rows.len() {
            self.insert_independent(self.rows[self.reduced].clone())?;
            self.reduced += 1;
        }
        let mut row = Row::new(p, Parity::default());
        if row.reduce(&self.pivots, self.cancellation)?.is_some() || !row.phase.is_multiple_of(2) {
            return Ok(None);
        }
        row.value.negative ^= row.phase == 2;
        Ok(Some(row.value))
    }

    /// Prefer this round's checks over products of older readouts.
    /// Keep the measured generators independent so an incompatible
    /// projection can remove one row by stabilizer elimination.
    pub(super) fn refresh(&mut self) -> Result<(), ComputationCancelled> {
        self.check()?;
        self.invalidate();
        self.incident.clear();
        self.rows
            .sort_by_key(|r| std::cmp::Reverse(r.value.ids.last().copied()));
        for row in std::mem::take(&mut self.rows) {
            if self.insert_independent(row.clone())? {
                self.push(row);
            }
        }
        self.reduced = self.rows.len();
        Ok(())
    }

    pub(super) fn measure(
        &mut self,
        p: PauliMap,
        value: Parity,
    ) -> Result<Option<Parity>, ComputationCancelled> {
        self.check()?;
        let existing = p
            .representative_coord()
            .and_then(|site| self.incident.get(&site))
            .and_then(|indices| {
                indices
                    .iter()
                    .copied()
                    .filter(|&i| self.rows[i].support == p)
                    .min()
            });
        if let Some(i) = existing {
            self.invalidate();
            let mut old = std::mem::replace(&mut self.rows[i], Row::new(p, value));
            old.value.negative ^= old.phase != 0;
            old.value.xor(&self.rows[i].value);
            return Ok(Some(old.value));
        }

        let mut detector = if self.dephase(&p)? {
            None
        } else {
            self.resolve(p.clone())?
        };
        if let Some(d) = &mut detector {
            d.xor(&value);
        }
        self.push(Row::new(p, value));
        Ok(detector)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projections_update_signed_parity_and_prefer_recent_checks() {
        let pair = |p| PauliMap::from_unique_entries([(IVec2::ZERO, p), (IVec2::X, p)]);
        let x = |site| PauliMap::from_unique_entries([(site, Pauli::X)]);
        let mut rel = Relations::new(None);
        // XX and ZZ commute, with XX·ZZ = -YY.
        for (id, p) in [(0, Pauli::X), (1, Pauli::Z)] {
            assert!(rel.measure(pair(p), Parity::record(id)).unwrap().is_none());
        }
        let yy = rel.resolve(pair(Pauli::Y)).unwrap().unwrap();
        assert_eq!(yy.ids, [0, 1].into());
        assert!(yy.negative);

        // Projecting X on either site destroys ZZ. Measuring the other
        // site now closes a detector against the original XX.
        assert!(
            rel.measure(x(IVec2::X), Parity::record(2))
                .unwrap()
                .is_none()
        );
        assert!(rel.resolve(pair(Pauli::Y)).unwrap().is_none());
        let detector = rel
            .measure(x(IVec2::ZERO), Parity::record(3))
            .unwrap()
            .unwrap();
        assert_eq!(detector.ids, [0, 2, 3].into());
        rel.refresh().unwrap();
        let xx = rel.resolve(pair(Pauli::X)).unwrap().unwrap();
        assert_eq!(xx.ids, [2, 3].into());
        assert!(!xx.negative);

        rel.measure(x(IVec2::ZERO), Parity::record(4)).unwrap();
        let updated = rel.resolve(pair(Pauli::X)).unwrap().unwrap();
        assert_eq!(updated.ids, [2, 4].into());
    }

    #[test]
    fn elimination_observes_cancellation() {
        let token = CancellationToken::new();
        let mut rel = Relations::new(Some(&token));
        rel.assume([(IVec2::ZERO, Pauli::X)]);
        token.cancel();
        let x = PauliMap::from_unique_entries([(IVec2::ZERO, Pauli::X)]);
        assert!(matches!(rel.resolve(x), Err(ComputationCancelled)));
    }
}
