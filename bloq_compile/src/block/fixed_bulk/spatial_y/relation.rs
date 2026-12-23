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
}

type Pivot = (i32, i32, bool);
type Indices = SmallVec<[usize; 4]>;

/// Each pivot belongs to the original generator that introduced it. Its
/// elimination uses only earlier generators. Preserve that priority even on
/// swap-removal, since dependent checks can have different record parities.
#[derive(Default)]
struct Reduction {
    pivot: Option<Pivot>,
    inputs: Indices,
    users: Indices,
}

#[derive(Default)]
struct Tableau {
    pivots: FxMap<Pivot, (usize, Row)>,
    reductions: Vec<Reduction>,
    dirty: BTreeSet<usize>,
}

impl Tableau {
    /// Invalidate just the reductions that used this generator, including
    /// dependent checks that may now supply a pivot of their own.
    fn changed(&mut self, index: usize) {
        let mut stack = Indices::from_slice(&[index]);
        while let Some(i) = stack.pop() {
            if !self.dirty.insert(i) {
                continue;
            }
            let reduction = std::mem::take(&mut self.reductions[i]);
            if let Some(p) = reduction.pivot {
                self.pivots.remove(&p);
            }
            for input in reduction.inputs {
                self.reductions[input].users.retain(|&mut user| user != i);
            }
            stack.extend(reduction.users);
        }
    }

    fn pop(&mut self) {
        let last = self.reductions.len() - 1;
        self.changed(last);
        self.dirty.remove(&last);
        self.reductions.pop();
    }

    /// Insert in original row order. If a repaired row acquires a pivot
    /// owned by a later row, that row and its users must be repaired too.
    fn insert(
        &mut self,
        index: usize,
        mut row: Row,
        token: Option<&CancellationToken>,
    ) -> Result<bool, ComputationCancelled> {
        let mut inputs = Indices::new();
        while let Some(p) = row.pivot() {
            if let Some(token) = token {
                token.check()?;
            }
            if let Some(&(owner, ref pivot)) = self.pivots.get(&p) {
                if owner < index {
                    row.mul(pivot);
                    inputs.push(owner);
                    continue;
                }
                self.changed(owner);
            }
            self.pivots.insert(p, (index, row));
            self.reductions[index].pivot = Some(p);
            break;
        }
        for &input in &inputs {
            self.reductions[input].users.push(index);
        }
        self.reductions[index].inputs = inputs;
        Ok(self.reductions[index].pivot.is_some())
    }

    fn repair(
        &mut self,
        rows: &[Row],
        token: Option<&CancellationToken>,
    ) -> Result<(), ComputationCancelled> {
        while let Some(index) = self.dirty.pop_first() {
            self.insert(index, rows[index].clone(), token)?;
        }
        Ok(())
    }
}

pub(super) struct Relations<'a> {
    rows: Vec<Row>,
    /// Only rows on a measured site can anticommute or match the check.
    incident: FxMap<IVec2, Indices>,
    tableau: Tableau,
    cancellation: Option<&'a CancellationToken>,
}

impl<'a> Relations<'a> {
    pub(super) fn new(cancellation: Option<&'a CancellationToken>) -> Self {
        Self {
            rows: Vec::new(),
            incident: FxMap::default(),
            tableau: Tableau::default(),
            cancellation,
        }
    }

    pub(super) fn check(&self) -> Result<(), ComputationCancelled> {
        if let Some(token) = self.cancellation {
            token.check()?;
        }
        Ok(())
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
        self.tableau.reductions.push(Reduction::default());
        self.tableau.dirty.insert(i);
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
        self.tableau.changed(first);
        for i in conflicts {
            if i != first {
                self.check()?;
                self.tableau.changed(i);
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
        self.tableau.pop();
        self.rows.swap_remove(first);
        if first != last {
            self.index(first);
        }
        Ok(true)
    }

    pub(super) fn resolve(&mut self, p: PauliMap) -> Result<Option<Parity>, ComputationCancelled> {
        self.tableau.repair(&self.rows, self.cancellation)?;
        let mut row = Row::new(p, Parity::default());
        while let Some(pivot) = row.pivot() {
            self.check()?;
            let Some((_, reducer)) = self.tableau.pivots.get(&pivot) else {
                return Ok(None);
            };
            row.mul(reducer);
        }
        if !row.phase.is_multiple_of(2) {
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
        // This is the only time all priorities change together.
        self.tableau.pivots.clear();
        self.tableau.reductions.clear();
        self.tableau.dirty.clear();
        self.incident.clear();
        self.rows
            .sort_by_key(|r| std::cmp::Reverse(r.value.ids.last().copied()));
        let mut retained = 0;
        for i in 0..self.rows.len() {
            self.tableau.reductions.push(Reduction::default());
            if self
                .tableau
                .insert(retained, self.rows[i].clone(), self.cancellation)?
            {
                self.rows.swap(retained, i);
                self.index(retained);
                retained += 1;
            } else {
                self.tableau.pop();
            }
        }
        self.rows.truncate(retained);
        Ok(())
    }

    pub(super) fn measure(
        &mut self,
        p: PauliMap,
        value: Parity,
    ) -> Result<Option<Parity>, ComputationCancelled> {
        self.measure_with_prediction(p, value, None)
    }

    /// A local stabilizer identity may already supply the detector.
    /// Still record the projection in the same generator slot.
    pub(super) fn measure_with_prediction(
        &mut self,
        p: PauliMap,
        value: Parity,
        predicted: Option<Parity>,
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
            self.tableau.changed(i);
            let mut old = std::mem::replace(&mut self.rows[i], Row::new(p, value));
            old.value.negative ^= old.phase != 0;
            old.value.xor(&self.rows[i].value);
            return Ok(Some(predicted.unwrap_or(old.value)));
        }

        let mut detector = if self.dephase(&p)? {
            None
        } else {
            if let Some(detector) = predicted {
                self.push(Row::new(p, value));
                return Ok(Some(detector));
            }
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
    fn incremental_pivots_match_fresh_elimination_after_replacements_and_swaps() {
        let mut rel = Relations::new(None);
        let point = |x| IVec2::new(x, 0);
        for x in 0..8 {
            rel.assume([(point(x), Pauli::X)]);
        }
        for id in 0..80 {
            let x = (id * 5 % 7) as i32;
            let basis = [Pauli::X, Pauli::Z, Pauli::Y][id as usize % 3];
            let pair = PauliMap::from_unique_entries([(point(x), basis), (point(x + 1), basis)]);
            rel.measure(pair.clone(), Parity::record(id)).unwrap();
            if id % 5 == 0 {
                rel.dephase(&PauliMap::from_unique_entries([(point(x), Pauli::Y)]))
                    .unwrap();
            }
            if id % 13 == 0 {
                rel.refresh().unwrap();
            }

            let mut fresh = Relations::new(None);
            for row in &rel.rows {
                fresh.push(row.clone());
            }
            for query in std::iter::once(pair).chain(
                rel.rows
                    .iter()
                    .map(|r| r.support.clone())
                    .collect::<Vec<_>>(),
            ) {
                let parity = |r: &mut Relations| {
                    r.resolve(query.clone())
                        .unwrap()
                        .map(|v| (v.ids, v.negative))
                };
                assert_eq!(parity(&mut rel), parity(&mut fresh), "round {id}, {query}");
            }
        }
    }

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
}
