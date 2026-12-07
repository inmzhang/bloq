//! Symbolic syndrome measurements on the cap. Ignoring a cube measurement
//! dephases its support. A selected cube readout additionally updates the
//! reference Pauli that transports the spatial gateway.
use bloq_circuit::{Flow, PauliMap};
use bloq_graph::{Pauli, PauliString, PhasedPauliString};
use glam::IVec2;
use std::collections::{BTreeMap, BTreeSet};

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
#[derive(Clone)]
struct Row {
    p: PhasedPauliString,
    v: Parity,
}
impl Row {
    fn mul(&mut self, other: &Self) {
        self.p.multiply_assign(&other.p);
        self.v.xor(&other.v);
    }
    fn pivot(&self) -> Option<usize> {
        self.p
            .paulis
            .iter_support()
            .next()
            .map(|(i, b)| 2 * i + usize::from(!(b & Pauli::X)))
    }
}
pub(super) struct Relations {
    width: usize,
    rows: Vec<Row>,
}
impl Relations {
    pub(super) fn new(width: usize) -> Self {
        Self {
            width,
            rows: Vec::new(),
        }
    }
    pub(super) fn pauli(
        &self,
        terms: impl IntoIterator<Item = (usize, Pauli)>,
    ) -> PhasedPauliString {
        PhasedPauliString::positive(PauliString::from_terms(self.width, terms))
    }
    pub(super) fn assume(&mut self, terms: impl IntoIterator<Item = (usize, Pauli)>) {
        let p = self.pauli(terms);
        self.rows.push(Row {
            p,
            v: Parity::default(),
        });
    }
    fn dephase(&mut self, p: &PhasedPauliString) -> bool {
        let Some(i) = self
            .rows
            .iter()
            .position(|r| !r.p.paulis.commutes_with(&p.paulis))
        else {
            return false;
        };
        let pivot = self.rows.swap_remove(i);
        for row in &mut self.rows {
            if !row.p.paulis.commutes_with(&p.paulis) {
                row.mul(&pivot);
            }
        }
        true
    }
    pub(super) fn forget(&mut self, p: PhasedPauliString, selected: bool, reference: usize) {
        self.dephase(&p);
        if selected {
            for row in &mut self.rows {
                if row.p.paulis.get(reference) != Pauli::I {
                    row.p.multiply_assign(&p);
                }
            }
        }
    }
    /// Reduce `row` against `pivots`; returns the new leading pivot index if
    /// `row` is linearly independent of the current basis.
    fn reduce_with_pivots(pivots: &BTreeMap<usize, Row>, row: &mut Row) -> Option<usize> {
        while let Some(i) = row.pivot() {
            if let Some(q) = pivots.get(&i) {
                row.mul(q);
            } else {
                return Some(i);
            }
        }
        None
    }

    pub(super) fn resolve(&self, p: &PhasedPauliString) -> Option<Parity> {
        let mut pivots = BTreeMap::<usize, Row>::new();
        for r in &self.rows {
            let mut v = r.clone();
            if let Some(i) = Self::reduce_with_pivots(&pivots, &mut v) {
                pivots.insert(i, v);
            }
        }
        let mut r = Row {
            p: p.clone(),
            v: Parity::default(),
        };
        if Self::reduce_with_pivots(&pivots, &mut r).is_some() {
            return None;
        }
        r.v.negative ^= r.p.hermitian_sign()?;
        Some(r.v)
    }
    /// Prefer the checks from this round over products of older readouts.
    /// Keep the measured generators independent so that a later, incompatible
    /// projection can remove one row by standard stabilizer elimination.
    pub(super) fn refresh(&mut self) {
        self.rows
            .sort_by_key(|r| std::cmp::Reverse(r.v.ids.last().copied()));
        let mut pivots = BTreeMap::<usize, Row>::new();
        self.rows.retain(|r| {
            let mut v = r.clone();
            if let Some(i) = Self::reduce_with_pivots(&pivots, &mut v) {
                pivots.insert(i, v);
                true
            } else {
                false
            }
        });
    }
    pub(super) fn measure(&mut self, p: PhasedPauliString, value: Parity) -> Option<Parity> {
        if let Some(row) = self.rows.iter_mut().find(|r| r.p.paulis == p.paulis) {
            let mut d = row.v.clone();
            d.negative ^= row.p.phase() != p.phase();
            d.xor(&value);
            *row = Row { p, v: value };
            return Some(d);
        }
        if !self.dephase(&p)
            && let Some(mut d) = self.resolve(&p)
        {
            d.xor(&value);
            self.rows.push(Row { p, v: value });
            return Some(d);
        }
        self.rows.push(Row { p, v: value });
        None
    }
}
