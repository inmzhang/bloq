//! Packed stabilizer rows for the general concrete transition. Exact
//! matches stay in the parent module and never construct this basis.
use super::{CompletedFlow, FlowAlgebra, OpenFlow};
use crate::{FlowError, FlowMarker, PauliMap};
use glam::IVec2;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

type Row<M> = (PauliMap, OpenFlow<M>);

pub(super) struct Concrete<M> {
    basis: FxHashMap<PauliPivot, Row<M>>,
}

impl<M> Concrete<M> {
    pub(super) fn new() -> Self {
        Self {
            basis: FxHashMap::default(),
        }
    }
}

pub(super) struct Commutations<M> {
    old: Vec<Row<M>>,
    columns: Vec<Vec<u64>>,
}

impl<M: Copy> FlowAlgebra for Concrete<M> {
    type Row = Row<M>;
    type Error = FlowError;
    type Witness = Vec<u64>;
    type Factor = ();
    type Commuting = Commutations<M>;

    fn check_incoming(&mut self, incoming: &[Row<M>]) -> Result<(), FlowError> {
        for (measured, flow) in incoming {
            let mut measured = measured.clone();
            let mut flow = flow.clone();
            reduce_pauli_flow(&mut measured, &mut flow, &self.basis)?;
            let pivot = pauli_pivot(&measured).ok_or_else(|| {
                FlowError::Composition(
                    "incoming flow boundaries are not independent generators".into(),
                )
            })?;
            self.basis.insert(pivot, (measured, flow));
        }
        Ok(())
    }

    fn checked_kernel(
        &mut self,
        old: &[Row<M>],
        incoming: &[Row<M>],
    ) -> Result<Vec<Vec<u64>>, FlowError> {
        let generators = old
            .iter()
            .chain(incoming)
            .map(|(map, _)| map)
            .collect::<Vec<_>>();
        pauli_dependencies(&generators)
            .into_iter()
            .map(|(index, mask)| {
                if index < old.len() {
                    return Err(FlowError::Composition(
                        "open flow boundaries are not independent generators".into(),
                    ));
                }
                Ok(mask)
            })
            .collect()
    }

    fn identity(&mut self, _: &Self::Witness) -> Result<Row<M>, FlowError> {
        Ok((PauliMap::empty(), empty_open_flow()))
    }

    fn factors<'a>(
        &self,
        mask: &'a Self::Witness,
        range: std::ops::Range<usize>,
    ) -> impl Iterator<Item = (usize, ())> + 'a {
        range.filter_map(move |i| (mask[i / 64] & (1 << (i % 64)) != 0).then_some((i, ())))
    }

    fn multiply(&mut self, target: &mut Row<M>, source: &Row<M>, (): ()) -> Result<(), FlowError> {
        multiply_pauli_flow(&mut target.0, &mut target.1, &source.0, &source.1)
    }

    fn commutations(
        &mut self,
        old: Vec<Row<M>>,
        incoming: &[Row<M>],
    ) -> Result<Self::Commuting, FlowError> {
        let columns = pauli_commutation_columns(
            old.iter().map(|(map, _)| map),
            incoming.iter().map(|(map, _)| map),
        );
        Ok(Commutations { old, columns })
    }

    fn eliminate(
        &mut self,
        space: &mut Self::Commuting,
        index: usize,
        _: &Row<M>,
    ) -> Result<(), FlowError> {
        let Commutations { old, columns } = space;
        let mut targets = std::mem::take(&mut columns[index]);
        let Some(pivot) = first_set_bit(&targets) else {
            return Ok(());
        };
        let last = old.len() - 1;
        let pivot_row = old.swap_remove(pivot);
        swap_remove_bit(&mut targets, pivot, last);
        for (word, &bits) in targets.iter().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                let target = word * 64 + bits.trailing_zeros() as usize;
                self.multiply(&mut old[target], &pivot_row, ())?;
                bits &= bits - 1;
            }
        }
        // Bilinearity lets us update the remaining columns without
        // recomputing the Pauli commutators.
        for column in &mut columns[index + 1..] {
            let anticommutes = column[pivot / 64] & (1 << (pivot % 64)) != 0;
            swap_remove_bit(column, pivot, last);
            if anticommutes {
                xor_words(column, &targets);
            }
        }
        Ok(())
    }

    fn quotient(
        &mut self,
        space: Self::Commuting,
        _: Vec<Row<M>>,
    ) -> Result<Vec<Row<M>>, FlowError> {
        let mut latent = Vec::new();
        for (mut known, mut flow) in space.old {
            reduce_pauli_flow(&mut known, &mut flow, &self.basis)?;
            if let Some(pivot) = pauli_pivot(&known) {
                self.basis.insert(pivot, (known.clone(), flow.clone()));
                latent.push((known, flow));
            }
        }
        Ok(latent)
    }
}

type PauliPivot = (i32, i32, u8);

fn pauli_pivot(map: &PauliMap) -> Option<PauliPivot> {
    map.iter().next_back().map(|(coord, pauli)| {
        let component = if *pauli & crate::Pauli::Z { 2 } else { 1 };
        (coord.x, coord.y, component)
    })
}

// Row XOR can only introduce bits below its pivot. Retained higher bits
// never need revisiting, so walk present bits instead of scanning every basis row.
fn pauli_pivot_before(map: &PauliMap, before: PauliPivot) -> Option<PauliPivot> {
    let maximum = pauli_pivot(map)?;
    if maximum < before {
        return Some(maximum);
    }
    let (x, y, component) = before;
    let coord = IVec2::new(x, y);
    if component == 2
        && map
            .get(&coord)
            .is_some_and(|pauli| *pauli & crate::Pauli::X)
    {
        return Some((x, y, 1));
    }
    map.entry_before(coord).map(|(coord, pauli)| {
        (
            coord.x,
            coord.y,
            if pauli & crate::Pauli::Z { 2 } else { 1 },
        )
    })
}

#[cfg(test)]
fn has_pauli_pivot(map: &PauliMap, pivot: PauliPivot) -> bool {
    let (x, y, component) = pivot;
    map.get(&IVec2::new(x, y)).is_some_and(|pauli| {
        *pauli
            & if component == 2 {
                crate::Pauli::Z
            } else {
                crate::Pauli::X
            }
    })
}

/// Columns name incoming measurements; each bit names an old generator.
/// Construct only shared-coordinate pairs instead of testing every row pair.
pub(super) fn pauli_commutation_columns<'a>(
    known: impl ExactSizeIterator<Item = &'a PauliMap>,
    measured: impl Iterator<Item = &'a PauliMap>,
) -> Vec<Vec<u64>> {
    let words = known.len().div_ceil(64);
    let mut sites: FxHashMap<IVec2, SmallVec<(usize, crate::Pauli), 4>> = FxHashMap::default();
    for (index, map) in known.enumerate() {
        for (&coord, &pauli) in map {
            sites.entry(coord).or_default().push((index, pauli));
        }
    }
    measured
        .map(|map| {
            let mut column = vec![0; words];
            for (coord, &pauli) in map {
                for &(index, other) in sites.get(coord).into_iter().flatten() {
                    if pauli.anticommutes(other) {
                        column[index / 64] ^= 1 << (index % 64);
                    }
                }
            }
            column
        })
        .collect()
}

pub(super) fn swap_remove_bit(words: &mut [u64], index: usize, last: usize) {
    let value = (words[last / 64] >> (last % 64)) & 1;
    words[index / 64] = (words[index / 64] & !(1 << (index % 64))) | (value << (index % 64));
    words[last / 64] &= !(1 << (last % 64));
}

fn reduce_pauli_flow<M: Copy>(
    value: &mut PauliMap,
    flow: &mut OpenFlow<M>,
    basis: &FxHashMap<PauliPivot, (PauliMap, OpenFlow<M>)>,
) -> Result<(), FlowError> {
    let mut pivot = pauli_pivot(value);
    while let Some(current) = pivot {
        if let Some((row, row_flow)) = basis.get(&current) {
            multiply_pauli_flow(value, flow, row, row_flow)?;
        }
        pivot = pauli_pivot_before(value, current);
    }
    Ok(())
}

fn multiply_pauli_flow<M: Copy>(
    target: &mut PauliMap,
    flow: &mut OpenFlow<M>,
    source: &PauliMap,
    source_flow: &OpenFlow<M>,
) -> Result<(), FlowError> {
    let phase = target.product_phase(source);
    if !phase.is_multiple_of(2) {
        return Err(FlowError::Composition(
            "stabilizer-span products require commuting boundaries".into(),
        ));
    }
    flow.payload.sign ^= phase == 2;
    *target = &*target ^ source;
    xor_open_flow(flow, source_flow)
}

pub(super) fn first_set_bit(words: &[u64]) -> Option<usize> {
    words
        .iter()
        .enumerate()
        .find_map(|(word, &bits)| (bits != 0).then(|| word * 64 + bits.trailing_zeros() as usize))
}

pub(super) fn xor_words(target: &mut [u64], source: &[u64]) {
    for (target, source) in target.iter_mut().zip(source) {
        *target ^= source;
    }
}

#[cfg(test)]
fn xor_bits(target: &mut [bool], source: &[bool]) {
    for (target, source) in target.iter_mut().zip(source) {
        *target ^= source;
    }
}

pub(super) fn pauli_dependencies(generators: &[&PauliMap]) -> Vec<(usize, Vec<u64>)> {
    let mut basis: FxHashMap<PauliPivot, (PauliMap, Vec<u64>)> = FxHashMap::default();
    let mut dependencies = Vec::new();
    for (index, generator) in generators.iter().enumerate() {
        let mut value = (*generator).clone();
        let mut mask = vec![0; generators.len().div_ceil(64)];
        mask[index / 64] = 1 << (index % 64);
        let mut pivot = pauli_pivot(&value);
        while let Some(current) = pivot {
            if let Some((row, row_mask)) = basis.get(&current) {
                value = &value ^ row;
                xor_words(&mut mask, row_mask);
            }
            pivot = pauli_pivot_before(&value, current);
        }
        if let Some(pivot) = pauli_pivot(&value) {
            basis.insert(pivot, (value, mask));
        } else {
            dependencies.push((index, mask));
        }
    }
    dependencies
}

#[cfg(test)]
pub(super) fn eager_pauli_dependencies(generators: &[&PauliMap]) -> Vec<(usize, Vec<bool>)> {
    let mut basis: Vec<(PauliPivot, PauliMap, Vec<bool>)> = Vec::new();
    let mut dependencies = Vec::new();
    for (index, generator) in generators.iter().enumerate() {
        let mut value = (*generator).clone();
        let mut mask = vec![false; generators.len()];
        mask[index] = true;
        let start = pauli_pivot(&value).map_or(basis.len(), |maximum| {
            basis.partition_point(|(pivot, _, _)| *pivot > maximum)
        });
        for (pivot, row, row_mask) in &basis[start..] {
            if has_pauli_pivot(&value, *pivot) {
                value = &value ^ row;
                xor_bits(&mut mask, row_mask);
                if value.is_empty() {
                    break;
                }
            }
        }
        if let Some(pivot) = pauli_pivot(&value) {
            let index = basis.partition_point(|(existing, _, _)| *existing > pivot);
            basis.insert(index, (pivot, value, mask));
        } else {
            dependencies.push((index, mask));
        }
    }
    dependencies
}

fn empty_open_flow<M>() -> OpenFlow<M> {
    OpenFlow {
        payload: CompletedFlow {
            measurements: SmallVec::new(),
            sign: false,
            center: None,
            marker: FlowMarker::Detector,
        },
        origin_start: None,
    }
}

fn xor_open_flow<M: Copy>(target: &mut OpenFlow<M>, source: &OpenFlow<M>) -> Result<(), FlowError> {
    target
        .payload
        .measurements
        .extend_from_slice_copy(&source.payload.measurements);
    target.payload.fuse_labels(
        &source.payload,
        "stabilizer-span transition mixes discard and restart components",
    )?;
    if let Some(source_origin) = source.origin_start.as_deref() {
        target.origin_start = match target.origin_start.take() {
            Some(mut target_origin) => {
                let phase = target_origin.product_phase(source_origin);
                if !phase.is_multiple_of(2) {
                    return Err(FlowError::Composition(
                        "stabilizer-span products require commuting origin boundaries".into(),
                    ));
                }
                target.payload.sign ^= phase == 2;
                *target_origin = &*target_origin ^ source_origin;
                (!target_origin.is_empty()).then_some(target_origin)
            }
            None => Some(Box::new(source_origin.clone())),
        };
    }
    Ok(())
}

pub(super) fn pauli_map_cmp(a: &PauliMap, b: &PauliMap) -> std::cmp::Ordering {
    a.iter()
        .map(|(coord, pauli)| (coord.x, coord.y, *pauli as u8))
        .cmp(
            b.iter()
                .map(|(coord, pauli)| (coord.x, coord.y, *pauli as u8)),
        )
}
