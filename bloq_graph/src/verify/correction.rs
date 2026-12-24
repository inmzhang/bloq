//! Symbolic output-correction equations for logical verification.

use std::collections::{BTreeMap, BTreeSet};

use glam::IVec3;
use quizx::graph::{GraphLike, VType};
use quizx::params::{Parity, Var};
use quizx::phase::Phase;
use quizx::scalar::{Scalar4, Zero};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::zx::{CoeffFactorization, CoeffVec};
use crate::{
    Action, ActionNode, NodeKind, OutputCorrectionError, Pauli, PauliBasis, RuntimeStabilizerBasis,
    ZXGraph,
};

use super::parity::{phase_constant, phase_value};
use super::readouts::independent_readouts;
use super::replay::measurement_support;
use super::{
    MeasurementKey, QuizxGraph, VerifyLogicalError, replay_fills, solve_evolved_correction,
    stabilizer_supports_measurement,
};

/// The readout of every named record in `basis`, by name: a relation row
/// that reads the record's key and no other named key, preferring one that
/// avoids live outputs and then the earliest final layer. Unnamed records may
/// cross it; sampling compensates them. A crossing centre is the OR of its
/// arms, so every condition is linear in the arm components.
pub(super) fn named_readouts(
    basis: &RuntimeStabilizerBasis,
    records: &BTreeMap<String, MeasurementKey>,
) -> Result<BTreeMap<String, crate::Stabilizer>, VerifyLogicalError> {
    Ok(named_rows(basis, records)?
        .into_iter()
        .map(|(name, row)| (name, basis.zx_graph().materialize_stabilizer(row)))
        .collect())
}

fn named_rows(
    basis: &RuntimeStabilizerBasis,
    records: &BTreeMap<String, MeasurementKey>,
) -> Result<BTreeMap<String, crate::PauliString>, VerifyLogicalError> {
    if records.is_empty() {
        return Ok(BTreeMap::new());
    }
    let zx = basis.zx_graph();
    let components = records
        .iter()
        .map(|(name, key)| {
            (
                name.as_str(),
                key.components(zx).expect("record measurement site exists"),
            )
        })
        .collect::<Vec<_>>();
    let outputs = zx
        .nodes()
        .iter()
        .filter(|node| node.is_output_port(zx))
        .flat_map(|node| {
            let axes: &[Pauli] = if node.role == crate::PortRole::Multiplex {
                &[Pauli::X]
            } else {
                &[Pauli::X, Pauli::Z]
            };
            axes.iter().map(move |&axis| (node.id, axis))
        })
        .collect::<Vec<_>>();
    // Columns by layer, latest first; an edge belongs to its later endpoint.
    let mut layers = BTreeMap::<std::cmp::Reverse<i32>, Vec<(usize, Pauli)>>::new();
    let columns = zx
        .nodes()
        .iter()
        .map(|node| (node.id, node.pos.z))
        .chain(zx.edges().iter().map(|edge| {
            let z = zx.nodes()[edge.n1].pos.z.max(zx.nodes()[edge.n2].pos.z);
            (edge.id, z)
        }));
    for (column, z) in columns {
        layers
            .entry(std::cmp::Reverse(z))
            .or_default()
            .extend([(column, Pauli::X), (column, Pauli::Z)]);
    }
    // Ordinary named seams each project onto one linear coordinate. The
    // fallback also covers ORs of crossing arms and output-dependent names.
    if components.iter().all(|(_, axes)| axes.len() == 1)
        && let Some(rows) = independent_readouts(
            basis.generators(),
            &outputs,
            &components
                .iter()
                .map(|(_, axes)| axes[0])
                .collect::<Vec<_>>(),
            &layers,
        )
    {
        return Ok(records.keys().cloned().zip(rows).collect());
    }
    components
        .iter()
        .map(|(name, target)| {
            let others = components
                .iter()
                .filter(|(other, _)| other != name)
                .flat_map(|(_, components)| components.iter().copied())
                .collect::<Vec<_>>();
            [true, false]
                .into_iter()
                .find_map(|output_free| {
                    let mut constraints = others.clone();
                    if output_free {
                        constraints.extend(outputs.iter().copied());
                    }
                    earliest_reading_row(basis.generators(), &constraints, target, &layers)
                })
                .map(|row| ((*name).to_owned(), row))
                .ok_or_else(|| VerifyLogicalError::MeasurementPhaseUnavailable((*name).to_owned()))
        })
        .collect()
}

/// A row of the span of `rows` that avoids every constraint component and
/// carries some target component, with no support after the earliest layer
/// at which such a row exists.
fn earliest_reading_row(
    rows: &[crate::PauliString],
    constraints: &[(usize, Pauli)],
    target: &[(usize, Pauli)],
    layers: &BTreeMap<std::cmp::Reverse<i32>, Vec<(usize, Pauli)>>,
) -> Option<crate::PauliString> {
    let reads =
        |row: &crate::PauliString| target.iter().any(|&(column, axis)| row.get(column) & axis);
    let mut kernel = rows.to_vec();
    let restrict = |kernel: &mut Vec<crate::PauliString>, constraints: &[(usize, Pauli)]| {
        let pivots = crate::zx::gaussian_elimination_with_tracking(
            kernel,
            &mut [],
            constraints.iter().copied(),
            |row, &(column, axis)| row.get(column) & axis,
            None,
        );
        kernel.drain(..pivots);
    };
    restrict(&mut kernel, constraints);
    let mut best = kernel.iter().find(|row| reads(row))?.clone();
    for columns in layers.values() {
        restrict(&mut kernel, columns);
        match kernel.iter().find(|row| reads(row)) {
            Some(row) => best = row.clone(),
            None => break,
        }
    }
    Some(best)
}

#[derive(Debug, Clone)]
pub(super) struct InternalCorrection {
    measurement_vars: BTreeMap<MeasurementKey, Parity>,
    sampled: Vec<(MeasurementKey, Var)>,
    initial_basis: RuntimeStabilizerBasis,
    named_vars: BTreeMap<String, Var>,
    records: BTreeMap<String, MeasurementKey>,
}

pub(super) struct ResolvedCorrection {
    pub(super) basis: RuntimeStabilizerBasis,
    pub(super) phases: BTreeMap<MeasurementKey, Parity>,
}

/// Nonzero entries of each variable in the native phase assignment, in
/// stable key order. Toggling one variable cannot change another's entries.
fn phase_columns(phases: &BTreeMap<MeasurementKey, Parity>) -> FxHashMap<Var, Vec<usize>> {
    let mut columns = FxHashMap::<Var, Vec<usize>>::default();
    for (index, parity) in phases.values().enumerate() {
        for variable in parity.iter() {
            columns.entry(variable).or_default().push(index);
        }
    }
    columns
}

impl InternalCorrection {
    fn parity_columns(
        &self,
        surfaces: &[crate::Stabilizer],
        phases: &BTreeMap<MeasurementKey, Parity>,
    ) -> Vec<CoeffVec> {
        self.sampled_vars()
            .map(|variable| {
                let mut column = CoeffVec::zeros(surfaces.len());
                for (row, surface) in surfaces.iter().enumerate() {
                    column.set_bit(
                        row,
                        phases
                            .iter()
                            .filter(|(_, parity)| parity.iter().any(|value| value == variable))
                            .fold(false, |odd, (key, _)| {
                                odd ^ stabilizer_supports_measurement(surface, key)
                            }),
                    );
                }
                column
            })
            .collect()
    }
    pub(super) fn new(
        zx: &ZXGraph,
        named_phases: &BTreeMap<MeasurementKey, Parity>,
        named_vars: &BTreeMap<String, Var>,
        records: BTreeMap<String, MeasurementKey>,
        next_var: &mut usize,
    ) -> Result<Self, VerifyLogicalError> {
        let keys = measurement_keys(zx);
        let mut measurement_vars = named_phases.clone();
        let mut occupied = named_phases
            .keys()
            .filter_map(|key| match key {
                MeasurementKey::Node { pos, .. } => Some(*pos),
                MeasurementKey::Edge { .. } => None,
            })
            .collect::<FxHashSet<_>>();
        let mut sampled = Vec::new();
        for key in keys {
            if measurement_vars.contains_key(&key)
                || matches!(&key, MeasurementKey::Node { pos, .. } if !occupied.insert(*pos))
            {
                continue;
            }
            let variable = fresh_var(next_var)?;
            measurement_vars.insert(key.clone(), Parity::single(variable));
            sampled.push((key, variable));
        }

        let initial_basis = RuntimeStabilizerBasis::from_zx_graph(zx.clone())
            .map_err(|source| VerifyLogicalError::RuntimeBasisInitializationFailed { source })?;
        if !sampled.is_empty() && !named_vars.is_empty() {
            // A free native phase can cross a named row. Compensate through the
            // same right-inverse that realizes named outcomes, so the action still
            // reads its supplied outcome after unnamed measurements are sampled.
            // Fresh anonymous variables are distinct and increasing. Add
            // their entire XOR once per affected phase.
            let query = measurement_support(zx, sampled.iter().map(|(key, _)| key));
            let slots = phase_columns(&measurement_vars);
            let mut phases = measurement_vars.values_mut().collect::<Vec<_>>();
            for (name, row) in named_rows(&initial_basis, &records)? {
                let Some(indices) = slots.get(&named_vars[&name]) else {
                    continue;
                };
                let support = query(row);
                if support.is_zero() {
                    continue;
                }
                let delta = Parity::new(
                    support
                        .iter_ones()
                        .map(|i| sampled[i].1)
                        .collect::<Vec<_>>(),
                    false,
                );
                for &index in indices {
                    *phases[index] = &*phases[index] + &delta;
                }
            }
        }
        Ok(Self {
            measurement_vars,
            sampled,
            initial_basis,
            named_vars: named_vars.clone(),
            records,
        })
    }

    pub(super) fn measurement_vars(&self) -> &BTreeMap<MeasurementKey, Parity> {
        &self.measurement_vars
    }

    pub(super) fn sampled_vars(&self) -> impl Iterator<Item = Var> + '_ {
        self.sampled.iter().map(|(_, variable)| *variable)
    }

    fn resolved_measurement_vars(
        &self,
        selectives: &FxHashMap<IVec3, MeasurementKey>,
        basis: &RuntimeStabilizerBasis,
        rows: BTreeMap<String, crate::PauliString>,
    ) -> Result<BTreeMap<MeasurementKey, Parity>, VerifyLogicalError> {
        let mut phases = BTreeMap::<MeasurementKey, Parity>::new();
        for (key, parity) in &self.measurement_vars {
            let target = match key {
                MeasurementKey::Node { pos, .. } => selectives.get(pos).unwrap_or(key),
                MeasurementKey::Edge { .. } => key,
            };
            let entry = phases.entry(target.clone()).or_default();
            *entry = &*entry + parity;
        }
        if self.named_vars.is_empty() {
            return Ok(phases);
        }
        let rank = rows.len();
        let mut columns = vec![CoeffVec::zeros(rank); phases.len()];
        {
            let query = measurement_support(basis.zx_graph(), phases.keys());
            for (index, row) in rows.into_values().enumerate() {
                for key in query(row).iter_ones() {
                    columns[key].set_bit(index, true);
                }
            }
        }
        let factorization = CoeffFactorization::new(&columns);
        // A fill can move a later named readout onto different native records.
        // Reparameterize the whole affine fiber, rather than preserving an
        // obsolete pre-fill compensation or losing an anonymous direction.
        let sampled = self.sampled_vars().collect::<BTreeSet<_>>();
        for parity in phases.values_mut() {
            *parity = Parity::new(
                parity
                    .iter()
                    .filter(|variable| !sampled.contains(variable))
                    .collect::<Vec<_>>(),
                phase_constant(parity),
            );
        }
        let slots = phase_columns(&phases);
        let mut targets = phases.values_mut().collect::<Vec<_>>();
        for (row, (name, &variable)) in self.named_vars.iter().enumerate() {
            let mut rhs = CoeffVec::singleton(row, rank);
            for &index in slots.get(&variable).into_iter().flatten() {
                rhs.xor_assign(&columns[index]);
            }
            if rhs.is_zero() {
                continue;
            }
            let adjustment = factorization
                .solve(&rhs)
                .ok_or_else(|| VerifyLogicalError::MeasurementPhaseUnavailable(name.clone()))?;
            for index in adjustment.iter_ones() {
                *targets[index] = &*targets[index] + &Parity::single(variable);
            }
        }
        let mut constant = CoeffVec::zeros(rank);
        for (column, parity) in columns.iter().zip(&targets) {
            if phase_constant(parity) {
                constant.xor_assign(column);
            }
        }
        let adjustment = factorization.solve(&constant).ok_or_else(|| {
            VerifyLogicalError::MeasurementPhaseUnavailable("affine readout offset".into())
        })?;
        for index in adjustment.iter_ones() {
            *targets[index] = targets[index].negated();
        }
        let directions = factorization.kernel_directions();
        if directions.len() > self.sampled.len() {
            return Err(VerifyLogicalError::MeasurementPhaseUnavailable(
                "resolved anonymous coordinates".into(),
            ));
        }
        for (direction, (_, variable)) in directions.iter().zip(&self.sampled) {
            for index in direction.iter_ones() {
                *targets[index] = &*targets[index] + &Parity::single(*variable);
            }
        }
        Ok(phases)
    }

    pub(super) fn zx_graph(&self) -> &ZXGraph {
        self.initial_basis.zx_graph()
    }

    pub(super) fn resolve(
        &self,
        actions: &[ActionNode],
        selectives: &FxHashMap<IVec3, PauliBasis>,
    ) -> Result<ResolvedCorrection, VerifyLogicalError> {
        let mut keys = FxHashMap::default();
        let mut resolves = actions
            .iter()
            .filter_map(|action| match action.action {
                Action::Resolve { target, .. } => Some((target.z, action.ordinal, target)),
                _ => None,
            })
            .collect::<Vec<_>>();
        resolves.sort_unstable_by_key(|&(z, ordinal, _)| (z, ordinal));
        let fills = resolves
            .into_iter()
            .map(|(_, _, pos)| {
                let chosen = selectives[&pos];
                keys.insert(
                    pos,
                    MeasurementKey::Node {
                        pos,
                        pauli: Pauli::from(chosen),
                    },
                );
                (pos, chosen)
            })
            .collect::<Vec<_>>();
        let basis = replay_fills(&self.initial_basis, &fills)?;
        // A fill moves a selective record onto its chosen native key.
        let records = self
            .records
            .iter()
            .map(|(name, key)| {
                let key = match key {
                    MeasurementKey::Node { pos, .. } => keys.get(pos).unwrap_or(key),
                    MeasurementKey::Edge { .. } => key,
                };
                (name.clone(), key.clone())
            })
            .collect();
        let readouts = named_rows(&basis, &records)?;
        let phases = self.resolved_measurement_vars(&keys, &basis, readouts)?;
        Ok(ResolvedCorrection { basis, phases })
    }

    pub(super) fn apply(
        &self,
        graph: &mut QuizxGraph,
        outputs: &[IVec3],
        values: &FxHashMap<Var, bool>,
        resolved: &ResolvedCorrection,
        actions: &[ActionNode],
        feedback_values: &FxHashMap<usize, bool>,
    ) -> Result<(), VerifyLogicalError> {
        let ResolvedCorrection {
            basis,
            phases: measurement_vars,
        } = resolved;
        let measured = measurement_vars
            .iter()
            .map(|(key, parity)| {
                (
                    key.clone(),
                    phase_value(parity, |variable| values[&variable]),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let sampled = self.sampled_vars().collect::<BTreeSet<_>>();
        let reference = measurement_vars
            .iter()
            .map(|(key, parity)| {
                let value = phase_value(parity, |variable| {
                    !sampled.contains(&variable) && values[&variable]
                });
                (key.clone(), value)
            })
            .collect::<BTreeMap<_, _>>();

        let Some(reference) =
            self.reference_outcomes(basis, measurement_vars, reference, actions, feedback_values)
        else {
            *graph.scalar_mut() = Scalar4::zero();
            return Ok(());
        };
        let keys = measured.keys().collect::<Vec<_>>();
        let (supports, correction) = solve_evolved_correction(basis, outputs, &keys)?;
        let changes = measured
            .iter()
            .map(|(key, value)| *value ^ reference[key])
            .collect::<Vec<_>>();
        let flips = supports
            .iter()
            .map(|support| {
                support
                    .iter_ones()
                    .fold(false, |parity, index| parity ^ changes[index])
            })
            .collect::<Vec<_>>();
        match correction.evaluate(&flips) {
            Ok(corrections) => insert_output_corrections(graph, outputs, &corrections),
            Err(OutputCorrectionError::Inconsistent) => *graph.scalar_mut() = Scalar4::zero(),
            Err(
                error @ (OutputCorrectionError::RhsLengthMismatch { .. }
                | OutputCorrectionError::UnknownOutput { .. }),
            ) => return Err(error.into()),
        }
        Ok(())
    }

    /// Correct within the authored named branch. Its all-zero unnamed outcome
    /// assignment can be impossible: repeated merges must agree with the named
    /// parity. Closed surfaces find a consistent reference with free bits zero.
    fn reference_outcomes(
        &self,
        basis: &RuntimeStabilizerBasis,
        measurement_vars: &BTreeMap<MeasurementKey, Parity>,
        reference: BTreeMap<MeasurementKey, bool>,
        actions: &[ActionNode],
        feedback_values: &FxHashMap<usize, bool>,
    ) -> Option<BTreeMap<MeasurementKey, bool>> {
        let surfaces = basis.closed_stabilizer_surfaces();
        let mut rhs = CoeffVec::zeros(surfaces.len());
        for (index, surface) in surfaces.iter().enumerate() {
            let parity = reference
                .iter()
                .fold(surface.sign, |parity, (key, &value)| {
                    parity ^ (value && stabilizer_supports_measurement(surface, key))
                })
                ^ feedback_sign(surface, basis.zx_graph(), actions, feedback_values);
            rhs.set_bit(index, parity);
        }
        // Each sampled variable includes its compensating native phases.
        // Solving individual phase coordinates would change the named branch.
        let columns = self.parity_columns(&surfaces, measurement_vars);
        let solution = CoeffFactorization::new(&columns).solve(&rhs)?;
        Some(self.apply_coordinate(measurement_vars, reference, &solution))
    }

    fn apply_coordinate(
        &self,
        phases: &BTreeMap<MeasurementKey, Parity>,
        mut outcomes: BTreeMap<MeasurementKey, bool>,
        coordinate: &CoeffVec,
    ) -> BTreeMap<MeasurementKey, bool> {
        if coordinate.is_zero() {
            return outcomes;
        }
        for (key, value) in &mut outcomes {
            let parity = &phases[key];
            for (index, (_, variable)) in self.sampled.iter().enumerate() {
                *value ^= coordinate.bit(index) && parity.iter().any(|value| value == *variable);
            }
        }
        outcomes
    }
}

fn feedback_sign(
    surface: &crate::Stabilizer,
    zx: &ZXGraph,
    actions: &[ActionNode],
    values: &FxHashMap<usize, bool>,
) -> bool {
    actions
        .iter()
        .filter(|action| values.get(&action.ordinal) == Some(&true))
        .fold(false, |odd, action| {
            let Action::Feedback { targets, .. } = &action.action else {
                return odd;
            };
            targets.iter().fold(odd, |odd, target| {
                let Some((column, pauli)) = zx.feedback_column(target) else {
                    return odd;
                };
                odd ^ surface.paulis.get(column).anticommutes(pauli)
            })
        })
}

pub(super) fn fresh_var(next: &mut usize) -> Result<Var, VerifyLogicalError> {
    let variable = Var::try_from(*next).map_err(|_| VerifyLogicalError::TooManySymbols)?;
    *next += 1;
    Ok(variable)
}

fn measurement_keys(zx: &ZXGraph) -> Vec<MeasurementKey> {
    let mut keys = BTreeSet::new();
    for node in zx.nodes() {
        let pauli = match node.kind {
            NodeKind::X => Pauli::Z,
            NodeKind::Y => Pauli::Y,
            NodeKind::Z => Pauli::X,
            NodeKind::Selective(kind) => Pauli::from(kind.pauli_if_false()),
            _ => continue,
        };
        let continues = zx.neighbors(node.id).is_some_and(|neighbors| {
            neighbors.iter().any(|&neighbor| {
                zx.nodes()[neighbor].pos.z > node.pos.z || zx.nodes()[neighbor].is_output_port(zx)
            })
        });
        if !continues {
            keys.insert(MeasurementKey::Node {
                pos: node.pos,
                pauli,
            });
        }
    }
    for edge in zx.edges().iter().filter(|edge| edge.n1 < edge.n2) {
        let lhs = zx.nodes()[edge.n1];
        let rhs = zx.nodes()[edge.n2];
        if lhs.pos.z != rhs.pos.z
            || !matches!(lhs.kind, NodeKind::X | NodeKind::Z)
            || !matches!(rhs.kind, NodeKind::X | NodeKind::Z)
        {
            continue;
        }
        if (lhs.kind == NodeKind::X) == ((rhs.kind == NodeKind::X) ^ edge.hadamard) {
            keys.insert(MeasurementKey::Edge {
                src: lhs.pos,
                dst: rhs.pos,
                pauli: if lhs.kind == NodeKind::X {
                    Pauli::X
                } else {
                    Pauli::Z
                },
            });
        }
    }
    keys.into_iter().collect()
}

fn insert_output_corrections(
    graph: &mut QuizxGraph,
    outputs: &[IVec3],
    corrections: &[(IVec3, Pauli)],
) {
    for &(position, pauli) in corrections {
        let output = outputs
            .iter()
            .position(|candidate| *candidate == position)
            .expect("correction names a requested output");
        let boundary = graph.outputs()[output];
        let vertex_types: &[VType] = match pauli {
            Pauli::I => &[],
            Pauli::X => &[VType::X],
            Pauli::Y => &[VType::Z, VType::X],
            Pauli::Z => &[VType::Z],
        };
        for &vertex_type in vertex_types {
            let (neighbor, edge_type) = graph
                .incident_edges(boundary)
                .next()
                .expect("an output boundary has one wire");
            graph.remove_edge(boundary, neighbor);
            let correction = graph.add_vertex_with_phase(vertex_type, Phase::from(1_i64));
            graph.add_edge(boundary, correction);
            graph.add_edge_with_type(correction, neighbor, edge_type);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PauliString;
    use std::cmp::Reverse;

    type Axis = (usize, Pauli);
    const OUTPUTS: [Axis; 2] = [(0, Pauli::X), (0, Pauli::Z)];

    // Dense oracle. Eliminate outputs, solve for each name, then clear the
    // latest layers using only rows in the unnamed kernel as pivots.
    fn reference_readouts(
        mut rows: Vec<PauliString>,
        names: &[Axis],
        layers: &BTreeMap<Reverse<i32>, Vec<Axis>>,
    ) -> Option<Vec<PauliString>> {
        use crate::zx::gaussian_elimination_with_tracking as reduce;
        let bit = |row: &PauliString, &(i, axis): &Axis| row.get(i) & axis;
        let output_rank = reduce(&mut rows, &mut [], OUTPUTS, bit, None);
        rows.drain(..output_rank);
        let rank = reduce(&mut rows, &mut [], names.iter().copied(), bit, None);
        if rank != names.len() {
            return None;
        }
        let free = rows.len() - rank;
        rows.rotate_left(rank);
        let axes = layers.values().flatten().copied();
        reduce(&mut rows, &mut [], axes, bit, Some(free));
        Some(rows.split_off(free))
    }

    fn compare(
        seed: &mut u32,
        dates: &[i32],
        names: &[Axis],
        count: usize,
    ) -> (Vec<PauliString>, Option<Vec<PauliString>>) {
        let mut layers = BTreeMap::<_, Vec<_>>::new();
        for (i, &z) in dates.iter().enumerate() {
            let axes = [(i, Pauli::X), (i, Pauli::Z)];
            layers.entry(Reverse(z)).or_default().extend(axes);
        }
        let paulis = [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z];
        let mut term = |i| {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (i, paulis[(*seed >> 30) as usize])
        };
        let n = dates.len();
        let rows: Vec<_> = (0..count)
            .map(|_| PauliString::from_terms(n, (0..n).map(&mut term)))
            .collect();
        let packed = independent_readouts(&rows, &OUTPUTS, names, &layers);
        assert_eq!(packed, reference_readouts(rows.clone(), names, &layers));
        let duplicate = [names[0]; 2];
        assert!(independent_readouts(&rows, &OUTPUTS, &duplicate, &layers).is_none());
        (rows, packed)
    }

    #[test]
    fn packed_readouts_match_dense_elimination_across_word_boundaries() {
        let mut seed = 4217;
        for n in [31, 32, 33, 64, 65, 129] {
            let dates: Vec<_> = (0..n).map(|i| i32::try_from(i % 7).unwrap()).collect();
            let names: Vec<_> = (1..n - 3)
                .map(|i| (i, [Pauli::Z, Pauli::X][i % 2]))
                .collect();
            let mut solved = false;
            for count in n..n + 12 {
                solved |= compare(&mut seed, &dates, &names, count).1.is_some();
            }
            assert!(solved);
        }
    }

    #[test]
    fn simultaneous_named_readouts_match_exhaustive_minimum_layers() {
        let dates = [0, 0, 1, 1, 3, 2, 3];
        let names = [(1, Pauli::Z), (2, Pauli::X), (3, Pauli::Z)];
        let mut seed = 7331;
        let mut solved = 0;
        for _ in 0..96 {
            let (rows, answer) = compare(&mut seed, &dates, &names, dates.len());
            let mut span = vec![PauliString::new(dates.len())];
            for row in &rows {
                for i in 0..span.len() {
                    span.push(&span[i] ^ row);
                }
            }
            let latest =
                |row: &PauliString| row.iter_support().map(|(i, _)| dates[i]).max().unwrap();
            let mut feasible = true;
            for k in 0..names.len() {
                let expected = std::array::from_fn(|j| j == k);
                let eligible = |row: &PauliString| {
                    row.get(0) == Pauli::I && names.map(|(i, axis)| row.get(i) & axis) == expected
                };
                let best = span.iter().filter(|r| eligible(r)).map(latest).min();
                feasible &= best.is_some();
                if let Some(answer) = &answer {
                    assert!(span.contains(&answer[k]) && eligible(&answer[k]));
                    assert_eq!(Some(latest(&answer[k])), best);
                }
            }
            assert_eq!(answer.is_some(), feasible);
            solved += usize::from(feasible);
        }
        assert!((1..96).contains(&solved));
    }
}
