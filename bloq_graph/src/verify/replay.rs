//! Basis-evolution helpers for internal-measurement correction.

use glam::IVec3;

use crate::{
    PauliBasis, RuntimeStabilizerBasis, SymbolicOutputCorrection, solve_output_correction_symbolic,
};

use crate::zx::CoeffVec;

use super::{MeasurementKey, VerifyLogicalError, stabilizer_supports_measurement};

/// Keep the ordered eliminations, but copy the graph and rows only once per
/// assignment. The first nonempty fill of a T graph treats its T nodes as
/// open inputs, just as in single-step replay.
pub(crate) fn replay_fills(
    basis: &RuntimeStabilizerBasis,
    fills: &[(IVec3, PauliBasis)],
) -> Result<RuntimeStabilizerBasis, VerifyLogicalError> {
    let demoted;
    let basis = if fills.is_empty() || basis.zx_graph().is_clifford_computation() {
        basis
    } else {
        demoted = basis.clone().with_t_nodes_as_ports();
        &demoted
    };
    if let Ok(updated) = basis.terminal_relation(fills) {
        return Ok(updated);
    }
    // Retain the failing position and typed error from the first bad step.
    fills
        .iter()
        .try_fold(basis.clone(), |current, &(pos, chosen)| {
            current
                .apply_selective_fill(pos, chosen)
                .map_err(|source| VerifyLogicalError::RuntimeBasisUpdateFailed { pos, source })
        })
}

/// The evolved-basis terminal solve, retaining support on every measured key.
/// Crossing-node predicates are evaluated after the final row combinations.
/// Closed reference constraints retain their separate signed materialization.
pub(crate) fn solve_evolved_correction(
    basis: &RuntimeStabilizerBasis,
    outputs: &[IVec3],
    keys: &[&MeasurementKey],
) -> Result<(Vec<CoeffVec>, SymbolicOutputCorrection), VerifyLogicalError> {
    let (zx, rows) = basis
        .clone()
        .into_output_correction_rows(outputs)
        .map_err(|_| VerifyLogicalError::OutputSurfaceUnavailable(outputs.to_vec()))?;
    let query = measurement_support(&zx, keys.iter().copied());
    let mut constraints = Vec::new();
    let mut supports = Vec::new();
    for (constraint, row) in rows {
        let support = query(row);
        if !support.is_zero() {
            constraints.push(constraint);
            supports.push(support);
        }
    }
    let symbolic = solve_output_correction_symbolic(outputs, &constraints)?;
    Ok((supports, symbolic))
}

/// Query native measurement support on the final combined row, without
/// constructing a rendering map. Signs are irrelevant to this predicate.
/// Noncanonical edge pairs keep the signed materialization fallback.
pub(super) fn measurement_support<'a>(
    zx: &'a crate::ZXGraph,
    keys: impl Iterator<Item = &'a MeasurementKey>,
) -> impl Fn(crate::PauliString) -> CoeffVec + 'a {
    let entries = keys
        .map(|key| (key, key.components(zx).unwrap_or_default()))
        .collect::<Vec<_>>();
    move |row| {
        let mut support = CoeffVec::zeros(entries.len());
        if row.len() == zx.total_ids() && zx.row_has_external_edge_pair_support(&row) {
            for (index, (_, components)) in entries.iter().enumerate() {
                support.set_bit(
                    index,
                    components
                        .iter()
                        .any(|&(column, axis)| row.get(column) & axis),
                );
            }
        } else {
            let surface = zx.materialize_stabilizer(row);
            for (index, (key, _)) in entries.iter().enumerate() {
                support.set_bit(index, stabilizer_supports_measurement(&surface, key));
            }
        }
        support
    }
}

#[cfg(test)]
pub(crate) fn signed_output_correction(
    basis: &RuntimeStabilizerBasis,
    outputs: &[IVec3],
    keys: &[&MeasurementKey],
) -> (Vec<CoeffVec>, SymbolicOutputCorrection) {
    let mut constraints = Vec::new();
    let mut masks = Vec::new();
    for (constraint, surface) in basis.derive_output_correction_surfaces(outputs).unwrap() {
        let mut mask = CoeffVec::zeros(keys.len());
        for (index, key) in keys.iter().enumerate() {
            mask.set_bit(index, stabilizer_supports_measurement(&surface, key));
        }
        if !mask.is_zero() {
            constraints.push(constraint);
            masks.push(mask);
        }
    }
    (
        masks,
        solve_output_correction_symbolic(outputs, &constraints).unwrap(),
    )
}

#[cfg(test)]
mod output_query_tests {
    use super::*;
    use crate::Pauli;

    #[test]
    fn batched_replay_reports_the_first_invalid_site() {
        let graph = crate::GalleryItem::THTH.build().flatten().unwrap();
        let basis = RuntimeStabilizerBasis::from_zx_graph(graph.to_zx_graph().unwrap()).unwrap();
        let a = glam::ivec3(2, 1, 2);
        let b = glam::ivec3(2, 3, 2);
        let invalid = replay_fills(&basis, &[(a, PauliBasis::Z), (b, PauliBasis::Y)]);
        assert!(
            matches!(invalid, Err(VerifyLogicalError::RuntimeBasisUpdateFailed { pos, .. }) if pos == b)
        );
    }

    fn all_keys(zx: &crate::ZXGraph) -> Vec<MeasurementKey> {
        let mut keys = Vec::new();
        for node in zx.nodes() {
            for pauli in [Pauli::X, Pauli::Z, Pauli::Y] {
                keys.push(MeasurementKey::Node {
                    pos: node.pos,
                    pauli,
                });
            }
        }
        for edge in zx.edges().iter().filter(|edge| edge.n1 < edge.n2) {
            let left = zx.nodes()[edge.n1].pos;
            let right = zx.nodes()[edge.n2].pos;
            for (src, dst) in [(left, right), (right, left)] {
                for pauli in [Pauli::X, Pauli::Z, Pauli::Y] {
                    keys.push(MeasurementKey::Edge { src, dst, pauli });
                }
            }
        }
        let absent = glam::ivec3(i32::MAX, 42, 17);
        assert!(zx.node_at(absent).is_none());
        keys.push(MeasurementKey::Node {
            pos: absent,
            pauli: Pauli::Y,
        });
        keys.push(MeasurementKey::Edge {
            src: absent,
            dst: glam::ivec3(i32::MAX - 1, 42, 17),
            pauli: Pauli::Y,
        });
        if let Some(first) = zx.nodes().first()
            && let Some(other) = zx
                .nodes()
                .iter()
                .find(|other| other.id != first.id && zx.edge_id(first.id, other.id).is_none())
        {
            keys.push(MeasurementKey::Edge {
                src: first.pos,
                dst: other.pos,
                pauli: Pauli::X,
            });
        }
        if let Some(first) = keys.first().cloned() {
            keys.push(first); // The supplied key order may contain duplicates.
        }
        keys
    }

    fn assert_matches_signed(
        basis: &RuntimeStabilizerBasis,
        outputs: &[IVec3],
        keys: &[MeasurementKey],
    ) -> usize {
        let refs = keys.iter().collect::<Vec<_>>();
        let (expected_masks, expected) = signed_output_correction(basis, outputs, &refs);
        let (actual_masks, actual) = solve_evolved_correction(basis, outputs, &refs).unwrap();
        assert_eq!(
            actual_masks, expected_masks,
            "ordered physical support masks"
        );
        assert_eq!(
            actual, expected,
            "exact symbolic frames and consistency equations"
        );
        actual_masks.len()
    }

    #[test]
    fn row_queries_match_rendered_support_before_and_after_selective_fills() {
        for item in [
            crate::GalleryItem::CZSpatialH,
            crate::GalleryItem::TComparison,
            crate::GalleryItem::THTH,
            crate::GalleryItem::CCZInjectedAnd,
        ] {
            let graph = item.build().materialize_root_graph().unwrap();
            let zx = crate::ZXGraph::from_block_graph_for_analysis(&graph).unwrap();
            let fills = zx
                .nodes()
                .iter()
                .filter_map(|node| match node.kind {
                    crate::NodeKind::Selective(kind) => Some((node.pos, kind.pauli_if_false())),
                    _ => None,
                })
                .collect::<Vec<_>>();
            let basis = RuntimeStabilizerBasis::from_zx_graph(zx).unwrap();
            for current in [&basis, &replay_fills(&basis, &fills).unwrap()] {
                let zx = current.zx_graph();
                let keys = all_keys(zx);
                let query = measurement_support(zx, keys.iter());
                // Include linear combinations so crossing arms can cancel.
                let mut sum = crate::PauliString::new(zx.total_ids());
                for generator in current.generators() {
                    sum ^= generator;
                    for row in [generator, &sum] {
                        let signed = zx.materialize_stabilizer(row.clone());
                        let support = query(row.clone());
                        for (i, key) in keys.iter().enumerate() {
                            assert_eq!(
                                support.bit(i),
                                stabilizer_supports_measurement(&signed, key)
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn output_queries_match_signed_gallery_surfaces_and_key_order() {
        for gallery in [
            crate::GalleryItem::CNOT,
            crate::GalleryItem::CZSpatialH,
            crate::GalleryItem::CZTemporalH,
            crate::GalleryItem::S,
            crate::GalleryItem::T,
            crate::GalleryItem::TWithPreparedY,
            crate::GalleryItem::THTH,
            crate::GalleryItem::YMemory,
            crate::GalleryItem::Stability,
        ] {
            let graph = gallery.build().materialize_root_graph().unwrap();
            let zx = crate::ZXGraph::from_block_graph_for_analysis(&graph).unwrap();
            let basis = RuntimeStabilizerBasis::from_zx_graph(zx)
                .unwrap()
                .with_t_nodes_as_ports();
            let outputs = basis.zx_graph().output_ports();
            let mut keys = all_keys(basis.zx_graph());
            assert_matches_signed(&basis, &outputs, &keys);
            keys.reverse();
            assert_matches_signed(&basis, &outputs[..outputs.len().min(1)], &keys);
            assert_eq!(assert_matches_signed(&basis, &outputs, &[]), 0);
        }
    }
}
