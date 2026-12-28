//! In-place gradual rotations, arXiv:2612.18734, Secs. IV, VI.C and App. A.
//! Work in the paper's frame (growth downwards, corner 4 on the left).
//! A signed permutation of the lattice, and when necessary X/Z duality,
//! takes the entire schedule including its hook directions into Bloq's frame.

use std::sync::Arc;

use bloq_circuit::{ChunkOrLoop, PauliMap};
use bloq_graph::{Basis, Direction, GradualRotation, PatchRotationKind, Pauli};
use glam::IVec2;

use super::{
    FlowBoundaryData, data_difference, make_patch_rotation_round_with_flow_boundaries,
    non_empty_data_map, patch_rotation_gateway_connectivity_subsets,
};
use crate::block::fixed_bulk::observable::{
    SelectedChunkMeasurements, SelectedGateway, logical_line_operator, resolve_gateway_measurements,
};
use crate::block::fixed_bulk::utils::{
    Corner, Rect, carve_patch, checkerboard_basis, make_normal_surface_code_patch,
};
use crate::block::gateway::{LocalStabilizer, ObservableGateway};
use crate::block::patch::{Patch, Tile};
use crate::block::{CompiledTemplate, LoweringTemplate};
use crate::signature::Connectivity;
use crate::{CompileError, FxMap};

/// The original support is [0, 2d]² in either frame. Local +Y points up,
/// opposite to the specified growth direction. Choose the sign of local X so
/// the NW bulk plaquette is the *growth* basis, as in the paper.
#[derive(Clone, Copy)]
struct Frame {
    d: i32,
    right: IVec2,
    up: IVec2,
    side: Basis,
}

impl Frame {
    fn new(kind: PatchRotationKind, distance: u32) -> Self {
        let ([right, up], side) = kind
            .gradual_frame()
            .expect("gradual frame requires a validated gradual rotation");
        Self {
            d: distance as i32,
            right,
            up,
            side,
        }
    }

    fn global(self, p: IVec2) -> IVec2 {
        IVec2::splat(self.d) + (p.x - self.d) * self.right + (p.y - self.d) * self.up
    }

    fn local(self, p: IVec2) -> IVec2 {
        let p = p - IVec2::splat(self.d);
        IVec2::splat(self.d) + IVec2::new(p.dot(self.right), p.dot(self.up))
    }

    fn patch(self, stage: Stage) -> Patch {
        let rect = Rect::rooted(self.d, -stage.below, self.d + stage.below + stage.above);
        carve_patch(
            rect.data_qubits(),
            |m| {
                let is_side = if m.x == 0 {
                    m.y > stage.left
                } else if m.x == 2 * self.d {
                    m.y < stage.right
                } else if rect.on_edge(m) {
                    stage.exchanged
                } else {
                    return true;
                };
                (checkerboard_basis(self.global(m)) == self.side) == is_side
            },
            |m| self.global(m),
            |m, data| {
                let global = self.global(m);
                let basis = checkerboard_basis(global);
                let layers = stage.layers(m, self.d, basis == self.side);
                let mut slots = [None; 6];
                for (corner, layer) in Corner::ALL.into_iter().zip(layers) {
                    let q = m + corner.to_ivec2();
                    if data.contains(&q) {
                        slots[layer - 1] = Some(self.global(q));
                    }
                }
                Tile::new(basis, global, slots)
            },
        )
    }
}

/// One rectangle, measured twice. Wings are in data rows. The two logical
/// corners are odd doubled Y coordinates on the original left and right edges.
#[derive(Debug, Clone, Copy)]
struct Stage {
    below: i32,
    above: i32,
    left: i32,
    right: i32,
    exchanged: bool,
}

impl Stage {
    fn sequence(rotation: GradualRotation, d: i32) -> Vec<Self> {
        let n = (d - 1) / 2;
        let (n2, n4) = match rotation {
            GradualRotation::Sequential(_) => (n, 0),
            GradualRotation::Balanced(_) => ((n + 1) / 2, (n + 1) / 2),
            GradualRotation::Extended(_) => (n, n),
        };
        let mut stages = Vec::new();
        // An edge grows one step ahead of its approaching corner. In all
        // three canonical cases corner 2 takes at least as many steps as 4.
        for step in 0..=n2 {
            stages.push(Self {
                below: 2 * (step + 1).min(n2),
                above: 2 * (step + 1).min(n4),
                left: 1 + 4 * step.min(n4),
                right: 2 * d - 1 - 4 * step,
                exchanged: false,
            });
        }
        // Each edge now follows the other corner one step behind. Odd-n
        // balanced drops two rows on each side at the exchange itself.
        // R(n,n), including balanced at d=3, measures both wings immediately.
        if n4 < n {
            for step in 0..=n - n4 {
                let lag = (step - 1).max(0);
                stages.push(Self {
                    below: 2 * (n - n4 - lag),
                    above: 2 * (n - n2 - lag).max(0),
                    left: 1 + 4 * (n4 + step),
                    right: 2 * d - 1 - 4 * (n2 + step).min(n),
                    exchanged: true,
                });
            }
        }
        stages
    }

    /// One-based CX layers at [NW, NE, SW, SE]. The horizontal piece leaves
    /// the lower corner and meets a 45° segment ending at the higher corner.
    fn layers(self, m: IVec2, d: i32, side: bool) -> [usize; 4] {
        let rising = self.right >= self.left;
        let horizontal = self.left.min(self.right);
        let diagonal = if rising {
            self.right - (2 * d - 1 - m.x)
        } else {
            self.left - (m.x - 1)
        };
        let path = horizontal.max(diagonal);
        if m.y == path {
            // Only diagonal plaquettes have even centers on the path.
            return if rising { [6, 3, 4, 2] } else { [3, 1, 5, 2] };
        }
        // Swap the two diagonal orders above the path. Just below its
        // horizontal piece the two upper interactions exchange layers.
        let early = side == (m.y < path);
        let mut layers = match (rising, early) {
            (true, true) => [1, 3, 4, 2],
            (true, false) => [6, 4, 3, 5],
            (false, true) => [3, 1, 2, 4],
            (false, false) => [4, 6, 5, 3],
        };
        if path == horizontal && m.y == horizontal - 1 {
            layers.swap(0, 1);
        }
        layers
    }
}

/// Qubits added or removed across a single transition. The two rounds of
/// the adjacent rectangles must agree on the collapsed stabilizer keys.
struct Transition {
    init: FxMap<IVec2, Basis>,
    meas: FxMap<IVec2, Basis>,
}

impl Transition {
    fn between(from: &Patch, to: &Patch, side: Basis) -> Self {
        Self {
            init: if from.len() < to.len() {
                data_difference(to, from, side.flip())
            } else {
                FxMap::default()
            },
            meas: if from.len() > to.len() {
                data_difference(from, to, side)
            } else {
                FxMap::default()
            },
        }
    }
}

/// Both logical diagonals of the original square survive every deformation.
/// The NW–SE diagonal carries the initial side basis and SW–NE its dual.
/// Multiply checks in the two triangles between a diagonal and the usual
/// middle line to change representatives. A check enlarged across the output
/// boundary contributes its measured wing data as well as its ancilla.
fn diagonal_correction(frame: Frame, patch: &Patch, basis: Basis, output: bool) -> Vec<IVec2> {
    let horizontal = (basis == frame.side) ^ output;
    let mut qubits = Vec::new();
    for tile in patch.tiles().iter().filter(|tile| tile.basis() == basis) {
        let m = frame.local(tile.measure_qubit());
        if !(0..=2 * frame.d).contains(&m.y) {
            continue;
        }
        let (normal, along) = if horizontal { (m.y, m.x) } else { (m.x, m.y) };
        let beyond_diagonal = if basis == frame.side {
            normal + along > 2 * frame.d
        } else {
            normal > along
        };
        if (normal > frame.d) ^ beyond_diagonal {
            qubits.push(tile.measure_qubit());
            if output {
                qubits.extend(
                    tile.active_data_qubits()
                        .into_iter()
                        .filter(|&q| !(0..=2 * frame.d).contains(&frame.local(q).y)),
                );
            }
        }
    }
    qubits
}

fn chunks_and_gateway(
    kind: PatchRotationKind,
    connectivity: Connectivity,
    distance: u32,
) -> Result<(Vec<ChunkOrLoop>, ObservableGateway), CompileError> {
    let basis = kind.basis();
    let rotation = kind
        .gradual_rotation()
        .expect("gradual compiler called with non-gradual rotation");
    let frame = Frame::new(kind, distance);
    let stages = Stage::sequence(rotation, frame.d);
    let mut chunks = Vec::with_capacity(2 * stages.len());
    let mut previous = make_normal_surface_code_patch(distance, basis.flip());
    let mut current = frame.patch(stages[0]);
    let mut before = Transition::between(&previous, &current, frame.side);
    let mut corrections = [Basis::X, Basis::Z].map(|b| {
        (
            b,
            vec![SelectedChunkMeasurements {
                chunk_index: 0,
                qubits: diagonal_correction(frame, &current, b, false),
            }],
        )
    });

    // Keep only neighboring geometries. Resets go in the first round and
    // measurements in the second, including the last wing contraction.
    for next in stages[1..]
        .iter()
        .map(|&stage| frame.patch(stage))
        .chain(std::iter::once_with(|| {
            make_normal_surface_code_patch(distance, basis)
        }))
    {
        let after = Transition::between(&current, &next, frame.side);
        let first = make_patch_rotation_round_with_flow_boundaries(
            &current,
            &previous,
            &current,
            non_empty_data_map(&before.init),
            None,
            FlowBoundaryData {
                previous_meas_data: non_empty_data_map(&before.meas),
                next_init_data: None,
            },
        )?;
        let second = make_patch_rotation_round_with_flow_boundaries(
            &current,
            &current,
            &next,
            None,
            non_empty_data_map(&after.meas),
            FlowBoundaryData {
                previous_meas_data: None,
                next_init_data: non_empty_data_map(&after.init),
            },
        )?;
        chunks.push(ChunkOrLoop::Single(Box::new(first)));
        chunks.push(ChunkOrLoop::Single(Box::new(second)));
        previous = current;
        current = next;
        before = after;
    }
    let mut selected = SelectedGateway::default();
    for (b, records) in &mut corrections {
        records.push(SelectedChunkMeasurements {
            chunk_index: chunks.len() - 1,
            qubits: diagonal_correction(frame, &previous, *b, true),
        });
    }
    for arms in patch_rotation_gateway_connectivity_subsets(connectivity) {
        for (b, records) in &corrections {
            selected.insert(LocalStabilizer::new(Pauli::from(*b), arms), records.clone());
        }
    }
    let gateway = resolve_gateway_measurements(selected, &chunks, |key| {
        let pauli = key.center_basis();
        let line = |dir, top| {
            if key.has_arm(dir) {
                logical_line_operator(
                    distance,
                    Basis::try_from(pauli).expect("CSS gateway"),
                    top,
                    pauli,
                )
            } else {
                PauliMap::empty()
            }
        };
        (
            line(Direction::ZMINUS, basis.flip()),
            line(Direction::ZPLUS, basis),
        )
    });
    Ok((chunks, gateway))
}

pub(super) fn compile(
    kind: PatchRotationKind,
    connectivity: Connectivity,
    distance: u32,
) -> Result<CompiledTemplate, CompileError> {
    let (chunks, gateway) = chunks_and_gateway(kind, connectivity, distance)?;
    Ok(Arc::new(LoweringTemplate::from_chunks(chunks, gateway)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use GradualRotation::*;
    use bloq_circuit::{Chunk, Flow};
    use bloq_graph::UDirection;
    use bloq_stim::StimFlowVerifier;

    fn check_signed_flows(basis: Basis, rotation: GradualRotation, d: u32) {
        let arms = Connectivity::ISOLATED
            .with_pipe(Direction::ZMINUS)
            .with_pipe(Direction::ZPLUS);
        let label = format!("{basis} {rotation} d={d}");
        let kind = PatchRotationKind::gradual(basis, rotation).unwrap();
        let (chunks, gateway) = chunks_and_gateway(kind, arms, d).unwrap();
        let rounds = match rotation {
            Sequential(_) => 2 * d + 2,
            Balanced(_) if d > 3 => d + 3,
            _ => d + 1,
        };
        assert_eq!(chunks.len(), rounds as usize, "{label}");
        let ports = |top| {
            make_normal_surface_code_patch(d, top)
                .tiles()
                .iter()
                .map(Tile::pauli_map)
                .collect::<Vec<_>>()
        };
        let input = ports(basis.flip());
        let output = ports(basis);
        for (i, chunk) in chunks.iter().enumerate() {
            chunk
                .verify_flows(
                    (i == 0).then_some(&input[..]),
                    (i + 1 == chunks.len()).then_some(&output[..]),
                )
                .unwrap_or_else(|e| panic!("{label} round {i}: {e}"));
        }
        let template = LoweringTemplate::from_chunks(chunks, gateway).unwrap();
        let flows = [Pauli::X, Pauli::Z]
            .into_iter()
            .map(|p| {
                let key = LocalStabilizer::new(p, arms);
                let entry = &template.observable_gateway[&key];
                Flow::new(entry.operator_in.clone(), entry.operator_out.clone())
                    .with_sign(entry.sign)
                    .with_measurements(
                        entry
                            .measurements
                            .iter()
                            .flat_map(|c| c.measurements.iter().copied()),
                    )
            })
            .collect();
        Chunk {
            circuit: template.program_template.circuit.clone(),
            flows,
        }
        .verify_flows(None, None)
        .unwrap_or_else(|e| panic!("{label}: {e}"));
    }

    #[test]
    fn signed_round_and_logical_flows() {
        check_signed_flows(Basis::X, Sequential(Direction::YMINUS), 3);
        check_signed_flows(Basis::Z, Extended(UDirection::X), 3);
        check_signed_flows(Basis::Z, Balanced(UDirection::Y), 5);
        check_signed_flows(Basis::X, Balanced(UDirection::X), 7);
    }

    #[test]
    #[ignore = "exhaustive native Stim verification, run with just test-full"]
    fn all_signed_round_and_logical_flows() {
        for d in [3, 5, 7, 9] {
            for rotation in [
                Sequential(Direction::XPLUS),
                Sequential(Direction::XMINUS),
                Sequential(Direction::YPLUS),
                Sequential(Direction::YMINUS),
                Balanced(UDirection::X),
                Balanced(UDirection::Y),
                Extended(UDirection::X),
                Extended(UDirection::Y),
            ] {
                for basis in [Basis::X, Basis::Z] {
                    check_signed_flows(basis, rotation, d);
                }
            }
        }
    }

    #[test]
    fn balanced_corridor_separates_data_and_boundary_ancillas() {
        for d in (3..=255).step_by(2) {
            let stages = Stage::sequence(Balanced(UDirection::Y), d);
            let largest = stages.iter().max_by_key(|s| s.above).unwrap();
            let pitch = 2 * d + 2;
            // Original outer ancillas sit at 2d and 2*pitch. Each new row
            // moves that edge by two. A gap of 2 leaves one odd data row.
            assert_eq!(largest.above, largest.below);
            let gap = 2 * pitch - 2 * d - 4 * largest.above;
            assert_eq!(gap, if d % 4 == 3 { 2 } else { 6 });
            if d > 11 {
                continue;
            }
            for axis in [UDirection::X, UDirection::Y] {
                let offset = 2 * pitch * axis.to_ivec3().truncate();
                let a = Frame::new(
                    PatchRotationKind::gradual(Basis::X, Balanced(axis)).unwrap(),
                    d as u32,
                )
                .patch(*largest);
                let b = Frame::new(
                    PatchRotationKind::gradual(Basis::Z, Balanced(axis)).unwrap(),
                    d as u32,
                )
                .patch(*largest);
                let used = a.used_set();
                assert!(b.used_set().iter().all(|&q| !used.contains(&(q + offset))));
                let i = axis.index();
                let last = a.data_set().iter().map(|q| q[i]).max().unwrap();
                let first = b.data_set().iter().map(|q| q[i]).min().unwrap() + offset[i];
                assert_eq!(first - last, gap + 2);
            }
        }
    }
}
