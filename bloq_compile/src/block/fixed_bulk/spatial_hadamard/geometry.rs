//! Seam geometry and logical crossings of a spatial Hadamard pipe.

use super::super::utils::{Corner, checkerboard_basis};
use crate::CompileError;
use crate::block::gateway::LocalStabilizer;
use crate::lower::SpatialPipeRef;
use crate::signature::Connectivity;
use bloq_graph::{Basis, BlockKind, Direction, Pauli, UDirection};
use glam::IVec2;
use smallvec::SmallVec;

/// The wall and cube must agree on resets and measurements of shared data.
#[derive(Clone, Copy)]
struct WallSide {
    /// The cube's temporal basis `z()`: the basis it collapses data in.
    temporal_basis: Basis,
    /// The endpoint's complete pipe connectivity. The wall derives data
    /// preparation, readout, perpendicular arms, and shared corners from this
    /// single source of truth.
    connectivity: Connectivity,
    // The inward row at a rotation's far corner crosses the cap boundary.
    flip_arm_on: Option<Face>,
}

/// Endpoint data and orientation of one spatial seam.
#[derive(Clone, Copy)]
pub(super) struct SpatialHadamardKey {
    pub(super) axis: UDirection,
    /// Syndrome rounds of the endpoint cubes, which the wall matches round for
    /// round.
    pub(super) rounds: u32,
    /// The negative-axis cube's perpendicular face basis. Both halves of an
    /// end row agree on whether it survives, because the positive-axis cube's
    /// corresponding basis is its flip.
    pub(super) boundary_basis: Basis,
    minus: WallSide,
    plus: WallSide,
}

impl SpatialHadamardKey {
    pub(super) fn new(
        id: SpatialPipeRef,
        minus: &super::Member<'_>,
        plus: &super::Member<'_>,
    ) -> Result<Self, CompileError> {
        let axis = id.axis();
        let side = |member: &super::Member<'_>, pos, dir| {
            let bases = crate::port::spatial_endpoint_bases(member.block, pos)
                .ok_or(CompileError::SpatialHadamardUnsupportedEndpoint { pos })?;
            let mut side = WallSide {
                temporal_basis: bases[2],
                connectivity: member.connectivity,
                flip_arm_on: None,
            };
            if let BlockKind::PatchRotation(kind) = member.block.kind() {
                // Each corner has only one external pipe. Its inward neighbor
                // is part of the rectangle, independent of the opposite corner.
                let at_start = pos == member.block.pos();
                let inward = if at_start {
                    kind.movement()
                } else {
                    -kind.movement()
                };
                let arm = match axis {
                    UDirection::X => glam::IVec3::Y * inward.y,
                    UDirection::Y => glam::IVec3::X * inward.x,
                    UDirection::Z => unreachable!("spatial wall"),
                };
                side.connectivity = Connectivity::ISOLATED
                    .with_hadamard(dir)
                    .with_pipe(Direction::try_from(arm).expect("cardinal arm"));
                if !at_start {
                    side.flip_arm_on = Some(if kind.planar_readout_axis() == Some(axis) {
                        Face::Init
                    } else {
                        Face::Meas
                    });
                }
            }
            Ok::<_, CompileError>((side, bases))
        };
        let (toward_minus, toward_plus) = id.arm_directions();
        let (minus_side, bases) = side(minus, id.src, toward_plus)?;
        let (plus_side, _) = side(plus, id.dst, toward_minus)?;
        Ok(Self {
            axis,
            rounds: minus.rounds.max(plus.rounds),
            boundary_basis: match axis {
                UDirection::X => bases[1],
                UDirection::Y => bases[0],
                UDirection::Z => unreachable!("spatial wall"),
            },
            minus: minus_side,
            plus: plus_side,
        })
    }

    pub(super) fn introduces_joint_checks(self, init_data: &crate::FxMap<IVec2, Basis>) -> bool {
        self.minus.connectivity.has_pipe(Direction::ZMINUS)
            && self.plus.connectivity.has_pipe(Direction::ZMINUS)
            && init_data.is_empty()
    }

    fn arm(self, side: WallSide, positive: bool) -> bool {
        let direction = match (self.axis, positive) {
            (UDirection::X, true) => Direction::YPLUS,
            (UDirection::X, false) => Direction::YMINUS,
            (UDirection::Y, true) => Direction::XPLUS,
            (UDirection::Y, false) => Direction::XMINUS,
            (UDirection::Z, _) => unreachable!("a spatial wall has an X or Y axis"),
        };
        side.connectivity.has_open_edge(direction)
    }
}

/// Two arms of a seam check. Perpendicular checks can share one arm.
pub(super) struct WallTile {
    pub(super) link: IVec2,
    pub(super) minus: IVec2,
    pub(super) plus: IVec2,
    pub(super) basis: Basis,
    pub(super) minus_data: SmallVec<[IVec2; 2]>,
    pub(super) plus_data: SmallVec<[IVec2; 2]>,
}

impl WallTile {
    pub(super) fn place(&mut self, origin: IVec2) -> Result<(), crate::CompileError> {
        for site in [&mut self.link, &mut self.minus, &mut self.plus]
            .into_iter()
            .chain(&mut self.minus_data)
            .chain(&mut self.plus_data)
        {
            *site = bloq_circuit::checked_translate_coordinate(*site, origin)?;
        }
        Ok(())
    }
}

fn wall_coord(axis: UDirection, across: i32, along: i32) -> IVec2 {
    match axis {
        UDirection::X => IVec2::new(across, along),
        UDirection::Y => IVec2::new(along, across),
        UDirection::Z => unreachable!("a spatial wall has an X or Y axis"),
    }
}

fn along_coord(axis: UDirection, qubit: IVec2) -> i32 {
    match axis {
        UDirection::X => qubit.y,
        UDirection::Y => qubit.x,
        UDirection::Z => unreachable!("a spatial wall has an X or Y axis"),
    }
}

/// Coordinates along `side`'s seam-adjacent data column.
///
/// The `d` interior rows are always there; a perpendicular arm opens the cube's
/// perpendicular edge, which activates that boundary cell's outward corners
/// and extends the column one row past the wall's end.
fn has_seam_data(distance: u32, key: SpatialHadamardKey, side: WallSide, along: i32) -> bool {
    let d = distance as i32;
    match along {
        -1 => key.arm(side, false),
        along if along == 2 * d + 1 => key.arm(side, true),
        along => (1..2 * d).contains(&along),
    }
}

/// Whether `along` is one of the two rows a perpendicular arm adds. Those
/// qubits sit on an open spatial edge, so their cube prepares and reads them
/// out unconditionally — the same override `grid.rs` applies.
fn is_arm_row(distance: u32, along: i32) -> bool {
    along == -1 || along == 2 * distance as i32 + 1
}

/// The wall's extended stabilizers, bottom row first.
///
/// One per measure row of the cubes' cell grid, minus the end row whose colour
/// disagrees with the cubes' wall-perpendicular boundary basis: there the cubes
/// keep their own weight-2 boundary plaquettes, which share exactly one data
/// qubit with the would-be end tile and would anticommute with it. The two end
/// rows always disagree with each other (`d` is odd), so exactly one survives.
pub(super) fn wall_tiles(distance: u32, key: SpatialHadamardKey) -> Vec<WallTile> {
    let d = distance as i32;
    let mut tiles = Vec::with_capacity(distance as usize + 1);
    let (minus_corners, plus_corners) = match key.axis {
        UDirection::X => ([Corner::TL, Corner::BL], [Corner::TR, Corner::BR]),
        UDirection::Y => ([Corner::BR, Corner::BL], [Corner::TR, Corner::TL]),
        UDirection::Z => unreachable!("a spatial wall has an X or Y axis"),
    };
    // Pair all d surviving rows bijectively with the d inward seam sites.
    let shift = if checkerboard_basis(wall_coord(key.axis, 2 * d, 0)) == key.boundary_basis {
        1
    } else {
        -1
    };
    for along in (0..=2 * d).step_by(2) {
        let minus = wall_coord(key.axis, 2 * d, along);
        let plus = wall_coord(key.axis, 2 * d + 2, along);
        let basis = checkerboard_basis(minus);
        if (along == 0 || along == 2 * d) && basis != key.boundary_basis {
            continue;
        }
        let half = |anchor: IVec2, side: WallSide, corners: [Corner; 2]| {
            corners
                .into_iter()
                .filter_map(|corner| {
                    let qubit = anchor + corner.to_ivec2();
                    has_seam_data(distance, key, side, along_coord(key.axis, qubit))
                        .then_some(qubit)
                })
                .collect::<SmallVec<[IVec2; 2]>>()
        };
        tiles.push(WallTile {
            link: wall_coord(key.axis, 2 * d + 1, along + shift),
            minus,
            plus,
            basis,
            minus_data: half(minus, key.minus, minus_corners),
            plus_data: half(plus, key.plus, plus_corners),
        });
    }
    tiles
}

/// Which temporal face a collapse map describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Face {
    Init,
    Meas,
}

/// The data qubits the wall collapses at `face`, in their owning cube's temporal
/// basis. Mirrors the cube rule: collapse unless a pipe carries the state across
/// that face, and always on an open spatial edge.
pub(super) fn collapse_map(
    distance: u32,
    key: SpatialHadamardKey,
    tiles: &[WallTile],
    face: Face,
) -> crate::FxMap<IVec2, Basis> {
    let mut map = crate::FxMap::default();
    let mut collect = |data: &SmallVec<[IVec2; 2]>, side: WallSide| {
        let collapses = !side.connectivity.has_pipe(match face {
            Face::Init => Direction::ZMINUS,
            Face::Meas => Direction::ZPLUS,
        });
        for &qubit in data {
            let on_arm = is_arm_row(distance, along_coord(key.axis, qubit));
            if collapses || on_arm {
                let basis = if on_arm && side.flip_arm_on == Some(face) {
                    side.temporal_basis.flip()
                } else {
                    side.temporal_basis
                };
                map.insert(qubit, basis);
            }
        }
    };
    for tile in tiles {
        collect(&tile.minus_data, key.minus);
        collect(&tile.plus_data, key.plus);
    }
    map
}

/// Pipe-frame crossing key: the plus-side Pauli is the minus-side Pauli flipped.
pub(super) fn crossing_key(axis: UDirection, minus_pauli: Pauli) -> LocalStabilizer {
    let (minus, plus) = match axis {
        UDirection::X => (Direction::XMINUS, Direction::XPLUS),
        UDirection::Y => (Direction::YMINUS, Direction::YPLUS),
        UDirection::Z => unreachable!("a spatial wall has an X or Y axis"),
    };
    LocalStabilizer::isolated(Pauli::I)
        .with_arm(minus, minus_pauli, false)
        .with_arm(plus, minus_pauli.flip(), false)
}
