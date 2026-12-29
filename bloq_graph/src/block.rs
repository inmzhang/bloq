//! Block, pipe, and moving-block geometry primitives.

use std::cmp::Ordering;

use bloq_utils::{Basis, Direction, PauliBasis, PortRole, RGBA, UDirection};
use glam::{IVec2, IVec3};
use smallvec::SmallVec;
use strum::{Display, EnumString};

use crate::{BlockGraphError, CubeHeight};

/// Reserved/connectable cell offsets; ordinary single-cell blocks stay on the
/// stack so hot placement and validation loops do not allocate.
pub(crate) type Offsets = SmallVec<IVec3, 2>;

/// Errors produced when constructing or converting block kinds.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum BlockError {
    /// The three axis bases do not encode a supported cube orientation.
    #[error("invalid bases for CubeKind: {0:?}")]
    InvalidCubeBases([Basis; 3]),
    /// A spatial cube orientation was used as a walking boundary.
    #[error("spatial cube kind {0} is not a valid Walking boundary kind")]
    SpatialCubeNotWalkingBoundary(CubeKind),
    /// A walking displacement is zero or leaves the adjacent 3-by-3 plane.
    #[error(
        "invalid Walking movement vector {0}; expected one of (+/-1,0), (0,+/-1), or (+/-1,+/-1)"
    )]
    InvalidWalkingMovement(IVec2),
    /// A patch-rotation displacement is zero or leaves the adjacent 3-by-3 plane.
    #[error(
        "invalid PatchRotation movement vector {0}; expected one of (+/-1,0), (0,+/-1), or (+/-1,+/-1)"
    )]
    InvalidPatchRotationMovement(IVec2),
    /// A gradual rotation must expand in the spatial plane.
    #[error("gradual rotation growth must be along X or Y, got {0}")]
    InvalidGradualRotation(GradualRotation),
    /// Text does not name a supported block kind.
    #[error("invalid BlockKind: {0}")]
    InvalidBlockKind(String),
    /// A cube height was assigned to a non-cube block.
    #[error("cube height can only be set on cube blocks, got {0}")]
    CubeHeightOnNonCube(BlockKind),
    /// A display color was assigned to a non-port block.
    #[error("port color can only be set on Port blocks, got {0}")]
    PortColorOnNonPort(BlockKind),
    /// A port role was assigned to a non-port block.
    #[error("port role can only be set on Port blocks, got {0}")]
    PortRoleOnNonPort(BlockKind),
    /// A symbolic cube height is zero or negative.
    #[error("cube height {numerator}d/{denominator} is not positive")]
    NonPositiveCubeHeight {
        /// Unsigned magnitude of the invalid height numerator.
        numerator: u32,
        /// Denominator of the invalid height.
        denominator: u32,
    },
    /// A cube height needs more cells than the graph format supports.
    #[error("cube height occupies {cells} cells, exceeding supported maximum 65535")]
    CubeHeightExceedsRange {
        /// Required number of time-axis cells.
        cells: u32,
    },
    /// A cube footprint extends beyond the coordinate range.
    #[error("cube at z={z} occupying {cells} cells exceeds the graph coordinate range")]
    CubeHeightCoordinateOverflow {
        /// Cube's starting time coordinate.
        z: i32,
        /// Number of cells in the cube footprint.
        cells: u32,
    },
    /// Text does not encode a valid symbolic cube height.
    #[error("invalid cube height expression `{0}`; expected `k*d + n`, e.g. `d`, `2d`, `3d/2-1`")]
    InvalidCubeHeight(String),
}

/// A cube block's boundary orientation, named by the Pauli basis (`X` or `Z`)
/// assigned to each of the three axes in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, EnumString, Display)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CubeKind {
    /// X boundary on x; Z boundaries on y and z.
    XZZ,
    /// Z boundary on x; X boundary on y; Z boundary on z.
    ZXZ,
    /// Z boundaries on x and y; X boundary on z.
    ZZX,
    /// Z boundary on x; X boundaries on y and z.
    ZXX,
    /// X boundaries on x and z; Z boundary on y.
    XZX,
    /// X boundaries on x and y; Z boundary on z.
    XXZ,
}

impl CubeKind {
    /// Returns the per-axis boundary bases in `[x, y, z]` order.
    pub const fn bases(&self) -> [Basis; 3] {
        match self {
            CubeKind::XZZ => [Basis::X, Basis::Z, Basis::Z],
            CubeKind::ZXZ => [Basis::Z, Basis::X, Basis::Z],
            CubeKind::ZZX => [Basis::Z, Basis::Z, Basis::X],
            CubeKind::ZXX => [Basis::Z, Basis::X, Basis::X],
            CubeKind::XZX => [Basis::X, Basis::Z, Basis::X],
            CubeKind::XXZ => [Basis::X, Basis::X, Basis::Z],
        }
    }

    /// Returns the axis whose basis differs from the other two (the correlation
    /// surface normal).
    pub const fn normal_direction(&self) -> UDirection {
        match self {
            CubeKind::XZZ | CubeKind::ZXX => UDirection::X,
            CubeKind::ZXZ | CubeKind::XZX => UDirection::Y,
            CubeKind::ZZX | CubeKind::XXZ => UDirection::Z,
        }
    }

    /// Returns the basis on the [`normal_direction`](Self::normal_direction) axis.
    pub const fn normal_basis(&self) -> Basis {
        self.bases()[self.normal_direction().index()]
    }

    /// Returns whether the normal-axis boundary is X-type.
    pub const fn is_x_type(&self) -> bool {
        matches!(self.normal_basis(), Basis::X)
    }

    /// Returns the boundary basis on the x axis.
    pub const fn x(&self) -> Basis {
        self.bases()[0]
    }

    /// Returns the boundary basis on the y axis.
    pub const fn y(&self) -> Basis {
        self.bases()[1]
    }

    /// Returns the boundary basis on the z axis.
    pub const fn z(&self) -> Basis {
        self.bases()[2]
    }

    /// Returns whether the cube's normal lies along the time (`Z`) axis, making
    /// it a spatial rather than temporal boundary.
    pub const fn is_spatial(&self) -> bool {
        matches!(self, CubeKind::ZZX | CubeKind::XXZ)
    }
}

impl TryFrom<[Basis; 3]> for CubeKind {
    type Error = BlockError;

    fn try_from(bases: [Basis; 3]) -> Result<Self, Self::Error> {
        match bases {
            [Basis::X, Basis::Z, Basis::Z] => Ok(CubeKind::XZZ),
            [Basis::Z, Basis::X, Basis::Z] => Ok(CubeKind::ZXZ),
            [Basis::Z, Basis::Z, Basis::X] => Ok(CubeKind::ZZX),
            [Basis::Z, Basis::X, Basis::X] => Ok(CubeKind::ZXX),
            [Basis::X, Basis::Z, Basis::X] => Ok(CubeKind::XZX),
            [Basis::X, Basis::X, Basis::Z] => Ok(CubeKind::XXZ),
            _ => Err(BlockError::InvalidCubeBases(bases)),
        }
    }
}

/// Boundary orientation of a walking block, restricted to the four temporal
/// (non-spatial) cube orientations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, EnumString, Display)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WalkingBoundaryKind {
    /// X boundary on x; Z boundaries on y and z.
    XZZ,
    /// Z boundary on x; X boundary on y; Z boundary on z.
    ZXZ,
    /// Z boundary on x; X boundaries on y and z.
    ZXX,
    /// X boundaries on x and z; Z boundary on y.
    XZX,
}

impl WalkingBoundaryKind {
    /// All four boundary kinds.
    pub const ALL: [Self; 4] = [Self::ZXZ, Self::ZXX, Self::XZZ, Self::XZX];

    /// Returns the per-axis boundary bases in `[x, y, z]` order.
    ///
    /// Delegates to the equivalent [`CubeKind`] rather than re-tabulating the
    /// rows (not `const`: `From` cannot be called in a const context).
    pub fn bases(&self) -> [Basis; 3] {
        CubeKind::from(*self).bases()
    }

    /// Returns the boundary basis on the x axis.
    pub fn x(&self) -> Basis {
        self.bases()[0]
    }

    /// Returns the boundary basis on the y axis.
    pub fn y(&self) -> Basis {
        self.bases()[1]
    }

    /// Returns the boundary basis on the z axis.
    pub fn z(&self) -> Basis {
        self.bases()[2]
    }

    /// Returns the kind with every `X` and `Z` boundary basis swapped.
    pub const fn flip_xz_basis(&self) -> Self {
        match self {
            WalkingBoundaryKind::XZZ => WalkingBoundaryKind::ZXX,
            WalkingBoundaryKind::ZXZ => WalkingBoundaryKind::XZX,
            WalkingBoundaryKind::ZXX => WalkingBoundaryKind::XZZ,
            WalkingBoundaryKind::XZX => WalkingBoundaryKind::ZXZ,
        }
    }
}

impl TryFrom<CubeKind> for WalkingBoundaryKind {
    type Error = BlockError;

    fn try_from(kind: CubeKind) -> Result<Self, Self::Error> {
        match kind {
            CubeKind::XZZ => Ok(Self::XZZ),
            CubeKind::ZXZ => Ok(Self::ZXZ),
            CubeKind::ZXX => Ok(Self::ZXX),
            CubeKind::XZX => Ok(Self::XZX),
            CubeKind::ZZX | CubeKind::XXZ => Err(BlockError::SpatialCubeNotWalkingBoundary(kind)),
        }
    }
}

impl From<WalkingBoundaryKind> for CubeKind {
    fn from(kind: WalkingBoundaryKind) -> Self {
        match kind {
            WalkingBoundaryKind::XZZ => CubeKind::XZZ,
            WalkingBoundaryKind::ZXZ => CubeKind::ZXZ,
            WalkingBoundaryKind::ZXX => CubeKind::ZXX,
            WalkingBoundaryKind::XZX => CubeKind::XZX,
        }
    }
}

/// A walking block: a boundary orientation plus a diagonal in-plane movement
/// that advances one time layer while shifting the patch by `movement`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WalkingKind {
    boundary: WalkingBoundaryKind,
    #[cfg_attr(feature = "serde", serde(deserialize_with = "checked_step"))]
    movement: IVec2,
}

impl WalkingKind {
    /// The default `ZXZ` boundary moving one cell in `+x`.
    pub const DEFAULT: Self = Self {
        boundary: WalkingBoundaryKind::ZXZ,
        movement: IVec2::new(1, 0),
    };

    /// Constructs a walking kind, validating the movement vector.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::InvalidWalkingMovement`] unless each component of
    /// `movement` is in `-1..=1` and the vector is nonzero.
    pub fn new(boundary: WalkingBoundaryKind, movement: IVec2) -> Result<Self, BlockError> {
        if !is_neighboring_step(movement) {
            return Err(BlockError::InvalidWalkingMovement(movement));
        }
        Ok(Self { boundary, movement })
    }

    /// Returns the walking patch's boundary orientation.
    pub const fn boundary(self) -> WalkingBoundaryKind {
        self.boundary
    }

    /// Returns the in-plane displacement per time layer.
    pub const fn movement(self) -> IVec2 {
        self.movement
    }

    /// Returns the movement as a 3D vector with `+1` on the time axis.
    pub const fn movement_3d(self) -> IVec3 {
        self.movement.extend(1)
    }

    /// Returns a copy with a different boundary orientation.
    pub const fn with_boundary(self, boundary: WalkingBoundaryKind) -> Self {
        Self {
            boundary,
            movement: self.movement,
        }
    }

    /// Returns the end cell reached from `start`.
    ///
    /// # Panics
    ///
    /// Panics if the endpoint exceeds the coordinate range. Use
    /// [`try_end_position`](Self::try_end_position) for untrusted positions.
    pub fn end_position(self, start: IVec3) -> IVec3 {
        self.try_end_position(start)
            .expect("walking endpoint must fit in the i32 coordinate range")
    }

    /// Returns the end cell reached from `start`.
    ///
    /// # Errors
    ///
    /// Returns [`BlockGraphError::CoordinateOverflow`] if the endpoint exceeds
    /// the coordinate range.
    pub fn try_end_position(self, start: IVec3) -> Result<IVec3, BlockGraphError> {
        crate::checked_add_position(start, self.movement_3d())
    }

    /// Returns the two exposed connection endpoints (start and end) as offsets.
    pub fn connectable_offsets(self) -> [IVec3; 2] {
        [IVec3::ZERO, self.movement_3d()]
    }

    /// Returns every cell the block reserves, as offsets from its position.
    pub fn reserved_offsets(self) -> Vec<IVec3> {
        movement_footprint(self.movement_3d())
    }
}

#[cfg(feature = "serde")]
fn checked_step<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<IVec2, D::Error> {
    let step = <IVec2 as serde::Deserialize>::deserialize(deserializer)?;
    is_neighboring_step(step)
        .then_some(step)
        .ok_or_else(|| serde::de::Error::custom("invalid patch movement"))
}

const fn is_neighboring_step(movement: IVec2) -> bool {
    matches!(movement.x, -1..=1)
        && matches!(movement.y, -1..=1)
        && (movement.x != 0 || movement.y != 0)
}

/// Orders two movement steps componentwise. `IVec2` has no `Ord`, which is why
/// both moving-block kinds hand-write `Ord` instead of deriving it.
fn cmp_movement(left: IVec2, right: IVec2) -> Ordering {
    left.x.cmp(&right.x).then_with(|| left.y.cmp(&right.y))
}

/// Reserves the bounding box of the start and end cells, inclusive.
fn movement_footprint(movement: IVec3) -> Vec<IVec3> {
    let x_min = 0.min(movement.x);
    let x_max = 0.max(movement.x);
    let y_min = 0.min(movement.y);
    let y_max = 0.max(movement.y);
    let mut offsets = Vec::new();
    for x in x_min..=x_max {
        for y in y_min..=y_max {
            for z in 0..=movement.z {
                offsets.push(IVec3::new(x, y, z));
            }
        }
    }
    offsets
}

impl Default for WalkingKind {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl PartialOrd for WalkingKind {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for WalkingKind {
    fn cmp(&self, other: &Self) -> Ordering {
        self.boundary
            .cmp(&other.boundary)
            .then_with(|| cmp_movement(self.movement, other.movement))
    }
}

/// An in-place gradual patch rotation. The direction or axis describes the
/// temporary growth of the patch. The output has no spatial displacement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GradualRotation {
    /// Grow on one side, then contract over a second time cell.
    #[strum(to_string = "sequential {0}")]
    Sequential(Direction),
    /// Grow into half of each flanking cell along the given axis.
    #[strum(to_string = "balanced {0}")]
    Balanced(UDirection),
    /// Grow into both flanking cells and measure both wings at once.
    #[strum(to_string = "extended {0}")]
    Extended(UDirection),
}

impl GradualRotation {
    /// Growth direction, using the positive direction for two-sided growth.
    pub const fn direction(self) -> Direction {
        match self {
            Self::Sequential(dir) => dir,
            Self::Balanced(axis) | Self::Extended(axis) => match axis {
                UDirection::X => Direction::XPLUS,
                UDirection::Y => Direction::YPLUS,
                UDirection::Z => Direction::ZPLUS,
            },
        }
    }

    /// Return the same construction with a new growth direction or axis.
    pub const fn with_direction(self, dir: Direction) -> Self {
        match self {
            Self::Sequential(_) => Self::Sequential(dir),
            Self::Balanced(_) => Self::Balanced(dir.as_udirection()),
            Self::Extended(_) => Self::Extended(dir.as_udirection()),
        }
    }

    fn sort_key(self) -> (u8, usize) {
        match self {
            Self::Sequential(dir) => (0, dir.index()),
            Self::Balanced(axis) => (1, axis.index()),
            Self::Extended(axis) => (2, axis.index()),
        }
    }
}

/// The portion of a reserved cell used by a block. Directions refer to the
/// occupied half of the cell, e.g. a patch growing north uses its neighbor's
/// south half.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CellReservation {
    /// Exclusive use of the cell (subject to the walking rules).
    Full,
    /// The positive Y half.
    NorthHalf,
    /// The negative Y half.
    SouthHalf,
    /// The negative X half.
    WestHalf,
    /// The positive X half.
    EastHalf,
}

impl CellReservation {
    /// Whether two reservations occupy complementary halves of one cell.
    pub const fn complements(self, other: Self) -> bool {
        use CellReservation::*;
        matches!(
            (self, other),
            (NorthHalf, SouthHalf)
                | (SouthHalf, NorthHalf)
                | (WestHalf, EastHalf)
                | (EastHalf, WestHalf)
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum RotationPath {
    Displaced(IVec2),
    Gradual(GradualRotation),
}

/// Rotates a patch by 90 degrees, either moving to a neighboring patch
/// (axial or planar), or returning to its original support (gradual).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PatchRotationKind {
    basis: Basis,
    path: RotationPath,
}

impl PatchRotationKind {
    /// The default `X`-basis rotation moving one cell in `+x`.
    pub const DEFAULT: Self = Self {
        basis: Basis::X,
        path: RotationPath::Displaced(IVec2::X),
    };

    /// Constructs a patch-rotation kind, validating the movement vector.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::InvalidPatchRotationMovement`] unless `movement` is
    /// nonzero with both components in `-1..=1`.
    pub fn new(basis: Basis, movement: IVec2) -> Result<Self, BlockError> {
        if !is_neighboring_step(movement) {
            return Err(BlockError::InvalidPatchRotationMovement(movement));
        }
        Ok(Self {
            basis,
            path: RotationPath::Displaced(movement),
        })
    }

    /// Construct a gradual rotation with `basis` on the input's X boundaries.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::InvalidGradualRotation`] for growth along time.
    pub fn gradual(basis: Basis, rotation: GradualRotation) -> Result<Self, BlockError> {
        if !rotation.direction().is_spatial() {
            return Err(BlockError::InvalidGradualRotation(rotation));
        }
        Ok(Self {
            basis,
            path: RotationPath::Gradual(rotation),
        })
    }

    /// Returns the in-place construction, if this is a gradual rotation.
    pub const fn gradual_rotation(self) -> Option<GradualRotation> {
        match self.path {
            RotationPath::Gradual(rotation) => Some(rotation),
            RotationPath::Displaced(_) => None,
        }
    }

    /// Local spatial frame `([right, up], side_basis)` of a validated gradual
    /// rotation, or `None` for displaced rotations.
    ///
    /// Growth proceeds along `-up`, with the moving corners starting at upper
    /// right and lower left. Changing the input X-axis boundary reflects
    /// `right` to preserve the global checkerboard, and `side_basis` is the
    /// initial boundary basis along the `±right` edges.
    pub fn gradual_frame(self) -> Option<([IVec2; 2], Basis)> {
        let rotation = self.gradual_rotation()?;
        let up = -rotation.direction().to_ivec3().truncate();
        let right = IVec2::new(up.y, -up.x);
        let right = if self.basis == Basis::X {
            right
        } else {
            -right
        };
        let side = if right.x == 0 {
            self.basis.flip()
        } else {
            self.basis
        };
        Some(([right, up], side))
    }

    /// Whether a pipe may leave `endpoint` in outward direction `dir`.
    pub fn accepts_pipe_face(self, start: IVec3, endpoint: IVec3, dir: Direction) -> bool {
        if self.is_planar() {
            return self.planar_exposes_face(start, endpoint, dir);
        }
        match dir {
            Direction::ZMINUS => endpoint == start,
            Direction::ZPLUS => self
                .try_end_position(start)
                .is_ok_and(|end| endpoint == end),
            _ => false,
        }
    }

    /// Whether this is a displaced cardinal rotation.
    pub const fn is_axial(self) -> bool {
        matches!(self.path, RotationPath::Displaced(_)) && !self.is_planar()
    }

    /// Returns the construction basis. This is the input X-axis boundary for
    /// gradual rotations and the start corner's time-face basis for planar ones.
    pub const fn basis(self) -> Basis {
        self.basis
    }

    /// Returns the boundary basis on the `x` axis at the start corner.
    pub const fn x_axis_boundary_basis(self) -> Basis {
        if self.movement().x != 0 {
            self.basis.flip()
        } else {
            self.basis
        }
    }

    /// Returns the in-plane displacement from input to output.
    pub const fn movement(self) -> IVec2 {
        match self.path {
            RotationPath::Displaced(movement) => movement,
            RotationPath::Gradual(_) => IVec2::ZERO,
        }
    }

    /// Returns whether the rotation crosses opposite corners in a single time cell.
    pub const fn is_planar(self) -> bool {
        self.movement().x != 0 && self.movement().y != 0
    }

    /// Returns the axis along which the readout basis changes on the top
    /// face of a planar rotation. Axial rotations have no such split.
    pub fn planar_readout_axis(self) -> Option<UDirection> {
        if !self.is_planar() {
            return None;
        }
        let same_sign = self.movement().x == self.movement().y;
        Some(if (self.basis == Basis::Z) == same_sign {
            UDirection::X
        } else {
            UDirection::Y
        })
    }

    /// Returns the corner exposing a given spatial face of the planar footprint.
    /// Both temporal faces are closed.
    pub fn planar_endpoint_offset(self, dir: Direction) -> Option<IVec3> {
        if !self.is_planar() || !dir.is_spatial() {
            return None;
        }
        let end = self.movement_3d();
        Some(if end.dot(dir.to_ivec3()) > 0 {
            end
        } else {
            IVec3::ZERO
        })
    }

    /// Whether the planar footprint exposes this face at the given endpoint.
    pub fn planar_exposes_face(self, start: IVec3, endpoint: IVec3, dir: Direction) -> bool {
        self.planar_endpoint_offset(dir)
            .and_then(|offset| crate::checked_add_position(start, offset).ok())
            == Some(endpoint)
    }

    /// Returns the displacement between the input and output cells.
    pub const fn movement_3d(self) -> IVec3 {
        let two_cells = self.is_axial()
            || matches!(
                self.gradual_rotation(),
                Some(GradualRotation::Sequential(_))
            );
        self.movement().extend(two_cells as i32)
    }

    /// Returns a copy with a different basis.
    pub const fn with_basis(self, basis: Basis) -> Self {
        Self { basis, ..self }
    }

    /// Returns the end cell reached from `start`.
    ///
    /// # Panics
    ///
    /// Panics if the endpoint exceeds the coordinate range. Use
    /// [`try_end_position`](Self::try_end_position) for untrusted positions.
    pub fn end_position(self, start: IVec3) -> IVec3 {
        self.try_end_position(start)
            .expect("patch-rotation endpoint must fit in the i32 coordinate range")
    }

    /// Returns the end cell reached from `start`.
    ///
    /// # Errors
    ///
    /// Returns [`BlockGraphError::CoordinateOverflow`] if the endpoint exceeds
    /// the coordinate range.
    pub fn try_end_position(self, start: IVec3) -> Result<IVec3, BlockGraphError> {
        crate::checked_add_position(start, self.movement_3d())
    }

    /// Returns the two exposed connection endpoints (start and end) as offsets.
    /// They coincide for one-cell gradual rotations.
    pub fn connectable_offsets(self) -> [IVec3; 2] {
        [IVec3::ZERO, self.movement_3d()]
    }

    /// Returns every cell the block reserves, as offsets from its position.
    pub fn reserved_offsets(self) -> Vec<IVec3> {
        match self.gradual_rotation() {
            Some(GradualRotation::Sequential(dir)) => movement_footprint(dir.to_ivec3() + IVec3::Z),
            Some(GradualRotation::Balanced(axis) | GradualRotation::Extended(axis)) => {
                vec![-axis.to_ivec3(), IVec3::ZERO, axis.to_ivec3()]
            }
            None => movement_footprint(self.movement_3d()),
        }
    }

    /// Returns the boundary bases exposed at `endpoint`, or `None` if `endpoint`
    /// is neither the start nor end cell. The bases flip between the two ends.
    /// If both ends coincide this reports the input. Use [`Self::pipe_face_bases`]
    /// to distinguish their pipe faces.
    pub fn bases_at_endpoint(self, start: IVec3, endpoint: IVec3) -> Option<[Basis; 3]> {
        let basis = self.x_axis_boundary_basis();
        let x_basis = if endpoint == start {
            basis
        } else if self
            .try_end_position(start)
            .is_ok_and(|end| endpoint == end)
        {
            basis.flip()
        } else {
            return None;
        };
        Some(if self.is_planar() {
            [x_basis, x_basis, x_basis.flip()]
        } else {
            [x_basis, x_basis.flip(), x_basis]
        })
    }

    /// Returns the bases on the pipe face at `endpoint`, or `None` if `endpoint`
    /// is neither the start nor end cell.
    ///
    /// Axial rotations expose the construction basis in the pipe's frame.
    /// A planar rotation exposes its local spatial and time-face bases.
    /// For coincident gradual endpoints this returns the input frame. Use
    /// [`Self::pipe_face_bases`] for a specific pipe direction.
    pub fn pipe_face_bases_at_endpoint(self, start: IVec3, endpoint: IVec3) -> Option<[Basis; 3]> {
        if self.is_planar() {
            return self.bases_at_endpoint(start, endpoint);
        }
        if endpoint == start {
            Some([self.basis, self.basis.flip(), self.basis])
        } else if self
            .try_end_position(start)
            .is_ok_and(|end| endpoint == end)
        {
            let basis = self.basis.flip();
            Some([basis, basis.flip(), basis])
        } else {
            None
        }
    }

    /// Pipe frame viewed from the block, distinguishing the two temporal
    /// faces even when the input and output occupy the same cell.
    pub fn pipe_face_bases(
        self,
        start: IVec3,
        endpoint: IVec3,
        dir: Direction,
    ) -> Option<[Basis; 3]> {
        if self.movement_3d() == IVec3::ZERO && dir == Direction::ZPLUS && endpoint == start {
            let basis = self.basis.flip();
            return Some([basis, basis.flip(), basis]);
        }
        self.pipe_face_bases_at_endpoint(start, endpoint)
    }
}

impl Default for PatchRotationKind {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl PartialOrd for PatchRotationKind {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PatchRotationKind {
    fn cmp(&self, other: &Self) -> Ordering {
        self.basis
            .cmp(&other.basis)
            .then_with(|| cmp_movement(self.movement(), other.movement()))
            .then_with(|| {
                self.gradual_rotation()
                    .map(GradualRotation::sort_key)
                    .cmp(&other.gradual_rotation().map(GradualRotation::sort_key))
            })
    }
}

/// The two Pauli bases a selective block chooses between when resolved. The
/// resolve condition being true selects the first named basis, false the second.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Display, EnumString)]
#[strum(
    ascii_case_insensitive,
    parse_err_ty = String,
    parse_err_fn = invalid_selective_kind
)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SelectiveKind {
    /// Select between X when true and Y when false.
    XY,
    /// Select between X when true and Z when false.
    XZ,
    /// Select between Y when true and Z when false.
    YZ,
}

impl SelectiveKind {
    /// Returns the Pauli basis chosen when the resolve condition is true.
    pub const fn pauli_if_true(&self) -> PauliBasis {
        match self {
            SelectiveKind::XY | SelectiveKind::XZ => PauliBasis::X,
            SelectiveKind::YZ => PauliBasis::Y,
        }
    }

    /// Returns the Pauli basis chosen when the resolve condition is false.
    pub const fn pauli_if_false(&self) -> PauliBasis {
        match self {
            SelectiveKind::XY => PauliBasis::Y,
            SelectiveKind::XZ | SelectiveKind::YZ => PauliBasis::Z,
        }
    }

    /// Returns the kind with its `X` and `Z` roles swapped.
    pub const fn flip_xz_basis(&self) -> Self {
        match self {
            SelectiveKind::XY => SelectiveKind::YZ,
            SelectiveKind::XZ => SelectiveKind::XZ,
            SelectiveKind::YZ => SelectiveKind::XY,
        }
    }
}

/// The kind of a [`Block`], determining its surface code semantics and lattice
/// footprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Display, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BlockKind {
    /// A single-cell cube with a fixed boundary orientation.
    #[strum(to_string = "{0}")]
    Cube(CubeKind),
    /// A patch that walks diagonally by one cell over one time layer.
    #[strum(to_string = "Walking")]
    Walking(WalkingKind),
    /// A 90-degree axial, planar or gradual patch rotation.
    #[strum(to_string = "PatchRotation")]
    PatchRotation(PatchRotationKind),
    /// A Y-basis preparation, readout or spatial cap.
    Y,
    /// A fixed terminal transversal measurement in the X or Z basis.
    #[strum(to_string = "{0}")]
    Measurement(Basis),
    /// An open connection endpoint (graph input or output).
    #[default]
    Port,
    /// A T-state (magic state) block, lowered via cultivation.
    T,
    /// A selective measurement/preparation block resolved at runtime.
    #[strum(to_string = "{0}")]
    Selective(SelectiveKind),
}

impl BlockKind {
    /// Returns whether this is a cube block.
    pub const fn is_cube(&self) -> bool {
        matches!(self, BlockKind::Cube(_))
    }

    /// Returns whether this is a walking block.
    pub const fn is_walking(&self) -> bool {
        matches!(self, BlockKind::Walking(_))
    }

    /// Returns whether this is a patch-rotation block.
    pub const fn is_patch_rotation(&self) -> bool {
        matches!(self, BlockKind::PatchRotation(_))
    }

    /// Returns the in-place rotation construction, if this block has one.
    pub const fn gradual_rotation(self) -> Option<GradualRotation> {
        match self {
            Self::PatchRotation(kind) => kind.gradual_rotation(),
            _ => None,
        }
    }

    /// Returns whether this block rotates a patch within one spatial layer.
    pub const fn is_planar_rotation(&self) -> bool {
        matches!(self, BlockKind::PatchRotation(kind) if kind.is_planar())
    }

    /// Returns whether this is an open port.
    pub const fn is_port(&self) -> bool {
        matches!(self, BlockKind::Port)
    }

    /// Returns whether this is a native Y boundary.
    pub const fn is_y(&self) -> bool {
        matches!(self, BlockKind::Y)
    }

    /// Returns whether this is a fixed terminal measurement.
    pub const fn is_measurement(&self) -> bool {
        matches!(self, BlockKind::Measurement(_))
    }

    /// Returns whether this is a T-state block.
    pub const fn is_t(&self) -> bool {
        matches!(self, BlockKind::T)
    }

    /// Returns whether this is a runtime-selective block.
    pub const fn is_selective(&self) -> bool {
        matches!(self, BlockKind::Selective(_))
    }

    /// Returns whether the block's behavior is resolved at runtime (selective or
    /// T blocks) rather than fixed at compile time.
    pub const fn is_dynamic(&self) -> bool {
        matches!(self, BlockKind::Selective(_) | BlockKind::T)
    }

    /// Returns a copy with every `X` and `Z` boundary basis swapped.
    ///
    /// # Panics
    ///
    /// Panics if an internally stored cube kind violates its basis invariant.
    pub fn flip_xz_basis(self) -> Self {
        match self {
            BlockKind::Cube(kind) => {
                let bases = kind.bases().map(Basis::flip);
                BlockKind::Cube(
                    CubeKind::try_from(bases)
                        .expect("flipping X/Z bases preserves cube kind validity"),
                )
            }
            BlockKind::Walking(kind) => {
                BlockKind::Walking(kind.with_boundary(kind.boundary().flip_xz_basis()))
            }
            BlockKind::PatchRotation(kind) => {
                BlockKind::PatchRotation(kind.with_basis(kind.basis().flip()))
            }
            BlockKind::Measurement(basis) => BlockKind::Measurement(basis.flip()),
            BlockKind::Selective(kind) => BlockKind::Selective(kind.flip_xz_basis()),
            BlockKind::Y | BlockKind::Port | BlockKind::T => self,
        }
    }

    /// Returns whether the block is Clifford (everything except the T block).
    pub const fn is_clifford(&self) -> bool {
        !self.is_t()
    }

    /// Returns one representative of every block kind, using default parameters
    /// for the parameterized kinds.
    pub const fn all_kinds() -> [BlockKind; 16] {
        [
            BlockKind::Cube(CubeKind::XZZ),
            BlockKind::Cube(CubeKind::ZXZ),
            BlockKind::Cube(CubeKind::ZZX),
            BlockKind::Cube(CubeKind::ZXX),
            BlockKind::Cube(CubeKind::XZX),
            BlockKind::Cube(CubeKind::XXZ),
            BlockKind::Y,
            BlockKind::Measurement(Basis::X),
            BlockKind::Measurement(Basis::Z),
            BlockKind::T,
            BlockKind::Port,
            BlockKind::Walking(WalkingKind::DEFAULT),
            BlockKind::PatchRotation(PatchRotationKind::DEFAULT),
            BlockKind::Selective(SelectiveKind::XY),
            BlockKind::Selective(SelectiveKind::XZ),
            BlockKind::Selective(SelectiveKind::YZ),
        ]
    }

    /// Returns the cells the kind reserves, as offsets from its position.
    ///
    /// Cube height is applied per-block by [`Block::reserved_offsets`], so the
    /// single-cell kinds here reserve only the origin.
    pub fn reserved_offsets(self) -> Offsets {
        match self {
            BlockKind::Walking(kind) => kind.reserved_offsets().into(),
            BlockKind::PatchRotation(kind) => kind.reserved_offsets().into(),
            _ => SmallVec::inline([IVec3::ZERO]),
        }
    }

    /// Portion of a cell used at one of [`Self::reserved_offsets`].
    ///
    /// Callers should pass an offset belonging to [`Self::reserved_offsets`];
    /// offsets outside a Balanced rotation's flanking wings default to
    /// [`CellReservation::Full`].
    pub fn reservation(self, offset: IVec3) -> CellReservation {
        if let Some(GradualRotation::Balanced(axis)) = self.gradual_rotation()
            && (offset == axis.to_ivec3() || offset == -axis.to_ivec3())
        {
            return match offset.to_array() {
                [1, 0, 0] => CellReservation::WestHalf,
                [-1, 0, 0] => CellReservation::EastHalf,
                [0, 1, 0] => CellReservation::SouthHalf,
                [0, -1, 0] => CellReservation::NorthHalf,
                _ => unreachable!("balanced axes are spatial"),
            };
        }
        CellReservation::Full
    }

    /// Returns whether two blocks may both reserve `overlap_pos`.
    ///
    /// Complementary halves of a corridor can coexist. Walking blocks also
    /// permit specific overlaps away from hard endpoints.
    pub fn allows_reserved_overlap(
        self,
        self_pos: IVec3,
        other: BlockKind,
        other_pos: IVec3,
        overlap_pos: IVec3,
    ) -> bool {
        match (self, other) {
            (BlockKind::PatchRotation(_), BlockKind::PatchRotation(_)) => {
                let Some(a) = overlap_pos.checked_sub(self_pos) else {
                    return false;
                };
                let Some(b) = overlap_pos.checked_sub(other_pos) else {
                    return false;
                };
                self.reservation(a).complements(other.reservation(b))
            }
            (BlockKind::Walking(kind), BlockKind::Walking(other_kind)) => {
                walking_walking_overlap_allowed(kind, self_pos, other_kind, other_pos, overlap_pos)
            }
            (BlockKind::Walking(kind), other) => {
                walking_other_overlap_allowed(kind, self_pos, other, other_pos, overlap_pos)
            }
            (other, BlockKind::Walking(kind)) => {
                walking_other_overlap_allowed(kind, other_pos, other, self_pos, overlap_pos)
            }
            _ => false,
        }
    }

    /// Returns the cells that can host pipe connections, as offsets from the
    /// block position.
    pub fn connectable_offsets(self) -> Offsets {
        match self {
            BlockKind::Walking(kind) => kind.connectable_offsets().into(),
            BlockKind::PatchRotation(kind) if kind.movement_3d() != IVec3::ZERO => {
                kind.connectable_offsets().into()
            }
            _ => SmallVec::inline([IVec3::ZERO]),
        }
    }

    /// Returns the block's per-axis boundary bases, or `None` for kinds without
    /// a fixed boundary frame (`Y`, measurement, `Port`, `T`, and selective blocks).
    pub fn bases(self) -> Option<[Basis; 3]> {
        match self {
            BlockKind::Cube(kind) => Some(kind.bases()),
            BlockKind::Walking(kind) => Some(kind.boundary().bases()),
            BlockKind::PatchRotation(kind) => kind.bases_at_endpoint(IVec3::ZERO, IVec3::ZERO),
            BlockKind::Y
            | BlockKind::Measurement(_)
            | BlockKind::Port
            | BlockKind::T
            | BlockKind::Selective(_) => None,
        }
    }

    /// Returns the boundary bases exposed at `endpoint`, or `None` if the block
    /// exposes no connectable endpoint there.
    pub fn bases_at_endpoint(self, block_pos: IVec3, endpoint: IVec3) -> Option<[Basis; 3]> {
        match self {
            BlockKind::Cube(kind) => (endpoint == block_pos).then_some(kind.bases()),
            BlockKind::Walking(kind) => kind
                .connectable_offsets()
                .into_iter()
                .filter_map(|offset| crate::checked_add_position(block_pos, offset).ok())
                .any(|position| position == endpoint)
                .then_some(kind.boundary().bases()),
            BlockKind::PatchRotation(kind) => kind.bases_at_endpoint(block_pos, endpoint),
            BlockKind::Y
            | BlockKind::Measurement(_)
            | BlockKind::Port
            | BlockKind::T
            | BlockKind::Selective(_) => None,
        }
    }

    /// Returns the bases on the pipe face at `endpoint`.
    ///
    /// Matches [`bases_at_endpoint`](Self::bases_at_endpoint) except for axial
    /// rotations, whose pipe faces use the construction basis directly.
    /// Use [`Self::pipe_face_bases`] for the output of a one-cell rotation.
    pub fn pipe_face_bases_at_endpoint(
        self,
        block_pos: IVec3,
        endpoint: IVec3,
    ) -> Option<[Basis; 3]> {
        match self {
            BlockKind::PatchRotation(kind) => kind.pipe_face_bases_at_endpoint(block_pos, endpoint),
            kind => kind.bases_at_endpoint(block_pos, endpoint),
        }
    }

    /// Returns the bases seen by a pipe facing out of this block. Supply
    /// the direction to distinguish the two faces of an in-place rotation.
    pub fn pipe_face_bases(
        self,
        block_pos: IVec3,
        endpoint: IVec3,
        dir: Direction,
    ) -> Option<[Basis; 3]> {
        match self {
            Self::PatchRotation(kind) => kind.pipe_face_bases(block_pos, endpoint, dir),
            _ => self.bases_at_endpoint(block_pos, endpoint),
        }
    }
}

fn walking_other_overlap_allowed(
    kind: WalkingKind,
    walking_pos: IVec3,
    other: BlockKind,
    other_pos: IVec3,
    overlap_pos: IVec3,
) -> bool {
    let Ok(walking_end) = kind.try_end_position(walking_pos) else {
        return false;
    };
    if overlap_pos == walking_pos || overlap_pos == walking_end {
        return false;
    }
    match other {
        BlockKind::Port => other_pos.z == walking_pos.z,
        _ => false,
    }
}

fn walking_walking_overlap_allowed(
    kind: WalkingKind,
    pos: IVec3,
    other_kind: WalkingKind,
    other_pos: IVec3,
    overlap_pos: IVec3,
) -> bool {
    if kind.movement() != other_kind.movement() || pos.z != other_pos.z {
        return false;
    }
    let (Ok(end), Ok(other_end)) = (
        kind.try_end_position(pos),
        other_kind.try_end_position(other_pos),
    ) else {
        return false;
    };
    let hard_endpoint = overlap_pos == pos || overlap_pos == end;
    let other_hard_endpoint = overlap_pos == other_pos || overlap_pos == other_end;
    !(hard_endpoint && other_hard_endpoint)
}

impl std::str::FromStr for BlockKind {
    type Err = BlockError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.to_uppercase();
        if let Ok(cube_kind) = s.parse::<CubeKind>() {
            Ok(BlockKind::Cube(cube_kind))
        } else if s == "Y" {
            Ok(BlockKind::Y)
        } else if s == "X" {
            Ok(BlockKind::Measurement(Basis::X))
        } else if s == "Z" {
            Ok(BlockKind::Measurement(Basis::Z))
        } else if s == "PORT" {
            Ok(BlockKind::Port)
        } else if s == "T" {
            Ok(BlockKind::T)
        } else if let Ok(selective_kind) = s.parse::<SelectiveKind>() {
            Ok(BlockKind::Selective(selective_kind))
        } else {
            Err(BlockError::InvalidBlockKind(s))
        }
    }
}

fn invalid_selective_kind(value: &str) -> String {
    format!("Invalid SelectiveKind: {}", value.to_uppercase())
}

/// Returns whether `tag` is a legal block/pipe tag.
///
/// Tags are non-empty and contain no whitespace, controls, `<`, or `>`.
pub fn is_valid_tag(tag: &str) -> bool {
    !tag.is_empty() && tag.chars().all(is_tag_char)
}

pub(crate) fn is_tag_char(c: char) -> bool {
    !c.is_whitespace() && !c.is_control() && !matches!(c, '<' | '>')
}

/// A single block placed at a 3D lattice position in a [`BlockGraph`](crate::BlockGraph).
///
/// # Examples
///
/// ```
/// use bloq_graph::{Block, BlockKind, CubeKind};
/// use glam::IVec3;
///
/// let block = Block::new(IVec3::ZERO, BlockKind::Cube(CubeKind::ZXZ)).with_tag("entry")?;
/// assert_eq!(block.pos(), IVec3::ZERO);
/// assert_eq!(block.kind(), BlockKind::Cube(CubeKind::ZXZ));
/// assert_eq!(block.tag(), Some("entry"));
/// # Ok::<(), bloq_graph::BlockGraphError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Block {
    pub(crate) pos: IVec3,
    pub(crate) kind: BlockKind,
    pub(crate) height: CubeHeight,
    pub(crate) port_color: Option<RGBA>,
    pub(crate) port_role: PortRole,
    pub(crate) tag: String,
}

impl std::fmt::Display for Block {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.kind {
            BlockKind::Walking(kind) => {
                write!(f, "walk {} {} ->", kind.boundary(), self.pos)?;
                match kind.try_end_position(self.pos) {
                    Ok(end) => write!(f, " {end}")?,
                    Err(_) => write!(f, " [endpoint overflows i32]")?,
                }
            }
            BlockKind::PatchRotation(kind) if let Some(rotation) = kind.gradual_rotation() => {
                write!(f, "rotate {} {} {}", kind.basis(), rotation, self.pos)?;
            }
            BlockKind::PatchRotation(kind) => {
                write!(f, "rotate {} {} ->", kind.basis(), self.pos)?;
                match kind.try_end_position(self.pos) {
                    Ok(end) => write!(f, " {end}")?,
                    Err(_) => write!(f, " [endpoint overflows i32]")?,
                }
            }
            kind => {
                write!(f, "{} {}", kind, self.pos)?;
                if !self.height.is_default() && kind.is_cube() {
                    write!(f, " height={}", self.height)?;
                }
                if let Some(color) = self.port_color {
                    write!(f, " color={:02x}{:02x}{:02x}", color.r, color.g, color.b)?;
                }
                if self.port_role != PortRole::Auto {
                    write!(f, " role={}", self.port_role.as_str())?;
                }
            }
        }
        if !self.tag.is_empty() {
            write!(f, " <{}>", self.tag)?;
        }
        Ok(())
    }
}

impl PartialOrd for Block {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Block {
    fn cmp(&self, other: &Self) -> Ordering {
        self.tag
            .is_empty()
            .cmp(&other.tag.is_empty())
            .then_with(|| self.tag.cmp(&other.tag))
            .then_with(|| self.pos.to_array().cmp(&other.pos.to_array()))
            .then_with(|| self.kind.cmp(&other.kind))
            .then_with(|| self.height.cmp(&other.height))
            .then_with(|| self.port_color.cmp(&other.port_color))
            .then_with(|| self.port_role.cmp(&other.port_role))
    }
}

impl Default for Block {
    fn default() -> Self {
        Self::new(IVec3::ZERO, BlockKind::default())
    }
}

impl Block {
    /// Create an untagged block.
    pub fn new(pos: impl Into<IVec3>, kind: impl Into<BlockKind>) -> Self {
        Self {
            pos: pos.into(),
            kind: kind.into(),
            height: CubeHeight::DEFAULT,
            port_color: None,
            port_role: PortRole::Auto,
            tag: String::new(),
        }
    }

    /// Returns the block's anchor position.
    pub fn pos(&self) -> IVec3 {
        self.pos
    }

    /// Returns the block kind.
    pub fn kind(&self) -> BlockKind {
        self.kind
    }

    /// Returns the symbolic cube height, always [`CubeHeight::DEFAULT`] for
    /// non-cube kinds.
    pub fn height(&self) -> CubeHeight {
        if self.kind.is_cube() {
            self.height
        } else {
            CubeHeight::DEFAULT
        }
    }

    /// Syndrome duration that must agree across a spatial connection.
    pub(crate) fn spatial_height(&self) -> Option<CubeHeight> {
        (self.kind.is_cube() || self.kind.is_planar_rotation()).then(|| self.height())
    }

    /// Returns how many lattice cells the block occupies along the time axis:
    /// the *footprint* half of [`height`](Self::height), driving positioning,
    /// occupancy, connectivity and visualization. Not the compiled round count
    /// ([`CubeHeight::rounds`](crate::CubeHeight::rounds)) — `height=d/2` occupies
    /// one cell but compiles to `ceil(d/2)` rounds.
    pub fn height_cells(&self) -> u32 {
        self.height().cells()
    }

    /// Returns the block with its cube height set to `height`.
    ///
    /// # Errors
    ///
    /// Returns a [`BlockError`] if the block is not a cube, or if the
    /// resulting footprint leaves the coordinate range.
    pub fn with_height(mut self, height: CubeHeight) -> Result<Self, BlockError> {
        self.set_height_checked(height)?;
        Ok(self)
    }

    /// Returns this Port's display color, or `None` for non-Ports.
    pub fn port_color(&self) -> Option<RGBA> {
        self.kind
            .is_port()
            .then_some(self.port_color.unwrap_or(RGBA::PORT_GRAY))
    }

    /// Sets this Port's RGB display color. Alpha stays fixed and default gray is
    /// omitted from serialization.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::PortColorOnNonPort`] for a non-Port block.
    pub fn with_port_color(mut self, rgb: [u8; 3]) -> Result<Self, BlockError> {
        self.set_port_color_checked(rgb)?;
        Ok(self)
    }

    /// Returns this Port's assigned direction, or `None` for non-Ports.
    pub fn port_role(&self) -> Option<PortRole> {
        self.kind.is_port().then_some(self.port_role)
    }

    /// Assigns this Port's role.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::PortRoleOnNonPort`] if this is not a Port block.
    pub fn with_port_role(mut self, role: PortRole) -> Result<Self, BlockError> {
        self.set_port_role_checked(role)?;
        Ok(self)
    }

    /// Returns the nonempty user tag, if present.
    pub fn tag(&self) -> Option<&str> {
        (!self.tag.is_empty()).then_some(self.tag.as_str())
    }

    /// Returns the block tagged with `tag`. An empty `tag` clears the tag.
    ///
    /// # Errors
    ///
    /// Returns [`BlockGraphError::InvalidTag`] unless `tag` is empty or
    /// satisfies [`is_valid_tag`]; an invalid tag would not survive a
    /// [`to_blog_text`](crate::BlockGraph::to_blog_text) round-trip.
    pub fn with_tag(mut self, tag: impl Into<String>) -> Result<Self, BlockGraphError> {
        self.set_tag(tag)?;
        Ok(self)
    }

    /// Returns a copy of the block translated by `offset`.
    ///
    /// # Panics
    ///
    /// Panics if the translated footprint exceeds the coordinate range. Use
    /// [`try_with_shift`](Self::try_with_shift) for untrusted offsets.
    pub fn with_shift(&self, offset: impl Into<IVec3>) -> Self {
        self.try_with_shift(offset)
            .expect("shifted block footprint must fit in the i32 coordinate range")
    }

    /// Returns a copy of the block translated by `offset`.
    ///
    /// # Errors
    ///
    /// Returns [`BlockGraphError::CoordinateOverflow`] if any translated
    /// footprint cell exceeds the coordinate range.
    pub fn try_with_shift(&self, offset: impl Into<IVec3>) -> Result<Self, BlockGraphError> {
        let pos = crate::checked_add_position(self.pos, offset.into())?;
        for relative in self.reserved_offsets() {
            crate::checked_add_position(pos, relative)?;
        }
        let mut shifted = self.clone();
        shifted.pos = pos;
        Ok(shifted)
    }

    /// Returns every cell the block occupies, as offsets from its position.
    ///
    /// A cube reserves one cell per height cell; other kinds defer to
    /// [`BlockKind::reserved_offsets`].
    pub fn reserved_offsets(&self) -> Offsets {
        match self.kind {
            BlockKind::Cube(_) => (0..self.height_cells_i32())
                .map(|z| IVec3::new(0, 0, z))
                .collect(),
            kind => kind.reserved_offsets(),
        }
    }

    /// Count entries in the spatial index without expanding tall cubes.
    /// Each owner of a shared corridor contributes one entry.
    pub(crate) fn reserved_cell_count(&self) -> usize {
        match self.kind {
            BlockKind::Cube(_) => self.height_cells() as usize,
            kind => kind.reserved_offsets().len(),
        }
    }

    pub(crate) fn checked_reserved_positions(&self) -> Result<Vec<IVec3>, BlockGraphError> {
        self.reserved_offsets()
            .into_iter()
            .map(|offset| crate::checked_add_position(self.pos, offset))
            .collect()
    }

    /// Returns the cells that can host pipe connections, as offsets from the
    /// block position.
    ///
    /// A multi-cell cube exposes its bottom and top cells; other kinds defer to
    /// [`BlockKind::connectable_offsets`].
    pub fn connectable_offsets(&self) -> Offsets {
        match self.kind {
            BlockKind::Cube(_) if self.height_cells() > 1 => {
                SmallVec::inline([IVec3::ZERO, IVec3::new(0, 0, self.height_cells_i32() - 1)])
            }
            kind => kind.connectable_offsets(),
        }
    }

    /// Iterates over the absolute cells the block reserves, skipping any that
    /// would leave the `i32` lattice.
    fn reserved_positions(&self) -> impl Iterator<Item = IVec3> + '_ {
        self.reserved_offsets()
            .into_iter()
            .filter_map(|offset| crate::checked_add_position(self.pos, offset).ok())
    }

    /// Iterates over the absolute cells the block exposes for pipe connections,
    /// skipping any that would leave the `i32` lattice.
    fn connectable_positions(&self) -> impl Iterator<Item = IVec3> + '_ {
        self.connectable_offsets()
            .into_iter()
            .filter_map(|offset| crate::checked_add_position(self.pos, offset).ok())
    }

    /// Returns whether the block reserves the cell at `position`.
    pub(crate) fn occupies_position(&self, position: IVec3) -> bool {
        self.reserved_positions()
            .any(|occupied| occupied == position)
    }

    /// Returns whether the block reserves any cell in time layer `z`.
    pub fn occupies_layer(&self, z: i32) -> bool {
        self.reserved_offsets()
            .into_iter()
            .filter_map(|offset| self.pos.z.checked_add(offset.z))
            .any(|occupied_z| occupied_z == z)
    }

    /// Returns the boundary bases exposed at the connectable `endpoint`, or
    /// `None` if the block exposes no endpoint there.
    pub fn bases_at_endpoint(&self, endpoint: IVec3) -> Option<[Basis; 3]> {
        match self.kind {
            BlockKind::Cube(kind) => self
                .connectable_positions()
                .any(|position| position == endpoint)
                .then_some(kind.bases()),
            kind => kind.bases_at_endpoint(self.pos, endpoint),
        }
    }

    /// Returns the exposed connectable endpoint facing `dir`.
    ///
    /// Multi-span blocks can reserve interior cells that are not valid external
    /// endpoints; for example a multi-cell cube resolves `+Z` to its top cell.
    pub fn endpoint_for_direction(&self, dir: Direction) -> IVec3 {
        if let BlockKind::PatchRotation(kind) = self.kind
            && let Some(offset) = kind.planar_endpoint_offset(dir)
        {
            return crate::checked_add_position(self.pos, offset).unwrap_or(self.pos);
        }
        self.connectable_positions()
            .find(|endpoint| {
                crate::checked_add_position(*endpoint, dir.to_ivec3())
                    .ok()
                    .is_none_or(|neighbor| !self.occupies_position(neighbor))
            })
            .unwrap_or(self.pos)
    }

    pub(crate) fn set_kind(&mut self, kind: BlockKind) {
        self.kind = kind;
        if !self.kind.is_cube() {
            self.height = CubeHeight::DEFAULT;
        }
        if !self.kind.is_port() {
            self.port_color = None;
            self.port_role = PortRole::Auto;
        }
    }

    // An empty tag means "untagged" (the writer omits it), so it clears rather
    // than errors — the editor clears tags by submitting an empty string.
    pub(crate) fn set_tag(&mut self, tag: impl Into<String>) -> Result<(), BlockGraphError> {
        let tag = tag.into();
        if !tag.is_empty() && !is_valid_tag(&tag) {
            return Err(BlockGraphError::InvalidTag { tag });
        }
        self.tag = tag;
        Ok(())
    }

    fn set_height_checked(&mut self, height: CubeHeight) -> Result<(), BlockError> {
        if !self.kind.is_cube() {
            return Err(BlockError::CubeHeightOnNonCube(self.kind));
        }
        // `CubeHeight::new` is the only constructor and already caps cells at
        // `MAX_CUBE_HEIGHT_CELLS`, so `cells - 1` always fits an `i32`.
        let cells = height.cells();
        if self.pos.z.checked_add(cells as i32 - 1).is_none() {
            return Err(BlockError::CubeHeightCoordinateOverflow {
                z: self.pos.z,
                cells,
            });
        }
        self.height = height;
        Ok(())
    }

    pub(crate) fn set_port_color_checked(&mut self, rgb: [u8; 3]) -> Result<(), BlockError> {
        if !self.kind.is_port() {
            return Err(BlockError::PortColorOnNonPort(self.kind));
        }
        let color = RGBA {
            r: rgb[0],
            g: rgb[1],
            b: rgb[2],
            a: RGBA::PORT_GRAY.a,
        };
        self.port_color = (color != RGBA::PORT_GRAY).then_some(color);
        Ok(())
    }

    pub(crate) fn set_port_role_checked(&mut self, role: PortRole) -> Result<(), BlockError> {
        if !self.kind.is_port() {
            return Err(BlockError::PortRoleOnNonPort(self.kind));
        }
        self.port_role = role;
        Ok(())
    }

    fn height_cells_i32(&self) -> i32 {
        i32::try_from(self.height_cells()).expect("cube height cells are bounded by 65535")
    }
}

/// A directed pipe connecting one block to an adjacent block.
///
/// # Examples
///
/// ```
/// use bloq_graph::{Direction, Pipe};
/// use glam::IVec3;
///
/// let pipe = Pipe::new(IVec3::ZERO, Direction::ZPLUS)
///     .with_hadamard()
///     .with_tag("bridge")?;
/// assert_eq!(pipe.src(), IVec3::ZERO);
/// assert_eq!(pipe.dir(), Direction::ZPLUS);
/// assert!(pipe.is_hadamard());
/// assert_eq!(pipe.tag(), Some("bridge"));
/// # Ok::<(), bloq_graph::BlockGraphError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Pipe {
    pub(crate) src: IVec3,
    pub(crate) dir: Direction,
    pub(crate) hadamard: bool,
    pub(crate) tag: String,
}

impl std::fmt::Display for Pipe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.display_with_ids(|_| None))
    }
}

impl Pipe {
    pub(crate) fn display_with_ids(&self, p2i: impl Fn(IVec3) -> Option<u32>) -> String {
        let source = p2i(self.src)
            .map(|id| id.to_string())
            .unwrap_or_else(|| self.src.to_string());
        let tag = if self.tag.is_empty() {
            String::new()
        } else {
            format!(" <{}>", self.tag)
        };
        format!(
            "{source} {} {}{tag}",
            if self.hadamard { "-H>" } else { "->" },
            self.dir
        )
    }

    /// Create an untagged, non-Hadamard pipe.
    pub fn new(src: impl Into<IVec3>, dir: impl Into<Direction>) -> Self {
        Self {
            src: src.into(),
            dir: dir.into(),
            hadamard: false,
            tag: String::new(),
        }
    }

    /// Returns the pipe's canonical source position.
    pub fn src(&self) -> IVec3 {
        self.src
    }

    /// Returns the direction from source to destination.
    pub fn dir(&self) -> Direction {
        self.dir
    }

    /// Outgoing direction viewed from either incident endpoint.
    pub fn direction_from(&self, endpoint: IVec3) -> Option<Direction> {
        if endpoint == self.src {
            Some(self.dir)
        } else {
            (self.try_dst().ok() == Some(endpoint)).then(|| self.dir.negate())
        }
    }

    /// Returns whether the pipe carries a Hadamard basis change.
    pub fn is_hadamard(&self) -> bool {
        self.hadamard
    }

    /// Returns the nonempty user tag, if present.
    pub fn tag(&self) -> Option<&str> {
        (!self.tag.is_empty()).then_some(self.tag.as_str())
    }

    /// Returns this pipe marked as a Hadamard pipe.
    pub fn with_hadamard(mut self) -> Self {
        self.hadamard = true;
        self
    }

    /// Returns the pipe tagged with `tag`. An empty `tag` clears the tag.
    ///
    /// # Errors
    ///
    /// Returns [`BlockGraphError::InvalidTag`] unless `tag` is empty or
    /// satisfies [`is_valid_tag`]; an invalid tag would not survive a
    /// [`to_blog_text`](crate::BlockGraph::to_blog_text) round-trip.
    pub fn with_tag(mut self, tag: impl Into<String>) -> Result<Self, BlockGraphError> {
        self.set_tag(tag)?;
        Ok(self)
    }

    /// Returns the source and destination positions as a `(src, dst)` pair.
    ///
    /// # Panics
    ///
    /// Panics if stepping from the source exceeds the coordinate range. Use
    /// [`try_endpoints`](Self::try_endpoints) for untrusted pipes.
    pub fn endpoints(&self) -> (IVec3, IVec3) {
        self.try_endpoints()
            .expect("pipe destination must fit in the i32 coordinate range")
    }

    /// Returns the source and destination positions as a `(src, dst)` pair.
    ///
    /// # Errors
    ///
    /// Returns [`BlockGraphError::CoordinateOverflow`] if stepping from the
    /// source exceeds the coordinate range.
    pub fn try_endpoints(&self) -> Result<(IVec3, IVec3), BlockGraphError> {
        Ok((self.src, self.try_dst()?))
    }

    /// Returns the destination position (`src` stepped one cell along `dir`).
    ///
    /// # Panics
    ///
    /// Panics if stepping from the source exceeds the coordinate range. Use
    /// [`try_dst`](Self::try_dst) for untrusted pipes.
    pub fn dst(&self) -> IVec3 {
        self.try_dst()
            .expect("pipe destination must fit in the i32 coordinate range")
    }

    /// Returns the destination position (`src` stepped one cell along `dir`).
    ///
    /// # Errors
    ///
    /// Returns [`BlockGraphError::CoordinateOverflow`] if stepping from the
    /// source exceeds the coordinate range.
    pub fn try_dst(&self) -> Result<IVec3, BlockGraphError> {
        crate::checked_add_position(self.src, self.dir.to_ivec3())
    }

    /// Returns a copy of the pipe translated by `offset`.
    ///
    /// # Panics
    ///
    /// Panics if either translated endpoint exceeds the coordinate range. Use
    /// [`try_with_shift`](Self::try_with_shift) for untrusted offsets.
    pub fn with_shift(&self, offset: impl Into<IVec3>) -> Self {
        self.try_with_shift(offset)
            .expect("shifted pipe endpoints must fit in the i32 coordinate range")
    }

    /// Returns a copy of the pipe translated by `offset`.
    ///
    /// # Errors
    ///
    /// Returns [`BlockGraphError::CoordinateOverflow`] if either translated
    /// endpoint exceeds the coordinate range.
    pub fn try_with_shift(&self, offset: impl Into<IVec3>) -> Result<Self, BlockGraphError> {
        let offset = offset.into();
        let src = crate::checked_add_position(self.src, offset)?;
        crate::checked_add_position(src, self.dir.to_ivec3())?;
        Ok(Self {
            src,
            dir: self.dir,
            hadamard: self.hadamard,
            tag: self.tag.clone(),
        })
    }

    // See `Block::set_tag`: an empty tag clears rather than errors.
    pub(crate) fn set_tag(&mut self, tag: impl Into<String>) -> Result<(), BlockGraphError> {
        let tag = tag.into();
        if !tag.is_empty() && !is_valid_tag(&tag) {
            return Err(BlockGraphError::InvalidTag { tag });
        }
        self.tag = tag;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_rotation_x_axis_boundary_basis_matches_construction_frame() {
        for (basis, movement, expected) in [
            (Basis::X, IVec2::NEG_X, Basis::Z),
            (Basis::X, IVec2::X, Basis::Z),
            (Basis::X, IVec2::NEG_Y, Basis::X),
            (Basis::X, IVec2::Y, Basis::X),
            (Basis::Z, IVec2::NEG_X, Basis::X),
            (Basis::Z, IVec2::X, Basis::X),
            (Basis::Z, IVec2::NEG_Y, Basis::Z),
            (Basis::Z, IVec2::Y, Basis::Z),
        ] {
            assert_eq!(
                PatchRotationKind::new(basis, movement)
                    .unwrap()
                    .x_axis_boundary_basis(),
                expected
            );
        }
    }

    #[test]
    fn test_block_kind_from_str_stays_canonical_for_selectives() {
        assert_eq!(
            "YZ".parse::<BlockKind>().unwrap(),
            BlockKind::Selective(SelectiveKind::YZ)
        );
        "ZY".parse::<BlockKind>().unwrap_err();
    }

    #[test]
    fn measurement_kind_round_trips_and_flips() {
        for (text, basis) in [("X", Basis::X), ("Z", Basis::Z)] {
            let kind = BlockKind::Measurement(basis);
            assert_eq!(text.parse::<BlockKind>().unwrap(), kind);
            assert_eq!(kind.to_string(), text);
            assert_eq!(kind.flip_xz_basis(), BlockKind::Measurement(basis.flip()));
        }
        for old in ["MX", "MZ", "TransversalX", "TransversalZ"] {
            old.parse::<BlockKind>().unwrap_err();
        }
    }

    #[test]
    fn with_tag_rejects_tags_the_parser_cannot_read_back() {
        for bad in ["has space", "angle>bracket", "angle<bracket", "nul\0byte"] {
            let block = Block::new(IVec3::ZERO, BlockKind::Port).with_tag(bad);
            assert!(
                matches!(block, Err(BlockGraphError::InvalidTag { .. })),
                "tag {bad:?} should be rejected"
            );
            let pipe = Pipe::new(IVec3::ZERO, Direction::ZPLUS).with_tag(bad);
            assert!(
                matches!(pipe, Err(BlockGraphError::InvalidTag { .. })),
                "tag {bad:?} should be rejected"
            );
        }
    }

    #[test]
    fn empty_tag_clears_instead_of_erroring() {
        // The editor clears a tag by submitting an empty string; internally an
        // empty tag already means "untagged" and the writer omits it.
        let block = Block::new(IVec3::ZERO, BlockKind::Port)
            .with_tag("kept")
            .expect("valid tag")
            .with_tag("")
            .expect("empty tag clears");
        assert_eq!(block.tag(), None);

        let pipe = Pipe::new(IVec3::ZERO, Direction::ZPLUS)
            .with_tag("kept")
            .expect("valid tag")
            .with_tag("")
            .expect("empty tag clears");
        assert_eq!(pipe.tag(), None);
    }

    #[test]
    fn cube_height_footprint_is_bounded_before_reserved_offset_allocation() {
        let near_top = Block::new(IVec3::new(0, 0, i32::MAX), BlockKind::Cube(CubeKind::ZXZ));
        assert!(matches!(
            near_top
                .clone()
                .with_height("2d".parse().expect("valid height")),
            Err(BlockError::CubeHeightCoordinateOverflow { .. })
        ));
        // A sub-unit height stays single-cell, so it fits where `2d` does not.
        near_top
            .with_height("d/2".parse().expect("valid height"))
            .unwrap();
    }

    #[test]
    fn cube_height_is_cube_only_and_resets_with_the_kind() {
        let port = Block::new(IVec3::ZERO, BlockKind::Port);
        assert!(matches!(
            port.with_height("2d".parse().expect("valid height")),
            Err(BlockError::CubeHeightOnNonCube(BlockKind::Port))
        ));

        let mut cube = Block::new(IVec3::ZERO, BlockKind::Cube(CubeKind::ZXZ))
            .with_height("2d".parse().expect("valid height"))
            .expect("cube accepts a height");
        assert_eq!(cube.height_cells(), 2);
        cube.set_kind(BlockKind::Y);
        assert_eq!(cube.height(), CubeHeight::DEFAULT);
        assert_eq!(cube.height_cells(), 1);
    }

    #[test]
    fn port_color_is_port_only_and_keeps_default_alpha() {
        let mut port = Block::new(IVec3::ZERO, BlockKind::Port)
            .with_port_color([0xeb, 0x40, 0x34])
            .expect("Port accepts a color");
        assert_eq!(
            port.port_color(),
            Some(RGBA::from_hex(0xeb4034, RGBA::PORT_GRAY.a))
        );
        assert_eq!(port.to_string(), "Port [0, 0, 0] color=eb4034");

        port.set_kind(BlockKind::Y);
        assert_eq!(port.port_color(), None);
        assert!(matches!(
            port.with_port_color([0, 0, 0]),
            Err(BlockError::PortColorOnNonPort(BlockKind::Y))
        ));
    }

    #[test]
    fn pipe_shift_validates_the_translated_endpoints() {
        let shifted = Pipe::new(IVec3::new(i32::MAX, 0, 0), Direction::XPLUS)
            .try_with_shift(IVec3::NEG_X)
            .expect("translation brings both endpoints into range");

        assert_eq!(
            shifted.try_endpoints().unwrap(),
            (IVec3::new(i32::MAX - 1, 0, 0), IVec3::new(i32::MAX, 0, 0),)
        );
    }

    #[test]
    fn moving_block_queries_handle_unrepresentable_endpoints() {
        let start = IVec3::splat(i32::MAX);
        let wrapped_endpoint = IVec3::splat(i32::MIN);
        let walking = WalkingKind::new(WalkingBoundaryKind::ZXZ, IVec2::ONE).unwrap();
        let rotation = PatchRotationKind::new(Basis::X, IVec2::X).unwrap();

        walking.try_end_position(start).unwrap_err();
        rotation.try_end_position(start).unwrap_err();

        for kind in [
            BlockKind::Walking(walking),
            BlockKind::PatchRotation(rotation),
        ] {
            let block = Block::new(start, kind);
            assert!(!block.occupies_position(wrapped_endpoint));
            assert!(!block.occupies_layer(i32::MIN));
            assert!(block.bases_at_endpoint(wrapped_endpoint).is_none());
            assert!(kind.bases_at_endpoint(start, wrapped_endpoint).is_none());
            assert!(
                kind.pipe_face_bases_at_endpoint(start, wrapped_endpoint)
                    .is_none()
            );
            assert!(block.to_string().contains("[endpoint overflows i32]"));
        }
    }
}
