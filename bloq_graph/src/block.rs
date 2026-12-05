//! Block, pipe, and moving-block geometry primitives.

use std::cmp::Ordering;

use bloq_utils::{Basis, Direction, PauliBasis, PortRole, RGBA, UDirection};
use glam::{IVec2, IVec3};
use smallvec::{SmallVec, smallvec};
use strum::{Display, EnumString};

use crate::{BlockGraphError, CubeHeight};

/// Reserved/connectable cell offsets; ordinary single-cell blocks stay on the
/// stack so hot placement and validation loops do not allocate.
pub(crate) type Offsets = SmallVec<[IVec3; 2]>;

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
    /// A walking displacement leaves the adjacent 3-by-3 plane.
    #[error(
        "invalid Walking movement vector {0}; expected (0,0) for a walk in place or one of (+/-1,0), (0,+/-1), or (+/-1,+/-1)"
    )]
    InvalidWalkingMovement(IVec2),
    /// A walk made of axial full steps does not move along one in-plane axis.
    #[error(
        "Walking movement {0} is not along one axis; axial full steps of a moving walk and the `step=axial` shorthand need a movement along one axis"
    )]
    AxialStepsNeedAxisMovement(IVec2),
    /// The head or the tail of a step word holds too many letters.
    #[error("the {part} of a step word holds at most {capacity} letters, got {letters}")]
    StepWordPartTooLong {
        /// Which part: `head` or `tail`.
        part: &'static str,
        /// Number of letters given.
        letters: usize,
        /// Most letters the part can hold.
        capacity: usize,
    },
    /// The fill of a step word is not one letter or one pair.
    #[error("the fill of a step word holds one letter or one pair, got {0} letters")]
    StepWordFillLength(usize),
    /// Text is not a step word, written as in BLOG: letters separated by
    /// commas with the fill in brackets, such as `UR,[UL,UR],UL`.
    #[error(
        "invalid step word `{text}`: {reason}; write letters separated by commas with the fill in brackets, such as `UR,[UL,UR],UL`"
    )]
    InvalidStepWord {
        /// The text given.
        text: Box<str>,
        /// What the parser found wrong.
        reason: Box<str>,
    },
    /// Text is not a step shorthand, `diag` or `axial`.
    #[error("invalid step shorthand `{0}`; expected `diag` or `axial`")]
    InvalidStepStyle(Box<str>),
    /// A step word cannot be turned to a movement of the other kind.
    #[error("the step word {word} of a walk along {from} cannot be turned to a walk along {to}")]
    StepWordCannotTurn {
        /// The word of the walk.
        word: StepWord,
        /// Movement of the walk.
        from: IVec2,
        /// Requested movement.
        to: IVec2,
    },
    /// A patch-rotation displacement is not an axis-aligned unit step.
    #[error("invalid PatchRotation movement vector {0}; expected one of (+/-1,0) or (0,+/-1)")]
    InvalidPatchRotationMovement(IVec2),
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

/// One round of a walk, named by the in-plane direction the patch moves.
///
/// A letter is the first of three notions. A [`StepLetter`] is one round and
/// its displacement, a [`StepWord`] is a sequence of letters, and a walking
/// block ([`WalkingKind`]) is a word on a movement between cells. A letter
/// and a word are plain values: they carry no code distance. The distance
/// belongs to the compiled block.
///
/// Physical qubit coordinates have `y` up. Neighbouring data qubits are two
/// units apart. A diagonal half step moves the patch by half a data-qubit
/// pitch along both axes. An axial full step moves it by one whole
/// data-qubit pitch along one axis, where axial means along `+x`, `-x`, `+y`
/// or `-y`.
///
/// | Letter | Step | Vector |
/// | --- | --- | --- |
/// | `UR` | diagonal half step | `(1, 1)` |
/// | `UL` | diagonal half step | `(-1, 1)` |
/// | `DR` | diagonal half step | `(1, -1)` |
/// | `DL` | diagonal half step | `(-1, -1)` |
/// | `R` | axial full step | `(2, 0)` |
/// | `L` | axial full step | `(-2, 0)` |
/// | `U` | axial full step | `(0, 2)` |
/// | `D` | axial full step | `(0, -2)` |
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum StepLetter {
    /// Diagonal half step toward `+x`, `+y`.
    UpRight,
    /// Diagonal half step toward `-x`, `+y`.
    UpLeft,
    /// Diagonal half step toward `+x`, `-y`.
    DownRight,
    /// Diagonal half step toward `-x`, `-y`.
    DownLeft,
    /// Axial full step toward `+x`.
    Right,
    /// Axial full step toward `-x`.
    Left,
    /// Axial full step toward `+y`.
    Up,
    /// Axial full step toward `-y`.
    Down,
}

impl StepLetter {
    /// Every letter, in the order of the BLOG spellings `UR`, `UL`, `DR`,
    /// `DL`, `R`, `L`, `U`, `D`.
    pub const ALL: [Self; 8] = [
        Self::UpRight,
        Self::UpLeft,
        Self::DownRight,
        Self::DownLeft,
        Self::Right,
        Self::Left,
        Self::Up,
        Self::Down,
    ];

    /// Returns the patch displacement of this step in the physical qubit
    /// coordinates, where neighbouring data qubits are two units apart.
    pub const fn vector(self) -> IVec2 {
        match self {
            Self::UpRight => IVec2::new(1, 1),
            Self::UpLeft => IVec2::new(-1, 1),
            Self::DownRight => IVec2::new(1, -1),
            Self::DownLeft => IVec2::new(-1, -1),
            Self::Right => IVec2::new(2, 0),
            Self::Left => IVec2::new(-2, 0),
            Self::Up => IVec2::new(0, 2),
            Self::Down => IVec2::new(0, -2),
        }
    }

    /// The step a quarter turn counterclockwise from this one.
    const fn quarter_turned(self) -> Self {
        match self {
            Self::UpRight => Self::UpLeft,
            Self::UpLeft => Self::DownLeft,
            Self::DownLeft => Self::DownRight,
            Self::DownRight => Self::UpRight,
            Self::Right => Self::Up,
            Self::Up => Self::Left,
            Self::Left => Self::Down,
            Self::Down => Self::Right,
        }
    }

    /// Returns whether this is an axial full step (one data-qubit pitch
    /// along one axis) rather than a diagonal half step.
    pub const fn is_axial(self) -> bool {
        match self {
            Self::Right | Self::Left | Self::Up | Self::Down => true,
            Self::UpRight | Self::UpLeft | Self::DownRight | Self::DownLeft => false,
        }
    }

    /// Returns the BLOG spelling used inside the `steps=` modifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UpRight => "UR",
            Self::UpLeft => "UL",
            Self::DownRight => "DR",
            Self::DownLeft => "DL",
            Self::Right => "R",
            Self::Left => "L",
            Self::Up => "U",
            Self::Down => "D",
        }
    }

    /// The diagonal half step with the given unit components.
    const fn diagonal(x: i32, y: i32) -> Self {
        match (x > 0, y > 0) {
            (true, true) => Self::UpRight,
            (false, true) => Self::UpLeft,
            (true, false) => Self::DownRight,
            (false, false) => Self::DownLeft,
        }
    }
}

impl std::fmt::Display for StepLetter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A shorthand for the step word a walk takes by default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WalkStepStyle {
    /// Diagonal half steps: two per data-qubit pitch. Any movement.
    #[default]
    Diag,
    /// Axial full steps: one per data-qubit pitch. Movement along one axis
    /// only.
    Axial,
}

impl WalkStepStyle {
    /// Returns the BLOG spelling used by the `step=` modifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Diag => "diag",
            Self::Axial => "axial",
        }
    }
}

impl std::str::FromStr for WalkStepStyle {
    type Err = BlockError;

    /// Parses `diag` or `axial`, in either case.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        [Self::Diag, Self::Axial]
            .into_iter()
            .find(|style| text.trim().eq_ignore_ascii_case(style.as_str()))
            .ok_or_else(|| BlockError::InvalidStepStyle(text.into()))
    }
}

impl std::fmt::Display for WalkStepStyle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The step word of a walk: a fixed head, one fill, and a fixed tail.
///
/// A word is a sequence of [`StepLetter`]s, one round each, written without
/// its length: the walk takes the head once, repeats the fill and takes the
/// tail once. BLOG writes the fill in brackets: `UR,UL,[U]` is `UR`, `UL`
/// and then `U` as often as the block needs. A word is a plain value. It has
/// no movement and no code distance, so it has no number of rounds and no
/// fault distance. Both belong to the walking block ([`WalkingKind`]) that
/// takes the word, compiled at a code distance, and
/// [`WalkingKind::step_word`] is where a word meets the two. The types check
/// only that a word is well formed and ends at the cell of its walk. They
/// promise no fault distance: that is measured on compiled blocks, and the
/// tests measure it for a list of words at `d = 3` and `d = 5`.
///
/// # Rounds
///
/// Neighbouring cells are `2d + 2` units apart at code distance `d`. A
/// diagonal half step changes each coordinate by one unit and an axial full
/// step changes one coordinate by two. A walk to a neighbouring cell
/// therefore takes at least `2d + 2` rounds of diagonal half steps, on any
/// movement, and at least `d + 1` rounds of axial full steps, which a
/// movement along one axis takes and a diagonal movement does not.
///
/// A block takes `2d + c` or `d + c` rounds. For a word of diagonal half
/// steps that moves the patch one cell, `c` is the number of rounds minus
/// `2d`. For a word of axial full steps along the movement, and for a word
/// that returns to its start, `c` is the number of rounds minus `d`. So `c`
/// is at least 2 for a word of diagonal half steps that moves the patch one
/// cell, at least 1 for a word of axial full steps and at least 0 for a word
/// that returns to its start, whose rounds are at least `d`. `c` must be less
/// than `d` for every word, or the step count is an error
/// ([`StepWordTooManyExtraRounds`]). That part aligns the patch to the cell grid, whose
/// pitch is `2d + 2` and not `2d`. Every letter of the head, the tail or the
/// fill that does not advance the patch toward the cell adds to `c`.
///
/// | Word | Movement | Rounds | `c` | Patch after `d` rounds |
/// | --- | --- | --- | --- | --- |
/// | `[UR]`, gliding | `(1, 1)` | `2d + 2` | 2 | `(d, d)` |
/// | `[UR,UL]`, slow slide | `+y` | `2d + 2` | 2 | `(1, d)` |
/// | `[U]`, fast slide | `+y` | `d + 1` | 1 | `(0, 2d)` |
/// | `[UR,DL]`, wiggle | none | `d + 1` | 1 | `(1, 1)` |
///
/// At `d = 3` the cell is 8 units: gliding and the slow slide take 8 rounds
/// and stand at `(3, 3)` and `(1, 3)` after 3, the fast slide takes 4 rounds
/// and stands at `(0, 6)` after 3, and the wiggle takes 4 rounds. After `d`
/// rounds none of the three moving patches stands on the cell grid.
///
/// # The fill
///
/// The fill is one letter or one pair and it repeats `n >= 0` times. On a
/// movement to a neighbouring cell one fill moves the patch forward, parallel
/// to the direction of motion, by the movement times one or two for each of
/// its letters, and `n` is the count at which the letters add up to one
/// cell. On a walk in place (no movement) the head and the tail together,
/// and the fill, each return the patch to where it was, and `n` is the
/// smallest count that gives at least `d` rounds: `d + 1` rounds for a pair
/// fill with no head and no tail. A word that returns to its start is valid
/// on a walk in place and only there. A walk along a diagonal takes diagonal
/// half steps only.
///
/// # The head and the tail
///
/// The head and the tail are the letters before and after the fill, taken
/// once each. They hold at most four letters each, a fixed capacity that
/// keeps the word at ten bytes, so block kinds stay `Copy`. At a small
/// distance the head and the tail can be the whole walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StepWord {
    // Letters come first in `head` and `tail`; the unused slots are `None`.
    head: [Option<StepLetter>; Self::PART_CAPACITY],
    fill: (StepLetter, Option<StepLetter>),
    tail: [Option<StepLetter>; Self::PART_CAPACITY],
}

/// A step word that does not end at the cell of its walk at a distance.
///
/// On a movement, its fill does not move the patch forward, parallel to the
/// direction of motion, by the movement times one or two per letter, or no
/// whole number of fills, zero or more, ends the word at the cell. On a walk
/// in place, its head and tail together, or its fill, do not return the
/// patch to where it was.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "the step word {word} does not end at the cell at {cell} at distance {distance}: its head and tail move the patch by {head_and_tail} and each fill by {fill}; on a movement the fill must advance by the movement times one or two per letter and repeat zero or more times to end at the cell, and on a walk in place the head and tail together and the fill must each return the patch to its start"
)]
pub struct StepWordMissesCell {
    /// The word.
    pub word: StepWord,
    /// The code distance.
    pub distance: u32,
    /// Displacement of the head and the tail together.
    pub head_and_tail: IVec2,
    /// Displacement of one fill.
    pub fill: IVec2,
    /// Displacement of the cell the walk ends in.
    pub cell: IVec2,
}

/// A step word that takes too many extra rounds at a distance.
///
/// A word that moves the patch takes `2d + c` rounds if it has only diagonal
/// half steps and `d + c` rounds if it has an axial full step, and `c` must
/// be less than `d`. A word that returns to its start takes `d + c` rounds and `0 <= c < d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "the step word {word} takes {rounds} rounds at distance {distance}, which is {extra} more than the {base} rounds of a walk of its kind; a word may take at most {max_extra} extra rounds, one fewer than the code distance, so shorten its head, fill or tail"
)]
pub struct StepWordTooManyExtraRounds {
    /// The word.
    pub word: StepWord,
    /// The code distance.
    pub distance: u32,
    /// Rounds the walk takes.
    pub rounds: u32,
    /// Rounds a walk of its kind takes before the extra rounds: `2d` for a
    /// word of diagonal half steps and `d` for a word with an axial full
    /// step.
    pub base: u32,
    /// The extra rounds `c`, the rounds minus `base`.
    pub extra: u32,
    /// Most extra rounds allowed, `d - 1`.
    pub max_extra: u32,
}

/// Why a step word does not give a walk at a code distance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum StepWordError {
    /// The word does not end at the cell of its walk.
    #[error(transparent)]
    MissesCell(#[from] StepWordMissesCell),
    /// The word takes `c >= distance` extra rounds.
    #[error(transparent)]
    TooManyExtraRounds(#[from] StepWordTooManyExtraRounds),
}

impl StepWordError {
    /// The miss of the cell, if that is the reason.
    pub const fn misses_cell(self) -> Option<StepWordMissesCell> {
        match self {
            Self::MissesCell(error) => Some(error),
            Self::TooManyExtraRounds(_) => None,
        }
    }
}

impl StepWord {
    /// Most letters the head or the tail can hold.
    const PART_CAPACITY: usize = 4;

    /// Constructs a word from its head, fill and tail.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::StepWordPartTooLong`] if the head or the tail
    /// has more than four letters, and
    /// [`BlockError::StepWordFillLength`] unless the fill is one letter or
    /// one pair.
    pub fn new(
        head: &[StepLetter],
        fill: &[StepLetter],
        tail: &[StepLetter],
    ) -> Result<Self, BlockError> {
        let part = |part: &'static str, letters: &[StepLetter]| {
            let mut slots = [None; Self::PART_CAPACITY];
            if letters.len() > slots.len() {
                return Err(BlockError::StepWordPartTooLong {
                    part,
                    letters: letters.len(),
                    capacity: slots.len(),
                });
            }
            for (slot, &letter) in slots.iter_mut().zip(letters) {
                *slot = Some(letter);
            }
            Ok(slots)
        };
        let fill = match *fill {
            [first] => (first, None),
            [first, second] => (first, Some(second)),
            _ => return Err(BlockError::StepWordFillLength(fill.len())),
        };
        Ok(Self {
            head: part("head", head)?,
            fill,
            tail: part("tail", tail)?,
        })
    }

    /// A word with no head and no tail.
    const fn of_fill(first: StepLetter, second: Option<StepLetter>) -> Self {
        Self {
            head: [None; Self::PART_CAPACITY],
            fill: (first, second),
            tail: [None; Self::PART_CAPACITY],
        }
    }

    /// The word a `step=` style stands for at `movement`: a walk along one
    /// axis alternates two diagonal half steps whose orthogonal parts cancel
    /// or repeats one axial full step, a walk along a diagonal repeats one
    /// diagonal half step, and a walk in place alternates a diagonal half
    /// step and its opposite. Axial full steps have a word along one axis
    /// only.
    const fn of_style(style: WalkStepStyle, movement: IVec2) -> Option<Self> {
        let IVec2 { x, y } = movement;
        Some(match (style, x, y) {
            (WalkStepStyle::Axial, 1, 0) => Self::of_fill(StepLetter::Right, None),
            (WalkStepStyle::Axial, -1, 0) => Self::of_fill(StepLetter::Left, None),
            (WalkStepStyle::Axial, 0, 1) => Self::of_fill(StepLetter::Up, None),
            (WalkStepStyle::Axial, 0, -1) => Self::of_fill(StepLetter::Down, None),
            (WalkStepStyle::Axial, ..) => return None,
            (WalkStepStyle::Diag, 0, 0) => {
                Self::of_fill(StepLetter::UpRight, Some(StepLetter::DownLeft))
            }
            (WalkStepStyle::Diag, x, 0) => Self::of_fill(
                StepLetter::diagonal(x, 1),
                Some(StepLetter::diagonal(x, -1)),
            ),
            (WalkStepStyle::Diag, 0, y) => Self::of_fill(
                StepLetter::diagonal(1, y),
                Some(StepLetter::diagonal(-1, y)),
            ),
            (WalkStepStyle::Diag, x, y) => Self::of_fill(StepLetter::diagonal(x, y), None),
        })
    }

    /// Returns the letters of the head, in order.
    pub fn head(&self) -> impl Iterator<Item = StepLetter> + '_ {
        self.head.iter().map_while(|&letter| letter)
    }

    /// Returns the letters of the fill, in order.
    pub fn fill(&self) -> impl Iterator<Item = StepLetter> + '_ {
        std::iter::once(self.fill.0).chain(self.fill.1)
    }

    /// Returns the letters of the tail, in order.
    pub fn tail(&self) -> impl Iterator<Item = StepLetter> + '_ {
        self.tail.iter().map_while(|&letter| letter)
    }

    /// Returns every letter of the word once: the head, the fill and the
    /// tail.
    pub fn letters(&self) -> impl Iterator<Item = StepLetter> + '_ {
        self.head().chain(self.fill()).chain(self.tail())
    }

    /// How often the fill repeats in a walk along `movement` at code
    /// distance `distance`, where neighbouring cells are `2 * distance + 2`
    /// units apart.
    ///
    /// On a movement the fill must move the patch by
    /// `rate * letters * movement` with a `rate` of one or two, so it goes
    /// forward and has no part orthogonal to the direction of motion, also
    /// where it never repeats. The count is the `n >= 0` with
    /// `head + tail + n * fill == cell`.
    ///
    /// On a walk in place the head and the tail together, and the fill, must
    /// each move the patch by nothing. Every count then ends at the cell, and
    /// the count is the smallest that gives at least `distance` rounds.
    fn repeats(&self, movement: IVec2, distance: u32) -> Result<u32, StepWordMissesCell> {
        let pitch = i32::try_from(2 * u64::from(distance) + 2).unwrap_or(i32::MAX);
        let cell = movement.saturating_mul(IVec2::splat(pitch));
        let head_and_tail: IVec2 = self.head().chain(self.tail()).map(StepLetter::vector).sum();
        let fill: IVec2 = self.fill().map(StepLetter::vector).sum();
        let letters = if self.fill.1.is_some() { 2 } else { 1 };
        let misses_cell = StepWordMissesCell {
            word: *self,
            distance,
            head_and_tail,
            fill,
            cell,
        };
        if movement == IVec2::ZERO {
            return if head_and_tail == IVec2::ZERO && fill == IVec2::ZERO {
                let fixed = self.head().chain(self.tail()).count();
                let fixed = u32::try_from(fixed).unwrap_or(u32::MAX);
                let letters = u32::from(self.fill.1.is_some()) + 1;
                Ok(distance.saturating_sub(fixed).div_ceil(letters))
            } else {
                Err(misses_cell)
            };
        }
        let rest = cell - head_and_tail;
        let forward = [1, 2]
            .iter()
            .any(|rate| fill == movement * (rate * letters));
        // A rest that points back, past the cell, is no multiple of the fill.
        let repeats = rest.abs().max_element() / fill.abs().max_element().max(1);
        if forward && fill * repeats == rest {
            Ok(repeats.unsigned_abs())
        } else {
            Err(misses_cell)
        }
    }

    /// The number of rounds of the walk and the cap on its extra rounds `c`.
    ///
    /// A word that moves the patch to a neighbouring cell takes `2d + c`
    /// rounds if every letter is a diagonal half step and `d + c` rounds if
    /// one is an axial full step, and `0 < c < d`. The lower bound holds for
    /// every word that ends at the cell: it needs at least `2d + 2` rounds
    /// of diagonal half steps and at least `d + 1` rounds with an axial full
    /// step. A word that returns to its start takes `d + c` rounds with
    /// `0 <= c < d`; `c >= 0` holds for every count of fills `repeats`
    /// gives, because it gives at least `d` rounds.
    fn checked_repeats(&self, movement: IVec2, distance: u32) -> Result<u32, StepWordError> {
        let repeats = self.repeats(movement, distance)?;
        let fixed = self.head().chain(self.tail()).count() as u32;
        let rounds = fixed + repeats * self.fill().count() as u32;
        let base = if movement != IVec2::ZERO && self.letters().all(|letter| !letter.is_axial()) {
            distance.saturating_mul(2)
        } else {
            distance
        };
        let extra = rounds.saturating_sub(base);
        if extra >= distance {
            return Err(StepWordTooManyExtraRounds {
                word: *self,
                distance,
                rounds,
                base,
                extra,
                max_extra: distance.saturating_sub(1),
            }
            .into());
        }
        Ok(repeats)
    }

    /// The letters of the walk, one per round: the head, the fill as often
    /// as [`repeats`](Self::repeats) says, and the tail.
    fn expand(&self, movement: IVec2, distance: u32) -> Result<Vec<StepLetter>, StepWordError> {
        let repeats = self.checked_repeats(movement, distance)?;
        let mut letters: Vec<StepLetter> = self.head().collect();
        for _ in 0..repeats {
            letters.extend(self.fill());
        }
        letters.extend(self.tail());
        Ok(letters)
    }

    /// The word with every letter turned a quarter turn counterclockwise.
    fn quarter_turned(self) -> Self {
        let turn = |letter: Option<StepLetter>| letter.map(StepLetter::quarter_turned);
        Self {
            head: self.head.map(turn),
            fill: (self.fill.0.quarter_turned(), turn(self.fill.1)),
            tail: self.tail.map(turn),
        }
    }
}

impl std::str::FromStr for StepWord {
    type Err = BlockError;

    /// Parses the BLOG spelling, with the grammar of `steps=`: letters
    /// joined by commas, the fill in brackets, in either case.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        crate::parser::step_word_from_str(text)
    }
}

/// Writes the BLOG spelling: letters joined by commas, the fill in brackets.
impl std::fmt::Display for StepWord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for letter in self.head() {
            write!(f, "{letter},")?;
        }
        write!(f, "[{}", self.fill.0)?;
        if let Some(second) = self.fill.1 {
            write!(f, ",{second}")?;
        }
        f.write_str("]")?;
        for letter in self.tail() {
            write!(f, ",{letter}")?;
        }
        Ok(())
    }
}

/// A walking block: a boundary orientation, an in-plane movement and the
/// step word the patch takes.
///
/// In graph space a cell is one patch site: its extent along `x` and along
/// `y` is `2d + 2` units of the physical qubit coordinates at code distance
/// `d`, and it spans one time layer. The block advances one time layer,
/// `z + 1`, while the movement
/// `(mx, my)`, each of `-1`, `0` or `1`, takes the patch to one of the eight
/// neighbouring cells or, at `(0, 0)`, keeps it in place. The [`StepWord`]
/// moves the physical patch inside that movement, one [`StepLetter`] per
/// round. A walk in place implements static memory with moving qubits. Its
/// default word `[UR,DL]` is the wiggle of arXiv:2302.02192, section 5.4.
///
/// The block reserves the bounding box of its two cells in both time
/// layers. Two blocks overlap when they reserve one cell; no check follows
/// the patches round by round. Blocks in neighbouring cells that must keep
/// apart in every round, such as a walk in place beside a moving walk, need
/// equal numbers of rounds and words that step in phase. Nothing here checks
/// or arranges that, and no test covers it.
///
/// The fault distance is a property of this block compiled at a code
/// distance, not of its word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WalkingKind {
    boundary: WalkingBoundaryKind,
    movement: IVec2,
    steps: StepWord,
}

impl WalkingKind {
    /// The default `ZXZ` boundary moving one cell in `+x` by diagonal half
    /// steps.
    pub const DEFAULT: Self = Self {
        boundary: WalkingBoundaryKind::ZXZ,
        movement: IVec2::new(1, 0),
        steps: StepWord::of_fill(StepLetter::UpRight, Some(StepLetter::DownRight)),
    };

    /// Constructs a walking kind that takes diagonal half steps, validating
    /// the movement vector.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::InvalidWalkingMovement`] unless both components
    /// of `movement` are `-1`, `0` or `1`.
    pub const fn new(boundary: WalkingBoundaryKind, movement: IVec2) -> Result<Self, BlockError> {
        if !Self::is_valid_movement(movement) {
            return Err(BlockError::InvalidWalkingMovement(movement));
        }
        match StepWord::of_style(WalkStepStyle::Diag, movement) {
            Some(steps) => Ok(Self {
                boundary,
                movement,
                steps,
            }),
            None => Err(BlockError::InvalidWalkingMovement(movement)),
        }
    }

    /// Returns a copy that takes the word `style` stands for at this
    /// movement.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::AxialStepsNeedAxisMovement`] for
    /// [`WalkStepStyle::Axial`] on a diagonal movement or on a walk in
    /// place.
    pub fn with_step_style(self, style: WalkStepStyle) -> Result<Self, BlockError> {
        match StepWord::of_style(style, self.movement) {
            Some(steps) => self.with_steps(steps),
            None => Err(BlockError::AxialStepsNeedAxisMovement(self.movement)),
        }
    }

    /// Returns a copy that takes the given step word. Whether the word
    /// ends at the cell of the walk depends on the code distance (see
    /// [`step_word`](Self::step_word)).
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::AxialStepsNeedAxisMovement`] for a word with an
    /// axial full step on a diagonal movement.
    pub fn with_steps(self, steps: StepWord) -> Result<Self, BlockError> {
        let diagonal = self.movement.x != 0 && self.movement.y != 0;
        if diagonal && steps.letters().any(StepLetter::is_axial) {
            return Err(BlockError::AxialStepsNeedAxisMovement(self.movement));
        }
        Ok(Self {
            boundary: self.boundary,
            movement: self.movement,
            steps,
        })
    }

    /// Returns the step word.
    pub const fn steps(self) -> StepWord {
        self.steps
    }

    /// Returns the `step=` style the word is the shorthand of, if any.
    pub fn step_style(self) -> Option<WalkStepStyle> {
        [WalkStepStyle::Diag, WalkStepStyle::Axial]
            .into_iter()
            .find(|&style| StepWord::of_style(style, self.movement) == Some(self.steps))
    }

    /// Returns the letters of the walk at code distance `distance`, one per
    /// round.
    ///
    /// Neighbouring cells are `2 * distance + 2` units apart, two units per
    /// data-qubit pitch. The head and the tail are taken once and the fill
    /// repeats `n >= 0` times.
    ///
    /// On a movement to a neighbouring cell, `head + tail + n * fill` is the
    /// displacement of that cell, and one fill must move the patch forward,
    /// parallel to the direction of motion, by the movement times one or two
    /// for each of its letters. Diagonal half steps need at least
    /// `2 * distance + 2` rounds for that and axial full steps at least
    /// `distance + 1`, so the walk takes `2 * distance + c` or
    /// `distance + c` rounds (see [`StepWord`] for `c`).
    ///
    /// On a walk in place the word must return to its start, and `n` is the
    /// smallest count that gives at least `distance` rounds, so the walk
    /// takes `distance + c` rounds.
    ///
    /// # Errors
    ///
    /// Returns [`StepWordError::MissesCell`] if the word breaks these rules
    /// or no whole `n >= 0` exists, and [`StepWordError::TooManyExtraRounds`]
    /// if a word that moves the patch takes `c >= distance` extra rounds.
    pub fn step_word(self, distance: u32) -> Result<Vec<StepLetter>, StepWordError> {
        self.steps.expand(self.movement, distance)
    }

    /// Returns the number of rounds the walk takes at code distance
    /// `distance`: the number of letters of [`step_word`](Self::step_word).
    ///
    /// # Errors
    ///
    /// Returns [`StepWordError`] as [`step_word`](Self::step_word) does.
    pub fn step_count(self, distance: u32) -> Result<u32, StepWordError> {
        let fixed = self.steps.head().chain(self.steps.tail()).count();
        let fill = self.steps.fill().count();
        let repeats = self.steps.checked_repeats(self.movement, distance)? as usize;
        Ok(u32::try_from(fixed + repeats * fill).unwrap_or(u32::MAX))
    }

    /// Returns the walk turned by quarter turns counterclockwise about the
    /// time axis. The shorthand word of a `step=` style becomes the
    /// shorthand word of the turned movement, and every letter of any other
    /// word turns with the movement.
    #[must_use]
    pub fn quarter_turned(self, turns: u32) -> Self {
        let style = self.step_style();
        let mut turned = self;
        for _ in 0..turns % 4 {
            turned.movement = IVec2::new(-turned.movement.y, turned.movement.x);
            turned.steps = turned.steps.quarter_turned();
        }
        if let Some(steps) = style.and_then(|style| StepWord::of_style(style, turned.movement)) {
            turned.steps = steps;
        }
        turned
    }

    /// Returns the same walk along another movement. The shorthand word of a
    /// `step=` style becomes the shorthand word at `movement`. Any other word
    /// keeps its letters, turned by the quarter turns that carry the old
    /// movement to the new one.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::InvalidWalkingMovement`] for an invalid
    /// movement, [`BlockError::AxialStepsNeedAxisMovement`] for the axial
    /// shorthand on a diagonal movement, and
    /// [`BlockError::StepWordCannotTurn`] for another word unless quarter
    /// turns carry the one movement to the other.
    pub fn turned_to(self, movement: IVec2) -> Result<Self, BlockError> {
        let turned = Self::new(self.boundary, movement)?;
        if let Some(style) = self.step_style() {
            return turned.with_step_style(style);
        }
        let mut steps = self.steps;
        let mut from = self.movement;
        for _ in 0..3 {
            if from != movement {
                from = IVec2::new(-from.y, from.x);
                steps = steps.quarter_turned();
            }
        }
        if from == movement {
            turned.with_steps(steps)
        } else {
            Err(BlockError::StepWordCannotTurn {
                word: self.steps,
                from: self.movement,
                to: movement,
            })
        }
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
        movement_3d(self.movement)
    }

    /// Returns a copy with a different boundary orientation.
    pub const fn with_boundary(self, boundary: WalkingBoundaryKind) -> Self {
        Self {
            boundary,
            movement: self.movement,
            steps: self.steps,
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
        movement_connectable_offsets(self.movement)
    }

    /// Returns every cell the block reserves, as offsets from its position.
    pub fn reserved_offsets(self) -> Vec<IVec3> {
        movement_footprint(self.movement)
    }

    const fn is_valid_movement(movement: IVec2) -> bool {
        let x_ok = movement.x == -1 || movement.x == 0 || movement.x == 1;
        let y_ok = movement.y == -1 || movement.y == 0 || movement.y == 1;
        x_ok && y_ok
    }
}

/// Orders two movement steps componentwise. `IVec2` has no `Ord`, which is why
/// both moving-block kinds hand-write `Ord` instead of deriving it.
fn cmp_movement(left: IVec2, right: IVec2) -> Ordering {
    left.x.cmp(&right.x).then_with(|| left.y.cmp(&right.y))
}

/// A moving block's step as a 3-D vector: the `movement` offset plus the one
/// time layer it always spans.
const fn movement_3d(movement: IVec2) -> IVec3 {
    IVec3::new(movement.x, movement.y, 1)
}

/// The start and end cells of a moving block, as offsets from its position.
const fn movement_connectable_offsets(movement: IVec2) -> [IVec3; 2] {
    [IVec3::ZERO, movement_3d(movement)]
}

/// Reserved cells for a two-layer moving block: the axis-aligned bounding box
/// of the start and end footprints across both time layers.
fn movement_footprint(movement: IVec2) -> Vec<IVec3> {
    let x_min = 0.min(movement.x);
    let x_max = 0.max(movement.x);
    let y_min = 0.min(movement.y);
    let y_max = 0.max(movement.y);
    let mut offsets = Vec::new();
    for x in x_min..=x_max {
        for y in y_min..=y_max {
            for z in 0..=1 {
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
            .then_with(|| self.steps.cmp(&other.steps))
    }
}

/// A patch-rotation block: rotates a surface code patch by 90 degrees over one
/// time layer, translating it by an axis-aligned `movement` step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PatchRotationKind {
    basis: Basis,
    movement: IVec2,
}

impl PatchRotationKind {
    /// The default `X`-basis rotation moving one cell in `+x`.
    pub const DEFAULT: Self = Self {
        basis: Basis::X,
        movement: IVec2::new(1, 0),
    };

    /// Constructs a patch-rotation kind, validating the movement vector.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::InvalidPatchRotationMovement`] unless `movement` is
    /// a unit step along exactly one of the `x` or `y` axes.
    pub fn new(basis: Basis, movement: IVec2) -> Result<Self, BlockError> {
        if !Self::is_valid_movement(movement) {
            return Err(BlockError::InvalidPatchRotationMovement(movement));
        }
        Ok(Self { basis, movement })
    }

    /// Returns the patch's starting boundary basis.
    pub const fn basis(self) -> Basis {
        self.basis
    }

    /// Returns the boundary basis on the `x` axis, flipped when the block moves
    /// along `x` (the rotation swaps the two boundary orientations).
    pub const fn x_axis_boundary_basis(self) -> Basis {
        if self.movement.x != 0 {
            self.basis.flip()
        } else {
            self.basis
        }
    }

    /// Returns the axis-aligned in-plane displacement.
    pub const fn movement(self) -> IVec2 {
        self.movement
    }

    /// Returns the movement as a 3D vector with `+1` on the time axis.
    pub const fn movement_3d(self) -> IVec3 {
        movement_3d(self.movement)
    }

    /// Returns a copy with a different basis.
    pub const fn with_basis(self, basis: Basis) -> Self {
        Self {
            basis,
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
    pub fn connectable_offsets(self) -> [IVec3; 2] {
        movement_connectable_offsets(self.movement)
    }

    /// Returns every cell the block reserves, as offsets from its position.
    pub fn reserved_offsets(self) -> Vec<IVec3> {
        movement_footprint(self.movement)
    }

    /// Returns the boundary bases exposed at `endpoint`, or `None` if `endpoint`
    /// is neither the start nor end cell. The bases flip between the two ends.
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
        Some([x_basis, x_basis.flip(), x_basis])
    }

    /// Returns the bases on the pipe face at `endpoint`, or `None` if `endpoint`
    /// is neither the start nor end cell.
    ///
    /// Unlike [`bases_at_endpoint`](Self::bases_at_endpoint), the pipe face uses
    /// the block's construction `basis` directly rather than the `x`-axis
    /// boundary basis.
    pub fn pipe_face_bases_at_endpoint(self, start: IVec3, endpoint: IVec3) -> Option<[Basis; 3]> {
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

    const fn is_valid_movement(movement: IVec2) -> bool {
        let is_x_step = (movement.x == -1 || movement.x == 1) && movement.y == 0;
        let is_y_step = movement.x == 0 && (movement.y == -1 || movement.y == 1);
        is_x_step || is_y_step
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
            .then_with(|| cmp_movement(self.movement, other.movement))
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
pub enum BlockKind {
    /// A single-cell cube with a fixed boundary orientation.
    #[strum(to_string = "{0}")]
    Cube(CubeKind),
    /// A patch that walks diagonally by one cell over one time layer.
    #[strum(to_string = "Walking")]
    Walking(WalkingKind),
    /// A patch that rotates 90 degrees over one time layer.
    #[strum(to_string = "PatchRotation")]
    PatchRotation(PatchRotationKind),
    /// A Y-basis state injection block.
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

    /// Returns whether this is an open port.
    pub const fn is_port(&self) -> bool {
        matches!(self, BlockKind::Port)
    }

    /// Returns whether this is a Y-state block.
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
            _ => smallvec![IVec3::ZERO],
        }
    }

    /// Returns whether two blocks may both reserve `overlap_pos`.
    ///
    /// Only walking blocks permit shared reserved cells, and never at a hard
    /// endpoint of either block.
    pub fn allows_reserved_overlap(
        self,
        self_pos: IVec3,
        other: BlockKind,
        other_pos: IVec3,
        overlap_pos: IVec3,
    ) -> bool {
        match (self, other) {
            (BlockKind::Walking(kind), BlockKind::Walking(other_kind)) => {
                walking_walking_overlap_allowed(kind, self_pos, other_kind, other_pos)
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

    /// Returns whether two walking blocks are kept from sharing their
    /// transit corridor by their step words alone.
    ///
    /// The same cells are shared by two walks with equal step words of
    /// diagonal half steps, so an error for this overlap names the words.
    /// Two walks from one start cell overlap whatever their words.
    pub(crate) fn corridor_needs_equal_step_words(
        self,
        self_pos: IVec3,
        other: BlockKind,
        other_pos: IVec3,
    ) -> bool {
        let (BlockKind::Walking(kind), BlockKind::Walking(other_kind)) = (self, other) else {
            return false;
        };
        walking_corridors_meet(kind, self_pos, other_kind, other_pos)
            && !walking_words_share_a_corridor(kind, other_kind)
    }

    /// Returns the cells that can host pipe connections, as offsets from the
    /// block position.
    pub fn connectable_offsets(self) -> Offsets {
        match self {
            BlockKind::Walking(kind) => kind.connectable_offsets().into(),
            BlockKind::PatchRotation(kind) => kind.connectable_offsets().into(),
            _ => smallvec![IVec3::ZERO],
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
    /// Matches [`bases_at_endpoint`](Self::bases_at_endpoint) except for patch
    /// rotation, whose pipe face uses the construction basis directly.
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
) -> bool {
    walking_words_share_a_corridor(kind, other_kind)
        && walking_corridors_meet(kind, pos, other_kind, other_pos)
}

/// Walks that share a corridor take their rounds together, which they can
/// only with equal step words. Walks of axial full steps keep their corridor
/// to themselves: in every round both would need the line of checks between
/// the two patches.
fn walking_words_share_a_corridor(kind: WalkingKind, other_kind: WalkingKind) -> bool {
    kind.steps() == other_kind.steps() && !kind.steps().letters().any(StepLetter::is_axial)
}

/// Two walks of one movement in one layer that start from different cells.
/// Each cell they both reserve is then a transit cell of at least one of
/// them: their start cells differ, their end cells differ by the same
/// offset, and a start cell is one layer below an end cell.
fn walking_corridors_meet(
    kind: WalkingKind,
    pos: IVec3,
    other_kind: WalkingKind,
    other_pos: IVec3,
) -> bool {
    kind.movement() == other_kind.movement()
        && pos.z == other_pos.z
        && pos != other_pos
        && kind.try_end_position(pos).is_ok()
        && other_kind.try_end_position(other_pos).is_ok()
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
                // A shorthand word prints as its `step=` style, and the
                // default style prints nothing.
                match kind.step_style() {
                    Some(WalkStepStyle::Diag) => {}
                    Some(style) => write!(f, " step={style}")?,
                    None => write!(f, " steps={}", kind.steps())?,
                }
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
                smallvec![IVec3::ZERO, IVec3::new(0, 0, self.height_cells_i32() - 1)]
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
    fn shorthand_step_words_have_one_letter_per_round_and_span_one_cell() {
        for distance in [3, 5, 7] {
            let pitch = 2 * distance as i32 + 2;
            for x in -1..=1 {
                for y in -1..=1 {
                    let movement = IVec2::new(x, y);
                    let diag = WalkingKind::new(WalkingBoundaryKind::ZXZ, movement).unwrap();
                    assert_eq!(diag.step_style(), Some(WalkStepStyle::Diag));
                    let axial = diag.with_step_style(WalkStepStyle::Axial);
                    assert_eq!(axial.is_ok(), (x == 0) != (y == 0));
                    for kind in std::iter::once(diag).chain(axial) {
                        let word = kind.step_word(distance).unwrap();
                        let axial = kind.step_style() == Some(WalkStepStyle::Axial);
                        // An axial full step covers the cell at twice the
                        // rate, and a walk in place only has to last `d`
                        // rounds.
                        let rounds = if axial || movement == IVec2::ZERO {
                            distance + 1
                        } else {
                            2 * distance + 2
                        };
                        assert_eq!(kind.step_count(distance), Ok(rounds));
                        assert_eq!(word.len() as u32, rounds);
                        assert!(word.iter().all(|step| step.is_axial() == axial));
                        let total: IVec2 = word.iter().map(|step| step.vector()).sum();
                        assert_eq!(total, movement * pitch);
                    }
                }
            }
        }
    }

    #[test]
    fn step_letters_move_the_patch_by_the_documented_vectors() {
        // The table in the `StepLetter` doc comment and in the BLOG
        // reference: physical qubit coordinates, y up.
        let table = [
            ("UR", (1, 1), false),
            ("UL", (-1, 1), false),
            ("DR", (1, -1), false),
            ("DL", (-1, -1), false),
            ("R", (2, 0), true),
            ("L", (-2, 0), true),
            ("U", (0, 2), true),
            ("D", (0, -2), true),
        ];
        for (letter, (name, (x, y), axial)) in StepLetter::ALL.into_iter().zip(table) {
            assert_eq!(letter.as_str(), name);
            assert_eq!(letter.vector(), IVec2::new(x, y));
            assert_eq!(letter.is_axial(), axial);
        }
    }

    /// The four example words of the `StepWord` doc comment: gliding, the
    /// slow slide, the fast slide and the wiggle.
    #[test]
    fn example_words_take_2d_plus_2_or_d_plus_1_rounds() {
        use StepLetter::{DownLeft, Up, UpLeft, UpRight};
        let walk = |movement: IVec2, fill: &[StepLetter]| {
            WalkingKind::new(WalkingBoundaryKind::ZXZ, movement)
                .unwrap()
                .with_steps(StepWord::new(&[], fill, &[]).unwrap())
                .unwrap()
        };
        for distance in [3_u32, 5, 7] {
            let d = distance as i32;
            for (kind, rounds, after_d_rounds) in [
                (walk(IVec2::ONE, &[UpRight]), 2 * distance + 2, (d, d)),
                (walk(IVec2::Y, &[UpRight, UpLeft]), 2 * distance + 2, (1, d)),
                (walk(IVec2::Y, &[Up]), distance + 1, (0, 2 * d)),
                (
                    walk(IVec2::ZERO, &[UpRight, DownLeft]),
                    distance + 1,
                    (1, 1),
                ),
            ] {
                let letters = kind.step_word(distance).unwrap();
                assert_eq!(kind.step_count(distance), Ok(rounds));
                assert_eq!(letters.len() as u32, rounds);
                let position = |rounds: usize| -> IVec2 {
                    letters[..rounds].iter().map(|step| step.vector()).sum()
                };
                assert_eq!(position(letters.len()), kind.movement() * (2 * d + 2));
                assert_eq!(position(distance as usize), IVec2::from(after_d_rounds));
            }
        }
    }

    /// The cap on the extra rounds `c` (see [`StepWord`]): a word that moves
    /// the patch takes `2d + c` rounds, or `d + c` with an axial full step,
    /// and `0 < c < d`; a word that returns to its start takes `d + c` rounds
    /// and `0 <= c < d`. Each row is a word, the rounds it takes at `d = 3` and `d = 5`
    /// as `Some(rounds)` for a word that is accepted or `None` for one that
    /// is refused for `c >= d`.
    #[test]
    fn extra_rounds_of_a_moving_word_stay_below_the_distance() {
        use StepLetter::{Down, DownLeft, Left, Right, Up, UpLeft, UpRight};
        let rounds = |movement: IVec2, head: &[StepLetter], fill: &[StepLetter], tail: &[_]| {
            let kind = WalkingKind::new(WalkingBoundaryKind::ZXZ, movement)
                .unwrap()
                .with_steps(StepWord::new(head, fill, tail).unwrap())
                .unwrap();
            [3_u32, 5].map(|distance| match kind.step_count(distance) {
                Ok(count) => {
                    assert_eq!(kind.step_word(distance).unwrap().len() as u32, count);
                    Some(count)
                }
                Err(StepWordError::TooManyExtraRounds(error)) => {
                    assert_eq!(kind.step_word(distance), Err(error.into()));
                    assert_eq!(error.distance, distance);
                    assert_eq!(error.extra, error.rounds - error.base);
                    assert!(error.extra >= distance);
                    assert_eq!(error.max_extra, distance - 1);
                    let text = error.to_string();
                    assert!(
                        text.contains("at most") && text.contains("extra rounds"),
                        "{text}"
                    );
                    None
                }
                Err(other) => panic!("{other}"),
            })
        };
        let up = IVec2::Y;
        // `[U]`, c = 1; `[UR]` glide and `[UR,UL]` slow slide, c = 2.
        assert_eq!(rounds(up, &[], &[Up], &[]), [Some(4), Some(6)]);
        assert_eq!(
            rounds(IVec2::ONE, &[], &[UpRight], &[]),
            [Some(8), Some(12)]
        );
        assert_eq!(
            rounds(up, &[], &[UpRight, UpLeft], &[]),
            [Some(8), Some(12)]
        );
        assert_eq!(
            rounds(up, &[UpRight], &[UpLeft, UpRight], &[UpLeft]),
            [Some(8), Some(12)]
        );
        // c = 3: at the cap when d = 3, below it when d = 5.
        assert_eq!(rounds(up, &[Right], &[Up], &[Left]), [None, Some(8)]);
        assert_eq!(rounds(up, &[Left, Right], &[Up], &[]), [None, Some(8)]);
        // c = 5 for the axial word and c = 6 for the diagonal one.
        assert_eq!(
            rounds(up, &[Right, Right], &[Up], &[Left, Left]),
            [None, None]
        );
        assert_eq!(
            rounds(
                up,
                &[UpRight, UpRight, DownLeft, DownLeft],
                &[UpRight, UpLeft],
                &[]
            ),
            [None, None]
        );
        // A word that returns to its start: the wiggle of d + 1 rounds, c = 1.
        let stay = IVec2::ZERO;
        assert_eq!(
            rounds(stay, &[], &[UpRight, DownLeft], &[]),
            [Some(4), Some(6)]
        );
        // c = 0: exactly d rounds, with a head and a tail that cancel.
        assert_eq!(
            rounds(stay, &[UpRight, UpLeft], &[Right, Left], &[Down]),
            [Some(3), Some(5)]
        );
        // A walk in place of 2(d + 1) rounds has c = d + 2 and is refused; eight
        // letters of head and tail are c = 5: refused at d = 3, c = 3 at d = 5.
        assert_eq!(
            rounds(
                stay,
                &[UpRight, DownLeft, UpRight, DownLeft],
                &[UpRight, DownLeft],
                &[UpRight, DownLeft, UpRight, DownLeft]
            ),
            [None, Some(8)]
        );
    }

    /// The text spelling of a word and of a shorthand is the BLOG spelling.
    #[test]
    fn step_words_and_shorthands_parse_from_text() {
        use StepLetter::{Up, UpLeft, UpRight};
        let word: StepWord = "UR,[UL,UR],UL".parse().unwrap();
        assert_eq!(
            word,
            StepWord::new(&[UpRight], &[UpLeft, UpRight], &[UpLeft]).unwrap()
        );
        assert_eq!(word.to_string().parse::<StepWord>().unwrap(), word);
        assert_eq!(
            " ur , [u] ".parse::<StepWord>().unwrap(),
            StepWord::new(&[UpRight], &[Up], &[]).unwrap()
        );
        assert_eq!(word.head().collect::<Vec<_>>(), [UpRight]);
        assert_eq!(word.fill().collect::<Vec<_>>(), [UpLeft, UpRight]);
        assert_eq!(word.tail().collect::<Vec<_>>(), [UpLeft]);
        for bad in ["", "UR,UL", "[UR,UL,UR]", "[UX]", "[U],", "[U] x"] {
            assert!(
                matches!(
                    bad.parse::<StepWord>(),
                    Err(BlockError::InvalidStepWord { .. })
                ),
                "{bad}"
            );
        }
        assert_eq!(
            "Axial".parse::<WalkStepStyle>().unwrap(),
            WalkStepStyle::Axial
        );
        assert_eq!(
            "diag".parse::<WalkStepStyle>().unwrap(),
            WalkStepStyle::Diag
        );
        assert!(matches!(
            "slide".parse::<WalkStepStyle>(),
            Err(BlockError::InvalidStepStyle(_))
        ));
    }

    /// A walk in place holds its patch for one time layer, which is static
    /// memory. Its default word `[UR,DL]` is the wiggle of arXiv:2302.02192,
    /// section 5.4. Its word returns to its start and repeats the fill until
    /// the walk has at least `d` rounds.
    #[test]
    fn a_walk_in_place_takes_a_word_that_returns_to_its_start() {
        use StepLetter::{Down, DownLeft, DownRight, Up, UpLeft, UpRight};
        let place = WalkingKind::new(WalkingBoundaryKind::ZXZ, IVec2::ZERO).unwrap();
        assert_eq!(place.movement_3d(), IVec3::Z);
        assert_eq!(place.end_position(IVec3::new(2, 3, 4)), IVec3::new(2, 3, 5));
        assert_eq!(place.reserved_offsets(), vec![IVec3::ZERO, IVec3::Z]);
        assert_eq!(place.connectable_offsets(), [IVec3::ZERO, IVec3::Z]);
        assert_eq!(
            place.steps(),
            StepWord::new(&[], &[UpRight, DownLeft], &[]).unwrap()
        );
        assert!(matches!(
            place.with_step_style(WalkStepStyle::Axial),
            Err(BlockError::AxialStepsNeedAxisMovement(IVec2::ZERO))
        ));
        let word = |kind: WalkingKind, head: &[StepLetter], fill: &[StepLetter], tail: &[_]| {
            kind.with_steps(StepWord::new(head, fill, tail).unwrap())
                .unwrap()
        };
        for distance in [3_u32, 5, 7] {
            // The fewest repeats that give at least `d` rounds: with odd `d`
            // a pair fill takes d + 1 rounds.
            for fill in [[UpRight, DownLeft], [UpLeft, DownRight], [Up, Down]] {
                let wiggle = word(place, &[], &fill, &[]);
                let letters = wiggle.step_word(distance).unwrap();
                assert_eq!(letters.len() as u32, distance + 1);
                assert_eq!(wiggle.step_count(distance), Ok(distance + 1));
                let total: IVec2 = letters.iter().map(|step| step.vector()).sum();
                assert_eq!(total, IVec2::ZERO);
            }
            // A head and a tail that return to the start add their rounds.
            let tailed = word(place, &[UpRight], &[UpLeft, DownRight], &[DownLeft]);
            assert_eq!(tailed.step_count(distance), Ok(distance + 1));
            // Four letters of head and tail leave no round to the fill at
            // d = 3; the rounds are still the fewest that reach `d`.
            let long = word(
                place,
                &[UpRight, DownLeft],
                &[UpLeft, DownRight],
                &[Up, Down],
            );
            assert_eq!(long.step_count(distance), Ok(distance + 1));
            let full = word(place, &[Up, Down, Up, Down], &[Up, Down], &[]);
            assert_eq!(full.step_count(3), Ok(4));

            // A word that moves the patch does not end at the cell of a walk
            // in place, and a word that returns to its start does not reach
            // the cell of a moving walk.
            for moving in [
                word(place, &[], &[UpRight], &[]),
                word(place, &[], &[UpRight, UpLeft], &[]),
                word(place, &[], &[Up], &[]),
                word(place, &[UpRight], &[UpLeft, DownRight], &[]),
            ] {
                let error = moving.step_word(distance).unwrap_err();
                assert_eq!(error.misses_cell().unwrap().cell, IVec2::ZERO);
                assert_eq!(moving.step_count(distance), Err(error));
            }
            let up = WalkingKind::new(WalkingBoundaryKind::ZXZ, IVec2::Y).unwrap();
            word(up, &[], &[UpRight, DownLeft], &[])
                .step_word(distance)
                .unwrap_err();
        }
    }

    /// The cell grid rule. After `d` rounds a gliding patch stands at
    /// `(d, d)` and a slowly sliding patch at `(1, d)`, off the grid of
    /// `2d + 2`, so no block of `d` rounds takes either word: a moving walk
    /// repeats the fill for `2d + 2` rounds and a walk in place rejects the
    /// word. The rule is about where the patch ends. It says nothing about
    /// the fault distance of `d` rounds of gliding, which no test here
    /// measures.
    #[test]
    fn d_rounds_of_gliding_or_slow_sliding_do_not_end_on_the_cell_grid() {
        use StepLetter::{UpLeft, UpRight};
        for distance in [3_u32, 5, 7] {
            let pitch = 2 * distance as i32 + 2;
            for (movement, fill) in [(IVec2::ONE, &[UpRight][..]), (IVec2::Y, &[UpRight, UpLeft])] {
                let steps = StepWord::new(&[], fill, &[]).unwrap();
                let moving = WalkingKind::new(WalkingBoundaryKind::ZXZ, movement)
                    .unwrap()
                    .with_steps(steps)
                    .unwrap();
                let letters = moving.step_word(distance).unwrap();
                assert_eq!(letters.len() as u32, 2 * distance + 2);
                // The first time the patch stands on the grid again is the
                // end of the word.
                let mut position = IVec2::ZERO;
                for (round, letter) in letters.iter().enumerate() {
                    position += letter.vector();
                    let on_grid = position.x % pitch == 0 && position.y % pitch == 0;
                    assert_eq!(on_grid, round + 1 == letters.len());
                }
                let in_place = WalkingKind::new(WalkingBoundaryKind::ZXZ, IVec2::ZERO)
                    .unwrap()
                    .with_steps(steps)
                    .unwrap();
                let error = in_place.step_word(distance).unwrap_err();
                assert_eq!(
                    error.misses_cell().unwrap().fill,
                    fill.iter().map(|step| step.vector()).sum()
                );
            }
        }
    }

    #[test]
    fn step_word_repeats_its_fill_until_the_cell_is_full() {
        use StepLetter::{DownRight, Up, UpLeft, UpRight};
        let up = WalkingKind::new(WalkingBoundaryKind::ZXZ, IVec2::Y).unwrap();
        let word = |head: &[StepLetter], fill: &[StepLetter], tail: &[StepLetter]| {
            up.with_steps(StepWord::new(head, fill, tail).unwrap())
                .unwrap()
        };
        for distance in [3_u32, 5, 7] {
            let d = distance as usize;
            // Two diagonal half steps cover one data-qubit pitch, so `d`
            // axial full steps fill the rest: d + 2 rounds.
            let both_kinds = word(&[UpRight, UpLeft], &[Up], &[]);
            let mut letters = vec![UpRight, UpLeft];
            letters.extend(std::iter::repeat_n(Up, d));
            assert_eq!(both_kinds.step_word(distance), Ok(letters));
            assert_eq!(both_kinds.step_count(distance), Ok(distance + 2));

            // A pair fill, with a tail after it: 2d + 2 rounds.
            let tailed = word(&[UpRight], &[UpLeft, UpRight], &[UpLeft]);
            let letters = tailed.step_word(distance).unwrap();
            assert_eq!(letters.len(), 2 * d + 2);
            assert_eq!(letters, up.step_word(distance).unwrap());
            assert_ne!(tailed, up);

            // A head as long as the cell at d = 3 leaves no round to the
            // fill there: the word is its head.
            let full = word(&[Up; 4], &[Up], &[]);
            assert_eq!(full.step_word(distance), Ok(vec![Up; d + 1]));
            // The fill must go forward even where it never repeats, and a
            // head and a tail past the cell leave no count of fills.
            let aside = word(&[Up; 4], &[StepLetter::Right], &[]);
            aside.step_word(distance).unwrap_err();
            let past = word(&[Up; 4], &[Up], &[Up]);
            assert_eq!(
                past.step_word(distance).ok(),
                (d > 3).then(|| vec![Up; d + 1])
            );

            // The orthogonal parts must cancel, the fill must go toward the
            // cell, and a pair of axial full steps needs an even number of
            // lines of data qubits.
            for missing in [
                word(&[UpRight], &[Up], &[]),
                word(&[], &[UpRight, DownRight], &[]),
                word(&[], &[StepLetter::Down], &[]),
                word(&[], &[UpRight, StepLetter::DownLeft], &[]),
            ] {
                let error = missing.step_word(distance).unwrap_err();
                assert_eq!(
                    error.misses_cell().unwrap().cell,
                    IVec2::new(0, 2 * distance as i32 + 2)
                );
                assert_eq!(missing.step_count(distance), Err(error));
            }
            let pair = word(&[], &[Up, Up], &[]);
            assert_eq!(pair.step_count(distance).ok(), Some(distance + 1));
            pair.step_count(distance + 1).unwrap_err();
        }
    }

    #[test]
    fn step_word_has_a_fixed_capacity_and_prints_its_blog_spelling() {
        use StepLetter::{Up, UpLeft, UpRight};
        let word = StepWord::new(&[UpRight, UpLeft], &[Up], &[StepLetter::Down, Up]).unwrap();
        assert_eq!(word.to_string(), "UR,UL,[U],D,U");
        assert_eq!(
            StepWord::new(&[], &[UpRight, UpLeft], &[])
                .unwrap()
                .to_string(),
            "[UR,UL]"
        );
        assert!(std::mem::size_of::<StepWord>() <= 10);

        StepWord::new(&[Up; 4], &[Up], &[Up; 4]).unwrap();
        assert!(matches!(
            StepWord::new(&[Up; 5], &[Up], &[]),
            Err(BlockError::StepWordPartTooLong {
                part: "head",
                letters: 5,
                capacity: 4
            })
        ));
        assert!(matches!(
            StepWord::new(&[], &[Up], &[Up; 5]),
            Err(BlockError::StepWordPartTooLong { part: "tail", .. })
        ));
        for fill in [&[][..], &[Up; 3]] {
            assert!(matches!(
                StepWord::new(&[], fill, &[]),
                Err(BlockError::StepWordFillLength(_))
            ));
        }
    }

    #[test]
    fn walking_kinds_order_hash_and_turn_by_their_step_word() {
        use StepLetter::{Down, Left, Right, Up, UpLeft, UpRight};
        let up = WalkingKind::new(WalkingBoundaryKind::ZXZ, IVec2::Y).unwrap();
        let custom = up
            .with_steps(StepWord::new(&[UpRight, UpLeft], &[Up], &[]).unwrap())
            .unwrap();
        assert_eq!(custom.step_style(), None);
        assert_ne!(custom, up);
        assert_ne!(custom.cmp(&up), Ordering::Equal);
        let hash = |kind: WalkingKind| {
            use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
            BuildHasherDefault::<DefaultHasher>::default().hash_one(kind)
        };
        assert_ne!(hash(custom), hash(up));

        // A quarter turn counterclockwise carries +y to -x.
        let left = custom.turned_to(IVec2::NEG_X).unwrap();
        assert_eq!(left.movement(), IVec2::NEG_X);
        assert_eq!(
            left.steps(),
            StepWord::new(&[UpLeft, StepLetter::DownLeft], &[Left], &[]).unwrap()
        );
        assert_eq!(custom.turned_to(IVec2::Y).unwrap(), custom);
        assert!(matches!(
            custom.turned_to(IVec2::ONE),
            Err(BlockError::StepWordCannotTurn { .. })
        ));

        // A shorthand word follows its style instead.
        let axial = up.with_step_style(WalkStepStyle::Axial).unwrap();
        assert_eq!(axial.steps(), StepWord::new(&[], &[Up], &[]).unwrap());
        for (movement, letter) in [(IVec2::X, Right), (IVec2::NEG_Y, Down)] {
            let turned = axial.turned_to(movement).unwrap();
            assert_eq!(turned.steps(), StepWord::new(&[], &[letter], &[]).unwrap());
        }
        assert_eq!(
            up.turned_to(IVec2::ONE).unwrap(),
            WalkingKind::new(WalkingBoundaryKind::ZXZ, IVec2::ONE).unwrap()
        );
        assert!(matches!(
            axial.turned_to(IVec2::ONE),
            Err(BlockError::AxialStepsNeedAxisMovement(_))
        ));

        // Quarter turns do the same without reading the turn from the
        // movement, so they also turn the word of a walk in place.
        assert_eq!(custom.quarter_turned(1), left);
        assert_eq!(custom.quarter_turned(4), custom);
        assert_eq!(axial.quarter_turned(3), axial.turned_to(IVec2::X).unwrap());
        assert_eq!(up.quarter_turned(2), up.turned_to(IVec2::NEG_Y).unwrap());
        let place = WalkingKind::new(WalkingBoundaryKind::ZXZ, IVec2::ZERO).unwrap();
        let wiggle = |first, second| {
            place
                .with_steps(StepWord::new(&[], &[first, second], &[]).unwrap())
                .unwrap()
        };
        let down_right = StepLetter::DownRight;
        assert_eq!(
            wiggle(UpLeft, down_right).quarter_turned(1),
            wiggle(StepLetter::DownLeft, UpRight)
        );
        assert_eq!(
            wiggle(UpLeft, down_right).quarter_turned(2),
            wiggle(down_right, UpLeft)
        );
        // The shorthand of a walk in place stays the shorthand.
        assert_eq!(place.quarter_turned(1), place);
        // A movement cannot say how to turn the word of a walk in place.
        assert_eq!(place.turned_to(IVec2::ZERO).unwrap(), place);
        assert!(matches!(
            wiggle(UpLeft, down_right).turned_to(IVec2::X),
            Err(BlockError::StepWordCannotTurn { .. })
        ));
        assert!(matches!(
            custom.turned_to(IVec2::ZERO),
            Err(BlockError::StepWordCannotTurn { .. })
        ));
    }

    #[test]
    fn test_block_order_prefers_tagged_blocks_then_tag_then_position() {
        let mut blocks = [
            Block::new(IVec3::new(2, 0, 0), BlockKind::Port),
            Block::new(IVec3::new(1, 0, 0), BlockKind::Port)
                .with_tag("b")
                .expect("valid tag"),
            Block::new(IVec3::new(0, 0, 0), BlockKind::Port)
                .with_tag("a")
                .expect("valid tag"),
        ];

        blocks.sort();

        assert_eq!(
            blocks.iter().map(|block| block.pos).collect::<Vec<_>>(),
            vec![
                IVec3::new(0, 0, 0),
                IVec3::new(1, 0, 0),
                IVec3::new(2, 0, 0)
            ]
        );
    }

    #[test]
    fn test_block_order_breaks_ties_by_kind() {
        let mut blocks = [
            Block::new(IVec3::ZERO, BlockKind::Y)
                .with_tag("tag")
                .expect("valid tag"),
            Block::new(IVec3::ZERO, BlockKind::Port)
                .with_tag("tag")
                .expect("valid tag"),
        ];

        blocks.sort();

        assert_eq!(blocks[0].kind, BlockKind::Y);
        assert_eq!(blocks[1].kind, BlockKind::Port);
    }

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
    fn with_tag_accepts_symbols() {
        for tag in ["if", "0", "^", "()", "π"] {
            let block = Block::new(IVec3::ZERO, BlockKind::Port)
                .with_tag(tag)
                .unwrap();
            assert_eq!(block.tag(), Some(tag));
        }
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
    fn cube_height_drives_cells_not_rounds() {
        let half = Block::new(IVec3::ZERO, BlockKind::Cube(CubeKind::ZXZ))
            .with_height("d/2".parse().expect("valid height"))
            .expect("cube accepts a height");
        // One cell, exactly like an ordinary cube: no extra reserved offsets, no
        // second connectable endpoint.
        assert_eq!(half.reserved_offsets().as_slice(), [IVec3::ZERO]);
        assert_eq!(half.connectable_offsets().as_slice(), [IVec3::ZERO]);
        assert_eq!(half.height().rounds(7), 4);

        let tall = half
            .with_height("3d/2".parse().expect("valid height"))
            .expect("cube accepts a height");
        assert_eq!(
            tall.reserved_offsets().as_slice(),
            [IVec3::ZERO, IVec3::new(0, 0, 1)]
        );
        assert_eq!(tall.height().rounds(7), 11);
    }

    #[test]
    fn display_emits_the_canonical_height_only_for_non_default_cubes() {
        let plain = Block::new(IVec3::ZERO, BlockKind::Cube(CubeKind::ZXZ));
        assert_eq!(plain.to_string(), "ZXZ [0, 0, 0]");

        let scaled = plain
            .with_height("2d/4".parse().expect("valid height"))
            .expect("cube accepts a height");
        assert_eq!(scaled.to_string(), "ZXZ [0, 0, 0] height=d/2");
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
