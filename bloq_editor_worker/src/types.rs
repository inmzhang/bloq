//! Values shared by the editor, worker jobs and saved sessions.

use bloq_graph::{BlockGraph, BranchArm};
use glam::{IVec3, Vec3};
use strum::Display;

/// A pickable piece of the block graph: a block at a grid cell, or a pipe
/// between two adjacent cells.
///
/// Pipe endpoints are unordered; use [`GraphElement::canonical`] before
/// comparing or hashing so the two orderings compare equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum GraphElement {
    /// A block at its grid position.
    Block(IVec3),
    /// A pipe joining two block positions.
    Pipe(IVec3, IVec3),
}

impl GraphElement {
    /// Returns the element with pipe endpoints in a canonical order, so
    /// `Pipe(u, v)` and `Pipe(v, u)` normalize to the same value.
    pub fn canonical(self) -> Self {
        match self {
            Self::Block(pos) => Self::Block(pos),
            Self::Pipe(u, v) => {
                let key = PipeKey::new(u, v);
                Self::Pipe(key.a, key.b)
            }
        }
    }

    /// Iterates over every displayed block and pipe in `graph`.
    pub fn all_in(graph: &BlockGraph) -> impl Iterator<Item = Self> + '_ {
        graph.blocks().map(|block| Self::Block(block.pos())).chain(
            graph
                .pipe_endpoints_with_blocks()
                .map(|(u, v, _, _, _)| Self::Pipe(u, v).canonical()),
        )
    }
}

/// An order-independent key for a pipe, with endpoints sorted so either
/// direction produces the same key. Used to index pipes in maps and sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipeKey {
    /// Lexicographically first endpoint.
    pub a: IVec3,
    /// Lexicographically last endpoint.
    pub b: IVec3,
}

impl PipeKey {
    /// Builds a key from two endpoints, sorting them so `new(u, v)` and
    /// `new(v, u)` are equal.
    pub fn new(u: IVec3, v: IVec3) -> Self {
        if (u.x, u.y, u.z) <= (v.x, v.y, v.z) {
            Self { a: u, b: v }
        } else {
            Self { a: v, b: u }
        }
    }
}

/// Orbit-camera framing: a focus point plus spherical offset (`radius`,
/// azimuth `alpha`, polar `beta` in radians).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CameraSettings {
    /// World-space center of the orbit.
    pub focus: Vec3,
    /// Camera distance from the center.
    pub radius: f32,
    /// Azimuth in radians.
    pub alpha: f32,
    /// Polar angle in radians.
    pub beta: f32,
}

impl Default for CameraSettings {
    fn default() -> Self {
        Self {
            focus: Vec3::ZERO,
            radius: 51.961525,
            alpha: std::f32::consts::FRAC_PI_4 * 3.0,
            beta: 0.9553166,
        }
    }
}

/// Stable identifier for an editor tab, unique for the lifetime of the session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct EditorTabId(u64);

impl EditorTabId {
    /// Exclusive upper bound on IDs in a version 1 session.
    pub const LIMIT: u64 = u32::MAX as u64;

    /// Reconstruct a saved identifier.
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    /// Numeric identity for UI messages and saved links.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// The editor's top-level interaction mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display, serde::Serialize, serde::Deserialize)]
pub enum EditorMode {
    /// Inspect, select, and orbit; no placement.
    View,
    /// Inspect the materialized graph colored by reusable module definition.
    Module,
    /// Place blocks/pipes and edit existing ones (double-click to open the
    /// attribute editor).
    Edit,
    /// Inspect the compiled Bloq program in the graph/circuit viewer.
    Bloq,
}

impl EditorMode {
    /// Whether this mode replaces the 3D viewport with a full-width panel, and
    /// therefore hides the panels and overlays that annotate that viewport.
    pub const fn covers_viewport(self) -> bool {
        matches!(self, Self::Bloq)
    }
}

/// Which primitive the Edit-mode pointer places on click.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Display, Default, serde::Serialize, serde::Deserialize,
)]
pub enum PlacementTool {
    /// Place a block.
    #[default]
    Block,
    /// Connect two blocks.
    Pipe,
}

/// An unfinished branch whose boundary still belongs to its parent graph.
#[derive(Debug, Clone)]
pub struct PendingBranchArm {
    /// Authored branch name.
    pub name: String,
    /// Captured blocks and pipes, including cut pipes.
    pub arm: BranchArm,
    /// Which condition value selects this arm.
    pub captured_true: bool,
}

/// The selectable editor colour themes. `Light` is the default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum ThemePreset {
    /// Default light palette.
    #[default]
    Light,
    /// Dark Gruvbox Material palette.
    GruvboxMaterial,
}

/// Link from a module edit to the parent document that opened it.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DefinitionEdit {
    /// Parent document.
    pub parent: EditorTabId,
    /// Module definition to replace.
    pub name: String,
    /// Original source used to reject stale edits.
    pub original: String,
}

/// The download format the compile panel emits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display, serde::Serialize, serde::Deserialize)]
pub enum CompileOutputFormat {
    /// A Stim circuit.
    Stim,
    /// The human-readable Bloq IR text exchange format (`.bloqir`).
    IrText,
    /// The compact binary Bloq IR exchange format (`.bloq`).
    IrBinary,
}

impl CompileOutputFormat {
    /// Every format, in menu order.
    pub const ALL: [Self; 3] = [Self::Stim, Self::IrText, Self::IrBinary];

    /// The file extension (without the dot) for the downloaded output.
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Stim => "stim",
            Self::IrText => bloq_ir::BLOQ_TEXT_EXTENSION,
            Self::IrBinary => bloq_ir::BLOQ_BINARY_EXTENSION,
        }
    }

    /// The human-readable name shown in the format selector.
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::Stim => "Stim",
            Self::IrText => "IR text",
            Self::IrBinary => "IR binary",
        }
    }
}
