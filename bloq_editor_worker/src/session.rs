//! Version 1 editor session data and graph reconstruction shared by native
//! recovery and the browser worker. No runtime entities or UI handles are saved.

use crate::{
    CameraSettings, CompileOutputFormat, DefinitionEdit, EditorMode, EditorTabId, GraphElement,
    PendingBranchArm, PlacementTool, ThemePreset,
};
use bloq_graph::composition::unique_name;
use bloq_graph::{Block, BlockGraph, BlockKind, BranchArm, GalleryCategory};
use eyre::{ContextCompat, Result, ensure};
use glam::IVec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;

/// The editor JSON schema is independent of the binary Bloq IR.
pub const SESSION_VERSION: u32 = 1;

/// Farthest the orbit camera may dolly out, in world units.
pub const MAX_CAMERA_RADIUS: f32 = 8_000.0;

/// All documents and the active tab in a versioned autosave.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Session {
    /// Session format version.
    pub version: u32,
    /// Tab selected when the save was captured.
    pub active: EditorTabId,
    /// Open tabs in display order.
    pub tabs: Vec<SavedTab>,
}

/// Persistent contents of a tab, including its independent text draft.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SavedTab {
    /// Stable document identity.
    pub id: EditorTabId,
    /// Title displayed in the tab strip.
    pub title: String,
    /// Current graph document.
    pub document: Arc<SavedDocument>,
    #[serde(default)]
    /// Optional undo history from versions that support it.
    pub history: Option<Arc<SavedHistory>>,
    /// Exact draft text, including comments and incomplete input.
    pub blog: Arc<str>,
    #[serde(default)]
    /// Prior drafts available for manual recovery.
    pub text_history: Arc<[String]>,
    #[serde(default)]
    /// Whether the graph and draft need explicit reconciliation.
    pub text_conflict: bool,
    /// Suggested file name for export.
    pub export_path: String,
    /// Parent link for an open definition editor.
    pub definition_edit: Option<DefinitionEdit>,
    /// Per-tab view and window preferences.
    pub view: SavedView,
    /// Orbit camera framing.
    pub camera: CameraSettings,
    /// Download and compiler options.
    pub compile: SavedCompile,
    // Revisions only gate expensive capture; they have no meaning after reload.
    #[serde(skip)]
    /// Runtime-only graph revision for incremental autosave.
    pub graph_revision: u64,
    #[serde(skip)]
    /// Runtime-only text revision for incremental autosave.
    pub blog_revision: u64,
    #[serde(skip)]
    /// Runtime-only prior-draft revision.
    pub text_history_revision: u64,
    // A hidden buffer can add its old text to the saved history without
    // disturbing the live editor's history revision.
    #[serde(skip)]
    /// Runtime-only marker for text refreshed while the pane was closed.
    pub refreshed_blog: bool,
}

/// Undo and redo history in chronological order.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SavedHistory {
    /// Documents on either side of the history cursor.
    pub entries: Vec<Arc<SavedDocument>>,
    /// Index of the selected history entry.
    pub current: usize,
    #[serde(skip)]
    /// Runtime-only identities for reusing unchanged entries.
    pub cache_ids: Vec<u64>,
}

impl SavedHistory {
    /// Documents to decode in history order. A matching cursor entry reuses the
    /// live document (`None`) so both retain the same authored source identity.
    pub fn documents_to_restore<'a>(
        &'a self,
        live: &'a SavedDocument,
    ) -> impl Iterator<Item = Option<&'a SavedDocument>> {
        self.entries.iter().enumerate().map(move |(index, entry)| {
            (index != self.current || entry.as_ref() != live).then_some(entry.as_ref())
        })
    }
}

/// Graph body, module hierarchy and unfinished branch transaction.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct SavedDocument {
    /// BLOG describing visible geometry and actions.
    pub graph: String,
    /// External Boolean inputs absent from a BLOG body.
    pub inputs: Vec<String>,
    /// Branches shown on the false path.
    pub false_arms: Vec<String>,
    // Keep the version-1 wire field while the source becomes a BlockGraph.
    #[serde(rename = "module_program")]
    /// Authored program with its complete module hierarchy.
    pub source_graph: Option<String>,
    /// Unfinished branch capture, if any.
    pub pending_arm: Option<SavedArm>,
}

/// Captured branch with a BLOG container for its cut endpoints.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct SavedArm<G = String> {
    /// Name of the branch being captured.
    pub name: String,
    /// Condition value for the captured arm.
    pub captured_true: bool,
    /// BLOG in a session, a checked source snapshot in worker transport.
    pub graph: G,
    /// Arm-owned blocks in canonical order. Version 1 stores an array of triples.
    pub owned: BTreeSet<[i32; 3]>,
}

/// Editor settings included in each view by version 1.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SavedView {
    #[serde(with = "block_kind")]
    /// Block selected in the placement palette.
    pub block_kind: BlockKind,
    /// Active placement tool.
    pub placement_tool: PlacementTool,
    /// Interaction mode.
    pub mode: EditorMode,
    /// Rendered space between adjacent blocks.
    pub pipe_length: f32,
    /// Spatial axis index for transformations.
    pub transform_axis: usize,
    /// Grid level being edited.
    pub plane_height: i32,
    /// Show the world axes.
    pub show_axis: bool,
    /// Show the placement grid.
    pub show_grid: bool,
    /// Show annotated ports.
    pub show_port_tags: bool,
    /// Window background as sRGBA components.
    pub bg_color: [f32; 4],
    /// Selected blocks and pipes.
    pub selected_elements: HashSet<GraphElement>,
    /// Branch name being edited.
    pub branch_name: String,
    /// Limit the view to the working layer.
    pub view_current_layer_only: bool,
    /// Whether the BLOG editor is open.
    pub show_blog_buffer: bool,
    /// Whether keyboard help is open.
    pub show_help_window: bool,
    /// Theme in use at save time.
    pub theme_preset: ThemePreset,
    /// Whether the gallery section is expanded.
    pub gallery_panel_expanded: bool,
    /// Whether the tools panel is visible.
    pub show_side_panel: bool,
    /// Current gallery filter text.
    pub gallery_search: String,
    /// Selected gallery category, if any.
    pub gallery_category: Option<String>,
}

/// Inputs retained between compilations.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SavedCompile {
    /// Editable code distance text.
    pub code_distance: String,
    /// Requested download format.
    pub format: CompileOutputFormat,
    /// Enable idealized Pauli-product T preparation.
    pub prepare_t_with_mpps: bool,
}

impl Session {
    /// Check the envelope before decoding fields whose representation may have
    /// changed, so a future save reports its version instead of a parser error.
    ///
    /// # Errors
    ///
    /// Reports incompatible versions and malformed payloads.
    pub fn from_json(json: &str) -> Result<Self> {
        #[derive(Deserialize)]
        struct Header {
            version: u32,
        }
        let header: Header = serde_json::from_str(json)?;
        Self::check_version(header.version)?;
        Ok(serde_json::from_str(json)?)
    }

    fn check_version(version: u32) -> Result<()> {
        ensure!(
            version == SESSION_VERSION,
            "Unsupported editor session version {version} (expected {SESSION_VERSION})"
        );
        Ok(())
    }

    /// Check document identities, history cursors and view settings before loading.
    ///
    /// # Errors
    ///
    /// Rejects incompatible versions, invalid references and out-of-range values.
    pub fn validate(&self) -> Result<()> {
        Self::check_version(self.version)?;
        let ids: HashSet<_> = self.tabs.iter().map(|tab| tab.id).collect();
        ensure!(
            ids.len() == self.tabs.len()
                && ids.contains(&self.active)
                && ids.iter().all(|id| id.get() < EditorTabId::LIMIT),
            "Invalid saved tab identities"
        );
        for tab in &self.tabs {
            ensure!(
                tab.camera.focus.is_finite()
                    && tab.camera.radius > 0.0
                    && tab.camera.radius <= MAX_CAMERA_RADIUS
                    && tab.camera.alpha.is_finite()
                    && (0.0..std::f32::consts::PI).contains(&tab.camera.beta),
                "Invalid saved camera"
            );
            if let Some(history) = &tab.history {
                ensure!(
                    history.current < history.entries.len(),
                    "Invalid saved undo history cursor"
                );
            }
            let view = &tab.view;
            ensure!(
                view.pipe_length.is_finite() && view.pipe_length >= 0.0,
                "Invalid saved pipe length"
            );
            ensure!(
                view.bg_color
                    .iter()
                    .all(|x| x.is_finite() && (0.0..=1.0).contains(x)),
                "Invalid saved background color"
            );
            ensure!(view.transform_axis < 3, "Invalid saved transform axis");
            if let Some(category) = &view.gallery_category {
                category.parse::<GalleryCategory>()?;
            }
        }
        Ok(())
    }
}

/// The editable graph, its source and any pending branch transaction.
#[derive(Debug, Clone, Default)]
pub struct GraphDocument {
    /// Current projection with the saved branch choices.
    pub graph: BlockGraph,
    /// Complete authored source for modular documents.
    pub source_graph: Option<Arc<BlockGraph>>,
    /// Pending branch transaction.
    pub pending_branch_arm: Option<PendingBranchArm>,
}

impl SavedDocument {
    /// Save one graph or history entry without deriving a new logical interface.
    ///
    /// # Errors
    ///
    /// Returns an error if the pending branch cannot be represented in BLOG.
    pub fn capture_parts(
        visible: &BlockGraph,
        source: Option<&BlockGraph>,
        pending: Option<&PendingBranchArm>,
    ) -> Result<Self> {
        Ok(Self {
            graph: visible.to_blog_body_text(),
            inputs: visible.action_graph().inputs().map(str::to_owned).collect(),
            false_arms: visible
                .branch_definitions()
                .iter()
                .filter(|branch| !branch.shown_true())
                .map(|branch| branch.name.clone())
                .collect(),
            // The visible body already stores flat edits, including unfinished
            // Ports that cannot yet be serialized as a module program.
            source_graph: source
                .filter(|graph| graph.has_module_structure())
                .map(BlockGraph::to_blog_text),
            pending_arm: pending
                .map(|pending| -> Result<SavedArm> {
                    // An arm's cut pipes refer to prefix blocks. Include those in its
                    // BLOG container, then retain only the owned blocks on restore.
                    let mut graph = BlockGraph::new();
                    for block in pending.arm.blocks() {
                        graph.try_add_block(block.clone())?;
                    }
                    for pipe in pending.arm.pipes() {
                        for endpoint in [pipe.endpoints().0, pipe.endpoints().1] {
                            if graph.get_endpoint_block(endpoint).is_none() {
                                let block = visible
                                    .get_endpoint_block(endpoint)
                                    .wrap_err("Captured arm is missing a cut endpoint")?;
                                graph.try_add_block(block.clone())?;
                            }
                        }
                        graph.try_add_pipe(pipe.clone())?;
                    }
                    Ok(SavedArm {
                        name: pending.name.clone(),
                        captured_true: pending.captured_true,
                        graph: graph.to_blog_body_text(),
                        owned: pending.arm.blocks().map(|b| b.pos().to_array()).collect(),
                    })
                })
                .transpose()?,
        })
    }

    /// Parse the authored graph and restore visible branch choices.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic for malformed graph data or an invalid captured arm.
    pub fn restore(&self) -> Result<GraphDocument> {
        self.restore_with_container().map(|(document, _)| document)
    }

    // A pending arm's cut endpoints live in the container, not the captured
    // branch. Keep it for snapshot transport without parsing its BLOG twice.
    pub(crate) fn restore_with_container(&self) -> Result<(GraphDocument, Option<BlockGraph>)> {
        let source_graph = self
            .source_graph
            .as_ref()
            .map(|text| -> Result<_> {
                let ast = bloq_graph::parse_blog_program_to_ast(text)?;
                Ok(Arc::new(bloq_graph::lower_blog_graph_ast_deferred(&ast)?))
            })
            .transpose()?;
        let mut graph = bloq_graph::lower_blog_ast_lenient(
            &bloq_graph::parse_blog_to_ast(&self.graph)?,
            self.inputs.clone(),
        )?;
        for name in &self.false_arms {
            graph.set_shown_branch_arm(name, false)?;
        }
        let container = self
            .pending_arm
            .as_ref()
            .map(|arm| BlockGraph::from_blog_text(&arm.graph))
            .transpose()?;
        let pending_branch_arm = self
            .pending_arm
            .as_ref()
            .zip(container.as_ref())
            .map(|(arm, graph)| arm.restore(graph))
            .transpose()?;
        Ok((
            GraphDocument {
                graph,
                source_graph,
                pending_branch_arm,
            },
            container,
        ))
    }
}

impl<G> SavedArm<G> {
    /// Native parsing and worker hydration check the same captured-arm ownership.
    pub(crate) fn restore(&self, graph: &BlockGraph) -> Result<PendingBranchArm> {
        ensure!(
            self.owned
                .iter()
                .all(|pos| graph.has_block_at(IVec3::from(*pos))),
            "Invalid captured arm"
        );
        Ok(PendingBranchArm {
            name: self.name.clone(),
            captured_true: self.captured_true,
            arm: BranchArm::new(
                graph
                    .blocks()
                    .filter(|block| self.owned.contains(&block.pos().to_array()))
                    .cloned()
                    .collect(),
                graph.pipes().cloned().collect(),
            ),
        })
    }
}

/// Resolve the authored program for copying, compiling or checking a recovered draft.
///
/// # Errors
///
/// An unfinished capture or an invalid leaf edit prevents resolution.
pub fn resolve_graph(
    graph: &BlockGraph,
    source: Option<&BlockGraph>,
    pending: Option<&PendingBranchArm>,
) -> Result<BlockGraph> {
    ensure!(
        pending.is_none(),
        "Finish or cancel the captured branch arm first"
    );
    match source {
        Some(program) if !program.root().instances.is_empty() => Ok(program.clone()),
        Some(program) => replace_leaf_body(program, graph),
        None => {
            let ast = bloq_graph::parse_blog_program_to_ast(&graph.to_blog_text())?;
            Ok(bloq_graph::lower_blog_graph_ast_deferred(&ast)?)
        }
    }
}

/// Return the synchronized text and conflict flag for an independently saved draft.
/// Unfinished captures with no draft must still allow editing the graph.
pub fn recovery_sync(program: Option<&BlockGraph>, draft: &str) -> (Option<String>, bool) {
    let Some(program) = program else {
        return (None, !draft.is_empty());
    };
    let graph_text = program.to_blog_text();
    if BlockGraph::from_text(draft).is_ok_and(|parsed| parsed.to_blog_text() == graph_text) {
        (Some(draft.to_owned()), false)
    } else {
        (Some(graph_text), true)
    }
}

/// Preserve authored interface names/types when editing a leaf's geometry.
///
/// # Errors
///
/// Returns a diagnostic if the program is composed or its replacement
/// geometry cannot be expressed as a leaf with a valid interface.
pub fn replace_leaf_body(program: &BlockGraph, graph: &BlockGraph) -> eyre::Result<BlockGraph> {
    ensure!(
        program.root().instances.is_empty(),
        "Edit a definition in Modules to change composed geometry"
    );
    // Geometry alone needs only port inference. BLOG export also localizes
    // qualified action, input and branch names from flattened definitions.
    let inferred = if !graph.has_actions()
        && graph.action_graph().inputs().next().is_none()
        && graph.branch_definitions().is_empty()
    {
        graph.clone().with_inferred_interface()?
    } else {
        let ast = bloq_graph::parse_blog_program_to_ast(&graph.to_blog_text())?;
        bloq_graph::lower_blog_graph_ast_deferred(&ast)?
    };
    let mut modules = program
        .modules()
        .map(BlockGraph::clone_local_definition)
        .collect::<Vec<_>>();
    let root = modules
        .iter_mut()
        .find(|m| m.name == BlockGraph::ENTRY_MODULE)
        .wrap_err("Missing entry module")?;
    let old_ports = std::mem::take(&mut root.interface.quantum_ports);
    let interface = root.interface.clone();
    *root = inferred.clone_local_definition();
    root.interface = interface;
    for input in &inferred.root().interface.bit_inputs {
        if !root.interface.bit_inputs.contains(input) {
            root.interface.bit_inputs.push(input.clone());
        }
    }
    for port in &inferred.root().interface.quantum_ports {
        let mut port = port.clone();
        if let Some(old) = old_ports.iter().find(|old| old.position == port.position) {
            port.name.clone_from(&old.name);
            port.resource_type.clone_from(&old.resource_type);
        } else {
            let used = old_ports
                .iter()
                .map(|p| p.name.clone())
                .chain(root.interface.quantum_ports.iter().map(|p| p.name.clone()))
                .chain(root.interface.bit_inputs.iter().cloned())
                .chain(root.interface.bit_outputs.iter().map(|p| p.name.clone()))
                .collect();
            port.name = unique_name(&port.name, &used);
        }
        root.interface.quantum_ports.push(port);
    }
    Ok(BlockGraph::from_definitions(modules)?)
}

/// Reuse BLOG's full block-kind codec (including walking/rotation parameters).
mod block_kind {
    use super::*;

    pub(super) fn serialize<S: serde::Serializer>(
        kind: &BlockKind,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&Block::new(IVec3::ZERO, *kind))
    }

    pub(super) fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BlockKind, D::Error> {
        let text = String::deserialize(deserializer)?;
        let source = format!("BLOG 1.0\n0: {text}\n");
        let graph = BlockGraph::from_blog_text(&source).map_err(|error| {
            serde::de::Error::custom(format!("Invalid saved placement block: {error}"))
        })?;
        if graph.block_count() != 1 {
            return Err(serde::de::Error::custom(
                "Saved placement kind must contain exactly one block",
            ));
        }
        graph
            .get_block(IVec3::ZERO)
            .map(Block::kind)
            .ok_or_else(|| serde::de::Error::custom("Saved placement block is missing"))
    }
}
