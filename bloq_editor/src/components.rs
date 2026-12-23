//! Bevy ECS components tagging the editor's 3D scene entities and the small
//! value types (graph elements, camera framing) attached to them.

use bevy::prelude::*;
pub(crate) use bloq_editor_worker::{CameraSettings, GraphElement, PipeKey};

/// Marks the single orbit camera that renders the editor viewport.
#[derive(Component)]
pub(crate) struct EditorCamera;

/// Stores a rendered entity's base material so highlight/selection overlays can
/// be reverted to it.
#[derive(Component)]
pub(crate) struct OriginalMaterial(pub(crate) Handle<StandardMaterial>);

/// Connect a picking entity to the document element it renders.
#[derive(Component, Clone, Copy)]
pub(crate) struct RenderedGraphElement(pub(crate) GraphElement);

/// Marks a world-space axis bar drawn at the origin.
#[derive(Component, Clone, Copy)]
pub(crate) enum AxisHelper {
    X,
    Y,
    Z,
}

/// Marks one visual layer of the grid overlay drawn at the current editing plane.
#[derive(Component)]
pub(crate) struct CurrentPlaneGrid {
    pub(crate) part: CurrentPlaneGridPart,
}

/// The distinct layers of the current-plane grid, each drawn as its own mesh.
///
/// The height anchor stays fixed at the origin while the connectors and block
/// markers follow the camera focus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CurrentPlaneGridPart {
    HeightAnchor,
    Connectors,
    BlockMarkers,
}

/// Marks the root entity that all rendered block/pipe meshes are parented to.
#[derive(Component)]
pub(crate) struct GraphRoot;

/// Marks the translucent mesh previewing where a block would be placed.
#[derive(Component)]
pub(crate) struct PreviewMesh;

/// Marks the mesh previewing a walking block's oblique path.
#[derive(Component)]
pub(crate) struct WalkingPreviewMesh;

/// A clickable preview marker for a candidate pipe/walking endpoint, carrying
/// the source and target grid cells it would connect.
#[derive(Component)]
pub(crate) struct PreviewEndpointMesh {
    pub(crate) endpoint: PreviewEndpoint,
    pub(crate) source_pos: Option<IVec3>,
    pub(crate) target_pos: Option<IVec3>,
}

/// Identifies which preview endpoint marker an entity represents.
///
/// `PipeHint`/`WalkingHint` carry the index of the candidate among the fixed
/// pool of hint slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PreviewEndpoint {
    Start,
    End,
    PipeHint(usize),
    WalkingHint(usize),
}
