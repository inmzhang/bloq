//! File exports use the same world orientation and lighting as the editor.

use std::collections::BTreeMap;
use std::path::Path;

use bloq_graph::{BlockGraph, StabilizerGenerator};
use bloq_utils::RGBA;

use super::{
    GltfData, GltfFaceSelector, POPPED_X_FACE_COLOR, POPPED_Y_FACE_COLOR, POPPED_Z_FACE_COLOR,
    block_graph_as_gltf_data_with_modules, block_graph_as_gltf_data_with_popped_faces,
    module_html_geometry, stabilizer_as_gltf_data,
};
use crate::{ModuleView, VizError, module_color};

const OUTER_FACE_OPACITY_SCALE: f32 = 0.55;
fn emphasize_popped_faces(mut data: GltfData) -> GltfData {
    let mut triangles: BTreeMap<RGBA, Vec<[glam::Vec3; 3]>> = BTreeMap::new();
    for (color, faces) in std::mem::take(&mut data.triangles) {
        let color = match color {
            RGBA::X_RED => POPPED_X_FACE_COLOR,
            RGBA::Y_GREEN => POPPED_Y_FACE_COLOR,
            RGBA::Z_BLUE => POPPED_Z_FACE_COLOR,
            _ => RGBA { a: 255, ..color },
        };
        triangles.entry(color).or_default().extend(faces);
    }
    data.triangles = triangles;
    data
}

/// Builds the export glTF scene, optionally overlaying a stabilizer generator.
fn build_export_gltf(
    graph: &BlockGraph,
    pipe_length: f32,
    stabilizer: Option<&StabilizerGenerator>,
    popped_faces: &[GltfFaceSelector],
) -> Result<GltfData, VizError> {
    graph.require_flat_hierarchy("glTF export")?;
    let mut data = block_graph_as_gltf_data_with_popped_faces(graph, pipe_length, popped_faces);
    if !popped_faces.is_empty() {
        data = emphasize_popped_faces(data);
    }
    let editor_world = |point: glam::Vec3| glam::vec3(point.x, point.z, -point.y);
    data = data.map_points(editor_world);
    if let Some(stabilizer) = stabilizer {
        if popped_faces.is_empty() {
            data = data.scale_face_opacity(OUTER_FACE_OPACITY_SCALE);
        }
        let stabilizer_data =
            stabilizer_as_gltf_data(stabilizer, graph, pipe_length)?.map_points(editor_world);
        data.extend(stabilizer_data);
    }
    Ok(data)
}

/// Exports an independent rendering projection colored by module definition.
///
/// Uses the editor's opaque ownership colors and retains ordinary colors on
/// cross-definition pipes. The authored hierarchy is unchanged.
///
/// # Errors
///
/// Returns a materialization, serialization, or file-I/O error.
pub fn write_module_gltf_file(
    graph: &BlockGraph,
    pipe_length: f32,
    path: impl AsRef<Path>,
    popped_faces: &[GltfFaceSelector],
) -> Result<(), VizError> {
    let flat = graph.flatten()?;
    let modules = ModuleView::from_graph(graph, &flat);
    let data =
        block_graph_as_gltf_data_with_modules(&flat, pipe_length, popped_faces, modules.as_ref())
            .map_points(|point| glam::vec3(point.x, point.z, -point.y));
    data.to_file(path)
}

/// Exports a module ownership view with independently toggled definition highlights.
///
/// Retains the authored graph and creates an independent flat rendering
/// projection. The HTML embeds its model and loads model-viewer from a CDN.
///
/// # Errors
///
/// Returns a materialization, serialization, or file-I/O error.
pub fn write_module_html_viewer(
    graph: &BlockGraph,
    pipe_length: f32,
    path: impl AsRef<Path>,
    popped_faces: &[GltfFaceSelector],
) -> Result<(), VizError> {
    let flat = graph.flatten()?;
    let modules = ModuleView::from_graph(graph, &flat);
    let (data, ranges) = module_html_geometry(&flat, pipe_length, popped_faces, modules.as_ref());
    let data = data.map_points(|point| glam::vec3(point.x, point.z, -point.y));
    let mut legend = String::new();
    if let Some(modules) = modules {
        legend.push_str("<details class=\"module-legend\" open><summary>Modules</summary><ul>");
        for (index, module) in modules.modules().iter().enumerate() {
            let color = module_color(index);
            let name = module
                .name
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
                .replace('"', "&quot;");
            let instance_suffix = if module.instance_count == 1 { "" } else { "s" };
            let block_suffix = if module.block_count == 1 { "" } else { "s" };
            legend.push_str(&format!("<li><label><input type=\"checkbox\" data-module=\"{index}\" checked disabled aria-label=\"Highlight {name}\"><i style=\"background:#{:02x}{:02x}{:02x}\"></i>{name}<br>{} instance{instance_suffix} · {} block{block_suffix}</label></li>",
                color.r, color.g, color.b, module.instance_count, module.block_count));
        }
        legend.push_str("</ul></details>");
    }
    write_html(path.as_ref(), data.to_module_html_str(&legend, &ranges)?)
}

/// Exports the graph as a `.gltf` file, optionally overlaying a stabilizer generator.
///
/// Uses the editor's orientation and baked diffuse lighting in unlit materials.
///
/// # Errors
///
/// Returns a graph, serialization, or file-I/O error.
pub fn write_to_gltf_file(
    graph: &BlockGraph,
    pipe_length: f32,
    path: impl AsRef<Path>,
    stabilizer: Option<&StabilizerGenerator>,
    popped_faces: &[GltfFaceSelector],
) -> Result<(), VizError> {
    build_export_gltf(graph, pipe_length, stabilizer, popped_faces)?.to_file(path)
}

/// Exports the graph as an HTML viewer with an embedded glTF scene.
///
/// The model data is embedded as a base64 data URI, but the `model-viewer`
/// renderer is loaded from a CDN, so the page requires network access.
///
/// # Errors
///
/// Returns a graph, serialization, or file-I/O error.
pub fn write_to_gltf_html_viewer(
    graph: &BlockGraph,
    pipe_length: f32,
    path: impl AsRef<Path>,
    stabilizer: Option<&StabilizerGenerator>,
    popped_faces: &[GltfFaceSelector],
) -> Result<(), VizError> {
    let gltf_data = build_export_gltf(graph, pipe_length, stabilizer, popped_faces)?;
    write_html(path.as_ref(), gltf_data.to_html_str()?)
}

fn write_html(path: &Path, html: String) -> Result<(), VizError> {
    std::fs::write(path, html).map_err(|source| VizError::Io {
        path: path.to_owned(),
        source,
    })
}

/// Export a flat graph or a module ownership view by method call.
///
/// This trait is sealed and implemented only for [`BlockGraph`].
pub trait BlockGraphVizExt: crate::private::Sealed {
    /// Write a glTF scene colored by module definition.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`write_module_gltf_file`].
    fn write_module_gltf_file(
        &self,
        pipe_length: f32,
        path: impl AsRef<Path>,
        popped_faces: &[GltfFaceSelector],
    ) -> Result<(), VizError>;

    /// Write an interactive HTML viewer with a module legend.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`write_module_html_viewer`].
    fn write_module_html_viewer(
        &self,
        pipe_length: f32,
        path: impl AsRef<Path>,
        popped_faces: &[GltfFaceSelector],
    ) -> Result<(), VizError>;

    /// Write a flat glTF scene with an optional stabilizer overlay.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`write_to_gltf_file`].
    fn write_to_gltf_file(
        &self,
        pipe_length: f32,
        path: impl AsRef<Path>,
        stabilizer: Option<&StabilizerGenerator>,
        popped_faces: &[GltfFaceSelector],
    ) -> Result<(), VizError>;

    /// Write a flat HTML viewer with an optional stabilizer overlay.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`write_to_gltf_html_viewer`].
    fn write_to_gltf_html_viewer(
        &self,
        pipe_length: f32,
        path: impl AsRef<Path>,
        stabilizer: Option<&StabilizerGenerator>,
        popped_faces: &[GltfFaceSelector],
    ) -> Result<(), VizError>;
}

impl BlockGraphVizExt for BlockGraph {
    fn write_module_gltf_file(
        &self,
        pipe_length: f32,
        path: impl AsRef<Path>,
        popped_faces: &[GltfFaceSelector],
    ) -> Result<(), VizError> {
        write_module_gltf_file(self, pipe_length, path, popped_faces)
    }

    fn write_module_html_viewer(
        &self,
        pipe_length: f32,
        path: impl AsRef<Path>,
        popped_faces: &[GltfFaceSelector],
    ) -> Result<(), VizError> {
        write_module_html_viewer(self, pipe_length, path, popped_faces)
    }

    fn write_to_gltf_file(
        &self,
        pipe_length: f32,
        path: impl AsRef<Path>,
        stabilizer: Option<&StabilizerGenerator>,
        popped_faces: &[GltfFaceSelector],
    ) -> Result<(), VizError> {
        write_to_gltf_file(self, pipe_length, path, stabilizer, popped_faces)
    }

    fn write_to_gltf_html_viewer(
        &self,
        pipe_length: f32,
        path: impl AsRef<Path>,
        stabilizer: Option<&StabilizerGenerator>,
        popped_faces: &[GltfFaceSelector],
    ) -> Result<(), VizError> {
        write_to_gltf_html_viewer(self, pipe_length, path, stabilizer, popped_faces)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bloq_graph::{Block, BlockKind, CubeKind, Direction, GalleryItem};

    #[test]
    fn export_geometry_uses_editor_orientation_without_reflecting_faces() {
        let mut graph = BlockGraph::new();
        let position = glam::ivec3(1, 2, 3);
        graph.add_block(Block::new(position, BlockKind::Cube(CubeKind::ZXZ)));
        let source = block_graph_as_gltf_data_with_popped_faces(&graph, 2.0, &[]);
        let exported = build_export_gltf(&graph, 2.0, None, &[]).unwrap();
        let editor_world = |point: glam::Vec3| glam::vec3(point.x, point.z, -point.y);
        for (color, triangles) in source.triangles {
            let expected: Vec<_> = triangles
                .into_iter()
                .map(|triangle| triangle.map(editor_world))
                .collect();
            assert_eq!(exported.triangles[&color], expected);
        }
    }

    #[test]
    fn popped_stabilizer_view_emphasizes_remaining_faces() {
        let graph = GalleryItem::CNOT
            .build()
            .materialize_root_graph()
            .expect("gallery flat projection");
        let stabilizers = graph.stabilizers().expect("CNOT stabilizers");
        let stabilizer = &stabilizers[0];

        let transparent = build_export_gltf(&graph, 2.0, Some(stabilizer), &[])
            .expect("transparent stabilizer view");
        let popped = build_export_gltf(
            &graph,
            2.0,
            Some(stabilizer),
            &[GltfFaceSelector::All(Direction::YPLUS)],
        )
        .expect("popped stabilizer view");

        assert!(transparent.triangles.keys().any(|color| color.a < 255));
        assert!(popped.triangles.keys().all(|color| color.a == 255));
        assert!(popped.triangles.contains_key(&POPPED_X_FACE_COLOR));
        assert!(popped.triangles.contains_key(&POPPED_Z_FACE_COLOR));
    }
}
