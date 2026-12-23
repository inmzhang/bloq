//! glTF geometry and standalone viewer export.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use bloq_utils::{Direction, RGBA};
use glam::{IVec3, Vec3, vec3};

mod export;
mod geometry;
mod html;
mod serialize;

pub use export::{
    BlockGraphVizExt, write_module_gltf_file, write_module_html_viewer, write_to_gltf_file,
    write_to_gltf_html_viewer,
};
pub use geometry::{
    block_as_gltf_data, block_as_gltf_data_with_pipe_length, block_graph_as_gltf_data,
    block_graph_as_gltf_data_with_popped_faces, pipe_as_gltf_data,
    pipe_between_positions_as_gltf_data, stabilizer_as_gltf_data,
};
pub(crate) use geometry::{block_graph_as_gltf_data_with_modules, module_html_geometry};
pub use serialize::{EDITOR_AMBIENT_BRIGHTNESS, EDITOR_DIRECTIONAL_ILLUMINANCE};

/// A positioned text label carried alongside the geometry.
#[derive(Debug, Clone)]
pub struct TextLabel {
    /// World-space position of the label.
    pub position: Vec3,
    /// Label text.
    pub text: String,
    /// Label color.
    pub color: RGBA,
}

/// Intermediate geometry for glTF export: colored triangles, colored line
/// segments, and text labels, accumulated before serialization to a glTF model.
#[derive(Debug, Clone, Default)]
pub struct GltfData {
    /// Filled triangles grouped by color.
    pub triangles: BTreeMap<RGBA, Vec<[Vec3; 3]>>,
    /// Line segments grouped by color.
    pub lines: BTreeMap<RGBA, Vec<[Vec3; 2]>>,
    /// Positioned text labels.
    pub texts: Vec<TextLabel>,
    /// Face colors displayed without diffuse shading, for module ownership.
    pub unlit_colors: BTreeSet<RGBA>,
}

// Each color's triangle ranges retain definition ownership without copying geometry.
pub(crate) type ModuleFaceRanges = BTreeMap<RGBA, Vec<(Option<usize>, Range<usize>)>>;
type ModuleMaterial = (usize, usize, [f32; 4], [f32; 4], &'static str);

/// Selects filled block-graph faces to remove from a glTF export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GltfFaceSelector {
    /// Every face with this outward normal.
    All(Direction),
    /// One face of the block at `position`.
    Block {
        /// Anchor position of the selected block.
        position: IVec3,
        /// Outward normal of the selected face.
        face: Direction,
    },
    /// One face of the pipe between `u` and `v`.
    Pipe {
        /// First pipe endpoint.
        u: IVec3,
        /// Second pipe endpoint.
        v: IVec3,
        /// Outward normal of the selected face.
        face: Direction,
    },
}

impl GltfFaceSelector {
    fn for_block(self, position: IVec3) -> Option<Direction> {
        match self {
            Self::All(face) => Some(face),
            Self::Block { position: p, face } if p == position => Some(face),
            _ => None,
        }
    }

    fn for_pipe(self, u: IVec3, v: IVec3) -> Option<Direction> {
        match self {
            Self::All(face) => Some(face),
            Self::Pipe { u: a, v: b, face } if (a == u && b == v) || (a == v && b == u) => {
                Some(face)
            }
            _ => None,
        }
    }
}

pub(crate) const POPPED_X_FACE_COLOR: RGBA = RGBA::from_hex(0xA61E2D, 255);
pub(crate) const POPPED_Y_FACE_COLOR: RGBA = RGBA::from_hex(0x188038, 255);
pub(crate) const POPPED_Z_FACE_COLOR: RGBA = RGBA::from_hex(0x174EA6, 255);

#[derive(Debug, Clone, Copy)]
enum FaceStyle {
    Fill,
    Outline,
    FillAndOutline,
}

impl FaceStyle {
    fn has_fill(self) -> bool {
        matches!(self, FaceStyle::Fill | FaceStyle::FillAndOutline)
    }

    fn has_outline(self) -> bool {
        matches!(self, FaceStyle::Outline | FaceStyle::FillAndOutline)
    }
}

impl GltfData {
    fn color_module_faces(&mut self, color: RGBA) {
        let triangles: Vec<_> = std::mem::take(&mut self.triangles)
            .into_values()
            .flatten()
            .collect();
        if !triangles.is_empty() {
            self.triangles.insert(color, triangles);
            self.unlit_colors.insert(color);
        }
    }

    /// Returns a copy with every triangle color's alpha multiplied by `scale`
    /// (clamped to opaque). Lines and labels are unchanged.
    pub fn scale_face_opacity(&self, scale: f32) -> GltfData {
        let apply_scale = |color: RGBA| RGBA {
            r: color.r,
            g: color.g,
            b: color.b,
            a: ((color.a as f32) * scale) as u8,
        };

        // Scaling can collapse two distinct colors onto the same RGBA (e.g. when
        // alpha saturates), so merge into the same key instead of letting the
        // later entry overwrite the earlier one's triangles.
        let mut triangles: BTreeMap<RGBA, Vec<[Vec3; 3]>> = BTreeMap::new();
        for (color, tris) in &self.triangles {
            triangles
                .entry(apply_scale(*color))
                .or_default()
                .extend(tris.iter().copied());
        }

        GltfData {
            triangles,
            lines: self.lines.clone(),
            texts: self.texts.clone(),
            unlit_colors: self.unlit_colors.iter().copied().map(apply_scale).collect(),
        }
    }

    /// Removes filled faces whose outward normal matches one of `directions`.
    ///
    /// Line geometry is retained so the opened graph keeps its silhouette.
    pub fn pop_faces_at_directions(mut self, directions: &[Direction]) -> GltfData {
        if directions.is_empty() {
            return self;
        }

        self.triangles.retain(|_, triangles| {
            triangles.retain(|[a, b, c]| {
                let normal = (*b - *a).cross(*c - *a).normalize_or_zero();
                !directions
                    .iter()
                    .any(|direction| normal.dot(direction.to_vec3()) > 0.999)
            });
            !triangles.is_empty()
        });
        self
    }

    /// Merges another data set into this one, combining geometry of matching colors.
    pub fn extend(&mut self, other: GltfData) {
        self.unlit_colors.extend(other.unlit_colors);
        for (color, triangles) in other.triangles {
            self.add_triangles(color, triangles);
        }
        for (color, lines) in other.lines {
            self.add_line(color, lines);
        }
        self.texts.extend(other.texts);
    }

    fn add_triangles(&mut self, color: RGBA, triangles: impl IntoIterator<Item = [Vec3; 3]>) {
        self.triangles.entry(color).or_default().extend(triangles);
    }

    fn add_line(&mut self, color: RGBA, lines: impl IntoIterator<Item = [Vec3; 2]>) {
        self.lines.entry(color).or_default().extend(lines);
    }

    fn add_face(&mut self, center: Vec3, side1: Vec3, side2: Vec3, rgba: RGBA, style: FaceStyle) {
        let origin = center - (side1 + side2) * 0.5;
        if style.has_fill() {
            self.add_triangles(
                rgba,
                [
                    [origin, origin + side1, origin + side2],
                    [origin + side1 + side2, origin + side2, origin + side1],
                ],
            );
        }
        if style.has_outline() {
            self.add_line(
                RGBA::LINE_BLACK,
                [
                    [origin, origin + side1],
                    [origin + side1 + side2, origin + side1],
                    [origin, origin + side2],
                    [origin + side1 + side2, origin + side2],
                ],
            );
        }
    }

    fn add_cube(&mut self, center: Vec3, sides: Vec3, rgba: RGBA, style: FaceStyle) {
        let x = vec3(sides.x, 0.0, 0.0);
        let y = vec3(0.0, sides.y, 0.0);
        let z = vec3(0.0, 0.0, sides.z);
        // Preserve the exported face order and reverse winding on the negative side.
        for (axis, u, v) in [(2, x, y), (1, z, x), (0, y, z)] {
            let mut face = center;
            face[axis] = center[axis] - 0.5 * sides[axis];
            self.add_face(face, v, u, rgba, style);
            face[axis] = center[axis] + 0.5 * sides[axis];
            self.add_face(face, u, v, rgba, style);
        }
    }

    fn add_prism_face(&mut self, [a, b, c, d]: [Vec3; 4], rgba: RGBA, style: FaceStyle) {
        if style.has_fill() {
            self.add_triangles(rgba, [[a, b, c], [c, d, a]]);
        }
        if style.has_outline() {
            self.add_line(RGBA::LINE_BLACK, [[a, b], [b, c], [c, d], [d, a]]);
        }
    }

    /// Swaps the `y` and `z` axes of all geometry, converting from the graph's
    /// time-up (`z`) convention to the exporter's y-up convention.
    ///
    /// Triangle winding is flipped to keep front faces oriented after the swap.
    pub fn swap_yz(self) -> GltfData {
        let mut transformed = self.map_points(|v| vec3(v.x, v.z, v.y));
        for triangle in transformed.triangles.values_mut().flatten() {
            triangle.swap(1, 2);
        }
        transformed
    }

    /// Applies `f` to every vertex, line endpoint, and text-label position.
    ///
    /// Triangle winding is preserved as-is; this does not re-orient normals, so
    /// only use it for orientation-preserving transforms such as translations,
    /// rotations, and positive scales.
    pub fn map_points(mut self, f: impl Fn(Vec3) -> Vec3) -> GltfData {
        let vertices = self.triangles.values_mut().flatten().flatten();
        let endpoints = self.lines.values_mut().flatten().flatten();
        let labels = self.texts.iter_mut().map(|label| &mut label.position);
        for point in vertices.chain(endpoints).chain(labels) {
            *point = f(*point);
        }
        self
    }
}
