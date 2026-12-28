//! Mesh generation for blocks, pipes and assembled module views.

use bloq_utils::Direction::{XMINUS, XPLUS, YMINUS, YPLUS, ZMINUS, ZPLUS};
use bloq_utils::{Basis, Direction, RGBA, UDirection};
use glam::{IVec3, Vec3, vec3};

use super::{FaceStyle, GltfData, GltfFaceSelector, ModuleFaceRanges};
use bloq_graph::{Block, BlockGraph, BlockKind, PatchRotationKind, Pipe, WalkingKind};

mod gradual;
mod surfaces;
#[cfg(test)]
mod tests;

pub use surfaces::stabilizer_as_gltf_data;

const HADAMARD_STRIP_WIDTH: f32 = 0.2;

fn next_axis(u: UDirection) -> UDirection {
    match u {
        UDirection::X => UDirection::Y,
        UDirection::Y => UDirection::Z,
        UDirection::Z => UDirection::X,
    }
}

fn get_basis(dir: UDirection, kind: bloq_graph::CubeKind) -> Basis {
    match dir {
        UDirection::X => kind.x(),
        UDirection::Y => kind.y(),
        UDirection::Z => kind.z(),
    }
}

/// Counterclockwise rings as seen from +Z. A walk offsets the top ring.
struct Prism {
    bottom: [Vec3; 4],
    top: [Vec3; 4],
}

impl Prism {
    fn bounds(min: Vec3, max: Vec3) -> Self {
        let ring = |z| {
            [
                vec3(min.x, min.y, z),
                vec3(max.x, min.y, z),
                vec3(max.x, max.y, z),
                vec3(min.x, max.y, z),
            ]
        };
        Self {
            bottom: ring(min.z),
            top: ring(max.z),
        }
    }

    /// Keep outward winding and the same diagonal for each exported face.
    fn face(&self, dir: Direction) -> [Vec3; 4] {
        let [b00, b10, b11, b01] = self.bottom;
        let [t00, t10, t11, t01] = self.top;
        match dir {
            XMINUS => [b00, t00, t01, b01],
            XPLUS => [b10, b11, t11, t10],
            YMINUS => [b00, b10, t10, t00],
            YPLUS => [b01, t01, t11, b11],
            ZMINUS => [b00, b01, b11, b10],
            ZPLUS => self.top,
        }
    }
}

impl GltfData {
    fn add_double_color_cube(&mut self, center: Vec3, sides: Vec3, rgba1: RGBA, rgba2: RGBA) {
        self.add_cube(center, sides, RGBA::LINE_BLACK, FaceStyle::Outline);
        let prism = Prism::bounds(center - 0.5 * sides, center + 0.5 * sides);
        let faces = [XMINUS, YMINUS, ZPLUS, XPLUS, YPLUS, ZMINUS].map(|dir| prism.face(dir));
        self.add_triangles(rgba1, faces.map(|[a, b, c, _]| [a, b, c]));
        self.add_triangles(rgba2, faces.map(|[a, _, c, d]| [c, d, a]));
    }
}

fn walking_as_gltf_data(kind: WalkingKind, pipe_length: f32) -> GltfData {
    let mut data = GltfData::default();
    let stride = pipe_length + 1.0;
    let movement = kind.movement_3d().as_vec3() * stride;
    let bottom_center = Vec3::NEG_Z * 0.5;
    let top_center = movement + Vec3::Z * 0.5;
    let x = Vec3::X * 0.5;
    let y = Vec3::Y * 0.5;

    let ring = |c: Vec3| [c - x - y, c + x - y, c + x + y, c - x + y];
    let prism = Prism {
        bottom: ring(bottom_center),
        top: ring(top_center),
    };
    let boundary = kind.boundary().into();
    for dir in [ZMINUS, ZPLUS, XPLUS, XMINUS, YPLUS, YMINUS] {
        let color = get_basis(dir.as_udirection(), boundary).into();
        data.add_prism_face(prism.face(dir), color, FaceStyle::FillAndOutline);
    }
    data
}

fn patch_rotation_as_gltf_data(kind: PatchRotationKind, pipe_length: f32) -> GltfData {
    if kind.gradual_rotation().is_some() {
        return gradual::Geometry::new(kind, pipe_length + 1.0).mesh();
    }
    if kind.is_planar() {
        // Tilt the canonical +Y rotation so its thin axis is time. The sign
        // on the new z axis preserves face winding in all four quadrants.
        let m = kind.movement().as_vec2();
        let upright = PatchRotationKind::new(kind.basis(), glam::IVec2::Y)
            .expect("a cardinal unit step is a valid rotation");
        return patch_rotation_as_gltf_data(upright, pipe_length)
            .map_points(|p| vec3(m.x * p.y, m.y * p.z, m.x * m.y * p.x));
    }
    let mut data = GltfData::default();
    let stride = pipe_length + 1.0;
    let movement = kind.movement_3d();
    let colors = PatchRotationColors::new(kind);

    let (min, max) = patch_rotation_bounds(movement, stride);

    add_patch_rotation_boundary_faces(&mut data, kind, stride, colors);

    let prism = Prism::bounds(min, max);
    data.add_prism_face(
        prism.face(ZMINUS),
        colors.start_time,
        FaceStyle::FillAndOutline,
    );
    data.add_prism_face(
        prism.face(ZPLUS),
        colors.end_time,
        FaceStyle::FillAndOutline,
    );
    data
}

#[derive(Debug, Clone, Copy)]
struct PatchRotationColors {
    before: RGBA,
    after: RGBA,
    start_time: RGBA,
    end_time: RGBA,
    mixed_side: PatchRotationMixedSide,
}

impl PatchRotationColors {
    fn new(kind: PatchRotationKind) -> Self {
        let before = RGBA::from(kind.x_axis_boundary_basis());
        let after = RGBA::from(kind.x_axis_boundary_basis().flip());
        let mixed_side = PatchRotationMixedSide::for_kind(kind);
        Self {
            before,
            after,
            start_time: after,
            end_time: before,
            mixed_side,
        }
    }
}

fn add_patch_rotation_boundary_faces(
    data: &mut GltfData,
    kind: PatchRotationKind,
    stride: f32,
    colors: PatchRotationColors,
) {
    let lo = -0.5;
    let hi = stride + 0.5;
    let mid = f32::midpoint(lo, hi);
    let bounds = Prism::bounds(vec3(-0.5, lo, lo), vec3(0.5, hi, hi));
    add_patch_rotation_local_face(data, kind, bounds.face(YMINUS), colors.after);
    add_patch_rotation_local_face(data, kind, bounds.face(YPLUS), colors.before);
    for (side, u) in [
        (PatchRotationMixedSide::Left, -0.5),
        (PatchRotationMixedSide::Right, 0.5),
    ] {
        // The mixed side splits along local Y, the opposite side along time.
        let mut panel = |v0, v1, z0, z1, color| {
            let corners = [
                vec3(u, v0, z0),
                vec3(u, v1, z0),
                vec3(u, v1, z1),
                vec3(u, v0, z1),
            ];
            add_patch_rotation_local_face(data, kind, corners, color);
        };
        if side == colors.mixed_side {
            panel(lo, mid, lo, hi, colors.before);
            panel(mid, hi, lo, hi, colors.after);
        } else {
            panel(lo, hi, lo, mid, colors.before);
            panel(lo, hi, mid, hi, colors.after);
        }
    }
}

fn add_patch_rotation_local_face(
    data: &mut GltfData,
    kind: PatchRotationKind,
    mut corners: [Vec3; 4],
    color: RGBA,
) {
    // The left face and the +X coordinate reflection each reverse orientation.
    if corners.iter().all(|corner| corner.x < 0.0) ^ (kind.movement().x == 1) {
        corners.reverse();
    }
    data.add_prism_face(
        corners.map(|corner| patch_rotation_local_to_global(kind, corner)),
        color,
        FaceStyle::FillAndOutline,
    );
}

fn patch_rotation_local_to_global(kind: PatchRotationKind, point: Vec3) -> Vec3 {
    match kind.movement().to_array() {
        [0, 1] => point,
        [0, -1] => vec3(-point.x, -point.y, point.z),
        [1, 0] => vec3(point.y, point.x, point.z),
        [-1, 0] => vec3(-point.y, point.x, point.z),
        _ => unreachable!("upright rotations use a cardinal step"),
    }
}

fn patch_rotation_local_vector_to_global(kind: PatchRotationKind, vector: Vec3) -> Vec3 {
    patch_rotation_local_to_global(kind, vector) - patch_rotation_local_to_global(kind, Vec3::ZERO)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PatchRotationMixedSide {
    Left,
    Right,
}

impl PatchRotationMixedSide {
    fn for_kind(kind: PatchRotationKind) -> Self {
        match (
            kind.x_axis_boundary_basis(),
            kind.movement() == glam::IVec2::NEG_X,
        ) {
            (Basis::X, true) | (Basis::Z, false) => Self::Right,
            (Basis::X, false) | (Basis::Z, true) => Self::Left,
        }
    }
}

fn patch_rotation_bounds(movement: IVec3, stride: f32) -> (Vec3, Vec3) {
    let min = vec3(
        (0.min(movement.x) as f32) * stride - 0.5,
        (0.min(movement.y) as f32) * stride - 0.5,
        -0.5,
    );
    let max = vec3(
        (0.max(movement.x) as f32) * stride + 0.5,
        (0.max(movement.y) as f32) * stride + 0.5,
        stride + 0.5,
    );
    (min, max)
}

fn has_pipe_toward(graph: &BlockGraph, position: IVec3, offset: IVec3) -> bool {
    bloq_graph::checked_add_position(position, offset)
        .is_ok_and(|neighbor| graph.has_pipe_between(position, neighbor))
}

/// Builds the geometry for a single block, with unit pipe length.
pub fn block_as_gltf_data(block: &Block, g: &BlockGraph) -> GltfData {
    block_as_gltf_data_with_pipe_length(block, g, 1.0)
}

/// Builds the geometry for a single block, using `pipe_length` to size the gaps
/// between blocks that pipes span.
///
/// The graph `g` is consulted for neighbor context (e.g. boundary orientation).
///
/// # Panics
///
/// Panics if an internally constructed Port block lacks its display color.
pub fn block_as_gltf_data_with_pipe_length(
    block: &Block,
    g: &BlockGraph,
    pipe_length: f32,
) -> GltfData {
    let mut data = GltfData::default();
    let p = block.pos();
    let center = Vec3::ZERO;

    match block.kind() {
        BlockKind::Port => {
            data.add_cube(
                center,
                Vec3::ONE,
                block
                    .port_color()
                    .expect("Port blocks have a display color"),
                FaceStyle::FillAndOutline,
            );
            let connected_faces = Direction::iter()
                .filter(|direction| has_pipe_toward(g, p, direction.to_ivec3()))
                .collect::<Vec<_>>();
            data = data.pop_faces_at_directions(&connected_faces);
        }
        BlockKind::Cube(kind) => {
            let height_cells = block.height_cells();
            if height_cells == 1 {
                for dir in Direction::iter() {
                    if !has_pipe_toward(g, p, dir.to_ivec3()) {
                        let d_vec = dir.to_vec3();
                        let basis = get_basis(dir.as_udirection(), kind);
                        let color = basis.into();

                        let u = next_axis(dir.as_udirection());
                        let (a, b) = (u.to_vec3(), next_axis(u).to_vec3());
                        let (s1, s2) = match dir {
                            XPLUS | YPLUS | ZPLUS => (a, b),
                            XMINUS | YMINUS | ZMINUS => (b, a),
                        };
                        data.add_face(
                            center + d_vec * 0.5,
                            s1,
                            s2,
                            color,
                            FaceStyle::FillAndOutline,
                        );
                    }
                }
                data.add_cube(center, Vec3::ONE, RGBA::LINE_BLACK, FaceStyle::Outline);
            } else {
                add_tall_cube_faces(&mut data, g, p, kind, height_cells, pipe_length);
            }
        }
        BlockKind::Walking(kind) => {
            data.extend(walking_as_gltf_data(kind, pipe_length));
        }
        BlockKind::PatchRotation(kind) => {
            data.extend(patch_rotation_as_gltf_data(kind, pipe_length));
        }
        BlockKind::T => data.add_cube(center, Vec3::ONE, RGBA::T_PURPLE, FaceStyle::FillAndOutline),
        BlockKind::Y => {
            let center = if has_pipe_toward(g, p, IVec3::Z) {
                center + Vec3::Z * 0.25
            } else if has_pipe_toward(g, p, IVec3::NEG_Z) {
                center + Vec3::NEG_Z * 0.25
            } else {
                center
            };
            data.add_cube(
                center,
                vec3(1.0, 1.0, 0.5),
                RGBA::Y_GREEN,
                FaceStyle::FillAndOutline,
            );
        }
        BlockKind::Measurement(basis) => data.add_cube(
            center + Vec3::NEG_Z * 0.25,
            vec3(1.0, 1.0, 0.5),
            basis.into(),
            FaceStyle::FillAndOutline,
        ),
        BlockKind::Selective(kind) => {
            let rgba1 = kind.pauli_if_true().into();
            let rgba2 = kind.pauli_if_false().into();
            data.add_double_color_cube(
                center + Vec3::NEG_Z * 0.25,
                vec3(1.0, 1.0, 0.5),
                rgba1,
                rgba2,
            );
        }
    }
    data
}

fn add_tall_cube_faces(
    data: &mut GltfData,
    graph: &BlockGraph,
    pos: IVec3,
    kind: bloq_graph::CubeKind,
    height_cells: u32,
    pipe_length: f32,
) {
    let stride = pipe_length + 1.0;
    let min = vec3(-0.5, -0.5, -0.5);
    let max = vec3(0.5, 0.5, (height_cells - 1) as f32 * stride + 0.5);
    let top = bloq_graph::checked_add_position(pos, IVec3::new(0, 0, height_cells as i32 - 1)).ok();
    let prism = Prism::bounds(min, max);
    for dir in [XMINUS, XPLUS, YMINUS, YPLUS, ZMINUS, ZPLUS] {
        let endpoint = if dir == ZPLUS { top } else { Some(pos) };
        if endpoint.is_none_or(|p| !has_pipe_toward(graph, p, dir.to_ivec3())) {
            let color = get_basis(dir.as_udirection(), kind).into();
            data.add_prism_face(prism.face(dir), color, FaceStyle::FillAndOutline);
        }
    }
}

/// Builds the geometry for a pipe between two blocks.
pub fn pipe_as_gltf_data(
    u: &Block,
    v: &Block,
    pipe: &Pipe,
    g: &BlockGraph,
    pipe_length: f32,
) -> GltfData {
    let (src, dst) = pipe.try_endpoints().unwrap_or((u.pos(), v.pos()));
    pipe_between_positions_as_gltf_data(src, dst, pipe, g, pipe_length)
}

/// Builds the geometry for a pipe between two lattice positions.
pub fn pipe_between_positions_as_gltf_data(
    u_pos: IVec3,
    v_pos: IVec3,
    pipe: &Pipe,
    g: &BlockGraph,
    pipe_length: f32,
) -> GltfData {
    let mut data = GltfData::default();
    let diff = v_pos.as_vec3() - u_pos.as_vec3();
    let pipe_height = scaled_spatial_pipe_height(u_pos, v_pos, pipe, g, pipe_length).unwrap_or(1.0);
    let center = Vec3::Z * ((pipe_height - 1.0) * 0.5);

    let h2 = HADAMARD_STRIP_WIDTH * pipe_length * 0.25;
    let p2 = pipe_length * 0.5;
    let face_center_delta = f32::midpoint(p2, h2);

    let main_axis = if diff.x != 0.0 {
        Vec3::X
    } else if diff.y != 0.0 {
        Vec3::Y
    } else {
        Vec3::Z
    };

    let inferred_bases = g.infer_pipe_basis(pipe);
    let pipe_dir_u = pipe.dir().as_udirection();

    let size = Vec3::ONE + main_axis.abs() * (pipe_length - 1.0) + Vec3::Z * (pipe_height - 1.0);
    data.add_cube(center, size, RGBA::LINE_BLACK, FaceStyle::Outline);

    for dir in UDirection::iter() {
        if dir == pipe_dir_u {
            continue;
        }

        // No basis is inferable for this face when the pipe attaches to a block
        // that defines no boundary color (Port/T/…). Render it as undefined gray
        // instead of silently masquerading as an X boundary.
        let (color_start, color_end, strip_color) = match inferred_bases[dir.index()] {
            Some(basis) => {
                let basis_end = if pipe.is_hadamard() {
                    basis.flip()
                } else {
                    basis
                };
                let strip = if pipe.is_hadamard() {
                    RGBA::H_YELLOW
                } else {
                    basis.into()
                };
                (basis.into(), basis_end.into(), strip)
            }
            None => (RGBA::PORT_GRAY, RGBA::PORT_GRAY, RGBA::PORT_GRAY),
        };

        let normal = dir.to_vec3();
        let normal_len = if normal.abs().dot(Vec3::Z) > 0.0 {
            pipe_height
        } else {
            1.0
        };
        let width_dir = main_axis.cross(normal);
        let width_len = if width_dir.abs().dot(Vec3::Z) > 0.0 {
            pipe_height
        } else {
            1.0
        };
        let width_dir = width_dir * width_len;

        for polarity in [1.0, -1.0] {
            let d = normal * polarity;
            let normal_offset = d * (normal_len * 0.5);

            let reverse = main_axis.cross(width_dir).dot(d) < 0.0;
            let sides = |length| {
                if reverse {
                    (width_dir, length)
                } else {
                    (length, width_dir)
                }
            };
            let (s1, s2) = sides(main_axis * (p2 - h2));
            let (s1_strip, s2_strip) = sides(main_axis * h2 * 2.0);

            data.add_face(
                center - diff * face_center_delta + normal_offset,
                s1,
                s2,
                color_start,
                FaceStyle::Fill,
            );
            data.add_face(
                center + diff * face_center_delta + normal_offset,
                s1,
                s2,
                color_end,
                FaceStyle::Fill,
            );
            data.add_face(
                center + normal_offset,
                s1_strip,
                s2_strip,
                strip_color,
                FaceStyle::Fill,
            );
        }
    }
    data
}

fn scaled_spatial_pipe_height(
    u_pos: IVec3,
    v_pos: IVec3,
    pipe: &Pipe,
    g: &BlockGraph,
    pipe_length: f32,
) -> Option<f32> {
    if !pipe.dir().is_spatial() {
        return None;
    }
    let u = g.get_endpoint_block(u_pos)?;
    let v = g.get_endpoint_block(v_pos)?;
    if !u.kind().is_cube() || !v.kind().is_cube() || u.height_cells() != v.height_cells() {
        return None;
    }
    (u.height_cells() > 1).then_some((u.height_cells() - 1) as f32 * (pipe_length + 1.0) + 1.0)
}

/// Builds the geometry for an entire block graph, laying blocks out on a grid
/// with `pipe_length`-sized gaps between adjacent cells.
pub fn block_graph_as_gltf_data(g: &BlockGraph, pipe_length: f32) -> GltfData {
    block_graph_as_gltf_data_with_popped_faces(g, pipe_length, &[])
}

/// Builds an entire block graph while removing the selected filled faces.
pub fn block_graph_as_gltf_data_with_popped_faces(
    g: &BlockGraph,
    pipe_length: f32,
    popped_faces: &[GltfFaceSelector],
) -> GltfData {
    block_graph_as_gltf_data_with_modules(g, pipe_length, popped_faces, None)
}

pub(crate) fn block_graph_as_gltf_data_with_modules(
    g: &BlockGraph,
    pipe_length: f32,
    popped_faces: &[GltfFaceSelector],
    modules: Option<&crate::ModuleView>,
) -> GltfData {
    build_module_geometry(g, pipe_length, popped_faces, modules, true).0
}

pub(crate) fn module_html_geometry(
    g: &BlockGraph,
    pipe_length: f32,
    popped_faces: &[GltfFaceSelector],
    modules: Option<&crate::ModuleView>,
) -> (GltfData, ModuleFaceRanges) {
    build_module_geometry(g, pipe_length, popped_faces, modules, false)
}

fn build_module_geometry(
    g: &BlockGraph,
    pipe_length: f32,
    popped_faces: &[GltfFaceSelector],
    modules: Option<&crate::ModuleView>,
    highlight: bool,
) -> (GltfData, ModuleFaceRanges) {
    let mut data = GltfData::default();
    let mut ranges = ModuleFaceRanges::new();
    let mut append = |mut object: GltfData, owner: Option<usize>, center: Vec3| {
        if highlight {
            if let Some(owner) = owner {
                object.color_module_faces(crate::module_color(owner));
            }
        } else {
            for (color, triangles) in &object.triangles {
                let start = data.triangles.get(color).map_or(0, Vec::len);
                let end = start + triangles.len();
                let spans = ranges.entry(*color).or_default();
                if let Some((last_owner, last_range)) = spans.last_mut()
                    && *last_owner == owner
                {
                    last_range.end = end;
                } else {
                    spans.push((owner, start..end));
                }
            }
        }
        data.extend(object.map_points(|v| v + center));
    };
    let stride = pipe_length + 1.0;

    for block in g.blocks() {
        let p = block.pos();
        let center = p.as_vec3() * stride;
        let directions = popped_faces
            .iter()
            .filter_map(|selector| selector.for_block(p))
            .collect::<Vec<_>>();
        let block_data = block_as_gltf_data_with_pipe_length(block, g, pipe_length)
            .pop_faces_at_directions(&directions);
        append(
            block_data,
            modules.and_then(|view| view.module_for_block(p)),
            center,
        );
    }

    for (u_pos, v_pos, _, _, pipe) in g.pipe_endpoints_with_blocks() {
        let diff = (v_pos - u_pos).as_vec3();
        let center = u_pos.as_vec3() * stride + diff * stride * 0.5;
        let directions = popped_faces
            .iter()
            .filter_map(|selector| selector.for_pipe(u_pos, v_pos))
            .collect::<Vec<_>>();
        let pipe_data = pipe_between_positions_as_gltf_data(u_pos, v_pos, pipe, g, pipe_length)
            .pop_faces_at_directions(&directions);
        append(
            pipe_data,
            modules.and_then(|view| view.module_for_pipe(g, u_pos, v_pos)),
            center,
        );
    }
    (data, ranges)
}
