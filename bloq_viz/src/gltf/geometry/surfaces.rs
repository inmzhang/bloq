//! Correlation surfaces overlaid on the block geometry.

use std::collections::HashMap;

use bloq_utils::{Direction, Pauli, RGBA, UDirection};
use glam::{IVec3, Vec3, vec3};

use super::{
    PatchRotationMixedSide, patch_rotation_local_to_global, patch_rotation_local_vector_to_global,
    scaled_spatial_pipe_height,
};
use crate::gltf::{FaceStyle, GltfData, TextLabel};
use bloq_graph::{
    Block, BlockGraph, BlockGraphError, BlockKind, PatchRotationKind, Pipe, Stabilizer,
    StabilizerGenerator, StabilizerRowKind, WalkingKind, ZXGraph,
};

/// Builds the geometry visualizing a stabilizer's support overlaid on the graph.
///
/// # Errors
///
/// Returns a [`crate::VizError`] if the stabilizer cannot be resolved against
/// the graph's derived faces.
pub fn stabilizer_as_gltf_data(
    generator: &StabilizerGenerator,
    g: &BlockGraph,
    pipe_length: f32,
) -> Result<GltfData, crate::VizError> {
    let measurement_label = if let StabilizerRowKind::Measurement { name } = &generator.kind {
        ZXGraph::try_from(g)
            .map_err(BlockGraphError::from)?
            .measurement_outcome_position(name)
            .map(|position| (position, name.clone()))
    } else {
        None
    };
    let stabilizer = &generator.stabilizer;
    let g = g.fix_shadowed_faces();
    let mut data = GltfData::default();
    let stride = pipe_length + 1.0;

    let neighbors =
        generate_interior_edge_surfaces(stabilizer, &g, pipe_length, stride, &mut data)?;
    generate_interior_node_surfaces(stabilizer, &g, stride, &neighbors, &mut data)?;

    if let Some((pos, text)) = measurement_label {
        data.texts.push(TextLabel {
            position: (pos + 0.25 * Vec3::Z) * stride,
            text,
            color: RGBA::H_YELLOW,
        });
    }
    Ok(data)
}

fn get_surface_normal(g: &BlockGraph, pipe: &Pipe, p: Pauli) -> Vec3 {
    let inferred = g.infer_pipe_basis(pipe);
    let pipe_dir = pipe.dir().as_udirection();

    UDirection::iter()
        .filter(|&d| d != pipe_dir)
        .find_map(|dir| {
            inferred[dir.index()].and_then(|basis| {
                if Pauli::from(basis) == p.flip() {
                    Some(dir.to_vec3())
                } else {
                    None
                }
            })
        })
        .unwrap_or_else(|| pipe_dir.to_vec3())
}

type StabilizerNeighbors = HashMap<IVec3, Vec<(Direction, Pauli)>>;

fn generate_interior_edge_surfaces(
    stabilizer: &Stabilizer,
    g: &BlockGraph,
    pipe_length: f32,
    stride: f32,
    data: &mut GltfData,
) -> Result<StabilizerNeighbors, BlockGraphError> {
    let mut neighbors = StabilizerNeighbors::with_capacity(stabilizer.interior_nodes.len());
    for (&(a, b), &p) in &stabilizer.interior_edges {
        // Stabilizers name anchors and store the Pauli in a's frame. Render
        // the physical endpoints in the pipe's authored frame.
        let pipe = g
            .get_pipe_between_blocks(a, b)
            .ok_or(BlockGraphError::PipeNotFound(a, b))?;
        let (u, v) = pipe.endpoints();
        let other = if pipe.is_hadamard() { p.flip() } else { p };
        let forward = g
            .get_endpoint_block(u)
            .is_some_and(|block| block.pos() == a);
        let dir = if forward {
            pipe.dir()
        } else {
            pipe.dir().negate()
        };
        neighbors.entry(a).or_default().push((dir, p));
        neighbors.entry(b).or_default().push((dir.negate(), other));
        let p = if forward { p } else { other };
        let dir_vec = (v - u).as_vec3();
        let center = (u.as_vec3() + v.as_vec3()) * 0.5 * stride;

        let segment_len = if pipe.is_hadamard() {
            pipe_length * 0.5
        } else {
            pipe_length
        };
        let pipe_height = scaled_spatial_pipe_height(u, v, pipe, g, pipe_length).unwrap_or(1.0);
        let scaled_pipe_center_offset = Vec3::Z * ((pipe_height - 1.0) * 0.5);

        for pauli in p.iter_xz() {
            let normal = get_surface_normal(g, pipe, pauli);
            let offset = if pipe.is_hadamard() {
                -0.5 * segment_len * dir_vec
            } else {
                Vec3::ZERO
            };
            let seg_center = center + offset + scaled_pipe_center_offset;
            let width_vec = scale_z_dimension(dir_vec.cross(normal), pipe_height);

            data.add_face(
                seg_center,
                dir_vec * segment_len,
                width_vec,
                correlation_surface_color(pauli),
                FaceStyle::Fill,
            );

            if pipe.is_hadamard() {
                let p_flipped = pauli.flip();
                let color_flipped = correlation_surface_color(p_flipped);
                let seg_center = center - offset + scaled_pipe_center_offset;
                data.add_face(
                    seg_center,
                    dir_vec * segment_len,
                    width_vec,
                    color_flipped,
                    FaceStyle::Fill,
                );
            }
        }
    }
    Ok(neighbors)
}

fn add_walking_node_surface(
    block_pos: IVec3,
    kind: WalkingKind,
    p: Pauli,
    stride: f32,
    data: &mut GltfData,
) {
    let start = walking_attachment_point(block_pos, kind, block_pos, stride);
    let end = walking_attachment_point(block_pos, kind, kind.end_position(block_pos), stride);
    add_walking_surface_between(kind, p, start, end, data);
}

fn add_walking_surface_between(
    kind: WalkingKind,
    p: Pauli,
    start: Vec3,
    end: Vec3,
    data: &mut GltfData,
) {
    let center = (start + end) * 0.5;
    let side = end - start;

    for pauli in p.iter_xz() {
        let Some(width_vec) = walking_surface_width(kind, pauli) else {
            continue;
        };
        data.add_face(
            center,
            side,
            width_vec,
            correlation_surface_color(pauli),
            FaceStyle::Fill,
        );
    }
}

fn walking_attachment_point(
    block_pos: IVec3,
    kind: WalkingKind,
    endpoint: IVec3,
    stride: f32,
) -> Vec3 {
    if endpoint == block_pos {
        endpoint.as_vec3() * stride + Vec3::NEG_Z * 0.5
    } else if endpoint == kind.end_position(block_pos) {
        endpoint.as_vec3() * stride + Vec3::Z * 0.5
    } else {
        endpoint.as_vec3() * stride
    }
}

fn walking_surface_width(kind: WalkingKind, pauli: Pauli) -> Option<Vec3> {
    let boundary = kind.boundary();
    [(boundary.x(), Vec3::X), (boundary.y(), Vec3::Y)]
        .into_iter()
        .find_map(|(basis, axis)| (Pauli::from(basis) == pauli).then_some(axis))
}

#[derive(Debug, Clone, Copy)]
struct PatchRotationStabilizerQuad {
    center: Vec3,
    side1: Vec3,
    side2: Vec3,
}

pub(super) fn add_patch_rotation_node_surface(
    block_pos: IVec3,
    kind: PatchRotationKind,
    pauli: Pauli,
    stride: f32,
    data: &mut GltfData,
) {
    if kind.gradual_rotation().is_some() {
        super::gradual::Geometry::new(kind, stride).add_surface(
            block_pos.as_vec3() * stride,
            pauli,
            data,
        );
        return;
    }
    let Some(shape) = patch_rotation_stabilizer_shape(kind, pauli) else {
        return;
    };
    let color = correlation_surface_color(pauli);
    let translation = block_pos.as_vec3() * stride;

    for quad in
        patch_rotation_stabilizer_quads(shape, stride, PatchRotationMixedSide::for_kind(kind))
    {
        let center = patch_rotation_local_to_global(kind, quad.center) + translation;
        let side1 = patch_rotation_local_vector_to_global(kind, quad.side1);
        let side2 = patch_rotation_local_vector_to_global(kind, quad.side2);
        data.add_face(center, side1, side2, color, FaceStyle::Fill);
    }
}

/// The first check round deforms the preparation string into the readout
/// string. As on spatial pipes, the horizontal sheet marks the check parity.
fn add_planar_rotation_node_surface(
    graph: &BlockGraph,
    pos: IVec3,
    kind: PatchRotationKind,
    support: Pauli,
    stride: f32,
    data: &mut GltfData,
) {
    let Ok(end) = kind.try_end_position(pos) else {
        return;
    };
    let arm = |corner| {
        graph
            .pipes_at(pos)
            .filter_map(|pipe| pipe.direction_from(corner))
            .find(|&dir| kind.planar_exposes_face(pos, corner, dir))
    };
    let (Some(start_arm), Some(end_arm)) = (arm(pos), arm(end)) else {
        return;
    };
    let mut face = |origin: Vec3, u: Vec3, v: Vec3, p| {
        data.add_prism_face(
            [origin, origin + u, origin + u + v, origin + v],
            correlation_surface_color(p),
            FaceStyle::Fill,
        );
    };
    let start = pos.as_vec3() * stride;
    let step = kind.movement_3d().as_vec3();
    // Both check quadrants cover the rectangle between patch centers.
    // Draw it once so a Y product has no overlapping coplanar faces.
    let span = step * stride;
    face(start, span * Vec3::X, span * Vec3::Y, support);
    for pauli in support.iter_xz() {
        let (center, arm, inward) = if pauli == Pauli::from(kind.basis()) {
            (start, start_arm, step)
        } else {
            (end.as_vec3() * stride, end_arm, -step)
        };
        let x = inward * Vec3::X;
        let y = inward * Vec3::Y;
        let reach = stride + 0.5;
        // Extend the quadrant to both far walls, including the opposite pipe.
        face(center + x * stride, x * 0.5, y * reach, pauli);
        face(center + y * stride, x * stride, y * 0.5, pauli);

        // The strings share the path from the aperture to the patch center.
        // From there, readout follows the stripe perpendicular to the split axis.
        let (prep, readout) = if kind.planar_readout_axis() == Some(UDirection::X) {
            (x, y)
        } else {
            (y, x)
        };
        let half = Vec3::Z * 0.5;
        face(center + half, arm.to_vec3() * 0.5, Vec3::NEG_Z, pauli);
        face(center - half, prep * reach, half, pauli);
        face(center, readout * reach, half, pauli);
    }
}

fn patch_rotation_stabilizer_shape(kind: PatchRotationKind, pauli: Pauli) -> Option<Pauli> {
    let basis = Pauli::from(kind.x_axis_boundary_basis());
    if pauli == basis {
        Some(Pauli::X)
    } else if pauli == basis.flip() {
        Some(Pauli::Z)
    } else {
        None
    }
}

fn patch_rotation_stabilizer_quads(
    shape: Pauli,
    stride: f32,
    mixed_side: PatchRotationMixedSide,
) -> Vec<PatchRotationStabilizerQuad> {
    let min_x = -0.5;
    let max_x = 0.5;
    let mid_x = 0.0;
    let min_y = -0.5;
    let max_y = stride + 0.5;
    let min_z = -0.5;
    let max_z = stride + 0.5;
    let mid_y = f32::midpoint(min_y, max_y);
    let upper_line_y = f32::midpoint(min_y, mid_y);
    let upper_input_line_y = upper_line_y - 0.5;
    let lower_line_y = min_y + (max_y - min_y) * 0.75;
    let sheet_margin_y = (max_y - min_y) * 0.125;
    let upper_sheet_y = (upper_line_y - sheet_margin_y).max(min_y);
    let lower_sheet_y = (lower_line_y + sheet_margin_y).min(max_y);
    let lower_output_line_y = f32::midpoint(lower_line_y, max_y);
    let in_quarter_z = min_z + (max_z - min_z) * 0.25;
    let out_quarter_z = min_z + (max_z - min_z) * 0.75;
    let (mixed_x0, mixed_x1, extended_x0, extended_x1) = match mixed_side {
        PatchRotationMixedSide::Left => (min_x, mid_x, mid_x, max_x),
        PatchRotationMixedSide::Right => (mid_x, max_x, min_x, mid_x),
    };

    match shape {
        Pauli::Z => vec![
            xz_quad(mixed_x0, mixed_x1, mid_y, min_z, out_quarter_z),
            yz_quad(mid_x, min_y, mid_y, min_z, out_quarter_z),
            xy_quad(extended_x0, extended_x1, min_y, mid_y, out_quarter_z),
            xy_quad(min_x, max_x, mid_y, lower_sheet_y, out_quarter_z),
            xz_quad(min_x, max_x, lower_output_line_y, out_quarter_z, max_z),
        ],
        Pauli::X => vec![
            xz_quad(min_x, max_x, upper_input_line_y, min_z, in_quarter_z),
            xy_quad(min_x, max_x, upper_sheet_y, mid_y, in_quarter_z),
            xy_quad(extended_x0, extended_x1, mid_y, max_y, in_quarter_z),
            xz_quad(mixed_x0, mixed_x1, mid_y, in_quarter_z, max_z),
            yz_quad(mid_x, mid_y, max_y, in_quarter_z, max_z),
        ],
        _ => Vec::new(),
    }
}

fn xy_quad(x0: f32, x1: f32, y0: f32, y1: f32, z: f32) -> PatchRotationStabilizerQuad {
    PatchRotationStabilizerQuad {
        center: vec3(f32::midpoint(x0, x1), f32::midpoint(y0, y1), z),
        side1: Vec3::X * (x1 - x0),
        side2: Vec3::Y * (y1 - y0),
    }
}

fn xz_quad(x0: f32, x1: f32, y: f32, z0: f32, z1: f32) -> PatchRotationStabilizerQuad {
    PatchRotationStabilizerQuad {
        center: vec3(f32::midpoint(x0, x1), y, f32::midpoint(z0, z1)),
        side1: Vec3::X * (x1 - x0),
        side2: Vec3::Z * (z1 - z0),
    }
}

fn yz_quad(x: f32, y0: f32, y1: f32, z0: f32, z1: f32) -> PatchRotationStabilizerQuad {
    PatchRotationStabilizerQuad {
        center: vec3(x, f32::midpoint(y0, y1), f32::midpoint(z0, z1)),
        side1: Vec3::Y * (y1 - y0),
        side2: Vec3::Z * (z1 - z0),
    }
}

fn cube_stabilizer_height(block: &Block, stride: f32) -> f32 {
    if block.kind().is_cube() {
        (block.height_cells() - 1) as f32 * stride + 1.0
    } else {
        1.0
    }
}

fn cube_stabilizer_center(block: &Block, stride: f32) -> Vec3 {
    let height = cube_stabilizer_height(block, stride);
    block.pos().as_vec3() * stride + Vec3::Z * ((height - 1.0) * 0.5)
}

fn scale_z_dimension(vector: Vec3, height: f32) -> Vec3 {
    if vector.abs().dot(Vec3::Z) > 0.0 {
        vector * height
    } else {
        vector
    }
}

fn cube_half_surface_offset(dvec: Vec3, height: f32) -> f32 {
    if dvec.abs().dot(Vec3::Z) > 0.0 {
        height * 0.25
    } else {
        0.25
    }
}

fn cube_half_surface_side(dvec: Vec3, height: f32) -> Vec3 {
    if dvec.abs().dot(Vec3::Z) > 0.0 {
        dvec * (height * 0.5)
    } else {
        dvec * 0.5
    }
}

pub(super) fn pipe_for_node_direction<'a>(
    g: &'a BlockGraph,
    block: &Block,
    dir: Direction,
) -> Option<(IVec3, &'a Pipe)> {
    let endpoint = block.endpoint_for_direction(dir);
    let neighbor = endpoint.checked_add(dir.to_ivec3())?;
    Some((endpoint, g.get_pipe(endpoint, neighbor)?))
}

fn generate_interior_node_surfaces(
    stabilizer: &Stabilizer,
    g: &BlockGraph,
    stride: f32,
    neighbors: &StabilizerNeighbors,
    data: &mut GltfData,
) -> Result<(), BlockGraphError> {
    // A product can cancel a node's algebraic support while leaving a
    // through-going sheet on its incident pipes. Reconstruct cube coverage
    // from those pipes rather than dropping the middle of that sheet.
    let mut nodes = stabilizer.interior_nodes.clone();
    for (&pos, incident) in neighbors {
        if g.get_block(pos).is_some_and(|block| block.kind().is_cube()) {
            let support = incident.iter().fold(Pauli::I, |p, (_, q)| p | *q);
            let p = nodes.entry(pos).or_insert(Pauli::I);
            *p = *p | support;
        }
    }
    for (&pos, &p) in &nodes {
        let block = g
            .get_block(pos)
            .ok_or(BlockGraphError::BlockNotFound(pos))?;
        let center = pos.as_vec3() * stride;

        if let BlockKind::PatchRotation(kind) = block.kind()
            && kind.is_planar()
            && p != Pauli::I
        {
            add_planar_rotation_node_surface(g, pos, kind, p, stride, data);
            continue;
        }

        for pauli in p.iter_xz() {
            match block.kind() {
                BlockKind::Walking(kind) => {
                    add_walking_node_surface(pos, kind, pauli, stride, data);
                }
                BlockKind::PatchRotation(kind) => {
                    add_patch_rotation_node_surface(pos, kind, pauli, stride, data);
                }
                BlockKind::Cube(kind) if Pauli::from(kind.normal_basis()) != pauli => {
                    let normal = kind.normal_direction().to_vec3();
                    if let Some(dvec) = Direction::iter()
                        .find(|d| d.as_udirection() != kind.normal_direction())
                        .map(Direction::to_vec3)
                    {
                        let center = cube_stabilizer_center(block, stride);
                        let width_vec = scale_z_dimension(
                            dvec.cross(normal),
                            cube_stabilizer_height(block, stride),
                        );
                        data.add_face(
                            center,
                            dvec,
                            width_vec,
                            correlation_surface_color(pauli),
                            FaceStyle::Fill,
                        );
                    }
                }
                BlockKind::Cube(_) | BlockKind::Port => {
                    let is_cube = block.kind().is_cube();
                    let height = cube_stabilizer_height(block, stride);
                    let center = if is_cube {
                        cube_stabilizer_center(block, stride)
                    } else {
                        center
                    };

                    for (dir, _) in neighbors
                        .get(&pos)
                        .into_iter()
                        .flatten()
                        .filter(|(_, neighbor_pauli)| *neighbor_pauli & pauli)
                    {
                        let dvec = dir.to_vec3();
                        if let Some((endpoint, pipe)) = pipe_for_node_direction(g, block, *dir) {
                            // `get_surface_normal` reads the pipe basis from its
                            // source endpoint, so translate the local pauli into
                            // that frame (a Hadamard flips X<->Z across the pipe)
                            // when this node sits on the pipe's dst side. The face
                            // color still uses the un-flipped local `pauli`, which
                            // is this node's own correlation surface.
                            let effective_pauli = if pipe.is_hadamard() && (endpoint != pipe.src())
                            {
                                pauli.flip()
                            } else {
                                pauli
                            };
                            let normal = get_surface_normal(g, pipe, effective_pauli);
                            let (width_vec, side, offset) = if is_cube {
                                (
                                    scale_z_dimension(dvec.cross(normal), height),
                                    cube_half_surface_side(dvec, height),
                                    cube_half_surface_offset(dvec, height),
                                )
                            } else {
                                (dvec.cross(normal), dvec * 0.5, 0.25)
                            };

                            data.add_face(
                                center + dvec * offset,
                                side,
                                width_vec,
                                correlation_surface_color(pauli),
                                FaceStyle::Fill,
                            );
                        }
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

pub(super) fn correlation_surface_color(pauli: Pauli) -> RGBA {
    match pauli {
        Pauli::X => RGBA::X_PURE_RED,
        Pauli::Y => RGBA::Y_PURE_GREEN,
        Pauli::Z => RGBA::Z_PURE_BLUE,
        Pauli::I => RGBA::LINE_BLACK,
    }
}
