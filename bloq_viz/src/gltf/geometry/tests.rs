use super::surfaces::{
    add_patch_rotation_node_surface, correlation_surface_color, pipe_for_node_direction,
};
use super::*;
use bloq_graph::{GalleryItem, WalkingBoundaryKind, parse_blog_to_graph};
use bloq_graph::{Pauli, Stabilizer, StabilizerGenerator, StabilizerRowKind};
use bloq_utils::PauliString;
use glam::{IVec2, ivec2};

const EPS: f32 = 1e-5;
fn lerp(min: f32, max: f32, t: f32) -> f32 {
    min + (max - min) * t
}

#[test]
fn product_surface_keeps_cube_between_supported_pipes() {
    let graph = bloq_graph::GalleryItem::CNOT
        .build()
        .materialize_root_graph()
        .expect("gallery flat projection");
    let mut z_sheets = graph.stabilizers().unwrap().into_iter().filter(|row| {
        row.stabilizer
            .port_stabilizer
            .values()
            .all(|&pauli| matches!(pauli, Pauli::I | Pauli::Z))
    });
    let mut product = z_sheets.next().unwrap();
    product
        .stabilizer
        .phase_free_mul_assign(&z_sheets.next().unwrap().stabilizer);
    let data = stabilizer_as_gltf_data(&product, &graph, 2.0).unwrap();
    assert_patch_rotation_color_at_named(
        &data,
        Vec3::Z * 3.0,
        correlation_surface_color(Pauli::Z),
        "Z control sheet crosses its lower junction",
    );
}

#[test]
fn moving_prisms_face_outward_and_pop_the_geometric_top() {
    let mut kinds = Vec::new();
    for x in -1..=1 {
        for y in -1..=1 {
            if x == 0 && y == 0 {
                continue;
            }
            let movement = ivec2(x, y);
            kinds.push(BlockKind::Walking(
                WalkingKind::new(WalkingBoundaryKind::ZXZ, movement).unwrap(),
            ));
            if x == 0 || y == 0 {
                for basis in [Basis::X, Basis::Z] {
                    kinds.push(BlockKind::PatchRotation(
                        PatchRotationKind::new(basis, movement).unwrap(),
                    ));
                }
            }
        }
    }
    for kind in kinds {
        let block = Block::new(IVec3::ZERO, kind);
        let data = block_as_gltf_data(&block, &BlockGraph::new());
        let (min, max) = triangle_bounds(&data);
        let center = (min + max) * 0.5;
        for &[a, b, c] in data.triangles.values().flatten() {
            assert!(
                (b - a).cross(c - a).dot(a - center) > EPS,
                "inward face: {kind:?} {a:?} {b:?} {c:?}"
            );
        }
        let popped = data.pop_faces_at_directions(&[Direction::ZPLUS]);
        let count_at = |z: f32| {
            popped
                .triangles
                .values()
                .flatten()
                .filter(|triangle| triangle.iter().all(|vertex| (vertex.z - z).abs() < EPS))
                .count()
        };
        assert_eq!(count_at(max.z), 0, "top of {kind:?}");
        assert_eq!(count_at(min.z), 2, "bottom of {kind:?}");
    }
}

#[test]
fn popping_face_direction_removes_only_that_filled_face() {
    let graph = GalleryItem::XMemory
        .build()
        .materialize_root_graph()
        .expect("gallery flat projection");
    let data = block_graph_as_gltf_data(&graph, 2.0);
    let triangle_count = data.triangles.values().map(Vec::len).sum::<usize>();
    let line_count = data.lines.values().map(Vec::len).sum::<usize>();

    let popped = data.pop_faces_at_directions(&[Direction::YMINUS]);

    assert!(popped.triangles.values().map(Vec::len).sum::<usize>() < triangle_count);
    assert_eq!(
        popped.lines.values().map(Vec::len).sum::<usize>(),
        line_count
    );
    assert!(popped.triangles.values().flatten().all(|[a, b, c]| {
        let normal = (*b - *a).cross(*c - *a).normalize_or_zero();
        normal.dot(Direction::YMINUS.to_vec3()) < 0.999
    }));
}

#[test]
fn popping_selected_faces_leaves_other_elements_closed() {
    let mut graph = BlockGraph::new();
    graph.add_block(Block::new(
        IVec3::ZERO,
        BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
    ));
    graph.add_block(Block::new(
        IVec3::X,
        BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
    ));
    graph.add_pipe(Pipe::new(IVec3::ZERO, Direction::XPLUS));

    let triangle_count = |data: &GltfData| data.triangles.values().map(Vec::len).sum::<usize>();
    let closed = block_graph_as_gltf_data(&graph, 2.0);
    let scoped = block_graph_as_gltf_data_with_popped_faces(
        &graph,
        2.0,
        &[
            GltfFaceSelector::Block {
                position: IVec3::ZERO,
                face: Direction::YMINUS,
            },
            GltfFaceSelector::Pipe {
                u: IVec3::ZERO,
                v: IVec3::X,
                face: Direction::YMINUS,
            },
        ],
    );
    let global = block_graph_as_gltf_data_with_popped_faces(
        &graph,
        2.0,
        &[GltfFaceSelector::All(Direction::YMINUS)],
    );

    assert_eq!(triangle_count(&closed) - triangle_count(&scoped), 8);
    assert_eq!(triangle_count(&closed) - triangle_count(&global), 10);
}

#[test]
fn connected_port_omits_its_pipe_face_but_keeps_the_outline() {
    let port = Block::new(IVec3::Z, BlockKind::Port);
    let mut graph = BlockGraph::new();
    graph.add_block(Block::new(
        IVec3::ZERO,
        BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
    ));
    graph.add_block(port.clone());
    graph.add_pipe(Pipe::new(IVec3::ZERO, Direction::ZPLUS));

    let connected = block_as_gltf_data(&port, &graph);
    let mut isolated_graph = BlockGraph::new();
    isolated_graph.add_block(port.clone());
    let isolated = block_as_gltf_data(&port, &isolated_graph);

    assert_eq!(
        isolated.triangles.values().map(Vec::len).sum::<usize>()
            - connected.triangles.values().map(Vec::len).sum::<usize>(),
        2
    );
    assert_eq!(
        connected.lines.values().map(Vec::len).sum::<usize>(),
        isolated.lines.values().map(Vec::len).sum::<usize>()
    );
    assert!(connected.triangles.values().flatten().all(|[a, b, c]| {
        let normal = (*b - *a).cross(*c - *a).normalize_or_zero();
        normal.dot(Direction::ZMINUS.to_vec3()) < 0.999
    }));
}

#[test]
fn custom_port_color_keeps_port_alpha() {
    let port = Block::new(IVec3::ZERO, BlockKind::Port)
        .with_port_color([0xeb, 0x40, 0x34])
        .expect("Port accepts a color");
    let data = block_as_gltf_data(&port, &BlockGraph::new());

    assert!(
        data.triangles
            .contains_key(&RGBA::from_hex(0xeb4034, RGBA::PORT_GRAY.a))
    );
}

fn point_in_triangle(point: Vec3, triangle: [Vec3; 3]) -> bool {
    let [a, b, c] = triangle;
    let normal = (b - a).cross(c - a);
    if normal.length_squared() < EPS {
        return false;
    }
    if (point - a).dot(normal).abs() > EPS {
        return false;
    }

    let ab = b - a;
    let ac = c - a;
    let offset = point - a;
    let dot_ab_ab = ab.dot(ab);
    let dot_ab_ac = ab.dot(ac);
    let dot_ab_offset = ab.dot(offset);
    let dot_ac_ac = ac.dot(ac);
    let dot_ac_offset = ac.dot(offset);
    let denom = dot_ab_ab * dot_ac_ac - dot_ab_ac * dot_ab_ac;
    if denom.abs() < EPS {
        return false;
    }
    let inv_denom = 1.0 / denom;
    let u = (dot_ac_ac * dot_ab_offset - dot_ab_ac * dot_ac_offset) * inv_denom;
    let v = (dot_ab_ab * dot_ac_offset - dot_ab_ac * dot_ab_offset) * inv_denom;

    u >= -EPS && v >= -EPS && u + v <= 1.0 + EPS
}

fn colors_at(data: &GltfData, point: Vec3) -> Vec<RGBA> {
    let mut colors: Vec<_> = data
        .triangles
        .iter()
        .filter_map(|(color, triangles)| {
            triangles
                .iter()
                .any(|&triangle| point_in_triangle(point, triangle))
                .then_some(*color)
        })
        .collect();
    colors.sort();
    colors.dedup();
    colors
}

fn assert_patch_rotation_color_at(data: &GltfData, point: Vec3, expected: RGBA) {
    let colors = colors_at(data, point);
    assert_eq!(colors, vec![expected], "unexpected color at {point:?}");
}

fn assert_patch_rotation_color_at_named(data: &GltfData, point: Vec3, expected: RGBA, name: &str) {
    let colors = colors_at(data, point);
    assert_eq!(
        colors,
        vec![expected],
        "unexpected color for {name} at {point:?}"
    );
}

fn assert_patch_rotation_empty_at_named(data: &GltfData, point: Vec3, name: &str) {
    let colors = colors_at(data, point);
    assert!(
        colors.is_empty(),
        "expected no surface for {name} at {point:?}, got {colors:?}"
    );
}

fn triangle_bounds(data: &GltfData) -> (Vec3, Vec3) {
    let mut vertices = data.triangles.values().flatten().flatten().copied();
    let first = vertices.next().expect("mesh should contain triangles");
    vertices.fold((first, first), |(min, max), vertex| {
        (min.min(vertex), max.max(vertex))
    })
}

fn assert_patch_rotation_time_colors(
    data: &GltfData,
    min: Vec3,
    max: Vec3,
    z_min_color: RGBA,
    z_max_color: RGBA,
) {
    assert_patch_rotation_color_at(
        data,
        vec3(lerp(min.x, max.x, 0.37), lerp(min.y, max.y, 0.23), min.z),
        z_min_color,
    );
    assert_patch_rotation_color_at(
        data,
        vec3(lerp(min.x, max.x, 0.29), lerp(min.y, max.y, 0.61), max.z),
        z_max_color,
    );
}

fn assert_patch_rotation_colors(basis: Basis, movement: IVec2) {
    let pipe_length = 1.0;
    let stride = pipe_length + 1.0;
    let kind = PatchRotationKind::new(basis, movement).unwrap();
    let data = patch_rotation_as_gltf_data(kind, pipe_length);
    let (min, max) = patch_rotation_bounds(IVec3::new(movement.x, movement.y, 1), stride);
    let colors = PatchRotationColors::new(kind);
    let measurement_basis = kind.x_axis_boundary_basis();

    assert_patch_rotation_time_colors(&data, min, max, colors.start_time, colors.end_time);
    assert_eq!(colors.start_time, RGBA::from(measurement_basis.flip()));
    assert_eq!(colors.end_time, RGBA::from(measurement_basis));

    let local = |x: f32, y: f32, z: f32| patch_rotation_local_to_global(kind, vec3(x, y, z));
    let mixed_x = match colors.mixed_side {
        PatchRotationMixedSide::Left => -0.5,
        PatchRotationMixedSide::Right => 0.5,
    };
    let extended_x = -mixed_x;
    let mid_y = stride * 0.5;
    let low_z = 0.25;
    let high_z = stride - 0.25;

    assert_patch_rotation_color_at(&data, local(0.0, -0.5, low_z), colors.after);
    assert_patch_rotation_color_at(&data, local(0.0, stride + 0.5, low_z), colors.before);
    assert_patch_rotation_color_at(&data, local(mixed_x, mid_y * 0.5, low_z), colors.before);
    assert_patch_rotation_color_at(
        &data,
        local(mixed_x, mid_y + mid_y * 0.5, low_z),
        colors.after,
    );
    assert_patch_rotation_color_at(&data, local(extended_x, mid_y * 0.5, low_z), colors.before);
    assert_patch_rotation_color_at(&data, local(extended_x, mid_y * 0.5, high_z), colors.after);
}

#[test]
fn boundary_blocks_render_with_overflowing_neighbor_directions_absent() {
    for position in [IVec3::splat(i32::MIN), IVec3::splat(i32::MAX)] {
        let block = Block::new(position, BlockKind::Cube(bloq_graph::CubeKind::ZXZ));
        let mut graph = BlockGraph::new();
        graph.try_add_block(block.clone()).unwrap();

        let data = block_as_gltf_data(&block, &graph);
        assert!(!data.triangles.is_empty());
    }

    let scaled = Block::new(
        IVec3::new(i32::MAX, 0, 0),
        BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
    )
    .with_height("2d".parse().expect("valid height"))
    .unwrap();
    let mut scaled_graph = BlockGraph::new();
    scaled_graph.try_add_block(scaled.clone()).unwrap();
    assert!(
        !block_as_gltf_data(&scaled, &scaled_graph)
            .triangles
            .is_empty()
    );

    assert!(pipe_for_node_direction(&scaled_graph, &scaled, Direction::XPLUS).is_none());
}

#[test]
fn boundary_y_block_uses_its_representable_temporal_neighbor() {
    let below = IVec3::new(0, 0, i32::MAX - 1);
    let position = IVec3::new(0, 0, i32::MAX);
    let block = Block::new(position, BlockKind::Y);
    let mut graph = BlockGraph::new();
    graph
        .try_add_block(Block::new(below, BlockKind::Port))
        .unwrap();
    graph.try_add_block(block.clone()).unwrap();
    graph
        .try_add_pipe(Pipe::new(below, Direction::ZPLUS))
        .unwrap();

    let data = block_as_gltf_data(&block, &graph);
    let (min, max) = triangle_bounds(&data);
    assert!((min.z + 0.5).abs() < EPS, "unexpected min z: {min:?}");
    assert!(max.z.abs() < EPS, "unexpected max z: {max:?}");
}

#[test]
fn measurement_block_is_a_past_facing_basis_colored_cap() {
    for basis in [Basis::X, Basis::Z] {
        let block = Block::new(IVec3::ZERO, BlockKind::Measurement(basis));
        let mut graph = BlockGraph::new();
        graph.add_block(block.clone());

        let data = block_as_gltf_data(&block, &graph);
        let (min, max) = triangle_bounds(&data);
        assert!((min.z + 0.5).abs() < EPS, "unexpected min z: {min:?}");
        assert!(max.z.abs() < EPS, "unexpected max z: {max:?}");
        assert!(data.triangles.contains_key(&RGBA::from(basis)));
    }
}

#[test]
fn patch_rotation_visualization_colors_all_movements() {
    for basis in [Basis::X, Basis::Z] {
        for movement in [ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1)] {
            assert_patch_rotation_colors(basis, movement);
        }
    }
}

#[test]
fn planar_rotation_caps_and_pipe_follow_the_displaced_corner() {
    let graph = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: rotate Z [0,0,0] -> [1,1,0]\n1: Port [1,2,0] role=output\n0 -> +Y",
    )
    .unwrap();
    let rotation = graph.get_block(IVec3::ZERO).unwrap();
    let mesh = block_as_gltf_data(rotation, &graph);
    for z in [-0.5, 0.5] {
        assert_patch_rotation_color_at(&mesh, vec3(0., 0., z), Basis::Z.into());
        assert_patch_rotation_color_at(&mesh, vec3(2., 2., z), Basis::X.into());
    }
    assert_patch_rotation_color_at(&mesh, vec3(2., 0., -0.5), Basis::Z.into());
    assert_patch_rotation_color_at(&mesh, vec3(2., 0., 0.5), Basis::X.into());

    let pipe = graph.pipes().next().unwrap();
    let port = graph.get_block(pipe.dst()).unwrap();
    let (min, max) = triangle_bounds(&pipe_as_gltf_data(rotation, port, pipe, &graph, 2.0));
    assert_eq!(max - min, vec3(1., 2., 1.));
}

#[test]
fn planar_surfaces_follow_the_cap_stripes_and_hadamard_frame() {
    for connection in ["1 -H> 2", "2 -H> 1"] {
        let graph = BlockGraph::from_blog_text(&format!(
            "BLOG 1.0\n0: Port [-1,0,0] role=input\n1: rotate Z [0,0,0] -> [1,1,0]\n\
             2: Port [1,2,0] role=output\n0 -> 1\n{connection}"
        ))
        .unwrap();
        let surface = |p| {
            let stabilizer = Stabilizer::from_interior_nodes([(IVec3::ZERO, p)])
                .with_interior_edges([((IVec3::ZERO, IVec3::new(1, 2, 0)), p)]);
            let row = StabilizerGenerator::new(stabilizer, StabilizerRowKind::Logical);
            stabilizer_as_gltf_data(&row, &graph, 1.0).unwrap()
        };
        let x = surface(Pauli::X);
        assert_patch_rotation_color_at(&x, vec3(-0.5, 0.4, 0.), RGBA::X_PURE_RED);
        assert_patch_rotation_color_at(&x, vec3(2., 0.5, 0.4), RGBA::X_PURE_RED);
        assert_patch_rotation_color_at(&x, vec3(2., 2.75, 0.), RGBA::X_PURE_RED);
        assert_patch_rotation_color_at(&x, vec3(2., 3.25, 0.), RGBA::Z_PURE_BLUE);

        let z = surface(Pauli::Z);
        for point in [vec3(1., 0., -0.4), vec3(-0.25, 0., 0.4), vec3(0., 1., 0.4)] {
            assert_patch_rotation_color_at(&z, point, RGBA::Z_PURE_BLUE);
        }
        assert!(colors_at(&z, vec3(-0.5, 1., 0.5)).is_empty());
        assert_patch_rotation_color_at(&surface(Pauli::Y), vec3(1., 1., 0.), RGBA::Y_PURE_GREEN);
    }
}

#[test]
fn patch_rotation_visualization_mixed_side_matches_construction_table() {
    use PatchRotationMixedSide::{Left, Right};

    let cases = [
        (Basis::X, ivec2(-1, 0), Left),
        (Basis::X, ivec2(1, 0), Right),
        (Basis::X, ivec2(0, -1), Left),
        (Basis::X, ivec2(0, 1), Left),
        (Basis::Z, ivec2(-1, 0), Right),
        (Basis::Z, ivec2(1, 0), Left),
        (Basis::Z, ivec2(0, -1), Right),
        (Basis::Z, ivec2(0, 1), Right),
    ];

    for (basis, movement, expected) in cases {
        let kind = PatchRotationKind::new(basis, movement).unwrap();
        assert_eq!(PatchRotationMixedSide::for_kind(kind), expected);
    }
}

#[test]
fn spatial_pipe_between_scaled_cubes_matches_cube_height() {
    let mut graph = BlockGraph::new();
    graph.add_block(
        Block::new(IVec3::ZERO, BlockKind::Cube(bloq_graph::CubeKind::ZXZ))
            .with_height("2d".parse().expect("valid height"))
            .expect("valid scaled cube"),
    );
    graph.add_block(
        Block::new(IVec3::X, BlockKind::Cube(bloq_graph::CubeKind::ZXZ))
            .with_height("2d".parse().expect("valid height"))
            .expect("valid scaled cube"),
    );
    let pipe = Pipe::new(IVec3::ZERO, Direction::XPLUS);
    graph.add_pipe(pipe.clone());

    let data = pipe_between_positions_as_gltf_data(IVec3::ZERO, IVec3::X, &pipe, &graph, 1.0);
    let (min, max) = triangle_bounds(&data);

    assert!((min.z + 0.5).abs() < EPS, "unexpected min z: {min:?}");
    assert!((max.z - 2.5).abs() < EPS, "unexpected max z: {max:?}");
}

#[test]
fn standalone_pipe_rendering_handles_distant_coordinate_extremes() {
    let u = Block::new(IVec3::splat(i32::MIN), BlockKind::Port);
    let v = Block::new(IVec3::splat(i32::MAX), BlockKind::Port);
    let pipe = Pipe::new(u.pos(), Direction::XPLUS);
    let graph = BlockGraph::new();

    let positioned = pipe_between_positions_as_gltf_data(u.pos(), v.pos(), &pipe, &graph, 1.0);
    assert!(!positioned.triangles.is_empty());

    let wrapped = pipe_as_gltf_data(&u, &v, &pipe, &graph, 1.0);
    assert!(!wrapped.triangles.is_empty());
}

#[test]
fn stabilizer_visualization_scales_cube_node_surface_height() {
    let mut graph = BlockGraph::new();
    graph.add_block(
        Block::new(IVec3::ZERO, BlockKind::Cube(bloq_graph::CubeKind::ZXZ))
            .with_height("2d".parse().expect("valid height"))
            .expect("valid scaled cube"),
    );
    let stabilizer = Stabilizer {
        paulis: PauliString::new(0),
        sign: false,
        port_stabilizer: Default::default(),
        interior_nodes: [(IVec3::ZERO, Pauli::Z)].into_iter().collect(),
        interior_edges: Default::default(),
    };
    let generator = StabilizerGenerator::new(stabilizer, StabilizerRowKind::Logical);

    let data = stabilizer_as_gltf_data(&generator, &graph, 1.0)
        .expect("scaled cube stabilizer should render");
    let (min, max) = triangle_bounds(&data);

    assert!((min.z + 0.5).abs() < EPS, "unexpected min z: {min:?}");
    assert!((max.z - 2.5).abs() < EPS, "unexpected max z: {max:?}");
}

#[test]
fn measurement_generator_label_is_derived_at_render_time() {
    let graph = GalleryItem::T
        .build()
        .materialize_root_graph()
        .expect("gallery flat projection");
    let stabilizers = graph.stabilizers().expect("T stabilizers");
    let generator = stabilizers
        .iter()
        .find(|generator| generator.is_measurement())
        .expect("T has a measurement generator");

    let data = stabilizer_as_gltf_data(generator, &graph, 2.0)
        .expect("measurement generator should render");

    assert_eq!(data.texts.len(), 1);
    assert_eq!(data.texts[0].text, generator.measurement_name().unwrap());
}

#[test]
fn stabilizer_visualization_scales_spatial_pipe_between_scaled_cubes() {
    let mut graph = BlockGraph::new();
    graph.add_block(
        Block::new(IVec3::ZERO, BlockKind::Cube(bloq_graph::CubeKind::ZXZ))
            .with_height("2d".parse().expect("valid height"))
            .expect("valid scaled cube"),
    );
    graph.add_block(
        Block::new(IVec3::X, BlockKind::Cube(bloq_graph::CubeKind::ZXZ))
            .with_height("2d".parse().expect("valid height"))
            .expect("valid scaled cube"),
    );
    graph.add_pipe(Pipe::new(IVec3::ZERO, Direction::XPLUS));
    let stabilizer = Stabilizer {
        paulis: PauliString::new(0),
        sign: false,
        port_stabilizer: Default::default(),
        interior_nodes: Default::default(),
        interior_edges: [((IVec3::ZERO, IVec3::X), Pauli::Z)].into_iter().collect(),
    };
    let generator = StabilizerGenerator::new(stabilizer, StabilizerRowKind::Logical);

    let data = stabilizer_as_gltf_data(&generator, &graph, 1.0)
        .expect("scaled cube pipe stabilizer should render");
    let (min, max) = triangle_bounds(&data);

    assert!((min.z + 0.5).abs() < EPS, "unexpected min z: {min:?}");
    assert!((max.z - 2.5).abs() < EPS, "unexpected max z: {max:?}");
}

fn assert_patch_rotation_stabilizer_support(
    basis: Basis,
    movement: IVec2,
    pauli: Pauli,
    expected_shape: Pauli,
) {
    let kind = PatchRotationKind::new(basis, movement).unwrap();
    let stride = 3.0;
    let mut data = GltfData::default();
    add_patch_rotation_node_surface(IVec3::ZERO, kind, pauli, stride, &mut data);

    let color = correlation_surface_color(pauli);
    let colors = PatchRotationColors::new(kind);
    let (mixed_x0, mixed_x1) = match colors.mixed_side {
        PatchRotationMixedSide::Left => (-0.5, 0.0),
        PatchRotationMixedSide::Right => (0.0, 0.5),
    };
    let local = |x: f32, y: f32, z: f32| patch_rotation_local_to_global(kind, vec3(x, y, z));

    match expected_shape {
        Pauli::Z => {
            assert_patch_rotation_color_at_named(
                &data,
                local(f32::midpoint(mixed_x0, mixed_x1), 1.5, 0.5),
                color,
                &format!("{basis:?} {movement:?} {pauli:?} side leg"),
            );
            assert_patch_rotation_color_at_named(
                &data,
                local(0.0, 1.0, 0.5),
                color,
                &format!("{basis:?} {movement:?} {pauli:?} vertical leg"),
            );
            assert_patch_rotation_color_at_named(
                &data,
                local(0.0, 3.0, 2.5),
                color,
                &format!("{basis:?} {movement:?} {pauli:?} final line"),
            );
        }
        Pauli::X => {
            assert_patch_rotation_color_at_named(
                &data,
                local(0.0, 0.0, 0.0),
                color,
                &format!("{basis:?} {movement:?} {pauli:?} initial line"),
            );
            assert_patch_rotation_color_at_named(
                &data,
                local(f32::midpoint(mixed_x0, mixed_x1), 1.5, 2.0),
                color,
                &format!("{basis:?} {movement:?} {pauli:?} side leg"),
            );
            assert_patch_rotation_color_at_named(
                &data,
                local(0.0, 2.0, 2.0),
                color,
                &format!("{basis:?} {movement:?} {pauli:?} vertical leg"),
            );
        }
        Pauli::I | Pauli::Y => unreachable!("patch rotation stabilizer shapes are X/Z"),
    }
}

#[test]
fn patch_rotation_stabilizer_visualization_matches_variant_table() {
    for basis in [Basis::X, Basis::Z] {
        // X-axis motion exchanges the construction's two observable shapes;
        // Y-axis motion keeps the basis-labelled shape.
        for (movement, shape) in [
            (ivec2(1, 0), Pauli::Z),
            (ivec2(-1, 0), Pauli::Z),
            (ivec2(0, 1), Pauli::X),
            (ivec2(0, -1), Pauli::X),
        ] {
            assert_patch_rotation_stabilizer_support(basis, movement, Pauli::from(basis), shape);
            assert_patch_rotation_stabilizer_support(
                basis,
                movement,
                Pauli::from(basis.flip()),
                shape.flip(),
            );
        }
    }
}

#[test]
fn x_plus_y_stabilizer_visualization_matches_observable_evolution() {
    let kind = PatchRotationKind::new(Basis::X, ivec2(0, 1)).unwrap();
    let stride = 3.0;
    let mut z_data = GltfData::default();
    let mut x_data = GltfData::default();
    add_patch_rotation_node_surface(IVec3::ZERO, kind, Pauli::Z, stride, &mut z_data);
    add_patch_rotation_node_surface(IVec3::ZERO, kind, Pauli::X, stride, &mut x_data);

    assert_patch_rotation_color_at_named(
        &z_data,
        vec3(0.0, 1.0, 0.5),
        correlation_surface_color(Pauli::Z),
        "x_plus_y Z input L vertical leg",
    );
    assert_patch_rotation_empty_at_named(
        &z_data,
        vec3(0.0, 2.0, 0.5),
        "x_plus_y Z excluded lower input leg",
    );
    assert_patch_rotation_color_at_named(
        &z_data,
        vec3(0.25, 1.0, 2.5),
        correlation_surface_color(Pauli::Z),
        "x_plus_y Z 3/4 sheet mixed half",
    );
    assert_patch_rotation_empty_at_named(
        &z_data,
        vec3(-0.25, 1.0, 2.5),
        "x_plus_y Z 3/4 sheet excluded half",
    );
    assert_patch_rotation_color_at_named(
        &z_data,
        vec3(0.0, 3.0, 3.0),
        correlation_surface_color(Pauli::Z),
        "x_plus_y Z output midpoint line",
    );
    assert_patch_rotation_empty_at_named(
        &z_data,
        vec3(0.0, 2.75, 3.0),
        "x_plus_y Z excluded output line",
    );

    assert_patch_rotation_color_at_named(
        &x_data,
        vec3(0.0, 0.0, 0.0),
        correlation_surface_color(Pauli::X),
        "x_plus_y X shifted input line",
    );
    assert_patch_rotation_empty_at_named(
        &x_data,
        vec3(0.0, 0.5, 0.0),
        "x_plus_y X excluded input line",
    );
    assert_patch_rotation_color_at_named(
        &x_data,
        vec3(0.0, 0.5, 0.5),
        correlation_surface_color(Pauli::X),
        "x_plus_y X 1/4 sheet input band",
    );
    assert_patch_rotation_empty_at_named(
        &x_data,
        vec3(-0.25, 2.0, 0.5),
        "x_plus_y X 1/4 sheet excluded half",
    );
    assert_patch_rotation_color_at_named(
        &x_data,
        vec3(-0.25, 1.5, 2.0),
        correlation_surface_color(Pauli::X),
        "x_plus_y X final L horizontal leg",
    );
    assert_patch_rotation_color_at_named(
        &x_data,
        vec3(0.0, 2.0, 2.0),
        correlation_surface_color(Pauli::X),
        "x_plus_y X final L vertical leg",
    );
}

#[test]
fn stabilizer_visualization_draws_patch_rotation_node_support() {
    let kind = PatchRotationKind::new(Basis::X, ivec2(1, 0)).unwrap();
    let mut graph = BlockGraph::new();
    graph.add_block(Block::new(IVec3::ZERO, BlockKind::PatchRotation(kind)));

    let interior_nodes = [(IVec3::ZERO, Pauli::Z)].into_iter().collect();
    let stabilizer = Stabilizer {
        paulis: PauliString::new(0),
        sign: false,
        port_stabilizer: Default::default(),
        interior_nodes,
        interior_edges: Default::default(),
    };
    let generator = StabilizerGenerator::new(stabilizer, StabilizerRowKind::Logical);

    let data = stabilizer_as_gltf_data(&generator, &graph, 3.0)
        .expect("patch rotation stabilizer should render");
    assert_patch_rotation_color_at(&data, vec3(2.0, 0.0, 2.0), RGBA::Z_PURE_BLUE);
}

#[test]
fn stabilizer_visualization_handles_walking_end_pipe() {
    let mut graph = BlockGraph::new();
    graph.add_block(Block::new(
        IVec3::new(0, 0, 0),
        BlockKind::Walking(WalkingKind::new(WalkingBoundaryKind::ZXZ, IVec2::new(1, 1)).unwrap()),
    ));
    graph.add_block(Block::new(IVec3::new(1, 1, 2), BlockKind::Port));
    graph.add_block(Block::new(IVec3::new(0, 0, -1), BlockKind::Port));
    graph.add_pipe(Pipe::new(IVec3::new(1, 1, 1), Direction::ZPLUS));
    graph.add_pipe(Pipe::new(IVec3::new(0, 0, 0), Direction::ZMINUS));

    let stabilizers = graph.stabilizers().expect("walking graph stabilizers");
    assert!(!stabilizers.is_empty());
    for generator in &stabilizers {
        let mesh = stabilizer_as_gltf_data(generator, &graph, 2.0)
            .expect("walking stabilizer should convert to mesh data");
        assert!(!mesh.triangles.is_empty());
    }
}

#[test]
fn stabilizer_visualization_draws_walking_surface_from_walking_node_support() {
    let graph = parse_blog_to_graph(
        "BLOG 1.0\n\n  0: XZZ [0, 0, 0]\n  1: walk XZZ [0, 0, 1] -> [1, 1, 2]\n  [0, 0, 0] -> +Z\n",
    )
    .expect("walking start-pipe graph should parse");
    let stabilizers = graph.stabilizers().expect("walking graph stabilizers");
    let stride = 3.0;
    let expected_top = IVec3::new(1, 1, 2).as_vec3() * stride + Vec3::Z * 0.5;

    assert!(stabilizers.iter().any(|generator| {
        if !generator
            .stabilizer
            .interior_nodes
            .contains_key(&IVec3::new(0, 0, 1))
        {
            return false;
        }
        let mesh = stabilizer_as_gltf_data(generator, &graph, 2.0)
            .expect("walking stabilizer should convert to mesh data");
        mesh.triangles.values().flatten().flatten().any(|vertex| {
            vertex.abs_diff_eq(expected_top + Vec3::X * 0.5, 1e-5)
                || vertex.abs_diff_eq(expected_top - Vec3::X * 0.5, 1e-5)
                || vertex.abs_diff_eq(expected_top + Vec3::Y * 0.5, 1e-5)
                || vertex.abs_diff_eq(expected_top - Vec3::Y * 0.5, 1e-5)
        })
    }));
}
