//! Gradual rotations share a cell only on complementary sides of a corridor.
use bloq_graph::prelude::*;
use glam::IVec3;

fn rotation(basis: Basis, rotation: GradualRotation) -> BlockKind {
    BlockKind::PatchRotation(PatchRotationKind::gradual(basis, rotation).expect("spatial growth"))
}

#[test]
fn gradual_blog_round_trips_and_infers_both_temporal_faces() {
    for (spec, z) in [("sequential -X", 1), ("balanced Y", 0), ("extended X", 0)] {
        let graph = BlockGraph::from_blog_text(&format!(
            "BLOG 1.0\n0: Port [0,0,-1]\n1: rotate X {spec} [0,0,0] <turn>\n\
             2: Port [0,0,{}]\n0 -> 1\n1 -> 2",
            z + 1
        ))
        .unwrap();
        graph.validate().unwrap();
        let written = graph.to_blog_text();
        assert!(
            written.contains(&format!("rotate X {spec} [0, 0, 0] <turn>")),
            "{written}"
        );
        let parsed = parse_blog_to_graph(&written).unwrap();
        assert_eq!(parsed.to_blog_text(), written);
        let block = parsed.get_block(IVec3::ZERO).unwrap();
        assert_eq!(block.connectable_offsets().len(), z + 1);
        for (dir, expected) in [(Direction::ZMINUS, Basis::X), (Direction::ZPLUS, Basis::Z)] {
            let endpoint = block.endpoint_for_direction(dir);
            let pipe = parsed
                .get_pipe(endpoint, endpoint + dir.to_ivec3())
                .unwrap();
            assert_eq!(
                parsed.infer_pipe_basis_from_endpoint(pipe, endpoint),
                [Some(expected), Some(expected.flip()), None]
            );
        }
    }
}

#[test]
fn rejects_ambiguous_growth_and_invalid_faces() {
    for line in [
        "sequential X [0,0,0]",
        "balanced +X [0,0,0]",
        "balanced XY [0,0,0]",
        "balanced Y [0,0,0] -> [0,0,0]",
        "sequential +X [2147483647,0,0]",
    ] {
        assert!(
            parse_blog_to_graph(&format!("BLOG 1.0\n0: rotate Z {line}")).is_err(),
            "{line}"
        );
    }
    for line in [
        "sequential +Z [0,0,0]",
        "balanced Z [0,0,0]",
        "extended Z [0,0,0]",
    ] {
        let err = parse_blog_to_graph(&format!("BLOG 1.0\n0: rotate Z {line}"))
            .expect_err(line)
            .to_string();
        assert!(
            err.contains("gradual rotation growth must be along X or Y"),
            "{line}: {err}"
        );
    }
    let balanced =
        PatchRotationKind::gradual(Basis::X, GradualRotation::Balanced(UDirection::Y)).unwrap();
    let ([right, up], side) = balanced.gradual_frame().unwrap();
    assert_eq!(
        (right, up, side),
        (glam::IVec2::NEG_X, glam::IVec2::NEG_Y, Basis::X)
    );
    assert!(balanced.accepts_pipe_face(IVec3::ZERO, IVec3::ZERO, Direction::ZMINUS));
    assert!(balanced.accepts_pipe_face(IVec3::ZERO, IVec3::ZERO, Direction::ZPLUS));
    assert!(!balanced.accepts_pipe_face(IVec3::ZERO, IVec3::ZERO, Direction::YPLUS));
    for (out, pipe) in [
        ("Port [0,1,0] role=output", "1 -> +Y"),
        ("XZX [0,0,1]", "1 -> +Z"),
    ] {
        let graph = BlockGraph::from_blog_text(&format!(
            "BLOG 1.0\n0: Port [0,0,-1]\n1: rotate X balanced X [0,0,0]\n2: {out}\n0 -> 1\n{pipe}"
        ))
        .unwrap();
        assert!(graph.validate().is_err());
    }
}

#[test]
fn opposite_halves_share_the_corridor_and_release_independently() {
    use GradualRotation::*;
    let mut graph = BlockGraph::new();
    let y = rotation(Basis::X, Balanced(UDirection::Y));
    let x = rotation(Basis::Z, Balanced(UDirection::X));
    let south = Block::new(IVec3::ZERO, y);
    let north = Block::new(2 * IVec3::Y, y);
    graph.try_add_block(south.clone()).unwrap();
    assert_eq!(y.reservation(IVec3::Y), CellReservation::SouthHalf);
    assert!(!y.allows_reserved_overlap(IVec3::ZERO, y, IVec3::ZERO, IVec3::Y));
    assert!(!graph.has_endpoint_at(IVec3::Y));
    for blocked in [
        Block::new(IVec3::Y, BlockKind::Port),
        Block::new(IVec3::Y + IVec3::X, x),
        Block::new(2 * IVec3::Y, rotation(Basis::X, Extended(UDirection::Y))),
        Block::new(
            2 * IVec3::Y,
            rotation(Basis::Z, Sequential(Direction::YMINUS)),
        ),
    ] {
        assert!(
            matches!(graph.can_place_block(&blocked), Err(BlockGraphError::BlockPositionOccupied(p)) if p == IVec3::Y)
        );
    }
    graph.try_add_block(north.clone()).unwrap();
    // Five distinct cells still require six entries in the occupancy index.
    let budget = |max_occupied_cells| bloq_graph::ModuleCertificationLimits {
        max_occupied_cells,
        ..bloq_graph::ModuleCertificationLimits::UNLIMITED
    };
    assert!(graph.validate_resource_limits(budget(5)).is_err());
    graph.validate_resource_limits(budget(6)).unwrap();
    graph.remove_block(south.pos()).unwrap();
    let cube = Block::new(IVec3::Y, BlockKind::Cube(CubeKind::XZZ));
    assert!(graph.can_place_block(&cube).is_err());
    graph.remove_block(north.pos()).unwrap();
    graph.try_add_block(cube).unwrap();
}

#[test]
fn independent_branch_regions_check_the_unshown_half_too() {
    use GradualRotation::{Balanced, Extended};
    use bloq_graph::{BranchArm, InvalidActionError};

    let mut graph = BlockGraph::new();
    let south = IVec3::ZERO;
    let north = 2 * IVec3::Y;
    for pos in [south, north] {
        graph.add_block(Block::new(pos - IVec3::Z, BlockKind::Cube(CubeKind::XZZ)));
    }
    let arm = |pos, construction| {
        BranchArm::new(
            vec![
                Block::new(pos, rotation(Basis::X, construction)),
                Block::new(pos + IVec3::Z, BlockKind::Measurement(Basis::Z)),
            ],
            vec![
                Pipe::new(pos - IVec3::Z, Direction::ZPLUS),
                Pipe::new(pos, Direction::ZPLUS),
            ],
        )
    };
    let balanced = |pos| arm(pos, Balanced(UDirection::Y));
    graph
        .try_add_branch_region("a", balanced(south), balanced(south))
        .unwrap();
    // Only the hidden arm claims the whole corridor.
    assert!(matches!(
        graph.try_add_branch_region("b", arm(north, Extended(UDirection::Y)), balanced(north)),
        Err(BlockGraphError::InvalidAction(InvalidActionError::OverlappingBranchRegions { block, .. })) if block == IVec3::Y
    ));
    graph
        .try_add_branch_region("b", balanced(north), balanced(north))
        .unwrap();
    graph.set_shown_branch_arm("a", false).unwrap();
    assert!(matches!(
        graph.set_block_kind(south, rotation(Basis::X, Extended(UDirection::Y))),
        Err(BlockGraphError::BlockPositionOccupied(pos)) if pos == IVec3::Y
    ));
    graph.set_shown_branch_arm("b", false).unwrap();
    graph.validate_structure().unwrap();
}

#[test]
fn hierarchy_rotates_growth_and_reserves_corridors_before_flattening() {
    let source = "BLOG 1.0\nmodule Turn {\n0: XZZ [0,0,-1]\n1: rotate X balanced X [0,0,0]\n\
        2: ZXZ [0,0,1]\n0 -> 1\n1 -> 2\n}\nmodule main {\n\
        a: Turn @ [0,0,0] rotate Z 90\nb: Turn @ [0,2,0] rotate Z 270\n}";
    let graph = BlockGraph::from_text(source).unwrap();
    graph.validate().unwrap();
    #[cfg(feature = "serde")]
    {
        let snapshot = graph.source_snapshot();
        for wire in [
            postcard::from_bytes(&postcard::to_stdvec(&snapshot).unwrap()).unwrap(),
            serde_json::from_value(serde_json::to_value(&snapshot).unwrap()).unwrap(),
        ] {
            let restored = BlockGraph::from_source_snapshot(wire).unwrap();
            assert_eq!(restored.source_snapshot(), snapshot);
            restored.validate().unwrap();
        }
    }
    let flat = graph.flatten().unwrap();
    for pos in [IVec3::ZERO, 2 * IVec3::Y] {
        assert_eq!(
            flat.get_block(pos).unwrap().kind(),
            rotation(Basis::Z, GradualRotation::Balanced(UDirection::Y))
        );
    }
    assert_eq!(graph.instances.len(), 2);
    let blocked = source.replace("[0,2,0] rotate Z 270", "[1,1,0] rotate Z 180");
    assert!(
        BlockGraph::from_text(&blocked)
            .unwrap_err()
            .to_string()
            .contains("[0, 1, 0]")
    );
    let single = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: rotate X sequential +Y [0,0,0]\n\
        1: Port [0,0,-1]\n2: Port [0,0,2]\n0 -> -Z\n0 -> +Z",
    )
    .unwrap();
    for (turns, basis, growth) in [
        (1, Basis::Z, Direction::XMINUS),
        (2, Basis::X, Direction::YMINUS),
        (3, Basis::Z, Direction::XPLUS),
    ] {
        let rotated = single.rotate_about_origin(UDirection::Z, turns).unwrap();
        let block = rotated.get_block(IVec3::ZERO).unwrap();
        assert_eq!(
            block.kind(),
            rotation(basis, GradualRotation::Sequential(growth))
        );
        assert!(
            block
                .reserved_offsets()
                .contains(&(growth.to_ivec3() + IVec3::Z))
        );
    }
}

#[cfg(feature = "serde")]
#[test]
fn snapshots_preserve_old_displacements_and_check_new_axes() {
    for basis in [Basis::X, Basis::Z] {
        let old = PatchRotationKind::new(basis, glam::IVec2::NEG_X).unwrap();
        assert_eq!(
            postcard::to_stdvec(&old).unwrap(),
            postcard::to_stdvec(&(basis, glam::IVec2::NEG_X)).unwrap()
        );
        assert_eq!(
            serde_json::to_value(old).unwrap(),
            serde_json::json!({"basis":basis,"movement":[-1,0]})
        );
        let kind =
            PatchRotationKind::gradual(basis, GradualRotation::Balanced(UDirection::Y)).unwrap();
        assert_eq!(
            postcard::from_bytes::<PatchRotationKind>(&postcard::to_stdvec(&kind).unwrap())
                .unwrap(),
            kind
        );
        let mut fields = serde_json::to_value(kind).unwrap();
        assert_eq!(
            serde_json::from_value::<PatchRotationKind>(fields.clone()).unwrap(),
            kind
        );
        fields["gradual"]["Balanced"] = "Z".into();
        serde_json::from_value::<PatchRotationKind>(fields)
            .expect_err("temporal growth is invalid");
    }
}
