use bloq_compile::{
    CompileConfig, CompileContext, CompileError, validate_bloq_qubit_layout_for_source,
};
use bloq_graph::{Block, BlockGraph, BlockKind, CubeKind, Direction, Pipe};
use bloq_ir::{Bloq, LevelPath, MemoryRoundTarget};
use bloq_stim::{emit_bloq_stim, emit_bloq_stim_with_stim_noise};
use bloq_test::{
    CompileReadyCase, TestFixture, all_test_cases, compile_fixtures, select_test_cases_for_fixture,
};
use glam::{IVec3, ivec3};
use itertools::{Itertools, iproduct};
use stim::{Circuit, CircuitItem, DemInstructionTarget, DemInstructionType, DemItem};

mod common;
use common::{
    aligned_circuit, assert_five_slot_rounds, check_schedule, checked_noisy_circuit,
    physical_pairs, uniform_depolarizing,
};

fn make_context(distance: u32) -> CompileContext {
    CompileContext::new(CompileConfig::new(distance))
}

fn validate_backend_case(
    case: &CompileReadyCase,
    distance: u32,
    ctx: &CompileContext,
) -> Result<(), String> {
    let expected_observables = case
        .expected_observables()
        .map_err(|error| error.to_string())?;
    let artifacts = ctx
        .compile(&case.graph)
        .map_err(|error| format!("{}@d{distance}: compile graph: {error}", case.id()))?;
    validate_bloq_case(case, distance, &artifacts.bloq, expected_observables)?;
    let stim_text = emit_bloq_stim(&artifacts.bloq)
        .map_err(|error| format!("{}@d{distance}: emit Stim: {error}", case.id()))?;
    let stim: Circuit = stim_text
        .parse()
        .map_err(|error| format!("{}@d{distance}: parse emitted Stim: {error}", case.id()))?;

    let actual_observables = stim.num_observables() as usize;
    if actual_observables != expected_observables {
        return Err(format!(
            "{}@d{distance}: expected {} observables from Bloq Stim, got {actual_observables}",
            case.id(),
            expected_observables,
        ));
    }

    let noisy_stim = checked_noisy_circuit(&artifacts.bloq)
        .map_err(|error| format!("{}@d{distance}: {error}", case.id()))?;
    validate_matchable_wall_dem(case, distance, &noisy_stim)?;
    let actual = common::graphlike_distance(&noisy_stim).map_err(|error| {
        format!(
            "{}@d{distance}: noisy Stim shortest_graphlike_error: {error}",
            case.id()
        )
    })?;
    let expected = usize::try_from(distance)
        .map_err(|_| format!("{}@d{distance}: expected distance overflow", case.id()))?;
    if actual != expected {
        return Err(format!(
            "{}@d{distance}: expected noisy Stim distance {expected}, got {actual}",
            case.id()
        ));
    }
    Ok(())
}

fn validate_matchable_wall_dem(
    case: &CompileReadyCase,
    distance: u32,
    circuit: &Circuit,
) -> Result<(), String> {
    if !case.test_case.metadata.origins.iter().any(|origin| {
        matches!(
            origin.fixture,
            TestFixture::CZ | TestFixture::SpatialHadamard
        )
    }) {
        return Ok(());
    }

    let raw = circuit.detector_error_model().map_err(|error| {
        format!(
            "{}@d{distance}: derive spatial-Hadamard DEM: {error}",
            case.id()
        )
    })?;
    for item in raw.flattened() {
        let DemItem::Instruction(instruction) = item else {
            unreachable!("flattened DEM contains no repeat blocks")
        };
        if instruction.r#type() != DemInstructionType::Error {
            continue;
        }
        let degree = instruction
            .target_groups()
            .into_iter()
            .map(|group| {
                group
                    .into_iter()
                    .filter(|target| {
                        matches!(
                            target,
                            DemInstructionTarget::DemTarget(target)
                                if target.is_relative_detector_id()
                        )
                    })
                    .count()
            })
            .max()
            .unwrap_or(0);
        if degree > 4 {
            return Err(format!(
                "{}@d{distance}: spatial-Hadamard DEM contains a degree-{degree} fault",
                case.id()
            ));
        }
    }
    circuit
        .detector_error_model_with_options(true, false, false, 0.0, false, true)
        .map_err(|error| {
            format!(
                "{}@d{distance}: spatial-Hadamard DEM does not strictly decompose: {error}",
                case.id()
            )
        })?;
    Ok(())
}

fn validate_bloq_case(
    case: &CompileReadyCase,
    distance: u32,
    program: &Bloq,
    expected_observables: usize,
) -> Result<(), String> {
    validate_bloq_qubit_layout_for_source(program, &case.graph)
        .map_err(|error| format!("{}@d{distance}: validate qubit layout: {error}", case.id()))?;
    program.validate().map_err(|error| {
        format!(
            "{}@d{distance}: validate template instance refs: {error}",
            case.id()
        )
    })?;

    let actual_observables = observable_indices(program).len();
    if actual_observables != expected_observables {
        return Err(format!(
            "{}@d{distance}: expected {} observable indices in Bloq, got {actual_observables}",
            case.id(),
            expected_observables,
        ));
    }
    Ok(())
}

fn observable_indices(program: &Bloq) -> std::collections::BTreeSet<u32> {
    // Observables lower to standalone Observable nodes (IR spec §4); collect their
    // indices instead of the removed QuantumNode side table.
    let mut indices = std::collections::BTreeSet::new();
    for (_, node) in program.nodes() {
        if let Some(bloq_ir::ClassicalNode::Observable {
            index: Some(index), ..
        }) = node.try_classical()
        {
            indices.insert(*index);
        }
    }
    indices
}

fn run_backend_fixtures(fixtures: impl IntoIterator<Item = TestFixture>, distance: u32) {
    let requested = fixtures
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert!(!requested.is_empty());
    let mut missing = requested.clone();
    let mut failures = Vec::new();
    let ctx = make_context(distance);
    // A canonical case can cover multiple fixtures. Compile it once per distance.
    for case in all_test_cases().expect("build fixture corpus") {
        let origins = &case.metadata.origins;
        if !origins
            .iter()
            .any(|origin| requested.contains(&origin.fixture))
        {
            continue;
        }
        for origin in origins {
            missing.remove(&origin.fixture);
        }
        let ready = CompileReadyCase::from_test_case(case).expect("build selected case");
        if let Err(error) = validate_backend_case(&ready, distance, &ctx) {
            failures.push(error);
        }
    }
    assert!(missing.is_empty(), "fixtures without cases: {missing:?}");
    assert!(
        failures.is_empty(),
        "d={distance}:\n{}",
        failures.join("\n")
    );
}

fn clifford_fixtures() -> impl Iterator<Item = TestFixture> {
    compile_fixtures().iter().copied().filter(|fixture| {
        fixture.is_clifford() && !fixture.in_category(bloq_graph::GalleryCategory::Adaptive)
    })
}

#[test]
fn spatial_split_readout_padding_preserves_distance() {
    let graph = bloq_graph::BlockGraph::from_blog_text(
        "BLOG 1.0
module main {
  0: XXZ [0, 0, 0]
  1: ZXZ [-1, 0, 0]
  2: XZZ [0, 1, 0]
  3: ZXZ [1, 0, 0]
  4: X [1, 0, 1]
  0 -> 1
  0 -> 2
  0 -> 3
  3 -> 4
}",
    )
    .expect("minimal spatial-split graph parses")
    .flatten()
    .expect("minimal module flattens");
    // The unpadded d7 regression occurred before the closing round. At
    // d11 and d15 the readout needs one and two additional rounds respectively.
    let dual = graph.flip_xz_basis().unwrap();
    for (graph, distance, extra_rounds) in [
        (&graph, 7, 0),
        (&dual, 7, 0),
        (&graph, 11, 1),
        (&dual, 15, 2),
    ] {
        let mut program = make_context(distance).compile(graph).unwrap().bloq;
        if extra_rounds > 0 {
            let to = program.node_by_block(ivec3(1, 0, 1)).unwrap();
            let from = program.top().quantum_input(to).unwrap();
            program
                .insert_memory_rounds(
                    MemoryRoundTarget::Edge {
                        path: LevelPath::default(),
                        from,
                        to,
                    },
                    extra_rounds,
                )
                .unwrap();
            program.validate().unwrap();
        }
        let noisy = checked_noisy_circuit(&program).unwrap();
        // The only logical surface joins the left and upper arms through
        // the junction. Before the closing round, its d7 fault weight was 6.
        assert_eq!(noisy.num_observables(), 1);
        assert_eq!(
            common::graphlike_distance(&noisy).unwrap(),
            distance as usize,
            "spatial split followed by X/Z readout at d{distance} with {extra_rounds} extra rounds"
        );
    }
}

#[test]
fn physical_schedule_distinguishes_feedback_and_neighbor_pairs() {
    let coords = [glam::IVec2::ZERO, glam::IVec2::ONE, glam::ivec2(2, 0)];
    let check = |ops: &str| check_schedule(&ops.parse().unwrap(), &coords);
    check("M 0\nTICK\nCX rec[-1] 2 0 1").unwrap();
    assert!(check("M 0\nTICK\nCX rec[-1] 1 0 2").is_err());
    assert!(check("REPEAT 2 {\nCX 0 1\n}").is_err());
    assert!(check("M 0 1\nCX rec[-1] 0").is_err());
}

#[test]
fn all_clifford_fixtures_d3() {
    run_backend_fixtures(clifford_fixtures(), 3);
}

fn check_planar_rotation(ctx: &CompileContext, source: &str, layers: u64, observables: u64) {
    let graph = BlockGraph::from_blog_text(source).expect("parse planar rotation");
    let program = ctx
        .compile(&graph)
        .unwrap_or_else(|e| panic!("{source}: {e}"))
        .bloq;
    let aligned = aligned_circuit(&program);
    // Two port projections enclose d rounds of reset, interactions and readout.
    let d = ctx.config().code_distance();
    assert_eq!(
        aligned.num_ticks(),
        2 + u64::from(d) * (layers + 2),
        "{source}"
    );
    assert_eq!(aligned.num_observables(), observables, "{source}");
    assert_eq!(
        common::noisy_graphlike_distance(&program),
        d as usize,
        "{source}"
    );
}

#[test]
fn gradual_rotations_align_with_four_layer_memory_and_shared_corridors() {
    for (d, spec, z, rounds) in [
        (3, "Z balanced X", 2, 4),
        (5, "X sequential -Y", 3, 12),
        (5, "Z extended X", 2, 6),
        (7, "X balanced Y", 2, 10),
    ] {
        let mut source = format!(
            "BLOG 1.0\n0: Port [0,0,0]\n1: rotate {spec} [0,0,1]\n2: Port [0,0,{z}]\n\
             0 -> 1\n1 -> 2\n3: Port [4,0,0]\n4: ZXZ [4,0,1] height={}d\n\
             5: Port [4,0,{z}]\n3 -> 4\n4 -> 5\n",
            z - 1
        );
        let shared = spec.contains("balanced");
        if shared {
            let (x, y) = if spec.ends_with('X') { (2, 0) } else { (0, 2) };
            source.push_str(&format!(
                "6: Port [{x},{y},0]\n7: rotate {spec} [{x},{y},1]\n8: Port [{x},{y},2]\n\
                 6 -> 7\n7 -> 8\n"
            ));
        }
        let graph = BlockGraph::from_blog_text(&source).unwrap();
        let program = make_context(d).compile_and_validate(&graph).unwrap().bloq;
        validate_bloq_qubit_layout_for_source(&program, &graph).unwrap();
        let rotation = program.node_by_block(IVec3::Z).unwrap();
        let timeline = program[rotation].expect_quantum().timeline.as_ref();
        if z == 3 {
            assert_eq!(timeline.unwrap().layer_round_ends, [d + 1, 2 * d + 2]);
        } else {
            assert!(timeline.is_none());
        }
        // The shorter memory rounds must fit inside the six-layer clock,
        // including on both sides of the sequential timeline cut.
        let aligned = aligned_circuit(&program);
        assert_eq!(aligned.num_ticks(), 2 + 8 * rounds, "{source}");
        assert_eq!(aligned.num_observables(), if shared { 6 } else { 4 });
        assert_eq!(common::noisy_graphlike_distance(&program), d as usize);
    }
}

#[test]
fn gradual_rotations_compose_with_temporal_realignments() {
    use bloq_circuit::Chunk;
    use bloq_stim::StimFlowVerifier;

    for (d, spec, z, input, output) in [
        (3, "X sequential -X", 3, "->", "-H>"),
        (5, "Z balanced Y", 2, "-H>", "->"),
        (7, "X extended X", 2, "-H>", "-H>"),
    ] {
        let mut source = format!(
            "BLOG 1.0\n0: Port [0,0,0]\n1: rotate {spec} [0,0,1]\n\
             2: Port [0,0,{z}]\n0 {input} 1\n1 {output} 2"
        );
        if spec.contains("balanced") {
            source.push_str(
                "\n3: Port [0,2,0]\n4: rotate X balanced Y [0,2,1]\n\
                             5: Port [0,2,2]\n3 -> 4\n4 -H> 5",
            );
        }
        let graph = BlockGraph::from_blog_text(&source).unwrap();
        let program = make_context(d).compile_and_validate(&graph).unwrap().bloq;
        // Verify the original signed boundary checks of the rotation, the
        // temporal realignment and both MPP projections before stitching.
        for (_, template) in program.templates().iter() {
            Chunk {
                circuit: template.circuit.clone(),
                flows: template.boundary_flows.clone(),
            }
            .verify_flows(None, None)
            .unwrap();
        }
        assert_eq!(
            aligned_circuit(&program).num_observables(),
            if spec.contains("balanced") { 4 } else { 2 }
        );
        common::assert_graphlike_distance(&checked_noisy_circuit(&program).unwrap(), d);
    }

    // Also compose a gradual rotation directly between regular cubes.
    let sandwiched = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: Port [0,0,0]\n1: XZZ [0,0,1]\n2: rotate X balanced Y [0,0,2]\n\
         3: XZZ [0,0,3]\n4: Port [0,0,4]\n0 -> 1\n1 -> 2\n2 -H> 3\n3 -> 4",
    )
    .unwrap();
    let program = make_context(5)
        .compile_and_validate(&sandwiched)
        .unwrap()
        .bloq;
    for (_, template) in program.templates().iter() {
        Chunk {
            circuit: template.circuit.clone(),
            flows: template.boundary_flows.clone(),
        }
        .verify_flows(None, None)
        .unwrap();
    }
    common::assert_graphlike_distance(&checked_noisy_circuit(&program).unwrap(), 5);
}

#[test]
fn planar_rotation_distance_and_schedule_across_spatial_faces() {
    let (x, y) = (IVec3::X, IVec3::Y);
    for (d, input, output, layers) in [
        (3, "->", "->", 4),
        (5, "->", "->", 4),
        (3, "-H>", "->", 5),
        (3, "->", "-H>", 5),
        (3, "-H>", "-H>", 5),
    ] {
        let ctx = make_context(d);
        // Exercise both bases for straight and turning paths in all four quadrants.
        let paths = [(1, 1, x, x), (-1, 1, x, y), (-1, -1, y, y), (1, -1, y, x)];
        for (basis, (dx, dy, a, b)) in iproduct!(["X", "Z"], paths) {
            let end = ivec3(dx, dy, 0);
            let source = format!(
                "BLOG 1.0\n0: Port {} role=input\n1: rotate {basis} [0,0,0] -> {end}\n\
                 2: Port {} role=output\n0 {input} 1\n1 {output} 2",
                -end * a,
                end + end * b
            );
            check_planar_rotation(&ctx, &source, layers, 2);
        }
    }
}

#[test]
fn planar_rotation_shares_the_schedule_of_its_component() {
    let start = "BLOG 1.0\n0: Port [-1,0,0] role=input\n1: rotate Z [0,0,0] -> [1,1,0]";
    for d in [3, 5] {
        let ctx = make_context(d);
        for (y, layers) in [(2, 4), (0, 6)] {
            let joined = format!(
                "{start}\n2: rotate X [2,1,0] -> [3,{y},0]\n3: Port [4,{y},0] role=output\n\
                 0 -> 1\n1 -> 2\n2 -> 3"
            );
            check_planar_rotation(&ctx, &joined, layers, 2);
            if y == 2 {
                // The first rotation sets the sweep even across a plain pipe.
                check_planar_rotation(&ctx, &joined.replace("2 -> 3", "2 -H> 3"), 5, 2);
            }
        }
    }
    let junction = format!(
        "{start}\n2: ZZX [2,1,0]\n3: Port [3,1,0] role=output\n4: Port [2,2,0] role=output\n\
         0 -> 1\n1 -> 2\n2 -> 3\n2 -> 4"
    );
    let ctx = make_context(3);
    check_planar_rotation(&ctx, &junction, 5, 3);
    // Meet two walls at a junction on the rotation's far corner.
    let walls = format!(
        "{start}\n2: XXZ [2,1,0]\n3: Port [3,1,0] role=output\n4: Port [2,2,0] role=output\n\
         0 -> 1\n1 -H> 2\n2 -> 3\n2 -H> 4"
    );
    check_planar_rotation(&ctx, &walls, 5, 3);
}

/// Check the directed physical interactions in every round of a d=5 wall.
/// Record-controlled corrections share the readout tick and are not gates here.
fn assert_wall_slots(
    graph: &BlockGraph,
    transform: impl Fn([i32; 2]) -> [i32; 2],
    expected: &[(u32, [i32; 2], [i32; 2])],
) {
    let program = make_context(5)
        .compile_and_validate(graph)
        .expect("valid d=5 wall")
        .bloq;
    let coords = program.sorted_layout_coords().expect("wall layout");
    let circuit = aligned_circuit(&program);
    assert_five_slot_rounds(&circuit, 5);
    let mut slots = std::collections::HashMap::<_, usize>::new();
    let mut slot = 0;
    for item in &circuit {
        let CircuitItem::Instruction(op) = item else {
            unreachable!("flat circuit")
        };
        match op.name() {
            "R" | "RX" => slot = 0,
            "TICK" => slot += 1,
            "CX" | "CZ" => {
                for pair in physical_pairs(&op) {
                    let [a, b] = pair.map(|q| {
                        coords[q.qubit_value().expect("physical gate") as usize].to_array()
                    });
                    *slots.entry((slot, a, b)).or_default() += 1;
                }
            }
            _ => {}
        }
    }
    for &(slot, control, target) in expected {
        let gate = (slot, transform(control), transform(target));
        assert_eq!(slots.get(&gate), Some(&5), "missing interaction {gate:?}");
    }
}

#[test]
fn straight_walls_measure_full_meters_first_on_both_axes() {
    for (axis, basis) in iproduct!(["x", "y"], ["zxz", "xzx"]) {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../docs/_static/constructions/spatial-hadamard-{axis}-{basis}.blog"
        ));
        let graph = BlockGraph::load(path).expect("straight wall fixture");
        let reflected = (axis == "x") != (basis == "zxz");
        let bulk = |slot, anc, data| {
            if reflected {
                (slot, data, anc)
            } else {
                (slot, anc, data)
            }
        };
        let transform = |[x, y]: [i32; 2]| {
            let y = if reflected { 10 - y } else { y };
            if axis == "x" { [x, y] } else { [y, x] }
        };
        assert_wall_slots(
            &graph,
            transform,
            &[
                // The ordinary sweeps start at opposite corners in slot 2.
                bulk(2, [4, 4], [3, 5]),
                bulk(5, [4, 4], [5, 3]),
                bulk(2, [16, 4], [17, 3]),
                bulk(5, [16, 4], [15, 5]),
                // Full meter: south, north, then both arms drive the link.
                (1, [10, 4], [9, 3]),
                (1, [12, 4], [13, 3]),
                (2, [10, 4], [9, 5]),
                (2, [12, 4], [13, 5]),
                (3, [10, 4], [11, 3]),
                (5, [12, 4], [11, 3]),
                // The star link controls both arms, beginning on the right.
                (1, [11, 5], [12, 6]),
                (2, [11, 5], [10, 6]),
                (4, [11, 5], [12, 6]),
                (5, [11, 5], [10, 6]),
                // The two shortened arms visit data together.
                (4, [10, 10], [9, 9]),
                (4, [12, 10], [13, 9]),
            ],
        );
    }
}

#[test]
fn shared_xxz_corner_staggers_meters_and_straddles_the_data_visits() {
    for sign in [1, -1] {
        let graph = mixed_wall_elbow(sign, sign, false, [-1, 1], 0);
        let transform = |[x, y]: [i32; 2]| if sign == 1 { [x, y] } else { [10 - y, 10 - x] };
        assert_wall_slots(
            &graph,
            transform,
            &[
                // On either side of the hub diagonal the middle visits skip
                // a different slot.
                (3, [6, 6], [7, 5]),
                (4, [3, 7], [4, 6]),
                // Only the horizontal hub arm reaches the common site second.
                (1, [10, 8], [9, 9]),
                (2, [8, 10], [9, 9]),
                (3, [10, 10], [9, 11]),
                (3, [12, 10], [11, 9]),
                (4, [10, 10], [9, 9]),
                (4, [12, 10], [13, 9]),
                (4, [10, 12], [9, 13]),
                (5, [10, 12], [9, 11]),
                (5, [10, 10], [11, 9]),
            ],
        );
    }
}

#[test]
fn aligned_temporal_hadamard_pads_live_neighbor() {
    let hadamard = "BLOG 1.0\n0: XZX [0,0,0]\n1: ZXZ [0,0,1]\n0 -H> +Z\n";
    let peer = "2: XZX [1,0,0]\n3: XZX [1,0,1]\n2 -> +Z\n";
    let compile = |source: &str| {
        bloq_compile::compile(&BlockGraph::from_blog_text(source).unwrap(), 3).unwrap()
    };
    let program = compile(&format!("{hadamard}{peer}"));
    let aligned = aligned_circuit(&program);
    let plain: Circuit = emit_bloq_stim(&program).unwrap().parse().unwrap();

    assert_eq!(
        aligned.num_measurements(),
        plain.num_measurements() + 8,
        "one d3 memory round on the ordinary temporal seam"
    );
    let hadamard_only = compile(hadamard);
    assert_eq!(
        aligned.num_ticks(),
        aligned_circuit(&hadamard_only).num_ticks()
    );

    let coords = program.sorted_layout_coords().unwrap();
    let hadamard_max_x = hadamard_only
        .sorted_layout_coords()
        .unwrap()
        .last()
        .unwrap()
        .x;
    let instructions: Vec<_> = (&aligned)
        .into_iter()
        .map(|item| match item {
            CircuitItem::Instruction(instruction) => instruction,
            CircuitItem::RepeatBlock(_) => panic!("aligned circuit is flat"),
        })
        .collect();
    let moments: Vec<_> = instructions.split(|op| op.name() == "TICK").collect();
    let transition = moments
        .iter()
        .position(|moment| moment.iter().any(|op| op.name() == "H"))
        .expect("the transversal Hadamard identifies the realignment");
    let shared = moments[transition - 5..transition]
        .iter()
        .chain(std::iter::once(&moments[transition + 1]));
    for (moment, gate) in shared.zip(["R", "CX", "CX", "CX", "CX", "M"]) {
        let targets = moment
            .iter()
            .filter(|op| op.name().starts_with(gate))
            .flat_map(stim::CircuitInstruction::targets)
            .filter_map(|target| target.qubit_value())
            .map(|qubit| coords[qubit as usize].x);
        let (left, right): (Vec<_>, Vec<_>) = targets.partition(|&x| x <= hadamard_max_x);
        assert!(
            !left.is_empty() && !right.is_empty(),
            "both patches share {gate}"
        );
    }
}

#[test]
fn ghz_walks_emit_deterministic_aligned_stim() {
    let graph = bloq_graph::GalleryItem::GHZSlideThenGlide.build();
    let expected = graph.stabilizers().unwrap().len();
    let native = make_context(3).compile(&graph).unwrap().bloq;
    let proxy = bloq_compile::compile_clifford_proxy(CompileConfig::new(3), &graph, &[])
        .unwrap()
        .bloq;
    for program in [native, proxy] {
        assert_eq!(
            aligned_circuit(&program).num_observables() as usize,
            expected
        );
    }
}

#[test]
#[ignore = "slow d5 Stim corpus distance sweep; run via just test-full"]
fn all_clifford_fixtures_d5() {
    run_backend_fixtures(clifford_fixtures(), 5);
}

// d7 emits the largest physical circuits and runs a full Stim distance search.
#[test]
#[ignore = "slow d7 stim distance search; run with --run-ignored all"]
fn all_clifford_fixtures_d7() {
    run_backend_fixtures(clifford_fixtures(), 7);
}

#[test]
#[ignore = "slow d9 spatial-Hadamard distance search"]
fn spatial_hadamard_graphlike_distance_d9() {
    run_backend_fixtures([TestFixture::CZ, TestFixture::SpatialHadamard], 9);
}

#[test]
#[ignore = "slow d7 undetectable-logical-error search; run with --run-ignored all"]
fn spatial_hadamard_undetectable_distance_d7() {
    let ctx = make_context(7);
    let mut seen = 0;
    for fixture in [TestFixture::CZ, TestFixture::SpatialHadamard] {
        for case in select_test_cases_for_fixture(fixture).expect("fixture cases") {
            if !matches!(
                case.id(),
                "cz[fill:0]"
                    | "cz[fill:1]"
                    | "cz[fill:0][rotate:Y:2]"
                    | "cz[fill:0][rotate:Z:1]"
                    | "cz[fill:0][rotate:Z:3]"
                    | "spatial_hadamard[base]"
                    | "spatial_hadamard[base][rotate:Y:2]"
                    | "spatial_hadamard[base][rotate:Z:1]"
                    | "spatial_hadamard[base][rotate:Z:3]"
            ) {
                continue;
            }
            let case = CompileReadyCase::from_test_case(case).expect("selected wall case builds");
            let bloq = ctx.compile(&case.graph).expect("compile").bloq;
            let noisy = checked_noisy_circuit(&bloq).unwrap();
            let actual = noisy
                .search_for_undetectable_logical_errors(3, 3, false, true)
                .expect("search")
                .len();
            assert_eq!(actual, 7, "{}: measured {actual}", case.id());
            seen += 1;
        }
    }
    assert_eq!(seen, 9, "all representative wall profiles were measured");
}

fn add_arm(graph: &mut BlockGraph, pos: IVec3, kind: CubeKind, pipe: Pipe, dz: i32) {
    let port = pos + IVec3::Z * dz;
    graph.add_block(Block::new(pos, BlockKind::Cube(kind)));
    graph.add_pipe(pipe);
    graph.add_block(Block::new(port, BlockKind::Port));
    graph.add_pipe(Pipe::new(port.min(pos), Direction::ZPLUS));
}

fn mixed_wall_elbow(sx: i32, sy: i32, z: bool, ports: [i32; 2], gap: i32) -> BlockGraph {
    let (hub, x, y) = if z {
        (CubeKind::ZZX, CubeKind::ZXZ, CubeKind::XZZ)
    } else {
        (CubeKind::XXZ, CubeKind::XZX, CubeKind::ZXX)
    };
    let mut graph = BlockGraph::new();
    let mut corner = IVec3::ZERO;
    graph.add_block(Block::new(corner, BlockKind::Cube(hub)));
    for _ in 0..gap {
        let next = corner + IVec3::X * sx;
        graph.add_block(Block::new(next, BlockKind::Cube(hub)));
        graph.add_pipe(Pipe::new(corner.min(next), Direction::XPLUS));
        corner = next;
    }
    let x_pos = corner + IVec3::X * sx;
    let y_pos = IVec3::Y * sy;
    let x_pipe = Pipe::new(x_pos.min(corner), Direction::XPLUS).with_hadamard();
    let y_pipe = Pipe::new(y_pos.min(IVec3::ZERO), Direction::YPLUS).with_hadamard();
    add_arm(&mut graph, x_pos, x, x_pipe, ports[0]);
    add_arm(&mut graph, y_pos, y, y_pipe, ports[1]);
    graph
}

fn assert_wall_distance(program: &Bloq, observables: u64, distance: u32) {
    let noisy = checked_noisy_circuit(program).expect("valid wall schedule");
    assert_eq!(noisy.num_observables(), observables);
    common::assert_graphlike_distance(&noisy, distance);
}

fn check_wall(graph: &BlockGraph, distance: u32, observables: u64) {
    let program = make_context(distance)
        .compile_and_validate(graph)
        .unwrap_or_else(|e| panic!("wall at d={distance}: {e}"))
        .bloq;
    assert_five_slot_rounds(&aligned_circuit(&program), distance);
    assert_wall_distance(&program, observables, distance);
}

/// A third, ordinary arm lets the logical surfaces use one or both walls.
#[test]
fn mixed_wall_elbows_and_three_arm_junctions() {
    for (sx, sy, z) in iproduct!([-1, 1], [-1, 1], [false, true]) {
        let mut graph = mixed_wall_elbow(sx, sy, z, [1, 1], 0);
        check_wall(&graph, 3, 2);
        let third = ivec3(-sx, 0, 0);
        let kind = if z { CubeKind::XZX } else { CubeKind::ZXZ };
        let pipe = Pipe::new(third.min(IVec3::ZERO), Direction::XPLUS);
        add_arm(&mut graph, third, kind, pipe, 1);
        check_wall(&graph, 3, 3);
    }
}

#[test]
fn separated_walls_keep_the_intervening_cubes_in_sync() {
    for (gap, ports) in [(1, [-1, -1]), (4, [-1, 1]), (4, [1, -1])] {
        check_wall(&mixed_wall_elbow(-1, 1, false, ports, gap), 3, 2);
    }
}

/// Flip just one parity meter's Z readout. Compare detector coordinates because
/// flattening a repeat can change the order in which detectors are emitted.
fn link_readout_fault(program: &Bloq, link: [i32; 2], round: usize) -> (Vec<[f64; 2]>, Vec<usize>) {
    let qubit = program
        .sorted_layout_coords()
        .expect("wall layout")
        .iter()
        .position(|q| q.to_array() == link)
        .expect("parity meter in the layout") as u32;
    let circuit: Circuit = emit_bloq_stim(program)
        .expect("emit wall")
        .parse()
        .expect("parse wall");
    let mut circuit = circuit.flattened();
    let index = (&circuit)
        .into_iter()
        .positions(|item| {
            matches!(item, CircuitItem::Instruction(op)
            if op.name() == "M" && op.targets().contains(&qubit.into()))
        })
        .nth(round)
        .expect("link readout in the requested round");
    // The DEM rules out random checks. A unit-probability fault then has
    // exactly one detector and observable signature.
    circuit.detector_error_model().expect("deterministic wall");
    let fault = stim::CircuitInstruction::new(stim::Gate::X_ERROR, [qubit], [1.0], "")
        .expect("single link fault");
    circuit
        .insert(index as isize, fault)
        .expect("insert link fault");
    let coords = circuit
        .get_detector_coordinates(None)
        .expect("detector coordinates");
    let (checks, logicals) = circuit
        .compile_detector_sampler()
        .sample_separate_observables(1);
    let mut detectors: Vec<[f64; 2]> = checks
        .iter()
        .positions(|&flipped| flipped)
        .map(|i| {
            coords[&(i as u64)]
                .as_slice()
                .try_into()
                .expect("2D detector")
        })
        .collect();
    detectors.sort_by(|a, b| a.partial_cmp(b).expect("finite detector coordinates"));
    (
        detectors,
        logicals.iter().positions(|&flipped| flipped).collect(),
    )
}

#[test]
fn reflected_zzx_elbow_propagates_a_link_flip_across_pipes() {
    // The +Y pipe's X byproduct reaches the -X pipe's CZ at (1,5).
    // Omitting Z on the shared corner (0,6) makes its comparisons random.
    let graph = mixed_wall_elbow(-1, 1, true, [-1, 1], 0);
    let program = make_context(3).compile_and_validate(&graph).unwrap().bloq;
    assert_eq!(
        link_readout_fault(&program, [3, 7], 0),
        (vec![[5.0, 7.0]], vec![0])
    );
    assert_eq!(
        link_readout_fault(&program, [3, 7], 2),
        (vec![[-1.0, 5.0]], vec![])
    );
}

#[test]
fn wall_link_flip_inside_a_repeat_survives_storage_and_flattening() {
    let graph = wall_network("guarded-elbow");
    let guarded = make_context(5).compile_and_validate(&graph).unwrap().bloq;
    let mut elbow = guarded
        .pin_membership(&[("walls".into(), true)].into())
        .unwrap();
    let emit =
        |program: &Bloq| emit_bloq_stim_with_stim_noise(program, &uniform_depolarizing()).unwrap();
    let text = emit(&elbow);
    assert!(emit_bloq_stim(&elbow).unwrap().contains("REPEAT"));
    assert_eq!(emit(&Bloq::from_text(&elbow.to_text()).unwrap()), text);
    assert_eq!(emit(&Bloq::from_binary(&elbow.to_binary()).unwrap()), text);
    // The +Y link touches the shared corner and the next check on its own wall.
    let expected = (vec![[11.0, 9.0], [17.0, 11.0]], vec![]);
    assert_eq!(link_readout_fault(&elbow, [15, 11], 2), expected);
    elbow.flatten().unwrap();
    elbow.validate().unwrap();
    assert_eq!(link_readout_fault(&elbow, [15, 11], 2), expected);
}

#[test]
fn four_wall_pipes_need_space_between_opposite_rims() {
    for z in [false, true] {
        let mut graph = mixed_wall_elbow(1, 1, z, [1, 1], 0);
        let x = if z { CubeKind::ZXZ } else { CubeKind::XZX };
        let y = if z { CubeKind::XZZ } else { CubeKind::ZXX };
        for (pos, axis, kind) in [
            (-IVec3::X, Direction::XPLUS, x),
            (-IVec3::Y, Direction::YPLUS, y),
        ] {
            add_arm(
                &mut graph,
                pos,
                kind,
                Pipe::new(pos, axis).with_hadamard(),
                1,
            );
        }
        assert!(matches!(
            make_context(3).compile_and_validate(&graph),
            Err(CompileError::SpatialHadamardCornerConflict { .. })
        ));
        for d in [5, 7] {
            check_wall(&graph, d, 4);
        }
    }
}

fn wall_network(name: &str) -> BlockGraph {
    let dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../bloq_test/assets/spatial_walls");
    BlockGraph::load(dir.join(format!("{name}.blog"))).expect("valid spatial wall fixture")
}

#[test]
fn all_hadamard_ring_is_rejected_before_stim_emission() {
    let graph = wall_network("ring");
    graph.validate().unwrap();
    for result in [
        make_context(3).compile_and_validate(&graph),
        bloq_compile::compile_clifford_proxy(CompileConfig::new(3), &graph, &[]),
    ] {
        assert!(matches!(
            result,
            Err(CompileError::SpatialHadamardRing { .. })
        ));
    }
}

#[test]
fn wall_turns_and_mixed_loops_preserve_distance() {
    // The open U shares a four-arm check. The mixed loop closes through plain pipes.
    for (name, observables) in [("elbow", 2), ("open-u", 2), ("mixed-loop", 3)] {
        let graph = wall_network(name);
        graph.validate().unwrap();
        for d in [3, 5] {
            check_wall(&graph, d, observables);
            let proxy = bloq_compile::compile_clifford_proxy(CompileConfig::new(d), &graph, &[])
                .unwrap()
                .bloq;
            assert_wall_distance(&proxy, observables, d);
        }
    }
}

// This open U has two flagged corners on opposite diagonals. Change
// the basis of cube 1 and toggle its two incident pipes to remove both.
#[test]
fn moving_hadamards_through_a_turn_unblocks_the_sweep() {
    let source = r"BLOG 1.0
module main {
  out p: data = 5
  out q: data = 6
  0: ZXZ [0,0,1]
  1: ZZX [-1,0,1]
  2: XXZ [-1,1,1]
  3: ZZX [0,1,1]
  4: XZX [1,1,1]
  5: Port [0,0,2]
  6: Port [1,1,2]
  1 -H> 0
  1 -H> 2
  2 -H> 3
  3 -> 4
  0 -> 5
  4 -> 6
}";
    let original = BlockGraph::from_blog_text(source).unwrap();
    let moved = source.replace("1: ZZX", "1: XXZ").replace("1 -H>", "1 ->");
    let simplified = BlockGraph::from_blog_text(&moved).unwrap();
    for d in [3, 5] {
        assert!(matches!(
            make_context(d).compile_and_validate(&original),
            Err(CompileError::SpatialHadamardCornerConflict { .. })
        ));
        let program = make_context(d)
            .compile_and_validate(&simplified)
            .unwrap()
            .bloq;
        assert_five_slot_rounds(&aligned_circuit(&program), d);
        assert_wall_distance(&program, 2, d);
    }
}

// Plain arms can meet a wall several turns from a port. The second path
// has two flags sharing a datum on the rising diagonal.
#[test]
fn wall_sweep_through_ordinary_turns() {
    for source in [
        r"BLOG 1.0
module main {
  out p: data = 4
  out q: data = 5
  0: XZX [-1,0,1]
  1: ZZX [0,0,1]
  2: ZZX [1,0,1]
  3: XZZ [1,1,1]
  4: Port [-1,0,2]
  5: Port [1,1,2]
  0 -> 1
  1 -> 2
  2 -H> 3
  0 -> 4
  3 -> 5
}",
        r"BLOG 1.0
module main {
  out p6: data = 7
  out p8: data = 9
  0: ZZX [0,0,1]
  1: XXZ [1,0,1]
  2: ZZX [0,1,1]
  3: ZZX [1,1,1]
  4: ZZX [0,2,1]
  5: ZZX [1,2,1]
  6: XZX [-1,0,1]
  7: Port [-1,0,2]
  8: XZX [2,2,1]
  9: Port [2,2,2]
  0 -H> 1
  1 -H> 3
  2 -> 3
  2 -> 4
  4 -> 5
  6 -> 0
  6 -> 7
  5 -> 8
  8 -> 9
}",
    ] {
        let graph = BlockGraph::from_blog_text(source).unwrap();
        check_wall(&graph, 3, 2);
    }
}
