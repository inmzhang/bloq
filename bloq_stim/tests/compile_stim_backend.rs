use bloq_compile::{CompileConfig, CompileContext, validate_bloq_qubit_layout_for_source};
use bloq_graph::BlockGraph;
use bloq_ir::{Bloq, LevelPath, MemoryRoundTarget};
use bloq_stim::{
    BloqStimOptions, emit_bloq_stim, emit_bloq_stim_with, emit_bloq_stim_with_stim_noise,
};
use bloq_test::{
    CompileReadyCase, TestCaseError, TestFixture, compile_fixtures, select_test_cases_for_fixture,
};
use glam::ivec3;
use stim::{Circuit, CircuitItem, DemInstructionTarget, DemInstructionType, DemItem};

mod common;
use common::uniform_depolarizing;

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

    let noisy_stim_text = emit_bloq_stim_with_stim_noise(&artifacts.bloq, &uniform_depolarizing())
        .map_err(|error| format!("{}@d{distance}: emit noisy Stim: {error}", case.id()))?;
    let noisy_stim: Circuit = noisy_stim_text.parse().map_err(|error| {
        format!(
            "{}@d{distance}: parse noisy emitted Stim: {error}",
            case.id()
        )
    })?;
    validate_matchable_wall_dem(case, distance, &noisy_stim)?;
    let actual = common::graphlike_distance(&noisy_stim).map_err(|error| {
        format!(
            "{}@d{distance}: noisy Stim shortest_graphlike_error: {error}",
            case.id()
        )
    })?;
    // Distance preserving is the rule, not an invariant: the spatial Hadamard
    // wall trades it away, so the corpus supplies the weight each case must
    // show (`TestCase::expected_graphlike_distance`). The comparison stays an
    // equality — a wall case that silently improved has changed just as much as
    // one that regressed, and either way the frozen table is now a lie.
    let expected = usize::try_from(case.test_case.expected_graphlike_distance(distance))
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

fn backend_fixture_failures(
    fixture: TestFixture,
    distance: u32,
    seen: &mut std::collections::BTreeSet<String>,
) -> Vec<String> {
    let cases = match backend_integration_cases_for_fixture(fixture) {
        Ok(cases) if !cases.is_empty() => cases,
        Ok(_) => {
            return vec![format!(
                "{}@d{distance}: fixture selected no cases",
                fixture.id()
            )];
        }
        Err(error) => {
            return vec![format!(
                "{}@d{distance}: load fixture cases: {error}",
                fixture.id()
            )];
        }
    };
    let ctx = make_context(distance);
    let mut failures = Vec::new();
    for case in &cases {
        // The corpus merges fixture origins; each canonical case needs the
        // same layout, emission and distance checks only once per sweep.
        if seen.insert(case.id().to_string())
            && let Err(error) = validate_backend_case(case, distance, &ctx)
        {
            failures.push(error);
        }
    }
    failures
}

fn run_backend_fixtures(fixtures: impl IntoIterator<Item = TestFixture>, distance: u32) {
    let mut count = 0;
    let mut failures = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for fixture in fixtures {
        count += 1;
        failures.extend(backend_fixture_failures(fixture, distance, &mut seen));
    }

    assert!(count > 0, "backend fixture selection was empty");
    assert!(
        failures.is_empty(),
        "compile_stim_backend failures at d={distance}:\n{}",
        failures.join("\n")
    );
}

fn backend_integration_cases_for_fixture(
    fixture: TestFixture,
) -> Result<Vec<CompileReadyCase>, TestCaseError> {
    select_test_cases_for_fixture(fixture)?
        .into_iter()
        .map(CompileReadyCase::from_test_case)
        .collect()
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
    for graph in [graph.clone(), graph.flip_xz_basis().unwrap()] {
        // Counts are extra rounds before the compiler's closing readout round.
        for (distance, extra_rounds) in [(3, 0), (5, 0), (7, 0), (9, 0), (11, 1), (15, 2)] {
            let mut program = make_context(distance).compile(&graph).unwrap().bloq;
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
            let noisy: Circuit = emit_bloq_stim_with_stim_noise(&program, &uniform_depolarizing())
                .unwrap()
                .parse()
                .unwrap();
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
}

#[test]
fn all_clifford_fixtures_d3() {
    run_backend_fixtures(clifford_fixtures(), 3);
}

#[test]
fn aligned_temporal_hadamard_pads_live_neighbor() {
    let hadamard = "BLOG 1.0\n0: XZX [0,0,0]\n1: ZXZ [0,0,1]\n0 -H> +Z\n";
    let peer = "2: XZX [1,0,0]\n3: XZX [1,0,1]\n2 -> +Z\n";
    let compile = |source: &str| {
        bloq_compile::compile(&BlockGraph::from_blog_text(source).unwrap(), 3).unwrap()
    };
    let emit = |program: &Bloq, align| -> Circuit {
        emit_bloq_stim_with(program, &BloqStimOptions::new().with_align_moments(align))
            .unwrap()
            .parse()
            .unwrap()
    };
    let program = compile(&format!("{hadamard}{peer}"));
    let aligned = emit(&program, true);

    assert_eq!(
        aligned.num_measurements(),
        emit(&program, false).num_measurements() + 8,
        "one d3 memory round on the ordinary temporal seam"
    );
    let hadamard_only = compile(hadamard);
    assert_eq!(aligned.num_ticks(), emit(&hadamard_only, true).num_ticks());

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
    aligned.detector_error_model().unwrap();
}

#[test]
fn ghz_walks_emit_deterministic_aligned_stim() {
    for distance in [3, 5] {
        let ctx = make_context(distance);
        for case in backend_integration_cases_for_fixture(TestFixture::GHZSlideThenGlide).unwrap() {
            for program in [
                ctx.compile(&case.graph).unwrap().bloq,
                bloq_compile::compile_clifford_proxy(
                    CompileConfig::new(distance),
                    &case.graph,
                    &[],
                )
                .unwrap()
                .bloq,
            ] {
                let text =
                    emit_bloq_stim_with(&program, &BloqStimOptions::new().with_align_moments(true))
                        .unwrap();
                let aligned: Circuit = text.parse().unwrap();
                assert_eq!(
                    aligned.num_observables() as usize,
                    case.expected_observables().unwrap()
                );
                aligned.detector_error_model().unwrap();
            }
        }
    }
}

/// A memory experiment whose middle block walks by an explicit step word.
fn step_word_memory_stim(distance: u32, modifiers: &str) -> String {
    let blog = format!(
        "BLOG 1.0\n\
         0: ZXZ [0,0,0]\n\
         1: walk ZXZ [0,0,1] -> [0,1,2] {modifiers}\n\
         2: ZXZ [0,1,3]\n\
         [0,0,0] -> +Z\n\
         [0,1,2] -> +Z\n"
    );
    let graph = bloq_graph::parse_blog_to_graph(&blog).expect("valid BLOG");
    let program = make_context(distance)
        .compile(&graph)
        .expect("the walk compiles")
        .bloq;
    emit_bloq_stim(&program).expect("the program emits Stim")
}

/// Words of diagonal half steps with a head or a tail compile to
/// deterministic circuits, and a word that spells out the default compiles
/// to the default's circuit.
#[test]
fn explicit_step_words_emit_deterministic_memory_stim() {
    for distance in [3, 5] {
        let default = step_word_memory_stim(distance, "");
        for (modifiers, same_as_default) in [
            ("steps=[UR,UL]", true),
            ("steps=UR,UL,[UR,UL]", true),
            ("steps=UR,[UL,UR],UL", true),
            // At d = 3 the head and the tail are the whole walk and the
            // fill never repeats; at d = 5 it repeats once.
            ("steps=UR,UL,UR,UL,[UR,UL],UR,UL,UR,UL", true),
            ("steps=[UL,UR]", false),
            ("steps=UR,UR,[UL,UR],UL,UL", false),
            ("steps=UR,UR,DL,DL,[UR,UL]", false),
        ] {
            // That word takes 6 extra rounds, c = 6, and `c < d` refuses it
            // at d = 3 and d = 5.
            if modifiers == "steps=UR,UR,DL,DL,[UR,UL]" {
                walk_step_count(distance, (0, 1), modifiers).unwrap_err();
                continue;
            }
            let text = step_word_memory_stim(distance, modifiers);
            assert_eq!(text == default, same_as_default, "{modifiers} d{distance}");
            let circuit: Circuit = text.parse().unwrap();
            assert_eq!(circuit.num_observables(), 1, "{modifiers} d{distance}");
            circuit.detector_error_model().unwrap();
        }
    }
}

/// The step word `modifiers` of a walk in `+y`, turned to `movement` and
/// written back as BLOG.
fn turned_step_word(modifiers: &str, movement: (i32, i32)) -> String {
    let blog = format!("BLOG 1.0\n0: walk ZXZ [0,0,0] -> [0,1,1] {modifiers}\n");
    let graph = bloq_graph::parse_blog_to_graph(&blog).expect("valid BLOG");
    let Some(bloq_graph::BlockKind::Walking(kind)) =
        graph.get_block(ivec3(0, 0, 0)).map(bloq_graph::Block::kind)
    else {
        panic!("expected a walk");
    };
    let turned = kind
        .turned_to(glam::ivec2(movement.0, movement.1))
        .expect("a word turns by quarter turns");
    format!("steps={}", turned.steps())
}

/// A memory experiment whose middle block walks by a word with a head or a
/// tail, for a top boundary and a memory of either basis and every direction
/// of motion. Every detector and the observable must be deterministic.
#[test]
fn step_words_with_a_head_or_a_tail_emit_deterministic_memory_stim() {
    for distance in [3, 5] {
        let ctx = make_context(distance);
        // The word in `+y`.
        for modifiers in [
            "steps=UR,[UL,UR],UL",
            "steps=UL,UL,[UR,UL],UR,UR",
            "steps=UR,UL,UR,[UL,UR],UL,UR,UL",
        ] {
            for kind in ["ZXZ", "ZXX", "XZZ", "XZX"] {
                for (x, y) in [(0, 1), (0, -1), (1, 0), (-1, 0)] {
                    let word = turned_step_word(modifiers, (x, y));
                    let blog = format!(
                        "BLOG 1.0\n\
                         0: {kind} [0,0,0]\n\
                         1: walk {kind} [0,0,1] -> [{x},{y},2] {word}\n\
                         2: {kind} [{x},{y},3]\n\
                         [0,0,0] -> +Z\n\
                         [{x},{y},2] -> +Z\n"
                    );
                    let case = format!("{kind} ({x},{y}) {word} d{distance}");
                    let graph = bloq_graph::parse_blog_to_graph(&blog).expect(&case);
                    let program = ctx.compile(&graph).expect(&case).bloq;
                    let circuit: Circuit = emit_bloq_stim(&program).unwrap().parse().unwrap();
                    assert_eq!(circuit.num_observables(), 1, "{case}");
                    circuit.detector_error_model().expect(&case);
                }
            }
        }
    }
}

/// A memory experiment whose middle block walks in `+y` by the step word
/// `modifiers`, under uniform depolarizing noise.
fn noisy_step_word_memory_stim(distance: u32, kind: &str, modifiers: &str) -> String {
    let program = walk_memory_program(distance, kind, (0, 1), modifiers);
    emit_bloq_stim_with_stim_noise(&program, &uniform_depolarizing()).expect(modifiers)
}

/// A memory experiment whose middle block walks to the cell at `movement` by
/// the step word `modifiers`; `(0, 0)` is a walk in place.
fn walk_memory_program(distance: u32, kind: &str, movement: (i32, i32), modifiers: &str) -> Bloq {
    let (x, y) = movement;
    let blog = format!(
        "BLOG 1.0\n\
         0: {kind} [0,0,0]\n\
         1: walk {kind} [0,0,1] -> [{x},{y},2] {modifiers}\n\
         2: {kind} [{x},{y},3]\n\
         [0,0,0] -> +Z\n\
         [{x},{y},2] -> +Z\n"
    );
    let case = format!("{kind} ({x},{y}) {modifiers} d{distance}");
    let graph = bloq_graph::parse_blog_to_graph(&blog).expect(&case);
    make_context(distance).compile(&graph).expect(&case).bloq
}

/// The number of rounds the walk of [`walk_memory_program`] takes, or why
/// the word gives no walk at this distance.
fn walk_step_count(
    distance: u32,
    movement: (i32, i32),
    modifiers: &str,
) -> Result<u32, bloq_graph::StepWordError> {
    let (x, y) = movement;
    let blog = format!("BLOG 1.0\n0: walk ZXZ [0,0,0] -> [{x},{y},1] {modifiers}\n");
    let graph = bloq_graph::parse_blog_to_graph(&blog).expect("valid BLOG");
    let Some(bloq_graph::BlockKind::Walking(kind)) =
        graph.get_block(ivec3(0, 0, 0)).map(bloq_graph::Block::kind)
    else {
        panic!("expected a walk");
    };
    kind.step_count(distance)
}

/// The number of rounds the walk of [`walk_memory_program`] takes.
fn walk_rounds(distance: u32, movement: (i32, i32), modifiers: &str) -> u32 {
    let (x, y) = movement;
    let blog = format!("BLOG 1.0\n0: walk ZXZ [0,0,0] -> [{x},{y},1] {modifiers}\n");
    let graph = bloq_graph::parse_blog_to_graph(&blog).expect("valid BLOG");
    let Some(bloq_graph::BlockKind::Walking(kind)) =
        graph.get_block(ivec3(0, 0, 0)).map(bloq_graph::Block::kind)
    else {
        panic!("expected a walk");
    };
    kind.step_count(distance)
        .expect("the word ends at its cell")
}

/// The documented example words of diagonal half steps keep the code
/// distance between two cubes, for the X and the Z memory and a top boundary
/// of either basis: gliding and the slow slide in `2d + 2` rounds, and the
/// wiggle, a walk in place that is a memory (arXiv:2302.02192, section 5.4,
/// Fig. 16), in `d + 1` rounds.
fn assert_example_words_keep_the_distance(distance: u32) {
    let two_cells = 2 * distance + 2;
    for (name, movement, modifiers, rounds) in [
        ("gliding", (1, 1), "steps=[UR]", two_cells),
        ("slow slide", (0, 1), "steps=[UR,UL]", two_cells),
        ("wiggle", (0, 0), "steps=[UR,DL]", distance + 1),
        ("wiggle", (0, 0), "steps=[UL,DR]", distance + 1),
        ("wiggle", (0, 0), "", distance + 1),
    ] {
        assert_eq!(walk_rounds(distance, movement, modifiers), rounds, "{name}");
        for kind in ["ZXZ", "ZXX", "XZZ", "XZX"] {
            let case = format!("{name} {kind} {modifiers} d{distance}");
            let program = walk_memory_program(distance, kind, movement, modifiers);
            let quiet: Circuit = emit_bloq_stim(&program).expect(&case).parse().expect(&case);
            assert_eq!(quiet.num_observables(), 1, "{case}");
            quiet.detector_error_model().expect(&case);
            let noisy: Circuit = emit_bloq_stim_with_stim_noise(&program, &uniform_depolarizing())
                .expect(&case)
                .parse()
                .expect(&case);
            let measured = common::graphlike_distance(&noisy).expect(&case);
            assert_eq!(measured, distance as usize, "{case}");
        }
    }
}

#[test]
fn example_words_keep_the_distance_d3() {
    assert_example_words_keep_the_distance(3);
}

#[test]
fn example_words_keep_the_distance_d5() {
    assert_example_words_keep_the_distance(5);
}

/// A walk in place of `d + 1` rounds runs in the same two time layers as a
/// slow slide of `2d + 2` rounds, two cells away. Nothing pads the shorter
/// walk; the circuit is deterministic with and without aligned moments.
#[test]
fn a_walk_in_place_beside_a_longer_walk_emits_deterministic_stim() {
    let blog = "BLOG 1.0\n\
                0: ZXZ [0,0,0]\n\
                1: walk ZXZ [0,0,1] -> [0,0,2] steps=[UR,DL]\n\
                2: ZXZ [0,0,3]\n\
                3: ZXZ [2,0,0]\n\
                4: walk ZXZ [2,0,1] -> [2,1,2] steps=[UR,UL]\n\
                5: ZXZ [2,1,3]\n\
                [0,0,0] -> +Z\n\
                [0,0,2] -> +Z\n\
                [2,0,0] -> +Z\n\
                [2,1,2] -> +Z\n";
    let graph = bloq_graph::parse_blog_to_graph(blog).expect("valid BLOG");
    for distance in [3, 5] {
        let program = make_context(distance)
            .compile(&graph)
            .expect("both walks compile")
            .bloq;
        let rounds = |align| {
            let options = BloqStimOptions::new().with_align_moments(align);
            let circuit: Circuit = emit_bloq_stim_with(&program, &options)
                .expect("the program emits Stim")
                .parse()
                .unwrap();
            assert_eq!(circuit.num_observables(), 2, "d{distance}");
            circuit.detector_error_model().unwrap();
            circuit.num_measurements()
        };
        // Aligned emission moves moments; it adds no round to the wiggle.
        assert_eq!(rounds(true), rounds(false), "d{distance}");
    }
}

/// Each step word listed here keeps the code distance: the X and the Z
/// memory, with a top boundary of either basis. Each word is listed with
/// whether its circuit is its own or the one of the shorthand. The distance
/// is measured once for the shorthand and once for each circuit of its own;
/// a word with the circuit of the shorthand is only compared with it. The
/// fill of some words never repeats at d = 3.
fn assert_step_words_keep_the_distance(distance: u32) {
    const DIAGONAL: [(&str, bool); 7] = [
        ("steps=UR,[UL,UR],UL", false),
        ("steps=UR,UL,UR,UL,[UR,UL],UR,UL,UR,UL", false),
        ("steps=UR,UL,UR,[UL,UR],UL,UR,UL", false),
        ("steps=[UL,UR]", true),
        ("steps=UR,UR,[UL,UR],UL,UL", true),
        ("steps=UR,UR,DL,DL,[UR,UL]", true),
        ("steps=UL,UL,[UR,UL],UR,UR", true),
    ];
    let assert_distance = |text: &str, case: &str| {
        let noisy: Circuit = text.parse().expect(case);
        assert!(noisy.num_observables() > 0, "{case}: no observable");
        let measured = common::graphlike_distance(&noisy).expect(case);
        assert_eq!(measured, distance as usize, "{case}");
    };
    for kind in ["ZXZ", "ZXX", "XZZ", "XZX"] {
        for (shorthand, words) in [("", &DIAGONAL[..])] {
            let reference = noisy_step_word_memory_stim(distance, kind, shorthand);
            assert_distance(&reference, &format!("{kind} {shorthand} d{distance}"));
            for &(modifiers, own_circuit) in words {
                let case = format!("{kind} {modifiers} d{distance}");
                // `c = 6` for this word: refused at d = 3 and d = 5, where
                // `c < d` fails.
                if let Err(error) = walk_step_count(distance, (0, 1), modifiers) {
                    assert!(
                        matches!(error, bloq_graph::StepWordError::TooManyExtraRounds(_)),
                        "{case}: refused for another reason: {error}"
                    );
                    assert_eq!(modifiers, "steps=UR,UR,DL,DL,[UR,UL]", "{case}");
                    continue;
                }
                let text = noisy_step_word_memory_stim(distance, kind, modifiers);
                if own_circuit {
                    assert_ne!(text, reference, "{case}: the circuit of the shorthand");
                    assert_distance(&text, &case);
                } else {
                    assert_eq!(text, reference, "{case}: a circuit of its own");
                }
            }
        }
    }
}

#[test]
fn step_words_keep_the_distance_d3() {
    assert_step_words_keep_the_distance(3);
}

#[test]
fn step_words_keep_the_distance_d5() {
    assert_step_words_keep_the_distance(5);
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
            let noisy: Circuit = emit_bloq_stim_with_stim_noise(&bloq, &uniform_depolarizing())
                .expect("emit noisy Stim")
                .parse()
                .expect("parse noisy Stim");
            let actual = noisy
                .search_for_undetectable_logical_errors(3, 3, false, true)
                .expect("search")
                .len();
            let expected = case.test_case.expected_graphlike_distance(7) as usize;
            assert_eq!(actual, expected, "{}: measured {actual}", case.id());
            seen += 1;
        }
    }
    assert_eq!(seen, 9, "all representative wall profiles were measured");
}
// The data-driven suite also runs each fixture's `[open]` variant when that form is a
// compilable temporal-port graph; the ports compile to noiseless boundary MPPs,
// so the decoder distance still equals `d`. The two spatial Hadamard fixtures
// (`cz`, `spatial_hadamard`) are the exception in the other direction: the wall
// is not distance preserving, and they pin the measured weights the corpus
// carries instead.
