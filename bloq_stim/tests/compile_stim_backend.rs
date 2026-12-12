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
fn spatial_y_uses_static_z_outer_boundary_and_strict_dem() {
    let graph = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: Port [0,0,0]\n1: XZX [0,0,1]\n2: Y [1,0,1]\n0 -> +Z\n1 -> 2\n",
    )
    .unwrap();
    let program = make_context(5).compile_and_validate(&graph).unwrap().bloq;
    assert_eq!(program.sorted_layout_coords().unwrap().len(), 99);
    let circuit: Circuit = emit_bloq_stim_with_stim_noise(&program, &uniform_depolarizing())
        .unwrap()
        .parse()
        .unwrap();
    // Every extension X check, including the far boundary checks, is read in round zero.
    let coords = program.sorted_layout_coords().unwrap();
    let mut opening_x = 0;
    for item in &circuit.flattened() {
        let CircuitItem::Instruction(op) = item else {
            unreachable!()
        };
        if op.name() == "MY" {
            break;
        }
        if op.name() == "MX" {
            opening_x += op
                .targets()
                .iter()
                .filter(|target| {
                    let q = coords[target.qubit_value().unwrap() as usize];
                    q.x > 10 && q.x < 20 && q.x % 2 == 0 && (q.x + q.y) % 4 == 0
                })
                .count();
        }
    }
    assert_eq!(opening_x, 10);
    circuit
        .detector_error_model_with_options(true, false, false, 0.0, false, true)
        .unwrap();
    assert_eq!(common::graphlike_distance(&circuit).unwrap(), 5);
}

#[test]
fn spatial_y_gateway_uses_all_my_and_round_zero_z_checks() {
    let blog = "BLOG 1.0\nmodule main {\n  in q_in: data = 0\n  out q_out: data = 2\n  0: Port [0,0,0] <In>\n  1: XZX [0,0,1]\n  2: Port [0,0,2] <Out>\n  3: Y [1,0,1]\n  0 -> +Z\n  1 -> +Z\n  1 -> +X\n  feedback Z 2\n}\n";
    let graph = BlockGraph::from_blog_text(blog).unwrap();
    for d in [3u32, 5, 7] {
        let program = make_context(d).compile_and_validate(&graph).unwrap().bloq;
        let coords = program.sorted_layout_coords().unwrap();
        let circuit: Circuit = emit_bloq_stim(&program).unwrap().parse().unwrap();
        let flat = circuit.flattened();
        let mut meas_meta: Vec<(usize, String, i32, i32)> = Vec::new();
        let mut obs0_recs = std::collections::BTreeSet::new();
        let mut round = 0usize;
        let mut saw_meas_in_round = false;
        for item in &flat {
            let CircuitItem::Instruction(op) = item else {
                unreachable!()
            };
            match op.name() {
                "TICK" => {
                    if saw_meas_in_round {
                        round += 1;
                        saw_meas_in_round = false;
                    }
                }
                "M" | "MX" | "MY" | "MZ" => {
                    saw_meas_in_round = true;
                    for target in op.targets() {
                        let q = coords[target.qubit_value().unwrap() as usize];
                        meas_meta.push((round, op.name().to_string(), q.x, q.y));
                    }
                }
                "MPP" => {
                    let n = op.target_groups().len();
                    for _ in 0..n {
                        meas_meta.push((round, "MPP".to_string(), -1, -1));
                    }
                }
                "OBSERVABLE_INCLUDE" if op.gate_args().first().copied() == Some(0.0) => {
                    for target in op.targets() {
                        if target.is_measurement_record_target() {
                            let idx = (meas_meta.len() as i32 + target.value()) as usize;
                            if !obs0_recs.insert(idx) {
                                obs0_recs.remove(&idx);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        let my_count = obs0_recs
            .iter()
            .filter(|&&idx| meas_meta[idx].1 == "MY")
            .count();
        assert_eq!(
            my_count, d as usize,
            "d={d}: expected all d MY readouts in L0"
        );
        // Every Z-check measurement (host M or seam M on even x <= 2*d)
        // participating in L0 must come from Round 0.
        let seam_check_x = 2 * d as i32;
        for &idx in &obs0_recs {
            let (r, ref nm, x, y) = meas_meta[idx];
            let is_z_check = nm == "M" && x % 2 == 0 && y % 2 == 0 && x <= seam_check_x;
            if is_z_check {
                assert_eq!(
                    r, 0,
                    "d={d}: Z check ({x},{y}) taken in round {r} instead of 0"
                );
            }
        }
    }
}

#[test]
fn straight_wall_alternates_flagged_and_parity_meter_checks() {
    let graph = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: Port [0,0,0]\n1: ZXZ [0,0,1]\n2: XZX [1,0,1]\n3: Port [1,0,0]\n0 -> +Z\n1 -H> 2\n3 -> +Z\n",
    ).unwrap();
    let program = make_context(3).compile(&graph).unwrap().bloq;
    let coords = program.sorted_layout_coords().unwrap();
    let circuit: Circuit = emit_bloq_stim_with_stim_noise(&program, &uniform_depolarizing())
        .unwrap()
        .parse()
        .unwrap();
    let mut flagged_gates = 0;
    let mut parity_gates = 0;
    let mut flags = [0; 2];
    for item in &circuit.flattened() {
        let CircuitItem::Instruction(op) = item else {
            unreachable!("flat circuit")
        };
        if op.name() == "DEPOLARIZE2" {
            for target in op.targets() {
                let q = coords[target.qubit_value().unwrap() as usize];
                if matches!(q.x, 6 | 8) {
                    match q.y {
                        2 => flagged_gates += 1,
                        4 => parity_gates += 1,
                        _ => {}
                    }
                }
            }
        }
        if op.name() == "DETECTOR" && op.targets().len() == 1 {
            match op.gate_args() {
                [6.0, 2.0] => flags[0] += 1,
                [8.0, 2.0] => flags[1] += 1,
                _ => {}
            }
        }
    }
    assert_eq!((flagged_gates, parity_gates), (3 * 8, 3 * 6));
    assert_eq!(flags, [3, 3]);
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

/// Uniform noise puts DEPOLARIZE2 after each physical two-qubit gate.
fn max_two_qubit_slots_between_readouts(circuit: &Circuit) -> usize {
    let mut slots = 0;
    let mut max_slots = 0;
    let mut counted_tick = false;
    for item in &circuit.flattened() {
        let CircuitItem::Instruction(op) = item else {
            unreachable!("flattened circuit")
        };
        match op.name() {
            "DEPOLARIZE2" if !counted_tick => {
                slots += 1;
                max_slots = max_slots.max(slots);
                counted_tick = true;
            }
            "TICK" => counted_tick = false,
            "M" | "MX" | "MY" => slots = 0,
            _ => {}
        }
    }
    max_slots
}

fn assert_spatial_y_schedule(blog: &str, ticks: [u64; 4]) {
    let graph = BlockGraph::from_blog_text(blog).expect("valid spatial Y test graph");
    for (d, ticks) in [3, 5, 7, 9].into_iter().zip(ticks) {
        let artifacts = make_context(d)
            .compile(&graph)
            .expect("compile supported spatial Y layout");
        let circuit: Circuit =
            emit_bloq_stim_with_stim_noise(&artifacts.bloq, &uniform_depolarizing())
                .expect("emit noisy Stim circuit")
                .parse()
                .expect("parse emitted circuit");
        assert_eq!(circuit.num_ticks(), ticks, "{blog} at d={d}");
        assert_eq!(
            max_two_qubit_slots_between_readouts(&circuit),
            5,
            "{blog} at d={d}"
        );
        circuit
            .detector_error_model_with_options(true, false, false, 0.0, false, true)
            .expect("decompose without remnant edges");
        assert_eq!(
            common::graphlike_distance(&circuit).expect("find a graphlike logical error"),
            d as usize,
            "{blog} at d={d}"
        );
    }
}

fn diagonal_circuit(blog: &str, d: u32, extra_ticks: u64) -> Circuit {
    let graph = BlockGraph::from_blog_text(blog).expect("parse diagonal fixture");
    let program = CompileContext::new(CompileConfig::new(d).with_diagonal_clock(true))
        .compile_and_validate(&graph)
        .expect("compile with diagonal clock")
        .bloq;
    validate_bloq_qubit_layout_for_source(&program, &graph).expect("check physical layout");
    let coords = program
        .sorted_layout_coords()
        .expect("read layout coordinates");
    let circuit: Circuit = emit_bloq_stim_with_stim_noise(&program, &uniform_depolarizing())
        .expect("emit noisy Stim")
        .parse()
        .expect("parse noisy Stim");
    assert_eq!(circuit.num_ticks(), 6 * u64::from(d) + extra_ticks);
    let strict = circuit
        .detector_error_model_with_options(true, false, false, 0.0, false, true)
        .expect("decompose without remnant edges");
    assert_eq!(
        strict
            .shortest_graphlike_error(false)
            .expect("find graphlike logical error")
            .len(),
        d as usize
    );

    // Use the noise targets to exclude virtual Pauli-frame updates.
    let mut busy = std::collections::HashSet::new();
    for item in &circuit.flattened() {
        let CircuitItem::Instruction(op) = item else {
            unreachable!()
        };
        match op.name() {
            "TICK" => busy.clear(),
            "DEPOLARIZE2" | "R" | "RX" | "RY" | "M" | "MX" | "MY" => {
                let targets = op.targets();
                for t in targets {
                    assert!(
                        busy.insert(t.qubit_value().expect("physical target")),
                        "collision on {t:?}"
                    );
                }
                if op.name() == "DEPOLARIZE2" {
                    for pair in targets.as_chunks::<2>().0 {
                        let [a, b] =
                            pair.map(|t| coords[t.qubit_value().expect("physical pair") as usize]);
                        assert_eq!(((a.x - b.x).abs(), (a.y - b.y).abs()), (1, 1));
                    }
                }
            }
            _ => {}
        }
    }
    circuit
}

#[test]
fn diagonal_hadamard_and_regular_elbows_preserve_distance_and_cadence() {
    let pipe = "BLOG 1.0\n0: Port [0,0,0]\n1: ZXZ [0,0,1]\n2: XZX [1,0,1]\n3: Port [1,0,2]\n0 -> +Z\n1 -H> 2\n2 -> +Z";
    for d in [3, 5] {
        let circuit = diagonal_circuit(pipe, d, 8);
        assert_eq!(common::graphlike_distance(&circuit).unwrap(), d as usize);
        let mut times = std::collections::BTreeMap::new();
        let mut tick = 0;
        for item in &circuit.flattened() {
            let CircuitItem::Instruction(op) = item else {
                unreachable!()
            };
            match op.name() {
                "TICK" => tick += 1,
                "DEPOLARIZE2" => {
                    for pair in op.targets().as_chunks::<2>().0 {
                        let key = pair.map(|t| t.qubit_value().unwrap());
                        times.entry(key).or_insert_with(Vec::new).push(tick);
                    }
                }
                _ => {}
            }
        }
        for ticks in times.values() {
            assert_eq!(ticks.len(), d as usize);
            assert!(ticks.windows(2).all(|w| w[1] - w[0] == 6));
        }
        for (center, x, y, link, extra) in [
            ("XXZ", "XZX", "ZXX", "-H>", 8),
            ("ZZX", "ZXZ", "XZZ", "-H>", 8),
            ("XXZ", "ZXZ", "XZZ", "->", 4),
            ("ZZX", "XZX", "ZXX", "->", 4),
        ] {
            let blog = format!(
                "BLOG 1.0\n0: Port [1,0,0]\n1: {x} [1,0,1]\n2: {center} [0,0,1]\n3: {y} [0,1,1]\n4: Port [0,1,2]\n0 -> +Z\n2 {link} 1\n2 {link} 3\n3 -> +Z"
            );
            let circuit = diagonal_circuit(&blog, d, extra);
            assert_eq!(common::graphlike_distance(&circuit).unwrap(), d as usize);
        }
    }
}

#[test]
fn diagonal_opposed_y_retires_both_faces_without_collisions() {
    // Strict decomposed distance alone does not certify raw distance.
    let opposed = "BLOG 1.0\n0: Y [0,0,0]\n1: XZX [1,0,0]\n2: Y [2,0,0]\n0 -> +X\n1 -> +X";
    let transverse = "BLOG 1.0\n0: Y [0,-1,0]\n1: XXZ [0,0,0]\n2: Y [0,1,0]\n3: ZXZ [1,0,0]\n4: Port [1,0,1]\n0 -> +Y\n1 -> +Y\n1 -> +X\n3 -> +Z";
    for d in [3, 5, 7] {
        for (blog, extra) in [(opposed, 7), (transverse, 8)] {
            let circuit = diagonal_circuit(blog, d, extra);
            let mut retired = 0;
            for item in &circuit.flattened() {
                let CircuitItem::Instruction(op) = item else {
                    unreachable!()
                };
                if op.name() == "MY" {
                    retired += op.targets().len();
                }
            }
            assert_eq!(retired, 2 * d as usize);
        }
    }
}

#[test]
fn single_spatial_y_cap_preserves_five_slot_schedule() {
    for (kind, axis) in [("XZX", "X"), ("ZXZ", "X"), ("ZXX", "Y"), ("XZZ", "Y")] {
        for sign in ["+", "-"] {
            let offset = i32::from(sign == "-");
            let (x, y, cap_x, cap_y) = if axis == "X" {
                (offset, 0, 1 - offset, 0)
            } else {
                (0, offset, 0, 1 - offset)
            };
            let feedback = if kind == "ZXX" || (kind == "XZX" && sign == "+") {
                "feedback Z 2"
            } else {
                ""
            };
            let blog = format!(
                r"BLOG 1.0
module main {{
    in q_in: data = 0
    out q_out: data = 2
    0: Port [{x},{y},0] <In>
    1: {kind} [{x},{y},1]
    2: Port [{x},{y},2] <Out>
    3: Y [{cap_x},{cap_y},1]
    0 -> +Z
    1 -> +Z
    1 -> {sign}{axis}
    {feedback}
}}"
            );
            assert_spatial_y_schedule(&blog, [23, 37, 51, 65]);
        }
    }
}

#[test]
fn opposed_spatial_y_retires_one_site_per_face_per_round() {
    let graph = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: Y [0,0,0]\n1: XZX [1,0,0]\n2: Y [2,0,0]\n0 -> +X\n1 -> +X",
    )
    .unwrap();
    let program = make_context(7).compile_and_validate(&graph).unwrap().bloq;
    let coords = program.sorted_layout_coords().unwrap();
    let circuit: Circuit = emit_bloq_stim_with_stim_noise(&program, &uniform_depolarizing())
        .unwrap()
        .parse()
        .unwrap();
    let mut retired = vec![Vec::new(); 7];
    let mut tick = 0;
    for item in &circuit.flattened() {
        let CircuitItem::Instruction(op) = item else {
            unreachable!()
        };
        match op.name() {
            "TICK" => tick += 1,
            "RY" => panic!("both caps must retire by measurement"),
            "MY" => {
                assert_eq!(tick % 7, 6);
                for target in op.targets() {
                    let q = coords[target.qubit_value().unwrap() as usize];
                    retired[tick / 7].push((q.x, q.y));
                }
            }
            _ => {}
        }
    }
    for (t, sites) in (0..7).zip(&mut retired) {
        sites.sort_unstable();
        assert_eq!(sites.as_slice(), [(15, 1 + 2 * t), (31, 13 - 2 * t)]);
    }
}

#[test]
fn closed_spatial_y_preserves_five_slot_schedule() {
    for kind in ["XZX", "ZXZ"] {
        let blog =
            format!("BLOG 1.0\n0: Y [0,0,0]\n1: {kind} [1,0,0]\n2: Y [2,0,0]\n0 -> +X\n1 -> +X");
        assert_spatial_y_schedule(&blog, [21, 35, 49, 63]);
    }
    let interop = "BLOG 1.0\n0: Y [0,0,0]\n1: XZX [0,0,1]\n2: Y [1,0,1]\n0 -> +Z\n1 -> +X";
    assert_spatial_y_schedule(interop, [41, 61, 81, 101]);
}

#[test]
fn perpendicular_spatial_y_caps_report_the_host_cube() {
    for height in ["", " height=d/2"] {
        let blog = format!(
            "BLOG 1.0\n0: Y [0,0,0]\n1: XXZ [1,0,0]{height}\n2: Y [1,1,0]\n0 -> +X\n1 -> +Y"
        );
        let graph = BlockGraph::from_blog_text(&blog).unwrap();
        assert!(matches!(
            make_context(5).compile(&graph),
            Err(bloq_compile::CompileError::PerpendicularSpatialYCaps { pos }) if pos == ivec3(1, 0, 0)
        ));
    }
}

#[test]
fn unsupported_spatial_y_mixed_components_are_rejected_early() {
    let cases = [
        // Collinear direct spatial Hadamard wall + spatial Y cap on one host.
        (
            "collinear_h_y_direct",
            "BLOG 1.0\n0: XZX [0,0,0]\n1: XZX [0,0,1]\n2: Y [1,0,1]\n3: Y [0,0,2]\n4: ZXZ [-1,0,1]\n0 -> +Z\n1 -> +Z\n4 -H> 1\n1 -> +X\n",
            Some(ivec3(0, 0, 1)),
        ),
        // Separated collinear spatial Hadamard wall + regular intermediary + spatial Y cap.
        (
            "collinear_h_y_separated",
            "BLOG 1.0\n0: XZX [0,0,0]\n1: XZX [0,0,1]\n2: Y [1,0,1]\n3: Y [0,0,2]\n4: XZX [-1,0,1]\n5: ZXZ [-2,0,1]\n0 -> +Z\n1 -> +Z\n5 -H> 4\n4 -> 1\n1 -> +X\n",
            Some(ivec3(0, 0, 1)),
        ),
        // Perpendicular spatial Hadamard wall + spatial Y cap on one host.
        (
            "perpendicular_h_y",
            "BLOG 1.0\n0: ZZX [0,0,0]\n1: Y [1,0,0]\n2: XZZ [0,1,0]\n0 -H> +Y\n0 -> +X\n",
            Some(ivec3(0, 0, 0)),
        ),
        // Two cubes in one spatial component whose perpendicular cap rims intersect on one cube.
        (
            "perpendicular_rim_intersection",
            "BLOG 1.0\n0: XXZ [0,0,0]\n1: Y [1,0,0]\n2: XXZ [0,1,0]\n3: Y [0,2,0]\n4: ZXZ [-1,0,0]\n5: Port [-1,0,1]\n0 -> +X\n0 -> +Y\n2 -> +Y\n0 -> -X\n4 -> +Z\n",
            None,
        ),
    ];
    for (name, blog, expected_host) in cases {
        let graph = BlockGraph::from_blog_text(blog).expect(name);
        for d in [3, 5] {
            let err = make_context(d)
                .compile_and_validate(&graph)
                .expect_err(&format!("{name} at d={d} must be rejected"));
            assert!(
                matches!(
                    err,
                    bloq_compile::CompileError::UnsupportedSpatialYHost { pos, .. }
                        if expected_host.is_none_or(|h| pos == h)
                ),
                "{name} at d={d} returned unexpected error: {err:?}"
            );
        }
    }
}

#[test]
fn spatial_y_multi_arm_and_spatial_cube_topologies_preserve_five_slot_distance() {
    let cases = [
        (
            "regular_chain_y_minus_x",
            "BLOG 1.0\n0: Y [0,0,0]\n1: XZX [1,0,0]\n2: XZX [2,0,0]\n3: Port [1,0,1]\n4: Port [2,0,1]\n0 -> +X\n1 -> +X\n1 -> +Z\n2 -> +Z\n",
        ),
        (
            "regular_chain_y_plus_x",
            "BLOG 1.0\n0: XZX [0,0,0]\n1: XZX [1,0,0]\n2: Y [2,0,0]\n3: Port [0,0,1]\n4: Port [1,0,1]\n0 -> +X\n1 -> +X\n0 -> +Z\n1 -> +Z\n",
        ),
        (
            "regular_chain_2y_ends",
            "BLOG 1.0\n0: Y [0,0,0]\n1: XZX [1,0,0]\n2: XZX [2,0,0]\n3: Y [3,0,0]\n4: Port [1,0,1]\n5: Port [2,0,1]\n0 -> +X\n1 -> +X\n2 -> +X\n1 -> +Z\n2 -> +Z\n",
        ),
        (
            "xxz_1sy_minus_x_plus_x_arm",
            "BLOG 1.0\n0: Y [-1,0,0]\n1: XXZ [0,0,0]\n2: ZXZ [1,0,0]\n3: Port [1,0,1]\n0 -> +X\n1 -> +X\n2 -> +Z\n",
        ),
        (
            "xxz_1sy_minus_x_plus_y_arm",
            "BLOG 1.0\n0: Y [-1,0,0]\n1: XXZ [0,0,0]\n2: XZZ [0,1,0]\n3: Port [0,1,1]\n0 -> +X\n1 -> +Y\n2 -> +Z\n",
        ),
        (
            "xxz_1sy_plus_x_plus_y_arm_corner",
            "BLOG 1.0\n0: Y [1,0,0]\n1: XXZ [0,0,0]\n2: XZZ [0,1,0]\n3: Port [0,1,1]\n1 -> +X\n1 -> +Y\n2 -> +Z\n",
        ),
        (
            "xxz_1sy_minus_x_minus_y_arm_corner",
            "BLOG 1.0\n0: Y [-1,0,0]\n1: XXZ [0,0,0]\n2: XZZ [0,-1,0]\n3: Port [0,-1,1]\n0 -> +X\n1 -> -Y\n2 -> +Z\n",
        ),
        (
            "xxz_2sy_xzz_plus_y",
            "BLOG 1.0\n0: Y [-1,0,0]\n1: XXZ [0,0,0]\n2: Y [1,0,0]\n3: XZZ [0,1,0]\n4: Port [0,1,1]\n0 -> +X\n1 -> +X\n1 -> +Y\n3 -> +Z\n",
        ),
        (
            "zzx_2sy_zxx_plus_y",
            "BLOG 1.0\n0: Y [-1,0,0]\n1: ZZX [0,0,0]\n2: Y [1,0,0]\n3: ZXX [0,1,0]\n4: Port [0,1,1]\n0 -> +X\n1 -> +X\n1 -> +Y\n3 -> +Z\n",
        ),
        (
            "xxz_2sy_2arm_cross",
            "BLOG 1.0\n0: Y [-1,0,0]\n1: XXZ [0,0,0]\n2: Y [1,0,0]\n3: XZZ [0,1,0]\n4: XZZ [0,-1,0]\n5: Port [0,1,1]\n6: Port [0,-1,1]\n0 -> +X\n1 -> +X\n1 -> +Y\n1 -> -Y\n3 -> +Z\n4 -> +Z\n",
        ),
        (
            "xxz_1sy_3arm_cross",
            "BLOG 1.0\n0: Y [1,0,0]\n1: XXZ [0,0,0]\n2: ZXZ [-1,0,0]\n3: XZZ [0,1,0]\n4: XZZ [0,-1,0]\n5: Port [-1,0,1]\n6: Port [0,1,1]\n7: Port [0,-1,1]\n1 -> +X\n1 -> -X\n1 -> +Y\n1 -> -Y\n2 -> +Z\n3 -> +Z\n4 -> +Z\n",
        ),
        (
            "zzx_2sy_y_axis_x_arm",
            "BLOG 1.0\n0: Y [0,-1,0]\n1: ZZX [0,0,0]\n2: Y [0,1,0]\n3: XZX [1,0,0]\n4: Port [1,0,1]\n0 -> +Y\n1 -> +Y\n1 -> +X\n3 -> +Z\n",
        ),
        (
            "xxz_2sy_y_axis_x_arm",
            "BLOG 1.0\n0: Y [0,-1,0]\n1: XXZ [0,0,0]\n2: Y [0,1,0]\n3: ZXZ [1,0,0]\n4: Port [1,0,1]\n0 -> +Y\n1 -> +Y\n1 -> +X\n3 -> +Z\n",
        ),
        (
            "two_spatial_cubes_2y_ends",
            "BLOG 1.0\n0: Y [-1,0,0]\n1: XXZ [0,0,0]\n2: XXZ [1,0,0]\n3: Y [2,0,0]\n4: XZZ [0,1,0]\n5: XZZ [1,1,0]\n6: Port [0,1,1]\n7: Port [1,1,1]\n0 -> +X\n1 -> +X\n2 -> +X\n1 -> +Y\n2 -> +Y\n4 -> +Z\n5 -> +Z\n",
        ),
        (
            "xzx_minus_x_temporal_y_interop",
            "BLOG 1.0\n0: Port [0,0,-1]\n1: XZX [0,0,0]\n2: Port [0,0,1]\n3: Y [-1,0,0]\n0 -> +Z\n1 -> +Z\n1 -> -X\n",
        ),
        (
            "zxx_plus_y_temporal_y_interop",
            "BLOG 1.0\n0: Port [0,0,-1]\n1: ZXX [0,0,0]\n2: Port [0,0,1]\n3: Y [0,1,0]\n0 -> +Z\n1 -> +Z\n1 -> +Y\n",
        ),
    ];
    let noise = uniform_depolarizing();
    for (name, blog) in cases {
        let base = BlockGraph::from_blog_text(blog).expect(name);
        let filled = base.filled_graphs().expect(name);
        assert!(!filled.is_empty(), "{name} must produce at least one fill");
        for d in [3u32, 5, 7] {
            let ctx = make_context(d);
            for (fill_idx, graph) in filled.iter().enumerate() {
                let bloq = ctx
                    .compile_and_validate(graph)
                    .unwrap_or_else(|e| {
                        panic!("{name} fill={fill_idx} d={d} compile failed: {e:?}")
                    })
                    .bloq;
                let circuit: Circuit = emit_bloq_stim_with_stim_noise(&bloq, &noise)
                    .unwrap_or_else(|e| panic!("{name} fill={fill_idx} d={d} emit failed: {e:?}"))
                    .parse()
                    .unwrap();
                assert_eq!(
                    max_two_qubit_slots_between_readouts(&circuit),
                    5,
                    "{name} fill={fill_idx} d={d}"
                );
                circuit
                    .detector_error_model_with_options(true, false, false, 0.0, false, true)
                    .unwrap_or_else(|e| panic!("{name} fill={fill_idx} d={d} DEM failed: {e:?}"));
                assert_eq!(
                    common::graphlike_distance(&circuit).expect("find a graphlike logical error"),
                    d as usize,
                    "{name} fill={fill_idx} d={d}"
                );
            }
        }
    }
}

#[test]
fn non_d_spatial_y_heights_are_rejected_early() {
    for (height, top_z) in [
        ("height=d/2", 2),
        ("height=d-1", 2),
        ("height=d+1", 2),
        ("height=d+2", 2),
        ("height=2d", 3),
    ] {
        let open_s = (
            format!(
                "BLOG 1.0\n0: Port [0,0,0]\n1: XZX [0,0,1] {height}\n2: Port [0,0,{top_z}]\n3: Y [1,0,1]\n0 -> +Z\n1 -> +Z\n1 -> +X\n"
            ),
            ivec3(0, 0, 1),
        );
        let opposed = (
            format!(
                "BLOG 1.0\n0: Y [0,0,0]\n1: XZX [1,0,0] {height}\n2: Y [2,0,0]\n0 -> +X\n1 -> +X\n"
            ),
            ivec3(1, 0, 0),
        );
        for (blog, expected_host) in [open_s, opposed] {
            let graph = BlockGraph::from_blog_text(&blog).unwrap();
            for d in [3, 5, 7] {
                let err = make_context(d)
                    .compile_and_validate(&graph)
                    .expect_err(&format!("{height} at d={d} must be rejected"));
                assert!(
                    matches!(
                        err,
                        bloq_compile::CompileError::UnsupportedSpatialYHost { pos, .. } if pos == expected_host
                    ),
                    "{height} at d={d} returned unexpected error: {err:?}"
                );
            }
        }
    }
}

#[test]
fn config_spatial_y_cap_width_matches_expected_graphlike_distance() {
    let graph = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: Y [0,0,0]\n1: XZX [1,0,0]\n2: Y [2,0,0]\n0 -> +X\n1 -> +X\n",
    )
    .unwrap();
    let d = 5u32;
    let noise = stim::noise::UniformDepolarizing::new(1e-3).unwrap();
    let default_text = emit_bloq_stim_with_stim_noise(
        &CompileContext::new(CompileConfig::new(d))
            .compile_and_validate(&graph)
            .unwrap()
            .bloq,
        &noise,
    )
    .unwrap();
    for w in 2..=d + 1 {
        let cfg = CompileConfig::new(d).with_spatial_y_cap_width(w).unwrap();
        let program = CompileContext::new(cfg)
            .compile_and_validate(&graph)
            .unwrap()
            .bloq;
        let text = emit_bloq_stim_with_stim_noise(&program, &noise).unwrap();
        if w == d {
            assert_eq!(
                text, default_text,
                "width == d must be byte-identical to default"
            );
        }
        let circuit: Circuit = text.parse().unwrap();
        circuit
            .detector_error_model_with_options(true, false, false, 0.0, false, true)
            .expect("strict remnant-free DEM");
        let dist = common::graphlike_distance(&circuit).unwrap();
        assert_eq!(dist, w.min(d) as usize, "d={d} w={w}");
    }
}

#[test]
fn opt_in_y_readout_ceil_padding_preserves_equal_depth_closed_s() {
    let baseline = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: XZX [0,0,-1]\n1: XZX [0,0,0]\n2: Y [1,0,0]\n3: Y [0,0,1]\n0 -> +Z\n1 -> +Z\n1 -> +X\n",
    )
    .unwrap();
    let equal_depth = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: XZX [0,0,-1] height=d-1\n1: XZX [0,0,0]\n2: Y [1,0,0]\n3: Y [0,0,1]\n0 -> +Z\n1 -> +Z\n1 -> +X\n",
    )
    .unwrap();
    let noise = stim::noise::UniformDepolarizing::new(1e-3).unwrap();
    for (d, expected_ticks) in [(3, 59u64), (5, 91u64), (7, 123u64)] {
        let base_prog = CompileContext::new(CompileConfig::new(d))
            .compile_and_validate(&baseline)
            .unwrap()
            .bloq;
        let opt_cfg = CompileConfig::new(d).with_y_readout_ceil_padding(true);
        let opt_prog = CompileContext::new(opt_cfg)
            .compile_and_validate(&equal_depth)
            .unwrap()
            .bloq;
        let base_circ: Circuit = emit_bloq_stim_with_stim_noise(&base_prog, &noise)
            .unwrap()
            .parse()
            .unwrap();
        let opt_circ: Circuit = emit_bloq_stim_with_stim_noise(&opt_prog, &noise)
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(base_circ.num_ticks(), expected_ticks, "baseline d={d}");
        assert_eq!(
            opt_circ.num_ticks(),
            expected_ticks,
            "equal-depth ceil d={d}"
        );
        opt_circ
            .detector_error_model_with_options(true, false, false, 0.0, false, true)
            .expect("strict remnant-free DEM");
        assert_eq!(common::graphlike_distance(&opt_circ).unwrap(), d as usize);
    }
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

fn mixed_wall_elbow(sx: i32, sy: i32, z: bool, ports: [i32; 2], gap: i32) -> BlockGraph {
    use bloq_graph::{Block, BlockKind, CubeKind, Direction, Pipe};
    let (hub, x, y) = if z {
        (CubeKind::ZZX, CubeKind::ZXZ, CubeKind::XZZ)
    } else {
        (CubeKind::XXZ, CubeKind::XZX, CubeKind::ZXX)
    };
    let mut graph = BlockGraph::new();
    let x_hub = ivec3(gap * sx, 0, 0);
    let x_pos = x_hub + ivec3(sx, 0, 0);
    let y_pos = ivec3(0, sy, 0);
    for (pos, kind) in [(ivec3(0, 0, 0), hub), (x_pos, x), (y_pos, y)] {
        graph.add_block(Block::new(pos, BlockKind::Cube(kind)));
    }
    for step in 1..=gap {
        let along = ivec3(step * sx, 0, 0);
        graph.add_block(Block::new(along, BlockKind::Cube(hub)));
        let start = if sx < 0 {
            along
        } else {
            along - ivec3(1, 0, 0)
        };
        graph.add_pipe(Pipe::new(start, Direction::XPLUS));
    }
    for (pos, dz) in [x_pos, y_pos].into_iter().zip(ports) {
        let terminal = pos + ivec3(0, 0, dz);
        graph.add_block(Block::new(terminal, BlockKind::Port));
        graph.add_pipe(Pipe::new(
            if dz < 0 { terminal } else { pos },
            Direction::ZPLUS,
        ));
    }
    graph.add_pipe(Pipe::new(if sx < 0 { x_pos } else { x_hub }, Direction::XPLUS).with_hadamard());
    graph.add_pipe(
        Pipe::new(
            if sy < 0 { y_pos } else { ivec3(0, 0, 0) },
            Direction::YPLUS,
        )
        .with_hadamard(),
    );
    graph
}

/// Check the authored pipes before the instance merger can hide serialization.
fn assert_shared_wall_clock(program: &Bloq, pipe_count: usize) {
    use bloq_circuit::Op;
    let component = program
        .nodes()
        .filter_map(|(_, node)| node.try_quantum())
        .find(|node| {
            node.instances
                .iter()
                .filter(|i| matches!(i.provenance, bloq_ir::InstanceProvenance::Pipe { .. }))
                .count()
                == pipe_count
        })
        .expect("all physical wall pipes in one quantum node");
    let mut used = std::collections::HashSet::new();
    for instance in &component.instances {
        let circuit = &program.templates()[instance.template_id].circuit;
        let per_pipe = matches!(
            instance.provenance,
            bloq_ir::InstanceProvenance::Pipe { .. }
        );
        let mut slots = std::collections::BTreeSet::new();
        let mut moment = 0;
        for op in circuit
            .body(circuit.entry_body())
            .expect("entry body")
            .ops()
        {
            match op {
                Op::Tick => {
                    moment += 1;
                    if moment == 7 {
                        break;
                    }
                }
                Op::Measure { .. } => assert_eq!(moment, 6, "joint end-of-round readout"),
                Op::Gate { gate, qubits } if gate.two_qubit_bases().is_some() => {
                    slots.insert(moment);
                    for pair in qubits.as_chunks::<2>().0 {
                        assert_eq!((pair[0] - pair[1]).abs(), glam::IVec2::ONE, "local coupler");
                        for &q in pair {
                            assert!(
                                used.insert((moment, q + instance.offset)),
                                "two gates use the same qubit"
                            );
                        }
                    }
                }
                _ => {}
            }
        }
        if per_pipe {
            assert_eq!(
                slots,
                (1..=5).collect(),
                "each pipe executes in all five slots"
            );
        }
    }
}

#[test]
fn mixed_wall_ports_and_concurrent_slots() {
    for sx in [-1, 1] {
        for sy in [-1, 1] {
            for z in [false, true] {
                let graph = mixed_wall_elbow(sx, sy, z, [1, 1], 0);
                let program = make_context(3).compile_and_validate(&graph).unwrap().bloq;
                assert_shared_wall_clock(&program, 2);
                let text =
                    emit_bloq_stim_with_stim_noise(&program, &uniform_depolarizing()).unwrap();
                for copy in [
                    Bloq::from_text(&program.to_text()).unwrap(),
                    Bloq::from_binary(&program.to_binary()).unwrap(),
                ] {
                    assert_eq!(
                        emit_bloq_stim_with_stim_noise(&copy, &uniform_depolarizing()).unwrap(),
                        text
                    );
                }
                let proxy =
                    bloq_compile::compile_clifford_proxy(CompileConfig::new(3), &graph, &[])
                        .unwrap()
                        .bloq;
                let mut flat = program.clone();
                flat.flatten()
                    .expect("flatten wall rounds and flag records");
                flat.validate().expect("flattened wall program validates");
                for program in [&program, &proxy, &flat] {
                    let circuit: Circuit =
                        emit_bloq_stim_with_stim_noise(program, &uniform_depolarizing())
                            .unwrap()
                            .parse()
                            .unwrap();
                    assert_eq!(circuit.num_observables(), 2);
                    circuit
                        .detector_error_model_with_options(true, false, false, 0.0, false, true)
                        .unwrap();
                    assert_eq!(common::graphlike_distance(&circuit).unwrap(), 3);
                }
            }
        }
    }
}

#[test]
fn mixed_walls_with_input_ports_and_separated_walls() {
    for gap in [0, 1, 4] {
        for ports in [[-1, -1], [-1, 1], [1, -1], [1, 1]] {
            for (sx, sy, z) in [(-1, -1, false), (1, 1, true)] {
                let graph = mixed_wall_elbow(sx, sy, z, ports, gap);
                let ctx = make_context(3);
                let label = format!("gap={gap} ports={ports:?} walls={sx},{sy},{z}");
                let program = ctx
                    .compile_and_validate(&graph)
                    .unwrap_or_else(|e| panic!("{label}: {e}"))
                    .bloq;
                assert_shared_wall_clock(&program, 2);
                let c: Circuit = emit_bloq_stim_with_stim_noise(&program, &uniform_depolarizing())
                    .unwrap()
                    .parse()
                    .unwrap();
                c.detector_error_model()
                    .unwrap_or_else(|e| panic!("{label}: {e}"));
                assert_eq!(common::graphlike_distance(&c).unwrap(), 3, "{label}");
            }
        }
    }
}

#[test]
fn four_wall_pipes_execute_on_one_clock() {
    use bloq_graph::{Block, BlockKind, CubeKind, Direction, Pipe};
    for z in [false, true] {
        let mut graph = mixed_wall_elbow(1, 1, z, [1, 1], 0);
        let arms = [
            (
                ivec3(-1, 0, 0),
                Direction::XPLUS,
                if z { CubeKind::ZXZ } else { CubeKind::XZX },
            ),
            (
                ivec3(0, -1, 0),
                Direction::YPLUS,
                if z { CubeKind::XZZ } else { CubeKind::ZXX },
            ),
        ];
        for (pos, axis, kind) in arms {
            graph.add_block(Block::new(pos, BlockKind::Cube(kind)));
            graph.add_pipe(Pipe::new(pos, axis).with_hadamard());
            graph.add_block(Block::new(pos + ivec3(0, 0, 1), BlockKind::Port));
            graph.add_pipe(Pipe::new(pos, Direction::ZPLUS));
        }
        for d in [3, 7] {
            let program = make_context(d).compile_and_validate(&graph).unwrap().bloq;
            assert_shared_wall_clock(&program, 4);
            let circuit: Circuit =
                emit_bloq_stim_with_stim_noise(&program, &uniform_depolarizing())
                    .unwrap()
                    .parse()
                    .unwrap();
            assert_eq!(circuit.num_observables(), 4);
            circuit
                .detector_error_model_with_options(true, false, false, 0.0, false, true)
                .unwrap();
            assert_eq!(common::graphlike_distance(&circuit).unwrap(), d as usize);
        }
    }
}

fn three_arm_elbow(sx: i32, sy: i32, z: bool) -> BlockGraph {
    use bloq_graph::{Block, BlockKind, CubeKind, Direction, Pipe};
    let mut graph = mixed_wall_elbow(sx, sy, z, [1, 1], 0);
    let third = ivec3(-sx, 0, 0);
    graph.add_block(Block::new(
        third,
        BlockKind::Cube(if z { CubeKind::XZX } else { CubeKind::ZXZ }),
    ));
    graph.add_pipe(Pipe::new(
        if sx == 1 { third } else { ivec3(0, 0, 0) },
        Direction::XPLUS,
    ));
    graph.add_block(Block::new(third + ivec3(0, 0, 1), BlockKind::Port));
    graph.add_pipe(Pipe::new(third, Direction::ZPLUS));
    graph
}

/// Logical surfaces can use one or both walls at a three-way junction.
#[test]
fn two_wall_pipes_at_a_three_arm_junction() {
    for z in [false, true] {
        for sx in [-1, 1] {
            for sy in [-1, 1] {
                let graph = three_arm_elbow(sx, sy, z);
                let program = make_context(3)
                    .compile_and_validate(&graph)
                    .expect("three-arm wall junction compiles")
                    .bloq;
                assert_shared_wall_clock(&program, 2);
                let noisy: Circuit =
                    emit_bloq_stim_with_stim_noise(&program, &uniform_depolarizing())
                        .unwrap()
                        .parse()
                        .unwrap();
                assert_eq!(noisy.num_observables(), 3);
                noisy
                    .detector_error_model()
                    .unwrap_or_else(|e| panic!("walls={sx},{sy},{z}: {e}"));
                assert_eq!(common::graphlike_distance(&noisy).unwrap(), 3);
            }
        }
    }
}

/// Multiple junctions constrain the same cube schedule. Each enclosed cell
/// also contributes a closed-surface observable in the native Stim circuit.
#[test]
fn wall_networks_share_five_slots_and_close_their_cycle_observables() {
    for (source, pipes, observables) in [
        (
            include_str!("../../bloq_test/assets/spatial_wall_stress/ring.blog"),
            4,
            3,
        ),
        (
            include_str!("../../bloq_test/assets/spatial_wall_stress/double-cross.blog"),
            4,
            6,
        ),
        (
            include_str!("../../bloq_test/assets/spatial_wall_stress/mixed-ladder.blog"),
            7,
            6,
        ),
    ] {
        let graph = BlockGraph::from_blog_text(source).unwrap();
        graph.validate().unwrap();
        for d in [3, 5] {
            let program = make_context(d).compile_and_validate(&graph).unwrap().bloq;
            assert_shared_wall_clock(&program, pipes);
            let proxy = bloq_compile::compile_clifford_proxy(CompileConfig::new(d), &graph, &[])
                .unwrap()
                .bloq;
            for program in [&program, &proxy] {
                let circuit: Circuit =
                    emit_bloq_stim_with_stim_noise(program, &uniform_depolarizing())
                        .unwrap()
                        .parse()
                        .unwrap();
                assert_eq!(circuit.num_observables(), observables);
                circuit
                    .detector_error_model_with_options(true, false, false, 0.0, false, true)
                    .unwrap();
                assert_eq!(common::graphlike_distance(&circuit).unwrap(), d as usize);
            }
        }
    }
}

/// The downloadable proof corpus also pins the compiler's emitted noisy circuits.
#[test]
#[ignore = "requires the extracted corpus in target/spatial-wall-junctions"]
fn published_spatial_hadamard_circuits_recompile_from_blog() {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/spatial-wall-junctions");
    let mut checked = 0;
    for category in ["gallery", "signed-mixed", "rotations-and-junctions"] {
        for entry in
            std::fs::read_dir(root.join(category)).expect("extract the spatial wall corpus")
        {
            let directory = entry.unwrap().path();
            if !directory.is_dir() {
                continue;
            }
            let source = std::fs::read_to_string(directory.join("source.blog")).unwrap();
            let graph = BlockGraph::from_blog_text(&source).unwrap();
            for d in [3, 5, 7, 9] {
                let program = make_context(d).compile(&graph).unwrap().bloq;
                let actual =
                    emit_bloq_stim_with_stim_noise(&program, &uniform_depolarizing()).unwrap();
                let path = directory.join(format!("d{d}.stim"));
                let expected = std::fs::read_to_string(&path).unwrap();
                assert!(
                    actual == expected,
                    "different noisy Stim for {}",
                    path.display()
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 468);
}
