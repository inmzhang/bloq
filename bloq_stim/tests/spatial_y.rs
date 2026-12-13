//! Check the native five entangling slots over whole capped components, including seams.

#![cfg(feature = "verify")]

use bloq_compile::{CompileConfig, CompileContext, SharedCompileCache};
use bloq_graph::Direction::{XMINUS, XPLUS, YMINUS, YPLUS};
use bloq_graph::{Block, BlockGraph, BlockKind, CubeKind, Direction, Pipe, UDirection};
use bloq_stim::{
    BloqStimOptions, emit_bloq_stim, emit_bloq_stim_with, emit_bloq_stim_with_stim_noise,
};
use common::uniform_depolarizing;
use glam::{IVec3, ivec3};
use itertools::Itertools;
use rustc_hash::FxHashMap;
use stim::{Circuit, CircuitItem, DemInstructionTarget, DemInstructionType, DemItem};

mod common;

fn make_context(distance: u32) -> CompileContext {
    CompileContext::new(CompileConfig::new(distance))
}

type Face = (IVec3, Direction);

fn exterior(hubs: &[IVec3]) -> Vec<Face> {
    hubs.iter()
        .copied()
        .cartesian_product([XPLUS, XMINUS, YPLUS, YMINUS])
        .filter(|(pos, dir)| !hubs.contains(&(*pos + dir.to_ivec3())))
        .collect()
}

// Parallel caps may face opposite directions, but never intersect at right angles.
fn cap_sets(faces: &[Face]) -> impl Iterator<Item = (UDirection, Vec<Face>)> {
    [UDirection::X, UDirection::Y]
        .into_iter()
        .flat_map(move |axis| {
            faces
                .iter()
                .copied()
                .filter(move |(_, dir)| dir.as_udirection() == axis)
                .powerset()
                .skip(1)
                .map(move |caps| (axis, caps))
        })
}

fn network(
    hubs: &[IVec3],
    kind: CubeKind,
    caps: &[Face],
    arms: &[Face],
    ports: bool,
) -> BlockGraph {
    let mut graph = BlockGraph::new();
    for &pos in hubs {
        graph.add_block(Block::new(pos, BlockKind::Cube(kind)));
    }
    for &pos in hubs {
        for dir in [XPLUS, YPLUS] {
            if hubs.contains(&(pos + dir.to_ivec3())) {
                graph.add_pipe(Pipe::new(pos, dir));
            }
        }
    }
    for &(pos, dir) in caps {
        graph.add_block(Block::new(pos + dir.to_ivec3(), BlockKind::Y));
        graph.add_pipe(Pipe::new(pos, dir));
    }
    for &(pos, dir) in arms {
        let end = pos + dir.to_ivec3();
        // At the inside corner of an L, give a cap priority over an arm,
        // then use the first arm reaching this site.
        if graph.has_block_at(end) {
            continue;
        }
        let mut bases = kind.bases();
        bases[dir.as_udirection().index()] = kind.z();
        let arm = bases.try_into().expect("regular arm compatible with hub");
        graph.add_block(Block::new(end, BlockKind::Cube(arm)));
        graph.add_pipe(Pipe::new(pos, dir));
        if ports {
            graph.add_block(Block::new(end + IVec3::Z, BlockKind::Port));
            graph.add_pipe(Pipe::new(end, Direction::ZPLUS));
        }
    }
    graph
}

fn check(graph: &BlockGraph, ctx: &CompileContext) -> bloq_ir::Bloq {
    let bloq = ctx
        .compile_and_validate(graph)
        .unwrap_or_else(|err| panic!("{:?}\n{graph}\n{err}", ctx.config()))
        .bloq;
    let coords = bloq.sorted_layout_coords().expect("physical layout");
    let circuit: Circuit = bloq_stim::emit_bloq_stim(&bloq)
        .expect("emit network")
        .parse()
        .expect("parse network");
    common::check_schedule(&circuit, coords).expect("valid spatial Y schedule");
    // Reject gauge detectors and random observables independently of sampling.
    circuit
        .detector_error_model()
        .expect("deterministic cap network");
    bloq
}

#[test]
fn offset_caps_on_transversely_joined_hubs() {
    let hubs = [IVec3::ZERO, IVec3::Y];
    let caps = [(hubs[0], XMINUS), (hubs[1], XPLUS)];
    let arms = [(hubs[0], YMINUS), (hubs[1], YPLUS)];
    for kind in [CubeKind::XXZ, CubeKind::ZZX] {
        let closed = network(&hubs, kind, &caps, &[], false);
        let open = network(&hubs, kind, &caps, &arms, true);
        let fills = open.filled_graphs().unwrap();
        assert_eq!(fills.len(), 2);
        for d in [3, 5, 7] {
            let ctx = CompileContext::new(CompileConfig::new(d));
            for graph in [&closed, &open].into_iter().chain(&fills) {
                let bloq = check(graph, &ctx);
                assert_eq!(
                    common::noisy_graphlike_distance(&bloq),
                    d as usize,
                    "{graph}"
                );
            }
            for width in 2..=d + 1 {
                let config = ctx
                    .config()
                    .with_spatial_y_cap_width(width)
                    .unwrap()
                    .with_y_readout_ceil_padding(true);
                check(&closed, &CompileContext::new(config));
            }
        }
    }
}

#[test]
fn single_and_opposed_caps_with_every_nonempty_arm_subset() {
    let hubs = [IVec3::ZERO];
    let faces = exterior(&hubs);
    let ctx = CompileContext::new(CompileConfig::new(3));
    for kind in [CubeKind::XXZ, CubeKind::ZZX] {
        for (_, caps) in cap_sets(&faces) {
            let remaining = faces.iter().copied().filter(|face| !caps.contains(face));
            for arms in remaining.powerset().skip(1) {
                let open = network(&hubs, kind, &caps, &arms, true);
                let fills = open.filled_graphs().unwrap();
                assert!(!fills.is_empty());
                let closed = network(&hubs, kind, &caps, &arms, false);
                for graph in [&open, &closed].into_iter().chain(&fills) {
                    check(graph, &ctx);
                }
            }
        }
    }
}

#[test]
fn cap_networks_on_one_two_l_and_square_hubs() {
    let square = [IVec3::ZERO, IVec3::Y, IVec3::X, IVec3::X + IVec3::Y];
    let ctx = CompileContext::new(CompileConfig::new(3));
    let mut cases = 0;
    for size in 1..=4 {
        let hubs = &square[..size];
        let faces = exterior(hubs);
        for (axis, caps) in cap_sets(&faces) {
            for all_arms in [false, true] {
                let arms = faces
                    .iter()
                    .copied()
                    .filter(|(_, d)| all_arms || d.as_udirection() != axis)
                    .collect_vec();
                for kind in [CubeKind::XXZ, CubeKind::ZZX] {
                    let graph = network(hubs, kind, &caps, &arms, true);
                    let bloq = check(&graph, &ctx);
                    assert_eq!(common::noisy_graphlike_distance(&bloq), 3, "{graph}");
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 336);
}

// A raw fault may flip more than two detectors. At d=5 the full syndrome
// fits in seven words even for the two-arm hub with temporal outputs.
const WORDS: usize = 7;
type Syndrome = [u128; WORDS];

/// Any logical error contains a fault that flips an observable. Starting
/// there, a completion must touch the first live detector at least once.
/// After adding two such faults, a single lookup exhausts all weights <= 4.
fn assert_raw_distance_five(bloq: &bloq_ir::Bloq) {
    fn extend(
        syndrome: Syndrome,
        logical: u64,
        left: usize,
        incident: &[Vec<(Syndrome, u64)>],
        single: &FxHashMap<Syndrome, u64>,
    ) {
        if syndrome == [0; WORDS] {
            assert_eq!(
                logical,
                0,
                "undetected logical error with {} raw faults",
                4 - left
            );
        } else if left == 1 {
            if let Some(&other) = single.get(&syndrome) {
                assert_eq!(
                    logical, other,
                    "undetected logical error with four raw faults"
                );
            }
        } else {
            let i = syndrome
                .iter()
                .position(|&word| word != 0)
                .expect("nonzero syndrome");
            let pivot = 128 * i + syndrome[i].trailing_zeros() as usize;
            for &(s, l) in &incident[pivot] {
                let next = std::array::from_fn(|j| syndrome[j] ^ s[j]);
                extend(next, logical ^ l, left - 1, incident, single);
            }
        }
    }

    let text = bloq_stim::emit_bloq_stim_with_stim_noise(bloq, &common::uniform_depolarizing())
        .expect("emit noisy cap network");
    let noisy: Circuit = text.parse().expect("parse noisy cap network");
    let raw = noisy
        .detector_error_model()
        .expect("raw detector error model")
        .flattened();
    assert_eq!(
        raw.shortest_graphlike_error(true)
            .expect("graphlike upper bound")
            .len(),
        5
    );
    assert!(raw.num_detectors() as usize <= WORDS * 128 && raw.num_observables() <= 64);
    let mut single = FxHashMap::default();
    let mut incident = vec![Vec::new(); raw.num_detectors() as usize];
    for item in raw {
        let DemItem::Instruction(op) = item else {
            unreachable!("flattened DEM")
        };
        if op.r#type() != DemInstructionType::Error {
            continue;
        }
        let mut syndrome = [0; WORDS];
        let mut logical = 0;
        let mut detectors = Vec::new();
        for target in op.targets() {
            let DemInstructionTarget::DemTarget(t) = target else {
                unreachable!("raw DEM")
            };
            let i = t.val().expect("detector or logical ID") as usize;
            if t.is_relative_detector_id() {
                syndrome[i / 128] ^= 1_u128 << (i % 128);
                detectors.push(i);
            } else {
                logical ^= 1_u64 << i;
            }
        }
        if let Some(other) = single.insert(syndrome, logical) {
            assert_eq!(
                logical, other,
                "undetected logical error with two raw faults"
            );
        }
        for i in detectors {
            incident[i].push((syndrome, logical));
        }
    }
    for (&s, &l) in &single {
        if l != 0 {
            extend(s, l, 3, &incident, &single);
        }
    }
}

#[test]
fn open_and_opposed_caps_exclude_four_raw_faults() {
    let ctx = CompileContext::new(CompileConfig::new(5));
    for blog in [
        "BLOG 1.0\n0: Port [0,0,0]\n1: XZX [0,0,1]\n2: Port [0,0,2]\n3: Y [1,0,1]\n0 -> +Z\n1 -> +Z\n1 -> +X\nfeedback Z 2\n",
        "BLOG 1.0\n0: Y [0,0,0]\n1: XZX [1,0,0]\n2: Y [2,0,0]\n0 -> +X\n1 -> +X\n",
    ] {
        let g = BlockGraph::from_blog_text(blog).unwrap();
        let bloq = check(&g, &ctx);
        assert_raw_distance_five(&bloq);
    }
}

#[test]
fn straight_caps_preserve_distance_at_the_remote_temporal_readout() {
    let graph = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: Y [0,0,0]\n1: XZX [1,0,0]\n2: XZX [2,0,0]\n3: Port [1,0,1]\n4: Port [2,0,1]\n0 -> +X\n1 -> +X\n1 -> +Z\n2 -> +Z\n",
    ).unwrap();
    let ctx = CompileContext::new(CompileConfig::new(5));
    let cases = graph.filled_graphs().unwrap();
    assert_eq!(cases.len(), 2);
    for g in &cases {
        let bloq = check(g, &ctx);
        assert_raw_distance_five(&bloq);
    }

    // The graph normalizes the axial junction to two Z-temporal cubes.
    // Decomposition can hide a short graphlike path at the far readout.
    let graph = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: XXZ [0,0,0]\n1: Y [1,0,0]\n0 -> 1\n2: ZXZ [-1,0,0]\n0 -> 2\n3: Port [-1,0,1]\n2 -> 3\n",
    ).unwrap();
    let ctx = CompileContext::new(CompileConfig::new(7));
    let cases = graph.filled_graphs().unwrap();
    assert!(!cases.is_empty());
    for g in &cases {
        let bloq = check(g, &ctx);
        let text =
            bloq_stim::emit_bloq_stim_with_stim_noise(&bloq, &common::uniform_depolarizing())
                .unwrap();
        let circuit: Circuit = text.parse().unwrap();
        assert_eq!(
            circuit
                .detector_error_model()
                .unwrap()
                .shortest_graphlike_error(true)
                .unwrap()
                .len(),
            7
        );
    }
}

#[test]
fn junction_arms_return_to_the_native_order_before_temporal_readout() {
    // Continuing the opening sweep to the end of the far XZX arm
    // makes two hooks and one native readout fault flip a logical.
    let graph = network(
        &[IVec3::ZERO],
        CubeKind::ZZX,
        &[(IVec3::ZERO, XMINUS)],
        &[(IVec3::ZERO, XPLUS), (IVec3::ZERO, YMINUS)],
        true,
    );
    let ctx = CompileContext::new(CompileConfig::new(5));
    let fills = graph.filled_graphs().unwrap();
    assert_eq!(fills.len(), 2);
    for fill in &fills {
        let bloq = check(fill, &ctx);
        assert_raw_distance_five(&bloq);
    }
}

#[test]
fn opposed_and_offset_caps_exclude_correlated_shortcuts_at_a_transverse_arm() {
    // The static quadrant order had an opening Y fault that paired with
    // two seam errors and a terminal Z, invisible to graphlike distance.
    let a = IVec3::ZERO;
    let b = IVec3::Y;
    let ctx = CompileContext::new(CompileConfig::new(5));
    let opposed = network(
        &[a],
        CubeKind::ZZX,
        &[(a, XPLUS), (a, XMINUS)],
        &[(a, YPLUS)],
        true,
    );
    let offset = network(
        &[a, b],
        CubeKind::ZZX,
        &[(a, XMINUS), (b, XPLUS)],
        &[(a, YMINUS), (b, YPLUS)],
        true,
    );
    for graph in [opposed, offset] {
        assert_raw_distance_five(&check(&graph, &ctx));
    }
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
        let mut meas_meta = Vec::new();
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
                        meas_meta.push((round, op.name() == "MY", op.name() == "M", q));
                    }
                }
                "MPP" => {
                    let n = op.target_groups().len();
                    for _ in 0..n {
                        meas_meta.push((round, false, false, glam::IVec2::ZERO));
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
        let my_count = obs0_recs.iter().filter(|&&idx| meas_meta[idx].1).count();
        assert_eq!(
            my_count, d as usize,
            "d={d}: expected all d MY readouts in L0"
        );
        // Every Z-check measurement (host M or seam M on even x <= 2*d)
        // participating in L0 must come from Round 0.
        let seam_check_x = 2 * d as i32;
        for &idx in &obs0_recs {
            let (r, _, measured_z, q) = meas_meta[idx];
            let is_z_check = measured_z && q.x % 2 == 0 && q.y % 2 == 0 && q.x <= seam_check_x;
            if is_z_check {
                assert_eq!(r, 0, "d={d}: Z check {q:?} taken in round {r} instead of 0");
            }
        }
    }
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
        let aligned: Circuit = emit_bloq_stim_with(
            &artifacts.bloq,
            &BloqStimOptions::new().with_align_moments(true),
        )
        .expect("align homogeneous spatial Y rounds")
        .parse()
        .expect("parse aligned Stim");
        common::check_schedule(
            &aligned,
            artifacts
                .bloq
                .sorted_layout_coords()
                .expect("physical layout"),
        )
        .expect("valid aligned spatial Y schedule");
        aligned
            .detector_error_model()
            .expect("deterministic aligned circuit");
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
    // Temporal Y preparation immediately before a spatial cap uses ceil(d/2)
    // padding rounds. This adds one six-tick round for odd distances.
    assert_spatial_y_schedule(interop, [47, 67, 87, 107]);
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
        (
            "planar_rotation_and_cap",
            "BLOG 1.0\n0: Port [-1,0,0] role=input\n1: rotate Z [0,0,0] -> [1,1,0]\n2: ZZX [2,1,0]\n3: Y [3,1,0]\n4: Port [2,2,0] role=output\n0 -> 1\n1 -> 2\n2 -> 3\n2 -> 4\n",
            Some(ivec3(2, 1, 0)),
        ),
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
            "xzx_minus_x_temporal_ports",
            "BLOG 1.0\n0: Port [0,0,-1]\n1: XZX [0,0,0]\n2: Port [0,0,1]\n3: Y [-1,0,0]\n0 -> +Z\n1 -> +Z\n1 -> -X\n",
        ),
        (
            "zxx_plus_y_temporal_ports",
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
                common::check_schedule(&circuit, bloq.sorted_layout_coords().unwrap())
                    .expect("valid noisy spatial Y schedule");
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
fn shared_cache_isolates_cap_width_and_temporal_padding() {
    let native = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: Y [0,0,0]\n1: XZX [0,0,1]\n2: Y [0,0,2]\n0 -> +Z\n1 -> +Z",
    )
    .unwrap();
    let capped = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: Y [0,0,0]\n1: XZX [0,0,1]\n2: Y [0,0,2]\n3: Y [1,0,1]\n0 -> +Z\n1 -> +Z\n1 -> +X",
    ).unwrap();
    let cache = SharedCompileCache::new();
    let default = CompileConfig::new(5);
    for config in [
        default,
        default.with_spatial_y_cap_width(3).unwrap(),
        default.with_y_readout_ceil_padding(true),
        default,
    ] {
        let warm = CompileContext::with_shared_cache(config, &cache);
        for graph in [&native, &capped, &native] {
            let emit = |ctx: &CompileContext| {
                emit_bloq_stim(&ctx.compile_and_validate(graph).unwrap().bloq).unwrap()
            };
            assert_eq!(emit(&warm), emit(&CompileContext::new(config)));
        }
    }
}

#[test]
fn opposed_caps_reject_temporal_pipes_on_their_shared_host() {
    // The closed three-block host has a single protected observable.
    // Temporal legs can expose a second path along the opposite hook axis.
    for (host, end, axis) in [
        ("XZX", "XZZ", "X"),
        ("ZXZ", "ZXX", "X"),
        ("XZZ", "XZX", "Y"),
        ("ZXX", "ZXZ", "Y"),
    ] {
        let (a, b) = if axis == "X" {
            ("-1,0", "1,0")
        } else {
            ("0,-1", "0,1")
        };
        for endpoint in [end, "Port", "Y"] {
            for (past, future) in [(true, true), (true, false), (false, true)] {
                let mut source = format!(
                    "BLOG 1.0\n1: {host} [0,0,1]\n3: Y [{a},1]\n4: Y [{b},1]\n1 -> 3\n1 -> 4\n"
                );
                if past {
                    source += &format!("0: {endpoint} [0,0,0]\n0 -> 1\n");
                }
                if future {
                    source += &format!("2: {endpoint} [0,0,2]\n1 -> 2\n");
                }
                let graph = BlockGraph::from_blog_text(&source).unwrap();
                graph.validate().unwrap();
                for d in (3..=21).step_by(2) {
                    assert!(
                        matches!(
                            make_context(d).compile(&graph),
                            Err(bloq_compile::CompileError::UnsupportedSpatialYHost { pos, .. })
                                if pos == IVec3::Z * i32::from(past)
                        ),
                        "{source}d={d}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_guard_cannot_hide_an_opposed_temporal_host() {
    let graph = BlockGraph::from_blog_text(
        "BLOG 1.0
module main {
  in q_in: data = 0
  out q_out: data = 2
  0: Port [0,0,0]
  2: Port [0,0,2]
  10: ZXZ [4,0,0]
  branch b0 {
    false {
      3: XZX [0,0,1]
      4: Y [-1,0,1]
      0 -> 3
      3 -> 4
      3 -> 2
    }
    true {
      5: XZX [0,0,1]
      6: Y [-1,0,1]
      7: Y [1,0,1]
      0 -> 5
      5 -> 6
      5 -> 7
      5 -> 2
    }
  }
  m = measure 10
  resolve b0 if m
}",
    )
    .unwrap();
    assert!(matches!(
        make_context(5).compile(&graph),
        Err(bloq_compile::CompileError::UnsupportedSpatialYHost { pos, .. }) if pos == IVec3::Z
    ));
}
