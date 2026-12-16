//! Check the native five entangling slots over whole capped components, including seams.

#![cfg(feature = "verify")]

use bloq_compile::{CompileConfig, CompileContext, SharedCompileCache};
use bloq_graph::BlockGraph;
use bloq_stim::{emit_bloq_stim, emit_bloq_stim_with_stim_noise};
use common::uniform_depolarizing;
use glam::{IVec3, ivec3};
use rustc_hash::FxHashMap;
use stim::{Circuit, CircuitItem, DemInstructionTarget, DemInstructionType, DemItem};

mod common;

fn make_context(distance: u32) -> CompileContext {
    CompileContext::new(CompileConfig::new(distance))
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
fn spatial_y_rejects_turns_and_hubs_anywhere_in_the_chain() {
    // The square and L-shaped network both admitted four undetected faults
    // at d=5 despite a graphlike distance of five.
    for graph in [
        "BLOG 1.0
0: ZZX [0,0,0]
1: ZZX [1,0,0]
2: ZZX [0,1,0]
3: ZZX [1,1,0]
4: Y [2,0,0]
5: Y [2,1,0]
0 -> 1
0 -> 2
1 -> 3
2 -> 3
1 -> 4
3 -> 5",
        "BLOG 1.0
0: ZZX [0,0,0]
1: ZZX [1,0,0]
2: ZZX [1,1,0]
3: Y [-1,0,0]
4: Y [2,0,0]
5: ZXX [0,1,0]
6: Port [0,1,-1]
0 -> 1
1 -> 2
0 -> 3
1 -> 4
0 -> 5
5 -> 6",
        // An elbow, a hub and a remote bend with no cap on the bend itself.
        "BLOG 1.0\n0: XXZ [0,0,0]\n1: Y [-1,0,0]\n2: XZZ [0,1,0]\n0 -> 1\n0 -> 2",
        "BLOG 1.0\n0: XXZ [0,0,0]\n1: Y [-1,0,0]\n2: XZZ [0,1,0]\n3: Y [1,0,0]\n0 -> 1\n0 -> 2\n0 -> 3",
        "BLOG 1.0\n0: Y [-1,0,0]\n1: ZXZ [0,0,0]\n2: XXZ [1,0,0]\n3: XZZ [1,1,0]\n0 -> 1\n1 -> 2\n2 -> 3",
    ] {
        let graph = BlockGraph::from_blog_text(graph).unwrap();
        graph.validate().unwrap();
        assert!(
            matches!(
                make_context(5).compile(&graph),
                Err(bloq_compile::CompileError::UnsupportedSpatialYHost { .. })
            ),
            "{graph}"
        );
    }
}

// A raw fault may flip more than two detectors. At d=5 the full syndrome
// fits in seven words for the straight layouts below.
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
fn opposed_chain_ends_preserve_distance_in_both_axes() {
    // Cover adjacent capped hosts and a chain with an ordinary cube between them.
    let ctx = make_context(5);
    for src in [
        "BLOG 1.0\n0: Y [-1,0,0]\n1: XZX [0,0,0]\n2: XZX [1,0,0]\n3: Y [2,0,0]\n4: XZZ [0,0,1]\n5: XZZ [1,0,1]\n0 -> 1\n1 -> 2\n2 -> 3\n1 -> 4\n2 -> 5",
        "BLOG 1.0\n0: Y [0,-1,0]\n1: XZZ [0,0,0]\n2: XZZ [0,1,0]\n3: XZZ [0,2,0]\n4: Y [0,3,0]\n0 -> 1\n1 -> 2\n2 -> 3\n3 -> 4",
    ] {
        let graph = BlockGraph::from_blog_text(src).unwrap();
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

fn assert_spatial_y_schedule(blog: &str, port_ticks: u64) {
    let graph = BlockGraph::from_blog_text(blog).expect("valid spatial Y test graph");
    for d in [3, 5, 7, 9] {
        let artifacts = make_context(d)
            .compile(&graph)
            .expect("compile supported spatial Y layout");
        let aligned = common::aligned_circuit(&artifacts.bloq);
        common::assert_five_slot_rounds(&aligned, d);
        let circuit =
            common::checked_noisy_circuit(&artifacts.bloq).expect("valid spatial Y schedule");
        assert_eq!(
            circuit.num_ticks(),
            7 * u64::from(d) + port_ticks,
            "{blog} at d={d}"
        );
        common::assert_five_slot_rounds(&circuit, d);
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
            assert_spatial_y_schedule(&blog, 2);
        }
    }
}

#[test]
fn opposed_cap_reverses_the_other_caps_physical_gates() {
    let graph = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: Y [0,0,0]\n1: XZX [1,0,0]\n2: Y [2,0,0]\n0 -> +X\n1 -> +X",
    )
    .unwrap();
    for d in [3, 5, 7] {
        let program = make_context(d).compile_and_validate(&graph).unwrap().bloq;
        let coords = program.sorted_layout_coords().unwrap();
        let circuit = common::checked_noisy_circuit(&program).unwrap();
        let d = d as i32;
        let center = glam::ivec2(3 * d + 2, d);
        let mut east = Vec::new();
        let mut west = Vec::new();
        let mut resets = Vec::new();
        let mut readouts = Vec::new();
        let mut tick = 0;
        for item in &circuit.flattened() {
            let CircuitItem::Instruction(op) = item else {
                unreachable!()
            };
            let pos = |q: stim::GateTarget| coords[q.qubit_value().unwrap() as usize];
            match op.name() {
                "TICK" => tick += 1,
                "RY" => resets.extend(op.targets().iter().map(|&q| (tick, pos(q)))),
                "MY" => readouts.extend(op.targets().iter().map(|&q| (tick, pos(q)))),
                "CX" | "CZ" => {
                    for [a, b] in common::physical_pairs(&op) {
                        let [a, b] = [pos(a), pos(b)];
                        let anc = if a.x % 2 == 0 { a } else { b };
                        // The boundary ancilla belongs to the cap. The
                        // interior host checks join the two different sweeps.
                        if anc.x >= center.x + d {
                            let turn = |q: glam::IVec2| (center * 2 - q).to_array();
                            east.push((7 * d - 1 - tick, op.name() == "CZ", turn(a), turn(b)));
                        } else if anc.x <= center.x - d {
                            west.push((tick, op.name() == "CZ", a.to_array(), b.to_array()));
                        }
                    }
                }
                _ => {}
            }
        }
        east.sort_unstable();
        west.sort_unstable();
        assert!(!east.is_empty());
        assert_eq!(east, west, "d={d}");
        assert_eq!(resets.len(), d as usize);
        assert_eq!(readouts.len(), d as usize);
        for t in 0..d {
            let y = 2 * (d - t) - 1;
            assert_eq!(resets[t as usize], (7 * t, glam::ivec2(2 * d + 1, y)));
            assert_eq!(readouts[t as usize], (7 * t + 6, glam::ivec2(4 * d + 3, y)));
        }
    }
}

#[test]
fn closed_spatial_y_preserves_five_slot_schedule() {
    for kind in ["XZX", "ZXZ"] {
        let blog =
            format!("BLOG 1.0\n0: Y [0,0,0]\n1: {kind} [1,0,0]\n2: Y [2,0,0]\n0 -> +X\n1 -> +X");
        assert_spatial_y_schedule(&blog, 0);
    }
}

#[test]
fn spatial_caps_do_not_extend_temporal_y_blocks() {
    let d = 5;
    let ctx = make_context(d);
    for kind in ["XZX", "ZXZ"] {
        let graph = BlockGraph::from_blog_text(&format!(
            "BLOG 1.0\n0: Y [0,0,-1]\n1: {kind} [0,0,0]\n2: Y [1,0,0]\n3: Y [0,0,1]\n0 -> 1\n1 -> 2\n1 -> 3"
        )).unwrap();
        let circuit: Circuit = emit_bloq_stim(&check(&graph, &ctx))
            .unwrap()
            .parse()
            .unwrap();
        let temporal = 14 + 6 * (d / 2);
        assert_eq!(circuit.num_ticks(), u64::from(7 * d + 2 * temporal));
    }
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
fn single_arm_spatial_cubes_share_the_capped_chain_clock() {
    let ctx = make_context(5);
    // A leaf keeps its three-body corner. Directly adjoining a cap used
    // to produce random detectors where the moving rim met quadrant hooks.
    let direct =
        BlockGraph::from_blog_text("BLOG 1.0\n0: XXZ [0,0,0]\n1: Y [-1,0,0]\n0 -> 1").unwrap();
    check(&direct, &ctx);

    // At the other end of a chain the same mismatch could double-book
    // a shared data qubit. An ideal port exposes the protected observable.
    let remote = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: ZZX [0,0,0]\n1: ZXX [0,1,0]\n2: Y [0,2,0]\n3: Port [0,1,1]\n0 -> 1\n1 -> 2\n1 -> 3",
    )
    .unwrap();
    assert_raw_distance_five(&check(&remote, &ctx));
}

#[test]
fn straight_chains_preserve_five_slot_distance() {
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
            "normalized_x_axis_chain",
            "BLOG 1.0\n0: XXZ [0,0,0]\n1: Y [1,0,0]\n0 -> 1\n2: ZXZ [-1,0,0]\n0 -> 2\n3: Port [-1,0,1]\n2 -> 3",
        ),
    ];
    // Keep ideal ports so the distance test isolates the spatial schedule.
    for (name, blog) in cases {
        let graph = BlockGraph::from_blog_text(blog).expect(name);
        for d in [3, 5, 7] {
            let bloq = check(&graph, &make_context(d));
            let circuit = common::checked_noisy_circuit(&bloq).expect(name);
            circuit
                .detector_error_model_with_options(true, false, false, 0.0, false, true)
                .expect("strict remnant-free DEM");
            common::assert_five_slot_rounds(&circuit, d);
            assert_eq!(
                common::graphlike_distance(&circuit).expect(name),
                d as usize,
                "{name} d={d}"
            );
            if d == 5 {
                assert_raw_distance_five(&bloq);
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
fn shared_cache_isolates_width_padding_and_opposed_caps() {
    let native = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: Y [0,0,0]\n1: XZX [0,0,1]\n2: Y [0,0,2]\n0 -> +Z\n1 -> +Z",
    )
    .unwrap();
    let capped = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: Y [0,0,0]\n1: XZX [0,0,1]\n2: Y [0,0,2]\n3: Y [1,0,1]\n0 -> +Z\n1 -> +Z\n1 -> +X",
    ).unwrap();
    // The negative-axis cap sees the same host faces in both graphs,
    // but only the first graph needs its time reverse.
    let opposed = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: Y [0,0,0]\n1: XZX [1,0,0]\n2: Y [2,0,0]\n0 -> 1\n1 -> 2",
    )
    .unwrap();
    let chain = BlockGraph::from_blog_text(
        "BLOG 1.0\n0: Y [0,0,0]\n1: XZX [1,0,0]\n2: XZX [2,0,0]\n0 -> 1\n1 -> 2",
    )
    .unwrap();
    let cache = SharedCompileCache::new();
    let default = CompileConfig::new(5);
    for config in [
        default,
        default.with_spatial_y_cap_width(3).unwrap(),
        default.with_y_readout_ceil_padding(true),
        default,
    ] {
        let warm = CompileContext::with_shared_cache(config, &cache);
        for graph in [&native, &capped, &native, &opposed, &chain, &opposed] {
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
