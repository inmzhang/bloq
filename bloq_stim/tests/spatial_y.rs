//! Physical clock, raw fault distance and supported geometry of spatial Y caps.
#![cfg(feature = "verify")]

mod common;

use std::hash::BuildHasher;

use bloq_compile::{CompileConfig, CompileContext, CompileError, SharedCompileCache};
use bloq_graph::BlockGraph;
use bloq_ir::Bloq;
use bloq_stim::emit_bloq_stim;
use common::{assert_five_slot_rounds, assert_graphlike_distance, checked_noisy_circuit};
use glam::{IVec3, ivec3};
use rustc_hash::{FxBuildHasher, FxHashMap};
use stim::{
    Circuit, CircuitItem, DemInstructionTarget, DemInstructionType, DemItem, DetectorErrorModel,
};

const OPPOSED: &str = "0: Y [0,0,0]\n1: XZX [1,0,0]\n2: Y [2,0,0]\n0 -> 1\n1 -> 2";

fn graph(source: &str) -> BlockGraph {
    BlockGraph::from_blog_text(&format!("BLOG 1.0\n{source}\n")).expect("parse spatial Y graph")
}

fn compile(source: &str, config: CompileConfig) -> Bloq {
    CompileContext::new(config)
        .compile_and_validate(&graph(source))
        .unwrap_or_else(|err| panic!("{source}\n{config:?}: {err}"))
        .bloq
}

fn check_rounds(program: &Bloq, d: u32) -> Circuit {
    let circuit = checked_noisy_circuit(program).expect("valid spatial Y schedule");
    assert_five_slot_rounds(&circuit, d);
    assert_graphlike_distance(&circuit, d);
    circuit
}

// A raw fault may flip more than two detectors. At d=5 the full syndrome
// fits in seven words for the layouts checked below.
const WORDS: usize = 7;
type Syndrome = [u128; WORDS];

fn assert_raw_distance_five(noisy: &Circuit) {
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
    assert_no_short_raw_error(&raw);
}

/// Any logical error contains a fault that flips an observable. Starting
/// there, a completion must touch the first live detector at least once.
/// After adding two such faults, a single lookup exhausts all weights <= 4.
fn assert_no_short_raw_error(raw: &DetectorErrorModel) {
    #[derive(Clone, Copy)]
    struct Fault {
        syndrome: Syndrome,
        logical: u64,
        tag: u16,
    }

    fn extend(
        fault: Fault,
        left: usize,
        incident: &[Vec<Fault>],
        single: &FxHashMap<Syndrome, u64>,
        can_finish: &[bool],
    ) {
        let Fault {
            syndrome,
            logical,
            tag,
        } = fault;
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
            for other in &incident[pivot] {
                // Detector tags cancel under XOR just like syndrome bits.
                // Reject impossible completions before constructing and hashing
                // seven words. A tag collision still gets the full exact check.
                let tag = tag ^ other.tag;
                if left == 2 && !can_finish[usize::from(tag)] {
                    continue;
                }
                let next = Fault {
                    syndrome: std::array::from_fn(|j| syndrome[j] ^ other.syndrome[j]),
                    logical: logical ^ other.logical,
                    tag,
                };
                extend(next, left - 1, incident, single, can_finish);
            }
        }
    }

    assert!(raw.num_detectors() as usize <= WORDS * 128 && raw.num_observables() <= 64);
    let mut single = FxHashMap::default();
    let mut starts = Vec::new();
    let mut can_finish = vec![false; 1 << 16];
    can_finish[0] = true; // The third fault can itself close the syndrome.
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
        let mut tag = 0;
        let mut detectors = Vec::new();
        for target in op.targets() {
            let DemInstructionTarget::DemTarget(t) = target else {
                unreachable!("raw DEM")
            };
            let i = t.val().expect("detector or logical ID") as usize;
            if t.is_relative_detector_id() {
                syndrome[i / 128] ^= 1_u128 << (i % 128);
                tag ^= FxBuildHasher.hash_one(i + 1) as u16;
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
            continue;
        }
        let fault = Fault {
            syndrome,
            logical,
            tag,
        };
        if logical != 0 {
            starts.push(fault);
        }
        can_finish[usize::from(tag)] = true;
        for i in detectors {
            incident[i].push(fault);
        }
    }
    for fault in starts {
        extend(fault, 3, &incident, &single, &can_finish);
    }
}

#[test]
#[should_panic(expected = "undetected logical error with four raw faults")]
fn raw_search_detects_a_four_fault_error_across_syndrome_words() {
    let model = "error(0.1) D0 D128 D800 L0
                 error(0.1) D0
                 error(0.1) D128
                 error(0.1) D800";
    assert_no_short_raw_error(&model.parse().unwrap());
}

#[test]
#[should_panic(expected = "undetected logical error with 3 raw faults")]
fn raw_search_detects_an_error_without_a_fourth_fault() {
    let model = "error(0.1) D0 D128 L0
                 error(0.1) D0
                 error(0.1) D128";
    assert_no_short_raw_error(&model.parse().unwrap());
}

#[test]
fn open_s_schedule_in_each_orientation() {
    // Exercise both axes and dual bases at d=5. The canonical open S also
    // covers the short sweep (d=3) and the full moving front (d>=7).
    for (kind, x, y) in [
        ("XZX", 1, 0),
        ("XZX", -1, 0),
        ("ZXZ", 1, 0),
        ("ZXZ", -1, 0),
        ("ZXX", 0, 1),
        ("ZXX", 0, -1),
        ("XZZ", 0, 1),
        ("XZZ", 0, -1),
    ] {
        let canonical = kind == "XZX" && x == 1;
        let feedback = if canonical || kind == "ZXX" {
            "feedback Z 2"
        } else {
            ""
        };
        let source = format!(
            "0: Port [0,0,0]\n1: {kind} [0,0,1]\n2: Port [0,0,2]\n3: Y [{x},{y},1]\n\
             0 -> 1\n1 -> 2\n1 -> 3\n{feedback}"
        );
        let distances: &[u32] = if canonical { &[3, 5, 7, 9] } else { &[5] };
        for &d in distances {
            let program = compile(&source, CompileConfig::new(d));
            let circuit = check_rounds(&program, d);
            assert_eq!(circuit.num_ticks(), 7 * u64::from(d) + 2);
            if canonical && d == 5 {
                assert_five_slot_rounds(&common::aligned_circuit(&program), d);
                assert_raw_distance_five(&circuit);
            }
        }
    }
}

#[test]
fn opposed_caps_reverse_the_physical_gates() {
    // The rims overlap differently at d=3 and 5. The larger host has
    // two fixed columns joining the reversed sweep to the junction.
    for d in [3, 5, 7, 9] {
        let program = compile(OPPOSED, CompileConfig::new(d));
        let circuit = check_rounds(&program, d);
        assert_eq!(circuit.num_ticks(), 7 * u64::from(d));
        if d == 5 {
            assert_five_slot_rounds(&common::aligned_circuit(&program), d);
            assert_raw_distance_five(&circuit);
        }
        let coords = program.sorted_layout_coords().unwrap();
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
    // Swap the host's temporal basis.
    check_rounds(
        &compile(&OPPOSED.replace("XZX", "ZXZ"), CompileConfig::new(5)),
        5,
    );
}

#[test]
fn spatial_y_width_limits_the_graphlike_distance() {
    let d = 5;
    for w in 2..=d + 1 {
        let config = CompileConfig::new(d).with_spatial_y_cap_width(w).unwrap();
        let circuit = checked_noisy_circuit(&compile(OPPOSED, config)).unwrap();
        assert_graphlike_distance(&circuit, w.min(d));
    }
}

fn check_distances(source: &str) {
    for d in [3, 5] {
        let circuit = check_rounds(&compile(source, CompileConfig::new(d)), d);
        if d == 5 {
            assert_raw_distance_five(&circuit);
        }
    }
}

#[test]
fn straight_chains_preserve_five_slot_distance() {
    // Ideal ports isolate the spatial schedule. Include adjacent capped
    // hosts, a normalized XXZ and a pair separated by an ordinary cube.
    for source in [
        "0: Y [0,0,0]\n1: XZX [1,0,0]\n2: XZX [2,0,0]\n3: Port [1,0,1]\n4: Port [2,0,1]\n\
         0 -> 1\n1 -> 2\n1 -> 3\n2 -> 4",
        "0: Y [0,0,0]\n1: XZX [1,0,0]\n2: XZX [2,0,0]\n3: Y [3,0,0]\n4: Port [1,0,1]\n\
         5: Port [2,0,1]\n\
         0 -> 1\n1 -> 2\n2 -> 3\n1 -> 4\n2 -> 5",
        "0: XXZ [0,0,0]\n1: Y [1,0,0]\n2: ZXZ [-1,0,0]\n3: Port [-1,0,1]\n0 -> 1\n0 -> 2\n2 -> 3",
        "0: Y [0,-1,0]\n1: XZZ [0,0,0]\n2: XZZ [0,1,0]\n3: XZZ [0,2,0]\n4: Y [0,3,0]\n\
         0 -> 1\n1 -> 2\n2 -> 3\n3 -> 4",
    ] {
        check_distances(source);
    }
}

#[test]
fn single_arm_spatial_cubes_share_the_capped_chain_clock() {
    let config = CompileConfig::new(5);
    // A leaf directly adjoining the cap used to produce random detectors.
    let direct = compile("0: XXZ [0,0,0]\n1: Y [-1,0,0]\n0 -> 1", config);
    checked_noisy_circuit(&direct)
        .unwrap()
        .detector_error_model()
        .unwrap();

    // At the other end the same mismatch could double-book a data qubit.
    let remote = compile(
        "0: ZZX [0,0,0]\n1: ZXX [0,1,0]\n2: Y [0,2,0]\n3: Port [0,1,1]\n0 -> 1\n1 -> 2\n1 -> 3",
        config,
    );
    assert_raw_distance_five(&check_rounds(&remote, 5));
}

#[test]
fn spatial_caps_do_not_extend_temporal_y_blocks() {
    let d = 5;
    let temporal = 14 + 6 * (d / 2);
    for kind in ["XZX", "ZXZ"] {
        let source = format!(
            "0: Y [0,0,-1]\n1: {kind} [0,0,0]\n2: Y [1,0,0]\n3: Y [0,0,1]\n0 -> 1\n1 -> 2\n1 -> 3"
        );
        let circuit = checked_noisy_circuit(&compile(&source, CompileConfig::new(d))).unwrap();
        assert_eq!(circuit.num_ticks(), u64::from(7 * d + 2 * temporal));
    }
}

#[test]
fn ceiling_readout_padding_offsets_one_fewer_preparation_round() {
    let d = 7;
    for (height, ceil) in [("d", false), ("d-1", true)] {
        let source = format!(
            "0: XZX [0,0,-1] height={height}\n1: XZX [0,0,0]\n2: Y [1,0,0]\n3: Y [0,0,1]\n0 -> 1\n1 -> 2\n1 -> 3"
        );
        let config = CompileConfig::new(d).with_y_readout_ceil_padding(ceil);
        let circuit = checked_noisy_circuit(&compile(&source, config)).unwrap();
        // Six ticks per preparation round, seven per spatial round,
        // then the native Y readout with floor padding.
        let expected_ticks = 6 * d + 7 * d + 14 + 6 * (d / 2);
        assert_eq!(circuit.num_ticks(), u64::from(expected_ticks));
        assert_graphlike_distance(&circuit, d);
    }
}

#[test]
fn shared_cache_isolates_width_padding_and_opposed_caps() {
    let cache = SharedCompileCache::new();
    let config = CompileConfig::new(5);
    let temporal = "0: Y [0,0,0]\n1: XZX [0,0,1]\n2: Y [0,0,2]\n0 -> 1\n1 -> 2";
    // The west cap sees identical host faces, but opposed caps and
    // connected hosts use different clocks.
    let chain = "0: Y [0,0,0]\n1: XZX [1,0,0]\n2: XZX [2,0,0]\n0 -> 1\n1 -> 2";
    let turn = "0: Y [0,0,0]\n1: XZX [1,0,0]\n2: ZZX [2,0,0]\n3: ZXX [2,1,0]\n\
                0 -> 1\n1 -> 2\n2 -> 3";
    for (source, cfg) in [
        (OPPOSED, config),
        (chain, config),
        (turn, config),
        (OPPOSED, config.with_spatial_y_cap_width(3).unwrap()),
        (temporal, config),
        (temporal, config.with_y_readout_ceil_padding(true)),
        (OPPOSED, config),
    ] {
        let warm = CompileContext::with_shared_cache(cfg, &cache);
        let program = warm.compile_and_validate(&graph(source)).unwrap().bloq;
        assert_eq!(
            emit_bloq_stim(&program).unwrap(),
            emit_bloq_stim(&compile(source, cfg)).unwrap()
        );
    }
}

fn assert_unsupported_host(source: &str, expected: IVec3) {
    let g = graph(source);
    g.validate().expect("valid block graph");
    let error = CompileContext::new(CompileConfig::new(5))
        .compile(&g)
        .expect_err("unsupported spatial Y host");
    assert!(
        matches!(error, CompileError::UnsupportedSpatialYHost { pos, .. }
        if expected == pos),
        "{source}\n{error:?}"
    );
}

#[test]
fn spatial_y_preserves_distance_through_turns_and_hubs() {
    // Both the square and elbow used to admit four raw faults at d=5.
    // The graphlike distance alone did not detect the shorter paths.
    for source in [
        "0: ZZX [0,0,0]\n1: ZZX [1,0,0]\n2: ZZX [0,1,0]\n3: ZZX [1,1,0]\n\
         4: Y [2,0,0]\n5: Y [2,1,0]\n0 -> 1\n0 -> 2\n\
         1 -> 3\n2 -> 3\n1 -> 4\n3 -> 5",
        "0: ZZX [0,0,0]\n1: ZZX [1,0,0]\n2: ZZX [1,1,0]\n3: Y [-1,0,0]\n\
         4: Y [2,0,0]\n5: ZXX [0,1,0]\n6: Port [0,1,-1]\n0 -> 1\n\
         1 -> 2\n0 -> 3\n1 -> 4\n0 -> 5\n\
         5 -> 6",
        // A remote bend. Ports at both ends expose the logical path.
        "0: Y [-1,0,0]\n1: ZXZ [0,0,0]\n2: XXZ [1,0,0]\n3: XZZ [1,1,0]\n\
         4: Port [1,1,1]\n5: Port [0,0,1]\n0 -> 1\n1 -> 2\n2 -> 3\n3 -> 4\n1 -> 5",
        // The two cap corners meet the same transverse seam.
        "0: ZZX [0,0,0]\n1: ZZX [0,1,0]\n2: Y [1,0,0]\n3: Y [-1,1,0]\n\
         4: ZXX [0,-1,0]\n5: ZXX [0,2,0]\n6: Port [0,-1,1]\n7: Port [0,2,1]\n\
         0 -> 1\n0 -> 2\n1 -> 3\n0 -> 4\n1 -> 5\n4 -> 6\n5 -> 7",
        // Aligned reverse sweeps share a corner at the transverse seam.
        "0: ZZX [0,0,0]\n1: ZZX [0,1,0]\n2: Y [-1,0,0]\n3: Y [-1,1,0]\n\
         0 -> 1\n0 -> 2\n1 -> 3",
        // Opposed caps on a four-way crossing, with dual basis and axis.
        "0: XXZ [0,0,0]\n1: Y [0,1,0]\n2: Y [0,-1,0]\n3: ZXZ [-1,0,0]\n\
         4: Port [-1,0,1]\n5: ZXZ [1,0,0]\n6: Port [1,0,1]\n\
         0 -> 1\n0 -> 2\n0 -> 3\n3 -> 4\n0 -> 5\n5 -> 6",
        // Perpendicular caps with a spectator arm, and the dual closed elbow.
        "0: ZZX [0,0,0]\n1: Y [1,0,0]\n2: Y [0,1,0]\n3: XZX [-1,0,0]\n\
         4: Port [-1,0,1]\n0 -> 1\n0 -> 2\n0 -> 3\n3 -> 4",
        "0: XXZ [0,0,0]\n1: Y [1,0,0]\n2: Y [0,1,0]\n0 -> 1\n0 -> 2",
        // Move H through two identity cubes onto the cap.
        "0: Y [0,0,0]\n1: XZX [1,0,0]\n2: XZX [2,0,0]\n3: ZXZ [3,0,0]\n\
         4: Port [3,0,1]\n0 -> 1\n1 -> 2\n2 -H> 3\n3 -> 4",
        // Perpendicular caps on distinct hosts.
        "0: ZZX [0,0,0]\n1: ZZX [0,-1,0]\n2: Y [1,0,0]\n3: Y [0,-2,0]\n\
         0 -> 1\n0 -> 2\n1 -> 3\n4: ZXX [0,1,0]\n\
         5: Port [0,1,1]\n0 -> 4\n4 -> 5\n6: XZX [-1,-1,0]\n\
         7: Port [-1,-1,1]\n1 -> 6\n6 -> 7",
    ] {
        check_distances(source);
    }
}

#[test]
fn fold_a_hadamard_across_a_module_boundary() {
    let linked = "module Cap {
  out q: data = 1
  0: ZXZ [0,0,0]
  1: Port [1,0,0] role=output
  2: Y [-1,0,0]
  0 -> 1
  2 -> 0
}
module main {
  out r: data = 2
  cap: Cap @ [0,0,0]
  1: XZX [1,0,0]
  2: Port [1,0,1] role=output
  cap.q -H> 1
  1 -> 2
}";
    let flat = "0: Y [-1,0,0]\n1: ZXZ [0,0,0]\n2: XZX [1,0,0]\n3: Port [1,0,1]\n\
                0 -> 1\n1 -H> 2\n2 -> 3";
    let stim = |source| emit_bloq_stim(&compile(source, CompileConfig::new(3))).unwrap();
    assert_eq!(stim(linked), stim(flat));
}

#[test]
fn an_endpoint_hadamard_uses_the_plain_cap_circuit() {
    let stim = |source: &str| emit_bloq_stim(&compile(source, CompileConfig::new(3))).unwrap();
    let plain = stim(OPPOSED);
    // Compare physical circuits. The VM checks the signed logical channel.
    for (edge, h) in [("0 -> 1", "0 -H> 1"), ("1 -> 2", "1 -H> 2")] {
        assert_eq!(stim(&OPPOSED.replace(edge, h)), plain);
    }
}

#[test]
fn spatial_y_rejects_incompatible_walls_and_shared_corner_checks() {
    // A planar rotation and a separated spatial Hadamard wall.
    assert_unsupported_host(
        "0: Port [-1,0,0] role=input\n1: rotate Z [0,0,0] -> [1,1,0]\n2: ZZX [2,1,0]\n3: Y [3,1,0]\n\
         4: Port [2,2,0] role=output\n\
         0 -> 1\n1 -> 2\n2 -> 3\n2 -> 4",
        ivec3(2, 1, 0),
    );
    assert_unsupported_host(
        "0: XZX [0,0,0]\n1: XZX [0,0,1]\n2: Y [1,0,1]\n3: Y [0,0,2]\n4: XZX [-1,0,1]\n\
         5: ZXZ [-2,0,1]\n\
         0 -> 1\n1 -> 3\n5 -H> 4\n4 -> 1\n1 -> 2",
        IVec3::Z,
    );
    // Both caps would own the same three-body corner check.
    let perpendicular =
        graph("0: Y [0,0,0]\n1: ZZX [1,0,0]\n2: Y [1,1,0]\n3: XZX [2,0,0]\n0 -> 1\n1 -> 2\n1 -> 3");
    assert!(matches!(
        CompileContext::new(CompileConfig::new(5)).compile(&perpendicular),
        Err(CompileError::PerpendicularSpatialYCaps { pos }) if pos == IVec3::X
    ));
}

#[test]
fn spatial_y_requires_exactly_d_rounds() {
    for height in ["d-1", "d+1", "2d"] {
        assert_unsupported_host(
            &format!("0: Y [0,0,0]\n1: XZX [1,0,0] height={height}\n2: Y [2,0,0]\n0 -> 1\n1 -> 2"),
            IVec3::X,
        );
    }
}

#[test]
fn opposed_caps_carry_temporal_observables() {
    for (ends, observables) in [
        ("3: Port [1,0,-1]\n3 -> 1", 1),
        ("3: Port [1,0,1]\n1 -> 3", 1),
        ("3: Port [1,0,-1]\n4: Port [1,0,1]\n3 -> 1\n1 -> 4", 2),
    ] {
        let source = format!("{OPPOSED}\n{ends}");
        for d in [3, 5, 7] {
            let circuit = check_rounds(&compile(&source, CompileConfig::new(d)), d);
            assert_eq!(circuit.num_observables(), observables);
            if d == 5 {
                assert_raw_distance_five(&circuit);
            }
        }
    }
    // Both Y components of a temporal endpoint must be transported.
    let source = format!("{OPPOSED}\n3: Y [1,0,-1]\n4: Y [1,0,1]\n3 -> 1\n1 -> 4");
    let circuit = checked_noisy_circuit(&compile(&source, CompileConfig::new(5))).unwrap();
    assert_graphlike_distance(&circuit, 5);
}

#[test]
fn guarded_opposed_caps_can_share_temporal_ports() {
    let g = graph(
        "module main {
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
    );
    CompileContext::new(CompileConfig::new(5))
        .compile_and_validate(&g)
        .unwrap();
}
