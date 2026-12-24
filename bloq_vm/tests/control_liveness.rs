//! Later source layers may supply a control when the held data remains intact.

use bloq_compile::{CompileConfig, CompileContext};
use bloq_graph::{
    BlockGraph,
    verify::{BoundaryOrder, LogicalVerifier},
};
use bloq_ir::{Bloq, FlattenLimits, MemoryRoundTarget};
use bloq_vm::{
    LogicalInputState, LowerError, LoweringConfig, Program, RunResult, RuntimeConfig, RuntimeError,
    ShotContext, lower, lower_with_flatten_limits, runtime::run_with_rank_cap,
};
use glam::{IVec3, ivec3};
use quizx::circuit::Circuit;

mod common;
use common::choi::exact::{BellOutcomes, ExactChoi};

const DELAYED: &str = include_str!("data/delayed_control_t.blog");

fn compile(graph: &BlockGraph) -> Bloq {
    CompileContext::new(CompileConfig::new(3).with_prepare_t_with_mpps(true))
        .compile_and_validate(graph)
        .expect("compile and validate control fixture")
        .bloq
}

fn compile_blog(text: &str) -> Bloq {
    compile(&BlockGraph::from_blog_text(text).expect("valid control fixture"))
}

fn verified(graph: &BlockGraph, inputs: &[IVec3], outputs: &[IVec3], circuit: &Circuit) -> Bloq {
    let order = BoundaryOrder::new(inputs.to_vec(), outputs.to_vec());
    LogicalVerifier::with_boundaries_and_internal_measurements(graph, order)
        .expect("valid logical boundaries")
        .verify(&circuit.to_graph(), 16, 7)
        .expect("expected logical map");
    compile(graph)
}

fn pad_selector(bloq: &mut Bloq, rounds: u32) {
    let (from, to) = bloq.selection_seams().expect("selector seams")[0];
    bloq.insert_memory_rounds(
        MemoryRoundTarget::Edge {
            path: Default::default(),
            from,
            to,
        },
        rounds,
    )
    .expect("pad selector");
    bloq.validate().expect("valid padded selector");
}

#[test]
fn dynamic_waits_count_against_the_flatten_budget() {
    let mut bloq = compile_blog(DELAYED);
    pad_selector(&mut bloq, 9);
    let config = LoweringConfig::default();
    // Between the authored template cost (5632) and the cost with waits (5916).
    let small = FlattenLimits { max_work: 5_750 };
    bloq.clone().flatten_with_limits(small).unwrap();
    assert!(matches!(
        lower_with_flatten_limits(&bloq, &config, small),
        Err(LowerError::Flatten(err)) if err.is_resource_limited()
    ));
    let default = lower(&bloq, &config).unwrap();
    let large = FlattenLimits {
        max_work: usize::MAX,
    };
    assert_eq!(
        lower_with_flatten_limits(&bloq, &config, large).unwrap(),
        default
    );
}

#[test]
fn a_late_cap_releases_its_patch_before_an_earlier_layer_reuses_it() {
    // CX, H on control, T, T. The X bank at z=5 supplies the cap at
    // z=3. Its patch is reused by the second T source at z=4.
    let bloq = compile_blog(include_str!("data/reused_delayed_cap.blog"));
    let bank = bloq.node_by_block(ivec3(1, 1, 5)).unwrap();
    let cap = bloq.node_by_block(ivec3(0, -1, 3)).unwrap();
    let reuse = bloq.node_by_block(ivec3(0, -1, 4)).unwrap();
    assert!(bloq.has_path(bank, cap) && bloq.has_path(cap, reuse));
    with_latencies(&bloq, LogicalInputState::Plus, |program, run| {
        for output in &program.outputs {
            let (x, _, z) = run.logical_bloch(output).unwrap();
            let expected = if output.port == [0, 0, 6] { z } else { x };
            assert!((expected - 1.0).abs() < 1e-9);
        }
    });
}

fn with_latencies(
    bloq: &Bloq,
    input_state: LogicalInputState,
    check: impl Fn(&Program, &RunResult),
) {
    let mut program = lower(bloq, &LoweringConfig::default()).expect("lower control fixture");
    for latency in [0, 5, 10] {
        program.decoder_latency_rounds = latency;
        let mut config = RuntimeConfig {
            seed: 17,
            input_state,
            ..Default::default()
        };
        config.decoder.acceptance_probability = 1.0;
        config.decoder.accepted_accuracy = 1.0;
        let run = program.run(config).expect("simulate control fixture");
        assert!(!run.artifact.discarded);
        check(&program, &run);
    }
}

#[test]
fn a_late_control_can_reorder_complete_data_lifetimes() {
    let graph = BlockGraph::from_blog_text(include_str!(
        "../../bloq_compile/tests/data/late_control_t.blog"
    ))
    .unwrap();
    let inputs = [ivec3(2, 0, 6), ivec3(0, -1, 3)];
    let outputs = [ivec3(2, 0, 8), ivec3(-1, -1, 1)];
    let mut circuit = Circuit::new(2);
    circuit.add_gate("cx", vec![0, 1]);
    circuit.add_gate("t", vec![1]);
    let bloq = verified(&graph, &inputs, &outputs, &circuit);
    let oracle = ExactChoi::new(&inputs, &outputs, |sim| {
        sim.cx(0, 1)?;
        sim.t(1)?;
        Ok(())
    });
    check_selectors(&oracle, &bloq, 32, &[0x1A7E], |_| {});
}

fn check_selectors(
    oracle: &ExactChoi,
    bloq: &Bloq,
    shots: usize,
    seeds: &[u64],
    mut inspect: impl FnMut(&ShotContext<'_>),
) {
    let mut choices = std::collections::BTreeSet::new();
    for &seed in seeds {
        let report = oracle.run(bloq, shots, seed, |_, ctx| {
            inspect(ctx);
            for &(name, value) in ctx.named_branch_selectors {
                if name.starts_with("selective ") {
                    choices.insert(value);
                }
            }
            Ok(())
        });
        assert!(report.all_detectors_constant());
        assert_eq!(report.discarded, 0);
    }
    assert_eq!(choices, std::collections::BTreeSet::from([false, true]));
}

#[rstest::rstest]
#[case(false)]
#[case(true)]
fn a_t_cap_waits_for_readout_support_above_its_source_layer(#[case] dagger: bool) {
    let source = DELAYED;
    let source = if dagger {
        source
            .replace("resolve 4 if !m", "resolve 4 if m")
            .replace("  feedback Z 1 -> -Y if m\n", "")
    } else {
        source.to_owned()
    };
    let graph = BlockGraph::from_blog_text(&source).unwrap();
    let inputs = [ivec3(0, 0, 4)];
    let outputs = [ivec3(2, 0, 3)];
    let cap = ivec3(1, -1, 2);
    let readouts = graph.stabilizers().unwrap();
    let readout = readouts
        .iter()
        .find(|row| row.measurement_name() == Some("m"))
        .unwrap();
    assert!(readout.stabilizer.port_stabilizer.contains_key(&inputs[0]));
    assert!(
        inputs[0].z > cap.z,
        "the control surface reaches above the cap"
    );
    let mut circuit = Circuit::new(1);
    circuit.add_gate(if dagger { "tdg" } else { "t" }, vec![0]);
    let mut bloq = verified(&graph, &inputs, &outputs, &circuit);
    let bell = BellOutcomes::expose(&mut bloq);
    bloq.validate().unwrap();
    assert!(
        bloq.has_path(
            bloq.node_by_block(inputs[0]).unwrap(),
            bloq.node_by_block(cap).unwrap(),
        ),
        "the source-later readout is scheduled before the adaptive cap"
    );
    let oracle = ExactChoi::new(&inputs, &outputs, |sim| {
        if dagger {
            sim.t_dag(0)?;
        } else {
            sim.t(0)?;
        }
        Ok(())
    });
    let mut sectors = std::collections::BTreeSet::new();
    check_selectors(&oracle, &bloq, 16, &[17, 34, 51], |ctx| {
        sectors.insert(bell.read(ctx));
    });
    assert_eq!(sectors.len(), 4);
}

#[test]
fn a_shot_can_bound_the_component_rank_without_changing_later_shots() {
    let bloq = compile_blog(DELAYED);
    let program = lower(&bloq, &LoweringConfig::default()).unwrap();
    let config = RuntimeConfig::default();
    assert!(matches!(
        run_with_rank_cap(&program, config.clone(), 1),
        Err(RuntimeError::Backend(bloq_sim::SimError::RankOverflow {
            cap: 1,
            ..
        }))
    ));
    let capped = run_with_rank_cap(&program, config.clone(), 1 << 12).unwrap();
    assert_eq!(capped.artifact, program.run(config).unwrap().artifact);
}

#[rstest::rstest]
#[case(false, false)]
#[case(true, false)]
#[case(false, true)]
fn a_direct_hadamard_wall_separates_before_an_adaptive_wait(
    #[case] output_h: bool,
    #[case] tall: bool,
) {
    // X-axis T. Both patches continue above a common Hadamard seam.
    let (height, z) = if tall { (" height=2d", 2) } else { ("", 1) };
    let output = z + 1;
    let edge = if output_h { "-H>" } else { "->" };
    let mut bloq = compile_blog(&format!(
        "BLOG 1.0
0: Port [0,0,0] role=input
1: XZZ [0,0,1]{height}
2: Port [0,0,{output}] role=output
3: T [0,1,0]
4: ZXX [0,1,1]{height}
5: XY [0,1,{output}]
0 -> 1
[0,0,{z}] {edge} 2
1 -H> 4
3 -> 4
[0,1,{z}] -> 5
m = measure 1 -> +Y
resolve 5 if !m"
    ));
    let oracle = ExactChoi::new(&[IVec3::ZERO], &[IVec3::Z * output], |sim| {
        sim.h(0);
        sim.t(0)?;
        if !output_h {
            sim.h(0);
        }
        Ok(())
    });
    assert!(
        bloq.nodes().any(|(_, node)| node.memory_rounds() == Some(1)
            && node.expect_quantum().instances.len() == 2)
    );
    for padded in [false, true] {
        if padded {
            pad_selector(&mut bloq, 5);
        }
        check_selectors(&oracle, &bloq, 16, &[47], |_| {});
        with_latencies(&bloq, LogicalInputState::Zero, |program, run| {
            let detectors = &run.artifact.detectors;
            assert!(detectors.iter().all(|d| !d.committed || !d.value));
            let (x, y, z) = run.logical_bloch(&program.outputs[0]).unwrap();
            let (x, y, z) = if output_h { (z, -y, x) } else { (x, y, z) };
            let c = std::f64::consts::FRAC_1_SQRT_2;
            assert!(x.abs() < 1e-9 && (y + c).abs() < 1e-9 && (z - c).abs() < 1e-9);
        });
    }
}

#[test]
fn a_new_t_does_not_inherit_a_retired_wall_parity() {
    // The first and third T use the same physical site. The mixed wall
    // parity must not bridge a destructive cap and the fresh reset.
    let bloq = compile_blog(
        "BLOG 1.0
0: Port [0,2,0] role=input
1: XZZ [0,2,1]
2: T [0,1,0]
3: ZXX [0,1,1]
4: YX [0,1,2]
5: XZX [0,2,2]
6: T [1,2,1]
7: XZX [1,2,2]
8: YX [1,2,3]
9: XZX [0,2,3] height=d-1
10: XZZ [0,2,4]
11: T [0,1,3]
12: ZXX [0,1,4]
13: YX [0,1,5]
14: Port [0,2,5] role=output
0 -> 1
2 -> 3
1 -H> 3
3 -> 4
1 -> 5
6 -> 7
5 -> 7
7 -> 8
5 -> 9
9 -> 10
11 -> 12
10 -H> 12
12 -> 13
10 -> 14
a = measure 1 -> -Y
resolve 4 if !a
b = measure 5 -> +X
resolve 8 if !b
c = measure 10 -> -Y
resolve 13 if !c",
    );
    let oracle = ExactChoi::new(&[ivec3(0, 2, 0)], &[ivec3(0, 2, 5)], |sim| {
        for _ in 0..3 {
            sim.h(0);
            sim.t_dag(0)?;
        }
        sim.h(0);
        Ok(())
    });
    let report = oracle.run(&bloq, 16, 47, |_, _| Ok(()));
    assert!(report.all_detectors_constant());
}
