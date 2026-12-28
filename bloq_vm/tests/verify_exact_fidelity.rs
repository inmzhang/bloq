#![cfg(test)]

//! Choi checks against independent signed Clifford flows or small ideal circuits.
//!
//! The common runner Bell-pairs each logical input with a private reference and
//! compares the complete frame-corrected output/reference state on every shot.
//! Zero-input factories use the same runner as state preparations. Branch and
//! frame witnesses remain fixture-specific; detector-only and consumed-output
//! record checks below keep their separate contracts.
//!
//! This verifies normalized sampled branches, not their probabilities. Large
//! stabilizer instruments use the scalable source-correlation Choi runner.
//! Both CCZ factories use ideal T sources and run in the default suite.

use std::collections::BTreeSet;

use bloq_compile::{Bloq, CompileConfig, CompileContext};
use bloq_graph::{
    Action, Block, BlockKind, BranchArm, CubeKind, Direction, Expr, GalleryItem, MeasureTarget,
    Pipe,
};
use bloq_vm::run_bloq;
use bloq_vm::verify::{ccz_orbit_signatures, logical_signature, signatures_match};
use glam::ivec3;

mod common;
use common::choi::exact::{ExactChoi, HADAMARD, IDENTITY};

/// Seeds and shots for the small-interface Choi checks. Three seeds
/// give ample byproduct variation at `d=3` while keeping the suite in the CI
/// budget; the post-selecting CCZ factories override the shot count below.
const SEEDS: [u64; 3] = [0x11, 0x22, 0x33];
const SHOTS: usize = 6;

// ==============================================================================
// Compilation
// ==============================================================================

fn choi_context() -> CompileContext {
    CompileContext::new(CompileConfig::new(3).with_prepare_t_with_mpps(true))
}

fn compile_gallery(item: GalleryItem) -> Bloq {
    choi_context()
        .compile(&item.build())
        .map(|artifacts| artifacts.bloq)
        .unwrap_or_else(|e| panic!("{item:?}: failed to compile: {e:?}"))
}

fn compile_closed_gallery(item: GalleryItem) -> Bloq {
    let graph = item.build().flatten().unwrap();
    let graph = if graph.is_open() {
        graph
            .filled_graphs()
            .unwrap_or_else(|e| panic!("{item:?}: filled_graphs failed: {e:?}"))
            .into_iter()
            .next()
            .unwrap_or_else(|| panic!("{item:?}: no closed variant"))
    } else {
        graph
    };
    choi_context()
        .compile(&graph)
        .map(|artifacts| artifacts.bloq)
        .unwrap_or_else(|e| panic!("{item:?}: closed variant failed to compile: {e:?}"))
}

/// Independent declared ideal maps, matching the gallery's QuiZX contracts.
/// Bell inputs test the complete unitary; zero-input cases test preparation.
#[rstest::rstest]
#[case::cnot(GalleryItem::CNOT, true, false)]
#[case::cz(GalleryItem::CZTemporalH, false, false)]
#[case::phase(GalleryItem::S, false, false)]
#[case::move_rotation(GalleryItem::MoveRotation, true, false)]
#[case::bell(GalleryItem::BellState, true, false)]
#[case::ghz(GalleryItem::GHZ, true, false)]
#[case::ghz_rotations(GalleryItem::GHZPatchRotations, true, false)]
#[case::ghz_slide(GalleryItem::GHZSlideThenGlide, true, false)]
#[case::t(GalleryItem::T, false, true)]
#[case::thth(GalleryItem::THTH, true, true)]
#[case::t_prepared_y(GalleryItem::TWithPreparedY, false, true)]
#[case::toffoli(GalleryItem::ToffoliFromAndDelayedCZ, true, true)]
#[case::ccz_2x3(GalleryItem::CCZ2x3_16, true, true)]
#[case::ccz_4x2(GalleryItem::CCZ4x2_12, true, true)]
#[case::perfect_3x3(GalleryItem::Perfect3x3_13, true, true)]
#[case::perfect_2x3(GalleryItem::Perfect2x3_28, true, true)]
fn gallery_choi(
    #[case] item: GalleryItem,
    #[case] byproduct_varies: bool,
    #[case] both_arms: bool,
) {
    let bloq = compile_gallery(item);
    let mut inputs = bloq
        .logical_inputs()
        .iter()
        .map(|input| input.port)
        .collect::<Vec<_>>();
    let mut outputs = bloq
        .logical_outputs()
        .iter()
        .map(|output| output.port)
        .collect::<Vec<_>>();
    if item == GalleryItem::ToffoliFromAndDelayedCZ {
        // The source declares x,y,z; coordinate order is x,z,y.
        inputs = vec![ivec3(4, 0, 0), ivec3(4, 2, 0), ivec3(4, 1, 2)];
        outputs = vec![ivec3(4, 0, 2), ivec3(4, 2, 2), ivec3(4, 1, 4)];
    }
    let t_inputs = if matches!(item, GalleryItem::CCZ2x3_16 | GalleryItem::CCZ4x2_12) {
        assert_eq!(inputs.len(), 8, "{item:?}: T-state inputs");
        std::mem::take(&mut inputs)
    } else {
        Vec::new()
    };
    let arity = match item {
        GalleryItem::CNOT | GalleryItem::CZTemporalH => (2, 2),
        GalleryItem::CCZ2x3_16 | GalleryItem::CCZ4x2_12 => (0, 3),
        GalleryItem::BellState | GalleryItem::Perfect3x3_13 | GalleryItem::Perfect2x3_28 => (0, 2),
        GalleryItem::GHZ | GalleryItem::GHZPatchRotations | GalleryItem::GHZSlideThenGlide => {
            (0, 4)
        }
        GalleryItem::ToffoliFromAndDelayedCZ => (3, 3),
        _ => (1, 1),
    };
    assert_eq!(
        (inputs.len(), outputs.len()),
        arity,
        "{item:?}: declared interface"
    );
    let flows = |generators| ExactChoi::flows(&inputs, &outputs, generators);
    let oracle = match item {
        GalleryItem::CNOT => flows(&[("XI", "XX"), ("ZI", "ZI"), ("IX", "IX"), ("IZ", "ZZ")]),
        GalleryItem::CZTemporalH => {
            flows(&[("XI", "XZ"), ("ZI", "ZI"), ("IX", "ZX"), ("IZ", "IZ")])
        }
        GalleryItem::S => flows(&[("X", "Y"), ("Z", "Z")]),
        GalleryItem::MoveRotation => flows(IDENTITY),
        GalleryItem::BellState => flows(&[("", "XX"), ("", "ZZ")]),
        GalleryItem::GHZ => flows(&[("", "XXXX"), ("", "ZZII"), ("", "IZZI"), ("", "IIZZ")]),
        GalleryItem::GHZPatchRotations | GalleryItem::GHZSlideThenGlide => {
            flows(&[("", "ZZZZ"), ("", "XXII"), ("", "IXXI"), ("", "IIXX")])
        }
        _ => ExactChoi::new(&inputs, &outputs, |sim| {
            match item {
                GalleryItem::T | GalleryItem::TWithPreparedY => sim.t(0)?,
                GalleryItem::THTH => {
                    sim.t(0)?;
                    sim.h(0);
                    sim.t(0)?;
                    sim.h(0);
                }
                GalleryItem::CCZ2x3_16 | GalleryItem::CCZ4x2_12 => {
                    for qubit in 0..3 {
                        sim.h(qubit);
                    }
                    sim.ccz(0, 1, 2)?;
                }
                GalleryItem::Perfect3x3_13 | GalleryItem::Perfect2x3_28 => {
                    for qubit in 0..2 {
                        sim.h(qubit);
                        sim.t_dag(qubit)?;
                    }
                }
                GalleryItem::ToffoliFromAndDelayedCZ => {
                    sim.h(2);
                    sim.ccz(0, 1, 2)?;
                    sim.h(2);
                }
                _ => panic!("no independent ideal map declared for {item:?}"),
            }
            Ok(())
        }),
    };
    let mut frame_combos = BTreeSet::new();
    let mut arms = BTreeSet::new();
    for seed in SEEDS {
        let report = oracle.run_prepared(
            &bloq,
            SHOTS,
            seed,
            &t_inputs,
            |sim, ctx| {
                for input in ctx
                    .inputs
                    .iter()
                    .filter(|input| t_inputs.contains(&input.port))
                {
                    sim.t(input.qubit)?;
                }
                Ok(())
            },
            |_, ctx| {
                frame_combos.insert(
                    ctx.frames
                        .iter()
                        .map(|frame| {
                            (
                                frame.x.expect("evaluable X frame"),
                                frame.z.expect("evaluable Z frame"),
                            )
                        })
                        .collect::<Vec<_>>(),
                );
                Ok(())
            },
        );
        arms.extend(report.branch_selectors);
    }
    if byproduct_varies {
        assert!(frame_combos.len() >= 2, "{item:?}: byproduct never varied");
    }
    if both_arms {
        assert_eq!(
            arms,
            BTreeSet::from([false, true]),
            "{item:?}: both branch arms must run"
        );
    }
}

#[test]
fn signed_structural_projections_preserve_s_phase() {
    let compile = |value| {
        let mut graph = GalleryItem::S.build().flatten().unwrap();
        let past = ivec3(1, 0, 1);
        let target = ivec3(1, 0, 2);
        let control = ivec3(3, 0, 0);
        graph.remove_block(target).unwrap();
        graph.add_block(Block::new(control, BlockKind::Cube(CubeKind::ZXZ)));
        let arm = || {
            BranchArm::new(
                vec![Block::new(target, BlockKind::Y)],
                vec![Pipe::new(past, Direction::ZPLUS)],
            )
        };
        let branch = graph.try_add_branch_region("b", arm(), arm()).unwrap();
        let mut actions = graph.actions();
        actions.extend([
            Action::Measure {
                target: MeasureTarget::Node(control),
                name: "m".into(),
            },
            Action::Branch {
                target: branch,
                condition: if value {
                    Expr::Not(Box::new(Expr::Var("m".into())))
                } else {
                    Expr::Var("m".into())
                },
            },
        ]);
        graph.set_actions(actions).unwrap();
        choi_context().compile(&graph).unwrap().bloq
    };
    for value in [false, true] {
        let bloq = compile(value);
        let oracle = ExactChoi::flows(
            &[ivec3(0, 0, 0)],
            &[ivec3(0, 0, 2)],
            &[("X", "Y"), ("Z", "Z")],
        );
        let report = oracle.run(&bloq, SHOTS, SEEDS[0], |_, _| Ok(()));
        assert!(!report.branch_selectors.is_empty());
        assert!(
            report
                .branch_selectors
                .iter()
                .all(|&actual| actual == value)
        );
    }
}

#[test]
fn gradual_rotations_preserve_bell_pairs_and_temporal_hadamards() {
    // Include the d=3 coincident constructions, then both parities of
    // (d-1)/2 with distinct growth and contraction schedules.
    for (d, spec, z, input, output, flows) in [
        (3, "X balanced Y", 2, "->", "->", IDENTITY),
        (3, "Z extended X", 2, "-H>", "->", HADAMARD),
        (5, "X sequential +X", 3, "->", "-H>", HADAMARD),
        (5, "Z balanced X", 2, "-H>", "-H>", IDENTITY),
        (7, "Z sequential -Y", 3, "->", "->", IDENTITY),
        (7, "X extended Y", 2, "->", "-H>", HADAMARD),
        (9, "X balanced X", 2, "->", "-H>", HADAMARD),
    ] {
        let graph = bloq_graph::BlockGraph::from_blog_text(&format!(
            "BLOG 1.0\n0: Port [0,0,0]\n1: rotate {spec} [0,0,1]\n\
             2: Port [0,0,{z}]\n0 {input} 1\n1 {output} 2"
        ))
        .unwrap();
        let program = bloq_compile::compile(&graph, d).unwrap();
        let oracle = ExactChoi::flows(&[ivec3(0, 0, 0)], &[ivec3(0, 0, z)], flows);
        oracle.run(&program, 2, SEEDS[0], |_, _| Ok(()));
    }
}

#[test]
fn balanced_neighbors_preserve_independent_logical_states() {
    let graph = bloq_graph::BlockGraph::from_blog_text(
        "BLOG 1.0\n0: Port [0,0,0]\n1: rotate X balanced Y [0,0,1]\n2: Port [0,0,2]\n\
         3: Port [0,2,0]\n4: rotate Z balanced Y [0,2,1]\n5: Port [0,2,2]\n\
         0 -> 1\n1 -> 2\n3 -> 4\n4 -H> 5",
    )
    .unwrap();
    let program = bloq_compile::compile(&graph, 7).unwrap();
    let oracle = ExactChoi::flows(
        &[ivec3(0, 0, 0), ivec3(0, 2, 0)],
        &[ivec3(0, 0, 2), ivec3(0, 2, 2)],
        &[("XI", "XI"), ("ZI", "ZI"), ("IX", "IZ"), ("IZ", "IX")],
    );
    oracle.run(&program, 2, SEEDS[0], |_, _| Ok(()));

    let sandwiched = bloq_graph::BlockGraph::from_blog_text(
        "BLOG 1.0\n0: Port [0,0,0]\n1: XZZ [0,0,1]\n2: rotate X balanced Y [0,0,2]\n\
         3: XZZ [0,0,3]\n4: Port [0,0,4]\n0 -> 1\n1 -> 2\n2 -H> 3\n3 -> 4",
    )
    .unwrap();
    let program = bloq_compile::compile(&sandwiched, 5).unwrap();
    ExactChoi::flows(&[ivec3(0, 0, 0)], &[ivec3(0, 0, 4)], HADAMARD).run(
        &program,
        2,
        SEEDS[0],
        |_, _| Ok(()),
    );
}

#[test]
fn planar_patch_rotation_transports_a_bell_input_between_spatial_faces() {
    let ctx = choi_context();
    for (input, output, flows) in [
        ("->", "->", IDENTITY),
        ("-H>", "->", HADAMARD),
        ("->", "-H>", HADAMARD),
        ("-H>", "-H>", IDENTITY),
    ] {
        let source = format!(
            "BLOG 1.0\n0: Port [-1,0,0] role=input\n\
             1: rotate Z [0,0,0] -> [1,1,0]\n2: Port [1,2,0] role=output\n\
             0 {input} +X\n1 {output} +Y\n"
        );
        let graph = bloq_graph::BlockGraph::from_blog_text(&source).unwrap();
        let program = ctx.compile(&graph).unwrap().bloq;
        let oracle = ExactChoi::flows(&[ivec3(-1, 0, 0)], &[ivec3(1, 2, 0)], flows);
        oracle.run(&program, SHOTS, SEEDS[0], |_, _| Ok(()));
    }
}

#[test]
fn feedback_on_a_consumed_rotation_port_survives_the_module_seam() {
    let ctx = choi_context();
    let turn = |name, basis, dy, feedback| {
        format!(
            "module {name} {{
           in left: data = 0
           out right: data = 2
           0: Port [-1,0,0] role=input
           1: rotate {basis} [0,0,0] -> [1,{dy},0]
           2: Port [2,{dy},0] role=output
           0 -> 1
           1 -> 2
           {feedback}
         }}"
        )
    };
    // The ordinary seam joins opposite diagonals on a six-slot schedule.
    for (seam, second_basis, dy) in [("->", "X", -1), ("-H>", "Z", 1)] {
        let output = ivec3(4, 1 + dy, 0);
        let source = format!(
            "BLOG 1.0\n{}\n{}\nmodule main {{
               in q_in: data = 0
               out q_out: data = 1
               a: First @ [0,0,0]
               b: Second @ [2,1,0]
               0: Port [-1,0,0] role=input
               1: Port {output} role=output
               0 -> a.left
               a.right {seam} b.left
               b.right -> 1
             }}",
            turn("First", "Z", 1, "feedback X 2"),
            turn("Second", second_basis, dy, ""),
        );
        let graph = bloq_graph::BlockGraph::from_text(&source).unwrap();
        let program = ctx.compile(&graph).unwrap().bloq;
        let flows = if seam == "-H>" {
            &[("X", "Z"), ("Z", "-X")]
        } else {
            &[("X", "X"), ("Z", "-Z")]
        };
        let oracle = ExactChoi::flows(&[ivec3(-1, 0, 0)], &[output], flows);
        oracle.run(&program, SHOTS, SEEDS[0], |_, _| Ok(()));
    }
}

/// The phase-gradient output is consumed. Check its frame varies and stays evaluable.
#[test]
fn phase_gradient_k4_frame_stays_evaluable() {
    let bloq = CompileContext::new(CompileConfig::default().with_prepare_t_with_mpps(true))
        .compile(&GalleryItem::PhaseGradientK4.build())
        .expect("PhaseGradientK4 module compiles")
        .bloq;
    let frames = bloq.output_frames();
    assert_eq!(
        frames.len(),
        1,
        "phase_gradient_k4: expected one output frame"
    );

    // Sample PGK4's 22 selector bits: eight shots across three seeds
    // cover 20+ patterns and several terminal byproduct classes.
    let seeds: [u64; 3] = [0x11, 0x22, 0x33];
    let shots = 8usize;

    let mut frame_bit_classes: BTreeSet<(bool, bool)> = BTreeSet::new();
    for &seed in &seeds {
        let report = run_bloq(&bloq, shots, seed).expect("run_bloq");
        let fp = &report.frame_pairs[0];
        assert_eq!(fp.x_bits.len(), shots, "every shot produced a frame bit");
        for s in 0..shots {
            let x = fp.x_bits[s].unwrap_or_else(|| {
                panic!("phase_gradient_k4: X frame bit unevaluable (seed {seed} shot {s})")
            });
            let z = fp.z_bits[s].unwrap_or_else(|| {
                panic!("phase_gradient_k4: Z frame bit unevaluable (seed {seed} shot {s})")
            });
            frame_bit_classes.insert((x, z));
        }
    }
    assert!(
        frame_bit_classes.len() >= 2,
        "phase_gradient_k4: frame bits never varied across the seeded fill \
         sample — the evaluability check is vacuous (saw {frame_bit_classes:?})",
    );
}

// ==============================================================================
// CCZ factories: absolute magic-state target
// ==============================================================================

/// Check each raw byproduct and the frame-corrected `CCZ|+++⟩` on the same shots.
/// Seed 0x9 exercises the standard factory's measurement aliasing regression.
#[rstest::rstest]
#[case::standard(GalleryItem::CCZ4x3_6, &[(12, 0x21), (2, 0x9)])]
#[case::tels(GalleryItem::CCZFactoryWithTels, &[(12, 0x21)])]
fn ccz_factory_frame_recovers_plus(#[case] item: GalleryItem, #[case] batches: &[(usize, u64)]) {
    let bloq = compile_gallery(item);
    let outputs = bloq
        .logical_outputs()
        .iter()
        .map(|output| output.port)
        .collect::<Vec<_>>();
    assert_eq!(outputs.len(), 3, "{item:?}: three CCZ outputs");
    let oracle = ExactChoi::new(&[], &outputs, |sim| {
        for qubit in 0..3 {
            sim.h(qubit);
        }
        sim.ccz(0, 1, 2)?;
        Ok(())
    });
    let orbit = ccz_orbit_signatures();
    let mut byproducts = BTreeSet::new();
    for &(shots, seed) in batches {
        let report = oracle.run(&bloq, shots, seed, |sim, ctx| {
            // Independently score the raw state without using compiler frames.
            let raw: Vec<_> = ctx
                .outputs
                .iter()
                .map(|out| (out, (false, false)))
                .collect();
            let signature = logical_signature(sim, &raw)?;
            let member = orbit
                .iter()
                .position(|candidate| signatures_match(candidate, &signature))
                .unwrap_or_else(|| {
                    panic!("{item:?} seed={seed} shot={}: outside CCZ orbit", ctx.shot)
                });
            byproducts.insert(member);
            Ok(())
        });
        // Eight T factories share measurements at seams. Preserve the aliasing
        // regression: no MissingRecord, constant and non-vacuous detectors.
        assert!(
            report.all_detectors_constant(),
            "{item:?}: varying detector"
        );
        assert!(
            report
                .detectors
                .iter()
                .any(|detector| !detector.per_shot.is_empty()),
            "{item:?}: no detector was evaluated"
        );
    }
    assert!(
        byproducts.len() > 1,
        "{item:?}: Pauli byproduct never varied"
    );
}

// ==============================================================================
// Closed programs: no output worldlines, so the score is the observables
// themselves
// ==============================================================================

/// The compilable programs whose compiled form terminates no output worldline
/// (spatial-port graphs close via `fill_ports_auto`; the memory/stability
/// experiments measure everything out).
const CLOSED_PROGRAMS: [GalleryItem; 7] = [
    GalleryItem::CNOT,
    GalleryItem::ThreeCNOTs,
    GalleryItem::SteaneEncoding,
    GalleryItem::XMemory,
    GalleryItem::YMemory,
    GalleryItem::Stability,
    // CZ is the spatial-Hadamard entry: both its `±Y` ports close under
    // `fill_ports_auto`, and so does the temporal worldline through the `XZX`
    // cube, leaving the two crossing rows as the whole readable content.
    GalleryItem::CZSpatialH,
];

/// Every logical observable of a *closed* program is a ZX stabilizer generator
/// of a state with no free worldline, so noiselessly its record parity is
/// pinned — deterministically `false` every shot. Unlike the recovered-state
/// checks above (which score the frame and deliberately leave the absolute
/// logical value to `verify_logical`), this reads the compiled parity itself,
/// so a misrouted observable shows up as a shot-random or constant-`true` row.
///
/// This is the compilation-correctness arbiter for the spatial Hadamard wall:
/// CZ's two rows both cross the domain wall, and it is exactly the wall
/// gateway's records that turn them from shot-random into constant.
#[test]
fn closed_programs_have_deterministic_observables() {
    for item in CLOSED_PROGRAMS {
        let bloq = compile_closed_gallery(item);
        assert!(
            bloq.output_frames().is_empty(),
            "{item:?}: expected no output frames (closed program)",
        );
        let report = run_bloq(&bloq, SHOTS, SEEDS[0]).expect("run_bloq");
        // CNOT aliases several instance measurements to one physical record.
        // A missing alias must not silently drop all detector evaluations.
        assert_eq!(report.discarded, 0, "{item:?}");
        assert!(
            report.all_detectors_constant(),
            "{item:?}: varying detector"
        );
        assert!(
            report.detectors.iter().any(|d| d.per_shot.len() == SHOTS),
            "{item:?}: no detector evaluated in every shot"
        );
        assert!(
            !report.observables.is_empty(),
            "{item:?}: a closed program has at least one observable row",
        );
        for (index, observable) in report.observables.iter().enumerate() {
            assert!(
                observable.per_shot.iter().all(|&value| !value),
                "{item:?}: observable {index} is not deterministically false: {:?}",
                observable.per_shot,
            );
        }
    }
}

#[test]
fn exact_choi_rejects_wrong_phase_and_uncorrected_byproduct() {
    common::choi::exact::assert_wrong_phase_and_uncorrected_byproduct_rejected();
}
