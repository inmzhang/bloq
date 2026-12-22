use bloq_sim::{
    BatchOutcome, Gate1Q, Instruction as Op,
    PauliBasis::{X, Y, Z},
    PauliString, SimError, SimRng, TableauSimulator,
};

fn same(a: &TableauSimulator, b: &TableauSimulator) -> Result<(), SimError> {
    assert_eq!(a.num_qubits(), b.num_qubits());
    assert_eq!(a.rank(), b.rank());
    assert_eq!(a.active_qubits(), b.active_qubits());
    assert_eq!(a.component_count(), b.component_count());
    assert_eq!(a.rng_state(), b.rng_state());
    for mask in 0..1 << (2 * a.num_qubits()) {
        let p = PauliString::from_terms(
            a.num_qubits(),
            (0..a.num_qubits()).filter_map(|q| {
                let digit = (mask >> (2 * q)) & 3;
                (digit != 0).then(|| (q, [X, Y, Z][digit - 1].into()))
            }),
        );
        let delta = a.peek_observable_expectation(&p)? - b.peek_observable_expectation(&p)?;
        assert!(delta.abs() < 1e-12, "state changed on {p}");
    }
    Ok(())
}

#[test]
fn invalid_operands_and_impossible_branches_never_extend_the_register() -> Result<(), SimError> {
    let mut s = TableauSimulator::with_seed(2, 81);
    s.h(0);
    s.t(0)?;
    let original = s.clone();
    for result in [
        s.peek_x(usize::MAX),
        s.peek_y(usize::MAX),
        s.peek_z(usize::MAX),
    ] {
        assert_eq!(
            result,
            Err(SimError::QubitIndexOutOfRange {
                index: usize::MAX,
                num_qubits: 2,
            })
        );
    }
    let mut p = PauliString::single(201, 200, bloq_sim::Pauli::Y);
    assert!(matches!(
        s.peek_observable_expectation(&p),
        Err(SimError::QubitIndexOutOfRange {
            index: 200,
            num_qubits: 2
        })
    ));
    p.phase_shift(1);
    assert_eq!(s.measure_observable(&p), Err(SimError::NonHermitianPauli));
    assert_eq!(s.t_pauli(&p, true), Err(SimError::NonHermitianPauli));
    assert!(
        matches!(s.pauli_rotation(&p,f64::NAN),Err(SimError::InvalidRotationAngle(v)) if v.is_nan())
    );
    assert_eq!(s.ccz(80, 81, 80), Err(SimError::RepeatedQubit(80)));
    assert_eq!(s.iswap_dag(81, 81), Err(SimError::RepeatedQubit(81)));
    assert!(matches!(
        s.postselect_z(64, true),
        Err(SimError::PostselectImpossible { .. })
    ));
    let mut x = PauliString::try_from("XI")?;
    let z = PauliString::try_from("ZI")?;
    assert_eq!(
        s.controlled_pauli(&x, &z),
        Err(SimError::NonCommutingControlledPaulis)
    );
    x.phase_shift(2);
    assert_eq!(
        s.controlled_pauli(&x, &x),
        Err(SimError::InvalidControlledPauli)
    );
    same(&s, &original)
}

#[test]
fn padded_products_grow_only_to_the_last_nonidentity_site() -> Result<(), SimError> {
    let mut sim = TableauSimulator::with_seed(1, 7);
    let mut axis = PauliString::single(193, 0, bloq_sim::Pauli::X);
    sim.pauli(&axis);
    assert_eq!(sim.num_qubits(), 1);
    axis.set(0, bloq_sim::Pauli::Z);
    assert_eq!(sim.peek_observable_expectation(&axis)?, -1.);
    axis.set(65, bloq_sim::Pauli::Z);
    assert_eq!(
        sim.peek_observable_expectation(&axis),
        Err(SimError::QubitIndexOutOfRange {
            index: 65,
            num_qubits: 1
        })
    );
    assert!(sim.measure_observable(&axis)?.outcome);
    assert_eq!(sim.num_qubits(), 66);
    Ok(())
}

// The first SplitMix64 word from this seed is zero.
const DRAW_ZERO: u64 = 0x61c8_8646_80b5_83eb;

#[test]
fn fixed_channels_and_weighted_alternatives_preserve_draw_counts() -> Result<(), SimError> {
    let mut sim = TableauSimulator::with_seed(1, DRAW_ZERO);
    let mut rng = sim.rng_state();
    sim.apply_batch(&[Op::PauliChannel1 {
        qubit: 0,
        probabilities: [0., 1., 0.],
    }])?;
    assert_eq!(sim.rng_state(), rng);
    assert_eq!(sim.peek_z(0)?, -1.);
    // A tiny first interval still owns draw zero even when the sum rounds to one.
    sim.apply_batch(&[Op::RandomPauli {
        alternatives: vec!["X".parse()?, "Z".parse()?],
        probabilities: vec![1e-18, 1.],
        heralded: false,
    }])?;
    assert_eq!(sim.peek_z(0)?, 1.);
    assert_eq!(rng.next_u64(), 0);
    assert_eq!(sim.rng_state(), rng);
    Ok(())
}

#[test]
fn depolarization_at_unit_probability_includes_the_largest_draw() -> Result<(), SimError> {
    // The first uniform draw is 1 - 2^-53, in the last bin (Z or ZZ).
    let seed = 0x3162_8af6_7b21_31ab;
    for op in [
        Op::Depolarize1 {
            qubit: 0,
            probability: 1.,
        },
        Op::Depolarize2 {
            first: 0,
            second: 1,
            probability: 1.,
        },
    ] {
        let mut sim = TableauSimulator::with_seed(2, seed);
        sim.h(0);
        sim.h(1);
        let pair = matches!(op, Op::Depolarize2 { .. });
        sim.apply_batch(&[op])?;
        assert_eq!(sim.peek_x(0)?, -1.);
        assert_eq!(sim.peek_x(1)?, if pair { -1. } else { 1. });
        let mut expected = SimRng::new(seed);
        expected.next_u64();
        assert_eq!(sim.rng_state(), expected);
    }
    Ok(())
}

#[test]
fn depolarization_skips_zero_and_preserves_tiny_firing_intervals() -> Result<(), SimError> {
    let mut sim = TableauSimulator::with_seed(2, DRAW_ZERO);
    let before = sim.clone();
    sim.apply_batch(&[
        Op::Depolarize1 {
            qubit: 0,
            probability: 0.,
        },
        Op::Depolarize2 {
            first: 0,
            second: 1,
            probability: 0.,
        },
    ])?;
    same(&sim, &before)?;

    // Dividing the smallest positive probability into bins would erase it.
    // A draw of zero still selects X and IX respectively.
    let probability = f64::from_bits(1);
    sim.apply_batch(&[Op::Depolarize1 {
        qubit: 0,
        probability,
    }])?;
    assert_eq!(sim.peek_z(0)?, -1.);
    sim.reseed_rng(DRAW_ZERO);
    sim.apply_batch(&[Op::Depolarize2 {
        first: 0,
        second: 1,
        probability,
    }])?;
    assert_eq!(sim.peek_z(0)?, -1.);
    assert_eq!(sim.peek_z(1)?, -1.);
    Ok(())
}

#[test]
fn rare_readout_and_postselection_keep_their_probability() -> Result<(), SimError> {
    let mut s = TableauSimulator::with_seed(2, DRAW_ZERO);
    let records = s
        .apply_batch(&[Op::Record {
            value: false,
            flip_probability: 1e-18,
        }])?
        .records;
    assert!(records[0].outcome);
    assert_eq!(records[0].probability, 1e-18);

    let theta = 1e-8_f64;
    s.pauli_rotation(&"XI".parse()?, theta)?;
    for epsilon in [1e-12, 0.3] {
        let mut branch = s.clone();
        branch.set_prune_epsilon(epsilon);
        let rare = branch.postselect_z(0, true)?;
        assert!((rare.probability - theta.sin().powi(2)).abs() < 1e-30);
        assert_eq!(branch.peek_z(0)?, -1.);
    }
    s.pauli_rotation(&"IX".parse()?, theta)?;
    let mut parity = PauliString::try_from("ZZ")?;
    parity.phase_shift(2);
    s.reseed_rng(DRAW_ZERO);
    let odd = s.measure_observable(&parity)?;
    assert!(!odd.outcome);
    assert!((odd.probability - (2. * theta).sin().powi(2) / 2.).abs() < 1e-30);
    assert_eq!(s.peek_observable_expectation(&parity)?, 1.);
    assert_eq!(s.rank(), 1);
    Ok(())
}

#[test]
fn near_eigenstate_uses_projected_weight_for_off_diagonal_measurements() -> Result<(), SimError> {
    use std::f64::consts::{FRAC_PI_4, FRAC_PI_8};
    let mut s = TableauSimulator::with_seed(2, DRAW_ZERO);
    let x: PauliString = "XI".parse()?;
    s.pauli_rotation(&x, FRAC_PI_4 + 1e-8)?;
    let branch = s.postselect_y(0, false)?;
    assert!((branch.probability - 1e-16).abs() < 1e-23);

    let mut s = TableauSimulator::with_seed(2, DRAW_ZERO);
    let ix = "IX".parse()?;
    let xx = "XX".parse()?;
    let zx = "ZX".parse()?;
    for (p, angle) in [
        (&x, FRAC_PI_8),
        (&ix, 0.23),
        (&xx, 0.15),
        (&x, FRAC_PI_8),
        (&xx, FRAC_PI_4 - 0.15),
    ] {
        s.pauli_rotation(p, angle)?;
    }
    // These rotations preserve the ZX eigenvalue, even if the norm drifts.
    for _ in 0..500 {
        s.pauli_rotation(&ix, 0.11)?;
    }
    s.set_prune_epsilon(0.);
    let before = s.clone();
    assert!(matches!(
        s.postselect_observable(&zx, false),
        Err(SimError::PostselectImpossible { .. })
    ));
    same(&s, &before)?;
    let result = s.measure_observable(&zx)?;
    assert!(result.outcome && result.deterministic);
    assert_eq!(result.probability, 1.);
    Ok(())
}

#[test]
fn failed_projection_and_ccz_restore_amplitudes_and_draws() -> Result<(), SimError> {
    let mut s = TableauSimulator::with_seed(3, 24);
    for q in 0..3 {
        s.h(q);
    }
    s.set_rank_cap(2);
    let before = s.clone();
    assert!(matches!(s.ccz(0, 1, 2), Err(SimError::RankOverflow { .. })));
    same(&s, &before)?;
    for q in 0..3 {
        s.t(q)?;
    }
    let before = s.clone();
    let zz = PauliString::try_from("ZZI")?;
    assert!(matches!(
        s.measure_observable(&zz),
        Err(SimError::RankOverflow { .. })
    ));
    assert!(matches!(
        s.t_pauli(&zz, false),
        Err(SimError::RankOverflow { .. })
    ));
    same(&s, &before)?;
    s.set_prune_epsilon(2.);
    assert!(matches!(
        s.measure(2),
        Err(SimError::EmptyStateAfterPruning { .. })
    ));
    assert!(matches!(
        s.t(0),
        Err(SimError::EmptyStateAfterPruning { .. })
    ));
    assert!(matches!(
        s.t_basis(X, 80, false),
        Err(SimError::EmptyStateAfterPruning { .. })
    ));
    same(&s, &before)
}

#[test]
fn failed_batches_leave_neither_a_prefix_nor_stale_results() -> Result<(), SimError> {
    let mut s = TableauSimulator::with_seed(2, 15);
    s.h(0);
    s.set_rank_cap(1);
    let before = s.clone();
    let prefix = [
        Op::MeasureBasis {
            basis: Z,
            qubit: 0,
            flip_probability: 0.3,
        },
        Op::Gate1 {
            gate: Gate1Q::H,
            qubit: 130,
        },
    ];
    let mut output = BatchOutcome::default();
    let mut donor = s.clone();
    donor.apply_batch_into(&prefix, &mut output)?;
    assert_eq!(output.records.len(), 1);
    for invalid in [
        Op::T {
            basis: Z,
            qubit: 130,
            adjoint: false,
        },
        Op::Expectation(PauliString::single(140, 139, bloq_sim::Pauli::X)),
        Op::ConditionalPauli {
            control: 1,
            basis: Z,
            qubit: 0,
        },
        Op::Depolarize2 {
            first: 0,
            second: 0,
            probability: 0.2,
        },
        Op::PauliChannel1 {
            qubit: 0,
            probabilities: [0.4; 3],
        },
        Op::Record {
            value: false,
            flip_probability: -1.,
        },
        Op::RandomPauli {
            probabilities: vec![0.5],
            alternatives: vec![],
            heralded: false,
        },
    ] {
        let mut ops = prefix.to_vec();
        ops.push(invalid);
        s.apply_batch_into(&ops, &mut output)
            .expect_err("bad instruction");
        assert_eq!(output, BatchOutcome::default());
        same(&s, &before)?;
    }
    Ok(())
}

#[test]
fn batches_track_peaks_and_classical_feedback_across_growth() -> Result<(), SimError> {
    let mut s = TableauSimulator::with_seed(1, 75);
    let batch = [
        Op::Gate1 {
            qubit: 0,
            gate: Gate1Q::H,
        },
        Op::Gate1 {
            qubit: 64,
            gate: Gate1Q::H,
        },
        Op::Gate1 {
            qubit: 128,
            gate: Gate1Q::H,
        },
        Op::Ccz {
            first: 0,
            second: 64,
            third: 128,
        },
        Op::Ccz {
            first: 64,
            second: 0,
            third: 128,
        },
        Op::Reset {
            basis: Z,
            qubit: 64,
        },
        Op::Record {
            value: false,
            flip_probability: 1.,
        },
        Op::ConditionalPauli {
            basis: Y,
            qubit: 64,
            control: 0,
        },
        Op::ISwap {
            first: 64,
            second: 128,
        },
        Op::ISwapDag {
            first: 128,
            second: 64,
        },
        Op::Swap {
            first: 64,
            second: 0,
        },
        Op::MeasureBasis {
            basis: Z,
            qubit: 0,
            flip_probability: 1.,
        },
        Op::Expectation(PauliString::try_from("Z")?),
    ];
    let out = s.apply_batch(&batch)?;
    assert_eq!(s.num_qubits(), 129);
    assert_eq!(out.max_rank, 8);
    assert_eq!(s.rank(), 1);
    assert_eq!(out.records.len(), 2);
    assert!(out.records[0].outcome && !out.records[1].outcome);
    assert!(out.records.iter().all(|m| m.deterministic));
    assert_eq!(out.expectation_values, [-1.]);
    assert_eq!(s.apply_batch(&[])?, BatchOutcome::default());
    Ok(())
}

#[test]
fn rng_moves_without_register_or_state_copy() -> Result<(), SimError> {
    assert_eq!(std::mem::size_of::<SimRng>(), 8);
    let mut rng = SimRng::new(0);
    assert_eq!(rng.next_u64(), 0xe220_a839_7b1d_cdaf);
    let mut s = TableauSimulator::with_seed(1, 0);
    s.measure(0)?;
    assert_eq!(s.rng_state(), rng);
    s.postselect_x(0, false)?;
    assert_eq!(s.rng_state(), rng);
    let mut other = TableauSimulator::new(75);
    other.h(74);
    other.set_rng_state(SimRng::new(rng.state()));
    assert_eq!(s.measure(0)?, other.measure(74)?);
    assert_eq!(s.rng_state(), other.rng_state());
    Ok(())
}
