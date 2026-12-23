//! Public diagnostics and analytical states that exercise the storage boundaries.

use bloq_sim::{
    Pauli::{X, Y, Z},
    PauliBasis, PauliString, SimError, TableauSimulator,
};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4};

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
}

#[test]
fn weak_rotations_accumulate_without_premature_factorization() -> Result<(), SimError> {
    let x: PauliString = "X".parse()?;
    for (epsilon, angle) in [(0., 9e-13), (1e-12, FRAC_PI_4 + 6e-13)] {
        let mut s = TableauSimulator::with_seed(1, 42);
        s.set_prune_epsilon(epsilon);
        for _ in 0..10_000 {
            s.pauli_rotation(&x, angle)?;
        }
        close(s.peek_y(0)?, -(20_000. * angle).sin());
        assert_eq!(s.rank(), 2);
    }
    let mut s = TableauSimulator::with_seed(2, 42);
    for q in 0..2 {
        s.h(q);
        s.t(q)?;
    }
    let zz = "ZZ".parse()?;
    for _ in 0..10_000 {
        s.pauli_rotation(&zz, 6e-13)?;
    }
    assert_eq!(s.component_count(), 1);
    close(
        s.peek_observable_expectation(&"YZ".parse()?)?,
        1.2e-8_f64.sin() * FRAC_1_SQRT_2,
    );
    Ok(())
}

#[test]
fn independent_magic_and_inactive_syndromes_do_not_build_a_joint_vector() -> Result<(), SimError> {
    let n = 1025;
    let mut sim = TableauSimulator::with_seed(n, 5);
    sim.set_rank_cap(2);
    for q in 0..128 {
        sim.h(q);
        sim.t(q)?;
    }
    assert_eq!(sim.component_count(), 128);
    assert_eq!(sim.active_qubits(), 128);
    assert_eq!(sim.max_component_qubits(), 1);
    assert_eq!(sim.rank(), 2);
    assert_eq!(sim.effective_rank(), usize::MAX);
    let axes = PauliString::from_terms(n, [(0, X), (63, Y), (64, X), (127, Y)]);
    close(sim.peek_observable_expectation(&axes)?, 0.25);

    // The rest of this rotation touches four existing components, yet
    // an inactive flip can carry it entirely in a fresh factor.
    let mut axis = axes.clone();
    axis.set(1024, Y);
    axis.phase_shift(2);
    sim.t_pauli(&axis, false)?;
    assert_eq!(sim.component_count(), 129);
    close(sim.peek_z(1024)?, FRAC_1_SQRT_2);
    sim.t_pauli(&axis, true)?;
    assert_eq!(sim.component_count(), 128);
    for q in 128..n {
        sim.h(q);
        sim.cz(q, q % 128)?;
        assert_eq!(sim.peek_z(q)?, 0.);
        let m = sim.measure(q)?;
        assert_eq!(m.probability, 0.5);
        assert!(sim.measure(q)?.deterministic);
        if m.outcome {
            sim.z(q % 128);
        }
        sim.reset(q)?;
    }
    close(sim.peek_observable_expectation(&axes)?, 0.25);
    for q in 0..128 {
        sim.t_dag(q)?;
        close(sim.peek_x(q)?, 1.);
    }
    assert_eq!(sim.rank(), 1);
    assert_eq!(sim.active_qubits(), 0);
    assert_eq!(sim.component_count(), 0);
    assert_eq!(sim.max_component_qubits(), 0);
    Ok(())
}

#[test]
fn branches_resume_control_runs_after_cloning_and_growth() -> Result<(), SimError> {
    let mut sim = TableauSimulator::with_seed(129, 4);
    let axes = (0..8)
        .map(|i| PauliString::from_terms(129, [(i, X), (64 + i, Y)]))
        .collect::<Vec<_>>();
    for axis in &axes[..4] {
        sim.t_pauli(axis, false)?;
    }
    // Resume both a live control run and one interrupted by a row swap.
    for interrupted in [false, true] {
        if interrupted {
            sim.h(128);
        }
        let mut branch = sim.clone();
        for axis in &axes[4..] {
            branch.t_pauli(axis, false)?;
        }
        for axis in axes.iter().rev() {
            branch.t_pauli(axis, true)?;
        }
        assert_eq!(branch.rank(), 1);
        for q in 0..128 {
            close(branch.peek_z(q)?, 1.);
        }
        if interrupted {
            close(branch.peek_x(128)?, 1.);
        }
        branch.postselect_z(193, false)?;
        assert_eq!(branch.num_qubits(), 194);
        assert_eq!(branch.rng_state(), sim.rng_state());
        assert_eq!(sim.active_qubits(), 4);
    }
    Ok(())
}

#[test]
fn fresh_pivot_can_entangle_with_and_release_old_magic() -> Result<(), SimError> {
    let mut sim = TableauSimulator::with_seed(67, 13);
    for q in [0, 65] {
        sim.h(q);
        sim.t(q)?;
    }
    sim.cx(0, 66)?;
    sim.h(66);
    sim.t(66)?;
    assert_eq!((sim.component_count(), sim.active_qubits()), (3, 3));
    sim.t_dag(66)?;
    sim.h(66);
    sim.cx(0, 66)?;
    assert_eq!(sim.component_count(), 2);
    close(sim.peek_x(0)?, FRAC_1_SQRT_2);
    close(sim.peek_z(66)?, 1.);
    Ok(())
}

#[test]
fn reversible_join_and_both_projection_directions() -> Result<(), SimError> {
    let mut sim = TableauSimulator::with_seed(8, 12);
    for q in 0..3 {
        sim.h(q);
        sim.t(q)?;
    }
    let zz = PauliString::from_terms(8, [(0, Z), (1, Z)]);
    sim.t_pauli(&zz, false)?;
    assert_eq!((sim.component_count(), sim.max_component_qubits()), (2, 2));
    sim.t_pauli(&zz, true)?;
    assert_eq!((sim.component_count(), sim.max_component_qubits()), (3, 1));
    // Physical X acts diagonally in the current (Hadamard) frame.
    let diagonal = PauliString::from_terms(8, [(0, X), (1, X)]);
    let result = sim.postselect_observable(&diagonal, false)?;
    close(result.probability, 0.75);
    assert_eq!(sim.active_qubits(), 2);
    close(sim.peek_observable_expectation(&diagonal)?, 1.);
    let result = sim.postselect_z(2, true)?;
    close(result.probability, 0.5);
    assert_eq!(sim.active_qubits(), 1);
    sim.reset_x(0)?;
    assert_eq!(sim.rank(), 1);
    Ok(())
}

#[test]
fn affine_parity_compression_after_cancellation() -> Result<(), SimError> {
    let mut sim = TableauSimulator::new(4);
    let axes = ["XIII", "IXII", "IIXI", "IIIX"].map(str::parse::<PauliString>);
    for axis in axes.iter().flatten() {
        sim.pauli_rotation(axis, 0.28)?;
    }
    let all: PauliString = "XXXX".parse()?;
    sim.pauli_rotation(&all, 0.19)?;
    assert_eq!(sim.max_component_qubits(), 4);
    for axis in axes {
        sim.pauli_rotation(&axis?, -0.28)?;
    }
    // Only 0000 and 1111 still carry amplitude.
    assert_eq!(sim.max_component_qubits(), 1);
    assert_eq!(sim.active_qubits(), 1);
    for q in 0..4 {
        close(sim.peek_z(q)?, 0.38_f64.cos());
    }
    close(sim.peek_observable_expectation(&"ZZZZ".parse()?)?, 1.);
    sim.pauli_rotation(&all, -0.19)?;
    assert_eq!(sim.active_qubits(), 0);
    for q in 0..4 {
        close(sim.peek_z(q)?, 1.);
    }
    Ok(())
}

#[test]
fn large_quarter_turn_checks_the_absorbed_rank() -> Result<(), SimError> {
    let mut sim = TableauSimulator::new(1);
    let x = "X".parse()?;
    sim.set_rank_cap(0);
    assert!(matches!(
        sim.pauli_rotation(&x, 17.0 * FRAC_PI_4),
        Err(SimError::RankOverflow { rank: 1, cap: 0 })
    ));
    sim.set_rank_cap(1);
    sim.pauli_rotation(&x, 17.0 * FRAC_PI_4)?;
    assert_eq!(sim.rank(), 1);
    close(sim.peek_y(0)?, -1.);
    Ok(())
}

#[test]
fn hidden_graph_stabilizers_and_exact_quarter_turns_return_to_rank_one() -> Result<(), SimError> {
    let mut sim = TableauSimulator::new(3);
    // Synthesize a Clifford using non-Clifford phases on a connected support.
    for q in 0..3 {
        sim.h(q);
        sim.t(q)?;
    }
    let zz: PauliString = "ZZI".parse()?;
    let yz: PauliString = "IZZ".parse()?;
    for p in [&zz, &yz, &zz, &yz] {
        sim.t_pauli(p, false)?;
    }
    for q in 0..3 {
        sim.t(q)?;
    }
    assert_eq!(sim.rank(), 1);
    assert_eq!(sim.active_qubits(), 0);
    for p in [&yz, &zz] {
        sim.pauli_rotation(p, -FRAC_PI_4)?;
    }
    for q in 0..3 {
        close(sim.peek_y(q)?, 1.);
    }
    sim.ccz(0, 1, 2)?;
    assert!(sim.rank() > 1);
    sim.ccz(0, 1, 2)?;
    assert_eq!(sim.rank(), 1);
    for q in 0..3 {
        close(sim.peek_y(q)?, 1.);
    }
    Ok(())
}

#[test]
fn pruning_keeps_the_relative_weights_of_the_surviving_support() -> Result<(), SimError> {
    let n = 8;
    let mut sim = TableauSimulator::new(n);
    let angle = 0.2_f64;
    for q in 0..n {
        sim.pauli_rotation(&PauliString::single(n, q, X), angle)?;
    }
    // A diagonal rotation joins the factors without changing magnitudes.
    // Keep the vacuum and all single excitations, then revisit the zeros.
    sim.set_prune_epsilon(0.04);
    let all_z = PauliString::from_terms(n, (0..n).map(|q| (q, Z)));
    let odds = angle.tan().powi(2);
    let excitation = odds / (1. + n as f64 * odds);
    for rotation in [0.23, -0.23] {
        sim.pauli_rotation(&all_z, rotation)?;
        assert_eq!(sim.rank(), n + 1);
        close(sim.peek_z(0)?, 1. - 2. * excitation);
    }
    close(sim.postselect_z(0, true)?.probability, excitation);
    assert_eq!(sim.rank(), 1);
    Ok(())
}

#[test]
fn graph_vertices_reduce_at_any_position_and_across_the_sparse_boundary() -> Result<(), SimError> {
    for (n, pivot) in [(17, 0), (2, 1)] {
        let mut sim = TableauSimulator::new(n);
        for q in 0..n {
            sim.t_basis(PauliBasis::X, q, false)?;
        }
        // Conjugating X on the pivot by a quarter turn about all Zs
        // gives Y there and Z elsewhere. Finish its second T in this frame.
        let mut axis = PauliString::from_terms(n, (0..n).map(|q| (q, Z)));
        sim.t_pauli(&axis, false)?;
        sim.t_pauli(&axis, false)?;
        axis.set(pivot, Y);
        sim.t_pauli(&axis, false)?;
        axis.set(pivot, X);
        close(sim.peek_observable_expectation(&axis)?, 1.);
        assert_eq!(sim.active_qubits(), n - 1);
        assert_eq!(sim.rank(), 1 << (n - 1));
    }
    Ok(())
}

/// Distribute a single excitation with exchange rotations. The vacuum
/// amplitude keeps the affine span full even though only n+1 keys survive.
fn single_excitation(n: usize) -> Result<TableauSimulator, SimError> {
    let mut sim = TableauSimulator::with_seed(n + 1, 82);
    sim.pauli_rotation(&PauliString::single(n, 0, X), 0.41)?;
    for q in 1..n {
        let angle = (1. / ((n + 1 - q) as f64).sqrt()).acos() / 2.;
        for basis in [X, Y] {
            let p = PauliString::from_terms(n, [(q - 1, basis), (q, basis)]);
            sim.pauli_rotation(&p, angle)?;
        }
    }
    Ok(sim)
}

#[test]
fn sparse_projection_counts_each_pair_once_when_squared_magnitudes_underflow()
-> Result<(), SimError> {
    let mut sim = TableauSimulator::with_seed(18, 0);
    sim.h(0);
    sim.t(0)?;
    for q in 1..18 {
        sim.pauli_rotation(&PauliString::single(18, q, X), FRAC_PI_2 - 1e-11)?;
    }
    // Products of the tiny zero amplitudes can have a vanishing squared
    // magnitude while their partners carry nearly all the probability.
    let result = sim.postselect_observable(&"ZXXXXXXXXXXXXXXXXX".parse()?, false)?;
    close(result.probability, 0.5);
    let xz = sim.peek_observable_expectation(&"XZIIIIIIIIIIIIIIII".parse()?)?;
    assert_eq!(sim.rank(), 36, "XZ expectation was {xz}");
    close(xz, -FRAC_1_SQRT_2);
    Ok(())
}

#[test]
fn sparse_64_bit_keys_and_projection_back_to_dense() -> Result<(), SimError> {
    let n = 64;
    let mut sim = single_excitation(n)?;
    assert_eq!((sim.max_component_qubits(), sim.rank()), (n, n + 1));
    let excitation = 0.41_f64.sin().powi(2) / n as f64;
    for q in 0..n {
        close(sim.peek_z(q)?, 1. - 2. * excitation);
    }
    close(sim.peek_x(n - 1)?, 0.82_f64.sin() / 8.);
    let mut offdiag = sim.clone();
    let chosen = offdiag.postselect_x(n - 1, false)?;
    close(chosen.probability, 0.5 + 0.82_f64.sin() / 16.);
    close(offdiag.peek_x(n - 1)?, 1.);
    assert!(offdiag.active_qubits() < n);
    let mut one = sim.clone();
    close(one.postselect_z(n - 1, true)?.probability, excitation);
    assert_eq!(one.rank(), 1);
    for q in 0..n - 1 {
        close(one.peek_z(q)?, 1.);
    }
    for q in (0..n).rev() {
        let p = excitation / (1. - (n - 1 - q) as f64 * excitation);
        close(sim.postselect_z(q, false)?.probability, 1. - p);
        assert_eq!(sim.active_qubits(), q);
        assert_eq!(sim.rank(), q + 1);
    }
    Ok(())
}

#[test]
fn simultaneous_64_site_support_does_not_limit_independent_components() -> Result<(), SimError> {
    let mut sim = single_excitation(64)?;
    sim.t_basis(PauliBasis::X, 64, false)?;
    assert_eq!(sim.active_qubits(), 65);
    assert_eq!(sim.component_count(), 2);
    let mut op = PauliString::from_terms(65, [(63, Z), (64, Z)]);
    op.phase_shift(2);
    let before = sim.peek_observable_expectation(&op)?;
    let rng = sim.rng_state();
    assert!(matches!(
        sim.measure_observable(&op),
        Err(SimError::ComponentTooWide { qubits: 65 })
    ));
    assert_eq!(rng, sim.rng_state());
    close(sim.peek_observable_expectation(&op)?, before);
    Ok(())
}
