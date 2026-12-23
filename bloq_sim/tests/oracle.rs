//! Compare physical-qubit dynamics with a full state vector, including every
//! Pauli expectation at checkpoints. No access to frame or component storage.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4, FRAC_PI_8};

use bloq_sim::{
    Instruction, MeasureResult, Pauli, PauliBasis, PauliString, SimError, TableauSimulator,
};

const EPS: f64 = 1e-9;
const AXES: [Pauli; 4] = [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z];

#[test]
fn all_commuting_controls_including_overlapping_products() -> Result<(), SimError> {
    // (I + A + B - AB)/2 implements B on the negative eigenspace of A.
    let mut seed = TableauSimulator::new(2);
    let mut vector = Vector::zero(2);
    for i in 0..2 {
        let word = Word::single(2, i, Pauli::X);
        let angle = 0.24 + i as f64 * 0.13;
        seed.pauli_rotation(&word.observable(), angle)?;
        vector.rotate(&word, angle);
        seed.t(i)?;
        vector.rotate(&Word::single(2, i, Pauli::Z), FRAC_PI_8);
    }
    for a in 0..16 {
        for b in 0..16 {
            let (p, q) = (Word::from_index(2, a), Word::from_index(2, b));
            let (axis, target) = (p.observable(), q.observable());
            if !axis.commutes_with(&target) {
                continue;
            }
            let mut sim = seed.clone();
            sim.controlled_pauli(&axis, &target)?;
            let (u, v) = (vector.pauli(&p), vector.pauli(&q));
            let w = u.pauli(&q);
            let mut expected = Vector::zero(2);
            for (i, entry) in expected.0.iter_mut().enumerate() {
                *entry = std::array::from_fn(|j| {
                    (vector.0[i][j] + u.0[i][j] + v.0[i][j] - w.0[i][j]) * 0.5
                });
            }
            let bases = [PauliBasis::X, PauliBasis::Y, PauliBasis::Z];
            let mut local = seed.clone();
            let single_sites = (1..=3).contains(&a) && b > 0 && b % 4 == 0;
            if single_sites {
                local.gate2(bases[a - 1], bases[b / 4 - 1], 0, 1)?;
            }
            for obs in 0..16 {
                let word = Word::from_index(2, obs);
                let value = expected.expectation(&word);
                let observed = sim.peek_observable_expectation(&word.observable())?;
                assert!((value - observed).abs() < EPS, "{axis}, {target}, {word:?}");
                if single_sites {
                    let direct = local.peek_observable_expectation(&word.observable())?;
                    assert!((value - direct).abs() < EPS, "{axis}, {target}, {word:?}");
                }
            }
        }
    }
    Ok(())
}

#[derive(Debug)]
struct Word {
    factors: Vec<Pauli>,
    negative: bool,
}

impl Word {
    fn single(n: usize, q: usize, axis: Pauli) -> Self {
        let mut factors = vec![Pauli::I; n];
        factors[q] = axis;
        Self {
            factors,
            negative: false,
        }
    }

    fn from_index(n: usize, index: usize) -> Self {
        Self {
            factors: (0..n).map(|q| AXES[(index >> (2 * q)) & 3]).collect(),
            negative: index >> (2 * n) != 0,
        }
    }

    fn observable(&self) -> PauliString {
        let mut product =
            PauliString::from_terms(self.factors.len(), self.factors.iter().copied().enumerate());
        if self.negative {
            product.phase_shift(2);
        }
        product
    }
}

// Little-endian computational basis. Each entry is [real, imaginary].
struct Vector(Vec<[f64; 2]>);

impl Vector {
    fn zero(n: usize) -> Self {
        let mut amplitudes = vec![[0.0, 0.0]; 1 << n];
        amplitudes[0][0] = 1.0;
        Self(amplitudes)
    }

    fn pauli(&self, word: &Word) -> Self {
        let mut result = vec![[0.0; 2]; self.0.len()];
        for (i, mut value) in self.0.iter().copied().enumerate() {
            if value == [0.0; 2] {
                continue;
            }
            let mut j = i;
            for (q, axis) in word.factors.iter().enumerate() {
                let [r, s] = value;
                let one = i & (1 << q) != 0;
                value = match axis {
                    Pauli::I => value,
                    Pauli::X => {
                        j ^= 1 << q;
                        value
                    }
                    Pauli::Y => {
                        j ^= 1 << q;
                        if one { [s, -r] } else { [-s, r] }
                    }
                    Pauli::Z => {
                        if one {
                            [-r, -s]
                        } else {
                            value
                        }
                    }
                };
            }
            result[j] = if word.negative {
                value.map(|x| -x)
            } else {
                value
            };
        }
        Self(result)
    }

    fn expectation(&self, word: &Word) -> f64 {
        self.0
            .iter()
            .zip(self.pauli(word).0)
            .map(|([r, s], [x, y])| r * x + s * y)
            .sum()
    }

    fn rotate(&mut self, word: &Word, angle: f64) {
        let (s, c) = angle.sin_cos();
        let p = self.pauli(word);
        for (v, [x, y]) in self.0.iter_mut().zip(p.0) {
            *v = [c * v[0] + s * y, c * v[1] - s * x];
        }
    }

    fn project(&mut self, word: &Word, result: MeasureResult) {
        // Norm of the projected vector independently checks the Born weight.
        let sign = if result.outcome { -1.0 } else { 1.0 };
        let p = self.pauli(word);
        for (v, [x, y]) in self.0.iter_mut().zip(p.0) {
            *v = [v[0].midpoint(sign * x), v[1].midpoint(sign * y)];
        }
        let weight: f64 = self.0.iter().flatten().map(|x| x * x).sum();
        assert!(
            weight > 1e-14 && (weight - result.probability).abs() < EPS,
            "{word:?} had weight {weight}, reported {result:?}"
        );
        if (weight - 1.0).abs() < 1e-12 || weight < 1.0 - 1e-7 {
            assert_eq!(result.deterministic, (1.0 - weight).abs() < EPS);
        }
        let norm = weight.sqrt();
        for value in self.0.iter_mut().flatten() {
            *value /= norm;
        }
    }

    fn h(&mut self, q: usize) {
        for i in 0..self.0.len() {
            if i & (1 << q) == 0 {
                let j = i | (1 << q);
                for k in 0..2 {
                    let (a, b) = (self.0[i][k], self.0[j][k]);
                    self.0[i][k] = (a + b) * FRAC_1_SQRT_2;
                    self.0[j][k] = (a - b) * FRAC_1_SQRT_2;
                }
            }
        }
    }

    fn controlled_phase(&mut self, mask: usize) {
        for (i, value) in self.0.iter_mut().enumerate() {
            if i & mask == mask {
                *value = value.map(|x| -x);
            }
        }
    }

    fn swap(&mut self, a: usize, b: usize, imaginary: f64) {
        for i in 0..self.0.len() {
            if i & (1 << a) != 0 && i & (1 << b) == 0 {
                let j = i ^ (1 << a) ^ (1 << b);
                self.0.swap(i, j);
                if imaginary != 0.0 {
                    for k in [i, j] {
                        let [r, s] = self.0[k];
                        self.0[k] = [-imaginary * s, imaginary * r];
                    }
                }
            }
        }
    }
}

// Independent of the simulator's random stream, so a change in draw count
// doesn't change which circuits we exercise.
struct Choices(u64);

impl Choices {
    fn pick(&mut self, limit: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 32) as usize % limit
    }

    fn step(&mut self, sim: &mut TableauSimulator, state: &mut Vector) -> Result<(), SimError> {
        let n = sim.num_qubits();
        let a = self.pick(n);
        let b = (a + 1 + self.pick((n - 1).max(1))) % n;
        let c = if (b + 1) % n == a {
            (b + 2) % n
        } else {
            (b + 1) % n
        };
        let z = Word::single(n, a, Pauli::Z);
        let word = Word::from_index(n, self.pick(2 << (2 * n)));
        let sign = if self.pick(2) == 0 { 1.0 } else { -1.0 };
        match self.pick(20) {
            0 => {
                if sign > 0.0 {
                    sim.s(a);
                } else {
                    sim.s_dag(a);
                }
                state.rotate(&z, sign * FRAC_PI_4);
            }
            1 if n >= 2 => {
                sim.cx(a, b)?;
                for i in 0..state.0.len() {
                    if i & (1 << a) != 0 && i & (1 << b) == 0 {
                        state.0.swap(i, i | (1 << b));
                    }
                }
            }
            2 if n >= 2 => {
                sim.cz(a, b)?;
                state.controlled_phase((1 << a) | (1 << b));
            }
            3 if n >= 2 => {
                sim.swap(a, b);
                state.swap(a, b, 0.0);
            }
            4 if n >= 2 => {
                if sign > 0.0 {
                    sim.iswap(a, b)?;
                } else {
                    sim.iswap_dag(a, b)?;
                }
                state.swap(a, b, sign);
            }
            5 | 6 if n >= 3 => {
                sim.ccz(a, b, c)?;
                state.controlled_phase((1 << a) | (1 << b) | (1 << c));
            }
            7 | 8 => {
                if sign > 0.0 {
                    sim.t(a)?;
                } else {
                    sim.t_dag(a)?;
                }
                state.rotate(&z, sign * FRAC_PI_8);
            }
            9 => {
                sim.t_pauli(&word.observable(), sign < 0.0)?;
                state.rotate(&word, sign * FRAC_PI_8);
            }
            10..=12 => {
                let angle = sign * self.pick(500) as f64 / 137.0;
                sim.pauli_rotation(&word.observable(), angle)?;
                state.rotate(&word, angle);
            }
            13 => state.project(&word, sim.measure_observable(&word.observable())?),
            14 => {
                // Keep both branches in the corpus without forcing outcomes
                // whose tiny norm would amplify roundoff in the reference.
                let mut desired = sign < 0.0;
                if sign * state.expectation(&word) < -0.999 {
                    desired = !desired;
                }
                let result = sim.postselect_observable(&word.observable(), desired)?;
                assert_eq!(result.outcome, desired);
                state.project(&word, result);
                assert!(matches!(
                    sim.postselect_observable(&word.observable(), !desired),
                    Err(SimError::PostselectImpossible { .. })
                ));
            }
            15 => {
                // Resets discard their result. Couple the same random draw to
                // a measurement on a clone, then project the vector explicitly.
                let axis = AXES[1 + self.pick(3)];
                let local = Word::single(n, a, axis);
                let result = sim.clone().measure_observable(&local.observable())?;
                state.project(&local, result);
                if result.outcome {
                    let correction = if axis == Pauli::Z { Pauli::X } else { Pauli::Z };
                    *state = state.pauli(&Word::single(n, a, correction));
                }
                match axis {
                    Pauli::X => sim.reset_x(a)?,
                    Pauli::Y => sim.reset_y(a)?,
                    Pauli::Z => sim.reset_z(a)?,
                    Pauli::I => unreachable!(),
                }
            }
            16 => {
                let batch = sim.apply_batch(&[Instruction::RandomPauli {
                    probabilities: vec![0.375],
                    alternatives: vec![word.observable()],
                    heralded: true,
                }])?;
                let record = batch.records[0];
                assert_eq!(
                    record.probability,
                    if record.outcome { 0.375 } else { 0.625 }
                );
                if record.outcome {
                    *state = state.pauli(&word);
                }
            }
            17 => {
                let batch = sim.apply_batch(&[Instruction::MeasureWithReadoutError {
                    observable: word.observable(),
                    probability: 1.0,
                }])?;
                let mut raw = batch.records[0];
                raw.outcome = !raw.outcome;
                state.project(&word, raw);
            }
            _ => {
                sim.h(a);
                state.h(a);
            }
        }
        Ok(())
    }
}

#[test]
fn interactive_circuits_match_physical_state_vector() -> Result<(), SimError> {
    for n in 1..=6 {
        for seed in [13, 71, 526] {
            let mut sim = TableauSimulator::with_seed(n, seed);
            let mut state = Vector::zero(n);
            let mut choices = Choices(seed);
            for q in 0..n {
                sim.h(q);
                sim.t(q)?;
                state.h(q);
                state.rotate(&Word::single(n, q, Pauli::Z), FRAC_PI_8);
            }
            for step in 0..=144 {
                if step > 0 {
                    choices.step(&mut sim, &mut state)?;
                }
                let check = |word: Word| -> Result<(), SimError> {
                    let actual = sim.peek_observable_expectation(&word.observable())?;
                    let expected = state.expectation(&word);
                    assert!(
                        (expected - actual).abs() < EPS,
                        "n={n}, seed={seed}, step={step}, {word:?}: {expected} != {actual}"
                    );
                    Ok(())
                };
                if step % 48 == 0 {
                    // The complete set determines the state up to global phase
                    // without asking the engine for amplitudes.
                    for index in 0..1 << (2 * n) {
                        check(Word::from_index(n, index))?;
                    }
                } else {
                    check(Word::single(n, choices.pick(n), AXES[1 + choices.pick(3)]))?;
                    check(Word::from_index(n, choices.pick(2 << (2 * n))))?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn overlapping_rotations_across_words_match_a_small_register() -> Result<(), SimError> {
    use Pauli::{X, Y, Z};
    let sites = [1, 30, 63, 64, 65, 95, 127, 128];
    let physical = |word: &Word| {
        let mut p =
            PauliString::from_terms(129, sites.into_iter().zip(word.factors.iter().copied()));
        if word.negative {
            p.phase_shift(2);
        }
        p
    };
    let n = sites.len();
    let mut sim = TableauSimulator::with_seed(129, 8);
    for pass in 0..3 {
        let mut state = Vector::zero(n);
        // Each edge brings a fresh flip. Alternate Y pivots and signs,
        // then project and correct all sites before the next chain.
        for j in 0..n - 1 {
            let mut word = Word::single(n, j, if (j + pass) % 2 == 0 { X } else { Y });
            word.factors[j + 1] = if j % 3 == 0 { X } else { Y };
            word.factors[(j + n - 1) % n] = Z;
            word.negative = (pass + j) % 2 == 1;
            sim.pauli_rotation(&physical(&word), 0.34)?;
            state.rotate(&word, 0.34);
        }
        for &(a, b) in &[(0, 6), (1, 4), (7, 2)] {
            sim.h(sites[a]);
            state.h(a);
            sim.cz(sites[a], sites[b])?;
            state.controlled_phase((1 << a) | (1 << b));
        }
        for j in (0..n).rev() {
            for axis in [X, Y, Z] {
                let mut word = Word::single(n, j, axis);
                for k in 0..=j {
                    let expected = state.expectation(&word);
                    let actual = sim.peek_observable_expectation(&physical(&word))?;
                    assert!((actual - expected).abs() < EPS, "{word:?}");
                    word.factors[k] = Y;
                }
            }
            let result = sim.measure(sites[j])?;
            state.project(&Word::single(n, j, Z), result);
            if result.outcome {
                sim.x(sites[j]);
                state = state.pauli(&Word::single(n, j, X));
            }
        }
        assert_eq!(sim.rank(), 1);
    }
    Ok(())
}

#[test]
fn sparse_evolution_and_return_to_dense_match_physical_vector() -> Result<(), SimError> {
    use Pauli::{X, Y, Z};
    const N: usize = 17;
    let word = |terms: &[(usize, Pauli)], negative| {
        let mut factors = vec![Pauli::I; N];
        for &(q, p) in terms {
            factors[q] = p;
        }
        Word { factors, negative }
    };
    let check = |sim: &TableauSimulator, state: &Vector, axis: &Word| -> Result<(), SimError> {
        let expected = state.expectation(axis);
        let actual = sim.peek_observable_expectation(&axis.observable())?;
        assert!(
            (actual - expected).abs() < EPS,
            "{axis:?}: {actual} != {expected}"
        );
        Ok(())
    };
    let mut sim = TableauSimulator::with_seed(N, 82);
    let mut state = Vector::zero(1);

    // Grow the physical vector one zero site at a time. XX + YY spreads
    // one excitation, keeping the vacuum and the full affine span.
    let first = Word::single(N, 0, X);
    sim.pauli_rotation(&first.observable(), 0.41)?;
    state.rotate(&first, 0.41);
    for q in 1..N {
        state.0.resize(1 << (q + 1), [0.; 2]);
        let angle = (1. / ((N + 1 - q) as f64).sqrt()).acos() / 2.;
        for basis in [X, Y] {
            let exchange = word(&[(q - 1, basis), (q, basis)], false);
            sim.pauli_rotation(&exchange.observable(), angle)?;
            state.rotate(&exchange, angle);
        }
    }
    assert_eq!((sim.max_component_qubits(), sim.rank()), (N, N + 1));

    // The signed rotation populates |111> on the CCZ sites. XXX detects
    // the phase of that sector relative to the vacuum.
    let axis = word(&[(0, X), (7, Z), (8, Y), (16, X)], true);
    let coherence = word(&[(0, X), (8, X), (16, X)], false);
    let rng = sim.rng_state();
    sim.set_rank_cap(N + 1);
    assert!(matches!(
        sim.pauli_rotation(&axis.observable(), 0.27),
        Err(SimError::RankOverflow { .. })
    ));
    // The first Z rotation fits. Turning the second site into an X
    // rotation forces overflow after the fallback has started.
    sim.h(16);
    assert!(matches!(
        sim.ccz(0, 16, 8),
        Err(SimError::RankOverflow { .. })
    ));
    sim.h(16);
    assert_eq!(sim.rng_state(), rng);
    assert_eq!(sim.rank(), N + 1);
    check(&sim, &state, &coherence)?;
    check(&sim, &state, &Word::single(N, 0, Y))?;
    sim.set_rank_cap(256);
    sim.pauli_rotation(&axis.observable(), 0.27)?;
    state.rotate(&axis, 0.27);
    check(&sim, &state, &coherence)?;
    assert_eq!(sim.max_component_qubits(), N);
    sim.ccz(0, 8, 16)?;
    state.controlled_phase(1 | (1 << 8) | (1 << 16));
    check(&sim, &state, &coherence)?;

    let sampled = sim.measure_observable(&coherence.observable())?;
    state.project(&coherence, sampled);
    assert_eq!(sim.max_component_qubits(), N - 1);
    let parity = word(&[(0, Z), (8, Z)], true);
    check(&sim, &state, &parity)?;
    let selected = sim.postselect_observable(&parity.observable(), true)?;
    assert!(selected.outcome);
    state.project(&parity, selected);
    check(&sim, &state, &Word::single(N, 7, X))?;
    check(&sim, &state, &word(&[(7, Z), (8, Z), (16, Z)], false))?;
    Ok(())
}

// A four-site vector recorded from the pre-migration 0.2.3 engine. Compare
// every Pauli coordinate to avoid imposing a global phase convention.
#[test]
fn reference_vector_and_seeded_branches() -> Result<(), SimError> {
    let vector = Vector(vec![
        [0.16591463570648618, 0.18700891331266517],
        [-0.05914241050342374, -0.14278240954880228],
        [-0.29378113851572785, -0.12168813194262335],
        [-0.249554634751865, -0.01491590673956074],
        [0.1216881319426233, 0.2937811385157279],
        [0.16591463570648624, 0.18700891331266534],
        [-0.24955463475186485, -0.01491590673956069],
        [0.14278240954880234, 0.05914241050342357],
        [0.24955463475186496, -0.01491590673956066],
        [0.29378113851572785, -0.1216881319426233],
        [-0.05914241050342363, 0.14278240954880234],
        [0.16591463570648624, -0.18700891331266523],
        [0.14278240954880228, -0.05914241050342363],
        [-0.2495546347518649, 0.01491590673956066],
        [-0.1659146357064863, 0.18700891331266528],
        [-0.12168813194262333, 0.2937811385157279],
    ]);
    for (seed, bits, expected) in [
        (0, [true, false, false, true], 0.2184414565420222),
        (42, [true, false, false, false], -0.2184414565420222),
        (0xc0ffee, [true, true, true, false], -0.6315521856694394),
    ] {
        let mut sim = TableauSimulator::with_seed(4, seed);
        for q in 0..4 {
            sim.h(q);
            sim.t(q)?;
        }
        sim.ccz(0, 2, 3)?;
        sim.iswap(0, 1)?;
        sim.s_dag(2);
        let axis = PauliString::try_from("-IYZX")?;
        sim.pauli_rotation(&axis, 0.333)?;
        for (q, outcome) in [2, 3, 0, 1].into_iter().zip(bits) {
            let record = sim.measure(q)?;
            assert_eq!(record.outcome, outcome);
            assert!((record.probability - 0.5).abs() < EPS);
            sim.h(q);
            sim.cx(q, (q + 1) % 4)?;
            sim.t_dag(q)?;
        }
        assert!((sim.peek_observable_expectation(&axis)? - expected).abs() < EPS);
        if seed == 0 {
            for i in 0..256 {
                let p = Word::from_index(4, i);
                let actual = sim.peek_observable_expectation(&p.observable())?;
                assert!((actual - vector.expectation(&p)).abs() < EPS, "{p:?}");
            }
        }
    }
    Ok(())
}
