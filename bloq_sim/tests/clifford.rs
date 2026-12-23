//! Forward stabilizer generators provide a reference independent of the
//! simulator's inverse Clifford frame, including across packed word boundaries.

use bloq_sim::Pauli::{I, X, Y, Z};
use bloq_sim::{Pauli, PauliString, SimError, TableauSimulator};

#[test]
fn signed_images_of_every_single_site_clifford() -> Result<(), SimError> {
    use bloq_sim::Gate1Q::*;
    let gates = [
        X, Y, Z, H, S, SDag, SqrtX, SqrtXDag, SqrtY, SqrtYDag, Hxy, Hyz, Hnxy, Hnxz, Hnyz, Cxyz,
        Czyx, Cnxyz, Cxnyz, Cxynz, Cnzyx, Cznyx, Czynx,
    ];
    let mut images = std::collections::HashSet::new();
    for gate in gates {
        let (x, z) = gate.images();
        assert!(images.insert((x, z)));
        for (plus, (axis, negative)) in [(true, x), (false, z)] {
            let mut sim = TableauSimulator::new(1);
            if plus {
                sim.h(0);
            }
            sim.gate1(gate, 0);
            let m = sim.measure_basis(axis, 0)?;
            assert!(m.deterministic);
            assert_eq!(m.outcome, negative, "{gate:?}, plus={plus}");
            sim.gate1(gate.inverse(), 0);
            assert_eq!(if plus { sim.peek_x(0)? } else { sim.peek_z(0)? }, 1.);
        }
    }
    Ok(())
}

#[test]
fn dense_clifford_products_survive_projection_and_growth() -> Result<(), SimError> {
    for n in [64, 129, 256, 513] {
        let mut sim = TableauSimulator::with_seed(n, 55);
        let mut rows: Vec<_> = (0..n).map(|q| Generator::single(n, q, Z)).collect();
        for q in 1..n {
            sim.cx(0, q)?;
            for row in &mut rows {
                row.cx(0, q);
            }
        }
        // Mix the entire X row and grow across a word boundary.
        sim.cx(n - 1, 0)?;
        sim.h(0);
        sim.s(0);
        sim.h(n + 64);
        for row in &mut rows {
            row.cx(n - 1, 0);
            row.h(0);
            row.s(0);
        }
        for q in [0, 4, n / 2, n - 1] {
            let mut axis = Generator::single(n, q, X);
            axis.body[(q + 7) % n] = Y;
            axis.negative = true;
            assert!(rows.iter().any(|g| g.anticommutes(&axis)));
            let result = sim.measure_observable(&axis.observable())?;
            assert!(!result.deterministic);
            project(&mut rows, axis, result.outcome);
        }
        for row in &rows {
            assert_eq!(sim.peek_observable_expectation(&row.observable())?, 1.);
        }
        assert_eq!(sim.peek_x(n + 64)?, 1.);
        assert_eq!(sim.rank(), 1);
    }
    Ok(())
}

// The second element is the exponent of i in the product.
fn multiply(a: Pauli, b: Pauli) -> (Pauli, i32) {
    match (a, b) {
        (I, p) | (p, I) => (p, 0),
        (X, Y) => (Z, 1),
        (Y, Z) => (X, 1),
        (Z, X) => (Y, 1),
        (Y, X) => (Z, -1),
        (Z, Y) => (X, -1),
        (X, Z) => (Y, -1),
        _ => (I, 0),
    }
}

#[test]
fn pauli_products_preserve_order_with_either_operand_owned() -> Result<(), SimError> {
    for a in [I, X, Y, Z] {
        for b in [I, X, Y, Z] {
            let (axis, phase) = multiply(a, b);
            let mut expected = PauliString::single(65, 64, axis);
            expected.phase_shift(phase);
            let mut left = PauliString::single(65, 64, a);
            let mut right = PauliString::single(65, 64, b);
            left.phase_shift(1);
            right.phase_shift(-1);
            assert_eq!(&left * &right, expected);
            assert_eq!(left.clone() * &right, expected);
            assert_eq!(&left * right.clone(), expected);
            assert_eq!(left * right, expected);
        }
    }
    assert_eq!("+i*z_x".parse::<PauliString>()?.to_string(), "i*ZIX");
    assert_eq!(
        "+-X".parse::<PauliString>(),
        Err(SimError::InvalidPauli('-'))
    );
    Ok(())
}

fn other(axis: Pauli) -> Pauli {
    match axis {
        X => Y,
        Y => Z,
        Z => X,
        I => unreachable!(),
    }
}

#[derive(Clone)]
struct Generator {
    body: Vec<Pauli>,
    negative: bool,
}

impl Generator {
    fn single(n: usize, q: usize, axis: Pauli) -> Self {
        let mut body = vec![I; n];
        body[q] = axis;
        Self {
            body,
            negative: false,
        }
    }

    fn observable(&self) -> PauliString {
        let mut p = PauliString::from_terms(self.body.len(), self.body.iter().copied().enumerate());
        if self.negative {
            p.phase_shift(2);
        }
        p
    }

    fn multiply_by(&mut self, rhs: &Self) {
        let mut phase = 0;
        for (a, &b) in self.body.iter_mut().zip(&rhs.body) {
            let (p, delta) = multiply(*a, b);
            *a = p;
            phase += delta;
        }
        assert_eq!(phase & 1, 0, "stabilizers must commute");
        self.negative ^= rhs.negative ^ (phase & 2 != 0);
    }

    fn anticommutes(&self, rhs: &Self) -> bool {
        self.body
            .iter()
            .zip(&rhs.body)
            .fold(false, |odd, (&a, &b)| odd ^ (multiply(a, b).1 != 0))
    }

    fn h(&mut self, q: usize) {
        self.negative ^= self.body[q] == Y;
        self.body[q] = match self.body[q] {
            X => Z,
            Z => X,
            p => p,
        };
    }

    fn s(&mut self, q: usize) {
        self.negative ^= self.body[q] == Y;
        self.body[q] = match self.body[q] {
            X => Y,
            Y => X,
            p => p,
        };
    }

    fn cx(&mut self, a: usize, b: usize) {
        let (c, t) = (self.body[a], self.body[b]);
        self.negative ^= matches!((c, t), (X, Z) | (Y, Y));
        if matches!(c, X | Y) {
            self.body[b] = multiply(t, X).0;
        }
        if matches!(t, Z | Y) {
            self.body[a] = multiply(c, Z).0;
        }
    }
}

// Keep a full independent commuting set after projecting onto a sampled branch.
fn project(rows: &mut [Generator], mut axis: Generator, outcome: bool) {
    let pivot = rows
        .iter()
        .position(|g| g.anticommutes(&axis))
        .expect("random measurement");
    let old = rows[pivot].clone();
    for g in rows.iter_mut() {
        if g.anticommutes(&axis) {
            g.multiply_by(&old);
        }
    }
    axis.negative ^= outcome;
    rows[pivot] = axis;
}

#[test]
fn clifford_measurements_and_resets_across_word_boundaries() -> Result<(), SimError> {
    let mut seed = 0x926e_6c0d_a233_a814_u64;
    let mut draw = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as usize % n
    };
    for n in 1..=256 {
        let mut sim = TableauSimulator::with_seed(n, n as u64);
        let mut rows: Vec<_> = (0..n).map(|q| Generator::single(n, q, Z)).collect();
        for q in 0..n {
            let phase = draw(2) == 1;
            sim.h(q);
            if phase {
                sim.s(q);
            }
            for g in &mut rows {
                g.h(q);
                if phase {
                    g.s(q);
                }
            }
        }
        for a in 1..n {
            let b = draw(a);
            let gate = draw(3);
            match gate {
                0 => sim.cx(a, b)?,
                1 => sim.cz(a, b)?,
                _ => sim.iswap(a, b)?,
            }
            for g in &mut rows {
                if gate == 0 {
                    g.cx(a, b);
                } else {
                    g.h(b);
                    g.cx(a, b);
                    g.h(b);
                    if gate == 2 {
                        g.s(a);
                        g.s(b);
                        g.body.swap(a, b);
                    }
                }
            }
        }

        let mut axis = rows[0].clone();
        for g in &rows[1..] {
            axis.multiply_by(g);
        }
        axis.negative = !axis.negative;
        let pinned = sim.measure_observable(&axis.observable())?;
        assert!(pinned.deterministic && pinned.outcome);
        assert_eq!(pinned.probability, 1.0);

        // Changing one nonidentity term forces anticommutation with the product.
        let q = axis
            .body
            .iter()
            .rposition(|&p| p != I)
            .expect("independent generators");
        axis.body[q] = other(axis.body[q]);
        let observable = axis.observable();
        assert_eq!(sim.peek_observable_expectation(&observable)?, 0.0);
        let sampled = sim.measure_observable(&observable)?;
        assert!(!sampled.deterministic);
        assert_eq!(sampled.probability, 0.5);
        assert_eq!(
            sim.peek_observable_expectation(&observable)?,
            if sampled.outcome { -1.0 } else { 1.0 }
        );
        assert_eq!(sim.rank(), 1);
        project(&mut rows, axis, sampled.outcome);

        // Replay only the hidden random bit. The reference computes collapse,
        // correction and all surviving correlations independently.
        let q = draw(n);
        let basis = other(
            rows.iter()
                .map(|g| g.body[q])
                .find(|&p| p != I)
                .expect("full rank"),
        );
        let reset = Generator::single(n, q, basis);
        let hidden = sim.clone().measure_observable(&reset.observable())?;
        assert!(!hidden.deterministic);
        assert_eq!(hidden.probability, 0.5);
        match basis {
            X => sim.reset_x(q)?,
            Y => sim.reset_y(q)?,
            Z => sim.reset_z(q)?,
            I => unreachable!(),
        }
        project(&mut rows, reset, hidden.outcome);
        let correction = if basis == Z { X } else { Z };
        for (i, g) in rows.iter_mut().enumerate() {
            g.negative ^= hidden.outcome && multiply(g.body[q], correction).1 != 0;
            assert_eq!(
                sim.peek_observable_expectation(&g.observable())?,
                1.0,
                "n={n}, generator {i}"
            );
        }
        assert_eq!(sim.rank(), 1);
        assert_eq!(sim.active_qubits(), 0);
    }
    Ok(())
}
