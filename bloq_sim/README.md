# bloq_sim

An interactive near-Clifford simulator in safe Rust. Apply gates, inspect exact
Pauli expectations, sample or force a measurement, and continue the same shot.
The state is pure up to a global phase. Noise channels sample individual Pauli
errors, so a noisy shot is a trajectory.

```rust
use bloq_sim::{Pauli, PauliString, TableauSimulator};

let mut sim = TableauSimulator::with_seed(2, 42);
sim.h(0);
sim.t(0)?;
sim.cx(0, 1)?;
let xx = PauliString::from_terms(2, [(0, Pauli::X), (1, Pauli::X)]);
let expected = std::f64::consts::FRAC_1_SQRT_2;
assert!((sim.peek_observable_expectation(&xx)? - expected).abs() < 1e-12);
if sim.measure(0)?.outcome {
    sim.x(1);
}
assert_eq!(sim.peek_z(1)?, 1.0);
# Ok::<(), bloq_sim::SimError>(())
```

A packed inverse Clifford tableau relates physical Paulis to virtual qubits.
Inactive virtual qubits are fixed to zero. Each independent active factor has
its own complex amplitudes, so the exponential cost depends on the largest
interacting component. A Clifford gate changes only the tableau. Measurements
can shrink or remove factors. Expectation queries never join them.

Use `active_qubits()`, `component_count()`, and `max_component_qubits()` to
inspect the factorization. `rank()` counts the largest component's nonzero
amplitudes, with a minimum of one. `effective_rank()` counts the terms of
the expanded tensor product, saturating at `usize::MAX`. These are storage
diagnostics, not a search for a minimal stabilizer decomposition.

Each component supports up to 64 virtual qubits and defaults to at most
1,048,576 nonzero amplitudes. Independent factors do not share this limit.
Operations returning an error leave the register and sampling stream unchanged.

The standalone crate uses only `thiserror` by default. Enable `runtime-simd`
for portable x86-64 builds to select AVX2 or AVX-512 kernels for large dense
components on supported CPUs. The VM enables this feature. Other architectures
use the same loops compiled for the target, including NEON on AArch64.
