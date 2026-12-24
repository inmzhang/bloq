# bloq_sim

An interactive near-Clifford simulator in `#![forbid(unsafe_code)]` Rust. Apply
Clifford and non-Clifford gates, query double-precision Pauli expectations
without collapsing state, sample or postselect measurements, and continue
evolving the same trajectory. Noise channels sample single-shot Pauli faults.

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

## Factored inverse-tableau representation

A packed inverse Clifford tableau maps physical Pauli operators to virtual
qubits, where inactive virtual qubits remain fixed in |0⟩. Disjoint
entangled subsets of active virtual qubits are stored as independent amplitude
components (switching adaptively between sparse and dense representations);
exponential memory and compute scale with the largest coupled component rather
than total active non-Clifford count. Clifford gates
update only the tableau, projective measurements can shrink or split components,
and expectation queries never merge components.

Diagnostic accessors expose the current factorization:

- `active_qubits()`, `component_count()`, and `max_component_qubits()` report
  live virtual qubit count, factor count, and maximum factor width.
- `rank()` reports the maximum nonzero amplitude count in any single component
  (at least `1`); `effective_rank()` reports their product across components,
  saturating at `usize::MAX`. Both are storage diagnostics rather than minimal
  stabilizer-rank decompositions.

## Resource limits and numerical precision

Each component supports up to 64 virtual qubits and defaults to a cap of
2²⁰ (`1,048,576`) nonzero amplitudes (`set_rank_cap`), enforced per
component including intermediate tensor products. Amplitude updates prune
entries with magnitude at most ε = 10⁻¹² by default
(`set_prune_epsilon`) to suppress floating-point cancellation noise. Any
instruction or batch that exceeds a resource bound returns `SimError` and rolls
back both the quantum state and the PRNG stream (`SimRng`).

The standalone crate depends only on `thiserror` by default. Enabling
`runtime-simd` on x86-64 dispatches AVX2 or AVX-512 kernels for large dense
components (`bloq_vm` enables this feature automatically). On AArch64, the
compiler auto-vectorizes eligible safe Rust loops to NEON with the default
target features. The crate retains `#![forbid(unsafe_code)]`.
