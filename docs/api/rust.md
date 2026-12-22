# Rust API Reference

The generated <a href="rust/bloq/index.html">Rust API reference</a> documents the
`bloq` facade, including item signatures, typed errors, and executable examples.
The website builds it from the same source as this documentation version. Use
this page to choose an entry point, then follow the generated reference for its
arguments and contracts.

## Namespaces

Start with `bloq::prelude::*` for graph authoring, compilation, and ordinary Stim
emission. Use explicit modules for specialized types. The facade re-exports the
workspace crates, so importing a type through `bloq::ir`, for example, does not
create a wrapper around `bloq_ir`.

| Namespace | Responsibility |
| --- | --- |
| `bloq::graph` | Source blocks, pipes, actions, module interfaces, BLOG I/O, and logical analysis |
| `bloq::compile` | Validated configuration, contexts, progress, template caches, and compiled objects |
| `bloq::ir` | Physical programs, graph traversal and edits, templates, regions, readouts, and codecs |
| `bloq::circuit` | Physical operations, coordinates, noise models, and Clifford flows |
| `bloq::stim` | Static emission, segments, Stim/clifft text dialects, and pure-Rust circuit remapping |
| `bloq::utils` | Pauli algebra, geometry vocabulary, and shared supporting types |
| `bloq::viz` | Graph geometry, module views and action DAG SVG export with feature `viz` |
| `bloq::sim` | Interactive near-Clifford simulation with feature `sim` or `vm` |
| `bloq::vm` | Dynamic physical execution and verification with feature `vm` |

The [feature reference](../guide.md#cargo-feature-flags) lists the optional
capabilities. Ordinary graph authoring, compilation, IR access, and Stim text
emission require no features.

## Interactive simulation

Enable `sim` to drive a register one operation at a time. This example prepares
two independent T states, checks an X expectation without disturbing the state,
then selects the +1 outcome. The second qubit remains active.

```rust
use bloq::sim::{Pauli, PauliString, TableauSimulator};

fn main() -> bloq::Result {
    let mut sim = TableauSimulator::with_seed(2, 7);
    for q in 0..2 {
        sim.h(q);
        sim.t(q)?;
    }
    assert_eq!(sim.rank(), 2);
    assert_eq!(sim.effective_rank(), 4);
    let x = PauliString::single(2, 0, Pauli::X);
    let expected = (1.0 + sim.peek_observable_expectation(&x)?) / 2.0;
    let selected = sim.postselect_observable(&x, false)?;
    assert!((selected.probability - expected).abs() < 1e-12);
    assert_eq!(sim.active_qubits(), 1);
    Ok(())
}
```

The `sim` feature uses the standalone
<a href="rust/bloq_sim/index.html">bloq_sim crate</a> with its default
features. The `vm` feature also enables
`bloq_sim/runtime-simd`, which selects AVX2 or AVX-512 kernels for large
dense components on supported x86-64 CPUs. AArch64 uses the target's native
NEON instructions with either feature.

VM callbacks use `Simulator` as an alias for `TableauSimulator`. The VM also
exports `EnginePauli`, `EnginePauliString`, and `SimError`. Import the full
simulator API from `bloq::sim`, or from `bloq_vm::sim` when using the VM crate
directly. Include a catch-all arm when matching the non-exhaustive `SimError`.

Use `PauliString::set()` to replace a factor while retaining its coefficient.
Inspect packed operands with `num_qubits()`, `x_words()`, and `z_words()`.
Pass a slice of `sim::Instruction` values to `apply_batch()`, or reuse a
`sim::BatchOutcome` with `apply_batch_into()`. Both methods roll back the
register and random stream if any instruction fails. Use `rng_state()` and
`set_rng_state()` to transfer a sampling stream between simulators.

The simulator stores independent groups of active qubits as separate components.
`active_qubits()`, `component_count()`, and `max_component_qubits()` report the
total number of active qubits, the number of components, and the width of the
largest component. `rank()` returns the largest number of nonzero amplitudes
in one component, with a minimum of one. `effective_rank()` multiplies those
amplitude counts, saturating at `usize::MAX`.

## Matching Stim errors

`StimEmissionError`, `StimNoiseError`, `StimRemapError`, and `StimVerifyError`
are non-exhaustive.
If your code lists every variant in a `match`, add a catch-all arm so it can
handle future diagnostics. For example, use `other => return Err(other)` to
propagate unhandled errors when the enclosing function returns the same error type.

## Local API documentation

From a Cargo project that depends on `bloq`, build its enabled API with:

```sh
cargo doc -p bloq --no-deps --open
```

Enable the features you use in that project's dependency declaration before
building the docs. In the Bloq source tree, `just docs bloq` builds the facade
reference with its default features. To include every optional API from the
source tree, run `cargo doc -p bloq --all-features --no-deps --open`.
