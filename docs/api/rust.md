# Rust API Reference

The generated <a href="rust/bloq/index.html">rustdoc API reference</a> documents
all public types, signatures, error contracts, and doctested examples in the
`bloq` facade and its workspace crates.

## Crate namespaces

Import `bloq::prelude::*` for standard `BlockGraph` construction, compilation,
and static Stim emission, and reach into explicit sub-namespaces for IR
traversal, simulation, and dynamic execution. Every namespace directly
re-exports the corresponding workspace crate without adapter wrappers:

| Facade module | Backing crate | Scope |
| --- | --- | --- |
| `bloq::graph` | `bloq_graph` | `BlockGraph`, `BLOG` parser/serializer, actions, modules, guarded surfaces, and optional QuiZX verification |
| `bloq::compile` | `bloq_compile` | `CompileConfig`, `CompileContext`, template caches, Clifford proxies, and `CompileError` |
| `bloq::ir` | `bloq_ir` | `Bloq` program DAG, pools, validation, structural queries, memory-round edits, and `.bloqir`/`.bloq` codecs |
| `bloq::circuit` | `bloq_circuit` | `CoordCircuit`, `NoiseModel`, `FlowEngine`, and detector slicing |
| `bloq::stim` | `bloq_stim` | Static Stim/Clifft emission, segmented plans, pure-Rust `remap_stim_circuit`, and optional `StimFlowVerifier` |
| `bloq::utils` | `bloq_utils` | Pauli operators, lattice directions, ROBDD Boolean algebra, and colors |
| `bloq::viz` | `bloq_viz` | glTF 2.0, HTML block/module viewers, and `ActionDag` SVG rendering (`viz` feature) |
| `bloq::sim` | `bloq_sim` | Interactive factored inverse-tableau near-Clifford simulator (`sim` or `vm` feature) |
| `bloq::vm` | `bloq_vm` | Untimed noiseless verification and timed causal VM runtime (`vm` feature) |

See [Rust Feature Flags](../guide.md) for opt-in Cargo features.

## Updating Rust callers from Bloq 0.2.0

Bloq 0.3.0 requires Rust 1.100.0 or newer. If you name buffer types
directly, update to `smallvec = "2"`, remove the `union` feature if enabled,
and replace `SmallVec<[T; N]>` with `SmallVec<T, N>`. This affects the argument
to `DetectorParity::from_term_buf`, the owned iterator of `PauliMap`, and the
return types of `reserved_offsets` and `connectable_offsets` on `Block` and
`BlockKind`.

Prefer the `bloq::circuit` aliases `DetectorCoords`, `FlowMeasurements`, and
`FlowEngineMeasurements` when constructing buffers. For example, use
`DetectorCoords::from([x, y])` for an array or `DetectorCoords::from(slice)`
for a borrowed slice. `DetectorParity::from_terms` also accepts any iterator
of detector terms.

When resolving observables on a `SubGraph`, pass `program.recipes()` as the
last argument to `resolve_classical` and `resolve_value`. The corresponding
`Bloq` methods supply the pool automatically. To visit both inline and shared
terms, use `readout_measurements` and `readout_operators` with the same pool.

If you traverse Boolean decision diagrams, use `diagram.node(id)` to read
the branches with the edge polarity applied. The low bit of a `DecisionId`
now represents negation. Use `DecisionId::from_node_index(i)` to construct
the regular edge for node index `i`.

(interactive-simulation)=
## Interactive near-Clifford simulation (`bloq::sim`)

Enabling `sim` exposes the standalone
<a href="rust/bloq_sim/index.html">`bloq_sim`</a> engine. The `vm` feature also
enables `bloq_sim/runtime-simd` for runtime AVX2/AVX-512 dispatch on x86-64.
On AArch64, the compiler auto-vectorizes eligible loops in the
`#![forbid(unsafe_code)]` crate to NEON with the default target features.

The example below
prepares two unentangled $|T\rangle$ states, queries a double-precision Pauli
expectation non-destructively, and postselects qubit `0` onto $+X$:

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

- **Factored storage diagnostics:** `active_qubits()`, `component_count()`, and
  `max_component_qubits()` report live virtual-qubit count, independent tensor
  factor count, and maximum factor width. `rank()` returns the largest nonzero
  amplitude count in a single factor ($\ge 1$); `effective_rank()` returns their
  product across factors (saturating at `usize::MAX`).
- **Transactional batches and RNG state:** `apply_batch` and `apply_batch_into`
  execute slices of `sim::Instruction` atomically, rolling back both quantum
  state and `SimRng` (`rng_state()` / `set_rng_state()`) on any `SimError` (such
  as exceeding `set_rank_cap`, default $2^{20}$ amplitudes per component).
- **VM aliases:** `bloq::vm` re-exports `TableauSimulator` as `Simulator`
  alongside `EnginePauli`, `EnginePauliString`, and `SimError`.

## Exhaustive IR enums versus `#[non_exhaustive]` errors

Public error enums (`BlockGraphError`, `CompileError`, `BloqValidationError`,
`StimEmissionError`, `StimNoiseError`, `StimRemapError`, `StimVerifyError`,
`SimError`, `LowerError`, `RuntimeError`) are marked `#[non_exhaustive]`;
include a wildcard arm (`other => return Err(other.into())`) when pattern
matching so minor releases can add diagnostic variants compatibly. Conversely,
structural IR data enums (`BloqNodeKind`, `ClassicalNode`, `RegionNode`,
`NodeProvenance`, `ValueRole`) are intentionally exhaustive so downstream
backends fail compilation rather than silently ignoring new IR constructs.

## Building local rustdoc

```sh
cargo doc -p bloq --no-deps --open                  # enabled features in a consumer crate
cargo doc -p bloq --all-features --no-deps --open   # complete facade surface in a Bloq checkout
```
