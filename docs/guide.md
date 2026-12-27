# Rust Feature Flags

The `bloq` facade crate defines **no default features**: `BlockGraph` authoring,
hierarchical compilation, `Bloq` IR inspection/editing, and pure-Rust Stim text
emission and circuit remapping compile with zero optional native dependencies.
Features are strictly additive and never alter default compilation semantics.

(cargo-feature-flags)=
## Cargo features on `bloq`

| Feature | Enabled namespace / capability | External / native impact |
| --- | --- | --- |
| `viz` | `bloq::viz` + prelude extension traits (`BlockGraphVizExt`, `ActionDagVizExt`) for glTF 2.0, HTML viewers, and `ActionDag` SVGs | Pure Rust (`bloq_viz`, `gltf-json`) |
| `graph-verify` | `bloq::graph::verify` (`LogicalVerifier`, `verify_logical`) for ZX tensor verification | Pure Rust (`quizx` 0.4) |
| `verify` | `bloq::stim::StimFlowVerifier` for physical Clifford flow verification | Compiles the native `stim` 0.5 bindings with a C++20 compiler |
| `sim` | [`bloq::sim`](api/rust.md#interactive-simulation) (`TableauSimulator`) for interactive near-Clifford simulation | Pure `#![forbid(unsafe_code)]` Rust (`bloq_sim`) |
| `vm` | `bloq::vm` for untimed noiseless physical verification and timed causal IR execution | Enables `sim` + `bloq_sim/runtime-simd` |

(render-a-graph)=
Combine multiple features via `--features viz,vm`. With `viz` enabled on `bloq`,
`bloq::prelude::*` imports `BlockGraphVizExt` and `ActionDagVizExt`:

```rust
use bloq::prelude::*;

fn main() -> Result {
    let source = GalleryItem::T.build();
    let dag = source.analyze_action_graph()?;
    println!("{}", dag.to_svg()?);
    Ok(())
}
```

In standalone renderers that do not need the compiler, depend directly on
`bloq_graph` and `bloq_viz` and import `bloq_viz::prelude::*` (or call free
functions such as `bloq_viz::to_svg(&dag)`).

```sh
cargo run --locked -p bloq --features viz --example action_dag
```

## Choosing a verification feature

Each verification feature targets a distinct abstraction boundary (formalized in
[Verification and Limitations](backends/verification.md)):

- **`graph-verify`** checks sampled branch/outcome assignments on the source
  graph projectively against a target QuiZX diagram prior to physical synthesis.
- **Base `Bloq::validate`** (always available, no feature required) audits IR
  structural and dataflow invariants.
- **`verify`** checks declared stabilizer flows on `Chunk` and `ChunkOrLoop`
  circuit blocks against C++ Stim (`emit_bloq_stim` itself requires no
  features). If you pass a noise model to `emit_bloq_stim_with_stim_noise`
  or handle the underlying `stim::StimError`, update your direct Rust dependency
  from `stim` 0.4 to 0.5. The default boundary handler now expands repeats and
  resolves coordinate shifts before calling your model's `noisy_circuit`.
- **`vm`** simulates compiled physical trajectories—including non-Clifford `T`
  gates, adaptive measurement selection, and `RepeatUntilSuccess` loops—on
  `bloq_sim` so callers can compare output expectations and signatures.

## Distribution targets

Cargo features apply to library consumers of `bloq`. The standalone `bloq-cli`
binary bundles compilation, pure-Rust Stim emission, IR inspection/validation,
and visualization (without C++ Stim or VM execution), while `bloq-py` Python
wheels additionally bundle VM execution (`run_noiseless`, `lower_vm`). The
WebGPU browser editor compiles to `wasm32-unknown-unknown` with `bloq_editor_worker`,
providing live `BLOG` analysis, 3D rendering, compilation, and Stim text export
without C++ Stim or `bloq_vm`.
