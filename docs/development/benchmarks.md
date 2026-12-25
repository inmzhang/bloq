# Benchmarking

Evaluate compiler, planner, and emitter performance changes against the shared
`bloq_test::benchmark` corpus before introducing new benchmark harnesses.
Benchmark sources reside in crate `benches/` and `examples/` targets; profiling
artifacts remain local under `target/benchmark/`.

## Criterion benchmark suites

| Recipe | Measured workload |
| --- | --- |
| `just bench` | Combined compilation suite (`bloq_compile`) |
| `just bench-stim-emit` | Combined static Stim emission suite (`bloq_stim`) |
| `just bench-cases <fixture>` | Filter compile and Stim-emission groups by fixture name (for example, `cube_line`) |
| `just bench-case-list` | List all compile-ready case slugs |
| `just bench-all` | Complete combined and per-case Criterion suites |

```sh
just bench-case-list
just bench-cases cube_line
```

To sweep ripple-carry controlled-adder widths and code distances:

```sh
env BLOQ_ADDER_BITS=3,10,32 BLOQ_ADDER_DISTANCES=3,5,9 \
  cargo bench --locked -p bloq_compile --bench adder_scaling
```

Retain any `ModuleCertificationLimits` resource refusals encountered at large
widths rather than dropping difficult configurations from reported tables.

## Hierarchical planner and cache probes

To isolate logical topology construction, compositional seam-relation reuse, and
causal readout wave solving from physical template synthesis:

```sh
cargo run --release --locked -p bloq_graph --example profile_source_planner -- 32
```

Pass an integer adder width (`32`), `yoke:32` for yoked memory, or
`file:program.blog` for an arbitrary hierarchy; append `--flat` to bypass module
relation reuse or `--samples 3` for repeated timings. `planning_ms` sums
topology construction, composition, and readout planning, excluding initial
definition preparation. `cold_planning_ms` adds `preparation_ms` to that sum.

To compare cold compilation, warm block-template caches, and reused module
definitions under varying parent bindings:

```sh
cargo bench --locked -p bloq_compile --bench bench -- selective-definition-inventory
```

## CPU profiling (`perf` and `samply`)

Both profiling commands take a case slug from `just bench-case-list`.

```sh
# Linux (perf + flamegraph):
just profile-case cube-line-base compile 11

# Cross-platform (samply):
just profile-case-samply cube-line-base stim 11
```

Outputs are written to
`target/benchmark/profiles/<stage>/<case>-d<distance>/`.

## Experimental hygiene

When comparing revisions, use distinct `CARGO_TARGET_DIR` paths so Criterion
baselines and compiled artifacts do not overwrite each other, and record:

1. Exact Git commit SHA, `rustc` version, OS, CPU model, and RAM;
2. Case slug, register width, code distance $d$, feature flags, and resource
   limits;
3. Cold versus warm `CompileContext` / template-cache state and sample variance;
4. Semantic equivalence verification (`just test` / `just fidelity`), since
   structural node counts alone do not prove physical channel preservation.
