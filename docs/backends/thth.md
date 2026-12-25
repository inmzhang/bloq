# Emulate Hardware Synchronization

Asynchronous source arrivals, stochastic magic-state cultivation retries,
decoder latency, and live-patch QEC protection interact directly in the
single-qubit `THTH` ($H T H T$) sequence when simulated in [Bloq VM](vm.md).

## Causal waits and cross-gate readout dependency

The `thth` gallery circuit interleaves two cultivated $T$-gate teleportations
(`mzz1`, `mzz2`) with two Hadamard transitions:

```{bloq-view} thth
```

Inspecting the correlation surface of the second merge parity `mzz2` reveals an
inter-stage causal coupling:

```{bloq-view} thth
:measurement: mzz2
```

The first and second teleportations use selective `XZ` caps at `[2, 1, 2]` and
`[2, 3, 2]`, respectively. Each `resolve` negates its merge parity, selecting
`X` for `mzz = 0` and `Z` for `mzz = 1`. Separate `Y` ancillas at `[3, 0, 0]`
and `[3, 2, 0]` receive unconditional `Z` feedback to prepare $|-Y\rangle$.

The output-safe correlation surface for `mzz2` terminates on the first
teleportation's cap. Assembling and decoding `mzz2` requires all three events
below.

1. `mzz1` finishes decoding (`decoder_latency_rounds`);
2. The first selective `XZ` cap executes its chosen measurement arm and emits
   physical records; and
3. The second $\overline{Z}\otimes\overline{Z}$ merge finishes extracting its
   seam syndromes.

```{mermaid}
flowchart LR
    m1["Decoded mzz1"] --> cap1["1st selective XZ cap<br/>executes & emits records"]
    cap1 --> m2["Assemble & decode mzz2"]
    joint2["2nd ZZ merge records"] --> m2
    m1 -->|"ReadoutFold / frame"| m2
    m2 --> cap2["2nd selective XZ cap"]
```

The two `T` factories can run concurrently. Each merge waits for its own
factory, but the second merge can finish before the first adaptive cap runs.
In the `seed = 17` example below, the second factory finishes at time 140,
the second merge runs from 141 to 162, and the first cap runs from 210 to 216.

A live patch waiting at a join, selective cap, or pending output frame executes
whole QEC memory rounds and fills sub-round gaps to known deadlines with
physical idle intervals (see [Synchronization](synchronization.md)).

## Timing parameters in `lower_vm` / `LoweringConfig`

| Python argument | Rust field | Tutorial value | Role |
| --- | --- | ---: | --- |
| `gate_duration` | `LoweringConfig::gate_duration` | `1.0` | Duration per nonempty physical moment |
| `factory_release_time` | `SourceTiming::factory` | `0.0` | Earliest start epoch for `T` cultivation factories |
| `input_release_time` | `SourceTiming::input` | `23.0` | Delayed arrival epoch of the external data input |
| `source_release_time` | `SourceTiming::clifford` | `23.0` | Release epoch for Clifford ancilla preparations |
| `decoder_latency_rounds` | `LoweringConfig::decoder_latency_rounds` | `10` | Classical solve delay (in local memory-round durations) for ordinary readouts and post-escape `factory_gap` holds |

## Executable verification run ($d = 3$, noiseless)

Compiling `THTH` at $d = 3$ and executing a noiseless timed shot (`seed = 17`)
with ideal mock-decoder accuracy verifies both causal scheduling and exact
frame-corrected Bloch expectations for $H T H T |+\rangle$:

$$
(\langle\overline{X}\rangle, \langle\overline{Y}\rangle, \langle\overline{Z}\rangle)
= \left(\frac{1}{\sqrt{2}}, \frac{1}{2}, \frac{1}{2}\right).
$$

::::{md-tab-set}
:::{md-tab-item} Python
```{literalinclude} ../examples/thth.py
:language: python
:start-after: "# [example-start]"
:end-before: "# [example-end]"
```
Run the full [examples/thth.py](../examples/thth.py) in an empty working directory
to write `thth.instructions.json`, `thth.trace.json`, `thth.timeline.csv`, and
`thth.controller-plan.json`.
:::
:::{md-tab-item} Rust
```{literalinclude} ../examples/rust/thth.rs
:language: rust
```
Run via `cargo run --locked --release --manifest-path docs/examples/Cargo.toml --bin thth`.
:::
::::

## Trace inspection and retained noisy occupation timeline

In `thth.trace.json`, inspect `timing` intervals for concurrent factory/data
overlap, `decoder_deadline` events for measurement-to-ready latency, and
`memory_round` (`wait_reason`, `memory_kind = "factory_gap"`) versus `idle`
events for live-patch protection.

The figure below depicts a **retained historical noisy trajectory** ($d = 9$,
`seed = 94`, recorded with Bloq `0.1.0` under physical noise and stochastic
mock-decoder retries; exact provenance is archived in
`docs/assets/experiments/thth-occupation.caption.md`), with time advancing
downward across logical spatial sites:

```{figure} ../assets/experiments/thth-occupation.svg
:alt: THTH logical-site occupation over time, showing factory retries, QEC during synchronization and decoder waits, and short physical idle intervals.
```
