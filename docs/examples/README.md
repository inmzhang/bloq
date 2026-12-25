# Runnable documentation examples

This directory contains executable Python, Rust, and CLI examples included
verbatim across the [homepage](../index.md),
[Quick Start](../getting-started/quickstart.md), [Bloq IR](../backends/ir.md),
[VM Verification](../backends/vm.md), [Emulate Hardware Synchronization](../backends/thth.md),
and the [Tutorials](../user-guide.md#tutorials). Execute scripts from an empty
working directory so generated output files do not collide with checked-in
sources.

## Version alignment

The checked-in scripts and `BLOQIR 2` captures on `main` target the current
workspace checkout (`0.2.1-dev`). Run them against the editable development
environment (`just py-develop`) or the local Cargo manifest below. When using
the latest published release (`bloq-py==0.2.0` / `bloq@=0.2.0`), consult the
matching [stable documentation](https://bloqec.com/docs/stable/).

## Python examples

From an empty temporary directory inside a Bloq checkout (`just py-develop`):

```sh
cp /path/to/bloq/docs/examples/t-gate.blog .
uv run --project /path/to/bloq/bloq_py --no-sync python /path/to/bloq/docs/examples/quickstart.py
uv run --project /path/to/bloq/bloq_py --no-sync python /path/to/bloq/docs/examples/ir_roundtrip.py
uv run --project /path/to/bloq/bloq_py --no-sync python /path/to/bloq/docs/examples/stim_memory.py
uv run --project /path/to/bloq/bloq_py --no-sync python /path/to/bloq/docs/examples/vm_intro.py
uv run --project /path/to/bloq/bloq_py --no-sync python /path/to/bloq/docs/examples/thth.py
uv run --project /path/to/bloq/bloq_py --no-sync python /path/to/bloq/docs/examples/t_gate.py
```

- `quickstart.py`: Compiles `cnot` and `t_gate` at $d = 3$, validates `.bloqir`
  round-trips, emits `cnot.stim`, and verifies static-versus-dynamic Stim
  rejection.
- `t_gate.py` / `t_gate.sh`: Compiles `t-gate.blog` at $d = 11$, prints
  `program.stats()` (captured in `t_gate_stats.txt`), and validates `.bloqir`
  persistence.
- `ir_roundtrip.py`: Validates text (`.bloqir`) and binary (`.bloq`) v2 codecs.
- `stim_memory.py`: Emits a closed memory circuit, checks 32 noiseless detector
  shots, and builds a noisy DEM.
- `vm_intro.py`: Executes three seeded timed CNOT shots and writes diagnostic
  `cnot.instructions.json` and `cnot.trace.json` files.
- `thth.py`: Executes a timed `THTH` shot, verifies frame-corrected Bloch
  expectations $(1/\sqrt{2}, 1/2, 1/2)$, and exports `thth.instructions.json`,
  `thth.trace.json`, `thth.timeline.csv` (an event inventory where memory
  intervals can enclose physical moments), and an illustrative controller
  envelope (neither is a hardware pulse schedule).
- `tutorial_t_cultivation.py`, `tutorial_t_gate_simulation.py`, and
  `tutorial_ccz_simulation.py`: Noisy Monte Carlo characterization scripts using
  `clifft` and `pymatching` (see [T State Cultivation](../tutorials/t-cultivation.md),
  [Logical T Gate](../tutorials/t-gate.md), and
  [8T-1CCZ Distillation Factory](../tutorials/ccz-factory.md) for required circuit
  bundles and `--shots` flags).

## Rust examples

`docs/examples/Cargo.toml` defines a standalone Cargo workspace linking the
checkout's `bloq` facade (`features = ["vm"]`) with a locked
`docs/examples/Cargo.lock`:

```sh
cargo run --locked --manifest-path docs/examples/Cargo.toml --bin quickstart
cargo run --locked --manifest-path docs/examples/Cargo.toml --bin ir-roundtrip
cargo run --locked --manifest-path docs/examples/Cargo.toml --bin t-gate
cargo run --locked --manifest-path docs/examples/Cargo.toml --bin stim-memory
cargo run --locked --release --manifest-path docs/examples/Cargo.toml --bin vm-intro
cargo run --locked --release --manifest-path docs/examples/Cargo.toml --bin thth
```

(Run `t-gate` from a working directory containing `t-gate.blog`.) For standalone
external projects targeting the latest published release, use
`cargo add bloq@=0.2.0` (adding `--features vm` for VM binaries).
