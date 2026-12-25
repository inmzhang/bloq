# Backend Emission

Compilation produces [Bloq IR](ir.md), decoupling logical/topological synthesis
from target execution. Downstream consumers take one of three paths:

```{mermaid}
flowchart LR
  ir["Bloq IR (v2)"] --> stim["Stim Emitter (`bloq_stim`)"] --> circuit["Static Stim circuit"]
  circuit --> dem["Stim sampling & DEM"]
  ir --> vm["Bloq VM (`bloq_vm`)"] --> run["Noiseless or timed trajectory simulation"]
  ir --> custom["Custom hardware backend"] --> hw["Device controller + real-time decoder"]
```

| Execution path | Supported IR scope | Primary purpose |
| --- | --- | --- |
| [Stim emission](#stim) | Static Clifford IR (and pinned [Clifford proxies](../backends/verification.md)) | High-throughput stabilizer sampling, DEM derivation, and fault-distance certification |
| [Bloq VM](vm.md) | Dynamic Clifford+$T$ IR with `RepeatUntilSuccess`, guards, and `Discard`. Only untimed execution supports nested retries and reused output cuts. | Noiseless physical trajectory verification and causal synchronization/wait modeling |
| [Custom backend](#custom-backend) | Target-dependent subset of Bloq IR | Physical device pulse/instruction scheduling with a live syndrome decoder |

(stim)=
## Stim circuit emission

The pure-Rust `bloq_stim` emitter lowers static Clifford Bloq IR into a
self-contained `.stim` circuit with `QUBIT_COORDS`, physical operations,
`DETECTOR` annotations, and `OBSERVABLE_INCLUDE` targets (from which Stim
derives detector error models). Static emission rejects `RepeatUntilSuccess`
regions, unpinned quantum membership guards, conditional classical `activation`,
nonlinear `Compute` expressions, `Discard` nodes, and non-Clifford physical
gates. Reversed temporal `Port`s lower to ideal Bell preparation/measurement
with record-controlled Pauli gates.

::::{md-tab-set}
:::{md-tab-item} Python
```python
import bloq

program = bloq.compile(bloq.GalleryItem.CNOT.load(), distance=3)
circuit = bloq.emit_stim(program)
circuit.to_file("cnot.stim")
noisy = bloq.emit_stim(program, noise=0.001)
```
:::
:::{md-tab-item} Rust
```rust
use bloq::prelude::*;

fn main() -> Result {
    let program = compile(&GalleryItem::CNOT.build(), 3)?;
    std::fs::write("cnot.stim", emit_bloq_stim(&program)?)?;
    Ok(())
}
```
:::
:::{md-tab-item} CLI
```sh
bloq compile --gallery cnot -d 3 --backend ir-text -o cnot.bloqir
bloq emit cnot.bloqir -o cnot.stim
```
:::
::::

### Five-stage lowering pipeline

1. **Node instantiation:** Merge placed `Template` circuits within each
   `QuantumNode` at their lattice offsets (preserving trailing `REPEAT` `TICK`s
   without inserting spurious empty separator moments) and attach inline and
   bundle detectors.
2. **Noise annotation:** When `noise=p` is supplied, inject uniform circuit-level
   depolarizing gate, reset, measurement-flip, and per-tick idle errors—either
   per merged node circuit or, under `align_moments=True`, across each aligned
   global moment (applying idle noise only within each physical qubit's active
   non-ideal placement span).
3. **Topological scheduling:** Order nodes via `deterministic_emit_order()`.
4. **Global record concatenation:** Concatenate node circuits (or emit a header
   plus per-node `StimSegments` sharing one global measurement timeline) and
   resolve all detector parities to relative `rec[-k]` lookbacks.
5. **Observable binding:** Emit `OBSERVABLE_INCLUDE` instructions for every
   indexed `Observable`, folding linear classical feedback terms into the raw
   measurement parity.

:::{important}
**Unaligned versus moment-aligned `TICK`s.** By default, node circuits are
concatenated sequentially without merging `TICK`s across independent nodes. This
preserves exact detector error models when noise is annotated by Bloq prior to
concatenation, whereas applying an external per-`TICK` idle-noise pass to an
unaligned circuit over-counts idle intervals. Pass `align_moments=True`
(`--align-moments`) when global moment alignment across concurrent nodes is
required (alignment also inserts memory-round padding on live ordinary temporal
seams parallel to temporal Hadamards); note that `program.flatten()` preserves
authored isolation ticks and total moment counts on compiled templates.
:::

### Pure-Rust Stim circuit remapping

`bloq.remap_stim_circuit` (Python) and `bloq::stim::remap_stim_circuit` (Rust)
parse, unroll (`REPEAT` depth up to 64; default expanded-item budget $2^{26}$,
configurable via `StimRemapOptions::max_expanded_items`), shift qubit
coordinates, coalesce adjacent compatible instructions, and filter operations
entirely in Rust without compiling `stim-cxx`:

```python
import bloq

text, updates = bloq.remap_stim_circuit(
    "M 0\nMX 1\nDETECTOR rec[-1]",
    {1: 4},
    skip={"M"},
    measurement_map={},
    source_measurement_start=10,
    destination_measurement_start=20,
)
assert text == "MX 4\nDETECTOR rec[-1]"
assert updates == {11: 20}
```

- Filtered instructions in `skip` (canonical uppercase names) still advance the
  source measurement counter; `MPAD` bits advance the record independently of
  the qubit map; and `rec[-0]` or future lookbacks are rejected.
- Omitting `measurement_map` preserves relative `rec[-k]` offsets, whereas
  supplying a dictionary enables absolute record remapping and returns newly
  emitted `source -> destination` pairs.
- `observable_map` supports arbitrary observable reindexing, fanout, or omission;
  `honest_t=True` tags `S` and `S_DAG` instructions with `HONEST_T`; and legacy
  aliases (`MEASURE`, `M_X`/`M_Y`/`M_Z`, `MR_X`/`MR_Y`/`MR_Z`, and zero-trip
  well-formed `REPEAT 0` blocks) normalize automatically.

## Dynamic verification in Bloq VM

Programs containing `RepeatUntilSuccess` cultivation regions, runtime basis or
branch guards, or `Discard` postselection require a dynamic executor. Bloq
provides the [Bloq VM](vm.md) for untimed noiseless channel verification
(`bloq.run_noiseless` / `bloq::vm::run_bloq*`) and timed causal simulation
(`bloq.lower_vm` / `bloq::vm::lower`). Timed lowering rejects nested
`RepeatUntilSuccess` regions and reused output cuts. The untimed executor
supports both.

(custom-backend)=
## Custom backend integration

Hardware execution requires a target-specific backend consuming [Bloq IR](ir.md)
(do not treat Bloq VM's diagnostic JSON traces as a hardware ISA):

| Subsystem | Hardware backend obligation |
| --- | --- |
| Physical lowering | Map relative template operations and `CPAULI` corrections onto calibrated native device gates and physical qubit indices |
| Real-time decoding | Stream physical measurement records to a low-latency syndrome decoder supplying `Corrected` and `Flip` bits |
| Causal synchronization | Execute QEC memory rounds (`PipePadding`) or calibrated idle waits while patches await factory readiness or decoder decisions (see [Synchronization](synchronization.md)) |
