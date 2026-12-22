# VM Verification

The Bloq VM verifies compiled physical IR using the `bloq_sim` tableau
simulator. It handles non-Clifford gates, classical choices, resource retries,
and causal timing. Its decoder and timing models are for testing only.
Compile and lower once, then reuse the program across shots.

The [T–H–T–H example](thth.md) combines these features in one small computation.

## Check a physical output state without timing

`bloq.run_noiseless` executes compiled physical circuits, adaptive controls, and
native resource retries with ideal decoding. It accepts uniform logical
`"zero"` or `"plus"` inputs and returns corrected X/Y/Z expectations per output.
For up to six outputs, `include_signature=True` also returns all joint Pauli
expectations, preserving correlations that single-qubit marginals cannot show.

```python
report = bloq.run_noiseless(
    program, shots=3, seed=17, input_state="zero", include_signature=True,
)
assert report["discarded"] == 0
assert report["all_detectors_constant"]
```

Before a patch is reused, the VM saves its output on a private simulator
qubit. Input injection and output capture are ideal operations. The physical
circuits execute as compiled. For ordinary gate and
algorithm checks, compile with `prepare_t_with_mpps=True` to prepare ideal
logical T sources without cultivation. Output order matches
`program.logical_outputs()`. A discarded shot has no sample.

Detector reports omit checks spanning an ideal input replacement because the
earlier syndrome records describe the replaced state. Checks within each
physical segment remain active.

This executor adds no noise and has no hardware clock or decoder-latency model.
Any explicit noise already present in the supplied IR still executes. Use the
dynamic API below to study simulated timing and waits. Programs that reuse
output patches require noiseless execution.

## Lower once, run many shots

Python's `bloq` package includes the VM. Rust applications enable it with
`cargo add bloq@=0.1.1 --features vm`.

::::{md-tab-set}
:::{md-tab-item} Python

```{literalinclude} ../examples/vm_intro.py
:language: python
```

:::
:::{md-tab-item} Rust

```{literalinclude} ../examples/rust/vm_intro.rs
:language: rust
```

:::
::::

Run the [Python example](../examples/vm_intro.py) with `python vm_intro.py`, or
use `cargo run --locked --release --manifest-path docs/examples/Cargo.toml --bin vm-intro`
in the source distribution. The three shots write the reusable instructions
to `cnot.instructions.json` and the last shot's trace to `cnot.trace.json`.

Each run starts a new shot. A discarded shot has no logical output. For an
accepted shot, the X/Y/Z expectations include the output's Pauli frame correction.

Reversed temporal Ports use [ideal Bell adapters](../circuit-constructions.md#temporal-port).
A future-connected output retains a private qubit; a past-connected input
arrives on a private qubit before its Bell measurement. Bell outcomes enter
corrected readouts and output frames without discarding shots. Intentional
postselection requires an explicit discard. These boundary operations remain
ideal when circuit noise is enabled.

:::{important}
The default decoder is a stochastic policy model, not a syndrome decoder.
Its acceptance and residual-accuracy settings help test control behavior.
They do not establish a calibrated logical error rate.
:::

## Set simulation timing and noise

| Setting | Meaning | Default |
| --- | --- | --- |
| `gate_duration` | Duration of one nonempty physical moment | `1.0` |
| `decoder_latency_rounds` | Decoder latency in local memory rounds | `10` |
| Source release epochs | Earliest eligibility of factories, inputs, and Clifford sources | `0.0` |
| Uniform circuit noise | Noise applied after physical instances are merged | None |

Use the same time unit for releases and durations. `gate_duration` must
exceed the clock-comparison tolerance `1e-9`. This uniform-duration model does
not independently calibrate reset, measurement, and two-qubit gates.

Clifford sources, input arrivals, and factories can have separate release
times. Releases determine earliest eligibility; dependencies or occupied
qubits can delay execution.

Uniform circuit noise also supplies an idle error rate to the runtime.
Dynamic idle depolarization grows with wait duration, capped at probability
0.75. The idle error rate is measured per time unit.

## Readiness determines execution time

The VM advances one causal clock. Same-time completions settle before new
work starts. Independent moments on disjoint qubits can overlap; a join waits
for its participating patches, resources, and classical values.

| Behavior | Runtime consequence |
| --- | --- |
| Unavailable classical input | Dependent work waits, including expressions with an unselected arm |
| Decoder solve in progress | Readout-dependent work waits for the result |
| Live patch waiting | QEC continues in whole rounds; idle fills shorter residual gaps |
| Output frame pending | The output remains protected until its frame is ready |
| Failed resource attempt | Unissued work is canceled, then authored preparation is replayed |
| Accepted cultivation | Physical completion is followed by the configured GAP memory rounds |

Retries do not rewind physical time or add a redundant reset block. Failed
attempts remain in the trace but do not publish accepted record aliases.
Earlier factory measurements do not shorten the completion-based GAP hold.

## Inspect instructions and traces

| Artifact | Contains | Use |
| --- | --- | --- |
| Instruction JSON | Tasks, physical operations, dependencies, choices, releases, and logical boundaries | Inspect the lowered program |
| Execution trace | Simulated intervals, measurements, detectors, retries, decoder deadlines, waits, and frames | Inspect one simulated shot |
| Text or binary IR | The compiled program before VM lowering | Save and exchange programs |

`metadata.backend` identifies the simulator as `bloq_sim`. The trace's
`peak_rank` and the Rust verifier's `max_rank` track the largest number of
nonzero amplitudes in any one component during execution. A Clifford-only
shot has rank one. Independent T states each occupy a separate component
with two amplitudes, so preparing them gives a peak of two. See the
[simulator diagnostics](../api/rust.md#interactive-simulation) for details.

Each task and retry attempt has its own random stream, including during noisy
waits. Task zero at epoch zero uses the shot seed directly. The VM derives
other streams from the task and epoch identifiers. The mock decoder uses a
separate stream for each solve. To reproduce a shot, keep the same program,
configuration, seed, and software version.

Keep trace metadata with timing measurements. Each trace describes one run.
JSON layouts can change between versions. Use the
[IR codecs](ir.md#bloq-ir-format) for program exchange.

## Separate modeling from verification

Physical verification uses ideal decoder decisions, supplied logical inputs,
and exact expectations. It executes explicit noise in the supplied circuit
but adds none itself. QuiZX checks the logical source graph independently.

Dynamic execution has work and attempt limits. Attempt exhaustion discards
the shot with its history; other execution failures return errors. Retry
regions require an isolated source; nested retries and reused output cuts are
unsupported. Guarded-stage lowering limits each interacting group to 4,096
reachable choices by default. Independent members with a common clock can
use separate choice tables in one stage. Members that share qubits, selectors,
or parity updates may need a joint table.

See the [Python API](../api/python.rst) or
[Rust API](../api/rust.md) for configuration options.
