# VM Verification

**Bloq VM** (`bloq_vm`, backed by the factored inverse-tableau engine
`bloq_sim`) executes compiled [Bloq IR](ir.md) programs containing non-Clifford
gates, runtime basis and branch selection, `RepeatUntilSuccess` cultivation
loops, and `Discard` postselection. It exposes two complementary execution
modes:

1. **Untimed noiseless physical verification** (`bloq.run_noiseless` /
   `bloq::vm::run_bloq*`), checking compiled physical circuits and adaptive
   Pauli frames under ideal decoder decisions.
2. **Timed causal simulation** (`bloq.lower_vm` / `bloq::vm::lower` + `run`),
   modeling source release epochs, decoder latency, factory retry delays, QEC
   memory waits, and optional circuit/idle noise trajectories under a stochastic
   mock decoder.

## Untimed noiseless physical verification

`bloq.run_noiseless` executes the compiled physical gates, conditional domain-wall
Paulis, guarded alternatives, and native retry loops while injecting ideal
logical `"zero"` ($|0\rangle^{\otimes k}$) or `"plus"` ($|+\rangle^{\otimes k}$)
inputs and capturing output patches onto private simulator qubits prior to any
physical patch reuse.

```python
import bloq

graph = bloq.GalleryItem.T_GATE.load()
program = bloq.compile(graph, distance=3, prepare_t_with_mpps=True)
report = bloq.run_noiseless(
    program, shots=3, seed=17, input_state="plus", include_signature=True,
)
assert report["discarded"] == 0
assert report["all_detectors_constant"]
```

- **Compact `T` preparation.** For routine logical channel checks, pass
  `prepare_t_with_mpps=True` (`CompileConfig::with_prepare_t_with_mpps(true)`
  in Rust). Each `T` block uses product-state resets, one physical `T` gate,
  and a noiseless stabilizer `MPP`. This skips cultivation retries. If no other
  dynamic control remains, `bloq stats` reports `Static: Yes`, but Stim emission
  still rejects the physical `T`. The example above retains an adaptive cap.
  For static Clifford distance analysis, `--clifford-proxy` substitutes ideal
  Clifford ports and pins a reachable selective path. Omit both options to
  test cultivation and escape.
- **Output expectations and joint signatures:** Accepted shots report
  frame-corrected $(\langle\overline{X}\rangle, \langle\overline{Y}\rangle, \langle\overline{Z}\rangle)$
  marginals in `program.logical_outputs()` order. For $k \le 6$ logical outputs,
  `include_signature=True` evaluates all $4^k - 1$ nontrivial joint Pauli
  expectations (excluding $I^{\otimes k}$; for example, 15 values for $k = 2$)
  to expose multi-qubit entanglement or phase errors invisible to single-qubit
  marginals (raising an error if $k > 6$).
- **Detector constancy:** `all_detectors_constant` verifies that every active
  detector evaluates deterministically across accepted shots (vacuously `True`
  when no accepted shots or no active detectors exist; detectors spanning an
  ideal input replacement on reused qubits are omitted while intra-segment
  detectors remain checked). Programs reusing output patches require this
  untimed executor.

## Timed causal lowering and execution

Python's `bloq` distribution includes the VM by default; Rust callers enable
`bloq` feature `vm` (which also enables `bloq_sim/runtime-simd` on x86-64).
Lowering compiles Bloq IR once into a dense task and register ISA (`VmProgram` /
`bloq::vm::Program`), reusable across many seeded shots:

| Bloq IR construct | Lowered VM task | Runtime semantics |
| --- | --- | --- |
| `QuantumNode` | `Quantum` | Executes the physical gate stream of the guard-selected instance set |
| `MemoryPadding` node | `MemoryRounds` | Executes a fixed count of QEC extraction cycles |
| Join or retry seam | `WaitFor` | Loops whole QEC rounds (plus sub-round physical idle) until upstream producers settle |
| Unindexed `Observable` | Parity / binding tasks | Evaluates shared readout fragment without issuing a decoder solve |
| Indexed `Observable` | `Observable` + `Decode` | Queries the mock streaming decoder once, publishing `Corrected` and `Flip` registers |
| `Compute` | `Eval` | Evaluates Boolean bytecode strictly once all input registers are ready |
| `Discard` | `Discard` | Marks the shot discarded and cancels unissued tasks |
| `RepeatUntilSuccess` | `Rus` + `SignalReady` | Replays `body` on physical `restart` or `true` restart predicate; commits accepted exports |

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

Always check `result.discarded` (`result.artifact.discarded` in Rust) before
querying `logical_bloch()`, as rejected shots commit no logical output. Reversed
temporal `Port`s execute ideal Bell preparation/measurement adapters even when
circuit noise is enabled.

:::{important}
**Mock decoder scope.** The timed runtime's default streaming decoder is a
parametric stochastic policy model (configurable acceptance and residual-flip
rates), not a minimum-weight perfect matching or belief-propagation syndrome
decoder. Timed VM simulations verify causal control, waiting, and state
evolution; calibrated logical error rates require real syndrome decoding (see
[Verification and Limitations](verification.md)).
:::

## Timing, noise, and causal readiness

| Configuration parameter | Meaning | Default |
| --- | --- | --- |
| `gate_duration` | Wall-clock duration per nonempty physical moment ($> 10^{-9}$) | `1.0` |
| `decoder_latency_rounds` | Decoder solve latency measured in local memory-round durations | `10` |
| Source release epochs | Earliest start times for `factory`, `input`, and `clifford` sources | `0.0` |
| Circuit & idle noise | Uniform gate/reset/readout noise plus wait depolarization $\min(\Delta t \cdot r, 0.75)$ at rate $r = p_{\mathrm{idle}} / \text{gate\_duration}$ | Disabled |

In Python, `bloq.lower_vm` uses `source_release_time` for the external input
when `input_release_time=None` (the default).

The runtime advances a single causal clock, settling all completions at epoch
$t$ before issuing ready tasks at $t$ (with causal moment alignment across
dependencies via `bloq_ir::lowering::align_causal_moment_lanes`):

- Disjoint-qubit tasks overlap freely, whereas multi-patch joins wait for all
  participating patches, factory acceptances, and resolved classical selectors.
- Live waiting patches execute integer QEC memory cycles and fill residual
  sub-round gaps to known deadlines with physical idle intervals; output patches
  remain QEC-protected until their terminal Pauli-frame bits resolve.
- Failed `RepeatUntilSuccess` attempts cancel unissued body tasks without
  rewinding physical time; accepted `T` factories complete the configured
  `decoder_latency_rounds` (`factory_gap`) hold after cultivation and escape
  finish.

## Diagnostics, reproducibility, and resource bounds

- **Instruction and trace artifacts:** Lowered programs and per-shot
  `ExecutionArtifact` traces serialize to diagnostic JSON (recording
  `metadata.backend = "bloq_sim"`, task intervals, decoder deadlines,
  `memory_round` / `idle` waits, and `peak_rank`, the maximum nonzero amplitude
  count in any single factored `bloq_sim` component). JSON schemas are
  diagnostic and may evolve across releases; persist programs via `.bloqir` or
  `.bloq` codecs.
- **Deterministic PRNG streams:** Task 0 at epoch 0 consumes the shot seed
  directly; all other tasks, noisy wait loops, retry epochs, and mock-decoder
  solves derive independent keyed streams from `(seed, task_id, epoch)`.
- **Numerical precision and resource caps:** `bloq_sim` evaluates double-precision
  amplitudes, pruning magnitudes $\le 10^{-12}$ by default and enforcing up to
  64 virtual qubits and $2^{20}$ (`1,048,576`) nonzero amplitudes per entangled
  component (configurable in Rust via `runtime::run_with_rank_cap`). Lowering
  caps cumulative `REPEAT` expansion (configurable in Rust via
  `lower_with_flatten_limits`) and limits coupled guarded-choice tables to
  `DEFAULT_MAX_QUANTUM_VARIANTS` (`4,096`) per interacting group. Exhausting the
  retry-attempt limit (`DEFAULT_RUS_ATTEMPT_CAP` in untimed verification,
  `RuntimeLimits::max_attempts` in timed runs; both default to `100`) records a
  discarded shot; exceeding structural or amplitude limits returns a typed
  error. Nested retry regions and reused output cuts in timed mode are
  unsupported.

For an end-to-end timed hardware-emulation walkthrough, see
[Emulate Hardware Synchronization](thth.md).
