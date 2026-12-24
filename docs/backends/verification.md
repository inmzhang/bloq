# Verification and Limitations

Fault-tolerant compilation spans multiple representations—from topological
spacetime layouts to physical stabilizer circuits and noisy runtime trajectories.
No single check certifies all properties simultaneously: algebraic ZX equivalence
ignores hook errors, whereas static Clifford DEM analysis ignores non-Clifford
branching. This chapter specifies what each verification layer in Bloq proves,
its underlying assumptions, and what remains outside its scope.

## Verification matrix

| Layer | Entry point / tool | Property established | Out of scope / limitations |
| --- | --- | --- | --- |
| **1. Source logical equivalence** | `bloq::graph::verify` (`--features graph-verify` on `bloq`, `--features verify` on `bloq_graph`) | Sampled branch/outcome assignments on the authored `BlockGraph` agree projectively (up to nonzero scalar) with a target QuiZX diagram on accepted, nonzero branches | Unsampled assignments on large branch spaces, microscopic CNOT schedules, syndrome detectors, hook errors, and fault distance |
| **2. IR well-formedness** | `Bloq::validate` / `bloq validate` | Structural and dataflow invariants of `Bloq` (DAG acyclicity, pool indices, guard/slot typing, WF-7 measurement ancestry, region contracts) | Source-dependent same-layer qubit occupancy (checked during compiler lowering), logical unitary fidelity, or Stim emittability |
| **3. Declared Clifford flows** | `bloq::stim::StimFlowVerifier` (`--features verify`) | Declared stabilizer flows on physical `Chunk` and `ChunkOrLoop` circuit blocks hold under C++ Stim tableau propagation | Non-Clifford `T` cultivation seeds, fault distance under noise, and decoder error rates |
| **4. Untimed physical execution** | `bloq.run_noiseless` / `bloq::vm::run_bloq*` | Evaluates compiled physical trajectories (including domain-wall `CPAULI`s, adaptive selectors, and output frames) to produce single-qubit marginals and, when `include_signature=True` ($k \le 6$), $4^k - 1$ nontrivial joint Pauli expectations for caller assertions | Automatic oracle comparison without caller expectations, circuit fault distance, syndrome-decoder accuracy, and wait timing |
| **5. Timed causal simulation** | `bloq.lower_vm` / `bloq::vm::lower` + `run` | Causal task readiness, QEC wait loops, RUS retry cancellation, and trajectory evolution under optional noise and a stochastic policy decoder | Calibrated logical error rates (uses a parametric mock decoder, not syndrome matching) |
| **6. Clifford distance proxy** | `compile_clifford_proxy` / `--clifford-proxy` | Compiles static Clifford Bloq IR along one jointly reachable selective-cap trajectory with `T` sources replaced by ideal stabilizer ports (enabling downstream noisy Stim emission and DEM distance analysis) | Unpinned selective branches, structural `branch` projections (must be projected explicitly), and non-Clifford channel fidelity |
| **7. DEM fault-distance certificates** | Stim `shortest_graphlike_error` + pinned [TropiDist](https://github.com/Fanerst/tropidist) | Graphlike ($\le 2$-detector) and exact undecomposed-DEM minimum fault weight $d_{\mathrm{circ}}$ (37 certified cases across 11 layouts) with replayable Stim fault witnesses | Layouts or distances outside the certified corpus, and decoder suboptimality above minimum weight |
| **8. Empirical noisy decoding** | Stim / Clifft sampling + PyMatching (tutorials) | Monte Carlo logical failure probabilities and cultivation GAP acceptance–infidelity curves under circuit noise $p$ | Statistical resolution of ultra-low failure floors without sufficient shot budgets |

## Key methodological distinctions

### Code distance, graphlike distance, and exact DEM distance

Requested patch distance $d$ sets spatial patch dimensions ($d^2$ data qubits)
and default round counts, but three physical effects can cause the actual
circuit fault distance $d_{\mathrm{circ}}$ to differ from $d$:

1. **Hyperedge faults (graphlike vs. exact distance):** Graphlike distance
   considers only DEM error mechanisms firing at most two detectors (edges in a
   matching graph). Single physical faults near twists or domain walls can fire
   three or more detectors; for temporal `Y` initialization and readout under
   uniform depolarizing noise ($p = 10^{-3}$), graphlike distance equals $d$ at
   $d \in \{3, 5, 7, 9\}$, whereas exact TropiDist searches on the full
   undecomposed DEM certify $d_{\mathrm{circ}} = 6$ at $d = 7$ and
   $d_{\mathrm{circ}} = 7$ at $d = 9$ (see
   [Temporal Y Initialization and Measurement](../circuit-constructions.md#y-initialization-and-measurement)).
2. **Closing-round boundary interactions:** A 1-round transversal `X` or `Z` cap
   immediately following a spatial split can expose surviving observables on
   neighboring arms to $d - 1$ or $d - 2$ fault chains at $d \ge 11$ unless
   padded with extra memory rounds on the readout seam (see
   [Readout padding and nearby observables](../circuit-constructions.md#padding-and-nearby-observables)).
3. **Sub-width spatial extensions:** On the tested open-$S$ and opposed-$Y$-memory
   layouts ($d \in \{3, 5, 7\}$), reducing `spatial_y_cap_width` to $w < d$
   yielded circuit fault distance $\min(d, w)$.

Always certify critical layouts at their target distances and noise models
rather than extrapolating from ZX equivalence or $d = 3$ smoke tests.

### Resource-budget refusals versus semantic invalidity

A resource-limit error signals that a computation exhausted its budget.
In Rust, `CompileError::is_resource_limited()` identifies these compilation
failures. They leave graph validity and readout closure undecided.

- **Module certification.** `ModuleCertificationLimits` bounds expanded block
  and instance counts, ROBDD Boolean steps, witness nodes, matrix words, and
  frontier width. Set individual fields with `--limit FIELD=COUNT|unlimited`
  or pass the limits to `CompileConfig::with_certification_limits`.
- **Timed VM lowering.** To bound cumulative `REPEAT` expansion, pass
  `FlattenLimits` to `bloq::vm::lower_with_flatten_limits` in Rust.
- **Simulation.** The default `bloq_sim` cap is $2^{20}$ nonzero amplitudes
  per component. Use `TableauSimulator::set_rank_cap` for a standalone simulator
  or `bloq::vm::runtime::run_with_rank_cap` for a timed VM run.

### Double-precision near-Clifford simulation

`bloq_sim` stores independent active non-Clifford components in IEEE-754
double-precision floating point (`f64`) and prunes individual amplitude updates
with magnitude $\le \epsilon = 10^{-12}$ by default (`set_prune_epsilon`) to
suppress cancellation noise. That threshold controls per-step amplitude pruning
rather than providing a worst-case expectation-error bound across arbitrarily
deep circuits; by contrast, `bloq::graph::verify` (QuiZX `Scalar4`) and
`StimFlowVerifier` operate over exact discrete algebra.
