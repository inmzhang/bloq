# Logical T Gate

Magic-state gate teleportation implements a logical $T$ gate by coupling a
cultivated $\lvert T\rangle$ resource to a data patch and selecting an $X$- or
$Y$-basis ancilla measurement from the decoded merge parity. Below we compile
the adaptive Bloq IR, verify its noiseless logical state in Bloq VM, and compare
noisy physical cultivation against a calibrated single-parameter $T$-source
proxy.

## Teleportation layout and compiled IR

The `t_gate` gallery graph couples an open data wire (`[0, 0, 0] -> [0, 0, 2]`)
to a cultivated `T` resource (`[1, 0, 0]`) via a spatial
$\overline{Z}\otimes\overline{Z}$ merge (`mzz`) whose decoded parity selects an
`X` (`mzz == 0`) or `Y` (`mzz == 1`) readout cap at `[1, 0, 2]`:

```{literalinclude} ../examples/tutorial_t_gate.py
:language: python
:start-after: "# [source-start]"
:end-before: "# [source-end]"
```

```{bloq-view} t_gate
```

```{mermaid}
flowchart LR
  source["T block (RUS cultivation)"] --> merge["Spatial ZZ merge"]
  data["Data input Port"] --> merge
  merge --> bit["Decoded mzz"] --> cap["Guarded X / Y readout cap"]
  merge --> output["Data output Port + Pauli frame"]
  cap --> output
```

Compiling produces dynamic Bloq IR containing the nested `RepeatUntilSuccess`
cultivation region, mutually exclusive quantum guards on the `X`/`Y` cap
templates, and conditional readout fragments composing into the output Pauli
frame:

```{literalinclude} ../examples/tutorial_t_gate.py
:language: python
:start-after: "# [compile-start]"
:end-before: "# [compile-end]"
```

Lowering the compiled IR to [Bloq VM](../backends/vm.md) verifies noiseless
execution of $T|+\rangle$, yielding corrected Bloch expectations
$(\langle\overline{X}\rangle, \langle\overline{Y}\rangle, \langle\overline{Z}\rangle) = (1/\sqrt{2}, 1/\sqrt{2}, 0)$:

```{literalinclude} ../examples/tutorial_t_gate.py
:language: python
:start-after: "# [execute-start]"
:end-before: "# [execute-end]"
```

(t-source-proxy)=
## Calibrated $T$-source proxy model

Simulating full color-code cultivation inside large multi-$T$ circuits incurs
substantial non-Clifford and retry overhead. A first-order **calibrated
$T$-source proxy** replaces physical cultivation with an ideal $|T\rangle$
preparation (`prepare_t_with_mpps=True`) followed by an independent logical $Z$
phase flip of probability $q$ calibrated from
[T State Cultivation](t-cultivation.md#cultivated-state-calibration) at matching
$(d, p, \text{GAP})$, while retaining circuit-level noise $p$ on all subsequent
lattice-surgery and readout operations (and tracking cultivation retry overhead
separately).

Because a single scalar $q$ does not guarantee equality of full completely
positive trace-preserving (CPTP) noise channels, proxy accuracy must be checked
against physical-cultivation simulations across tomographically complete inputs.

(offline-decoding-and-path-based-postselection)=
## Why noisy characterization uses fixed-path offline decoding

Bloq VM (`bloq_sim`) executes adaptive trajectories dynamically, but its timed
runtime uses a **parametric mock decoder** rather than a real-time minimum-weight
perfect-matching decoder (see [Verification and Limitations](../backends/verification.md)).
To measure calibrated physical-noise logical error rates with `PyMatching` +
`Clifft` without a live streaming syndrome decoder, we evaluate adaptive basis
selection via **path-postselected offline decoding**:

1. **Equal-budget path sampling:** Specialize both selective arms (`X` and `Y`)
   into fixed circuits (inserting 10 memory rounds before basis selection and 10
   before terminal readout) and sample $N$ shots per arm in Clifft.
2. **Offline GAP and syndrome decoding:** Decode detector records in PyMatching,
   filtering cultivation checks and source GAP thresholds.
3. **Causal path consistency filter:** Retain a shot on arm $b \in \{X, Y\}$ if
   and only if the decoded `mzz` selector actually chooses arm $b$ (discarding
   mismatched paths as an unbiased rejection-sampling filter rather than a
   physical failure; for two equally sampled arms, effective attempts equal $N$).
4. **Channel scoring:** Apply decoded output Pauli frames to compute input-state
   infidelities across $\{|0\rangle, |1\rangle, |+\rangle, |-\rangle, |+i\rangle, |-i\rangle\}$
   (equally weighted mean) alongside an independent Choi-state entanglement
   infidelity.

## Reproducing the $d = 9$ characterization

Download {download}`tutorial_t_gate_simulation.py <../examples/tutorial_t_gate_simulation.py>`
and {download}`t-gate-characterization-d9.zip <../assets/experiments/t-gate-characterization-d9.zip>`
into one working directory and run with Python 3.12+:

```sh
uv add "clifft==0.14.0" "stim>=1.16,<2" \
  "pymatching @ git+https://github.com/inmzhang/PyMatching.git@de4bb3e0796c1c9873d3ed5d1704364db10592cb"
uv run python tutorial_t_gate_simulation.py
```

(Default `--shots 1000` verifies the pipeline; increase `--shots` to resolve
$\sim 10^{-5}$ error rates.)

```{literalinclude} ../examples/tutorial_t_gate_simulation.py
:language: python
```

```{figure} ../assets/experiments/t-gate-characterization.svg
:alt: Accepted output infidelity for six logical inputs, their mean, and an independent Choi check, comparing the physical cultivated source with its calibrated proxy at distance 9 and physical noise strength 0.001. Error bars are nominal 95% half-widths.
```
