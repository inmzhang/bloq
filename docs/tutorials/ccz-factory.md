# 8T-1CCZ Distillation Factory

Two $8T \to 1\,\mathrm{CCZ}$ magic-state distillation factories in the Bloq
gallery—a conventional full-duration lattice-surgery layout (`CCZ_4X3X6`) and a
**temporally encoded lattice-surgery (TELS)** variant (`CCZ_4X3X7_TELS`)—trade
spacetime volume against extra parity postselection, decomposing accepted
$|CCZ\rangle$ output infidelity into upstream $T$-source error and internal
physical circuit noise.

## Factory geometries and postselection checks

| Architecture | Gallery ID | Rounds per surgery layer | Postselection predicate (`discard`) |
| --- | --- | --- | --- |
| Conventional | `CCZ_4X3X6` | $d$ | Reject odd terminal $X$-basis check parity |
| TELS | `CCZ_4X3X7_TELS` | $\lceil 2d / 3 \rceil$ | Reject odd terminal $X$ parity **or** odd parity across five redundant $Z$-type surgery readouts |

```python
import bloq

factories = {
    "non-tels": bloq.GalleryItem.CCZ_4X3X6,
    "tels": bloq.GalleryItem.CCZ_4X3X7_TELS,
}
for name, entry in factories.items():
    graph = entry.load()
    graph.save(f"{name}.blog")
    program = bloq.compile(graph, distance=3)
    program.save(f"{name}.bloqir")
```

::::{md-tab-set}
:::{md-tab-item} Conventional (`4×3×6`)
```{bloq-view} ccz_4x3x6
```
:::
:::{md-tab-item} TELS (`4×3×7`)
```{bloq-view} ccz_4x3x7_tels
```
:::
::::

## Analytical source-error versus circuit-noise decomposition

Modeling the eight input magic states via independent
[calibrated $T$-source proxies](t-gate.md#t-source-proxy) (logical $Z$ error
probability $q$ per input) inside a factory subject to physical circuit-level
depolarizing noise $p$ separates three error regimes relative to ideal
$|CCZ\rangle = \mathrm{CCZ}|+++\rangle$:

| Regime | Parameters | Observable quantity |
| --- | --- | --- |
| Circuit-noise floor | $p > 0,\; q = 0$ | Topological/decoding error floor $C(d)$ under ideal $T$ inputs |
| Ideal-circuit distillation | $p = 0,\; q > 0$ | Distilled source error $S(q)$ from undetected multi-$T$ faults |
| Combined operation | $p > 0,\; q > 0$ | Total conditional infidelity (compared against additive baseline $C(d) + S(q)$) |

At $p = 0$, the $8T \to 1\,\mathrm{CCZ}$ parity check rejects all odd-weight
input $Z$-fault patterns, yielding acceptance probability $g_s(q)$ and
conditional output infidelity $S(q)$:

$$
g_s(q) = \frac{1 + (1 - 2q)^8}{2}, \qquad
S(q) = \frac{28 q^2 (1 - q)^6 + 56 q^4 (1 - q)^4 + 28 q^6 (1 - q)^2}{g_s(q)}
= 28 q^2 + O(q^3).
$$

## Path-postselected simulation

Because four adaptive Clifford S-corrections yield $2^4 = 16$ selective readout
trajectories, characterization samples all 16 fixed paths in Clifft and applies
[offline PyMatching decoding and path postselection](t-gate.md#offline-decoding-and-path-based-postselection).

Download {download}`tutorial_ccz_simulation.py <../examples/tutorial_ccz_simulation.py>`
and {download}`ccz-circuits.zip <../assets/experiments/ccz-circuits.zip>`
($d = 9$, $p = 10^{-3}$) into one directory and run under Python 3.12+:

```sh
uv add "clifft==0.14.0" "pymatching>=2.4,<3" "stim>=1.16,<2"
uv run python tutorial_ccz_simulation.py
```

(Adjust sample count via `--shots` and input phase-flip rates via `--q`;
`ccz-results.jsonl` is opened with exclusive file creation, so pass a fresh
`--output <path>` on subsequent runs.)

```{literalinclude} ../examples/tutorial_ccz_simulation.py
:language: python
```

## Retained simulation results

Conditional $|CCZ\rangle$ output infidelity and factory discard rate (excluding
upstream $T$-cultivation retries) at $p = 10^{-3}$:

```{figure} ../assets/experiments/ccz-factory-response.svg
:alt: CCZ factory response to input T infidelity for conventional and TELS layouts.
```

Circuit-only infidelity floors $C(d)$ ($q = 0$, $p = 10^{-3}$, aggregated across
all 16 trajectories with nominal 95% confidence half-widths):

| Code distance $d$ | Conventional (`4×3×6`) floor $C(d)$ | TELS (`4×3×7`) floor $C(d)$ |
| --- | ---: | ---: |
| 9 | $(3.500 \pm 0.257) \times 10^{-4}$ | $(2.922 \pm 0.237) \times 10^{-4}$ |
| 11 | $(5.202 \pm 0.364) \times 10^{-5}$ | $(3.723 \pm 0.309) \times 10^{-5}$ |
| 13 | $(7.251 \pm 0.809) \times 10^{-6}$ | $(5.854 \pm 0.598) \times 10^{-6}$ |
| 15 | $(0.853 \pm 0.278) \times 10^{-6}$ | $(1.037 \pm 0.304) \times 10^{-6}$ |
