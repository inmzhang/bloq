# T State Cultivation

An isolated magic-state `T` block compiles into a repeat-until-success
cultivation-and-escape circuit whose output quality trades acceptance rate
against conditional logical infidelity as a function of complementary-gap (GAP)
threshold and surface-code escape distance.

## Source layout and dynamic IR

A minimal magic-state source consists of one `T` block connected along `+Z` to
an output `Port`:

```{literalinclude} ../examples/tutorial_t_cultivation.py
:language: python
:start-at: import bloq
:end-at: return program
```

```{bloq-view} t-source
:source: examples/viewers/t-source.blog
```

Compilation wraps color-code cultivation, lattice-surgery escape, and distance-$d$
growth inside a `RepeatUntilSuccess` region (repeating whenever physical
cultivation checks fail or either logical observable's decoder `Flip` is
nonzero). Because cultivation contains a physical non-Clifford $T$ seed and
runtime retries, whole-program static Stim emission rejects this IR;
`bloq.emit_isolated_t_attempts` exports single-attempt physical Clifft circuits
together with their Clifford $S$-companion DEM circuits for syndrome calibration.

(cultivated-state-calibration)=
## GAP-threshold calibration methodology

Appending 10 surface-code memory rounds after escape models finite decoder
latency before consumption, followed by ideal terminal stabilizer readout.
Clifft simulates the honest non-Clifford single-attempt circuit under uniform
depolarizing noise $p$, while a GAP-enabled PyMatching build decodes syndromes
against the Clifford companion DEM and rejects shots below a specified
complementary-gap threshold (measured in decibels).

For accepted shots, frame-corrected Bloch expectations
$(\langle\overline{X}\rangle, \langle\overline{Y}\rangle)$ along the
$(X + Y)/\sqrt{2}$ eigenaxis determine the conditional logical infidelity:

$$
q = \frac{1}{2}\left(1 - \frac{\langle\overline{X}\rangle + \langle\overline{Y}\rangle}{\sqrt{2}}\right).
$$

Running the calibration script requires Python 3.12+, `clifft`, and the
GAP-enabled `pymatching` fork:

```sh
uv add "bloq-py==0.2.0" "clifft==0.14.0" \
  "pymatching @ git+https://github.com/inmzhang/PyMatching.git@de4bb3e0796c1c9873d3ed5d1704364db10592cb"
```

Download {download}`tutorial_t_cultivation.py <../examples/tutorial_t_cultivation.py>`
and run `uv run python tutorial_t_cultivation.py` (10,000 attempts by default;
override with `--shots`):

```{literalinclude} ../examples/tutorial_t_cultivation.py
:language: python
```

## Retained simulation results

At physical error rate $p = 10^{-3}$ ($2 \times 10^7$ attempts per point;
uncertainties report nominal 95% confidence half-widths):

| Escape distance $d$ | GAP threshold | Acceptance rate | Conditional infidelity $q$ ($\times 10^{-6}$) |
| --- | ---: | ---: | ---: |
| 5 | 12 | 31.319105% | $6.386 \pm 1.517$ |
| 7 | 11 | 39.447890% | $7.985 \pm 1.561$ |
| 9 | 11 | 40.051925% | $7.865 \pm 1.528$ |
| 11 | 11 | 40.120605% | $6.730 \pm 1.403$ |

```{figure} ../assets/experiments/t-cultivation-multi-p.svg
:alt: T-state acceptance versus accepted infidelity for five physical error rates and four distances.
```

Downstream protocols such as [Logical T Gate](t-gate.md) and
[8T-1CCZ Distillation Factory](ccz-factory.md) use $q$ to parameterize a
first-order phase-flip proxy while accounting separately for cultivation
acceptance overhead and residual non-Pauli/correlated error terms.
