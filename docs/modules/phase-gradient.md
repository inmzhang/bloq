# Phase-Gradient Rotations

The `phase_gradient` gallery circuit composes 22 single-qubit $\pm\pi/4$
rotations from four reusable `T`-injection module definitions, followed by a
terminal Hadamard seam. It demonstrates native `T` cultivation inside reusable
modules, $180^\circ$ Z-axis instance rotations to pack transverse ancilla arms,
and compositional causal readout planning across 21 module seams.

:::{note}
The internal asset name `phase_gradient_k4` denotes a fixed single-qubit
Clifford+$T$ synthesis benchmark sequence (11 $(R_X, R_Z)$ pairs plus a final
$H$), not a four-qubit phase-gradient register or a general Solovay–Kitaev /
Ross–Selinger synthesizer.
:::

::::{md-tab-set}
:::{md-tab-item} Block graph
```{bloq-view} phase_gradient
```
:::
:::{md-tab-item} Module ownership
```{bloq-view} phase_gradient
:modules:
```
:::
::::

## Implemented unitary sequence

With $R_P(\theta) = \exp(-i \theta P / 2)$, the 22 instances `s00`…`s21` apply
11 consecutive pairs $R_Z(b_k \pi/4)\,R_X(a_k \pi/4)$ ($k = 0,\dots,10$) in
forward time, followed by a terminal Hadamard $H$. The gallery test checks
projective agreement with the QuiZX reference across 32 sampled branch
assignments.

| Pair $k$ | $0$ | $1$ | $2$ | $3$ | $4$ | $5$ | $6$ | $7$ | $8$ | $9$ | $10$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $a_k$ ($R_X$) | $+1$ | $+1$ | $-1$ | $-1$ | $-1$ | $-1$ | $+1$ | $-1$ | $-1$ | $+1$ | $+1$ |
| $b_k$ ($R_Z$) | $+1$ | $+1$ | $-1$ | $-1$ | $+1$ | $-1$ | $-1$ | $+1$ | $+1$ | $-1$ | $+1$ |

Four leaf definitions cover the two rotation axes and signs:

| Definition | Unitary | Local `T` arm | Selective cap |
| --- | --- | --- | --- |
| `RxPlusAtYPlus` | $R_X(+\pi/4)$ | $+Y$ | `ZY` |
| `RxMinusAtYPlus` | $R_X(-\pi/4)$ | $+Y$ | `YZ` |
| `RzPlusAtXPlus` | $R_Z(+\pi/4)$ | $+X$ | `XY` |
| `RzMinusAtXPlus` | $R_Z(-\pi/4)$ | $+X$ | `YX` |

Each leaf module owns temporal `q_in` / `q_out` ports, one native `T` cultivation
block, a named surgery merge `m`, and a selective cap controlled by `resolve`.
Both $R_X$ definitions place a Hadamard pipe (`3 -H> +Z`) on the `T`-source
arm and apply explicit Pauli `feedback`. The $R_Z$ definitions end with
`resolve`, leaving residual Pauli-frame tracking to correlation planning.

```{literalinclude} ../../bloq_graph/assets/phase_gradient_k4.blog
:language: blog
:start-at: module RxPlusAtYPlus
:end-before: module RxMinusAtYPlus
```

## Helical arm packing and compilation

Alternating unrotated placements with `rotate Z 180` spirals the transverse `T`
cultivation arms around the central data column (`+Y`, `+X`, `-Y`, `-X`),
preventing spatial spill collisions between neighboring stages while preserving
the $+Z$ time orientation required by `T` and selective blocks:

```{literalinclude} ../../bloq_graph/assets/phase_gradient_k4.blog
:language: blog
:start-at: s00: RxPlusAtYPlus
:end-at: s07: RzMinusAtXPlus
```

Stage `s21` connects into a parent-owned cube via `s21.q_out -H> 1` to realize
the closing Hadamard without introducing a fifth module definition.

::::{md-tab-set}
:::{md-tab-item} Python
```python
from pathlib import Path
import bloq

example = bloq.GalleryItem.PHASE_GRADIENT
Path("phase-gradient.blog").write_text(example.source(), encoding="utf-8")
graph = example.load()
flat = graph.flatten()
assert flat.t_count == 22 and flat.selective_count == 22
program = bloq.compile(graph, distance=3)
program.validate()
program.save("phase-gradient.bloqir")
```
:::
:::{md-tab-item} Rust
```rust
use bloq::prelude::*;

fn main() -> Result {
    let source = GalleryItem::PhaseGradientK4.build();
    assert_eq!(source.modules().count(), 5);
    assert_eq!(source.instances.len(), 22);
    std::fs::write("phase-gradient.blog", source.to_blog_text())?;
    let program = compile(&source, 3)?;
    program.validate()?;
    std::fs::write("phase-gradient.bloqir", program.to_text())?;
    Ok(())
}
```
:::
:::{md-tab-item} CLI
```sh
bloq compile --gallery phase_gradient -d 3 --backend ir-text -o phase-gradient.bloqir
bloq validate phase-gradient.bloqir
```
:::
::::

Download {download}`phase_gradient_k4.blog <../../bloq_graph/assets/phase_gradient_k4.blog>`
for inspection in the [browser editor](https://bloqec.com/editor/).

## Execution versus static Clifford proxies

Executing the 22-stage non-Clifford channel requires [Bloq VM](../backends/vm.md)
(use `prepare_t_with_mpps=True` when checking the logical unitary rather than
cultivation retries). To inspect static circuit fault distance along one jointly
reachable selective-cap trajectory, compile a seeded Clifford proxy:

```sh
bloq compile --gallery phase_gradient -d 3 --clifford-proxy --proxy-seed 7 -o phase-gradient-proxy.stim
```

As formalized in [Verification and Limitations](../backends/verification.md), a
Clifford proxy replaces `T` regions with ideal stabilizer inputs and pins one
selective path, emitting a static Clifford circuit on which downstream tools
(Stim or TropiDist) can evaluate fault distance rather than simulating the
$R_X$/$R_Z$ unitary channel.
