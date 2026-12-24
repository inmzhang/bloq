# Actions

While blocks and pipes specify topological spacetime geometry, **actions** bind
logical measurement outcomes to Boolean expressions that govern adaptive basis
selection, structural branching, Pauli-frame feedback, and shot postselection.

During compilation, Bloq derives the physical readout parities, decoder queries,
and causal dependency constraints required by authored actions. Concrete
execution timestamps are not fixed by source coordinates or statement order:
they depend at runtime on the backend's scheduling model, resource-factory retry
counts, input arrival epochs, and decoder latency.

## Action forms

| Action | `BLOG` syntax | Operational semantics |
| --- | --- | --- |
| Named measurement | `mzz = measure 1 -> +X` | Bind a decoder-corrected logical parity bit ($0$ for $+1$, $1$ for $-1$) at a block or spatial pipe |
| Boolean binding | `odd = m1 ^ m2` | Define a pure Boolean expression over available measurements, bindings, or module inputs |
| Resolve | `resolve 5 if odd`<br>`resolve corr if odd` | Select the runtime basis of a selective cap or the active arm of a structural `branch` |
| Pauli feedback | `feedback Z 1 -> +Z if odd` | Apply a logical Pauli frame update across an oriented block wire |
| Discard | `discard if bad` | Postselect the shot, rejecting execution when the predicate holds |

Geometric targets reference blocks by module-local numeric ID or `[x, y, z]`
coordinate, and incident pipes by appending `-> ±X`, `-> ±Y`, or `-> ±Z`.

### Named measurement (`measure`)

`name = measure target` names a logical observable already realized by the
patch geometry; naming a block never implicitly terminates a continuing temporal
wire.

- **Block targets:** Must terminate in a measured face—an exposed top ($+Z$)
  cube face, a fixed `X`/`Z` cap, a terminal or spatial `Y` block (negated if
  attached via `-H>`), or a resolved selective cap (`XY`, `XZ`, `YZ`). `Port`
  and `T` blocks cannot serve as measurement targets.
- **Pipe targets:** Must be spatial (`±X` or `±Y`), identifying a
  lattice-surgery merge. The direction locates the seam rather than naming the
  measured Pauli operator: an ordinary spatial pipe measures the joint Pauli
  basis complementary to its temporal face (for example, a `+X` pipe between two
  `XZX` cubes measures $\overline{Z}\otimes\overline{Z}$), with endpoint frames
  exchanged across `-H>`.

Every named measurement evaluates to its **decoder-corrected** logical bit—combining
raw physical measurement parities, folded earlier readouts, crossed feedback
terms, and the decoder's flip prediction—and must admit an **output-safe**
correlation surface (`I` on all ordinary live outputs and at most `Z` on live
`Multiplex` outputs) under every reachable branch assignment (see
[Correlation Surfaces](../theory/correlation-surfaces.md#step-3-causal-readouts)).

### Boolean binding

`name = expr` binds a Boolean combination of named measurements, prior bindings,
and classical module inputs without introducing quantum operations. Operators in
decreasing precedence are `!` (NOT), `&` (AND), `^` (XOR), and `|` (OR), with
parentheses overriding precedence. Evaluation is strict (non-short-circuiting):
all referenced operands must become causally available before the binding fires.

(resolve)=
### Basis and branch selection (`resolve`)

`resolve target if condition` resolves a binary geometric or basis choice from a
corrected Boolean condition:

- **Selective measurement cap (`XY`, `XZ`, `YZ`):** `condition == true` selects
  the first basis letter and `false` selects the second (`XY` selects $X$ on
  `true` and $Y$ on `false`; reversed spellings `YX`, `ZX`, `ZY` invert the
  mapping and canonicalize to `XY`/`XZ`/`YZ` with negated conditions on save).
  Physical readout of the cap waits until its resolved selector is ready.
- **Structural `branch` region:** Selects either the `true` or `false` block/pipe
  arm sharing a common external boundary interface; unselected arms issue no
  physical gates or measurements. Branch arms must connect to the shared
  interface and cannot contain nested `branch` regions, `Port`s, `T` blocks, or
  selective caps.

### Logical Pauli feedback (`feedback`)

`feedback P target [, P target ...] [if condition]` applies logical Pauli
corrections $P \in \{X, Y, Z\}$ when `condition` holds (or unconditionally if
`if` is omitted).

- A **wire target** (`block -> dir`) specifies the incident pipe explicitly in
  `block`'s local Pauli frame (exchanging $X \leftrightarrow Z$ if moved to the
  opposite endpoint of a `-H>` pipe).
- A **bare block target** (`block`) resolves deterministically to the block's
  outgoing temporal pipe, else incoming temporal pipe, else unique spatial pipe
  (or the retained stationary output wire for a `Multiplex` port).

Feedback acts algebraically on every correlation surface crossing the target
wire: if the surface's local Pauli support anticommutes with $P$ (nonzero
symplectic inner product), `condition` XORs into that surface's readout or
output-frame recipe. Repeated or multi-target crossings accumulate mod 2.

(discard)=
### Shot postselection (`discard`)

`discard if condition` marks the entire shot as rejected once `condition`
evaluates to `true`. In dynamic execution, pending unissued operations cancel,
whereas already-executed operations are not rewound. Unlike `T`-block
cultivation—which retries locally inside a compiled `RepeatUntilSuccess`
region—`discard` aborts the shot without retrying the enclosing program.

## Causal `ActionDag`

Bloq analyzes authored actions together with the guarded correlation space to
construct a directed acyclic graph (`ActionDag`) whose edges combine explicit
Boolean variable references with implicit surface-induced dependencies (for
example, a readout whose only output-safe surface crosses a selective cap, a
structural branch arm, an earlier folded readout, or a conditional feedback
site). Cyclic dependencies are rejected during validation as causally
unrealizable.

::::{md-tab-set}
:::{md-tab-item} Python
```{literalinclude} ../../bloq_py/examples/action_dag.py
:language: python
:start-after: "[dag-start]"
:end-before: "[dag-end]"
```
:::
:::{md-tab-item} Rust
Requires the [`viz` Cargo feature](../guide.md#render-a-graph):

```{literalinclude} ../../bloq/examples/action_dag.rs
:language: rust
:start-after: "[dag-start]"
:end-before: "[dag-end]"
```
:::
::::

The analyzed 51-node `ActionDag` for `three_bit_adder` illustrates cross-module
measurement, resolve, and feedback dependencies:

```{raw} html
<div class="bloq-output bloq-ir-graph" role="region" aria-label="Three bit adder action DAG" tabindex="0">
```
```{image} ../assets/three-bit-adder-action-dag.svg
:alt: Analyzed source action DAG for the three-bit controlled adder showing measurements, bindings, branch resolves, feedback, and causal edges.
```
```{raw} html
</div>
```

## Worked adaptive examples

### Logical $T$ gate teleportation

A data wire (`[0, 0, 0] -> [0, 0, 2]`) merges spatially with a cultivated `T`
ancilla (`[1, 0, 0] -> [1, 0, 2]`). `mzz` reads the $\overline{Z}\otimes\overline{Z}$
merge parity on `[0, 0, 1] -> +X`, and `resolve [1, 0, 2] if !mzz` selects $X$
readout for `mzz == 0` and $Y$ readout for `mzz == 1`; output Pauli-frame
equations absorb the remaining $Z$ byproduct automatically:

::::{md-tab-set}
:::{md-tab-item} Python
```{literalinclude} ../../bloq_py/examples/action_t_gate.py
:language: python
:start-after: "[build-start]"
:end-before: "[build-end]"
```
:::
:::{md-tab-item} Rust
```{literalinclude} ../../bloq/examples/action_t_gate.rs
:language: rust
:start-after: "[build-start]"
:end-before: "[build-end]"
```
:::
:::{md-tab-item} BLOG
```{literalinclude} ../examples/viewers/action-t-gate.blog
:language: blog
```
:::
::::

```{bloq-view} action_t_gate
:source: examples/viewers/action-t-gate.blog
```

Correlation surface realizing `mzz`:

```{bloq-view} action_t_gate
:source: examples/viewers/action-t-gate.blog
:measurement: mzz
```

(ccz-gate-teleportation)=
### $|CCZ\rangle$ gate teleportation

Three `Multiplex` data ports (`[0, 0, 1]`, `[1, 0, 1]`, `[2, 0, 1]`) couple
data qubits $(x, y, z)$ to an externally supplied $|CCZ\rangle$ state entering
at `[0, 2, 0]`, `[1, 2, 0]`, and `[2, 2, 0]`. Joint parities `m0x`, `m1y`, and
`m2z` resolve structural CZ-correction branches `b0`, `b1`, and `b2` (`false`
terminates in $X$ caps; `true` executes a spatial-Hadamard CZ bridge), while
quadratic AND expressions drive the remaining $Z$ feedback on the retained
multiplex outputs:

| Retained multiplex output | Quadratic $Z$-feedback predicate |
| --- | --- |
| `x` at `[0, 0, 1]` | `m1y & m2z` |
| `y` at `[1, 0, 1]` | `m0x & m2z` |
| `z` at `[2, 0, 1]` | `m0x & m1y` |

::::{md-tab-set}
:::{md-tab-item} Python
```{literalinclude} ../../bloq_py/examples/action_ccz_teleport.py
:language: python
:start-after: "[build-start]"
:end-before: "[build-end]"
```
:::
:::{md-tab-item} Rust
```{literalinclude} ../../bloq/examples/action_ccz_teleport.rs
:language: rust
:start-after: "[build-start]"
:end-before: "[build-end]"
```
:::
:::{md-tab-item} BLOG
```{literalinclude} ../examples/viewers/action-ccz-teleport.blog
:language: blog
```
:::
::::

```{bloq-view} action_ccz_teleport
:source: examples/viewers/action-ccz-teleport.blog
```

Named measurement surfaces (shown under true-arm branch projection):

::::{md-tab-set}
:::{md-tab-item} `m0x`
```{bloq-view} action_ccz_teleport
:source: examples/viewers/action-ccz-teleport.blog
:measurement: m0x
```
:::
:::{md-tab-item} `m1y`
```{bloq-view} action_ccz_teleport
:source: examples/viewers/action-ccz-teleport.blog
:measurement: m1y
```
:::
:::{md-tab-item} `m2z`
```{bloq-view} action_ccz_teleport
:source: examples/viewers/action-ccz-teleport.blog
:measurement: m2z
```
:::
::::
