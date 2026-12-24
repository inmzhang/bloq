# Quick Start

Bloq supports two primary compilation workflows, demonstrated below on built-in
gallery circuits at code distance $d = 3$:

1. **Static Clifford compilation** (`cnot`), which lowers directly to Bloq IR
   and emits a single deterministic Stim circuit.
2. **Adaptive non-Clifford compilation** (`t_gate`), which lowers magic-state
   cultivation retries and measurement-selected basis choices into structured
   Bloq IR for dynamic execution or verification.

:::{note}
The `BLOQIR 2` outputs shown below correspond to a development checkout of
`main` (see [Installation](installation.md)).
:::

## Static logical CNOT

### 1. Load the block graph

The `cnot` gallery entry implements a two-qubit logical CNOT via an ancilla
patch and $\overline{Z}\otimes\overline{Z}$ / $\overline{X}\otimes\overline{X}$
lattice-surgery merges between open temporal `Port` blocks:

::::{md-tab-set}
:::{md-tab-item} Python
```{literalinclude} ../examples/quickstart.py
:language: python
:start-after: "# [cnot-load-start]"
:end-before: "# [cnot-load-end]"
```
:::
:::{md-tab-item} Rust
```{literalinclude} ../examples/rust/quickstart.rs
:language: rust
:start-after: "// [cnot-load-start]"
:end-before: "// [cnot-load-end]"
:dedent: 4
```
:::
:::{md-tab-item} CLI
```sh
bloq gallery
bloq view --gallery cnot --html
```
:::
::::

::::{container} bloq-example-layout
```{literalinclude} ../examples/quickstart-cnot.blog
:language: blog
```
:::{container} bloq-example-render
```{bloq-view} cnot
```
:::
::::

### 2. Compile to Bloq IR and visualize dependencies

Compiling at $d = 3$ resolves correlation surfaces, generates reusable physical
circuit templates, composes cross-block stabilizer detectors, and binds output
Pauli-frame equations:

::::{md-tab-set}
:::{md-tab-item} Python
```{literalinclude} ../examples/quickstart.py
:language: python
:start-after: "# [cnot-compile-start]"
:end-before: "# [cnot-compile-end]"
```
:::
:::{md-tab-item} Rust
```{literalinclude} ../examples/rust/quickstart.rs
:language: rust
:start-after: "// [cnot-compile-start]"
:end-before: "// [cnot-compile-end]"
:dedent: 4
```
:::
:::{md-tab-item} CLI
```sh
bloq compile --gallery cnot -d 3 --backend ir-text -o cnot.bloqir
bloq view cnot.bloqir --svg --include-classical -o cnot.svg
```
:::
::::

Because `cnot` contains neither retry regions nor runtime guards
(`program.stats().is_static == True`), its IR forms a fixed DAG of quantum
placements (`Quantum`), indexed logical readouts (`Observable`), and output
Pauli-frame expressions (`Compute`). Render the dependency graph with
`program.to_svg(include_classical=True)` (Python) or `program.to_svg(true)`
(Rust):

```{raw} html
<div class="bloq-output bloq-ir-graph" role="region" aria-label="CNOT IR graph including classical nodes" tabindex="0">
```
```{image} ../assets/quickstart-cnot-ir.svg
:alt: Compiled CNOT dependency graph including quantum and classical nodes.
```
```{raw} html
</div>
```

```{raw} html
<div class="bloq-output" role="region" aria-label="Compiled CNOT Bloq IR" tabindex="0">
```
```{literalinclude} ../examples/quickstart-cnot.bloqir
:language: text
```
```{raw} html
</div>
```

{download}`Download complete CNOT Bloq IR (quickstart-cnot.bloqir) <../examples/quickstart-cnot.bloqir>`.

### 3. Emit a static Stim circuit

For static Clifford programs, the Stim emitter linearizes node templates in
topological order and resolves all detectors and logical observables into one
global measurement record (`rec[-k]`):

::::{md-tab-set}
:::{md-tab-item} Python
```{literalinclude} ../examples/quickstart.py
:language: python
:start-after: "# [cnot-emit-start]"
:end-before: "# [cnot-emit-end]"
```
:::
:::{md-tab-item} Rust
```{literalinclude} ../examples/rust/quickstart.rs
:language: rust
:start-after: "// [cnot-emit-start]"
:end-before: "// [cnot-emit-end]"
:dedent: 4
```
:::
:::{md-tab-item} CLI
```sh
bloq emit cnot.bloqir -o cnot.stim
```
:::
::::

```{raw} html
<div class="bloq-output" role="region" aria-label="Emitted CNOT Stim circuit" tabindex="0">
```
```{literalinclude} ../examples/quickstart-cnot.stim
:language: text
```
```{raw} html
</div>
```

{download}`Download emitted Stim circuit (quickstart-cnot.stim) <../examples/quickstart-cnot.stim>`.

(dynamic-logical-t-gate)=
## Dynamic logical $T$ gate

### 1. Load the block graph

The `t_gate` gallery layout couples a cultivated `T` block (`[1, 0, 0]`) to a
data wire through a spatial $\overline{Z}\otimes\overline{Z}$ merge (`mzz`) and
terminates the ancilla in a selective `XY` measurement cap (`resolve 5 if !mzz`,
selecting $X$ when `mzz == 0` and $Y$ when `mzz == 1`):

::::{md-tab-set}
:::{md-tab-item} Python
```{literalinclude} ../examples/quickstart.py
:language: python
:start-after: "# [t-load-start]"
:end-before: "# [t-load-end]"
```
:::
:::{md-tab-item} Rust
```{literalinclude} ../examples/rust/quickstart.rs
:language: rust
:start-after: "// [t-load-start]"
:end-before: "// [t-load-end]"
:dedent: 4
```
:::
:::{md-tab-item} CLI
```sh
bloq view --gallery t_gate --html
```
:::
::::

::::{container} bloq-example-layout
```{literalinclude} ../examples/quickstart-t.blog
:language: blog
```
:::{container} bloq-example-render
```{bloq-view} t_gate
```
:::
::::

### 2. Compile to dynamic Bloq IR

::::{md-tab-set}
:::{md-tab-item} Python
```{literalinclude} ../examples/quickstart.py
:language: python
:start-after: "# [t-compile-start]"
:end-before: "# [t-compile-end]"
```
:::
:::{md-tab-item} Rust
```{literalinclude} ../examples/rust/quickstart.rs
:language: rust
:start-after: "// [t-compile-start]"
:end-before: "// [t-compile-end]"
:dedent: 4
```
:::
:::{md-tab-item} CLI
```sh
bloq compile --gallery t_gate -d 3 --backend ir-text -o t-gate.bloqir
bloq view t-gate.bloqir --svg --include-classical -o t-gate.svg
```
:::
::::

Unlike `cnot`, this program cannot be emitted as a single static Stim circuit
(`emit_stim` raises `StimEmissionError`):

- **Nested `RepeatUntilSuccess` region (`N4`):** Encapsulates $T$-state
  cultivation and escape. Inside the region body, a `Compute` node takes the
  Boolean OR of two logical observable `Flip` predictions as the restart
  predicate (`true` repeats; `false` accepts), while physical postselection
  syndromes (`restart`) abort failed attempts early.
- **Guarded basis selection (`N2`):** Decoded `mzz` (`Observable 2`, node `N8`)
  drives mutually exclusive guards enabling either the transversal $X$-readout
  instance or the twist $Y$-readout instance, together with conditionally
  activated `Observable fragment` nodes (`when`) that compose into the surviving
  data output's Pauli-frame observable (`Observable 3`, node `N12`).

```{raw} html
<div class="bloq-output bloq-ir-graph" role="region" aria-label="T Gate IR graph including classical nodes" tabindex="0">
```
```{image} ../assets/quickstart-t-ir.svg
:alt: Compiled T-gate dependency graph showing quantum nodes, classical readouts, guarded fragments, and the RepeatUntilSuccess cultivation region.
```
```{raw} html
</div>
```

```{raw} html
<div class="bloq-output" role="region" aria-label="Compiled dynamic T gate Bloq IR" tabindex="0">
```
```{literalinclude} ../examples/quickstart-t.bloqir
:language: text
```
```{raw} html
</div>
```

{download}`Download complete T-gate Bloq IR (quickstart-t.bloqir) <../examples/quickstart-t.bloqir>`.

To verify or simulate dynamic Bloq IR, lower it to the [Bloq VM](../backends/vm.md);
for static circuit-distance analysis of a fixed selective path, compile a
[Clifford proxy](../backends/verification.md).

## Next steps

- [Interactive Editor](editor.md) — author geometry and live BLOG in 3D.
- [User Guide](../user-guide.md) — formal model, correlation surfaces, circuit
  constructions, Bloq IR semantics, and verification layers.
- [Examples](../gallery/index.md) — 35 built-in Clifford, magic-state factory,
  and arithmetic block graphs.
- [CLI](../reference/cli.md), [Python API](../api/python.rst), and
  [Rust API](../api/rust.md) — complete interface specifications.
