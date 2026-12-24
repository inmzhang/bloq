# Logical CNOT

An open-port logical CNOT block graph can be constructed programmatically,
inspected through its generating correlation surfaces, closed into
hardware-executable memory experiments via automatic port filling, and decoded
under circuit-level depolarizing noise with Stim and PyMatching.

Download {download}`tutorial_cnot.py <../examples/tutorial_cnot.py>` and run it
with the published release in an isolated environment.

```sh
uv run --no-project --with "bloq-py==0.2.0" --with stim --with pymatching python tutorial_cnot.py
```

To reproduce the development site's `BLOQIR 2` output, run from the root of a
[source checkout](../getting-started/installation.md#source-and-development-setup).
Add PyMatching for this run because the development dependencies omit it.

```sh
uv run --project bloq_py --with pymatching python docs/examples/tutorial_cnot.py
```

## Spacetime construction

Logical CNOT via lattice surgery initializes an ancilla patch in $|+\rangle$,
executes a $\overline{Z}_c\overline{Z}_a$ merge with the control wire followed
by an $\overline{X}_a\overline{X}_t$ merge with the target wire, and measures
the ancilla in $Z$:

```{figure} ../assets/paper/preliminary-cnot-physical.svg
:alt: CNOT parity-measurement circuit with a plus-state ancilla, conditional X/Z corrections, and four lattice-surgery patch snapshots.
:width: 100%

Measurement-based CNOT protocol and corresponding 2D rotated surface-code patch
slices across four time layers.
```

```{literalinclude} ../examples/tutorial_cnot.py
:language: python
:start-after: "# [build-start]"
:end-before: "# [build-end]"
```

```{bloq-view} cnot
```

## Generating correlation surfaces

Up to measurement-dependent Pauli signs, CNOT maps input Pauli generators on
control $c$ and target $t$ according to
$\overline{X}_c \mapsto \overline{X}_c \overline{X}_t$,
$\overline{Z}_c \mapsto \overline{Z}_c$,
$\overline{X}_t \mapsto \overline{X}_t$, and
$\overline{Z}_t \mapsto \overline{Z}_c \overline{Z}_t$. Query
`graph.stabilizers()` to inspect an $\mathbb{F}_2$ basis of the correlation
space:

```{literalinclude} ../examples/tutorial_cnot.py
:language: python
:start-after: "# [correlations-start]"
:end-before: "# [correlations-end]"
```

Because any invertible $\mathbb{F}_2$-linear combination of generators spans the
same stabilizer relation, individual returned basis rows may combine two
canonical generators (for example, $Z_c Z_t \mapsto Z_t$). The four canonical
boundary projections are rendered below:

::::{md-tab-set}
:::{md-tab-item} $\overline{X}_c \to \overline{X}_c \overline{X}_t$
```{bloq-view} cnot
:surface: XXIX
```
:::
:::{md-tab-item} $\overline{Z}_c \to \overline{Z}_c$
```{bloq-view} cnot
:surface: ZZII
```
:::
:::{md-tab-item} $\overline{X}_t \to \overline{X}_t$
```{bloq-view} cnot
:surface: IIXX
```
:::
:::{md-tab-item} $\overline{Z}_t \to \overline{Z}_c \overline{Z}_t$
```{bloq-view} cnot
:surface: IZZZ
```
:::
::::

## Compilation and open-port Stim emission

Compile at $d = 3$, export Bloq IR and its dependency SVG, and emit the static
open-boundary Stim circuit (where open `Port`s lower to noiseless multi-qubit
stabilizer `MPP` boundaries):

```{literalinclude} ../examples/tutorial_cnot.py
:language: python
:start-after: "# [compile-start]"
:end-before: "# [compile-end]"
```

Equivalent CLI invocation:

```sh
bloq compile --gallery cnot -d 3 --backend ir-text -o cnot.bloqir
bloq emit cnot.bloqir -o cnot.stim
```

## Closing ports into hardware experiments and noisy decoding

Physical quantum processors cannot execute multi-qubit ideal `Port` `MPP`s; a
hardware benchmarking experiment instead prepares product stabilizer input
states and measures outputs transversally. `fill_ports_auto` constructs a
covering set of compatible X/Z preparation and readout experiments by greedily
coloring the generator incompatibility graph:

```{literalinclude} ../examples/tutorial_cnot.py
:language: python
:start-after: "# [fill-start]"
:end-before: "# [fill-end]"
```

Annotate uniform circuit-level depolarizing noise at $p = 10^{-3}$, extract the
detector error model, and decode detector shots with PyMatching:

```{literalinclude} ../examples/tutorial_cnot.py
:language: python
:start-after: "# [noise-start]"
:end-before: "# [noise-end]"
```

## Retained logical failure scaling

The curves below show decoded logical error probabilities per shot across odd
code distances and physical error rates for four independent observables from
two auto-filled CNOT experiments (figure titles retain the historical experiment
observable labels `fill0-L0/L1` and `fill1-L0/L1`):

```{figure} ../assets/experiments/cnot-fill0-L0.svg
:alt: Logical error probability for X control to X control times X target.
```

```{figure} ../assets/experiments/cnot-fill0-L1.svg
:alt: Logical error probability for X target to X target.
```

```{figure} ../assets/experiments/cnot-fill1-L0.svg
:alt: Logical error probability for Z control times Z target to Z target.
```

```{figure} ../assets/experiments/cnot-fill1-L1.svg
:alt: Logical error probability for Z target to Z control times Z target.
```
