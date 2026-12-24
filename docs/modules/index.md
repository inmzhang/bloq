# Modules

Modules encapsulate block-graph subcircuits behind typed quantum and classical
interfaces so multi-stage surface-code architectures—such as ripple-carry adders
and rotation chains—can be verified and solved compositionally rather than
authored as monolithic flat coordinate grids.

A **definition** (`module Name { ... }`) owns a private namespace of block IDs,
spacetime coordinates, branch regions, and actions, exposing only declared
quantum `Port`s and Boolean inputs/outputs. An **instance** places a definition
under an affine lattice transform in a parent module. The root definition
`module main` defines the external boundary of the complete program.

Module ownership can be rendered without flattening the hierarchy via
`write_module_html_viewer` / `write_module_gltf_file` in Rust (`viz` feature) or
`export_html_viewer(..., module_view=True)` / `export_gltf(..., module_view=True)`
in Python, and via `bloq view --module-view` on the CLI.

## Composition model

| Construct | `BLOG` syntax | Role |
| --- | --- | --- |
| Definition | `module Stage { ... }` | Reusable parameterized block-graph component |
| Quantum interface | `in q_in: data = 0`<br>`out q_out: data = 2` | Bind a public port name and resource tag to a local `Port` block |
| Classical interface | `in sel`<br>`out parity = m0 ^ m1` | Declare a required Boolean input or export a corrected Boolean expression |
| Instance placement | `s0: Stage @ [2, 0, 4] rotate Z 180` | Instantiate `Stage` under rotation $R$ about $[0,0,0]$ followed by translation $t$ |
| Quantum seam | `s0.q_out -> s1.q_in`<br>`0 -H> s0.q_in` | Elide interface `Port`s and fuse adjacent neighbor blocks (or re-export to a parent `Port`) |
| Classical binding | `s0.parity => s1.sel` | Route a parent value or child classical output into a child classical input |

### Quantum interfaces and seam fusion

Every quantum port of every child instance must be connected **exactly once** in
its parent:

1. **Child-to-child fusion (`c0.out -> c1.in` or `-H>`):** Both child `Port`
   blocks are removed and their interior neighboring blocks are joined directly.
   After applying each instance's placement transform, the two interior blocks
   must occupy adjacent connectable cells with matching port polarity
   (`output` $\to$ `input`), identical resource tags (`data`, `ccz`, etc.), and
   compatible patch boundary bases. Hadamard flags compose mod 2 across the
   three participating segments (the two child `Port` pipes and the parent
   connection): an odd total yields a `-H>` seam and an even total yields `->`.
2. **Parent re-export (`parent_port -> c0.in` or `c1.out -> parent_port`):**
   Exposes a child boundary as part of the parent's own public interface when a
   parent `Port` coincides with the transformed child `Port` position and
   matches its polarity and resource tag, or connects a child boundary directly
   to a parent-owned interior block.

Connections never perform automatic spatial or temporal routing. Resource tags
(`data`, `ccz`, `t`, etc.) enforce static interface typing without inserting
state-preparation circuits.

### Rigid-body transforms and orientation constraints

An instance placement `inst: Def @ t rotate Axis deg` maps every local
coordinate $p \in \mathbb{Z}^3$ to

$$
p_{\mathrm{parent}} = R p + t,
$$

transforming block anchors, pipe directions, face bases, and action targets
recursively across nested hierarchies. Allowed rotations $R \in SO(3, \mathbb{Z})$
depend on the primitives anywhere inside `Def`'s transitive hierarchy:

| Primitives present in `Def` | Permitted instance rotations |
| --- | --- |
| Static `height=d` cubes, pipes, `Port`s, and fixed `X`/`Z` measurement caps only | Arbitrary $90^\circ$ rotations about `X`, `Y`, or `Z` |
| Temporal or spatial `Y` blocks | Identity or $180^\circ$ half-turns about coordinate axes |
| `T`, selective caps, `walk`, `rotate`, or non-default `height` cubes | Rotations about `Z` only (preserving forward time $+Z$) |

The constraints are cumulative. Combining a `Y` block with any time-oriented
primitive in the last row permits only the identity ($0^\circ$) or
`rotate Z 180`. Quarter-turns about `Z` ($\pm90^\circ$) violate the `Y`
constraint.

### Classical interfaces and cross-seam causality

Classical inputs (`in name`) must each be bound once via `=>`, and the resulting
inter-module Boolean dependency graph must be acyclic (`main` cannot declare
unresolved classical `in` parameters). When a child's `feedback` targets a
consumed interface `Port`, compilation transfers the Pauli correction onto the
fused seam wire in the appropriate local frame (swapping $X \leftrightarrow Z$
across `-H>`). Because correlation surfaces compose across module seams
(see [Correlation Surfaces](../theory/correlation-surfaces.md#module-composition)),
upstream feedback in one instance can toggle a downstream readout in another,
and live-output closure is verified both per definition and on the linked root
graph.

## Examples

### Sequential composition: three cascaded CNOTs

`main` instantiates a single `CNOT` definition three times along $+Z$ and fuses
each stage's outputs directly into the next stage's inputs, retaining only four
parent-owned external `Port`s:

::::{md-tab-set}
:::{md-tab-item} Python
```{literalinclude} ../../bloq_py/examples/module_three_cnots.py
:language: python
:start-after: "[build-start]"
:end-before: "[build-end]"
```
:::
:::{md-tab-item} Rust
```{literalinclude} ../../bloq/examples/module_three_cnots.rs
:language: rust
:start-after: "[build-start]"
:end-before: "[build-end]"
```
:::
:::{md-tab-item} BLOG
```{literalinclude} ../examples/viewers/module-three-cnots.blog
:language: blog
```
:::
::::

```{bloq-view} module_three_cnots
:source: examples/viewers/module-three-cnots.blog
:modules:
```

### Multi-module arithmetic slice: AND–MAJ–UMA

A single ripple-carry controlled-adder bit-slice composes CCZ-injected `AND`
($i'_k = q \land i_k$), `MAJ` (carry propagation $c_{k+1}$), and `UMA` (carry
uncomputation and sum extraction), following Low et al.[^low26]:

::::{md-tab-set}
:::{md-tab-item} Python
```{literalinclude} ../../bloq_py/examples/module_controlled_adder.py
:language: python
:start-after: "[build-start]"
:end-before: "[build-end]"
```
:::
:::{md-tab-item} Rust
```{literalinclude} ../../bloq/examples/module_controlled_adder.rs
:language: rust
:start-after: "[build-start]"
:end-before: "[build-end]"
```
:::
:::{md-tab-item} BLOG
```{literalinclude} ../examples/viewers/module-controlled-adder.blog
:language: blog
:start-at: module main {
```
:::
::::

```{bloq-view} module_controlled_adder
:source: examples/viewers/module-controlled-adder.blog
:modules:
```

In isolation, this open bulk slice leaves intermediate carry readouts open on
live outputs and therefore serves as a structural analysis fixture rather than a
standalone compilable root; [Controlled Addition](adder.md) terminates the carry
chain with head and tail modules so all readouts close before live outputs.

[^low26]: G. H. Low et al., *A Denser Planar Surface Code*, [arXiv:2605.30455 (2026)](https://arxiv.org/abs/2605.30455).

```{toctree}
:hidden:
:maxdepth: 1

Controlled Addition <adder>
Phase-Gradient Rotations <phase-gradient>
```
