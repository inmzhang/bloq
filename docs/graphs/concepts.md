# Blocks and Pipes

A **block graph** (`BlockGraph`) represents a logical surface-code computation
as a 3D spacetime layout on integer lattice coordinates $[x, y, z] \in \mathbb{Z}^3$,
where $(x, y)$ index spatial patch cells and $z$ indexes discrete time layers.
**Blocks** define patch lifetimes, state preparations, readouts, movements, or
rotations; **pipes** join compatible adjacent block boundaries temporally
($\pm Z$, continuing a patch across layers) or spatially ($\pm X, \pm Y$,
performing lattice-surgery merges and splits).

A block anchored at $[x, y, z]$ need not occupy a unit spacetime volume:
variable-height cubes span multiple $z$ cells, temporal $Y$ caps complete in
$\approx d/2$ rounds, and translating or rotating blocks span adjacent spatial
cells.

## Block and pipe catalog

Let $d$ denote the odd code distance and $s = 2d + 2$ the physical doubled-grid
pitch of one spatial cell (see [Patch Alignment](../patch-alignment.md)).
Spatial footprint counts physical lattice sites including boundary margins
($s^2 = (2d+2)^2$ per cell), and temporal duration counts syndrome-extraction
rounds (`/` denotes zero physical extent).

```{list-table}
:header-rows: 1
:widths: 19 15 16 16 34
:class: bloq-kind-catalog

* - Primitive
  - Thumbnail
  - Spatial footprint
  - Duration (rounds)
  - Logical role
* - Cube<br>`XZZ`, `ZXZ`, `ZZX`,<br>`ZXX`, `XZX`, `XXZ`
  - ![Cube with X and Z boundary faces](../assets/blocks/regular-cube.svg)
  - $s^2$
  - $d$ (default)
  - Patch memory, transversal $X$/$Z$ initialization or readout, and lattice-surgery junctions.
* - `Port`
  - ![Opaque gray virtual boundary](../assets/blocks/port.svg)
  - /
  - /
  - Open logical input, output, or module boundary (including spatial `Multiplex` Z-ports).
* - `Y`
  - ![Green half-height Y block](../assets/blocks/y.svg)
  - $s^2$
  - $\lfloor d/2 \rfloor + 2$ temporal (default);<br>$d$ spatial
  - Twist-based logical $Y$-basis preparation, readout, or concurrent spatial cap.
* - `X`, `Z`
  - ![Fixed terminal measurement cap](../assets/blocks/measurement.svg)
  - $s^2$
  - $1$
  - Single-round transversal $X$- or $Z$-basis closing measurement.
* - `XY`, `XZ`, `YZ`
  - ![Two-color runtime-selected measurement cap](../assets/blocks/selective.svg)
  - $s^2$
  - $1$ ($X$/$Z$);<br>$\lfloor d/2 \rfloor + 2$ ($Y$, default)
  - Runtime basis selection controlled by a resolved Boolean condition.
* - `T`
  - ![Purple T resource block](../assets/blocks/t.svg)
  - $s^2 + O(1)$
  - Stochastic (RUS)
  - $|T\rangle$ magic-state cultivation and lattice-surgery escape.
* - `walk`
  - ![Walking block connecting displaced patch positions](../assets/blocks/walking.svg)
  - $2s^2$ (slide);<br>$4s^2$ (glide)
  - $2(d+1)$
  - Cardinal (sliding) or diagonal (gliding) patch translation across one $z$ step.
* - `rotate`
  - ![Patch rotation block with mixed boundary faces](../assets/blocks/rotation.svg)
  - $2s^2$ (axial);<br>$4s^2$ (planar)
  - $2d$ (axial);<br>$d$ (planar)
  - $90^\circ$ patch boundary rotation (temporal axial step or single-layer $2\times 2$ planar corner-to-corner).
* - `rotate`<br>`sequential`
  - ![One-sided sloped growth and contraction](../assets/blocks/sequential.svg)
  - $2s^2$
  - $2d+2$
  - In-place rotation using one full neighboring cell across two time layers.
* - `rotate`<br>`balanced`
  - ![Two-sided growth and contraction](../assets/blocks/balanced.svg)
  - $2s^2$
  - $4$ at $d=3$,<br>$d+3$ otherwise
  - In-place rotation using half of each flanking cell in one time layer.
* - `rotate`<br>`extended`
  - ![Two-sided growth with a flat final readout](../assets/blocks/extended.svg)
  - $3s^2$
  - $d+1$
  - In-place rotation using two full flanking cells in one time layer.
* - Pipe (`->`)
  - ![Pipe between two hidden virtual Ports](../assets/blocks/pipe.svg)
  - /
  - /
  - Basis-preserving temporal continuation or spatial lattice-surgery seam.
* - Hadamard pipe (`-H>`)
  - ![Hadamard pipe with hidden endpoints](../assets/blocks/temporal-hadamard.svg)
  - $s^2$ temporal;<br>/ spatial
  - $1$ temporal;<br>/ spatial
  - Single-round temporal Hadamard realignment or spatial basis-exchanging domain wall.
```

Physical schedules, hook-error alignments, and fault-distance bounds for each
primitive are detailed in [Circuit Constructions](../circuit-constructions.md).

(special-variants)=
## Parameterized and specialized variants

### Variable-height cubes

A cube's `height` expression $k d + n$ specifies $\lceil k d \rceil + n \ge 2$
syndrome rounds while reserving $\lceil k \rceil$ integer $z$ cells (offsets
$n$ adjust round counts without changing cell occupancy).

| `height` | Syndrome rounds | Reserved $z$ cells |
| --- | --- | --- |
| `d` (default) | $d$ | $1$ |
| `d/2` | $\lceil d/2 \rceil$ | $1$ |
| `2d` | $2d$ | $2$ |
| `3d/2-1` | $\lceil 3d/2 \rceil - 1$ | $2$ |

All spatially connected cubes in a layer component must resolve to the same
height. Components containing a planar rotation require `height=d`, and
components containing a spatial `Y` cap must resolve to exactly $d$ rounds.

### Port roles and multiplex Z-ports

Every `Port` attaches to exactly one pipe and exposes a logical boundary
according to its `role` and incident pipe axis:

| Role | Axis and attachment | Semantics |
| --- | --- | --- |
| `input` | Temporal (`+Z` under `role=auto`, or explicit) | Injects an incoming logical state |
| `output` | Temporal (`-Z` under `role=auto`, or explicit) | Exports an outgoing logical state |
| Spatial `input` / `output` | `±X` or `±Y` (explicit role required) | Exposes a spatial face of a single-cell cube or an outward corner face of a planar rotation |
| `multiplex` | `±X` or `±Y` (`role=multiplex`) | Z-port convention: Z-splits an incoming logical wire into a spatial surgery branch and a stationary retained output[^gidney25] |

When an explicit temporal `role=input` or `role=output` opposes time order (a
past-facing input or future-facing output), compilation inserts an ideal Bell
preparation or Bell measurement adapter whose signed $XX$/$ZZ$ records enter
readouts and Pauli frames automatically.

A **`Multiplex` Port** implements Gidney's Z-port calling convention[^gidney25]:
it couples an incoming logical qubit to a spatial $Z$ merge while preserving a
correlated stationary output wire ($\overline{Z}_L \overline{Z}_{\mathrm{out}} = +1$,
$\overline{X}_{\mathrm{in}} \mapsto \overline{X}_L \overline{X}_{\mathrm{out}}$).
Named readouts may carry $I$ or $Z$ support on a live `Multiplex` port, whereas
$X$ or $Y$ support on the retained output is rejected.

### Temporal and spatial $Y$-basis blocks

Attaching `Y` along $+Z$ prepares logical $|+Y\rangle$; attaching along $-Z$
measures in the $Y$ basis (using $\lfloor d/2 \rfloor$ transition padding rounds
by default, or $\lceil d/2 \rceil$ when ceiling padding is configured; this
option also governs the $Y$ arm of `XY`/`YZ` selective caps).

Attaching `Y` along $\pm X$ or $\pm Y$ forms a concurrent $d$-round **spatial
$Y$ cap** on its neighboring cube (compatible with straight chains, bends,
T-junctions, crosses, and opposed cap pairs; two perpendicular caps may share a
bend provided their seams do not compete for the same three-body corner check).
Placing `-H>` directly on a spatial $Y$-cap pipe negates the $Y$ eigenvalue
($HYH = -Y$) in software without inserting a physical domain wall. Spatial $Y$
caps must be authored explicitly: automatic port filling (`filled_graphs`) does
not synthesize spatial $Y$ caps, global $X\leftrightarrow Z$ graph basis flips
reject graphs containing spatial $Y$ caps (including inside inactive branch
arms), and module transforms over $Y$-bearing definitions restrict rotations to
$180^\circ$ coordinate half-turns.

### Translating and rotating blocks

- **Walking (`walk BOUNDARY [start] -> [end]`):** Translates a patch by one
  cardinal cell (sliding) or one diagonal cell (gliding) between $z$ and $z+1$
  while preserving boundary orientation (`XZZ`, `ZXZ`, `ZXX`, or `XZX`),
  attaching temporal pipes at its endpoints.
- **Patch rotation (`rotate BASIS [start] -> [end]`):** Rotates patch boundary
  orientations by $90^\circ$ with `BASIS` $\in \{\mathrm{X}, \mathrm{Z}\}$. A
  cardinal displacement to $z+1$ selects the $2d$-round **axial rotation** with
  temporal endpoints; a diagonal displacement in the same $z$ layer selects the
  $d$-round, $2\times 2$-cell **planar rotation**, accepting one independent
  outward spatial pipe at each opposite corner.
- **[Gradual rotation](../circuit-constructions.md#gradual-rotation)** keeps the
  patch at the same $(x,y)$, exchanges its spatial boundary bases and preserves
  both logical Paulis. Choose `rotate X sequential -Y` to grow south,
  `rotate X balanced Y` to share a corridor, or `rotate X extended Y` for the
  fewest rounds. The first letter is the input X-axis boundary basis. Connect
  the lower and upper temporal faces, using `-H>` on one for a logical Hadamard.
  Module turns about Z rotate the growth direction or axis with the footprint.

Two Balanced rotations at `[0,0,0]` and `[0,2,0]` along Y can run together.
The first uses the south half of `[0,1,0]`, the second its north half. Along X,
the compatible pair is west and east. A full reservation, a second use of the
same half, or a perpendicular half conflicts. Only the central cells host
pipes. See the [physical separation proof](../patch-alignment.md#balanced-corridor).

In Python, construct these kinds with `BlockKind.sequential_rotation("X", "-Y")`,
`BlockKind.balanced_rotation("X", "Y")` or `BlockKind.extended_rotation("X", "Y")`.
`Block.reservations` maps absolute coordinates to the occupied part of each
cell. In Rust, pass a `GradualRotation` to `PatchRotationKind::gradual` and
query `BlockKind::reservation` with each offset from `Block::reserved_offsets`.

## Programmatic construction example

Logical semantics emerge from block types together with pipe connectivity. The
five-block graph below implements an open logical $S$ gate: data traverses
`[0, 0, 0] -> [0, 0, 1] -> [0, 0, 2]` through an `XZX` cube coupled spatially to
an ancilla `XZX` cube (`[1, 0, 1]`, initialized in $|+\rangle$ via its closed
$-Z$ face) that terminates in a temporal `Y` measurement (`[1, 0, 2]`):

::::{md-tab-set}
:::{md-tab-item} Python
```{literalinclude} ../../bloq_py/examples/compose_s.py
:language: python
:start-after: "[build-start]"
:end-before: "[build-end]"
```
:::
:::{md-tab-item} Rust
```{literalinclude} ../../bloq/examples/compose_s.rs
:language: rust
:start-after: "[build-start]"
:end-before: "[build-end]"
```
:::
::::

```{bloq-view} compose_s
:source: examples/viewers/compose-s.blog
```

## Scene and viewer export

Block graphs export logical geometry, module colorings, and selected correlation
surfaces to glTF 2.0 (`.gltf`) and single-file HTML viewers (`.html`, embedding
the scene geometry inline while loading its WebGL viewer runtime from a CDN). Geometry exports depict logical spacetime topology rather than
physical schedules. In Rust, enable the [`viz` feature](../guide.md#render-a-graph)
and call `BlockGraphVizExt` methods (`write_to_gltf_file`,
`write_to_gltf_html_viewer`); Python and the CLI expose the same exporters
natively.

[^gidney25]: C. Gidney, [How to factor 2048 bit RSA integers with less than a million noisy qubits](https://arxiv.org/pdf/2505.15917#page=31), Appendix A.2 and Figure 9, arXiv:2505.15917 (2025).
