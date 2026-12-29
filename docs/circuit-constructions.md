# Circuit Constructions

Each block and pipe primitive lowers under fixed-bulk
[patch alignment](patch-alignment.md) to a fault-tolerant physical circuit
defined by its extraction schedule, CNOT hook orientation, and observable
gateway records, alongside certified fault-distance bounds on tested
constructions.

## Pipes

- **Temporal pipe (`±Z`):** Continues a surface-code patch across adjacent
  extraction layers, eliding final data readout on the earlier face and initial
  data reset on the later face while composing boundary stabilizer flows into
  inter-layer detectors.
- **Spatial pipe (`±X`, `±Y`):** Joins adjacent patches via lattice surgery.
  Seam data qubits at coordinate $2d + 1$ are initialized in the first round,
  coupled into extended checks across the merge duration, and measured out at
  the final split round.
- **Hadamard pipe (`-H>`):** Exchanges logical $\overline{X} \leftrightarrow \overline{Z}$
  either in time ([Temporal Hadamard](#temporal-hadamard)) or across a
  concurrent domain wall ([Spatial Hadamard](#spatial-hadamard)).

(regular-cube)=
## Regular cube

A regular cube (`XZZ`, `ZXZ`, `ZXX`, `XZX`) maintains a distance-$d$ rotated
surface-code patch ($d^2$ data qubits, $d^2 - 1$ stabilizer ancillas) for $d$
syndrome rounds by default (`height` generalizes round counts; see
[Blocks and Pipes](graphs/concepts.md#special-variants)).

- **Schedule:** Without spatial junctions or domain walls, each round executes
  ancilla reset, four nearest-neighbor CNOT layers oriented so hook errors lie
  orthogonal to the minimum-weight logical string of the same basis, and ancilla
  readout. Unconnected $-Z$ faces reset data qubits in round 1; unconnected $+Z$
  faces measure data qubits in the final round.
- **Observable gateway:** Horizontal correlation surfaces accumulate first-round
  stabilizer measurements spanning from the patch center to active spatial
  seams. Vertical correlation surfaces accumulate the central split-data
  measurement on each crossed seam together with the final middle-line data
  parity on exposed $+Z$ outputs.

::::{md-tab-set}
:::{md-tab-item} X correlation
```{bloq-view} regular-observables
:source: examples/viewers/regular-observables.blog
:surface: XX
```
:::
:::{md-tab-item} Z correlation
```{bloq-view} regular-observables
:source: examples/viewers/regular-observables.blog
:surface: ZZ
```
:::
::::

Physical gateway sites for a distance-5 cube with `+X` spatial and `-Z` temporal
pipes (circles: final data readouts; diamond: seam split readout; squares:
first-round stabilizer checks):

![Regular cube measurement contributions at distance five](assets/paper/regular-cube-observables-physical.svg)

### Representative detector slices

::::{md-tab-set}
:::{md-tab-item} Isolated cube
```{bloq-view} regular-zxz
:source: _static/constructions/regular-zxz.blog
```

```{detector-slices} regular-zxz
```
:::
:::{md-tab-item} Temporal connections
```{bloq-view} regular-zxz-isolated-through
:source: _static/constructions/regular-zxz-isolated-through.blog
```

```{detector-slices} regular-zxz-isolated-through
```
:::
:::{md-tab-item} Spatial connection
```{bloq-view} regular-zxz-one-arm-closed
:source: _static/constructions/regular-zxz-one-arm-closed.blog
```

```{detector-slices} regular-zxz-one-arm-closed
```
:::
:::{md-tab-item} Spatial and temporal connections
```{bloq-view} regular-zxz-opposite-arms-through
:source: _static/constructions/regular-zxz-opposite-arms-through.blog
```

```{detector-slices} regular-zxz-opposite-arms-through
```
:::
::::

## Spatial junction cube

A spatial cube (`ZZX` with spatial $Z$ boundaries and temporal $X$ faces, or
`XXZ` with spatial $X$ boundaries and temporal $Z$ faces) couples up to four
spatial arms in a multi-patch parity measurement over $d$ rounds.

- **Boundary checks and schedule:** Connected faces extend checks across seams;
  open faces terminate in weight-two checks, with weight-three checks at concave
  corners. Multi-arm junctions (without Hadamard walls) execute **five CNOT
  layers per round**, varying quadrant gate order to suppress short hook-induced
  logical strings across corners; regular cubes in the same connected spatial
  component adopt the shared five-slot clock. Collinear two-arm spatial cubes
  reduce to the four-layer regular schedule.
- **Observable gateway:** Horizontal surfaces take first-round bulk/seam checks
  spanning the joint parity; vertical surfaces trace split-data and final data
  lines between arms (forming L-paths across bends, including the central data
  qubit when required by commutation). An isolated zero-arm spatial cube forms a
  closed **stability experiment** encoding zero logical qubits.

::::{md-tab-set}
:::{md-tab-item} X correlation
```{bloq-view} spatial-cube-all-spatial
:source: examples/viewers/spatial-cube-all-spatial.blog
:surface: IIXX
```
:::
:::{md-tab-item} Z correlation
```{bloq-view} spatial-cube-all-spatial
:source: examples/viewers/spatial-cube-all-spatial.blog
:surface: ZZZZ
```
:::
::::

![Spatial cube patches and logical measurement contributions](assets/paper/spatial-cube-patches-physical.svg)

### Representative detector slices

::::{md-tab-set}
:::{md-tab-item} One arm
```{bloq-view} spatial-zzx-one-arm
:source: _static/constructions/spatial-zzx-one-arm.blog
```

```{detector-slices} spatial-zzx-one-arm
```
:::
:::{md-tab-item} Elbow
```{bloq-view} spatial-xxz-elbow
:source: _static/constructions/spatial-xxz-elbow.blog
```

```{detector-slices} spatial-xxz-elbow
```
:::
:::{md-tab-item} Tee
```{bloq-view} spatial-zzx-tee
:source: _static/constructions/spatial-zzx-tee.blog
```

```{detector-slices} spatial-zzx-tee
```
:::
:::{md-tab-item} Cross
```{bloq-view} spatial-zzx-cross
:source: _static/constructions/spatial-zzx-cross.blog
```

```{detector-slices} spatial-zzx-cross
```
:::
::::

## Port boundaries

A `Port` defines an open logical interface realized in physical compilation by
an ideal noiseless boundary instrument.

(temporal-port)=
### Temporal Port

Under `role=auto`, a `+Z` pipe defines an input port and a `-Z` pipe defines an
output port, realized by a single noiseless multi-qubit `MPP` moment measuring
all patch stabilizers to anchor boundary detectors without altering logical
$\overline{X}$ or $\overline{Z}$.

Explicitly reversed temporal roles (`role=output` with `+Z`, or `role=input`
with `-Z`) synthesize ideal Bell-pair preparation or Bell-basis measurement
against a reserved private simulator qubit (`InstanceProvenance::IdealPortAdapter`).
Both $XX$ and $ZZ$ Bell bits (plus $Y^T = -Y$ on input $Y$) fold into logical
readouts and output frames; all four Bell outcomes are retained unless filtered
by an explicit `discard` action.

### Spatial Port

A spatial `role=input` or `role=output` Port attaches to a single-cell cube
(`height=d` or single-$z$-cell) or to a compatible outward corner face of a
[planar rotation](#planar-rotation); multi-cell tall neighbors are excluded. For
a cube neighbor, compilation substitutes an aligned interface cube at the Port
cell joined by lattice surgery and closes its temporal input or output face with
an ideal stabilizer `MPP` moment.

### Multiplex Z-Port

A spatial `role=multiplex` Port prepares an auxiliary simulator qubit in
$|+\rangle$, measures $\overline{Z}_L Z_{\mathrm{out}}$ with conditional
$X_{\mathrm{out}}$ correction so $\overline{Z}_L Z_{\mathrm{out}} = +1$, and
stabilizes the spatial interface patch. Logical $Z$ is shared non-destructively
with the spatial merge while $\overline{X}_{\mathrm{in}} \mapsto \overline{X}_L X_{\mathrm{out}}$
remains entangled across the continuing computation and the retained output.

(fixed-xz-measurement)=
(transversal-x-or-z-measurement)=
## Transversal $X$ or $Z$ measurement

Fixed `X` and `Z` caps execute a single closing syndrome round whose final
moment measures stabilizer ancillas concurrently with transversal $X$ or $Z$
readout of all data qubits. Executing one full extraction round prior to
collapse separates data readout from any preceding spatial split and checks both
stabilizer bases before discarding complementary-basis checks.

(padding-and-nearby-observables)=
### Readout padding and nearby observables

A single closing round adjacent to a spatial split can reduce effective circuit
fault distance below $d$ on surviving patches, even for observables with empty
support on the measured arm. Consider the four-patch split below:

```blog
BLOG 1.0

module main {
  0: XXZ [0, 0, 0]
  1: ZXZ [-1, 0, 0]
  2: XZZ [0, 1, 0]
  3: ZXZ [1, 0, 0]
  4: X [1, 0, 1]
  0 -> 1
  0 -> 2
  0 -> 3
  3 -> 4
}
```

Although logical observable `L0` ($Z$ surface on blocks `0, 1, 2`) has zero
support on blocks `3` and `4`, at $d = 11$ six data $X$ faults and three ancilla
hook $X$ faults in `0` combined with a single closing $Z$-ancilla measurement
flip on `3 -> 4` produce an undetected weight-10 logical flip (because $X$ data
readout on `4` cannot reconstruct $Z$ stabilizers). Inserting extra memory
rounds on `3 -> 4` restores temporal syndrome redundancy (uniform depolarizing
noise $p = 10^{-3}$, graphlike DEM distance):

| Code distance $d$ | 1 round (unpadded) | 2 rounds | 3 rounds |
| --- | ---: | ---: | ---: |
| 11 | 10 | 11 | 11 |
| 13 | 12 | 13 | 13 |
| 15 | 13 | 14 | 15 |
| 17 | 15 | 16 | 17 |

At $d \ge 11$, Bloq emits a `CompileWarning` whenever the graph contains any
fixed `X`/`Z` or selective measurement cap, including in either arm of a
structural branch. The warning flags a potential distance loss even when the cap
does not terminate a split arm. Insert seam padding via
[memory-round edits](backends/synchronization.md#edit-apis) or verify circuit
fault distance explicitly.

(y-initialization-and-measurement)=
## Temporal $Y$ initialization and measurement

A temporal `Y` block prepares $|+Y\rangle$ (`+Z` pipe) or measures $\overline{Y}$
(`-Z` pipe) in $\lfloor d/2 \rfloor + 2$ rounds by default. Enabling
`CompileConfig::with_y_readout_ceil_padding(true)` increases padding to
$\lceil d/2 \rceil$ rounds only for temporal `Y` readouts (`-Z`) and the
$Y$ arms of selective caps. Initialization (`+Z`) retains $\lfloor d/2 \rfloor$
padding rounds.

Readout deforms opposite corners into a diagonal twist defect, measures the
corner qubit in $Y$, executes the configured padding rounds of degenerate-code
stabilization, and measures opposite triangular data halves in $X$ and $Z$.
Initialization time-reverses the default sequence.

![Twist transition and degenerate patches for Y readout](assets/paper/y-block-patches.png)

For $d \in \{3, 5, 7, 9\}$ under uniform depolarizing noise ($p = 10^{-3}$),
[TropiDist](https://github.com/Fanerst/tropidist) searches on the undecomposed
DEM pair a certified lower bound with a replayed fault witness. Hyperedge faults
flipping more than two detectors reduce the exact distance below the graphlike
distance in two tested cases, to $d_{\mathrm{circ}} = 6$ at $d = 7$ and
$d_{\mathrm{circ}} = 7$ at $d = 9$.

| Patch distance $d$ | 3 | 5 | 7 | 9 |
| --- | ---: | ---: | ---: | ---: |
| Graphlike DEM distance | 3 | 5 | 7 | 9 |
| Certified exact DEM distance | 3 | 5 | 6 | 7 |

### Representative detector slices

::::{md-tab-set}
:::{md-tab-item} Prepare Y · ZXZ
```{bloq-view} y-initialization-zxz
:source: _static/constructions/y-initialization-zxz.blog
```

```{detector-slices} y-initialization-zxz
```
:::
:::{md-tab-item} Prepare Y · XZX
```{bloq-view} y-initialization-xzx
:source: _static/constructions/y-initialization-xzx.blog
```

```{detector-slices} y-initialization-xzx
```
:::
:::{md-tab-item} Measure Y · ZXZ
```{bloq-view} y-measurement-zxz
:source: _static/constructions/y-measurement-zxz.blog
```

```{detector-slices} y-measurement-zxz
```
:::
:::{md-tab-item} Measure Y · XZX
```{bloq-view} y-measurement-xzx
:source: _static/constructions/y-measurement-xzx.blog
```

```{detector-slices} y-measurement-xzx
```
:::
::::

(spatial-y-basis-block)=
## Spatial $Y$-basis cap

Attaching `Y` along $\pm X$ or $\pm Y$ realizes an in-layer spatial $Y$ cap
running $d$ seven-moment rounds (reset, five entangling slots, readout)
concurrently with all cubes in its spatial component (`with_spatial_y_cap_width`
configures extension width $w \in [2, d+1]$, defaulting to $w = d$).

- **Moving-tip sweep and hook schedule:** On a forward cap, round
  $t \in \{0,\dots,d-1\}$ measures one additional seam qubit in $Y$ (first
  joined row $k = d - t$) while mixed checks bridge behind the advancing tip. In
  the east-facing `XZX` frame (row $y$ increasing northward, column $h$ outward
  from host arm columns $h = 0, 1$), extension checks ($h \ge 2$) orient their
  hook axes by region:

| Extension region | $X$ check hook | $Z$ check hook |
| --- | --- | --- |
| $y \ge k$ | Horizontal | Vertical |
| $y < k,\; h + y \le d$ | Vertical | Horizontal |
| $y < k,\; h + y > d$ | Vertical | Vertical |

- **Network topologies:** Straight arms, bends, T-junctions, and crosses share
  the five-slot component clock. Two perpendicular caps may share an isolated
  bend (auto-swapping host $X \leftrightarrow Z$ if the corner check is
  three-body); with additional arms, allowed pairs are east–north / west–south
  on `ZZX` and east–south / west–north on `XXZ`. Opposed caps on a single host
  time-reverse the negative-axis cap (preparing one seam $Y$ qubit per round)
  with local rim adjustments at $d = 3, 5$.
- **Endpoint Hadamards and incompatibilities:** An `-H>` pipe incident on a
  spatial `Y` cap uses the plain circuit and negates the cap parity ($HYH = -Y$);
  on static two-leg chains, intervening Hadamards commute to the cap via cube
  basis swaps. Spatial Hadamard walls remaining in the component or planar
  rotations (including in sibling branch arms) are incompatible with spatial $Y$
  caps.
- **Fault distance.** The open-$S$ layout uses one `XZX` host with a spatial
  `Y` cap on `+X` and two temporal `Port`s. The opposed-$Y$ memory uses one
  `XZX` host with caps on $\pm X$ and no temporal pipes. At $p = 10^{-3}$,
  both full-width layouts ($w = d$) achieve exact DEM circuit distance $d$ for
  all odd $d \in [3, 13]$. For $w < d$ at $d \in \{3, 5, 7\}$, the distance
  is $\min(d, w)$. Closing the single-cap $S$-gate host with a terminal
  temporal `Y` readout at $d = 7$ gives $d_{\mathrm{circ}} = 6$ with default
  $\lfloor d/2 \rfloor$ readout padding and $d_{\mathrm{circ}} = 7$ with
  `with_y_readout_ceil_padding(true)`.

## Selective measurement

Selective caps (`XY`, `XZ`, `YZ`) bind two templates—transversal 1-round readout
for $X$/$Z$ and twist readout for $Y$—under mutually exclusive runtime guards
controlled by the resolved selector (`true` selects the first basis letter,
`false` the second).

(t-block)=
## Magic-state `T` block

A `T` block prepares $|T\rangle = (|0\rangle + e^{i\pi/4}|1\rangle)/\sqrt{2}$ on
its $+Z$ face inside a `RepeatUntilSuccess` region:

1. **Color-code cultivation:** Injects a physical $T$ seed into a distance-3
   color code and postselects transversal $H_{XY} = (X + Y)/\sqrt{2}$ checks.
2. **Lattice-surgery escape and growth:** Escapes accepted states into a
   distance-5 rotated surface-code patch (or distance-3 when $d = 3$), grows to
   target distance $d$, and stabilizes the patch while transporting logical
   $X$/$Z$ frame signs from color-code, merge, and growth readouts.

Any physical postselection (`restart`) failure or nonzero decoder `Flip` on the
region's logical observables repeats cultivation without exporting records. The
detector-slice diagrams below render the Clifford $S$-companion of a single
attempt at $d = 11$:

::::{md-tab-set}
:::{md-tab-item} X/Z spatial faces
```{bloq-view} t-cultivation-and-escape
:source: _static/constructions/t-cultivation-and-escape.blog
```

```{detector-slices} t-cultivation-and-escape
```
:::
:::{md-tab-item} Z/X spatial faces
```{bloq-view} t-cultivation-and-escape-swapped
:source: _static/constructions/t-cultivation-and-escape-swapped.blog
```

```{detector-slices} t-cultivation-and-escape-swapped
```
:::
::::

(patch-rotation)=
## Patch rotation

`rotate BASIS` ($B \in \{X, Z\}$) rotates patch boundary orientations by
$90^\circ$ while preserving logical $\overline{X}$ and $\overline{Z}$.

### Axial rotation ($2d$ rounds)

Connects temporal pipes across a unit cardinal step from $z$ to $z+1$. Over
$2d$ rounds, the patch expands across two cells ($d - 2$ stabilization rounds),
rotates check boundaries across a diagonal hook transition ($d - 2$ rounds), and
shrinks to the displaced cell.

![Patch growth, transfer, rotation, and shrink](assets/paper/patch-rotation-physical.svg)

(planar-rotation)=
### Planar rotation ($d$ rounds)

Occupies a $2 \times 2$ cell footprint in a single $z$ layer for $d$ rounds,
attaching one independent outward spatial pipe at each of two diagonally
opposite corners:

```{literalinclude} _static/constructions/planar-rotation.blog
:language: blog
```

::::{md-tab-set}
:::{md-tab-item} X correlation
```{bloq-view} planar-rotation
:source: _static/constructions/planar-rotation.blog
:surface: XX
```
:::
:::{md-tab-item} Z correlation
```{bloq-view} planar-rotation
:source: _static/constructions/planar-rotation.blog
:surface: ZZ
```
:::
::::

- **Four-layer optimal schedule:** Isolated planar rotations and regular
  neighbors attain the four-CNOT-layer minimum (for west-to-north: horizontal
  hooks visit SW, SE, NW, NE; vertical hooks visit SW, NW, SE, NE, reflected
  for other displacements).
- **Multi-block component clocks:**

| Connected spatial component | Entangling slots / round | Schedule family |
| --- | ---: | --- |
| Regular neighbors + co-directed planar rotations | 4 | Reflected horizontal/vertical hooks |
| Spatial junction cube + co-directed planar rotations | 5 | Five-slot quadrant junction clock |
| Spatial Hadamard wall + co-directed planar rotations | 5 | Directed corner-to-corner diagonal sweep |
| Opposing planar rotations (ordinary pipes only) | 6 | Shared [diagonal-hook schedule](https://arxiv.org/abs/2602.09099) |

### Representative detector slices

::::{md-tab-set}
:::{md-tab-item} Planar · spatial Ports
```{bloq-view} planar-rotation
:source: _static/constructions/planar-rotation.blog
```

```{detector-slices} planar-rotation
```
:::
:::{md-tab-item} Planar · temporal Ports
```{bloq-view} planar-rotation-temporal-ports
:source: _static/constructions/planar-rotation-temporal-ports.blog
```

```{detector-slices} planar-rotation-temporal-ports
```
:::
:::{md-tab-item} Axial · rotate X east
```{bloq-view} rotation-x-east
:source: _static/constructions/rotation-x-east.blog
```

```{detector-slices} rotation-x-east
```
:::
:::{md-tab-item} Axial · rotate X north
```{bloq-view} rotation-x-north
:source: _static/constructions/rotation-x-north.blog
```

```{detector-slices} rotation-x-north
```
:::
:::{md-tab-item} Axial · rotate Z west
```{bloq-view} rotation-z-west
:source: _static/constructions/rotation-z-west.blog
```

```{detector-slices} rotation-z-west
```
:::
:::{md-tab-item} Axial · rotate Z south
```{bloq-view} rotation-z-south
:source: _static/constructions/rotation-z-south.blog
```

```{detector-slices} rotation-z-south
```
:::
::::

(gradual-rotation)=
### In-place gradual rotations

The three [gradual rotations of Orozco-Ruiz and Crawford](https://arxiv.org/abs/2612.18734)
grow a patch, exchange its spatial boundaries and return to its original
data square. Each takes a temporal input below the anchor and emits a
temporal output above its last cell. The BLOG basis is the input boundary
on the X axis. A plain rotation transports $\overline X$ and $\overline Z$
unchanged. For a logical Hadamard, put `-H>` on either temporal pipe.

For odd $d\ge3$, write $n=(d-1)/2$. Rows are counted along the growth axis.
The table gives rotation rounds alone, excluding any [temporal Hadamard](#temporal-hadamard).

| Construction | Example BLOG kind | Extra rows per growing side | Rounds | Reserved cells |
| --- | --- | --- | --- | --- |
| Sequential $R_{n,0}$ | `rotate X sequential -Y` | $d-1$ on one side | $2d+2$ | Anchor and its southern neighbor at $z$ and $z+1$ |
| Balanced $R_{\lceil n/2\rceil,\lceil n/2\rceil}$ | `rotate X balanced Y` | $2\lceil n/2\rceil$ on both sides | $4$ at $d=3$, then $d+3$ | Anchor and the near half of each flanking cell at $z$ |
| Extended $R_{n,n}$ | `rotate X extended Y` | $d-1$ on both sides | $d+1$ | Three full cells at $z$ |

Sequential moves the two logical corners in turn. Its timeline splits after
$d+1$ rounds. Balanced moves both corners together. For odd $n>1$ the
corners pass each other by two rows, and both wings shorten by two rows
at the exchange. Extended measures both wings transversally at the exchange.
At $d=3$ Balanced uses that same circuit. Its [half-cell reservations](patch-alignment.md#balanced-corridor)
still allow two Balanced patches to occupy opposite sides of one corridor.

**Syndrome schedule.** Each intermediate rectangle lasts two rounds. A round
resets ancillas, applies six nearest-neighbor CNOT layers, then measures
ancillas. A horizontal and a diagonal segment connect the moving corners.
The hook order changes across this dividing path and at checks touching it.
Reflecting the construction into the requested direction keeps every check
on the global checkerboard. New data enter in the original growth-edge basis
and departing data are measured in its dual. The compiler matches collapsed
checks at every transition. Moment alignment fits concurrent four-layer
memory rounds into the six-layer schedule.

**Logical operators.** Both diagonals of the original square remain valid
representatives throughout the deformation. Products of checks in the two
triangles between each diagonal and its central line convert the input and
output representatives. The observable includes the corresponding ancilla
records and any measured wing data in the final checks.

**Distance checks.** For the examples below, with and without an outgoing
Hadamard on each patch, pinned [TropiDist](https://github.com/Fanerst/tropidist/tree/b03ec2d4077f287f89f97b5c2c16ce5ce17c2c58)
certifies exact distance $d$ at $d=3,5,7,9$ under uniform depolarizing
noise ($p=10^{-3}$). The search uses the undecomposed detector error model.
At $d=9$ it checks that each fault's two CSS projections are zero or actual
unit-cost faults before restricting the search to single-sector mechanisms.
The tests replay a minimum witness in the original circuit in every case.

::::{md-tab-set}
:::{md-tab-item} Sequential
```{bloq-view} gradual-sequential
:source: _static/constructions/gradual-sequential.blog
:surface: XX
```

```{detector-slices} gradual-sequential
```
:::
:::{md-tab-item} Balanced
```{bloq-view} gradual-balanced
:source: _static/constructions/gradual-balanced.blog
:surface: ZZ
```

```{detector-slices} gradual-balanced
```
:::
:::{md-tab-item} Extended
```{bloq-view} gradual-extended
:source: _static/constructions/gradual-extended.blog
:surface: XX
```

```{detector-slices} gradual-extended
```
:::
:::{md-tab-item} Shared corridor
```{literalinclude} _static/constructions/gradual-balanced-pair.blog
:language: blog
```

```{bloq-view} gradual-balanced-pair
:source: _static/constructions/gradual-balanced-pair.blog
```

```{detector-slices} gradual-balanced-pair
```
:::
::::

## Walking

A `walk` block translates a patch across one $z$ step in $2(d+1)$ four-CNOT-layer
elementary rounds while preserving boundary orientation: **gliding** repeats one
diagonal sub-step, whereas **sliding** alternates two orthogonal diagonal
sub-steps to advance along a cardinal axis. Each sub-step resets leading-edge
data and measures trailing-edge data, accumulating logical parities along the
moving midline.

::::{md-tab-set}
:::{md-tab-item} ZXZ slide
```{bloq-view} walking-zxz-slide-east
:source: _static/constructions/walking-zxz-slide-east.blog
```

```{detector-slices} walking-zxz-slide-east
```
:::
:::{md-tab-item} ZXZ glide
```{bloq-view} walking-zxz-glide-northeast
:source: _static/constructions/walking-zxz-glide-northeast.blog
```

```{detector-slices} walking-zxz-glide-northeast
```
:::
:::{md-tab-item} XZX slide
```{bloq-view} walking-xzx-slide-west
:source: _static/constructions/walking-xzx-slide-west.blog
```

```{detector-slices} walking-xzx-slide-west
```
:::
:::{md-tab-item} XZX glide
```{bloq-view} walking-xzx-glide-northwest
:source: _static/constructions/walking-xzx-glide-northwest.blog
```

```{detector-slices} walking-xzx-glide-northwest
```
:::
::::

(temporal-hadamard)=
## Temporal Hadamard

A temporal `-H>` pipe exchanges $\overline{X} \leftrightarrow \overline{Z}$
($\overline{Y} \mapsto -\overline{Y}$) in place over a single realignment round
followed by transversal $H$ on all data qubits, restoring the fixed-bulk
checkerboard while folding at most one boundary ancilla record into each logical
axis.

::::{md-tab-set}
:::{md-tab-item} ZXZ → XZX
```{bloq-view} temporal-hadamard-zxz
:source: _static/constructions/temporal-hadamard-zxz.blog
```

```{detector-slices} temporal-hadamard-zxz
```
:::
:::{md-tab-item} XZX → ZXZ
```{bloq-view} temporal-hadamard-xzx
:source: _static/constructions/temporal-hadamard-xzx.blog
```

```{detector-slices} temporal-hadamard-xzx
```
:::
::::

(spatial-hadamard)=
## Spatial Hadamard domain wall

A spatial `-H>` pipe couples neighboring patches across an $X \leftrightarrow Z$
domain wall using **seven moments per syndrome round** (reset, five CX/CZ
entangling slots, readout) shared across its spatial component, supporting
concurrent X- and Y-axis walls and shared corners.

### Domain-wall check mechanisms

Neighbors cede seam-facing plaquettes to $d$ mixed-basis wall checks (retaining
all interior seam rows plus the unique endpoint where negative-side checkerboard
basis $P$ matches transverse boundary basis $B$). Each wall check employs two
arm ancillas coupled through a link ancilla:

1. **Parity meter** (checks with $P \ne B$, shortened ends, and three-arm shared
   `XXZ` corners): Arms initialize in $|+\rangle$, entangle with data, drive CX
   into a $|0\rangle$ link ancilla, and measure in $X$ (whose XOR yields the
   stabilizer syndrome). An odd $Z$-basis link outcome signals a deterministic
   Pauli byproduct, which the compiler propagates through subsequent component
   gates—folding measurement flips into detector/observable parities and
   emitting zero-tick `CPAULI` corrections on live data qubits.
2. **Flagged cat check** (full two-arm interior checks with $P = B$, where an
   ancilla hook would otherwise align with a logical string): Link `L` ($|+\rangle$)
   drives staggered CX gates into $|0\rangle$ arms `A` and `B` across the five
   entangling slots (`L->A` in 1,4; `L->B` in 2,5; `A` data gates in 2,3; `B`
   data gates in 3,4). `L`'s $X$ readout supplies the syndrome while `A` and `B`
   $Z$ readouts act as standalone flag detectors and enter adjacent
   opposite-basis syndrome comparisons.

### Slot assignment, split walls, and topological obstructions

- **Slot schedules:** Straight walls and shared-corner `XXZ` elbows complete
  parity-meter data visits in slots 1–2 (and slot 4 at short ends/corners) while
  staggering flagged checks across slots 2–4; remaining topologies attempt the
  table-driven slot rule (flagged: `(2,3)`/`(3,4)`; interior parity:
  `(1,4)`/`(3,5)` with shortened-end shifts to `4,5`), falling back to a
  transverse T-junction schedule or a 5-slot diagonal sweep verified for slot
  exclusivity, hook preservation, and even opposite-basis contact inversions.
- **Split-wall seam closure:** When an unguarded spatial-Hadamard component
  exits into distinct live outgoing temporal seams (such as independent adaptive
  waits), compilation appends one joint post-split extraction round
  (`MemoryPadding`) so split patch syndromes close cleanly before independent
  waits diverge.
- **Typed topological refusals:** Co-component planar rotations with conflicting
  signed displacements fail with `SpatialHadamardRotationConflict` (or
  `SpatialHadamardRotationBlocked` if a flagged turn blocks the required
  diagonal); single-layer spatial `-H>` cycles fail with `SpatialHadamardRing`;
  and mutually blocked diagonals (such as a three-wall U-turn) fail with
  `SpatialHadamardCornerConflict`. Internal two-leg turns or rings can be
  eliminated at the source level by dualizing internal cube bases and toggling
  all incident pipe Hadamards while keeping external `Port` frames fixed.

(distance-boundary)=
### Certified fault distance and slices

For all four straight spatial-Hadamard orientations and both `ZZX`/`XXZ` elbows
below, pinned [TropiDist](https://github.com/Fanerst/tropidist/tree/b03ec2d4077f287f89f97b5c2c16ce5ce17c2c58)
exact searches on the full undecomposed DEM confirm circuit fault distance $d$
at $d \in \{3, 5, 7\}$ under uniform depolarizing noise ($p = 10^{-3}$), with
verified $d$-fault Stim witnesses:

::::{md-tab-set}
:::{md-tab-item} +X · ZXZ → XZX
```{bloq-view} spatial-hadamard-x-zxz
:source: _static/constructions/spatial-hadamard-x-zxz.blog
```

```{detector-slices} spatial-hadamard-x-zxz
```
:::
:::{md-tab-item} +Y · ZXZ → XZX
```{bloq-view} spatial-hadamard-y-zxz
:source: _static/constructions/spatial-hadamard-y-zxz.blog
```

```{detector-slices} spatial-hadamard-y-zxz
```
:::
:::{md-tab-item} +X · XZX → ZXZ
```{bloq-view} spatial-hadamard-x-xzx
:source: _static/constructions/spatial-hadamard-x-xzx.blog
```

```{detector-slices} spatial-hadamard-x-xzx
```
:::
:::{md-tab-item} +Y · XZX → ZXZ
```{bloq-view} spatial-hadamard-y-xzx
:source: _static/constructions/spatial-hadamard-y-xzx.blog
```

```{detector-slices} spatial-hadamard-y-xzx
```
:::
:::{md-tab-item} X/Y elbow · ZZX hub
```{bloq-view} spatial-hadamard-elbow-zzx
:source: _static/constructions/spatial-hadamard-elbow-zzx.blog
```

```{detector-slices} spatial-hadamard-elbow-zzx
```
:::
:::{md-tab-item} X/Y elbow · XXZ hub
```{bloq-view} spatial-hadamard-elbow-xxz
:source: _static/constructions/spatial-hadamard-elbow-xxz.blog
```

```{detector-slices} spatial-hadamard-elbow-xxz
```
:::
::::

## Memory padding

Memory-padding templates repeat the four-layer syndrome-extraction cycle of an
aligned [regular cube](#regular-cube), preserving logical operators while
extending boundary detector chains across synchronization or decoder-latency
holds (see [Synchronization](backends/synchronization.md)).
