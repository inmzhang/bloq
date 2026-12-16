# Circuit Constructions

In this chapter, we introduce the physical circuit realization details of the
blocks and pipes that make compiled programs fault tolerant.

## Pipe

A temporal pipe continues a patch between syndrome rounds, replacing the
preparation and readout at the joined faces. A spatial pipe joins neighboring
patches by lattice surgery: checks extend across the seam, whose data qubits
are prepared at the merge and measured at the split.
First-round stabilizer and split-data outcomes contribute to logical parities
through the connected cubes; temporal connections carry the logical operators
forward.

Hadamard pipes exchange logical X and Z. Their constructions are described in
[Temporal Hadamard](#temporal-hadamard) and [Spatial Hadamard](#spatial-hadamard).

## Regular Cube

A regular cube holds a rotated surface code patch for $d$ syndrome rounds by
default. An isolated patch has $d^2$ data qubits and $d^2-1$ stabilizer ancillas.
[Patch alignment](patch-alignment.md) fixes the checkerboard; boundary faces
select the weight-two checks, while the bulk uses weight-four checks.

An isolated round resets ancillas, applies four CNOT layers, and measures them.
The first round also prepares exposed input data; the last reads exposed output
data. A temporal pipe replaces that preparation or readout with continued QEC.
A spatial pipe merges neighboring patches: seam data is prepared in the first
round and measured at the split in the last.

Horizontal correlation surfaces select first-round stabilizer outcomes between
the patch center and its spatial pipes, giving a joint merge parity. Vertical
surfaces select the central split-data measurement at each seam and, at an
exposed output, the final middle-line data parity.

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

The cube below has a `+X` spatial pipe and a `−Z` temporal pipe. Circles mark
final data measurements, the diamond marks the seam split measurement, and
squares mark first-round stabilizer measurements.

![Regular cube measurement contributions at distance five](assets/paper/regular-cube-observables-physical.svg)

### Examples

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

## Spatial Cube

A spatial cube joins up to four patches for a joint logical measurement.
`ZZX` has Z boundaries in space and prepares and measures data in X; `XXZ`
exchanges these bases. The patch runs $d$ syndrome rounds by default.

Each spatial pipe extends checks across its seam. A missing pipe closes that
edge with weight-two checks; corners can have weight-three checks. The compiler
builds these checks from the full set of connections.

Without a Hadamard wall, syndrome rounds use five CNOT layers. Their order
varies between quadrants to keep ancilla faults from creating short logical
errors. Regular cubes in the same component use this schedule too. A straight
two-arm junction reduces to a regular cube with four CNOT layers.

Horizontal correlation surfaces select first-round stabilizers whose product
gives the joint operator on the connected patches. Vertical surfaces select
split-data and final data measurements along the paths between arms. A turn
makes an L-shaped path; the central measurement is included when needed for
commutation.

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

Panels (a)–(e) show patches with zero through four arms. Panel (f) marks the
physical records selected by the correlation surfaces. The isolated patch
checks a stabilizer parity without storing a logical qubit.

![Spatial cube patches and logical measurement contributions](assets/paper/spatial-cube-patches-physical.svg)

### Examples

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

## Port

A Port exposes a logical input or output through an ideal simulator boundary.
Each Port has one pipe; it does not prepare the resource named by its interface.

### Temporal Port

A `role=auto` Port supplies an input through a `+Z` pipe and receives an output
through a `−Z` pipe. Explicit input/output roles may reverse this convention.
For ordinary orientations, the compiler measures patch stabilizers in one
ideal MPP moment. This establishes or closes the syndrome boundary while
preserving the encoded state.
The stabilizer outcomes form boundary detectors; logical X and Z pass through
without additional measurement terms.

Reversed temporal roles use ideal simulation boundaries: a future-connected
output prepares a Bell pair between the patch and a private output qubit;
a past-connected input measures the patch and a private input qubit in the
Bell basis. Both XX/ZZ outcome signs enter correlation readouts and Pauli
frames, including the Y transpose sign. All outcomes are retained; intentional
postselection requires an explicit discard. The private output remains live
when later operations reuse the patch.

### Spatial Port

The compiler places a compatible regular cube at the Port's position,
inheriting its neighbor's height and joining it through lattice surgery.
An ideal temporal boundary supplies the input before this cube for
`role=input`, or exports the output after it for `role=output`.
The virtual boundary occupies no graph cell. Both roles require a single-cell
cube neighbor.
The substituted cube supplies the stabilizer and split-data contributions to
logical parities, while the ideal temporal boundary passes the operators through.

### Multiplex

A spatial `role=multiplex` Port supplies an input and retains a correlated
single-qubit output. The compiler prepares the extra qubit in $|+\rangle$,
measures $Z_L Z_{out}$, and applies $X_{out}$ when the outcome is negative.
It then measures the patch stabilizers as for a spatial input.

The corrected split has $Z_L Z_{out}=+1$. The incoming X operator becomes
$X_L X_{out}$, so its information remains shared between the continuing patch
and the retained output. Both interfaces keep the authored Port coordinate.

(fixed-xz-measurement)=
## Transversal X or Z Measurement

This block runs one closing syndrome round. Its final moment measures ancillas
in their stabilizer bases alongside all data qubits in X or Z. The round
separates readout from a preceding spatial split and checks both stabilizer
bases before collapse. Static compilation includes it even when execution also
waits for a decoder result.

Data readout closes same-basis checks and discards complementary checks. The
logical result combines the middle-line data parity with the records selected
by its correlation surface.

The block receives one past temporal pipe. A separate [measurement action](graphs/actions.md)
names the corrected logical result for later control.

### Padding and nearby observables

Additional syndrome rounds can be needed to preserve observables on other
arms of a spatial split, even when their surfaces do not touch the readout block:

```text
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

The only logical observable, `L0`, is a Z surface on blocks 0, 1, and 2 and pipes
`0 -> 1` and `0 -> 2`, with no support on blocks 3 or 4. At $d=11$, six data
faults and three ancilla hook faults (all X) in block 0, plus one flipped closing
Z-syndrome outcome on the right patch, flip `L0` without triggering a detector.
No data-readout fault is needed: X readout cannot reconstruct Z checks.
Extra syndrome rounds add temporal redundancy, so hiding this chain requires
more faults.

Physical Stim circuits with uniform depolarizing noise at $p=0.001$ give these
graphlike distances. Totals include the closing round; extra rounds are inserted
on pipe `3 -> 4`. Exchanging X and Z gives the same results.

| Requested distance | 1 round | 2 rounds | 3 rounds |
| --- | --- | --- | --- |
| 11 | 10 | 11 | 11 |
| 13 | 12 | 13 | 13 |
| 15 | 13 | 14 | 15 |
| 17 | 15 | 16 | 17 |

Test complete physical circuits at the intended distances; logical or ZX
equivalence alone does not establish fault distance. This example gives no
universal padding rule. Use [memory-round edits](backends/synchronization.md#edit-apis)
on the incoming readout seam; decoder-wait rounds before selective measurements
can also supply the padding.

## Y Initialization and Measurement

A temporal `Y` block prepares logical +Y through a `+Z` pipe or measures logical Y
through a `−Z` pipe.

Readout joins opposite corner twists along a diagonal, deforming the patch
into a degenerate code and measuring the corner in Y. After
$\lfloor d/2\rfloor$ padding rounds, data on one side is measured in X and data
on the other in Z. The logical Y parity combines the corner result with
transition-round ancilla outcomes from two opposite quadrants; the final data
readout closes the remaining stabilizer checks. Initialization reverses this
construction.

![Twist transition and degenerate patches for Y readout](assets/paper/y-block-patches.png)

For all four examples below, [TropiDist](https://github.com/Fanerst/tropidist)
certifies the following distances under uniform depolarizing noise at $p = 0.001$.

| Patch distance | 3 | 5 | 7 | 9 |
| --- | --- | --- | --- | --- |
| Graphlike distance | 3 | 5 | 7 | 9 |
| Exact circuit distance | 3 | 5 | 6 | 7 |

The full detector error model includes faults that trigger more than two
detectors. At $d = 9$, replaying seven faults in Stim flips the logical Y
parity without triggering a detector.

### Examples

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

## Spatial Y-Basis Block

A `Y` block on a spatial pipe caps a cube in the same time layer.
For example, attaching a cap to the `+X` face of an `XZX` cube between two
temporal Ports and applying Z feedback at the output gives an open S gate.
The cap and every cube in its spatial component run exactly $d$ rounds.
Each round has **seven moments** consisting of a reset, five two-qubit
slots and a readout.

The forward cap owns the extension and both check columns beside the
seam. Each round measures one more seam qubit in Y. Behind the moving
tip, mixed checks join the two sides while the outer boundary stays fixed.
For an open S gate the compiler derives the signed logical parity from
the opening checks, the $d$ Y measurements and the closing boundary.

**Gate order.** In the east-facing frame of an `XZX` host, number check
rows $y$ upward from the bottom and columns $h$ from the host arm of the
wall. The two arm columns are $h=0,1$. In round $t=0,\ldots,d-1$, the
first joined row is $k=d-t$. In the extension ($h\ge 2$) the last pair of
visits on each full check sets its hook direction.

| Region | X hook | Z hook |
| --- | --- | --- |
| $y\ge k$ | Horizontal | Vertical |
| $y<k$, $h+y\le d$ | Vertical | Horizontal |
| $y<k$, $h+y>d$ | Vertical | Vertical |

Each sweep crosses diagonally between its two pairs. A check with four
visits has one idle slot, so visit $r$ can only use slot $r$ or $r+1$.
Bloq reserves the boundary and wall gates first, orders simultaneous
requests at each data site, then slides visits into free slots without
changing their order. On the host, full X and Z checks ordinarily use
slots 1,4,3,5 and 1,2,3,5 respectively in NW, NE, SW, SE order.

**Chains and junctions.** Both spatial axes support caps. The pitch
$d+1$ keeps the checkerboard aligned. Straight arms, bends, T-junctions
and crosses all use the same five-slot schedule. The bulk keeps its
quadrant hook directions. Only the three check columns nearest a cap
can change order as the tip moves. A perpendicular arm adds a third
contact to the corner check where the two seams meet. In the `ZZX`
frame the east and south caps run forward, and the west and north
caps run backward. The dual frame reflects north and south.

**Perpendicular caps.** Two caps on a bend with no other arms can
use either orientation. If the corner would carry a three-body check,
the compiler swaps the cube's X and Z bases. The two Y signs cancel.
With additional arms the corner must already be free. On a `ZZX` host
the allowed pairs are east–north and west–south. On an `XXZ` host
they are east–south and west–north.

**Opposed caps on one host.** On an isolated host the positive-axis
cap measures one seam qubit in Y per round. The negative-axis cap runs
the same circuit backward after a spatial half-turn, preparing one seam
qubit in Y per round. The compiler swaps resets and readouts and
reverses the gate layers, preserving CNOT control and target roles.
Tracing each detector back to the resets
gives its new readout parity, including the effect of classical feedback.
Transposing the Y endpoint contributes one sign flip to the joint
observable. The two sweeps meet on the ordinary host clock, with local
adjustments where their rims overlap at $d=3,5$.

One or both temporal faces of the host can connect to pipes. The
reversed sweep exchanges the incoming and outgoing boundary checks.
When neither temporal face is connected, the straight opposed memory
closes both logical strings on the final readout.

**Hadamard at the endpoint.** An `-H>` pipe directly incident on the
`Y` block uses the same physical circuit as a plain pipe. Since $HYH=-Y$,
the compiler flips the sign of the cap parity in readouts and output
frames. On a wire of two-legged spatial cubes the compiler can move
the Hadamard to the cap by swapping the intervening cube bases.
For example, `Y -- XZX --H-- ZXZ` along X uses the same physical circuit
as `Y -- ZXZ -- ZXZ`, with a reversed Y parity.

The two-leg simplifications apply to static graphs without classical
actions. A wall beyond a junction, temporal attachment or Port stays
in place. A [spatial Hadamard wall](#spatial-hadamard) that remains in
the component or a planar rotation still prevents a spatial cap.
Guarded alternatives share a clock, so a rotation in one arm rules out
a cap in another arm of that component.

Rust's `CompileConfig::with_spatial_y_cap_width` sets the extension width
$w$ from $2$ to $d+1$ data columns, with $w=d$ by default.
`with_y_readout_ceil_padding(true)` gives temporal Y readout
$\lceil d/2\rceil$ padding rounds, including on the Y arm of a selective
measurement. The default is $\lfloor d/2\rfloor$. A spatial cap leaves
temporal Y preparation and readout durations unchanged.

At $p=0.001$ under uniform depolarizing noise, two full-width layouts
have raw circuit distance $d$ at every odd $d$ from 3 through 13. Both
use a single `XZX` host. Open S has a `+X` cap and two temporal Ports.
The opposed Y memory has a cap on each end and no temporal pipes.
For these layouts, varying the width at $d=3,5,7$ gave $\min(d,w)$.
The raw distance counts a fault once even when it flips several detectors.
These bounds apply to the tested circuits.

Closing the temporal boundaries of a single-cap host changes the distance
problem. For example, at $d=7$ closed S reaches 6 with default readout
padding and 7 with ceiling padding. Other networks require their own checks.

## Selective Measurement

A selective measurement chooses between two Pauli bases using an earlier
corrected logical result.

| Kind | True condition | False condition |
| --- | --- | --- |
| `XY` | X | Y |
| `XZ` | X | Z |
| `YZ` | Y | Z |

The X and Z choices use direct [transversal readout](#transversal-x-or-z-measurement).
The Y choice uses the
[twist construction](#y-initialization-and-measurement). Each choice retains
its own circuit and logical readout.
For X or Z, middle-line data outcomes supply the local logical parity. The Y
choice uses the corner and transition-ancilla parity described above.

## T Block

A `T` block prepares a logical magic state on its future temporal face:

$$
|T\rangle=(|0\rangle+e^{i\pi/4}|1\rangle)/\sqrt2.
$$

A physical T seed enters a distance-three color code. Cultivation checks it
with Hadamard tests of $H_{XY}=(X+Y)/\sqrt2$ and rejects failed attempts.
Accepted states escape by lattice surgery into a rotated surface code patch,
then grow to the requested distance. Escape uses distance five, or distance
three when the requested distance is three. The examples show growth from
distance five to distance eleven, followed by stabilization.
Selected merge, color-code data readout, and growth-stabilizer outcomes transport
logical X and Z to the escaped patch and determine its Pauli-frame corrections.

Failed attempts restart without exporting resource records. After success,
the patch completes the configured decoder-latency memory rounds before use.
The cultivation footprint extends beyond one ordinary block cell.

The examples use the Clifford companion of one attempt to display detector
propagation. Actual preparation contains a non-Clifford T gate; the three
escape-merge rounds have distinct circuits. The adjoining cube fixes the pipe's
spatial face bases; its later memory rounds are outside the displayed attempt. See
[T State Cultivation](tutorials/t-cultivation.md) for the experiment and
[Logical T Gate](tutorials/t-gate.md) for use on a data qubit.

### Examples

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

## Patch Rotation

A patch-rotation block turns the patch boundary orientation by 90 degrees.
Logical X and Z retain their bases. The endpoints select one of two circuits.

### Axial rotation

The output is one spatial cell away and one layer above the input.
Temporal pipes attach at both ends. Over $2d$ syndrome rounds, the circuit
grows the patch, transfers data to the rotated region, then shrinks to the
output patch. The grown and rotated supports each have $d-2$ intervening
syndrome rounds. The CNOT order changes across the diagonal to control hook
errors. Selected stabilizer outcomes from growth and rotated-patch
initialization, together with split-row data readout during shrink, determine
the signs of the transported logical X and Z.

![Patch growth, transfer, rotation, and shrink](assets/paper/patch-rotation-physical.svg)

### Planar rotation

A planar rotation occupies a $2 \times 2$ square of patch cells in one graph
layer for $d$ syndrome rounds. Attach one spatial pipe to each of the two
diagonally opposite corners. In the example below, the first corner accepts
a west or south pipe and the opposite corner accepts an east or north pipe.
The two choices are independent.

```{literalinclude} _static/constructions/planar-rotation.blog
:language: blog
```

For this west-to-north rotation, prepare the southern $d+1$ data rows in Z
and the northern $d$ rows in X. After $d$ rounds, read the western $d+1$
columns in Z and the eastern $d$ columns in X. The first corner owns the
middle data line on both faces. Changing `rotate Z` to `rotate X` exchanges
the endpoint colors and the axes of the two cuts.

In each correlation surface, the horizontal sheet marks the quadrant of
first-round checks whose product deforms the logical string. The lower and
upper edges trace the preparation and readout paths. The sheet's height is
schematic. At readout, X runs straight south from the north pipe. Z enters
from the west, turns north at the center of the southwest patch, and reaches
the far wall. The check outcomes and final data parities fix the two signs.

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

#### Four CNOT layers

A weight-four check ancilla must interact with four data qubits, one per
layer. The rotation and its regular neighbors attain that four-layer minimum.
Reset and readout add one moment each. In the west-to-north example, the
data corners around an ancilla are visited in these orders.

| Hook axis | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
| --- | --- | --- | --- | --- |
| Horizontal | Southwest | Southeast | Northwest | Northeast |
| Vertical | Southwest | Northwest | Southeast | Northeast |

The last two CNOTs set the axis along which an ancilla fault can spread to
two data qubits. In the outward-facing triangular half of each endpoint
cell, the hook axis matches the adjoining patch. Checks using a shared data
qubit in the middle layers have the same checkerboard basis and hook axis
along the diagonal perpendicular to the displacement. One visits the data
qubit in layer 2 and the other in layer 3. The compiler reflects the order
for other displacements and exchanges the interior X/Z hook roles when a
single axis is reflected.

#### When a component needs more layers

Spatially connected blocks share a CNOT schedule. Each row gives the number
of CNOT layers **per syndrome round** for a component containing a planar
rotation.

| Component | CNOT layers | Schedule |
| --- | ---: | --- |
| Regular neighbors and rotations with the same signed displacement | 4 | Reflected horizontal and vertical hooks |
| A spatial junction cube with matching rotation displacements | 5 | One extra slot accommodates the junction’s changes in hook direction |
| A [spatial Hadamard wall](#spatial-hadamard) and rotations with the same signed displacement | 5 | Sweep from the start corner toward the end corner |
| Rotations with different signed displacements and ordinary pipes | 6 | A common [diagonal-hook schedule](https://arxiv.org/abs/2602.09099) |

### Planar rotation examples

Each diagram shows round 3 of a distance-five circuit. Read the six
detector slices from left to right, starting with the top row. Ancilla
reset is followed by four CNOT layers and ancilla readout. The downloadable
Stim circuit includes all five rounds.

::::{md-tab-set}
:::{md-tab-item} Spatial Ports · west to north
The input and output Ports attach directly to the two corners of the
rotation in the same layer.

```{bloq-view} planar-rotation
:source: _static/constructions/planar-rotation.blog
```

```{detector-slices} planar-rotation
```
:::
:::{md-tab-item} Temporal Ports · north to west
The upper-right cube receives the input from the past. The rotation
connects its south face to the east face of the lower-left cube, which
carries the output to the future.

```{bloq-view} planar-rotation-temporal-ports
:source: _static/constructions/planar-rotation-temporal-ports.blog
```

```{detector-slices} planar-rotation-temporal-ports
```
:::
::::

### Axial rotation examples

::::{md-tab-set}
:::{md-tab-item} rotate X · east
```{bloq-view} rotation-x-east
:source: _static/constructions/rotation-x-east.blog
```

```{detector-slices} rotation-x-east
```
:::
:::{md-tab-item} rotate X · north
```{bloq-view} rotation-x-north
:source: _static/constructions/rotation-x-north.blog
```

```{detector-slices} rotation-x-north
```
:::
:::{md-tab-item} rotate Z · west
```{bloq-view} rotation-z-west
:source: _static/constructions/rotation-z-west.blog
```

```{detector-slices} rotation-z-west
```
:::
:::{md-tab-item} rotate Z · south
```{bloq-view} rotation-z-south
:source: _static/constructions/rotation-z-south.blog
```

```{detector-slices} rotation-z-south
```
:::
::::

## Walking

A walking block translates a patch while preserving its logical state and
boundary orientation. New data enters at the leading edge and trailing data
is measured away, with syndrome extraction throughout.

A slide alternates two diagonal steps to move one spatial cell along an axis.
A glide repeats the same diagonal step. Both use $2(d+1)$ elementary rounds;
each initializes new data, applies four CNOT layers, and measures vacated data.
These rounds have translated supports. Measurements along each step's moving
middle line contribute to logical X/Z parities; final readout also includes
the middle line at the final position.

Temporal pipes attach at the start and end. An exposed endpoint provides
preparation or readout. The examples display one elementary round of the
complete motion.

### Examples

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

## Temporal Hadamard

A temporal Hadamard pipe applies H to the logical patch in place. One modified
syndrome round realigns the stabilizers, followed by transversal H on the
data and ancilla readout.

The centered logical strings retain their support and exchange basis:
$X\mapsto Z$, $Z\mapsto X$, and $Y\mapsto-Y$. Each logical X/Z parity includes
at most one boundary ancilla outcome, depending on the patch orientation and
distance. The other ancilla outcomes form stabilizer detectors.

### Examples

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

## Spatial Hadamard

A spatial Hadamard pipe exchanges logical X and Z across a domain wall.
Cubes, planar rotations and pipes in the connected spatial component share
**seven moments per syndrome round**. Ancilla preparation and readout
surround five slots of nearest-neighbor CX and CZ gates. Walls along X
and Y run concurrently, even when they meet at a corner.

### Geometry and schedule

The two patches cede their seam-facing plaquettes to the pipe. Start with
the $d+1$ check positions along the seam. On the negative-axis side, use
the ordinary checkerboard basis $P$ and on the other side use its opposite.
Let $B$ be the negative-side cube's Y-face basis for an X pipe, or its
X-face basis for a Y pipe. Keep every interior row and retain only
the end whose $P=B$. This leaves $d$ checks at odd distance. An ordinary
transverse pipe can extend an arm at the end. Merge rows that share an
arm before assigning any slots.

A full two-arm check with $P=B$ uses a flagged cat. Every other check,
including shortened ends and shared corners, uses parity meters.

**Straight walls and shared XXZ elbows.** On a single wall between
ordinary patches and on the two walls of a three-patch XXZ elbow with a
shared corner, both arms of every full parity meter finish their data
visits in slots 1 and 2. This leaves the shared sites free for the
staggered flagged checks. The short end or shared corner visits all its
data in slot 4.

For a horizontal wall with its short end at the top, the parity meters
visit south then north. Their west and east arms drive the link in slots
3 and 5 respectively. Flagged arms visit north then south, with the east
arm leading by one slot. Ordinary checks use slots 2 through 5, starting
at the northwest corner of each west check and the southeast corner of
each east check. Reflect or exchange the axes for the other orientations.

At the shared XXZ corner, the outer and hub arms of a full meter drive
the link in slots 3 and 4 respectively. The hub arm on the horizontal
wall reverses its visit order so the two meters reach their common data
site in different slots. The three corner arms drive the two links in
slots 3 and 5. Along two neighboring hub diagonals, ordinary checks
advance some visits without changing their hook axes.

**Other walls and separate ends.** For the remaining components without
planar rotations, first try the following rule.
For an X pipe, read each arm north to south and list the west arm first.
For a Y pipe, read west to east and list the north arm first. Each pair
below gives the two data slots on one arm.

| Full check | First arm | Second arm |
| --- | --- | --- |
| Flagged | 2, 3 | 3, 4 |
| Parity, away from a shortened end | 1, 4 | 3, 5 |
| Parity, first site next to the center of a shared end | 2, 4 | 4, 5 |
| Parity, first site next to another shortened end | 4, 5 | 4, 5 |
| Parity, second site next to a shortened end | 4, 5 | 5, 4 |

The end tests in the table use the first arm. A shortened two-arm end
uses slot 3 on both arms, except that the second arm uses slot 2 when
the end comes last. A three-arm end uses slot 1 in the center and slot 3
on the two outer arms. Each parity link takes the latest slot free on both
participants for each coupling.

Fill the bulk in compact hook order, full plaquettes first. A full
plaquette takes the earliest free slots in order. A shortened plaquette
prefers slots nearest its original ones. Accept a schedule only if each
qubit has at most one gate per slot, full plaquettes retain their hook
axis, and each pair of checks has an even number of order inversions
among its opposite-basis contacts. Count all arms of a shared check
together.

**Junctions.** If that rule does not fit, a four-block T with
one wall and two ordinary transverse arms at one endpoint uses a
transverse schedule. It keeps the staggered flag windows and lets
neighboring bulk checks skip an occupied middle slot. Other junctions
use a diagonal sweep. Full plaquettes use slots 1 and 5 for their
outer visits. A nearby flag can shift the two middle visits. If the
next full plaquette along the diagonal has the opposite hook axis, it
carries the shift one step. A terminating parity arm can use slot 3.
The same checks validate the resulting schedule.

**Planar rotations.** A [planar rotation](#planar-rotation) fixes the
direction of the diagonal sweep for the entire component, including
patches reached through ordinary pipes. The first and last visits of a
full plaquette point toward the start and end corners, respectively.
Preserving only the hook axis can leave a shorter logical path between
the two temporal caps.

For displacement $(+1,-1)$, sweep northwest to southeast. At a short
boundary check with just its two northern or two eastern data sites,
look at the full plaquette to its northeast. Both checks touch the same
data qubit. The northern pair normally visits it in slot 2 and the
eastern pair in slot 4. If the full plaquette has a vertical hook in
the first case or a horizontal hook in the second, move the boundary
visit to slot 3. Reflect the sweep left to right when the displacement
signs agree. Reverse the five data slots when the Y displacement is
positive. Assign the flag and parity links using the resulting arm times.

All planar rotations sharing the wall schedule must have the same signed
displacement. Otherwise Bloq reports `SpatialHadamardRotationConflict`.
If a flagged turn blocks the required diagonal, Bloq reports
`SpatialHadamardRotationBlocked`. Move a Hadamard through the turn or
separate the operations in time.

**Hadamard rings.** Follow only the spatial Hadamard pipes in one layer.
If they contain a cycle, Bloq reports `SpatialHadamardRing`. A loop
with ordinary pipes can still compile. Connections through time do not
enter this test.

**Blocked diagonals.** In the diagonal sweep, a pair of flagged
arms meeting at a corner can each request slot 3. At distance three a
pair of full checks between two flags can also block a diagonal. Without
a rotation, the sweep can use either diagonal. When both directions are
blocked, Bloq reports `SpatialHadamardCornerConflict` with two check
centers. This can happen on an open U of three Hadamard pipes.

At a plain internal cube, exchange X and Z on all faces and toggle the
Hadamard on every incident pipe, including any temporal pipe. On a
two-leg turn this cancels both Hadamards. On a ring, changing alternating
cubes clears the ring and transfers the basis changes to any external
legs. Keep the external port frames fixed. Bloq reports the obstruction
and leaves the input graph unchanged.

### Wall checks

A wall check has an ancilla on each side of the seam. Each ancilla controls
CX gates on the X part of the check or CZ gates on the Z part. Full interior
checks alternate between parity meters and flagged checks along a straight
wall. An end check with a shortened arm uses a parity meter.

**Parity meter.** Both arms start in X and drive CNOTs into a link prepared
in Z. The XOR of the arm X measurements gives the syndrome. An odd link
measurement in Z signals a known Pauli product on one arm. The compiler
propagates each factor from its data interaction through the rest of the
component's schedule, including gates on neighboring pipes. It folds
[readout flips](backends/ir.md#pauli-byproducts) into measurement parities.
Data qubits that stay live receive conditional Paulis during the same readout
moment.

**Flagged check.** A fault on an ancilla can spread to two data qubits,
creating a hook error. On the checks where such hooks could shorten a
logical path, a link L controls two arms A and B. The staggered CNOTs
entangle each arm with L before its two data gates and undo that coupling
afterward.

| Moment | Link L | Arm A | Arm B |
| --- | --- | --- | --- |
| Prepare | X | Z | Z |
| 1 | CX to A | Target | |
| 2 | CX to B | First data gate | Target |
| 3 | | Second data gate | First data gate |
| 4 | CX to A | Target | Second data gate |
| 5 | CX to B | | Target |
| Read out | X syndrome | Z flag | Z flag |

Each flag is a detector by itself. Where an adjacent opposite-basis wall
check touches the arm's last data site, the flag also enters a comparison
of that check's syndromes. The order of the two gates at the shared site
determines which comparison receives the flag.

### Corners

In the XXZ elbow below, two walls share one corner check with three arms.
The compiler connects the arms with two parity meters and takes the XOR of
all three X readouts. The ZZX elbow has the opposite checkerboard color at
the corner, so the checks end separately.

The links of a shared check already form a tree. Each odd link parity
contributes a frame on the side of the cut with fewer data qubits.
The shared arm passes both end tests only where the spatial face
bases agree. Its basis is complementary to the cube's normal basis.
A surface carries that component on all incident pipes or on none.
This equality propagates along the links, even when three walls form
an open U. One pipe therefore emits the entire check and includes its
first-round syndrome in its ordinary crossing record. Choose X pipes
before Y pipes, then order by endpoint coordinates.

### Distance boundary

For the four straight pipes and two elbows below, the circuit distance is $d$
at $d = 3, 5, 7$ under Bloq's uniform depolarizing noise at $p = 0.001$.
[TropiDist](https://github.com/Fanerst/tropidist/tree/b03ec2d4077f287f89f97b5c2c16ce5ce17c2c58)
excludes smaller logical faults in each full detector error model, including
faults that trigger more than two detectors. The tests replay a set of $d$
faults in Stim and check that it flips a logical observable without firing
any detectors. Other layouts and noise models need their own checks.

### Examples

Each diagram shows the first round, one repeated bulk round and the final
round. Gray Pauli labels with a `rec` superscript mark classical corrections
on live data. For measured qubits, the corresponding link records appear in
the affected `DETECTOR` and `OBSERVABLE_INCLUDE` parities in the Stim files.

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

## Memory Padding

Memory padding adds the same syndrome extraction rounds as a
[regular cube](#regular-cube), keeping the patch protected while it waits for
other operations or classical results.
Ancilla outcomes form detector checks; the logical operators pass through
unchanged.
