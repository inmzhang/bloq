# Patch Alignment

A block graph specifies topological boundary bases and spacetime connectivity
while leaving microscopic stabilizer plaquette placement to the compiler. For
spatially adjacent patches to merge cleanly along a shared qubit grid, the
compiler enforces a global **patch alignment** convention fixing the interior
$X$/$Z$ checkerboard and weight-two boundary checks.

## Fixed-bulk versus fixed-boundary alignment

A distance-$d$ rotated surface-code patch contains weight-four interior
stabilizers and weight-two boundary stabilizers, with opposite boundaries
sharing a basis and orthogonal boundaries carrying complementary bases.
Swapping a patch's boundary bases ($X \leftrightarrow Z$) admits two distinct
microscopic realizations:

```{figure} assets/paper/patch-alignment-conventions.svg
:alt: Three distance-five patches: fixed bulk with a top X boundary, fixed boundary with a top X boundary, and their common top Z boundary reference. Red plaquettes are X stabilizers and blue plaquettes are Z stabilizers.
:width: 100%

Microscopic alignment conventions at $d = 5$ (red: $X$ checks; blue: $Z$
checks). (a) Fixed-bulk alignment with top $X$ boundaries. (b) Fixed-boundary
alignment with top $X$ boundaries. (c) Reference patch with top $Z$ boundaries,
where both conventions coincide. Relative to (c), (a) preserves interior
plaquette bases and shifts weight-two boundary positions, whereas (b) fixes
plaquette supports and swaps every check's basis.
```

| Convention | Invariant under $X \leftrightarrow Z$ boundary swap | Circuit-level consequence |
| --- | --- | --- |
| **Fixed bulk** | Global $(x, y)$ checkerboard coloring | Ordinary spatial surgery seams match natively; Hadamard transitions require 1-round spatial shift ([Temporal Hadamard](circuit-constructions.md#temporal-hadamard)) or flagged domain-wall meters ([Spatial Hadamard](circuit-constructions.md#spatial-hadamard)) |
| **Fixed boundary** | Physical ancilla and boundary check supports | Transversal $H$ preserves check supports directly, but joining opposite-orientation neighbors requires stretched seam checks |

Bloq compiles under the **fixed-bulk** convention (`bloq_compile.convention = "fixed-bulk"`
in Bloq IR metadata), so arbitrary networks of basis-matched cubes, junctions,
walks, and rotations share one uniform checkerboard across the physical lattice.

(one-global-checkerboard)=
## Doubled-lattice coordinates and global checkerboard

Bloq embeds physical qubits on an integer doubled square lattice $(x, y) \in \mathbb{Z}^2$
($y$ increasing northward), separating neighboring block cells by one shared
seam line of data-qubit sites:

| Lattice quantity | Coordinate convention (distance $d$) |
| --- | --- |
| Local data qubits | Odd integers $(x, y) \in \{1, 3, \dots, 2d-1\}^2$ ($d^2$ data qubits) |
| Local stabilizer ancillas | Even integers $(x, y) \in \{0, 2, \dots, 2d\}^2$ ($d^2 - 1$ active checks) |
| Patch bounding box | $[0, 2d] \times [0, 2d]$ ($(2d+1) \times (2d+1)$ lattice sites) |
| Block-cell pitch | $s = 2d + 2$ along $x$ and $y$ |
| Inter-cell surgery seam | Coordinate $2d + 1$ between adjacent cells |

```{mermaid}
flowchart LR
  left["Cell A<br/>local sites 0..2d"] --- seam["Seam data<br/>2d + 1"]
  seam --- right["Cell B<br/>global offset 2d + 2"]
```

For $d = 5$, Cell A occupies sites $0 \dots 10$ (data at $1, 3, 5, 7, 9$), seam
data occupies coordinate $11$, and Cell B begins at offset $2d + 2 = 12$.

At every active ancilla site $(x, y)$ (both coordinates even), the global bulk
stabilizer basis is

$$
P(x, y) =
\begin{cases}
X, & (x + y)/2 \equiv 0 \pmod 2, \\
Z, & (x + y)/2 \equiv 1 \pmod 2.
\end{cases}
$$

Because $d$ is odd, translating by one cell pitch $s = 2d + 2$ shifts
$(x + y)/2$ by $d + 1 \equiv 0 \pmod 2$, preserving checkerboard parity across
all block cells. (Note that the schematic figure above uses a translated,
vertically reflected illustration frame, whereas $P(x, y)$ defines the exact
`QUBIT_COORDS` emitted by the compiler.)

(balanced-corridor)=
## Sharing a corridor between Balanced rotations

Consider two [Balanced rotations](circuit-constructions.md#gradual-rotation)
along Y, anchored at $[0,0,z]$ and $[0,2,z]$. The supports start two pitches
apart. Between their nearest original data rows, $2d-1$ and $2s+1$, there
are $d+2$ unused odd rows. Each wing adds at most
$w=2\lceil n/2\rceil$ data rows, with $n=(d-1)/2$.

Include the outermost possible boundary ancillas. The lower patch reaches
at most $2d+2w$, and the upper patch starts at or above $2s-2w$. Their
separation in doubled coordinates is at least

$$
g = 2s - 2d - 4w =
\begin{cases}
6, & d \equiv 1 \pmod 4,\\
2, & d \equiv 3 \pmod 4.
\end{cases}
$$

Both bounds are even. There are $g/2$ unused **data** rows between them,
three or one respectively. Even at $d=3,7,11,\ldots$, the two sets of data
and ancilla sites are disjoint throughout growth, exchange and contraction.
The same argument applies along X and is independent of the boundary basis.
The graph records the occupied half of the middle cell for each owner.
The compiler also checks live physical qubits across later operations.
