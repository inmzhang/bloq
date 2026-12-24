# Preliminaries

Symplectic Pauli algebra, stabilizer flows, rotated surface-code lattice
surgery, spacetime pipe diagrams, correlation surfaces, and ZX Pauli webs form
the algebraic and topological foundation of Bloq.

## Pauli operators and stabilizer codes

An $n$-qubit **Pauli operator** is a phased tensor product of $\{I, X, Y, Z\}$.
Modulo phase, its support is represented by a symplectic binary pair
$(x, z) \in \mathbb{F}_2^n \times \mathbb{F}_2^n$, where a single-qubit factor
 maps to $(0,0)$ for $I$, $(1,0)$ for $X$, $(0,1)$ for $Z$, and $(1,1)$ for $Y$.
Two operators with supports $(x,z)$ and $(x',z')$ commute if and only if their
symplectic inner product vanishes:

$$
\langle (x,z), (x',z') \rangle_{\mathrm{symp}} = x \cdot z' + z \cdot x' \equiv 0 \pmod 2.
$$

Support multiplication corresponds to bitwise addition $(x \oplus x', z \oplus z')$
over $\mathbb{F}_2$, while operator multiplication additionally tracks the
$\mathbb{Z}_4$ phase (for example, $(X\otimes X)(Z\otimes Z) = -Y\otimes Y$).

An $[[n, k, d]]$ **stabilizer code** encodes $k$ logical qubits in the joint
$+1$ eigenspace of $n-k$ independent, commuting $n$-qubit Pauli generators.[^gottesman]
Logical operators commute with the stabilizer group and act nontrivially on the
code space; multiplying a logical operator by any stabilizer alters its
physical support while preserving its logical action. The **code distance** $d$
is the minimum weight of a nontrivial logical operator. Because physical gates,
resets, measurements, and idle intervals are noisy, fault-tolerant protocols
extract syndromes repeatedly across time and decode space-time error histories.

## Stabilizer flows, detectors, and observables

A **stabilizer flow** $A \xrightarrow{M} B$ through a circuit fragment asserts
that an incoming Pauli operator $A$ evolves under noiseless execution into an
outgoing Pauli operator $B$ multiplied by the measurement record parity over
$M$:[^time-dynamics][^cultivation]

$$
A \xrightarrow{M_1} B, \quad B \xrightarrow{M_2} C
\quad\Longrightarrow\quad
A \xrightarrow{M_1 \,\triangle\, M_2} C,
$$

where $M_1 \,\triangle\, M_2$ denotes symmetric difference (mod-2 cancellation
of repeated records).

```{figure} ../assets/paper/preliminary-flows.png
:alt: Two-round bit-flip detection circuit with a Z detector flow and an X logical flow.

Repeated $ZZ$ parity extraction defines a detector $m_1 \oplus m_2$ while
preserving the logical operator $XX$. Blue and red regions denote the $Z$- and
$X$-type detecting regions of this two-qubit bit-flip code.
```

A **detector** is a closed flow ($I \xrightarrow{M} I$) whose measurement parity
takes a deterministic value $c \in \{0,1\}$ in the absence of faults; its
detection event is

$$
\delta = c \oplus \bigoplus_{j \in M} m_j.
$$

A **logical observable** is a flow tracking an encoded logical relation across
open input/output boundaries or terminal logical readouts; its raw measurement
parity need not be deterministic on arbitrary input states.

Propagating a flow across a circuit assigns a local Pauli sensitivity—its
**detecting region**—to every space-time circuit location. A physical Pauli
fault flips a flow whenever it anticommutes with the region's local Pauli
support. Compiling all elementary fault mechanisms yields a **detector error
model** (DEM) specifying each mechanism's probability and the set of detectors
and logical observables it toggles; a syndrome decoder maps observed detection
events $\delta$ to predicted logical observable flips.[^time-dynamics][^stim]

:::{important}
**Code distance versus circuit fault distance.** Code distance $d$ bounds static
data-qubit errors under ideal syndrome checks. **Circuit fault distance** $d_{\mathrm{circ}}$
is the minimum number of elementary physical fault mechanisms in the DEM whose
combined effect flips a logical observable while leaving all detectors trivial
($\delta = 0$). A single ancilla fault mid-extraction can propagate across
subsequent two-qubit gates into a weight-two data **hook error**, reducing
$d_{\mathrm{circ}} < d$ unless the CNOT schedule orients hooks orthogonal to the
corresponding minimum-weight logical string.[^tomita]
:::

(surface-code-patches-and-lattice-surgery)=
## Rotated surface code and lattice surgery

A distance-$d$ rotated surface-code patch encodes one logical qubit in $d^2$
data qubits stabilized by $d^2 - 1$ weight-four bulk and weight-two boundary
$X$/$Z$ checks. Each standard syndrome-extraction round resets ancilla qubits,
applies four layers of nearest-neighbor CNOTs, and measures the ancillas.[^surface-code]

```{figure} ../assets/paper/preliminary-patch.png
:alt: Distance-five rotated patch with X and Z stabilizers, logical strings, and ancilla measurement schedules.

Distance-five rotated surface-code patch and extraction circuits. Red plaquettes
denote $X$ checks and blue plaquettes denote $Z$ checks. The CNOT ordering
aligns hook errors perpendicular to the minimum-weight logical operators.
```

Bloq labels patch boundaries by the basis of their weight-two checks. In the
patch above, $\overline{X}$ connects opposite $X$ boundaries vertically and
$\overline{Z}$ connects opposite $Z$ boundaries horizontally, intersecting on an
odd number of data sites.

**Lattice surgery** measures joint logical Pauli products by merging adjacent
patches along compatible boundaries for $O(d)$ rounds and subsequently splitting
them.[^lattice-surgery][^litinski] For $P \in \{X, Z\}$, an ideal joint parity
measurement implements the projection

$$
\Pi_m^{PP} = \frac{I + (-1)^m \overline{P}_A \overline{P}_B}{2},
\qquad m \in \{0, 1\},
$$

resolving the joint eigenvalue $(-1)^m$ from the product of newly introduced
seam checks without collapsing individual logical degrees of freedom.

```{figure} ../assets/paper/preliminary-surgery.png
:alt: Two separate surface code patches A and B merge to measure their joint logical X operator, then split again.

Lattice-surgery measurement of $\overline{X}_A \overline{X}_B$: (a) disjoint
patches, (b) merged patch with seam checks active for $d$ rounds, and (c) split
patches following seam-data measurement.
```

Combining patch initialization, joint $X$/$Z$ surgery, Hadamard transitions, and
in-place $Y$-basis access[^y-basis] generates the full logical Clifford group.
Universal fault-tolerant computation supplements Clifford operations with
non-Clifford magic states such as

$$
|T\rangle = \frac{|0\rangle + e^{i\pi/4}|1\rangle}{\sqrt{2}},
$$

injected via Clifford gate teleportation with measurement-conditioned Clifford
corrections.[^teleportation] High-fidelity magic states are prepared either by
**magic-state distillation**[^distillation] or by **magic-state cultivation**,
which postselects transversal Clifford checks while growing a small color code
before escaping into a rotated surface-code patch.[^cultivation][^lattice-cultivation]
Bloq's native `T` block compiles cultivation and lattice-surgery escape directly
into a repeat-until-success region.

(pipe-diagrams-put-the-computation-in-spacetime)=
## Spacetime pipe diagrams

A **pipe diagram** represents surface-code patches swept through $(2+1)$D
spacetime, with spatial axes $(x, y)$ and forward time along $+z$.[^logical-blocks]

| Geometric element | Topological interpretation |
| --- | --- |
| Cube | Patch maintained across syndrome-extraction rounds |
| Temporal pipe (`±Z`) | Patch continuation across adjacent time layers |
| Spatial pipe (`±X`, `±Y`) | Lattice-surgery merge and split across a shared seam |
| Closed temporal face | Transversal logical initialization (bottom) or readout (top) |
| Open `Port` | External logical input/output or module interface boundary |

```{bloq-view} cnot
```

```{figure} ../assets/paper/preliminary-cnot-physical.svg
:alt: Logical CNOT measurement circuit and successive two-dimensional patch slices.

Logical CNOT via ancilla $|+\rangle$ initialization, $\overline{Z}_c\overline{Z}_a$
and $\overline{X}_a\overline{X}_t$ surgery merges, and ancilla $Z$ readout,
shown alongside successive 2D spatial patch slices.
```

Pipe diagrams are **distance-parametric**: fixing an odd code distance $d$
instantiates patch dimensions and syndrome-round counts across the entire
layout. Beyond standard cubes and pipes, Bloq incorporates temporal and spatial
$Y$ blocks, basis-exchanging Hadamard pipes, translating (`walk`) and rotating
(`rotate`) patches, selective measurement caps, and cultivated `T` sources
(see [Blocks and Pipes](../graphs/concepts.md)).

(correlation-surfaces-and-zx-diagrams)=
## Correlation surfaces

A **correlation surface** is the geometric representation of a logical
stabilizer flow within a pipe diagram: its boundary intersections at open ports
define the input/output Pauli relation, while its interior intersections with
merge seams and terminal caps determine the physical measurement set $M$ whose
parity tracks the logical sign.[^logical-blocks]

Correlation surfaces fulfill three roles in compilation:

1. **Logical operator transport:** Unsigned boundary intersections specify the
   implemented Clifford map modulo Pauli byproducts.
2. **Pauli-frame tracking:** Raw surface measurement parities $q_P$ combined
   with decoder flip estimates $[D(\delta)]_P$ yield corrected parities
   $q'_P = q_P \oplus [D(\delta)]_P$ governing adaptive branching and terminal
   Pauli frames.
3. **Decoding targets:** Closed surfaces define `OBSERVABLE_INCLUDE` flows whose
   detecting regions determine which physical faults toggle logical outcomes.

For the open-port logical CNOT, four generating surfaces realize the standard
conjugation relations (omitting measurement-dependent byproduct signs):

| Input operator | Output operator |
| --- | --- |
| $\overline{X}_c$ | $\overline{X}_c \overline{X}_t$ |
| $\overline{Z}_c$ | $\overline{Z}_c$ |
| $\overline{X}_t$ | $\overline{X}_t$ |
| $\overline{Z}_t$ | $\overline{Z}_c \overline{Z}_t$ |

::::{md-tab-set}
:::{md-tab-item} $\overline{X}_c \to \overline{X}_c\overline{X}_t$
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
:::{md-tab-item} $\overline{Z}_t \to \overline{Z}_c\overline{Z}_t$
```{bloq-view} cnot
:surface: IZZZ
```
:::
::::

Note that a surface with $M = \emptyset$ (zero raw parity terms) still spans a
nontrivial physical detecting region and can incur nonzero decoder corrections
$[D(\delta)]_P$ under circuit noise.

## ZX-calculus correspondence

Every pipe diagram admits a direct translation to a **ZX diagram** in which
Z-type cubes (one Z-axis pair and two X-axis pairs of faces) map to zero-phase
Z spiders (blue), X-type cubes map to zero-phase X spiders (red), pipes map to
spider edges, and ports map to open boundary wires.[^zx-surgery][^zx-fault-tolerance]
Under this duality, correlation surfaces correspond bijectively to **Pauli
webs** on the ZX edges:

```{figure} ../assets/paper/zx-cnot-correspondence.svg
:alt: The direct six-spider ZX representation of the CNOT block graph and its two-spider simplification, with the same control-X Pauli web highlighted.

Direct six-spider ZX translation of the CNOT block graph and its spider-fused
two-spider normal form, with the $X_C \to X_C X_T$ Pauli web highlighted in red.
```

For any $k$-leg zero-phase spider, valid local Pauli webs satisfy the stabilizer
invariants of the spider tensor (shown below for $k = 4$, where $\pi$-phase X
and Z spiders denote Pauli $X$ and $Z$ leg insertions):[^zx-fault-tolerance]

```{figure} ../assets/paper/zx-spider-rules.svg
:alt: Four local spider identities using pi-phase spiders for Pauli insertions: X on every leg and Z on a pair for a Z spider; Z on every leg and X on a pair for an X spider. Each identity is paired with its Pauli web.

Local Pauli invariance of zero-phase Z (blue) and X (red) spiders and the
corresponding red ($X$) and blue ($Z$) Pauli-web edge supports.
```

- **Z spider:** $X$ support occupies either all incident legs or none; $Z$
  support occupies an even number of legs.
- **X spider:** $Z$ support occupies either all incident legs or none; $X$
  support occupies an even number of legs.
- **Edge composition:** Incident half-edges carry matching Pauli labels (or
  $X \leftrightarrow Z$ swapped labels across a Hadamard edge); overlapping $X$
  and $Z$ webs compose to $Y$ support with exact $\mathbb{Z}_4$ phase accounting
  (see [Correlation Surfaces](correlation-surfaces.md)).

## References

[^gottesman]: D. Gottesman, [Stabilizer Codes and Quantum Error Correction](https://arxiv.org/abs/quant-ph/9705052), PhD thesis, California Institute of Technology (1997).
[^time-dynamics]: M. McEwen, D. Bacon, and C. Gidney, [Relaxing Hardware Requirements for Surface Code Circuits using Time-dynamics](https://arxiv.org/abs/2302.02192), *Quantum* **7**, 1172 (2023).
[^cultivation]: C. Gidney, N. Shutty, and C. Jones, [Magic state cultivation: growing T states as cheap as CNOT gates](https://arxiv.org/abs/2409.17595), arXiv:2409.17595 (2024).
[^lattice-cultivation]: Y. Hirano, R. Toshio, T. Itogawa, and K. Fujii, [Efficient magic state cultivation with lattice surgery](https://arxiv.org/abs/2510.24615), arXiv:2510.24615 (2025).
[^stim]: C. Gidney, [Stim: a fast stabilizer circuit simulator](https://arxiv.org/abs/2103.02202), *Quantum* **5**, 497 (2021).
[^tomita]: Y. Tomita and K. M. Svore, [Low-distance surface codes under realistic quantum noise](https://arxiv.org/abs/1404.3747), *Phys. Rev. A* **90**, 062320 (2014).
[^surface-code]: A. G. Fowler, M. Mariantoni, J. M. Martinis, and A. N. Cleland, [Surface codes: Towards practical large-scale quantum computation](https://arxiv.org/abs/1208.0928), *Phys. Rev. A* **86**, 032324 (2012).
[^lattice-surgery]: D. Horsman, A. G. Fowler, S. Devitt, and R. Van Meter, [Surface code quantum computing by lattice surgery](https://arxiv.org/abs/1111.4022), *New J. Phys.* **14**, 123011 (2012).
[^litinski]: D. Litinski, [A Game of Surface Codes: Large-Scale Quantum Computing with Lattice Surgery](https://quantum-journal.org/papers/q-2019-03-05-128/), *Quantum* **3**, 128 (2019).
[^y-basis]: C. Gidney, [Inplace Access to the Surface Code Y Basis](https://arxiv.org/abs/2302.07395), *Quantum* **8**, 1310 (2024).
[^teleportation]: D. Gottesman and I. L. Chuang, [Demonstrating the viability of universal quantum computation using teleportation and single-qubit operations](https://doi.org/10.1038/46503), *Nature* **402**, 390–393 (1999).
[^distillation]: S. Bravyi and A. Kitaev, [Universal quantum computation with ideal Clifford gates and noisy ancillas](https://arxiv.org/abs/quant-ph/0403025), *Phys. Rev. A* **71**, 022316 (2005).
[^logical-blocks]: H. Bombín et al., [Logical blocks for fault-tolerant topological quantum computation](https://arxiv.org/abs/2112.12160), *PRX Quantum* **4**, 020303 (2023).
[^zx-surgery]: N. de Beaudrap and D. Horsman, [The ZX calculus is a language for surface code lattice surgery](https://arxiv.org/abs/1704.08670), *Quantum* **4**, 218 (2020).
[^zx-fault-tolerance]: H. Bombín et al., [Unifying flavors of fault tolerance with the ZX calculus](https://arxiv.org/abs/2303.08829), *Quantum* **8**, 1379 (2024).
