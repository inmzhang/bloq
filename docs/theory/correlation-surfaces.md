# Correlation Surfaces

A **correlation surface** specifies a logical stabilizer flow across a spacetime
block graph: its boundary intersections define an input-to-output logical Pauli
relation, and its interior support identifies the physical merge and readout
measurements whose parity tracks the relation's sign. To compute correlation
surfaces across hierarchical modules and adaptive control branches, Bloq
translates the `BlockGraph` into an extended **ZX diagram** and solves a
symbolic $\mathbb{F}_2$-linear constraint system with exact $\mathbb{Z}_4$ phase
tracking.

```{mermaid}
flowchart LR
  src["Extended ZX diagram"] --> loc["1. Local spider & boundary generators"]
  loc --> seam["2. Guarded seam elimination"]
  seam --> rel["Guarded correlation space"]
  rel --> named["3. Causal readout waves"]
  named --> frames["4. Echelon output Pauli frames"]
  frames --> rest["Closed logical observables"]
```

Physical measurement record indices are bound subsequently during
[compilation](compilation.md) via each block template's observable gateway.

## Extended ZX translation

Beyond zero-phase $X$ and $Z$ spiders
([Preliminaries](prerequisites.md#zx-calculus-correspondence)), Bloq retains
specialized boundary nodes so resource ports, $Y$ twists, and unresolved
selective measurements remain first-class algebraic objects:

| Block-graph element | ZX node / edge | Algebraic role |
| --- | --- | --- |
| X-type cube (`XZZ`, `ZXZ`, `ZZX`) | Zero-phase $X$ spider | Degree $k$ equals incident pipe count |
| Z-type cube (`ZXX`, `XZX`, `XXZ`) | Zero-phase $Z$ spider | Degree $k$ equals incident pipe count |
| Walking block (`walk`) | Zero-phase $X$ or $Z$ spider | Single node typed by its unobstructed boundary kind |
| Patch rotation (`rotate`) | Zero-phase $Z$ spider | Single node connecting its displaced spatial/temporal endpoints |
| Fixed `X` / `Z` cap | Degree-1 zero-phase $Z$ / $X$ spider | Projects incident wire onto $X$ or $Z$ eigenvalue |
| `Y` block | Phase $\pm\pi/2$ degree-1 $Z$ spider | $+\pi/2$ for $+Z$ preparation; $-\pi/2$ for $-Z$ readout or spatial $Y$ cap |
| `Port` | Open boundary wire | External input/output leg (`Multiplex` ports also expose a retained stationary output) |
| `T` block | Open resource boundary | Treated as an open leg during stabilizer elimination (state $\lvert T\rangle$ is a $\pi/4$ $Z$ spider) |
| Selective cap (`XY`, `XZ`, `YZ`) | Guarded boundary wire | Imposes a selector-dependent commutation constraint |
| Pipe (`->` / `-H>`) | Ordinary / Hadamard ZX edge | Identifies endpoint Paulis (or exchanges $X \leftrightarrow Z$ across `-H>`) |

A cube's spider basis is determined by the unobstructed axis pair whose boundary
basis differs from the other two axes. Selective caps remain open until their
guarded commutation equation is imposed (`true` selects the first basis letter,
`false` the second).

## Symplectic binary encoding

Every correlation surface is encoded over $C$ **columns**:

1. **Half-edges** ($2P$ columns for $P$ pipes): one column per oriented pipe
   endpoint $a \to b$, expressed in block $a$'s local Pauli frame.
2. **Isolated blocks** ($I$ columns): one center column per zero-degree block
   (such as a closed single-cell memory cube with prepared $-Z$ and measured
   $+Z$ faces; guarded topologies retain an isolated column whenever any
   reachable branch variant leaves the block with degree zero).

Encoding single-column Paulis as $(x, z) \in \mathbb{F}_2^2$ ($I = 00$,
$X = 10$, $Z = 01$, $Y = 11$) embeds unsigned surface support into
$\mathbb{F}_2^{2C}$, turning pointwise Pauli multiplication into bitwise XOR.

For any block with at least one incident pipe, interior block-center support is
reconstructed deterministically from its half-edges rather than stored as an
independent column: at a $Z$ spider, the broadcast $X$ bit equals any leg's $X$
bit, whereas the crossing $Z$ bit is the Boolean **OR** over all incident legs'
$Z$ bits (dually for an $X$ spider). Because OR is nonlinear over $\mathbb{F}_2$,
center crossing bits are evaluated on reconstructed leg vectors only when
surfaces are rendered or bound to physical gateway records.

## Step 1: Local tensor generators

Each ZX node of degree $k \ge 1$ contributes local generator rows supported
solely on its incident half-edges:

| ZX node | Local $\mathbb{F}_2$ generators |
| --- | --- |
| $Z$ spider (legs $1,\dots,k$) | $Z_i Z_{i+1}$ for $i = 1,\dots,k-1$, and $\prod_{i=1}^k X_i$ |
| $X$ spider (legs $1,\dots,k$) | $X_i X_{i+1}$ for $i = 1,\dots,k-1$, and $\prod_{i=1}^k Z_i$ |
| Open boundary (`Port`, `T`, selective cap) | $X_1$ and $Z_1$ |
| `Y` node | $Y_1$ |
| Isolated X/Z block ($k = 0$) | Single center memory observable |

Because a 3D lattice block has degree $k \le 6$, each node contributes at most
six sparse rows.

## Step 2: Seam elimination and dimension

Joining half-edges $a \to b$ and $b \to a$ across an ordinary pipe enforces two
$\mathbb{F}_2$-linear seam equations:

$$
x_{a\to b} \oplus x_{b\to a} = 0, \qquad z_{a\to b} \oplus z_{b\to a} = 0
$$

(exchanging $x_{b\to a} \leftrightarrow z_{b\to a}$ across a Hadamard pipe).
Sweeping seams in nondecreasing order of their later endpoint's $z$ layer,
Gaussian elimination selects one violating pivot row $p$ per active constraint,
XORs $p$ into all other violating rows via a sparse column index, and discards
$p$ while preserving interior half-edge columns for visualization and physical
gateway queries.

### Subspace dimension before and after planning

In a fixed-topology graph with $P$ pipes, $L$ open degree-1 boundary legs
(`Port`s, `T` resources, and unfilled selective caps), and $I$ isolated blocks,
summing node degrees yields $R_0 = 2P + L + I$ initial rows. If $2P - \delta$
seam constraints are linearly independent ($\delta$ redundant constraints), the
**unfilled seam-eliminated subspace** has dimension

$$
r = R_0 - (2P - \delta) = L + I + \delta,
$$

comprising $L$ boundary-coupled generators and $I + \delta$ **closed surfaces**
(memory, stability, and closed merge parities):

| Gallery graph | Open legs $L$ | Unfilled basis size $r$ | Closed surfaces $I + \delta$ |
| --- | ---: | ---: | ---: |
| `x_memory` | 0 | 1 | 1 |
| `bell_state` | 2 | 2 | 0 |
| `cnot` | 4 | 4 | 0 |
| `t_gate` (unfilled) | 4 | 4 | 0 |
| `steane_encoding` | 7 | 7 | 0 |

Note the stage distinction when querying public APIs: for `t_gate`, the unfilled
relation has $r = 4$ generators (input, output, `T` source, and unresolved `XY`
cap), whereas `BlockGraph::stabilizers()` reports the **post-planning**
surfaces after resolving `mzz` and filling the selective cap (yielding one
`measurement` surface and two `logical` output-frame surfaces).

(signs)=
## Signs and coordinate compression

Unsigned $\mathbb{F}_2$ support does not fix observable parity: on a three-leg
$Z$ spider, $+X_1 X_2 X_3$ and $+Z_1 Z_2$ multiply to
$(XZ)_1 (XZ)_2 X_3 = -Y_1 Y_2 X_3$, requiring outcome parity
$y_1 \oplus y_2 \oplus x_3 = 1$.

```{figure} signed-junction.svg
:alt: Three-legged Z spider with generators XXX and ZZI whose exact product is minus YYX.

Exact Pauli multiplication on a three-leg $Z$ spider introduces a deterministic
$-1$ sign on $Y_1 Y_2 X_3$.
```

For a fixed Clifford Kraus branch $K(\mu)$ with measurement record vector $\mu$,
a signed correlation surface satisfies

$$
Q\,K(\mu)\,P = (-1)^{h \cdot \mu \,\oplus\, \sigma}\,K(\mu),
$$

where $P$ acts on input/resource legs, $Q$ acts on outputs, $h$ selects interior
measurement records, and $\sigma \in \{0,1\}$ is the constant sign parity
accumulated modulo $4$ from local tensor factors (each pair of $Y$ legs on an
$X$/$Z$ spider, open-boundary $XX \cdot ZZ = -YY$ products, terminal $Y$-effect
transposition $Y^T = -Y$, Hadamard transport $HYH = -Y$, and contracted $Y$
half-edges).

### Coordinate compression and sign ownership

To scale elimination across large graphs without losing exact witnesses or
introducing double-counted signs, Bloq separates algebraic compression from
physical sign binding:

- **Invertible coordinate reduction:** On fixed module-free topologies, the
  solver eliminates wire, spider, and identity equalities and simplifies parity
  systems via forest elimination and term-reducing substitutions, maintaining
  projection $P$ and lift $L$ operators satisfying $PL = I$ on reduced solutions
  and $LP = I$ on original coordinates. Physical gateway binding always lifts
  back to original half-edges before evaluating nonlinear spider-center OR
  crossings. In modular or guarded graphs, columns merge only when raw Boolean
  coefficients agree identically (including outside active row guards).
- **Responsibility partitioning:**

| Representation | Consumer | Phase / sign contract |
| --- | --- | --- |
| Guarded support (`BooleanRow`) | Seam elimination and causal readout planning | Unsigned ROBDD-guarded $\mathbb{F}_2$ support |
| Signed certificate (`PhasedPauliString`, `FlowWitness`) | `ModuleSummary` and linked-module replay | Exact $\mathbb{Z}_4$ local tensor phases; authoritative on public boundary prefixes |
| `Stabilizer::sign` | Inspection, QuiZX/logical verification, and diagnostics | Reconstructed $\sigma \in \{0,1\}$ from the signed witness |
| Gateway transport offsets | Closed logical observables and Clifford proxies | Temporal-Hadamard and spatial-wall physical reference offsets |
| Lowered readouts and `OutputFrame`s | Native Bloq IR execution | Physical record conventions, folds, feedback, and decoder flips realize the authored sign directly without XORing an extra tensor $\sigma$ |

### Ideal Bell boundary adapters

Reversed temporal `Port`s execute ideal Bell preparation or Bell measurement on
a private simulator qubit, recording outcomes $(b_{XX}, b_{ZZ})$ satisfying
$XX = (-1)^{b_{XX}}$, $ZZ = (-1)^{b_{ZZ}}$, and
$YY = (-1)^{b_{XX} \oplus b_{ZZ} \oplus 1}$. The boundary gateway incorporates
these records and the input transpose factor $Y^T = -Y$ once into readouts,
selectors, and frames; reversed orientation never implies postselection without
an explicit [`discard`](../graphs/actions.md#discard) action.

(dynamic-choices)=
## Guarded elimination for dynamic control

Selective caps and structural `branch` regions define a family of $2^s$ static
graphs indexed by Boolean selector valuations $\chi \in \{0,1\}^s$. Rather than
enumerating $2^s$ eliminations, Bloq performs a single symbolic elimination in
which every row carries an **activation guard** $a(\chi)$ and every matrix entry
is a Boolean function $f(\chi)$ represented as a shared reduced ordered binary
decision diagram (ROBDD):

1. **Guarded local rows:** Variant-dependent blocks emit each distinct local
   row once, guarded by the disjunction of the branch conditions producing it.
2. **Disjoint pivot partitioning:** For constraint $c$, candidate row $r_i$
   receives pivot guard $g_i(\chi) = a_i(\chi) \land c(r_i)(\chi) \land \bigwedge_{j < i} \neg g_j(\chi)$,
   forming the partitioned pivot $p = \bigoplus_i g_i(\chi)\,r_i$.
3. **Residual activation and guarded row update:** Each candidate updates its
   activation to $a'_i(\chi) = a_i(\chi) \land \neg g_i(\chi)$ (dropping rows
   with $a'_i \equiv 0$) and updates its vector via
   $r'_i \leftarrow r_i \oplus (a'_i(\chi) \land c(r_i)(\chi))\,p$.

Pointwise soundness holds across all reachable valuations: evaluating active
rows at any reachable $\chi$ spans the exact correlation space of the concrete
graph selected by $\chi$ (even when subspace rank varies with $\chi$). Guards
track **Boolean control reachability** from source expressions, independent of
quantum Born probabilities.

### Selective caps and certified native $T$-readout gauges

At a selective cap measuring basis $B(\chi) = (B_x(\chi), B_z(\chi))$, any valid
surface must commute with $B(\chi)$ on the incident leg $e$:

$$
B_z(\chi)\,x_e \oplus B_x(\chi)\,z_e = 0.
$$

For an `XY` cap with selector $b$ (`true` $\to X$, `false` $\to Y$), this yields
$(1 \oplus b)\,x_e \oplus z_e = 0$. Keeping guarded rows prevents unphysical
cross-branch mixing (multiplying an $X$-arm stabilizer by a $Y$-arm stabilizer
would produce $Z_e$, which commutes with neither arm).

**Certified native $T$-readout gauges.** Common $T$-teleportation gadgets—including
canonical `XY`/`YX` caps, dual `YZ`/`ZY` caps (with $HYH = -Y$ sign restoration),
lateral-Hadamard seams, transported intermediaries (`memory`, `walk`, `rotate`),
and prepared-`Y` fork (`XZ`/`ZX`) layouts—satisfy local spider invariants that
allow Bloq to solve causal waves in an unguarded $\mathbb{F}_2$ reference gauge
fixed to the cap's canonical **true-arm basis** ($X$ for `XY`/`XZ`, $Y$ for
`YZ`). The reference coordinate inherits the selector's causal availability
epoch, and accepted witnesses lift analytically back to the full selective
relation before physical binding. Layouts outside these certified local
invariants fall back automatically to general ROBDD-guarded elimination without
resetting resource budgets.

## Step 3: Causal readouts

To resolve each named measurement $m_i$ (`m_i = measure target`), Bloq appends a
**named projection coordinate** $n_{m_i}$ recording each row's target-axis
support. A surface $w$ is an admissible readout witness for $m_i$ at a causal
wave with already-resolved measurement set $K$ if and only if:

1. **Named projection:** $n_{m_i}(w) = 1$, and $n_{m_j}(w) = 0$ for all
   unresolved $m_j \notin K \cup \{m_i\}$.
2. **Live-output closure:** $w$ carries identity support ($I$) on every ordinary
   live output port, and at most $Z$ support ($I$ or $Z$) on the retained output
   of any live `Multiplex` port, across all reachable choices. (An observable
   with nontrivial support on an unmeasured live output conflates measurement
   faults with output data faults and cannot be decoded in isolation.)
3. **Causal availability:** All ROBDD guards and coefficients of $w$ depend only
   on variables in $K$, and $w$ avoids unresolved structural branch geometry.
   For each `feedback` action whose condition is unresolved given $K$, the
   mod-2 sum of symplectic overlaps of $w$ with all targets of that action
   must be zero. An even number of anticommuting targets within one action
   cancel in pairs.
4. **Universal activation:** $a_w(\chi) = 1$ on all reachable control valuations.

Source validation, `ActionDag` analysis, `stabilizers()`, and compilation
enforce these four conditions on the same guarded relation, rejecting
unclosable or acausal readouts (`UnavailableControlParity`) prior to physical
circuit synthesis.

### Wave progression and earliest-witness tie-breaking

Causal planning iterates in waves, releasing availability pivots monotonically
as newly accepted readouts enter $K$ without restarting elimination. Because
unnamed merges and later terminal caps carry no $n_m$ coordinate, multiple
admissible witnesses can differ by closed surfaces (for instance, a named merge
followed by a second unnamed merge on the same patches). Bloq prefers earlier
witnesses under conservative completion weights across reachable choices
(without claiming independent per-branch schedule optimality) by ordering
columns latest-completion-time first:

- Physical columns carry their layer epoch, raised by touched branch guards and
  anticommuting feedback conditions; learned named coordinates carry the
  completion epoch of their own readout.
- **Equal-layer tie-breaking:** Within the same completion layer, elimination
  eliminates **already-learned named coordinates before physical columns** (then
  breaks remaining ties by spatial extent). If an earlier wave learned
  $a = p \oplus q$ and a same-layer readout satisfies $b = p \oplus r = a \oplus q \oplus r$,
  preferring physical elimination over $a$ would retain unnecessary physical
  support on an unrelated reused patch, whereas prioritizing learned names
  isolates each readout's physical footprint cleanly.

### Decoder-corrected readout value

Each accepted witness $w_i$ lowers to the decoder-corrected logical value

$$
\operatorname{corrected}(m_i)
= \operatorname{parity}(w_i)
\oplus \bigoplus_{j \prec i} L_{ij}\,\operatorname{corrected}(m_j)
\oplus \operatorname{feedback}(w_i)
\oplus \widehat{\delta}_i,
$$

where $L_{ij} = n_{m_j}(w_i)$ folds **corrected** earlier values (never raw
records, so corrected single-measurement faults do not corrupt downstream branch
selection) and $\widehat{\delta}_i$ is the decoder's flip prediction for $w_i$.

## Step 4: Echelon output Pauli frames

Once all named measurements are resolved, Bloq derives output Pauli-frame
equations and residual closed observables:

1. Eliminate all named coordinates $n_m$ and impose all selective-cap
   commutation constraints.
2. Pivot sequentially on each surviving output port's $(x, z)$ legs ($X$ support
   on an output leg determines its $Z$-frame bit; $Z$ support determines its
   $X$-frame bit; `Multiplex` retained outputs pivot only on $X$).
3. Normalize input operators against zero-output rows (preserving `T` resource
   legs and `Multiplex` $Z$ correlations) while keeping output equations in
   **unit upper-triangular echelon form**: references to later output legs lower
   to classical back-substitution rather than inline ROBDD expansion, preventing
   exponential Boolean blowup, with optional sparsity shortening
   ($r_i \leftarrow r_i \oplus g\,r_j$ for $j > i$) preserving expanded
   `frame_x` / `frame_z` values identically.
4. Any remaining zero-output rows form **closed logical observables** (memory
   and stability checks). Physical syndrome **detectors** are not planned here;
   they arise from composing block-template stabilizer flows during
   [compilation](compilation.md).

## Module composition

For hierarchical `BlockGraph`s, Bloq solves correlation spaces bottom-up. Each
module definition eliminates its internal seams once while leaving external
`Port` half-edges open; compatible instances (identical ordered tensor and seam
equations up to column and Boolean-variable renaming, such as pure translations)
reuse this factored relation directly while keeping distinct physical instance
ownership and record namespaces. `ModuleSummary` exposes the signed boundary
certificate from the same solved relation without re-eliminating internal seams.
