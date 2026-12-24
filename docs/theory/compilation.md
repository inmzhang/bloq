# Compilation Pipeline

Compilation lowers a `BlockGraph` (flat or hierarchical) at an odd code distance
$d \in [3, 255]$ into a self-contained [Bloq IR](../backends/ir.md) program.
Logical correlation planning and physical circuit-template synthesis meet at
observable gateways, leaving static Stim emission and dynamic VM execution to
downstream backends.

::::{md-tab-set}
:::{md-tab-item} Python
```python
import bloq

graph = bloq.GalleryItem.CNOT.load()
program = bloq.compile(graph, distance=3)
program.save("cnot.bloqir")
```
:::
:::{md-tab-item} Rust
```rust
use bloq::prelude::*;

fn main() -> Result {
    let graph = GalleryItem::CNOT.build();
    let program = compile(&graph, 3)?;
    std::fs::write("cnot.bloqir", program.to_text())?;
    Ok(())
}
```
:::
:::{md-tab-item} CLI
```sh
bloq compile --gallery cnot -d 3 --backend ir-text -o cnot.bloqir
```
:::
::::

## Pipeline overview

```{mermaid}
flowchart LR
  src["BlockGraph"] --> val["1. Validation"]
  val --> cert["2. Certification"]
  cert --> corr["3. Correlations"]
  corr --> place["4. Placement"]
  place --> tmpl["5. Templates & Flows"]
  tmpl --> read["6. Readout Lowering"]
  read --> fin["7. Finalization"]
  fin --> ir["Bloq IR (v2)"]
```

| Stage | Distance-dependent? | Responsibility | Output |
| --- | :---: | --- | --- |
| **1. Validation** | No | Check face compatibility, interface wiring, `ActionDag` acyclicity, and expanded size caps | Validated hierarchy |
| **2. Certification** | No | Certify child module readout closure bottom-up and link qualified instance namespaces | Certified linked definitions |
| **3. Correlations** | No | Solve guarded correlation space, causal readout waves, and echelon output Pauli frames | `GuardedReadoutPlan` |
| **4. Placement** | Yes | Assign physical $(2d+2)$ grid coordinates, CNOT/wall clocks, `T` spill cells, and `Port` expansions | Scheduled local physical cases |
| **5. Templates & Flows** | Yes | Synthesize cached `LoweringTemplate`s, place instances, and compose cross-block detectors | Placed quantum nodes & detector bundles |
| **6. Readout Lowering** | Yes | Bind planned surfaces through template gateways into `Observable`, `ReadoutRecipe`, and `Compute` nodes | Quantum-classical dependency graph |
| **7. Finalization** | Yes | Enforce live-qubit occupancy ordering, optimize classical DAG, and verify spatial layout | Assembled `Bloq` program |

Stages 1–3 depend solely on logical spacetime topology; stages 4–7 scale with
code distance $d$.

## 1. Validation

Structural validation verifies pipe face matching, `Port`/`T`/cap degree rules,
module quantum/classical interface arity and resource tags, action target
validity, and `ActionDag` acyclicity. Expanded block, instance, and cell counts
are computed analytically across the module DAG prior to expansion so
exponentially nested hierarchies exceeding `ModuleCertificationLimits` fail
immediately without allocating physical memory.

## 2. Module certification

When compiling via a reusable `CompileContext`, Bloq first checks its compiled
artifact cache by configuration and canonical BLOG source (one-shot `compile`
bypasses artifact caching). On a cache miss, hierarchical graphs are certified
bottom-up:

1. **Factored relation reuse:** Definitions matching a cached local declaration,
   certification budget, and ordered child fingerprints reuse solved internal
   seam relations.
2. **Namespace linking:** Parents transform child placements, qualify action and
   record paths, and elide pure identity wrappers.
3. **Boundary closure check:** Every child definition's named readouts must
   close before its own live outputs, and the linked root is re-verified after
   parent connections fuse seams.

## 3. Guarded correlation planning

Bloq constructs the ROBDD-guarded topology—tracking Boolean control reachability
so mutually exclusive or correlated selectors (such as $a$ and $\neg a$) are
never expanded into unreachable joint assignments—and runs compositional seam
elimination, causal wave readout selection, and upper-triangular output-frame
derivation (see [Correlation Surfaces](correlation-surfaces.md)). Later stages
consume the resulting readout and frame recipes without revisiting the
stabilizer space.

## 4. Physical placement and scheduling

Placement maps distinct local neighborhood cases onto the physical doubled
lattice (offset $(2d+2)(x, y)$, with checked integer overflow) without
enumerating $2^s$ global branch combinations:

- **Component CNOT and domain-wall schedules:** Spatially connected blocks in a
  layer share a unified syndrome-extraction schedule (4, 5, or 6 entangling
  slots depending on junctions, spatial Hadamard walls, and planar-rotation
  displacements; see [Circuit Constructions](../circuit-constructions.md)).
  Spatial Hadamard rings within a single $z$ layer are rejected
  (`SpatialHadamardRing`).
- **Coalesced walks:** Adjacent `walk` blocks on the same layer sharing a
  displacement vector merge tick-by-tick into one quantum node while keeping
  distinct measurement record ownership.
- **T-cultivation spill reservation:** `T` escape spill footprints are reserved
  against the union of all reachable branch alternatives, prioritizing columns
  without earlier live outputs and earliest factory start times.
- **Port expansion:** Spatial `Port`s expand into an inferred single-layer
  interface cube (or attach at a planar-rotation corner) with an ideal temporal
  stabilizer MPP boundary; reversed temporal `Port`s allocate private simulator
  qubits with `IdealPortAdapter` provenance.

## 5. Templates, split walls, and detector composition

For each distinct block signature (kind, round count, effective connectivity,
boundary bases, slot schedule, and `T` surgery side), worker threads synthesize
one compiler-internal **`LoweringTemplate`** combining:

- a physical circuit on template-relative coordinates (with spatial-Hadamard
  link byproducts folded into parities and live-qubit `CPAULI` ops);
- internal template detectors, `REPEAT` loop-carried detector states, and `T`
  postselection `restarts`;
- open **boundary flows** for cross-block composition; and
- an **observable gateway** mapping local Pauli boundary patterns to
  template-local measurement records and reference offsets.

Once Stage 6 consumes the observable gateway, the persisted IR **`Template`**
(`BloqTemplate`) retains only the circuit, detectors, loop states, restarts, and
boundary flows. Template IDs are assigned deterministically in lowering order
regardless of worker thread completion timing.

### Split spatial walls and guarded flow retirement

When an unguarded spatial-Hadamard wall component branches into distinct live
outgoing seams (for example, one patch entering an adaptive wait while its
neighbor continues independently), lowering inserts a shared one-round closing
extraction node (`MemoryPadding` provenance) to establish the split patches'
independent boundary syndromes before cancellable waits diverge. At destructive
readout boundaries, the guarded flow engine retires latent wall parities while
preserving surviving signed stabilizer products. Repeated cross-instance
detector patterns are deduplicated into the shared detector-bundle pool.

## 6. Readout lowering and Clifford proxies

For each planned readout, output-frame axis, and closed logical observable,
lowering evaluates local Pauli support on touched instances and queries their
template gateways to emit:

- **Indexed observables** (carrying one decoder query with corrected and flip
  outputs), reusable unindexed observable fragments joined via ordered
  composition edges, and deduplicated readout-recipe pool entries;
- **Readout and feedback fold edges** propagating earlier corrected measurements
  and anticommuting Pauli feedback;
- **Boolean compute and shot-discard nodes**, guarded quantum instance
  memberships, and repeat-until-success regions for native `T` cultivation.

When compiling a **Clifford distance proxy** (`compile_clifford_proxy` /
`--clifford-proxy`), Bloq certifies the full guarded source, restricts its
signed relation to a jointly reachable selective-cap pin vector (ordered by
expanded `(z, x, y)` coordinates; structural branches require explicit
projection), replaces `T` blocks with ideal stabilizer input ports, and retains
temporal-Hadamard and spatial-wall gateway reference offsets on its frame
observables.

## 7. Finalization and live-qubit protection

Finalization binds logical input/output cuts, inserts occupancy `Order` edges,
simplifies the classical `Compute`/fragment DAG (preserving guards, selectors,
retry roots, and fold roles), and checks same-layer physical qubit layout
disjointness. (Routine `compile` executes these stage-specific checks directly;
pass `validate=True` in Python or call `CompileContext::compile_and_validate` /
`Bloq::validate` to run the separate whole-program IR audit.)

Crucially, boundary flows identify physical qubits holding **live quantum
state** across unresolved readouts, selectors, or output frames (respecting
padded columns, quantum-edge guards, and unconditional same-seam temporal
Hadamard overlaps). Whole patch lifetimes may order sequentially, but any causal
dependency that forces a new allocation onto qubits inside an unfinished live
patch lifetime fails compilation with `CompileError::LiveQubitReuse` (or
`ConditionalRegionLivenessUnsupported` when conditional region occupancy cannot
be summarized soundly). The compiler never drops liveness edges to force a
schedule.

For planner and template-cache profiling commands, see
[Benchmarking](../development/benchmarks.md).
