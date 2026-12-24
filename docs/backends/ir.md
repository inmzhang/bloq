# Bloq IR

**Bloq IR** (`Bloq`, format version 2) is the self-contained physical-program
representation produced by compilation and consumed by circuit emitters,
simulators, and hardware backends without retaining the source `BlockGraph`.

## Structural overview

To scale to large modular computations without duplicating circuit definitions,
Bloq IR references three immutable program-wide pools from a hierarchical
dependency DAG (for example, a 128-bit controlled adder at $d = 3$ represents
11,372 quantum nodes over 90 shared circuit templates):

```{mermaid}
flowchart LR
  pool["BloqTemplatePool<br/>circuits + loop states + flows"] --> q["Quantum nodes<br/>placed instances + guards"]
  bundles["DetectorBundlePool<br/>parameterized cross-checks"] --> q
  q -->|Order| c["Classical nodes<br/>Observable / Compute / Discard"]
  recipes["RecipePool<br/>shared measurements + operators"] --> c
  c -->|Value / Compose| c2["Classical nodes"]
  c2 -->|Value guard| q2["Quantum nodes"]
  q -->|Quantum| q2
```

Execution order is defined solely by directed edges (`Quantum`, `Value`,
`Compose`, `Order`); numeric node IDs and qubit coordinates carry no implicit
timing.

| Repetition construct | Bloq IR representation |
| --- | --- |
| Deterministic syndrome loops | Named `REPEAT` bodies inside a `Template` with loop-carried detector state |
| Stochastic magic-state retries | Nested `RepeatUntilSuccess` (`RegionNode`) with an explicit Boolean restart predicate |

## Semantic model

### Program components

| Component | Role |
| --- | --- |
| `metadata` | Typed key–value attributes (`bloq_compile.code_distance`, `bloq_compile.convention`, optional proxy seed) |
| `BloqTemplatePool` (`TemplateId`; `BloqTemplate` in Rust, `Template` in Python) | Relative-coordinate physical circuits, internal detectors, `REPEAT` loop states, `restarts`, and open `boundary_flows` |
| `DetectorBundlePool` (`DetectorBundleId`) | Parameterized cross-instance detector tables bound to concrete `TemplateInstanceId`s at each use |
| `RecipePool` (`RecipeId`) | Deduplicated lists of concrete instance measurements and boundary Pauli operators |
| `logical_inputs` / `logical_outputs` | Logical X/Z Pauli strings anchored to owning `TemplateInstanceId`s (including `IdealPortAdapter` boundaries) |
| Hierarchical `SubGraph`s | Top-level dependency DAG and nested `RepeatUntilSuccess` region bodies |

(pauli-byproducts)=
### Templates, instances, and domain-wall byproducts

Each `TemplateInstance` (`i0`, `i1`, …) places a `Template` (`t0`, `t1`, …) at a
2D lattice offset and owns a distinct measurement record namespace (`i3:m2`
addresses local measurement `m2` of instance `i3`).

Spatial-Hadamard link-measurement byproducts are resolved inside templates prior
to IR emission: if link measurement `m4` toggles measurement `m7`, affected
detector parities, loop states, boundary flows, and observables store `m4*m7`,
while live data qubits execute zero-tick conditional Paulis
(`CPAULI Z[m4]@(x,y)`, exposed in Python as `CircuitOp.ConditionalPauli`).

### Nodes, provenance, and `RepeatUntilSuccess` polarity

Node IDs (`BloqNodeId`) are scoped **locally to each `SubGraph` level**; cross-level
addresses pair a `LevelPath` (sequence of `(region_node, body)` hops) with the
local `BloqNodeId`.

| `BloqNodeKind` | Variants | Semantics |
| --- | --- | --- |
| `Quantum` | — | Placed instances, inline cross-instance detectors, `DetectorBundleUse`s, `restarts`, `QuantumGuard`s, and optional multi-layer `QuantumTimeline` round boundaries |
| `Classical` | `Observable` | Indexed readout (1 decoder query yielding `Corrected` and `Flip`) or unindexed reusable fragment |
| | `Compute` | Pure Boolean expression (`ClassicalExpr`) over numbered `Value` input slots |
| | `Discard` | Rejects the shot when its Boolean input evaluates to `true` |
| `Region` | `RepeatUntilSuccess` | Executes `body` repeatedly while its restart slot evaluates to **`true`** (or an internal physical `restart` parity fires), committing and exporting records only on the attempt where the restart predicate evaluates to **`false`** |

Every node carries a `NodeProvenance`: `BlockComponent`, `TemporalPipe`,
`SpatialPortSubstitution`, `MemoryPadding` (emitted both by post-compile seam
edits and by compiler split-wall seam closures), `Generator`, `Action`,
`BranchSelector`, `OutputFrame`, or `None` (for synthetic helper nodes).

### Guards and conditional activation

Compound Boolean expressions are evaluated by upstream `Compute` nodes:

- **`QuantumNode.guards` (`QuantumGuard`):** References a numbered `Value` input
  slot and conditionally includes the listed instances, bundle uses, and
  detector/restart parity terms when that slot is `true` (omitted instances
  execute no gates and allocate no runtime records; guarded parity terms XOR
  into a shared detector or restart check only when their guard holds). Members
  absent from all guards execute unconditionally.
- **Classical and region `activation` (`when v<slot>`):** References a `Value`
  input slot. When `true`, evaluates the node or `RepeatUntilSuccess` region
  normally; when `false`, short-circuits to `0` with empty boundary bindings
  without reading records, querying a decoder, or triggering `Discard`.
  Activation gates evaluation and is never XORed into a parity.
- **`RepeatUntilSuccess` restart predicate:** Evaluates a region `Value` input
  slot, a body-local `restart_source` node, or a constant Boolean literal.
- **`QuantumEdge` guard:** Stores an optional `ValueRef` directly to mark a
  conditional patch continuation into or out of a guarded alternative.

### Edges and deterministic observable evaluation

| `BloqEdge` | Payload | Semantics |
| --- | --- | --- |
| `Quantum` | `TemporalPipe` seams, optional `PipePadding` (`one`, `loop`), optional guard | Patch handoff across stages |
| `Value` | Target `slot`, `ObservableOutput` (`Corrected` or `Flip`), `ValueRole` | Classical Boolean dataflow |
| `Compose` | Target `slot`, `ValueRole` | Folds an `Observable` fragment's raw measurement parity and boundary operators into a parent `Observable` (without a second decoder query) |
| `Order` | — | Causal or qubit-occupancy ordering constraint |

Because boundary Pauli operators do not commute ($XZX = -Z \ne ZXX = +Z$),
every `Observable` evaluates its local and composed terms in a strict canonical
order:

1. Inline `measurements` and `operators` on the node;
2. Referenced `RecipeId`s in their listed sequence (under the consumer's
   activation);
3. Incoming `Compose` edges in **ascending `slot` order**.

Measurement bits accumulate by XOR; Pauli operators multiply in sequence with
exact phase tracking.

(bloq-ir-format)=
## Serialization codecs (`.bloqir` and `.bloq`)

| Codec | Extension | Header | Purpose |
| --- | --- | --- | --- |
| Text IR | `.bloqir` | `BLOQIR 2` | Human-readable inspection, version control diffs, and line-numbered diagnostics |
| Binary IR | `.bloq` | `BLOQ\x02` (5 bytes) | Compact lossless program exchange |

Both decoders accept **version 2 exclusively** and reject version 1 artifacts
with a version-mismatch error; recompile from `BLOG` source to migrate older
artifacts. Codec loaders validate graph-level syntactic structure (such as
missing node endpoints on edges or duplicate node/instance IDs) without checking
cross-pool semantic rules (such as `RecipeId` bounds under WF-6); invoke
`validate()` explicitly on external or edited programs.

### Text IR anatomy

Excerpts below come from the compiled distance-3
{download}`logical T gate (quickstart-t.bloqir) <../examples/quickstart-t.bloqir>`:

```text
BLOQIR 2
metadata bloq_compile.code_distance u64 3
metadata bloq_compile.convention string fixed-bulk
logical-input (0,0,0) instance i2 x X(1,3)*X(3,3)*X(5,3) z Z(3,1)*Z(3,3)*Z(3,5)

template t9 {
  circuit {
    R (2,0) (4,2) (2,4) (4,6)
    ...
    REPEAT 2 b1
  }
  body b1 { ... }
  detector body(b1) m8*s0 @ (2,0)
  loop(b1,s0) init m0 next m8
  flow Z(1,1)*Z(3,1) -> _ meas m0 center (2,0)
}

bundle b0 owners t2 t3 {
  detector o0:m0*o1:m0 @ (2,0)
}

recipe r5 {
  measurements i1:m15*i1:m39*i1:m41*i1:m49*i1:m51
}
```

Inside `graph { ... }`, `n4 rus in0 source n4` repeats `body` while body-local
`n4` (`in0 | in1` over `Flip` outputs of body-local `n2` and `n3`) is `true`.
In the outer graph, `n2` guards the `X` and `Y` cap instances `i5` and `i6`,
and `n8` (`Observable 2`, `mzz`) combines 8 inline measurements with
`recipes r0 r1 r5`.

```text
  n2 quantum {
    instance i5 t5 @ (8,0)
    instance i6 t6 @ (8,0)
    use b3 i4 i5 @ (8,0)
    use b4 i4 i6 @ (8,0)
    guard 0 i5 b0
    guard 1 i6 b1
    from blocks (1,0,2)
  }
  n8 observable 2 measurements i3:m1*i3:m2*i3:m4*i3:m5*i4:m0*i4:m1*i4:m3*i4:m4 recipes r0 r1 r5 from action 0
  n9 observable fragment recipes r5 when v1
  n12 observable 3 measurements i1:m0*i1:m2*i1:m53*i1:m54*i3:m31 from generator 3
  n13 compute in0 from frame z (0,0,2)
  n1 -> n2 quantum (1,0,1)>(1,0,2) padding offset (8,0) one t8 loop t9
  n9 -> n12 compose 2
```

### Codec round-trip

::::{md-tab-set}
:::{md-tab-item} Python
```{literalinclude} ../examples/ir_roundtrip.py
:language: python
:start-after: "# [example-start]"
:end-before: "# [example-end]"
```
:::
:::{md-tab-item} Rust
```{literalinclude} ../examples/rust/ir_roundtrip.rs
:language: rust
:start-after: "// [example-start]"
:end-before: "// [example-end]"
:dedent: 4
```
:::
::::

## Inspection, query, and transformation APIs

Python methods on `bloq.Bloq` mirror Rust methods on `bloq::ir::Bloq` (see
[Python API](../api/python.rst) and [Rust API](../api/rust.md)).

### Traversal and shared recipes

| Category | Methods |
| --- | --- |
| Structural counts | `node_count`, `edge_count`, `quantum_node_count`, `qubit_count`, `measurement_count`, `recipe_count`, `stats()` |
| Single-level DAG | `nodes()`, `node(id)`, `quantum_nodes()`, `edges()`, `incoming(id)`, `outgoing(id)` |
| Multi-level walk | `walk()`, `levels()`, `level_at(path)` |
| Dataflow & order | `value_inputs(id)`, `data_inputs(id)`, `value_consumers(id)`, `has_path(a, b)`, `deterministic_emit_order()` |
| Pools & layout | `template(id)`, `detector_bundle(id)`, `recipe(id)`, `node_qubits(id)`, `sorted_layout_coords()` |

In Python, `ClassicalNode.Observable.measurements` and `.operators` list inline
terms, while `.recipes` lists `RecipeId`s resolved via `program.recipe(id)` (in
Rust, `readout_measurements` and `readout_operators` iterate inline and recipe
terms together). `walk()` pairs each `BloqNodeId` with its enclosing `path`:

```python
import bloq

program = bloq.compile(bloq.GalleryItem.T_GATE.load(), distance=3)
for entry in program.walk():
    kind = entry.node.kind
    if isinstance(kind, bloq.ir.BloqNodeKind.Classical):
        print(entry.path, entry.id, kind.node)
```

```{literalinclude} ../examples/ir_walk.txt
:language: text
```

### Structural queries

| Query | Return / failure behavior |
| --- | --- |
| `output_frames()` | `FramePair(port, x, z)` per output Port; raises `BloqError` (`StructureError`) if malformed |
| `logical_outputs()` | `LogicalOutput` descriptors binding X/Z operators to owning instances |
| `selection_seams()` | Top-level `(source, target)` quantum seams feeding guarded alternatives (does not by itself certify `PipePadding` eligibility) |
| `regions_of(RegionKind.RepeatUntilSuccess)` | Matching `RegionRef`s across all levels (returns `[]` when none exist) |
| `quantum_tail()` | Unique terminal quantum node of a level; raises `BloqError` if zero or multiple tails exist |
| `node_by_block(pos)` | Top-level `BloqNodeId` owning source coordinate `pos`, or `None` if absent |
| `stable_key_map()` | Top-level provenance-derived `NodeKey` mapping stable across recompilations (omits provenance-free `None` nodes and assigns level-local ordinals) |

### Classical resolution under pinned outcomes

`resolve_classical(node, ...)` folds the classical dataflow behind `node` into
its flat measurement parity, constant sign, and referenced observable indices.
Unconditional readouts resolve directly, whereas nodes downstream of a selective
branch require fixing either uniform leaf `pins` (`True`/`False`) or explicit
`forced_observables={obs_idx: bit}` (numeric node IDs below refer to the
distance-3 `T_GATE` artifact above):

```python
# Node 8 is unconditional Observable 2 (mzz: 8 inline + 5 recipe r5 measurements):
res_mzz = program.resolve_classical(8)
# <ClassicalResolution measurements=13 sign=False observables=[2]>

# Output frame Z (node 13) depends on selective choice mzz (Observable 2):
frame = program.output_frames()[0]
res_false = program.resolve_classical(frame.z, forced_observables={2: False})
# <ClassicalResolution measurements=8 sign=False observables=[3]>
res_true = program.resolve_classical(frame.z, forced_observables={2: True})
# <ClassicalResolution measurements=15 sign=False observables=[3]>
```

### Transactional edits, validation, and SVG export

- **Specialization and padding:** `pin_membership({selector: bit})`,
  `has_conditional_membership()`, `insert_memory_rounds*` (see
  [Synchronization](synchronization.md)), `set_template_repetitions(tid, n)`,
  and `flatten()` (unrolling all `REPEAT` loops while preserving isolation
  ticks). Failed mutations leave `Bloq` untouched.
- **Validation and rendering:** `validate()` executes the complete semantic
  well-formedness audit; `emission_plan(node)` materializes a node's merged
  local circuit; and `to_svg(include_classical=True)` renders the nested
  dependency DAG as a standalone SVG.

## Backend consumer obligations

1. **Loop and retry scoping:** Preserve `REPEAT` loop-carried detector registers
   and discard measurement records from rejected `RepeatUntilSuccess` attempts
   (repeating while the restart predicate is `true`).
2. **Exact readout expansion:** Expand inline terms, listed `RecipeId`s, and
   ascending-slot `Compose` fragments in canonical order without adding a
   second decoder flip to `Compose` children; skip record reads and boundary
   bindings when `activation` is `false`.
3. **Strict operand readiness:** Wait for all declared `ClassicalExpr` input
   slots (including unselected `Select` arms) before evaluation.
4. **Instance-qualified boundaries:** Identify logical outputs by their owning
   `TemplateInstanceId` and `FramePair`, never by physical qubit coordinate
   coincidence alone.
