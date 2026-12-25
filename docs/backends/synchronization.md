# Synchronization

[Bloq IR](ir.md) specifies partial-order causal and occupancy dependencies rather
than fixed wall-clock timestamps. On physical quantum hardware, patches arrive
asynchronously—magic-state cultivation succeeds after a stochastic number of
attempts, and syndrome decoders require finite classical latency to return
corrected bits. **Synchronization** determines how long live patches wait at
joins or adaptive boundaries and how QEC protects them during those waits.

```{mermaid}
flowchart LR
  acc["Accepted T factory"] --> join["Multi-patch join or selective cap"]
  inp["Input patch ready"] --> qec["QEC memory rounds / sub-round idle"]
  qec --> join
  meas["Upstream measurements"] --> dec["Decoded selector / frame ready"]
  dec --> join
```

## Static versus dynamic controller models

| Hardware controller model | Synchronization strategy | Bloq mechanism |
| --- | --- | --- |
| **Static schedule** (fixed instruction tape, no runtime wait loops) | Pre-allocate worst-case or calibrated fixed QEC round counts on waiting seams | Transactional Bloq IR memory-round insertion (`insert_memory_rounds*`) |
| **Dynamic runtime** (readiness polling and conditional QEC loops) | Loop QEC rounds dynamically until partners/decoders settle; pad sub-round residuals with physical idle | `PipePadding` metadata consumed at runtime (emulated in [Bloq VM](vm.md) and [THTH](thth.md)) |

## Seam padding templates and eligibility

During compilation, eligible temporal pipes inside a `QuantumEdge` record two
boundary-matched memory templates (`PipePadding`): a single-round template
(`one`) and a parameterized `REPEAT` template (`loop`):

```text
n1 -> n2 quantum (1,0,1)>(1,0,2) padding offset (8,0) one t8 loop t9
```

Padding metadata is optional per pipe, and inserting memory rounds on a
multi-pipe `QuantumEdge` requires every constituent pipe on that seam to carry
`PipePadding`. Because these templates and their boundary flows reside inside
the IR's `BloqTemplatePool` (`BloqTemplate` in Rust, `Template` in Python),
downstream tools (and moment-aligned Stim emission across temporal Hadamards)
can splice arbitrary QEC wait rounds into a loaded `.bloqir` or `.bloq` artifact
without recompiling the source `BlockGraph`.

Inserting $r$ rounds splits the target seam with a new `QuantumNode` carrying
`NodeProvenance::MemoryPadding { rounds: r }` and recomposes stabilizer
detectors across both resulting seams (expanding concrete detector owners so
syndrome chains remain complete). All edits are transactional: any invalid
target leaves the `Bloq` program unmodified.

(edit-apis)=
### Edit APIs

Python provides direct methods for edge, post-tail, and atomic batch insertions;
Rust unifies single and batch targets through `MemoryRoundTarget`:

| Operation | Python (`bloq.Bloq`) | Rust (`bloq::ir::Bloq`) |
| --- | --- | --- |
| Pad one `Quantum` seam | `insert_memory_rounds(from_id, to_id, rounds, path=...)` | `insert_memory_rounds(MemoryRoundTarget::Edge { path, from, to }, rounds)` |
| Pad after a region's terminal quantum node | `insert_memory_rounds_after(node_id, rounds, path=...)` | `insert_memory_rounds(MemoryRoundTarget::After { path, node }, rounds)` |
| Pad multiple targets atomically | `insert_memory_rounds_batch(targets, rounds)` | `insert_memory_rounds_batch(&targets, rounds)` |

Target discovery pairs naturally with IR structural queries: `selection_seams()`
identifies seams preceding guarded caps/branches, `regions_of()` plus
`quantum_tail()` locates `RepeatUntilSuccess` factory exits, and
`node_by_block(pos)` locates source-block placements.

## Examples

### Fixed seam padding on a static CNOT

Insert four memory rounds onto the first quantum seam of `CNOT`:

::::{md-tab-set}
:::{md-tab-item} Python
```python
import bloq

program = bloq.compile(bloq.GalleryItem.CNOT.load(), distance=3)
seam = next(
    (edge.source, edge.target)
    for edge in program.edges()
    if isinstance(edge.edge, bloq.ir.BloqEdge.Quantum)
)
padding = program.insert_memory_rounds(*seam, rounds=4)
program.validate()
print(program.node(padding).provenance)  # NodeProvenance.MemoryPadding(rounds=4)
```
:::
:::{md-tab-item} Rust
```rust
use bloq::ir::{BloqNodeId, LevelPath, MemoryRoundTarget};
use bloq::prelude::*;

fn main() -> Result {
    let mut program = compile(&GalleryItem::CNOT.build(), 3)?;
    let target = MemoryRoundTarget::Edge {
        path: LevelPath::default(),
        from: BloqNodeId(0),
        to: BloqNodeId(1),
    };
    let padding = program.insert_memory_rounds(target, 4)?;
    program.validate()?;
    println!("inserted {padding:?}");
    Ok(())
}
```
:::
::::

### Reserving decoder-latency holds on an adaptive $T$ gate

On controllers without dynamic wait loops, an atomic batch edit can reserve
10 memory rounds both before the `XY` selective cap (while `mzz` decodes) and
at the exit of the `RepeatUntilSuccess` cultivation body (while GAP acceptance
decodes):

```python
import bloq
from bloq.ir import MemoryRoundTarget, RegionKind

ir = bloq.compile(bloq.GalleryItem.T_GATE.load(), distance=3)
padded = bloq.Bloq.from_binary(ir.to_binary())
targets = [
    MemoryRoundTarget.Edge(source, target)
    for source, target in padded.selection_seams()
]
for region in padded.regions_of(RegionKind.RepeatUntilSuccess):
    if region.path:
        continue
    path = region.path + [(region.node, "body")]
    tail = padded.level_at(path).quantum_tail()
    targets.append(MemoryRoundTarget.After(tail, path=path))
padded.insert_memory_rounds_batch(targets, rounds=10)
padded.validate()
```

See [Emulate Hardware Synchronization](thth.md) for dynamic causal waiting on a
multi-stage $T$–$H$–$T$–$H$ sequence.
