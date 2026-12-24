# Controlled Addition

The `three_bit_adder` gallery architecture composes six reusable arithmetic
definitions into a coherent three-bit controlled ripple-carry adder,
demonstrating hierarchical quantum seam fusion, backward classical phase
bindings, structural CZ correction branches, and typed external $|CCZ\rangle$
resource ports.[^low26-adder]

## Unitary specification and boundary contract

For control qubit $q$ and little-endian three-bit quantum registers
$i = (i_0, i_1, i_2)$ and $t = (t_0, t_1, t_2)$, the frame-corrected logical
isometry implements

$$
|q\rangle |i\rangle |t\rangle \longmapsto |q\rangle |i\rangle |(t + q\,i) \bmod 8\rangle,
$$

preserving phase coherence across arbitrary superpositions of $(q, i, t)$.

| Interface group | Declared ports | Semantics |
| --- | --- | --- |
| Control wire | `q_in`, `q_out` (`data`) | Preserved single-qubit control |
| Addend register | `i0_in`…`i2_in`, `i0_out`…`i2_out` (`data`) | Preserved little-endian addend |
| Target / sum register | `t0_in`…`t2_in`, `s0_out`…`s2_out` (`data`) | In-place modular sum |
| Magic-state inputs | `bit{0,1,2}_and_ccz_{0,1,2}`, `bit{0,1}_maj_ccz_{0,1,2}` (`ccz`) | Fifteen input ports grouped into five $\mathrm{CCZ}\lvert +\rangle^{\otimes 3}$ triples |
| Classical outputs | `raw_erase_0`, `raw_erase_1`, `raw_erase_2` | Exported uncomputation readouts |

:::{important}
Resource annotations (`ccz`) validate port wiring without synthesizing magic
states. Physical verification in [Bloq VM](../backends/vm.md) must inject
$\mathrm{CCZ}|+\rangle^{\otimes 3}$ across each triple via input preparation
hooks.
:::

::::{md-tab-set}
:::{md-tab-item} Block graph
```{bloq-view} three_bit_adder
```
:::
:::{md-tab-item} Module ownership
```{bloq-view} three_bit_adder
:modules:
```
:::
::::

## Hierarchical stage decomposition

`main` instantiates eight child modules from six reusable definitions, routing
connecting cubes and parent `Port`s explicitly:

```{literalinclude} ../../bloq_graph/assets/three_bit_adder.blog
:language: blog
:start-at:   bit0_and: InjectedAnd
:end-at:   bit2_tail: TailParity
```

| Definition | Logical function |
| --- | --- |
| `InjectedAnd` | Computes ancilla $i'_k = q \land i_k$ via $\lvert CCZ\rangle$ gate teleportation |
| `HeadMaj`, `BulkMaj` | Propagates ripple carries $c_{k+1}$ using $\lvert CCZ\rangle$ triples |
| `TailParity` | Computes MSB sum bit $s_2$ directly without allocating an outgoing carry |
| `BulkUmaParked`, `HeadUmaParked` | Uncomputes temporary carries and extracts $s_1, s_0$ with conditional CZ phase cleanup |

```{mermaid}
flowchart LR
  q["q, i0..i2"] --> injected["3 × InjectedAnd"]
  injected --> head["HeadMaj (bit 0)"] --> bulk["BulkMaj (bit 1)"] --> tail["TailParity (bit 2)"]
  tail -. "classical phase/carry" .-> uma1["BulkUmaParked (bit 1)"]
  uma1 -. "classical phase/carry" .-> uma0["HeadUmaParked (bit 0)"]
  tail --> s2["s2_out"]
  uma1 --> s1["s1_out"]
  uma0 --> s0["s0_out"]
```

Forward quantum seams hand intermediate wires directly from `MAJ` to `UMA`
(`bit0_maj.c_k_plus_1_duplicate -> bit0_uma.c_k_plus_1`,
`bit0_maj.c_k_xor_i_prime_k -> bit0_uma.i_prime_k`,
`bit0_maj.c_k_xor_t_k -> bit0_uma.t_k`), while classical `=>` bindings propagate
erase parities backward along the uncomputation sweep to resolve structural CZ
branches:

```{literalinclude} ../../bloq_graph/assets/three_bit_adder.blog
:language: blog
:start-at:   bit1_uma.carry_z =>
:end-at:   bit2_tail.m_ikprime =>
```

Suppressing these backward phase-cleanup signals (for example, replacing them
with constant `false` or resolving the final CZ branches independently; simply
omitting a declared classical `in` binding is rejected by module validation)
leaves computational-basis truth tables intact while corrupting relative phases
in superposition. Accordingly, the logical verifier (`verify_gallery.rs`)
samples branch outcomes, compares selected computational-basis input pairs and
their relative phases within tolerance, and verifies zero weight on one wrong
computational output per probe.

## Hierarchical compilation

Bloq compiles the module hierarchy directly (532 blocks when flattened), reusing
internal definition correlation relations across repeated `InjectedAnd`
instances:

::::{md-tab-set}
:::{md-tab-item} Python
```python
from pathlib import Path
import bloq

example = bloq.GalleryItem.THREE_BIT_ADDER
Path("three-bit-adder.blog").write_text(example.source(), encoding="utf-8")
graph = example.load()
assert graph.flatten().block_count == 532
program = bloq.compile(graph, distance=3)
program.validate()
program.save("three-bit-adder.bloqir")
```
:::
:::{md-tab-item} Rust
```rust
use bloq::prelude::*;

fn main() -> Result {
    let source = GalleryItem::ThreeBitAdder.build();
    assert_eq!(source.instances.len(), 8);
    std::fs::write("three-bit-adder.blog", source.to_blog_text())?;
    let program = compile(&source, 3)?;
    program.validate()?;
    std::fs::write("three-bit-adder.bloqir", program.to_text())?;
    Ok(())
}
```
:::
:::{md-tab-item} CLI
```sh
bloq compile --gallery three_bit_adder -d 3 --backend ir-text -o three-bit-adder.bloqir
bloq validate three-bit-adder.bloqir
```
:::
::::

Download {download}`three_bit_adder.blog <../../bloq_graph/assets/three_bit_adder.blog>`
to inspect individual module tabs in the [browser editor](https://bloqec.com/editor/).
For larger-scale compilation benchmarking across the same stage library, the
gallery also includes `ten_bit_adder` (19 external $|CCZ\rangle$ triples).

[^low26-adder]: G. H. Low et al., *A Denser Planar Surface Code*, [arXiv:2605.30455 (2026)](https://arxiv.org/abs/2605.30455).
