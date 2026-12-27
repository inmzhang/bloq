# User Guide

Bloq compiles topological surface-code spacetime layouts (`BlockGraph` / `BLOG`)
into structured physical quantum-classical programs (**Bloq IR**), separating
logical correlation planning and fault-tolerant template synthesis from
downstream circuit emission and runtime execution.

```{mermaid}
flowchart LR
  source["BlockGraph / BLOG<br/>geometry + modules + actions"] --> compile["Compiler<br/>guarded surfaces + templates + flows"]
  compile --> ir["Bloq IR (v2)<br/>circuits + detectors + control DAG"]
  ir --> stim["Stim Emitter<br/>static Stim circuit"]
  ir --> vm["Bloq VM<br/>noiseless & timed simulation"]
  ir --> hw["Custom Backend<br/>controller + live decoder"]
```

## Reading map

### 1. Source representation

- [Preliminaries](theory/prerequisites.md) — stabilizer flows, detectors,
  rotated surface-code lattice surgery, spacetime pipe diagrams, correlation
  surfaces, and ZX Pauli webs.
- [Blocks and Pipes](graphs/concepts.md) — spacetime block primitives, physical
  footprints and round counts, variable-height cubes, port roles (including
  `Multiplex` Z-ports), $Y$-basis caps, and moving/rotating patches.
- [Actions](graphs/actions.md) — named logical measurements, Boolean bindings,
  selective basis and structural branch resolution, Pauli feedback, shot
  discard, and causal `ActionDag` dependencies.
- [Modules](modules/index.md) — reusable definitions, typed quantum and
  classical interfaces, rigid-body instance transforms, and multi-stage case
  studies ([Controlled Addition](modules/adder.md),
  [Phase-Gradient Rotations](modules/phase-gradient.md)).
- [BLOG Format](graphs/blog.md) — complete grammar and canonical serialization
  semantics of `BLOG 1.0`.

```{toctree}
:hidden:
:maxdepth: 1

theory/prerequisites
graphs/concepts
graphs/actions
modules/index
graphs/blog
```

### 2. Compilation and physical realization

- [Correlation Surfaces](theory/correlation-surfaces.md) — ZX translation,
  ROBDD-guarded $\mathbb{F}_2$ seam elimination, exact Pauli sign accounting,
  certified native $T$-readout gauges, causal readout waves, and echelon output
  Pauli frames.
- [Patch Alignment](patch-alignment.md) — fixed-bulk versus fixed-boundary
  checkerboard conventions and physical doubled-lattice coordinates.
- [Circuit Constructions](circuit-constructions.md) — fault-tolerant physical
  schedules, CNOT hook orientations, boundary flows, and certified fault
  distances for representative constructions.
- [Compilation Pipeline](theory/compilation.md) — the seven compiler stages from
  structural validation and module certification through live-seam protection
  and IR finalization.

```{toctree}
:hidden:
:maxdepth: 1

theory/correlation-surfaces
patch-alignment
circuit-constructions
theory/compilation
```

### 3. Execution, timing, and verification

- [Bloq IR](backends/ir.md) — shared pools (templates, detector bundles, readout
  recipes), level-local node and edge semantics, text/binary v2 formats,
  query/edit APIs, and consumer invariants.
- [Backend Emission](backends/emission.md) — static Stim circuit emission,
  noise annotation, moment alignment, pure-Rust Stim circuit remapping, and
  custom hardware backend requirements.
- [VM Verification](backends/vm.md) — untimed noiseless physical channel
  verification (`run_noiseless`) and timed causal simulation (`lower_vm`) over
  the factored `bloq_sim` engine.
- [Synchronization](backends/synchronization.md) — seam padding templates,
  transactional memory-round insertion, and static versus dynamic waiting for
  resource factories and decoder latency.
- [Verification and Limitations](backends/verification.md) — formal comparison
  of logical QuiZX checks, IR validation, Clifford flow checks, physical VM
  execution, Clifford distance proxies, and DEM fault-distance certificates.

```{toctree}
:hidden:
:maxdepth: 1

backends/ir
backends/emission
backends/vm
backends/synchronization
backends/verification
```

## Tutorials

| Tutorial | Scope |
| --- | --- |
| [Logical CNOT](tutorials/cnot.md) | Programmatic graph construction, correlation inspection, port auto-filling, noisy Stim sampling, and PyMatching decoding |
| [T State Cultivation](tutorials/t-cultivation.md) | Isolated `T` cultivation-and-escape compilation and GAP-threshold acceptance versus infidelity calibration |
| [Logical T Gate](tutorials/t-gate.md) | Adaptive gate teleportation, calibrated $T$-source noise proxies, and offline path-postselected characterization |
| [8T-1CCZ Distillation Factory](tutorials/ccz-factory.md) | Conventional ($4\times 3\times 6$) versus TELS ($4\times 3\times 7$) magic-state factory compilation and error decomposition |
| [Emulate Hardware Synchronization](backends/thth.md) | Cross-gate readout causality, decoder latency, factory retry holds, and live-patch QEC protection on `THTH` |

```{toctree}
:hidden:
:maxdepth: 1

tutorials/cnot
tutorials/t-cultivation
tutorials/t-gate
tutorials/ccz-factory
backends/thth
```

## Related surface-code compilers

Several open-source frameworks lower logical surface-code descriptions into
simulatable physical circuits under different input abstractions and control
assumptions:

| Compiler | Input abstraction | Primary target | Scope relative to Bloq |
| --- | --- | --- | --- |
| **Bloq** | Hierarchical `BlockGraph` + actions (`BLOG`) | Bloq IR $\to$ Stim / Bloq VM | Dynamic Clifford+$T$ layouts (cultivation retries, guarded basis/geometry selection, compositional guarded surfaces, walking/rotation/$Y$ primitives) |
| [TQEC](https://github.com/tqec/tqec)[^rel-tqec] | Static block graph | Stim | Static Clifford cubes and pipes; direct architectural predecessor of Bloq |
| [CircLS](https://github.com/John-YuehanZhang/CircLS)[^rel-circls] | Pauli-product measurements (QASM) | Stim | Automated PPM routing and dynamic patch allocation for static Clifford circuits and Clifford $T$-proxies |
| [Deltakit](https://github.com/Deltakit/deltakit-compile)[^rel-deltakit] | Logical QEC assembly | Stim | Plaquette-level patch lowering focused on memory experiments |
| [Loom](https://github.com/entropicalabs/el-loom)[^rel-loom] | Stabilizer code blocks + lattice operations | Stim / QASM / circuit backends | Multi-code lattice operations (injection, movement, rotation); Stim export covers Clifford schedules without built-in cultivation retry regions |
| [TISCC](https://github.com/ORNL-QCI/TISCC)[^rel-tiscc] | Logical patch instructions | Ion-trap gate/transport schedules + Stim | Trapped-ion architecture targeting static schedules with transversal Hadamard and Pauli operations and state injection |

[^rel-tqec]: A. Suau et al., *tqec: A Python package for topological quantum error correction*, [JOSS **11**, 9142 (2026)](https://doi.org/10.21105/joss.09142).
[^rel-circls]: J. Y. Zhang, *CircLS: Compiling Lattice Surgery to Physical Circuits with Dynamic Allocation*, [arXiv:2608.23819 (2026)](https://arxiv.org/abs/2608.23819), Sections 2.2, 3, and 6.1.
[^rel-deltakit]: Riverlane, [Deltakit logical assembly documentation](https://deltakit-docs.riverlane.com/en/stable/deltakit_compile/logical_assembly_api/index.html) and [compiler](https://github.com/Deltakit/deltakit-compile) (see [patch_to_plaquettes.py](https://github.com/Deltakit/deltakit-compile/blob/e242562f1387b7efdff23d2bc7ea351f8b6edd03/src/deltakit_compile/passes/patch_lowering/rotated_surface/patch_to_plaquettes.py#L419) and [pipeline.py](https://github.com/Deltakit/deltakit-compile/blob/e242562f1387b7efdff23d2bc7ea351f8b6edd03/src/deltakit_compile/passes/logical_assembly/pipeline.py#L69)).
[^rel-loom]: Entropica Labs, [Loom documentation](https://loom-api-docs.entropicalabs.com/) and [implementation](https://github.com/entropicalabs/el-loom) (see [eka_to_qasm_converter.py](https://github.com/entropicalabs/el-loom/blob/4eae58039ab8d31236c728bcb26ddf4ed699c5e1/src/loom/executor/eka_to_qasm_converter.py#L73) and [rsc_applicator.py](https://github.com/entropicalabs/el-loom/blob/4eae58039ab8d31236c728bcb26ddf4ed699c5e1/src/loom_rotated_surface_code/applicator/rsc_applicator.py#L51)).
[^rel-tiscc]: T. LeBlond et al., *TISCC: A Surface Code Compiler and Resource Estimator for Trapped Ion Processors*, [arXiv:2311.10687 (2023)](https://arxiv.org/abs/2311.10687) and [implementation](https://github.com/ORNL-QCI/TISCC) ([state injection](https://github.com/ORNL-QCI/TISCC/blob/1212aecf58b8cad7b3cd0a8069d596d147af37af/src/logicalqubit.cpp#L860), [Stim export](https://github.com/ORNL-QCI/TISCC/blob/1212aecf58b8cad7b3cd0a8069d596d147af37af/include/TISCC/instruction.hpp#L157)).
