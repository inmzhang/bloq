# Bloq Agent Instructions

This document defines architectural invariants and operational constraints for
automated agents working in the Bloq repository. Use the workspace crates, their
tests, `docs/`, and [README.md](README.md) as the source of truth, and consult
[CONTRIBUTING.md](CONTRIBUTING.md) and `just --list` for environment setup and
verification recipes. Inspect the implementation and test suite before resolving
architectural ambiguity.

If a requested or dependency-driven change contradicts an architectural
invariant or cannot be supported by the current design:

1. Stop rather than implementing a workaround or rewriting architecture
   documentation to justify the discrepancy.
2. Explain the conflict and propose an explicit architectural change.
3. Wait for human confirmation before implementation.

## Workspace Architecture

Root Cargo invocations without `-p` or `--workspace` execute only
`default-members` in [Cargo.toml](Cargo.toml), skipping `bloq_editor`,
`bloq_editor_worker`, `bloq_py`, and `xtask`. Select those crates explicitly or
use workspace `just` recipes (`just check`, `just lint`, `just test`).

| Crate | Responsibility and boundary |
| --- | --- |
| `bloq_utils` | Foundational geometry (`Direction`, `PortRole`), Pauli algebra, ROBDD Boolean engine, and resource accounting |
| `bloq_graph` | BLOG parser/printer, `BlockGraph`, actions, hierarchical modules, guarded correlation surfaces, causal readout planning, and optional QuiZX verification (`verify` feature) |
| `bloq_circuit` | Coordinate circuits (`CoordCircuit`), noise models, signed stabilizer flows (`FlowEngine`, `GuardedFlowEngine`), and detector slicing |
| `bloq_compile` | Spacetime placement, CNOT/wall scheduling, template caching, detector/observable binding, and lowering to Bloq IR |
| `bloq_ir` | `Bloq` program graph, shared pools (templates, detector bundles, readout recipes), validation, structural queries, transactional memory-round edits, moment alignment, and `.bloqir`/`.bloq` codecs |
| `bloq_stim` | Pure-Rust static Stim/Clifft emission, segmented emission, `remap_stim_circuit`, and optional native C++ Stim flow verification (`verify` feature) |
| `bloq_sim` | Standalone `#![forbid(unsafe_code)]` factored inverse-tableau near-Clifford simulator (`runtime-simd` optional on x86-64) |
| `bloq_vm` | Untimed noiseless physical verification (`run_bloq*`) and timed causal execution (`lower`, `run`) with adaptive control, RUS retries, protected QEC waits, and mock streaming decoding |
| `bloq_viz` | glTF scenes, single-file HTML block/module viewers (embedded geometry; CDN WebGL runtime), and `ActionDag` SVG rendering via extension traits |
| `bloq` | Public Rust facade re-exporting workspace crates behind additive opt-in features (`viz`, `graph-verify`, `verify`, `sim`, `vm`; empty default features) |
| `bloq_cli`, `bloq_py` | Shared CLI runner (`bloq-cli` package, `bloq` binary) and PyO3 `abi3-py310` bindings (`bloq-py` distribution, `bloq` import/CLI) |
| `bloq_editor`, `bloq_editor_worker` | Desktop/WebGPU Bevy editor and headless worker library (native task pool + standalone WASM worker) |
| `bloq_test`, `xtask` | Unpublished deduplicated fixture/benchmark corpus and workspace CLI helpers |

## Core Invariants

1. **Authored hierarchy preservation.** `BlockGraph` retains module definitions,
   placed instances, and quantum/classical interfaces across BLOG load, save,
   and compilation. `BlockGraph::flatten` constructs a detached flat projection
   only for workflows that require one (such as Clifford port auto-filling or
   flat geometry export).
2. **Unified guarded causal readout analysis.** Validation, `ActionDag`
   construction, `stabilizers()`, and compilation operate on the same guarded
   $\mathbb{F}_2$ correlation space. Every named readout must satisfy named
   projection, live-output closure (`I` on ordinary live outputs; `I` or `Z` on
   `Multiplex` retained outputs), causal availability, and full reachable
   activation. A `BooleanResourceError` or certification budget refusal stops
   analysis without proving semantic invalidity.
3. **Certified native T readout gauges.** Constant-reference GF(2) readout
   gauges apply only after certifying local spider invariants (including
   transported `memory`/`walk`/`rotate`, dual `YZ`/`ZY` with $HYH=-Y$, lateral
   Hadamards, and prepared-`Y` fork geometries). Unsupported topologies must
   fall back to the general guarded planner, and equal-layer tie-breaking must
   eliminate learned named coordinates before physical columns to avoid spurious
   cross-patch folds.
4. **Live quantum state and split-wall protection.** Scheduling must never reuse
   physical qubits belonging to a pending live patch while a readout, selector,
   or output frame remains unresolved (`CompileError::LiveQubitReuse`). Shared
   unguarded spatial walls with distinct live outgoing seams must close boundary
   syndromes once before independent adaptive waits, and destructive boundaries
   must retire latent wall parities via `GuardedFlowEngine::retire`.
5. **BLOQIR 2 contracts.** Text (`BLOQIR 2`, `.bloqir`) and binary (`BLOQ\x02`,
   `.bloq`) readers accept version 2 exclusively. Node IDs are local to one
   `SubGraph` level (addressed across regions by `LevelPath`). Keep `Quantum`,
   `Value`, `Compose`, and `Order` edges distinct. Observable evaluation
   processes inline terms, ordered `RecipeId`s, and `Compose` inputs in
   ascending slot order to preserve non-commuting boundary Pauli products.
   `RepeatUntilSuccess` repeats while its restart predicate evaluates to `true`
   and exports only the accepted attempt. Keep core IR data enums
   (`BloqNodeKind`, `ClassicalNode`, `RegionNode`, `NodeProvenance`,
   `ValueRole`) exhaustive so unhandled variants fail compilation; mark public
   error enums `#[non_exhaustive]`.
6. **Public type and native-dependency boundaries.** `bloq_graph` exposes
   `glam::IVec3` publicly; `glam` must stay version-unified with `bevy`. Routine
   Python builds and Stim emission/remapping are pure Rust and must not require
   a C++ compiler; native `stim` C++ bindings remain behind `verify`.
7. **Editor and worker ABI isolation.** `EditorTabs` is the sole owner of open
   editor documents, maintaining monotonic `EditorTabId`s across tab operations
   for asynchronous job routing. `bloq_editor` depends on `bloq_editor_worker`
   with `default-features = false`; build the browser worker separately
   (`just web-worker` / `tools/site.py worker`) so `*_in_worker` WASM bindings
   never leak into `bloq_editor.js`.

## Verification and Artifacts

- **Test philosophy.** Keep tests that catch distinct regressions or independently
  verify an invariant. Use small, representative cases to check observable
  behavior. Cut redundant parameter combinations, assertions about private
  layout, and tests added solely for coverage.
- **Separate verification layers.** Use QuiZX (`cargo test -p bloq_graph --features verify`, or `--features graph-verify` on the `bloq` facade) for sampled branch logical maps; `Bloq::validate` for IR structural/dataflow audits; `StimFlowVerifier` (`--features verify` on `bloq_stim` or `bloq`) for declared `Chunk`/`ChunkOrLoop` Clifford stabilizer flows; `bloq_vm/tests` for adaptive and non-Clifford physical execution; and `bloq_py/tests/test_distance_certificates.py` (regenerated via pinned TropiDist with `just distance-certificates`) for exact undecomposed-DEM fault-distance witnesses.
- **T-source proxies in VM tests.** Use ideal MPP T-source proxies
  (`CompileConfig::with_prepare_t_with_mpps(true)` in Rust,
  `prepare_t_with_mpps=True` in Python) for routine VM tests. Execute full
  cultivation circuits only when testing cultivation or retry protocols.
- **Gallery corpus.** New gallery entries require an expected QuiZX map in
  `bloq_graph/tests/verify_gallery.rs`, a shared fixture in `bloq_test` (driving
  physical and Stim suites), and updated gallery pages/thumbnails via
  `tools/render_gallery_examples.py`.
- **Generated files and lockfiles.** Never hand-edit Python stubs (`just py-stub`),
  `CHANGELOG.md` (managed by release-plz; curate only in a held `release-plz-`
  PR), or third-party license notices (`tools/third_party_licenses.py`, covering
  both root `THIRD-PARTY-NOTICES.txt` and `bloq_py/THIRD-PARTY-NOTICES.txt`).
  Note the standalone example lockfile `docs/examples/Cargo.lock` alongside
  root `Cargo.lock` and `bloq_py/uv.lock`.
- **Target-specific checks.** For `bloq_editor` or `bloq_editor_worker` edits,
  check both native desktop and WASM targets (`just test bloq_editor`,
  `just test bloq_editor_worker`, `just ci-site`, `just web-worker`). For
  `docs/` prose edits, run `just py-docs` or `just site-docs` and review diffs
  and links; add `just doc-test` when modifying Rust code blocks in `README.md`,
  `bloq_sim/README.md`, `docs/api/rust.md`, `docs/guide.md`, or
  `docs/releasing.md`; add `just ci-python` for Python docstring or API changes;
  and run `just site` + `just site-check` when modifying `tools/site.py`,
  navigation, or editor bundling.

## Contributions

- Never commit directly to `main`; work on a feature branch prefixed with a
  Conventional Commit type (`feat/...`, `fix/...`, `docs/...`, `refactor/...`,
  `chore/...`).
- Coordinate breaking changes across callers, runnable examples, documentation,
  and `BREAKING CHANGE:` commit footers while preserving released documentation
  snapshots and API redirects.
- Use Conventional Commits with canonical scopes: `python`, `rust`, `editor`,
  `cli`, `ci`, `docs`, or `deps`. Scope commits by the affected functional area
  even when only shared manifests change (for example, `fix(editor): ...`).
  Unscoped `docs` and `ci`/`build` commits route to their respective changelog
  sections; other unscoped commits appear under General. See
  [CONTRIBUTING.md](CONTRIBUTING.md) and [Releasing](docs/releasing.md#changelog-generation-and-release-metadata).
- Follow the [AI contribution policy](CONTRIBUTING.md#ai-assisted-contributions):
  keep the human contributor as commit author (never use AI `Co-authored-by:`),
  disclose each assisting tool and role, and add exact
  `Assisted-by: <tool> (<model>)` trailers verified from
  [runtime metadata](CONTRIBUTING.md#model-identifier-retrieval). If an exact
  model identifier cannot be verified, stop and report the blocker before
  committing or publishing; never guess or use an `"unavailable"` placeholder.
- Keep the aggregate `CI` and `Release metadata` checks required. Package
  publication and stable website promotion are separate maintainer workflows
  documented in [Releasing](docs/releasing.md) and
  [Website maintenance](docs/site-maintenance.md).
