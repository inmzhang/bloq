# Changelog

## [0.3.0] - 2026-12-27

### CLI

#### Fixed

- Preflight output aliases, duplicate targets, and task filter quoting ([#74](https://github.com/inmzhang/bloq/pull/74)) ([4860417](https://github.com/inmzhang/bloq/commit/48604172dca061179f2062a1cacb3a9ebdfeba75))

### Dependencies

#### Changed

- Refresh Rust, Python docs, and CI dependencies ([#72](https://github.com/inmzhang/bloq/pull/72)) ([c7a0bd8](https://github.com/inmzhang/bloq/commit/c7a0bd88fcc2837061eaeb791eba3bbc6b0dcf07))
- Refresh Rust and Python lockfile dependencies ([#85](https://github.com/inmzhang/bloq/pull/85)) ([1653571](https://github.com/inmzhang/bloq/commit/165357100cb0cdc0be843237b951151771434ac2))
- **BREAKING:** Raise the MSRV to Rust 1.100 and migrate to smallvec 2 ([#98](https://github.com/inmzhang/bloq/pull/98)) ([b15dc09](https://github.com/inmzhang/bloq/commit/b15dc0957e0b77f48eaeff12bd4c903da62d63ff))
  Building Bloq from source requires Rust 1.100.0 or
  newer. Rust callers naming detector, flow, block-offset or owned
  PauliMap iterator types must use smallvec 2, remove the union feature
  and replace SmallVec<[T; N]> with SmallVec<T, N>.
- **BREAKING:** Migrate optional verification to Stim 0.5 and refresh lockfiles ([3b38c09](https://github.com/inmzhang/bloq/commit/3b38c096b564c28d8f39587a69659233ec9773a2))
  Callers passing native Stim noise models or handling stim::StimError must update their Rust stim dependency from 0.4 to 0.5. The default boundary handler expands repeats and resolves coordinate shifts before noisy_circuit. Override noisy_circuit_skipping_mpp_boundaries to retain compact repeats in chunks without feedback.

### Documentation

#### Changed

- Overhaul agent instructions and documentation website ([#87](https://github.com/inmzhang/bloq/pull/87)) ([04b51b6](https://github.com/inmzhang/bloq/commit/04b51b6a2afb261dca7c7dbb4fe11d451519d579))

#### Fixed

- Move the Clifft tutorials to the Clifft 0.14 API ([#66](https://github.com/inmzhang/bloq/pull/66)) ([8340163](https://github.com/inmzhang/bloq/commit/8340163c62f408a8560de044f33d7af63bbaa2b2))
- Restore reading map order in the User Guide sidebar ([2c35890](https://github.com/inmzhang/bloq/commit/2c35890e4dcb5fd0abef5c5bcdaad6a53a3754b6))

#### Performance

- Parse rustdoc member anchors only for referenced items ([#95](https://github.com/inmzhang/bloq/pull/95)) ([9fa0a38](https://github.com/inmzhang/bloq/commit/9fa0a38503c1bebb3dd65fed01c5862c70310712))

### Editor

#### Changed

- Stabilize overlays and recovery, adopt SourceSnapshot, and drop syntect ([#79](https://github.com/inmzhang/bloq/pull/79)) ([4be7666](https://github.com/inmzhang/bloq/commit/4be7666ce1eead58e70eb32812eee3c0160b9b75))
- **BREAKING:** Unify EditorTabs and split out headless bloq_editor_worker WASM crate ([#83](https://github.com/inmzhang/bloq/pull/83)) ([3b63aa3](https://github.com/inmzhang/bloq/commit/3b63aa393a60b5c60e2fb215b30c3abf2a6361e2))
  The editor WASM module no longer exports
  `compile_in_worker`, `simplify_zx_in_worker`, `analyze_blog_in_worker`,
  or `prepare_recovery_in_worker`. Install `wasm-bindgen-cli` at `just
  _wasm-bindgen-version`, run `just web-worker` before custom Bevy builds,
  and ship `build/bloq_editor_worker.js` and
  `build/bloq_editor_worker.wasm` together. `just web` and the site
  builder handle this automatically.

#### Performance

- Defer recovery WASM until a saved session needs it ([#96](https://github.com/inmzhang/bloq/pull/96)) ([66f99ee](https://github.com/inmzhang/bloq/commit/66f99ee499fe4ed28c7511734c0fa3e2cad98881))

### General

#### Changed

- Start development after v0.2.0 ([#58](https://github.com/inmzhang/bloq/pull/58)) ([80e31da](https://github.com/inmzhang/bloq/commit/80e31da7ec15d64c0ccc3fea645798fc84f025d2))

### Python API

#### Changed

- **BREAKING:** Replace stim-cxx with pure-Rust bloq_stim remapping ([#82](https://github.com/inmzhang/bloq/pull/82)) ([4659df2](https://github.com/inmzhang/bloq/commit/4659df2a506e005d51ff3d8540c49b5e23f0035b))
  Stim remapping now preserves `MPAD` measurement bits
  literally, bounds repeat depth and expanded item count, rejects zero
  (`rec[-0]`) or out-of-range record lookbacks, and rejects non-finite
  coordinate shift overflows.
- Exercise the distance limit and nested emission behavior ([#94](https://github.com/inmzhang/bloq/pull/94)) ([5413fee](https://github.com/inmzhang/bloq/commit/5413feef728547775941728a76c0e5176b643d3e))

#### Fixed

- Feature-gate stub generation and fix binding hashes, noise, and iterators ([#75](https://github.com/inmzhang/bloq/pull/75)) ([84f58d7](https://github.com/inmzhang/bloq/commit/84f58d70a498d6681a74591cf9d6b9c579dfe64b))

#### Performance

- Release the GIL across heavy Rust calls and serialize traces directly ([#78](https://github.com/inmzhang/bloq/pull/78)) ([2ab5e88](https://github.com/inmzhang/bloq/commit/2ab5e8875abbc3b91bb6e084c13d05dac7fdc894))

### Rust API and compiler

#### Added

- Add single-layer planar patch rotations ([#64](https://github.com/inmzhang/bloq/pull/64)) ([a30455c](https://github.com/inmzhang/bloq/commit/a30455c1fc0d154906a562e5c819ab241b7c4397))
- **BREAKING:** Compile concurrent seven-moment spatial Hadamard walls ([#65](https://github.com/inmzhang/bloq/pull/65)) ([f1f7ea2](https://github.com/inmzhang/bloq/commit/f1f7ea22f89b0044a6936355763f84b947983fa6))
  Move Hadamards through internal cubes to break
  all-Hadamard spatial cycles or unblock a sweep before compiling. Planar
  rotations sharing a spatial Hadamard schedule must have the same signed
  displacement and an open sweep diagonal. Separate the operations in time
  if needed. Rust callers matching `StimEmissionError`, `StimNoiseError`,
  or `StimVerifyError` must include a catch-all arm because these enums
  are now non-exhaustive.
- Add single-layer five-slot spatial Y-basis block ([#70](https://github.com/inmzhang/bloq/pull/70)) ([8f98f30](https://github.com/inmzhang/bloq/commit/8f98f30c8ffc2ce23d2ee4a053f1966544306395))
- **BREAKING:** Introduce BLOQIR 2 and compositional guarded surface solving ([#80](https://github.com/inmzhang/bloq/pull/80)) ([5bd2b27](https://github.com/inmzhang/bloq/commit/5bd2b2710c1a4a0def0c4eafb729668594514aa1))
  BLOQIR 2 is the only supported text and binary IR.
  Recompile saved programs from source. Compose multiplies in ascending
  slot order. ClassicalNode::Observable now carries recipe IDs in both
  Rust and Python (Python `bloq.ir.ClassicalNode.Observable` adds a 4th
  `recipes` argument, updates `__match_args__`, returns inline-only
  `.measurements`/`.operators`, and resolves pooled terms via
  `Bloq.recipe(id)`). Pass the program's `RecipePool` to
- **BREAKING:** Extract bloq_viz crate from bloq_graph ([#81](https://github.com/inmzhang/bloq/pull/81)) ([5879a69](https://github.com/inmzhang/bloq/commit/5879a69eb2a612d95ffa1be930bf4785e4c8065a))
  Remove the `gltf` feature from `bloq_graph` and replace
  the `gltf` feature on `bloq` with opt-in `viz`. `bloq_graph` no longer
  renders graphs or exports visualization types (`ActionDag::to_svg`,
  `ModuleView`, `ModuleViewModule`, `module_color`, and glTF/HTML exports
  all moved to `bloq_viz` / `bloq::viz`). Import `bloq_viz` or enable
  `bloq`'s `viz` feature and bring `BlockGraphVizExt` and
  `ActionDagVizExt` into scope for method syntax. All rendering entry
  points now return non-exhaustive `VizError` instead of `BlockGraphError`
  (and `BlockGraphError::GltfSerialize` is removed).
- **BREAKING:** Add dedicated bloq_sim near-Clifford tableau simulator and replace ticit ([#84](https://github.com/inmzhang/bloq/pull/84)) ([8ac52eb](https://github.com/inmzhang/bloq/commit/8ac52eb50de01dc093608d84921ab7a8b5a1270b))
  `bloq_vm` now executes on `bloq_sim` instead of
  `ticit`. The `bloq_vm` crate root keeps `Simulator`, `EnginePauli`,
  `EnginePauliString`, and `SimError`, and exposes the full simulator API
  via `bloq_vm::sim` (or `bloq::sim`); import `BatchOutcome`, `Gate1Q`,
  `Instruction` (formerly `EngineInstruction`), `MeasureResult`, and
  `PauliBasis` from `bloq_vm::sim` or `bloq::sim`. Replace direct field
  reads of `nqubits`, `x`, and `z` on `EnginePauliString` with
  `num_qubits()`, `x_words()`, and `z_words()`, use `set()` to update
  factors while preserving phase, replace `restore_rng_from(&other)` with
  `set_rng_state(other.rng_state())`, and add a catch-all arm when
  matching `SimError` (`#[non_exhaustive]`). Execution traces now report
  `metadata.backend = "bloq_sim"`, `rank()` / `max_rank` report the
  largest stored component support (at least 1; use `effective_rank()` for
  the saturating product), and engine/sampling changes plus mixed `(actor,
  epoch)` `SimRng` streams (with task 0 at epoch 0 still seeded directly)
  mean seeded traces differ from `ticit`.
- Certify transported native T readouts, fix live-seam lowering, and scale verification ([#86](https://github.com/inmzhang/bloq/pull/86)) ([7894b98](https://github.com/inmzhang/bloq/commit/7894b98b15f7eac937aaa4d802075f4c0b68c7f8))

#### Changed

- Simplify Bloq internals ([#63](https://github.com/inmzhang/bloq/pull/63)) ([30fc0e9](https://github.com/inmzhang/bloq/commit/30fc0e903497b1b71db7ed8aa276b4e71191c8b6))
- Check signed logical flows, local schedules and circuit distances ([#71](https://github.com/inmzhang/bloq/pull/71)) ([f4613a4](https://github.com/inmzhang/bloq/commit/f4613a4ef9999210af8a00cb4234effbaa308455))
- Consolidate flow engines, Stim emitters, IR/VM evaluation, and graph snapshots ([#77](https://github.com/inmzhang/bloq/pull/77)) ([56aeaed](https://github.com/inmzhang/bloq/commit/56aeaedc488978736f1a1c045d127dc2910a0a68))

#### Fixed

- **BREAKING:** Resolve correctness defects in graph, circuit, compiler, IR, Stim, and VM ([#73](https://github.com/inmzhang/bloq/pull/73)) ([a2e4938](https://github.com/inmzhang/bloq/commit/a2e493860e36c36403fe37b0d297114b72888819))
  Direct child-to-child `-H>` module connections now
  XOR-compose with the Hadamards on both child Port pipes instead of
  overriding them—replace `-H>` with `->` where child Ports already supply
  the basis change. `BlockGraph::validate()` also now enforces root causal
  readout checks and rejects open hierarchical graphs with unclosed
  readouts; close open ports or use deferred/lenient analysis when
  inspecting partial modules.

#### Performance

- Shorten Steane magic-state injection ([#60](https://github.com/inmzhang/bloq/pull/60)) ([2e36b65](https://github.com/inmzhang/bloq/commit/2e36b653a98181cc86e9e490819b74297a41b958))
- **BREAKING:** Eliminate super-linear compilation, IR, Stim, and VM bottlenecks ([#76](https://github.com/inmzhang/bloq/pull/76)) ([f93f0b0](https://github.com/inmzhang/bloq/commit/f93f0b07947f1417566e5c512aec32612bf390ce))
  `bloq_utils::boolean::DecisionId`
  (`bloq::utils::boolean`) now uses complemented-edge encoding where bit 0
  stores polarity (`DecisionId::from_node_index(i)` is `(i + 1) * 2` and
  `!id` flips bit 0) rather than `DecisionId(i + 2)`. Use
- Reuse template placements across layout traversal ([#92](https://github.com/inmzhang/bloq/pull/92)) ([9029ae4](https://github.com/inmzhang/bloq/commit/9029ae4ad06d34322cc8b3faa99c379fb7ccb1cd))
- Size segmented Stim headers from the qubit count ([#93](https://github.com/inmzhang/bloq/pull/93)) ([3081da3](https://github.com/inmzhang/bloq/commit/3081da3655ac26adfda435fc805f933d09445f65))
- Prepare shared VM boundary operators once per recipe ([#97](https://github.com/inmzhang/bloq/pull/97)) ([4ddd01f](https://github.com/inmzhang/bloq/commit/4ddd01fbe39327b64350b759343731b1494a17e8))

### Workflows and packaging

#### Changed

- Skip the editor by default and keep only line tables in dev builds ([#59](https://github.com/inmzhang/bloq/pull/59)) ([22b689c](https://github.com/inmzhang/bloq/commit/22b689cdc1786c5d6e3df88c50ee144557a8e5db))
- Credit contributors in GitHub releases ([#62](https://github.com/inmzhang/bloq/pull/62)) ([7225ce3](https://github.com/inmzhang/bloq/commit/7225ce32a15c85bbbac69c24c719d0334cb7b08a))
- Trim redundant tests and run builds only for affected inputs ([#88](https://github.com/inmzhang/bloq/pull/88)) ([eafb09d](https://github.com/inmzhang/bloq/commit/eafb09dbdb9b708072cd411f04379261d6de1439))
- Parallelize Rust checks, core tests, editor tests and doctests ([#90](https://github.com/inmzhang/bloq/pull/90)) ([a66eb19](https://github.com/inmzhang/bloq/commit/a66eb1947c8ecca93dacecbc7be49c0ecd32babd))
- Skip large documentation assets in source checkouts ([#89](https://github.com/inmzhang/bloq/pull/89)) ([b50a462](https://github.com/inmzhang/bloq/commit/b50a462d451246d121b1f37bd97d9cd5944ea7d4))
- Use smoke builds for ordinary PR package checks ([#91](https://github.com/inmzhang/bloq/pull/91)) ([be59c1f](https://github.com/inmzhang/bloq/commit/be59c1f4639377eb3bad5bf7c2cc3de2e4522626))


## [0.2.0] - 2026-11-14

### Dependencies

#### Changed

- **BREAKING:** Migrate editor to Bevy 0.20 ([#11](https://github.com/inmzhang/bloq/pull/11)) ([a42f838](https://github.com/inmzhang/bloq/commit/a42f8387d4eff11491e38fc3cecaab617bb802cc))
  Source builds require Rust 1.98.0, and public Rust
  geometry types use glam 0.33. Documentation builds require Python
  3.11 or newer; the Python package still supports Python 3.10.
- Add update workflow and refresh dependencies ([#22](https://github.com/inmzhang/bloq/pull/22)) ([ab714a2](https://github.com/inmzhang/bloq/commit/ab714a21710efd9072c5d28c80d5b4191a823b99))
- **BREAKING:** Update QuiZX, PyO3, Bevy, and routine dependencies ([#46](https://github.com/inmzhang/bloq/pull/46)) ([9034947](https://github.com/inmzhang/bloq/commit/9034947cf03436a9d3cd469e795fc28208c106e6))
  `bloq_graph::verify::QuizxGraph` is now a QuiZX 0.4
  graph whose scalar type is `quizx::scalar::Scalar4`; callers must use
  QuiZX 0.4 APIs with it.
- Refresh compatible dependencies before v0.2.0 ([#57](https://github.com/inmzhang/bloq/pull/57)) ([dd11dd2](https://github.com/inmzhang/bloq/commit/dd11dd252b0033c837b1c55d1ef5336a0b978597))
  Updates chumsky to 0.14.1, rfd to 0.18.0, bevy_rich_text3d to 0.8.1 and itoa
  to 1.0.19, plus release/spelling tools. Keep egui_extras on the compatible
  Bevy/egui family and Sphinx below 9 while theme search compatibility is unresolved.

### Documentation

#### Changed

- Require concrete AI model attribution ([#10](https://github.com/inmzhang/bloq/pull/10)) ([c612adb](https://github.com/inmzhang/bloq/commit/c612adb1fc9166ca3419190a0af08138f35bdb53))
- Reserve changelog updates for release-plz ([#14](https://github.com/inmzhang/bloq/pull/14)) ([092615d](https://github.com/inmzhang/bloq/commit/092615d50bf1147451b1b4d64b198fa93ad426a5))
- Require runtime model attribution before publishing ([#21](https://github.com/inmzhang/bloq/pull/21)) ([20cee05](https://github.com/inmzhang/bloq/commit/20cee0546e0d855313da632dec29b496e88d8017))

#### Fixed

- Restore search with compatible Sphinx ([#35](https://github.com/inmzhang/bloq/pull/35)) ([423f45b](https://github.com/inmzhang/bloq/commit/423f45b69d176717355d4f2b86860887bccfd4e9))
- Discover Rustdoc link targets from generated pages ([#36](https://github.com/inmzhang/bloq/pull/36)) ([733f1a8](https://github.com/inmzhang/bloq/commit/733f1a88aedcd2b3eea68fc0053c7981d7d60718))

### Editor

#### Added

- Redesign interactions, live BLOG editing and recovery ([#54](https://github.com/inmzhang/bloq/pull/54)) ([393004d](https://github.com/inmzhang/bloq/commit/393004d219c5f59efd90a2d77d6a516f8b16ebad))
  - Select a block or pipe and use **Attributes**, **Enter**, or double-click;
    I-click is removed. **Space** toggles View/Edit; **V** keeps translation.
  - **Delete/Backspace** deletes the selection and connected pipes rather than
    converting cubes to ports. Bare-D and middle-click deletion are removed.
  - Add pipe endpoint previews, keyboard path extension, a persistent Hadamard
    toggle, box selection, trackpad-friendly pan, and clearer input ownership.
  - BLOG is a live two-way graph view. Valid text applies after background
    validation; invalid drafts and conflicts remain visible instead of being
    overwritten. Exact draft export and bounded text history preserve work.
  - Restore tabs, drafts, text history and bounded Undo/Redo history across
    restarts. Move persistence/analysis off the UI thread and reduce large-scene
    picking and repeated reconstruction work.
  - Visual edits still regenerate BLOG formatting/comments; recovery is not a
    substitute for exported backups. Pipe boundary-color swapping is not included.
    Safari remains tracked in [#44](https://github.com/inmzhang/bloq/issues/44),
    without a temporary Bevy shader workaround.

#### Changed

- Compare exact ZX tensors across the worker codec ([#47](https://github.com/inmzhang/bloq/pull/47)) ([8edf76d](https://github.com/inmzhang/bloq/commit/8edf76d7edbf3e683a46049a24a5d9bec248033e))

#### Fixed

- Prevent middle-click paste ([#8](https://github.com/inmzhang/bloq/pull/8)) ([aefd730](https://github.com/inmzhang/bloq/commit/aefd73018d298906c1e4c2ec5b7887f91461e573))
- Restore WebGPU and refresh dependencies ([#17](https://github.com/inmzhang/bloq/pull/17)) ([bdaea0d](https://github.com/inmzhang/bloq/commit/bdaea0d5514d7ca97dca80002812b9d0f46be072))

### Python API

#### Added

- `run_noiseless` combines ideal logical inputs, reused-output capture, corrected
  marginals and optional joint Pauli signatures ([#29](https://github.com/inmzhang/bloq/pull/29)).

#### Changed

- **BREAKING:** Use `BlockGraph.stabilizers` for planned surfaces, including module
  hierarchies. `ZXGraph.stabilizers` and
  `StabilizerGenerator.selective_fixing_targets` are removed; generator `kind`
  is now only `measurement` or `logical`
  ([#31](https://github.com/inmzhang/bloq/pull/31)).

### General

#### Changed

- **BREAKING:** Remove Hotpath profiling ([#12](https://github.com/inmzhang/bloq/pull/12)) ([919b15b](https://github.com/inmzhang/bloq/commit/919b15b014209232ff55605117ad978c5131b204))
  Remove the hotpath and hotpath-alloc Cargo features.
  Use the existing perf or samply workflows for sampling profiles.

### Rust API and compiler

#### Added

- **BREAKING:** Support reversed temporal ports and signed Bell outcomes ([#27](https://github.com/inmzhang/bloq/pull/27)) ([3593899](https://github.com/inmzhang/bloq/commit/3593899fae6574352d03ee306a6bcbc57e89486b))
  InstanceProvenance includes IdealPortAdapter. Downstream
  exhaustive matches must handle ideal temporal boundary instances.
- Compose noiseless VM execution and output capture ([#29](https://github.com/inmzhang/bloq/pull/29)) ([8ad7f8b](https://github.com/inmzhang/bloq/commit/8ad7f8bf5701218c2768b10ab82afe96ab256e36))
- Add compact Latte factories to the gallery ([#56](https://github.com/inmzhang/bloq/pull/56)) ([21886a0](https://github.com/inmzhang/bloq/commit/21886a0da680f7fef96e1dd3b887a11d0dd73a8f))

#### Changed

- **BREAKING:** Plan every correlation query and retire the flat stabilizer engine ([#31](https://github.com/inmzhang/bloq/pull/31)) ([11aad7c](https://github.com/inmzhang/bloq/commit/11aad7c5a852be6cbef7ad28eaa9664d8c0983e3))
  BlockGraph::analyze_actions and analyze_actions_with_limits
  return the analyzed graph instead of a (graph, StabilizerGenerators)
  pair. BlockGraph::analyze_actions_with_projections, AnalyzedBranchProjections,
  and InvalidActionError::{BranchDependentMeasurementSurface,
  GuardedAnalysisRequired} are removed. Validation rejects named records
  whose only correlation surface reaches a live output.
  `BlockGraph::stabilizers()` now returns `Vec<StabilizerGenerator>` and supports
  module hierarchies. Use `compile_clifford_proxy` instead of the removed
  `compile_clifford_distance`. The flat stabilizer engine and its symbolic basis,
  readout-plan, selective-fixing, and `ZXGraph::stabilizers*` APIs are removed.
  `RuntimeStabilizerBasis::for_source_readouts` now takes a `ZXGraph`.
  `LogicalVerifier` and `fill_ports_auto` reject records that cannot be read before
  live outputs. See the [PR migration list](https://github.com/inmzhang/bloq/pull/31)
  for removed helper types and error variants; see also the Python API section.
- **BREAKING:** Remove feedback inference and trim internals ([#26](https://github.com/inmzhang/bloq/pull/26)) ([aaec756](https://github.com/inmzhang/bloq/commit/aaec756636fadc6b732058f4d3c0a584698fe763))
  Remove infer_feedback, infer_feedback_with,
  FeedbackOptions, FeedbackInferenceError, bloq_utils::qasm, and the QASM
  parsing exports from bloq_graph::verify. Author Action::Feedback explicitly
  and pass expected QuiZX graphs to LogicalVerifier or verify_logical.
  Developer-only `just bench-report`, `just bench-full`, and
  `cargo run -p xtask -- bench-report` are also removed; other benchmark and
  sampling-profiler commands remain available.
- Link planned surfaces to the public branch projection ([#33](https://github.com/inmzhang/bloq/pull/33)) ([394900a](https://github.com/inmzhang/bloq/commit/394900a62b800b994f4ee62a646d70e626d12aea))

#### Fixed

- Merge adjacent walking stages ([#19](https://github.com/inmzhang/bloq/pull/19)) ([be30ed8](https://github.com/inmzhang/bloq/commit/be30ed8d2714bf3cdb45994df04f63a5a955abb5))
- Reject X/Z basis flips of multiplex Ports ([#30](https://github.com/inmzhang/bloq/pull/30)) ([1502648](https://github.com/inmzhang/bloq/commit/150264850227d0c1395129cbcdef5f98ee1808cb))
- Read named merges before later unnamed repeats, choosing earlier physical
  witnesses so random readouts do not become constants or select incorrect T
  corrections ([#32](https://github.com/inmzhang/bloq/pull/32)). This is a
  correctness fix, not another API migration.
- **BREAKING:** Certify causal readouts and protect live patch state
  ([#28](https://github.com/inmzhang/bloq/pull/28)). Compilation rejects reuse that
  would destroy pending patch state (`CompileError::LiveQubitReuse`) and
  conditional region reuse whose liveness cannot be established
  (`ConditionalRegionLivenessUnsupported`). Reorder or separate overlapping
  uses instead of relying on the previously emitted unsafe schedule.
- Preserve causal scheduling across guarded qubit lifetimes ([#37](https://github.com/inmzhang/bloq/pull/37)) ([4af85fc](https://github.com/inmzhang/bloq/commit/4af85fcdcfeaee931893b11d6dfa5fdffa198fdf))
- **BREAKING:** Order T factories by qubit occupancy ([#43](https://github.com/inmzhang/bloq/pull/43)) ([770a536](https://github.com/inmzhang/bloq/commit/770a536975eff514e7e06c9363c8528428a9de94))
  Qubit layout validation rejects a top-level region that shares
  qubits with a node on its layer even when the two are ordered, and no longer
  compares regions on different layers. `BloqNode::layer` reports a region's
  earliest source layer instead of 0.
- Compose memory-round seams as parallel layers ([#49](https://github.com/inmzhang/bloq/pull/49)) ([154c9fb](https://github.com/inmzhang/bloq/commit/154c9fb902fef1800304697d9545cd1f5e541f81))
- Pad live seams during temporal Hadamard alignment ([#51](https://github.com/inmzhang/bloq/pull/51)) ([b9890a3](https://github.com/inmzhang/bloq/commit/b9890a36a6d1616b92bc5d7abc4b850ffdedf1de))
- Annotate noise on aligned Stim moments ([#52](https://github.com/inmzhang/bloq/pull/52)) ([fe8fd09](https://github.com/inmzhang/bloq/commit/fe8fd09c5635e78a0102ae2da17811a7f8d47b03))

#### Performance

- Compact flow and detector buffers ([#23](https://github.com/inmzhang/bloq/pull/23)) ([efe9d71](https://github.com/inmzhang/bloq/commit/efe9d719cc45cde75da3817ce584e8e17d20b13e))
- Scale module relations and readout compilation ([#25](https://github.com/inmzhang/bloq/pull/25)) ([90e40bb](https://github.com/inmzhang/bloq/commit/90e40bb7ecb4d88c6c2fde4979e660f71fff6cbc))
- Reduce repeated correlation-surface planning ([#38](https://github.com/inmzhang/bloq/pull/38)) ([2e29921](https://github.com/inmzhang/bloq/commit/2e299218fb56ce48a9199e2e588eb2f6e1cb3632))
- Use the native gauge basis for module programs ([#41](https://github.com/inmzhang/bloq/pull/41)) ([65acd5a](https://github.com/inmzhang/bloq/commit/65acd5a09c5854732ad05051bd7cc2741d3003d8))

### Workflows and packaging

#### Changed

- Streamline checks and automate development bumps ([#5](https://github.com/inmzhang/bloq/pull/5)) ([80cdaa9](https://github.com/inmzhang/bloq/commit/80cdaa91edbd673a3a0c599e52c159718720df3e))

#### Fixed

- Publish development docs on main ([#7](https://github.com/inmzhang/bloq/pull/7)) ([e80f8e3](https://github.com/inmzhang/bloq/commit/e80f8e30086d3494d202c09cd15c094062f04dbb))
- Include all commits in release notes ([#18](https://github.com/inmzhang/bloq/pull/18)) ([f7d3395](https://github.com/inmzhang/bloq/commit/f7d3395fe3e0255304ed8c611decff8e7ffce1c0))
- Suppress approval deployment noise ([#39](https://github.com/inmzhang/bloq/pull/39)) ([35ae52e](https://github.com/inmzhang/bloq/commit/35ae52e14061fd33f74f09bf21e2bff019f305eb))
- Validate release metadata and preserve curated notes ([#55](https://github.com/inmzhang/bloq/pull/55)) ([61e1689](https://github.com/inmzhang/bloq/commit/61e16897fb2fd08a8858014fca58d6e8f14fc725))

#### Performance

- Reduce repeated builds and batch website publication ([#20](https://github.com/inmzhang/bloq/pull/20)) ([7e776ad](https://github.com/inmzhang/bloq/commit/7e776ad006302eeb1e9cddf9ded83186515691b0))


## [0.1.1]

- Remove the `bloq_lassynth` crate, the optional `bloq::synth` API, and the
  `bloq synth` command. Graph construction, compilation, and VM execution remain
  available.
- Remove native SAT solver dependencies that blocked Linux Python wheels and
  Windows builds.
- Enable deterministic C/C++ path remapping on Windows and check Windows
  CLI/editor builds before release.

## [0.1.0]

First public release of Bloq, a dynamic Clifford+T surface code compiler. APIs and
artifact layouts may change before `1.0.0`. This release includes:

- `bloq` rust crates
- `bloq` python package
- `bloq` CLI
- `bloq-editor` desktop binaries and web builds
