# Changelog

## [0.3.1] - 2027-01-02

### General

#### Changed

- Start development after v0.3.0 ([#101](https://github.com/inmzhang/bloq/pull/101)) ([5e42f53](https://github.com/inmzhang/bloq/commit/5e42f5387cb52ceb750a76da21f551a14d1a1545))

### Rust API and compiler

#### Added

- Add in-place gradual patch rotation blocks ([#102](https://github.com/inmzhang/bloq/pull/102)) ([4a434e3](https://github.com/inmzhang/bloq/commit/4a434e3ee8fb3ffeb7b69fdead8f17e682069b52))

### Workflows and packaging

#### Fixed

- Generate release credits with git-cliff ([#103](https://github.com/inmzhang/bloq/pull/103)) ([6518561](https://github.com/inmzhang/bloq/commit/6518561a170fc7742a33cd4f7d5f4545846acedc))


## [0.3.0] - 2026-12-27

Bloq 0.3.0 adds single-layer patch rotations, spatial Y-basis blocks and a
factored near-Clifford simulator. The compiler now emits BLOQIR 2. If you
have saved IR from 0.2.0, recompile it from the original BLOG source.

### Compiler and IR

- Steane magic-state injection now uses a shorter circuit. ([#60](https://github.com/inmzhang/bloq/pull/60))
- Planar rotations can share a seven-moment schedule with spatial Hadamard
  walls. Move Hadamards through internal cubes to break all-Hadamard cycles
  or unblock a sweep. Separate rotations in time if their displacements
  differ or they have no open sweep diagonal. ([#64](https://github.com/inmzhang/bloq/pull/64), [#65](https://github.com/inmzhang/bloq/pull/65), [#70](https://github.com/inmzhang/bloq/pull/70))
- The compiler certifies more transported and prepared-Y readouts, protects
  live seams during adaptive waits and closes shared wall syndromes before
  patches wait independently. Template placement, segmented Stim emission
  and VM boundary preparation reuse more work. ([#86](https://github.com/inmzhang/bloq/pull/86), [#92](https://github.com/inmzhang/bloq/pull/92), [#93](https://github.com/inmzhang/bloq/pull/93), [#97](https://github.com/inmzhang/bloq/pull/97))
- **Module connections** now combine the Hadamards on both child ports
  and the connecting pipe by parity. Use `->` when the ports already supply
  the desired basis change. Close open ports before root validation, or use
  `validate_structure()` to check geometry while editing a module. ([#73](https://github.com/inmzhang/bloq/pull/73))
- **BLOQIR 2** is required for both text and binary programs. Observable
  products apply inline terms, ordered readout recipes and then compose
  inputs in ascending slot order. Folded parity representations can change
  while expanded readouts and frame corrections retain their meaning. ([#80](https://github.com/inmzhang/bloq/pull/80))

### Python and CLI

- **Observable construction** takes a fourth argument, `recipes`. Pass
  `[]` for inline-only observables and update positional pattern matches.
  `.measurements` and `.operators` expose inline terms. Resolve the remaining
  terms with `program.recipe(id)` for each ID in `.recipes`. ([#80](https://github.com/inmzhang/bloq/pull/80))
- Python builds no longer require a C++ compiler for Stim remapping.
  Remapping preserves literal `MPAD` bits, bounds repeat expansion and
  rejects zero or out-of-range lookbacks and non-finite coordinate shifts.
  ([#82](https://github.com/inmzhang/bloq/pull/82))
- Heavy Python calls release the GIL. Measurement-column iteration, hashes
  and zero-noise options are more consistent. The CLI checks output paths
  for aliases and duplicate destinations before writing files. ([#74](https://github.com/inmzhang/bloq/pull/74), [#75](https://github.com/inmzhang/bloq/pull/75), [#78](https://github.com/inmzhang/bloq/pull/78))

### Rust migration

- **Building from source** requires Rust 1.100.0 or later. If you name
  `smallvec` types directly, upgrade to version 2, remove the `union`
  feature and replace `SmallVec<[T; N]>` with `SmallVec<T, N>`. ([#98](https://github.com/inmzhang/bloq/pull/98))
- **Readout recipes** are part of `ClassicalNode::Observable`. Pass
  `program.recipes()` to `SubGraph::resolve_classical` and
  `SubGraph::resolve_value`. Use `readout_measurements` and
  `readout_operators` to include pooled terms. ([#80](https://github.com/inmzhang/bloq/pull/80))
- **Visualization** moved from `bloq_graph` to `bloq_viz`. Replace the
  facade's `gltf` feature with `viz` and import `BlockGraphVizExt` and
  `ActionDagVizExt` for method syntax. Handle `VizError` for rendering and
  include a wildcard arm when matching `StimEmissionError`, `StimNoiseError`,
  `StimVerifyError`, `VizError` or `SimError`. ([#81](https://github.com/inmzhang/bloq/pull/81))
- **Simulation** now uses `bloq_sim` in place of `ticit`. Import simulator
  types from `bloq::sim` or `bloq_vm::sim`, use `Instruction` in place of
  `EngineInstruction`, and read Pauli factors with `num_qubits()`,
  `x_words()` and `z_words()`. Use `set()` to update factors and
  `set_rng_state(other.rng_state())` to copy RNG state. Traces report
  `metadata.backend = "bloq_sim"` and seeded results can differ.
  `rank()` reports the largest component support. Use
  `effective_rank()` for the saturating product across components. ([#84](https://github.com/inmzhang/bloq/pull/84))
- **Boolean decision IDs** now encode polarity in the low bit. Use
  `DecisionId::from_node_index` to construct a regular edge and
  `BooleanDecisionDiagram::node(id)` to read a node with its polarity
  applied. Negation is constant-time and spends no Boolean work budget. ([#76](https://github.com/inmzhang/bloq/pull/76))
- **Native verification** uses `stim` 0.5 and a C++20 compiler. Update
  direct dependencies if you pass noise models or handle `stim::StimError`.
  The default boundary handler expands repeats and resolves coordinate
  shifts. Override `noisy_circuit_skipping_mpp_boundaries` to keep compact
  repeats in chunks without feedback. ([#99](https://github.com/inmzhang/bloq/pull/99))

### Editor and documentation

- Tabs own their documents and route asynchronous results by stable tab
  IDs. Browser recovery loads its WASM only when needed. ([#79](https://github.com/inmzhang/bloq/pull/79), [#83](https://github.com/inmzhang/bloq/pull/83), [#96](https://github.com/inmzhang/bloq/pull/96))
- **Custom web builds** must install the `wasm-bindgen-cli` version reported
  by `just _wasm-bindgen-version`, run `just web-worker` before Bevy and ship
  `build/bloq_editor_worker.js` and `build/bloq_editor_worker.wasm`.
  The main module no longer exports worker functions. `just web` and
  `just site` build both modules. ([#83](https://github.com/inmzhang/bloq/pull/83))
- The User Guide sidebar follows the reading map and groups module case
  studies under Modules. Installation, tutorials and downloads now point to
  0.3.0. ([#87](https://github.com/inmzhang/bloq/pull/87), [#100](https://github.com/inmzhang/bloq/pull/100))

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
