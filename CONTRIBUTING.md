# Contributing

Start with the [source setup](docs/getting-started/installation.md#source-and-development-setup)
for the pinned Rust toolchain, Python environment, and development tools.

```sh
just check
just py-develop
```

Describe the behavior changed and the checks used to verify it. Breaking APIs
require coordinated changes to callers, examples, documentation, and release
notes. Preserve each release's documentation and API reference.

Release-plz generates `CHANGELOG.md`. Curate pending notes only in a held release
PR as described in [Releasing](docs/releasing.md#changelog); preserve released entries
and generated version headings. Record release-note details
in Conventional Commit messages and compatibility changes in `BREAKING CHANGE:`
footers; keep migration guidance in the relevant user documentation. Notes cover
the whole repository and group changes by Conventional Commit scope. Use
`python`, `rust`, `editor`, `cli`, `ci`, `docs`, or `deps` to identify the affected
area, including dependency-only fixes such as `fix(editor): ...`. Unscoped
commits remain visible under General. See [changelog generation](docs/releasing.md#changelog).
`just changelog` previews generated notes without writing the file.

Before squash-merging, review the final message, which defaults to the PR title
and description. Summarize this PR only, without copied commit stacks; consolidate
migration guidance into one `BREAKING CHANGE:` footer and retain `Assisted-by:`
trailers. The required **Release metadata** check validates structure, not factual
accuracy. Review the diff and generated notes too; see
[release safeguards](docs/releasing.md#changelog) for enforcement and curation.

## Issues and pull requests

Use the [bug report](.github/ISSUE_TEMPLATE/bug_report.md),
[feature request](.github/ISSUE_TEMPLATE/feature_request.md), or
[question](.github/ISSUE_TEMPLATE/question.md) template when opening an issue.
Pull requests use the [PR template](.github/pull_request_template.md); describe
the change and record the checks you ran. These templates are adapted from
[TQEC's issue templates](https://github.com/tqec/tqec/tree/main/.github/ISSUE_TEMPLATE)
and [PR template](https://github.com/tqec/tqec/blob/main/.github/pull_request_template.md).

## Contributor agreement

By submitting an issue or pull request, you confirm that you created the
contribution or have the right to submit it, and license it under this project's
[Apache-2.0 license](LICENSE). Check the contributor agreement in the template.

## AI-assisted contributions

AI-assisted contributions are welcome. Review all generated code, documentation,
issue text, and pull request text before submitting. You remain responsible for
the contribution's correctness, security, and quality. Disclose the tool and
exact model identifier used, and how they assisted, in the issue or pull request.

Select exactly one AI acknowledgement option in the template. If you did not use
AI tools, select `No`; no AI disclosure details or `Assisted-by:` trailers are
required. If you used AI tools, complete the disclosure and review the generated
content before selecting `Yes`.

For each AI-assisted commit, include an `Assisted-by:` git trailer identifying
the tool and model:

```text
Assisted-by: <tool> (<model>)
```

Use the exact model identifier reported by the tool in both trailers and
disclosures. A family label such as `GPT-6` is not sufficient. For example:

```text
Assisted-by: Codex (gpt-6.1-sol)
```

Keep the human contributor as the commit author; credit AI tools with
`Assisted-by:`, rather than `Co-authored-by:`. Complete the AI contribution
acknowledgement in the template. This policy is adapted from
[Clifft's contribution guidelines](https://github.com/unitaryfoundation/clifft/blob/main/docs/development/contributing.md).

### Model identifier retrieval

Before committing or publishing AI-assisted work, retrieve exact model identifiers
from runtime metadata. Disclose each contributing model and role, and credit it
in the relevant commits' `Assisted-by:` trailers.

For local Codex sessions:

1. Find the rollout JSONL matching `CODEX_THREAD_ID` under
   `${CODEX_HOME:-$HOME/.codex}/sessions/`.
2. Read `payload.model` from contributing `turn_context` records; repeat for
   other contributing chats or agents. Copy identifiers verbatim.

Use equivalent runtime metadata in other environments. Never infer identifiers
from config defaults, model lists, family names, or examples. Do not publish logs.

If retrieval fails or is ambiguous, prepare the changes and report the blocker
before committing or publishing. Never guess or publish an "unavailable" fallback.

## Documentation scope

Document supported behavior, APIs, usage, and reproducible benchmarks.
Keep investigation notes and experiment reports out of the public documentation.

## Verification

```sh
just ci-fast       # formatting, Python lint, and script tests; no project build
just fmt-check
just test <crate>  # clippy, nextest, and doctests; all features, locked
just py-test      # Python bindings
just py-lint      # Ruff: package, tests, examples, and repository tools
just py-typecheck # mypy: Python package and generated native stubs
just ci-python    # Python lint, types, tests, and docs, one extension build
just ci-site      # Python docs and web editor compilation (requires the WASM target)
just doc-test     # Rust examples from the facade, simulator, and guides
just ci           # all native CI suites, including MSRV and Python docs
```

Root Cargo commands without `-p` or `--workspace`, such as `cargo build` and
`cargo test`, skip `bloq_editor` (Bevy), `bloq_editor_worker`, `bloq_py`
(libpython), and `xtask`.
Pass `-p <crate>` or `--workspace` to include them. `just check`, `just lint`,
and `just test` without a crate name already select the whole workspace.

`bloq_sim` is optimized in dev/test builds to keep physical execution checks fast.
Debug assertions and integer overflow checks remain enabled. Dev/test builds
keep only line-table debug information, as in CI; set
`CARGO_PROFILE_DEV_DEBUG=full` for one command when a debugger needs variable
values.

PRs run quick checks automatically. Maintainers approve the full checks selected
for the changed files; the required `CI` status passes when those checks succeed.
Manual CI runs check every suite. For website publication, see
[Website maintenance](docs/site-maintenance.md#publish-a-reviewed-build).
Full website assembly runs daily or on demand. CI uses a faster Windows smoke
build without LTO; release binaries retain the production profile. Release-only
recipes live in `tools/release.just`, so editing them does not select native builds.

Use `just test-full` for ignored or slow tests in release mode. `just fidelity`
checks signed Clifford generators, exact non-Clifford states and the larger
stabilizer instruments in `bloq_vm/tests`. Graph-level checks use QuiZX.

`just py-test` recompiles the cases in `bloq_py/tests/test_distance_certificates.py`,
checks the detector error model hashes and replays each minimum fault set in
Stim. Witness indices count error instructions from zero in the undecomposed
model. Each record stores the patch distance `d` separately from the certified
circuit distance `lower_bound`. For example, the temporal Y cases have a
six-fault witness at `d = 7` and a seven-fault witness at `d = 9`.
Only regeneration runs the solver.
To repeat the lower bound search and refresh the certificates, use a
clean [TropiDist](https://github.com/Fanerst/tropidist) checkout and a C compiler.

```sh
git clone https://github.com/Fanerst/tropidist.git target/tropidist
git -C target/tropidist checkout --detach b03ec2d4077f287f89f97b5c2c16ce5ce17c2c58
just distance-certificates
```

Use ideal T-source proxies for ordinary VM tests: set
`CompileConfig::with_prepare_t_with_mpps(true)` in Rust or
`prepare_t_with_mpps=True` in Python. Execute full cultivation circuits when
the test specifically covers cultivation or its native factory retry protocol.
Prose-only edits need a diff and link review; changed Rust API examples need
doctests. Keep regression tests that protect behavior rather than private layout.

Python stubs are generated from Rust annotations with `just py-stub`; do not
edit them by hand. Build the Python reference with `just py-docs`.
Ruff and mypy use locked dependencies managed by uv. Ruff runs without building
the Python extension.

## Extending Bloq

| Change | Start here |
| --- | --- |
| Source geometry, actions, or modules | [Block graphs](docs/graphs/concepts.md), [BLOG](docs/graphs/blog.md), and [modules](docs/modules/index.md) |
| Readout or compiler behavior | [Correlation surfaces](docs/theory/correlation-surfaces.md) and [compilation](docs/theory/compilation.md) |
| IR, emission, or execution | [Bloq IR](docs/backends/ir.md), [Backend Emission](docs/backends/emission.md), and [VM](docs/backends/vm.md) |
| Performance changes | [Benchmarking](docs/development/benchmarks.md) |

Use `#[non_exhaustive]` on new public Rust error enums by default so adding
diagnostics preserves compatibility. Keep an enum exhaustive when callers
must handle every variant for correctness, as with `BloqNodeKind`. Document
that requirement alongside the enum.

New gallery entries need an expected QuiZX map in
`bloq_graph/tests/verify_gallery.rs` and a shared fixture in `bloq_test`.
Physical and Stim coverage remains data-driven from that corpus. Keep
paper-specific experiment settings outside compiler and VM defaults.

Use Conventional Commits when making a commit. Publication is a separate
maintainer action covered by [releasing](docs/releasing.md).
