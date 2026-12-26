# Contributing

Follow the [source and development setup](docs/getting-started/installation.md#source-and-development-setup)
to install the pinned Rust toolchain, `uv`-managed Python environment, and
workspace tools (`just`, `cargo-nextest`).

```sh
just check
just py-develop
```

Pull requests should state the behavioral change and the verification commands
executed. Breaking API changes require coordinated updates across callers,
runnable examples, documentation, and `BREAKING CHANGE:` commit footers while
preserving retained release documentation and API redirects.

## Release notes and commit scopes

Release-plz generates `CHANGELOG.md` from repository-wide commit history using
`cliff.toml`. Do not edit `CHANGELOG.md` in feature PRs; curate pending notes
only on a held `release-plz-` PR as specified in
[Releasing](docs/releasing.md#changelog-generation-and-release-metadata), preserving released entries and
version headings. Preview pending notes locally with `just changelog`.

Use Conventional Commits with canonical functional scopes:

| Canonical scope | Changelog section | Accepted parser aliases |
| --- | --- | --- |
| `python` | Python API | `py` |
| `rust` | Rust API and compiler | `graph`, `compile`, `ir`, `stim`, `sim`, `vm` |
| `editor` | Editor | — |
| `cli` | CLI | — |
| `ci` | Workflows and packaging | `build`, `workflows`, `release` |
| `docs` | Documentation | — |
| `deps` | Dependencies | — |

Choose the affected functional scope even when only shared manifests change
(for example, `fix(editor): ...` for a workspace dependency update fixing an
editor defect). Unscoped `docs`, `ci`, and `build` commits route to their
corresponding sections; other unscoped commits appear under General.

Before squash-merging, edit the final commit message (which defaults to the PR
title and body) so it summarizes the PR concisely without pasted commit logs,
consolidates migration notes into a single `BREAKING CHANGE:` footer when
applicable, and retains all `Assisted-by:` trailers. The required **Release
metadata** workflow validates commit format, not technical accuracy.

## Issues, pull requests, and license

Open issues with the [bug report](.github/ISSUE_TEMPLATE/bug_report.md),
[feature request](.github/ISSUE_TEMPLATE/feature_request.md), or
[question](.github/ISSUE_TEMPLATE/question.md) template, and pull requests with
the [PR template](.github/pull_request_template.md) (adapted from
[TQEC](https://github.com/tqec/tqec)). By submitting an issue or pull request,
you confirm that you authored the contribution or have the right to submit it
under the repository's [Apache-2.0 license](LICENSE).

## AI-assisted contributions

AI-assisted contributions are welcome provided a human contributor reviews all
generated code, documentation, and issue/PR text and takes full responsibility
for correctness, security, and quality. Complete the AI acknowledgement section
in the template: select `No` if no AI tools were used, or `Yes` with tool/model
disclosure and `Assisted-by:` commit trailers if AI tools assisted.

Every AI-assisted commit must carry an exact `Assisted-by:` trailer (adapted
from [Clifft's contribution policy](https://github.com/unitaryfoundation/clifft/blob/main/docs/development/contributing.md)):

```text
Assisted-by: <tool> (<model>)
```

Keep the human contributor as commit author; never use AI `Co-authored-by:`
trailers. Use exact runtime model identifiers (for example,
`Codex (gpt-6.3-astra)`), never family labels such as `GPT-6`.

### Model identifier retrieval

Retrieve exact model identifiers from runtime metadata before committing or
publishing:

1. For local Codex sessions, locate the rollout JSONL matching
   `CODEX_THREAD_ID` under `${CODEX_HOME:-$HOME/.codex}/sessions/` and read
   `payload.model` from contributing `turn_context` records.
2. In other agent harnesses, read the equivalent runtime metadata for every
   contributing agent or subagent.

Never guess identifiers from configuration defaults, UI labels, or examples, and
never publish session logs. If exact retrieval fails or is ambiguous, leave the
changes uncommitted and report the blocker; never substitute `"unavailable"`.

## Documentation scope

Public documentation covers supported semantics, APIs, CLI/editor usage,
verification guarantees, and reproducible benchmarks. Keep ad-hoc debugging
logs and unreviewed experiment diaries out of `docs/`.

## Verification

```sh
just ci-fast       # rustfmt, Ruff, packaging/site/changelog unit tests (no Rust compile)
just fmt-check     # Rust formatting check
just test <crate>  # Clippy (-D warnings), nextest, and doctests (--all-features --locked)
just py-test       # pytest suite (including DEM distance-certificate verification)
just py-lint       # Ruff across bloq_py, tools/, and desktop packaging scripts
just py-typecheck  # mypy against package sources and generated .pyi stubs
just ci-python     # Ruff, mypy, Sphinx HTML build (-W), and pytest
just ci-site       # Sphinx HTML build plus wasm32 checks for editor and worker
just doc-test      # Rust doctests across bloq, bloq_sim, README.md, and docs
just ci            # Complete native CI gate (ci-fast, ci-rust, msrv, ci-python)
```

Root Cargo commands without `-p` or `--workspace` skip `bloq_editor`,
`bloq_editor_worker`, `bloq_py`, and `xtask`; pass `-p <crate>` or
`--workspace`, or use `just check`, `just lint`, and `just test`.

`bloq_sim` compiles with `opt-level = 3` in dev/test profiles while retaining
debug assertions and overflow checks. Dev/test builds emit `line-tables-only`
debug info; set `CARGO_PROFILE_DEV_DEBUG=full` when a debugger requires local
variable inspection.

Use `just test-full` for release-mode execution including `#[ignore]` suites,
and `just fidelity` for signed Clifford generators, exact non-Clifford channels,
and stabilizer instrument sweeps in `bloq_vm/tests`. Graph-level logical checks
use QuiZX (`bloq_graph/tests`). Routine VM execution tests should use ideal MPP
T-source proxies (`CompileConfig::with_prepare_t_with_mpps(true)` in Rust,
`prepare_t_with_mpps=True` in Python), reserving full cultivation circuits for
tests of cultivation and its native retry protocol.

`just py-test` recompiles the cases in
`bloq_py/tests/test_distance_certificates.py`, verifies their undecomposed
detector-error-model SHA-256 digests, and replays minimum fault witnesses in
Stim. Regenerating certificates from scratch requires a C compiler and the
pinned [TropiDist](https://github.com/Fanerst/tropidist) commit:

```sh
git clone https://github.com/Fanerst/tropidist.git target/tropidist
git -C target/tropidist checkout --detach b03ec2d4077f287f89f97b5c2c16ce5ce17c2c58
just distance-certificates
```

Regenerate Python type stubs from Rust annotations with `just py-stub` (never
hand-edit `.pyi` files) and third-party license notices with
`uv run --no-project python tools/third_party_licenses.py` (`just licenses-check`
verifies both root and wheel inventories). For `docs/` prose edits, run
`just py-docs` or `just site-docs` and review diffs and links; add
`just doc-test` for Rust Markdown examples, `just ci-python` for Python
docstring/API edits, and `just site` + `just site-check` for `tools/site.py`,
navigation, or editor-bundling changes.

Pull requests run fast checks automatically; maintainers approve path-selected
full suites (`.github/ci-paths.yml`), which satisfy the required `CI` check.
Ordinary PRs build and install Python packages without release optimization.
Their `smoke-*` artifacts are for testing only. In-repository release-plz PRs,
pushes to `main`, merge groups, manual CI runs and the PyPI workflow retain
production settings and the usual release artifact names.

## Extending Bloq

| Area | Entry points |
| --- | --- |
| Source geometry, actions, or modules | [Blocks and Pipes](docs/graphs/concepts.md), [Actions](docs/graphs/actions.md), [Modules](docs/modules/index.md), and [BLOG Format](docs/graphs/blog.md) |
| Readout planning or lowering | [Correlation Surfaces](docs/theory/correlation-surfaces.md) and [Compilation Pipeline](docs/theory/compilation.md) |
| IR, emission, simulation, or verification | [Bloq IR](docs/backends/ir.md), [Backend Emission](docs/backends/emission.md), [VM Verification](docs/backends/vm.md), and [Verification and Limitations](docs/backends/verification.md) |
| Documentation, examples, or website | [Quick Start](docs/getting-started/quickstart.md) and [Website Maintenance](docs/site-maintenance.md) |
| Performance and profiling | [Benchmarking](docs/development/benchmarks.md) |

Mark new public Rust error enums `#[non_exhaustive]` so adding diagnostic
variants remains backwards-compatible. Keep structural IR data enums (such as
`BloqNodeKind`) exhaustive when downstream backends must handle every variant
for soundness, and document that contract on the type.

New gallery entries require an expected QuiZX map in
`bloq_graph/tests/verify_gallery.rs`, a shared fixture in `bloq_test`, and
regenerated gallery assets (`tools/render_gallery_examples.py`). Keep
paper-specific experiment parameters outside default compiler and VM
configurations. Package publication and website promotion follow
[Releasing](docs/releasing.md) and [Website Maintenance](docs/site-maintenance.md).
