---
name: bloq-update-deps
description: Perform routine dependency updates for the Bloq project using its Renovate dashboard, upstream migration guides, focused code improvements, and compatibility checks. Use when asked to refresh or upgrade Bloq dependencies.
---

# Bloq dependency updates

Work from the current Bloq checkout root. Follow `AGENTS.md`, `CONTRIBUTING.md`, and the current `justfile` and GitHub workflows.

Never patch, vendor, fork, or backport third-party dependencies. Resolve dependency issues solely through released upstream versions or supported configuration changes; otherwise defer the update and report the blocker. Never suppress security advisories merely to pass CI.

For `cargo audit` failures, inspect the advisory, resolved feature graph on every supported target, and upstream call sites. If the vulnerable code path is demonstrably unreachable, record a temporary advisory-specific exception in `.cargo/audit.toml` stating the reviewed versions, enabled features, unreachability rationale, and upstream removal condition. Keep exceptions configuration-only without custom wrapper scripts. If reachability is uncertain, defer or revert the update. Report pre-existing advisories separately from regressions introduced by the candidate update. Reassess all exceptions whenever dependencies or features change, and run `just audit`.

1. **Refresh the queue.** Read [Dependency Dashboard #9](https://github.com/inmzhang/bloq/issues/9), including comments and linked PRs (`gh issue view 9 --repo inmzhang/bloq --json title,body,comments,url`). Compare candidates against `Cargo.toml`, `Cargo.lock`, `docs/examples/Cargo.lock`, `bloq_py/pyproject.toml`, `bloq_py/uv.lock`, `rust-toolchain.toml`, and open PRs. Skip already-applied updates. If the dashboard cannot be fetched, report the blocker rather than relying on cached state. Work on a `chore/` or area-scoped feature branch, never directly on `main`.

2. **Audit compatibility before editing.** Read upstream changelogs and migration guides across the full version range, including breaking `0.x` bumps; inspect upstream diffs if release notes are absent. Check MSRV (`rust-version` in `Cargo.toml`), target restrictions (`wasm32-unknown-unknown`, Linux/macOS/Windows), and coupled dependency families:
   - **Bevy ecosystem**: `bevy`, `bevy_egui`, `bevy_rich_text3d`, `winit`, and `glam`. Note that `bloq_graph` exposes `glam::IVec3` in its public API, so workspace `glam` must match the exact minor version re-exported by `bevy`.
   - **Python bindings**: `pyo3`, `pyo3-stub-gen`, `maturin`, and Sphinx/`sphinx-immaterial` constraints in `bloq_py/pyproject.toml`.
   If an update forces a breaking public API or architectural invariant change (such as a `glam` or `quizx` major bump in public signatures), stop, explain the impact, and obtain human confirmation if architectural invariants are affected.

3. **Apply minimal, complete updates.** Group coupled families together and keep unrelated updates separate. Update manifests and all affected lockfiles (`Cargo.lock`, `docs/examples/Cargo.lock` when facade transitive dependencies move, and `bloq_py/uv.lock`) with package-manager commands. When an upstream type retains its name while changing representation or precision (for example, exact integers to floating-point scalars), audit every call site—not only compile errors—to prevent hash-order or tolerance regressions. Regenerate derived artifacts rather than editing them by hand:
   - Python type stubs: `just py-stub`
   - Third-party license notices (both root `THIRD-PARTY-NOTICES.txt` and wheel `bloq_py/THIRD-PARTY-NOTICES.txt`): `uv run --no-project python tools/third_party_licenses.py` (reviewing `tools/third_party_licenses.json` when crates omit packaged license files, then verifying with `just licenses-check`)
   - Never hand-edit `CHANGELOG.md`.

4. **Verify per group and across the workspace.** Use locked dependency resolution throughout:
   - Security and licenses: `just audit` and `just licenses-check`
   - Fast script and lint checks: `just ci-fast`
   - Rust workspace and MSRV: `just ci-rust` and `just msrv` (plus `cargo check --locked --manifest-path docs/examples/Cargo.toml` when Rust dependencies change)
   - Python bindings and docs: `just ci-python`
   - Editor and WASM worker (whenever Bevy, rendering, input, file-dialog, `wasm-bindgen`, or shared crates used by the editor change):
     - `just test bloq_editor` and `just test bloq_editor_worker`
     - `cargo build --locked --release -p bloq_editor`
     - `just ci-site`
     - Run `just site` and `just site-check` for full web bundle and privacy/ABI checks. In `tools/site.py`, `check_editor_assets` requires `bloq_editor_worker.js` and `bloq_editor_worker.wasm`, rejects `*_in_worker` exports in `bloq_editor.js`, and checks both WASM modules for build host paths. A standalone `bevy build` skips these checks and `check_links_and_privacy`.
   Smoke-test desktop and WebGPU browser rendering, file I/O, and live BLOG worker analysis when available; report any unverified platform or runtime check explicitly rather than waiving it.

5. **Close with evidence.** Inspect `git status` and `git diff` for stray edits. Report old→new versions, upstream release notes, code/lockfile/license migrations, exact verification commands and outcomes, and any deferred candidates with concrete blockers. Follow `AGENTS.md` and `CONTRIBUTING.md` for Conventional Commit scopes (`deps`, or the affected functional scope such as `fix(editor): ...` for targeted fixes) and runtime-verified `Assisted-by:` trailers.
