default:
    @just --list --justfile {{ justfile() }}

import 'tools/release.just'

[group('security')]
audit:
    cargo audit

[group('development')]
build crate="": (lint crate)
    cargo build {{ if crate != "" { "-p " + crate } else { "" } }}

[group('development')]
check crate="":
    cargo check {{ if crate != "" { "-p " + crate } else { "--workspace" } }} --locked

[group('development')]
check-no-default:
    cargo check -p bloq --no-default-features --locked

# Reject undocumented or broken public Rust API docs.
[group('development')]
doc-check:
    RUSTDOCFLAGS="-D warnings -D missing_docs" cargo doc --workspace --all-features --no-deps --locked

# Check the facade and simulator Markdown examples without building the editor.
[group('development')]
doc-test:
    # The simulator embeds its README as crate-level documentation.
    RUSTDOCFLAGS="-D warnings -D missing_docs" cargo doc -p bloq_sim --all-features --no-deps --locked
    cargo test --doc -p bloq -p bloq_sim --all-features --locked

# Check the inherited workspace MSRV by selecting the facade by name.
[group('development')]
msrv:
    cargo +"$(just _msrv-version)" check --workspace --all-targets --all-features --locked

# Read the workspace MSRV inherited by the facade.
[group('development')]
_msrv-version:
    @cargo metadata --no-deps --format-version 1 | jq --raw-output '.packages[] | select(.name == "bloq") | .rust_version'

[group('development')]
clean:
    cargo clean

# show test coverage (requires https://lib.rs/crates/cargo-llvm-cov)
[group('development')]
coverage:
    PYTHONHOME="$(python3 -c 'import sys; print(sys.base_prefix)')" cargo llvm-cov nextest --workspace --open

# show dependencies of this project
[group('development')]
deps:
    cargo tree

# combined-suite compile benchmarks; the default filter keeps the fine-grained
# `compile-case/*` groups out (run those via `just bench-cases` or `bench-all`)
[group('development')]
bench filter="^compile/" case_query="":
    BLOQ_TEST_CASE_QUERY="{{ case_query }}" cargo bench -p bloq_compile --bench bench {{ if filter != "" { "-- " + filter } else { "" } }}

[group('development')]
bench-stim-emit filter="^backend/" case_query="bench-core":
    BLOQ_TEST_CASE_QUERY="{{ case_query }}" cargo bench -p bloq_stim --bench bench {{ if filter != "" { "-- " + filter } else { "" } }}

[group('development')]
bench-list filter="" case_query="":
    cargo run -q -p xtask -- list-scenarios {{ if filter != "" { "--filter " + filter } else { "" } }} {{ if case_query != "" { "--case-query " + case_query } else { "" } }}

# run the fine-grained per-case benchmark groups (one group per fixture);
# narrow with e.g. `just bench-cases cube_line`
[group('benchmark')]
bench-cases fixture="":
    cargo bench -p bloq_compile --bench bench -- "compile-case/{{ fixture }}"
    cargo bench -p bloq_stim --bench bench -- "backend-case/{{ fixture }}"

# run everything: combined suites plus all per-case groups
[group('benchmark')]
bench-all:
    cargo bench -p bloq_compile --bench bench
    cargo bench -p bloq_stim --bench bench

# list the case slugs used in per-case benchmark IDs and profile paths
[group('benchmark')]
bench-case-list:
    cargo run -q -p xtask -- list-cases --compile-ready --slugs

# perf-record one case (slug from `just bench-case-list`, or `all`) and emit
# target/benchmark/profiles/<stage>/<case>-d<distance>/{flamegraph.svg,report.txt}
[group('benchmark')]
profile-case case="all" stage="compile" distance="11" duration="5" warmup="2":
    RUSTFLAGS="-Cforce-frame-pointers=yes" cargo build --profile profiling -p bloq_stim --example profile_case
    mkdir -p target/benchmark/profiles/{{ stage }}/{{ case }}-d{{ distance }} tmp/perf
    perf record -e cpu-clock -F 999 -g --call-graph fp -o tmp/perf/{{ stage }}-{{ case }}-d{{ distance }}.perf -- target/profiling/examples/profile_case --stage {{ stage }} --case {{ case }} --distance {{ distance }} --duration-secs {{ duration }} --warmup {{ warmup }}
    flamegraph --perfdata tmp/perf/{{ stage }}-{{ case }}-d{{ distance }}.perf -o target/benchmark/profiles/{{ stage }}/{{ case }}-d{{ distance }}/flamegraph.svg --title "{{ stage }} {{ case }} d{{ distance }}"
    perf report --stdio --no-children --sort=symbol -i tmp/perf/{{ stage }}-{{ case }}-d{{ distance }}.perf --percent-limit 0.5 > target/benchmark/profiles/{{ stage }}/{{ case }}-d{{ distance }}/report.txt

# record a samply profile for one case (view with `samply load <file>`)
[group('benchmark')]
profile-case-samply case="all" stage="compile" distance="11" duration="5" warmup="2":
    RUSTFLAGS="-Cforce-frame-pointers=yes" cargo build --profile profiling -p bloq_stim --example profile_case
    mkdir -p target/benchmark/profiles/{{ stage }}/{{ case }}-d{{ distance }}
    samply record --save-only -o target/benchmark/profiles/{{ stage }}/{{ case }}-d{{ distance }}/profile.json.gz -- target/profiling/examples/profile_case --stage {{ stage }} --case {{ case }} --distance {{ distance }} --duration-secs {{ duration }} --warmup {{ warmup }}

# profile every per-case workload plus the combined suite for one stage
[group('benchmark')]
profile-all stage="compile" distance="11" duration="5":
    #!/usr/bin/env bash
    set -euo pipefail
    for slug in $(cargo run -q -p xtask -- list-cases --compile-ready --slugs) all; do
        just profile-case "$slug" {{ stage }} {{ distance }} {{ duration }}
    done

# Fuzzy-match case names and aliases across the full corpus, including analysis-only cases.
[group('development')]
test-case-list filter="":
    cargo run -q -p xtask -- list-cases {{ if filter != "" { "--filter " + quote(filter) } else { "" } }}

[group('development')]
docs crate="":
    cargo doc --no-deps --open {{ if crate != "" { "-p " + crate } else { "--workspace --exclude bloq_editor --exclude bloq_editor_worker" } }}

[group('development')]
fmt:
    cargo fmt

[group('development')]
fmt-check:
    cargo fmt --all -- --check

# lint the sources
[group('development')]
lint crate="":
    cargo clippy {{ if crate != "" { "-p " + crate } else { "--workspace" } }} --all-targets --all-features --locked -- -D warnings

[group('development')]
lint-autocorrect crate="":
    cargo clippy --fix {{ if crate != "" { "-p " + crate } else { "--workspace" } }} --all-targets --all-features --allow-dirty "$@"

# detect undefined behavior with miri (requires https://github.com/rust-lang/miri)
[group('security')]
miri:
    cargo +nightly miri test --workspace

# check, full test matrix, lint, miri
[group('development')]
pre-release: check test-full lint audit miri

# Build the workspace once per test runner. Explicit --doc also checks bloq_py
# for accidental Rust examples in the Python docstrings.
[group('development')]
test crate="": (lint crate) (_nextest (if crate != "" { "-p " + crate } else { "--workspace" })) (_doctests crate)

_nextest packages="--workspace":
    PYTHONHOME="$(python3 -c 'import sys; print(sys.base_prefix)')" cargo nextest run {{ packages }} --all-features --locked --no-fail-fast

_doctests crate="":
    case {{ quote(crate) }} in \
        bloq_editor|xtask) echo 'skipping Rust doctests (binary-only crate)' ;; \
        *) cargo test --doc {{ if crate != "" { "-p " + crate } else { "--workspace" } }} --all-features --locked ;; \
    esac

# Run every native CI suite locally; Actions gives each its own job and budget.
[group('development')]
ci: ci-fast ci-rust msrv ci-python

# No project compilation; safe to run before approving the full CI suites.
[group('development')]
ci-fast: fmt-check py-lint editor-package-check release-build-check
    python3 tools/test_check_ci.py
    python3 tools/test_site.py
    python3 tools/test_changelog.py

[group('development')]
ci-rust: ci-rust-check _nextest _doctests

[group('development')]
ci-rust-check: licenses-check _check-defaults check-no-default doc-check lint

# Use the same package selection for both runners. Including the binary-only
# editor in doctests would change shared dependency features and rebuild them.
_core_packages := "--workspace --exclude bloq_editor"

[group('development')]
ci-test-core: (_nextest _core_packages)
    cargo test --doc {{ _core_packages }} --all-features --locked

[group('development')]
ci-test-editor: (_nextest "-p bloq_editor")

# The editor has no optional features. Clippy checks its native build below,
# and the Windows and WASM jobs build it with default features.
_check-defaults:
    cargo check --workspace --exclude bloq_editor --locked

# Full optimized website assembly and publication run separately.
[group('website')]
ci-site: py-docs ci-web

[group('website')]
ci-web:
    # Keep the standalone worker ABI out of the editor's feature set.
    cargo check -p bloq_editor --target wasm32-unknown-unknown --locked
    cargo check -p bloq_editor_worker --target wasm32-unknown-unknown --locked

[group('python')]
ci-python: py-lint py-check

# The docs group includes the default dev group. Keep Sphinx available to pytest.
[group('python')]
py-check: py-docs _py-typecheck _py-test

# release build for the full matrix, including slow Stim distance searches
[group('development')]
test-full:
    PYTHONHOME="$(python3 -c 'import sys; print(sys.base_prefix)')" cargo nextest run --release --workspace --all-features --locked --run-ignored all --no-fail-fast

# Signed Clifford flows, small exact maps, factories and the native stabilizer sweep.
[group('development')]
fidelity:
    cargo nextest run --release -p bloq_vm --test verify_exact_fidelity --test verify_gallery_physical --test verify_choi --all-features --locked --run-ignored all --no-fail-fast

# Recompute full DEM distances and replay minimum fault sets (see CONTRIBUTING.md).
[group('development')]
distance-certificates tropidist="target/tropidist": py-develop
    test "$(git -C "{{tropidist}}" rev-parse HEAD)" = b03ec2d4077f287f89f97b5c2c16ce5ce17c2c58
    PYTHONPATH="{{tropidist}}" OMP_NUM_THREADS=1 uv run --project bloq_py --no-sync python bloq_py/tests/test_distance_certificates.py

[group('development')]
upgrade:
    cargo upgrade

[group('development')]
machete:
    cargo machete

[group('development')]
cloc:
    cloc bloq bloq_cli bloq_circuit bloq_compile bloq_sim bloq_vm bloq_editor bloq_editor_worker bloq_graph bloq_ir bloq_stim bloq_test bloq_utils bloq_viz bloq_py xtask docs --exclude-ext svg --exclude-dir=.venv,build

# build + install bloq (editable) into the uv-managed bloq_py/.venv,
# with locked dev dependencies
[group('python')]
py-develop:
    uv sync --project bloq_py --group dev --locked

[group('python')]
py-lint:
    UV_PROJECT_ENVIRONMENT="{{ justfile_directory() }}/target/py-lint" uv run --project bloq_py --locked --only-group dev ruff check --config bloq_py/pyproject.toml bloq_py/python bloq_py/tests bloq_py/examples tools bloq_editor/desktop

[group('python')]
py-typecheck: py-develop _py-typecheck

_py-typecheck:
    uv run --project bloq_py --no-sync mypy --config-file bloq_py/pyproject.toml

[group('python')]
py-build:
    uv run --no-project python tools/release_build.py uv build bloq_py --wheel --out-dir target/wheels -C maturin.build-args=--locked

[group('python')]
py-sdist:
    uv build bloq_py --sdist --out-dir target/wheels

# Generate annotated stubs and strip trailing whitespace. PYTHONHOME locates
# stdlib on relocatable Python installs; perl supports both BSD and GNU hosts.
[group('python')]
py-stub:
    PYTHONHOME="$(python3 -c 'import sys; print(sys.base_prefix)')" cargo run -p bloq_py --features stub-gen --bin stub_gen
    find bloq_py/python/bloq -name '*.pyi' -exec perl -pi -e 's/[ \t]+$//' {} +

[group('python')]
py-test: py-develop _py-test

_py-test:
    uv run --project bloq_py --no-sync pytest bloq_py/tests

# build the Python API reference: reread autodoc after rebuilding Rust docstrings
[group('python')]
py-docs:
    uv sync --project bloq_py --group docs --locked
    uv run --project bloq_py --no-sync sphinx-build -E -W --keep-going -d target/doctrees -b html docs target/site/docs/dev

# Assemble the homepage, versioned docs, both APIs, and the browser editor.
[group('website')]
site *args:
    python3 tools/site.py build {{ args }}

# Fast documentation preview; full `site` is the publication gate.
[group('website')]
site-docs:
    python3 tools/site.py build --docs-only

[group('website')]
site-check:
    python3 tools/test_site.py
    python3 tools/site.py check

[group('website')]
site-preview:
    python3 -m http.server 8000 --directory target/site

[group('editor')]
editor:
    cargo run -p bloq_editor

# Package the native editor with its desktop icon (macOS .app or Linux launcher).
[group('editor')]
editor-package:
    #!/usr/bin/env bash
    set -euo pipefail
    python3 tools/release_build.py cargo build -p bloq_editor --release --locked
    editor_target=$(rustc -vV | sed -n 's/^host: //p')
    python3 bloq_editor/desktop/package.py build target/release/bloq_editor "$editor_target"

[group('editor')]
editor-icons:
    uv run --with pillow bloq_editor/assets/icons/generate.py

[group('editor')]
editor-package-check:
    python3 bloq_editor/desktop/package.py check

[group('development')]
release-build-check:
    uv run --no-project python tools/test_release_build.py
    python3 tools/post_release.py --check

[group('development')]
licenses-check:
    cargo fetch --locked
    uv run --no-project python tools/third_party_licenses.py --check

# Match the CLI to the schema version used by the workspace.
[group('editor')]
_wasm-bindgen-version:
    @python3 -c 'import tomllib; packages = tomllib.load(open("Cargo.lock", "rb"))["package"]; version, = [p["version"] for p in packages if p["name"] == "wasm-bindgen"]; print(version)'

[group('editor')]
web-worker:
    python3 tools/site.py worker

[group('editor')]
web: web-worker
    bevy run -p bloq_editor --bin bloq_editor web --bundle --open
