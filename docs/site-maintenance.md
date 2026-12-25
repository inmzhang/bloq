# Website Maintenance

The Bloq website (`bloqec.com`) is assembled by `tools/site.py` from one
documentation source tree (`docs/`): Sphinx renders MyST Markdown chapters and
stub-typed Python autodoc, `cargo doc` generates the multi-crate Rust API
reference, and Bevy + `wasm-bindgen` bundle the WebGPU browser editor and its
standalone headless worker.

## Local build and preview

Ensure the pinned Rust toolchain, `uv` environment, and (for full site builds)
`wasm32-unknown-unknown`, `bevy_cli`, and matching `wasm-bindgen-cli` are
installed (see [Installation](getting-started/installation.md#web-editor-development)).

```sh
just site-docs      # Fast Sphinx-only preview -> target/site/docs/dev/
just site-preview   # Serve target/site/ at http://localhost:8000
```

:::{note}
`just site-docs` (`tools/site.py build --docs-only`) builds **only** the Sphinx
HTML chapters and Python API reference under `/docs/dev/`. It omits `/editor/`
and `/docs/dev/api/rust/`, and link validation skips those subpaths in
`--docs-only` mode.
:::

Before publishing or reviewing navigation/bundling changes, assemble and audit
the complete distribution:

```sh
just site           # Sphinx + rustdoc + bloq_editor_worker WASM + bloq_editor web bundle
just site-check     # Unit tests + manifest, local link/anchor, WASM ABI, and host-path privacy checks
```

`tools/site.py` compiles `bloq_editor_worker` in an isolated Cargo invocation
with `--remap-path-prefix` (and `wasm-opt` when available) prior to bundling
`bloq_editor`, rejecting any bundle that leaks host filesystem paths, private
repository tokens, `.doctrees` caches, or `*_in_worker` symbols in
`bloq_editor.js`. An existing remapped editor bundle may be supplied via
`just site --editor-bundle target/bevy_web/web-release/bloq_editor`.

## Authoring chapters, directives, and API references

- **Navigation:** Top-level tabs are declared in `docs/index.md`; User Guide
  chapters and tutorials are ordered in `docs/user-guide.md` (with Material
  sidebar reparenting in `docs/conf.py` tested by
  `bloq_py/tests/test_docs.py`).
- **Executable examples:** Maintain tested scripts in `docs/examples/` and embed
  them via `literalinclude`. After IR or API changes, regenerate saved
  `.bloqir`/`.stim`/`.txt`/`.svg` captures from a fresh `just py-develop` build
  and verify all examples in clean temporary directories.
- **Custom Sphinx directives (`docs/conf.py`):**
  - `{bloq-view} <name>` — interactive 3D viewer from a gallery ID or
    `:source: <path>`, with mutually exclusive `:modules:`,
    `:surface: <Pauli-word>`, or `:measurement: <name>` (projects structural
    branches to `true` arms), plus optional `:pop-faces:`.
  - `{gallery-blog} <gallery_id>` — canonical resolved `BLOG` source.
  - `{detector-slices} <case_name>` — compiled physical detector-slice SVG
    and source/Stim download links from `docs/_static/constructions/manifest.json`.
- **Generated APIs:** Run `just py-stub` after modifying PyO3 signatures,
  `just py-docs` to verify Sphinx (`-W`), and `just doc-check` (`-D warnings -D missing_docs`)
  for Rust. Every public symbol in `bloq.__all__` and `bloq.ir.__all__` must
  appear exactly once in `docs/api/python.rst`; legacy `_autosummary` and
  `/pydoc/` URLs redirect automatically.

## Versioned release snapshots and publication

| Hosted subpath | Origin |
| --- | --- |
| `/docs/dev/` (and `/` redirect) | Current `main` development build |
| `/docs/<TAG>/` | Immutable snapshot built in isolation from Git tag `<TAG>` |
| `/docs/stable/` | Alias copy of the explicitly promoted `<TAG>` snapshot |
| `/editor/` | Current WebGPU browser editor build |

```sh
just site --tag v0.2.0
just site --stable v0.2.0
```

Release snapshots build prose, Python bindings, and rustdoc exclusively from
their archived tag commit and cannot be overwritten by a different commit. In
GitHub Actions (`.github/workflows/website.yml`), `main` publishes daily at
02:47 UTC when new commits exist; manual dispatches support preview-only runs
(`publish=false`) as well as snapshot addition (`release_tag`) and stable
promotion (`make_stable`), always preserving existing release directories on
`gh-pages`. Manual dispatches default to `publish=false`. Preview the snapshot
and stable alias together.

```sh
gh workflow run website.yml --repo inmzhang/bloq --ref main -f release_tag=v0.2.0 -f make_stable=true -f publish=false
```

After verifying the preview artifact, deploy with the same tag and `publish=true`.

```sh
gh workflow run website.yml --repo inmzhang/bloq --ref main -f release_tag=v0.2.0 -f make_stable=true -f publish=true
```

## Visual and statistical asset generators

| Asset family | Generator script |
| --- | --- |
| Block-catalog SVG thumbnails | `tools/render_block_thumbnails.py` |
| Gallery Markdown pages and PNG thumbnails | `tools/render_gallery_examples.py` (requires `cargo build -p bloq_editor --locked` unless `--skip-thumbnails` is passed) |
| Physical construction `.blog`/`.stim`/`.svg` slices | `tools/render_construction_slices.py` |
| 2D ZX/paper companion SVGs | `tools/render_viewer_companions.py --paper-figures <dir>` |
| Retained tutorial experiment plots | `tools/plot_tutorial_results.py` |

Run Python generators via `uv run --project bloq_py --no-sync python <script>`.
After regenerating construction slices, run
`uv run --project bloq_py --no-sync python tools/test_construction_slices.py`
to check boundary measurements and patch growth.

Do not overwrite historical Monte Carlo archives or paper figures recorded in
`docs/assets/source-provenance.json` without updating their provenance SHA-256
records in lockstep.
