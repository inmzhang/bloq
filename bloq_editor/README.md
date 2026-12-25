# bloq_editor

Interactive 3D desktop and WebGPU browser editor for authoring surface-code
block graphs, editing live BLOG source, inspecting correlation surfaces and
action DAGs, and compiling to Bloq IR or Stim.

Open the hosted build at [bloqec.com/editor/](https://bloqec.com/editor/), or
launch from a repository checkout with `just editor` (desktop) or `just web`
(browser). See the
[installation guide](https://bloqec.com/docs/dev/getting-started/installation.html)
for platform prerequisites.

## Architecture and worker boundary

- **Tab ownership (`EditorTabs`).** `EditorTabs` is the sole resource owning
  open `EditorTab` documents. Each tab receives a monotonic `EditorTabId` that
  is never reused within a session (including across restored recovery tabs),
  ensuring asynchronous compilation, BLOG analysis, and file I/O results route
  strictly to their originating tab or drop cleanly if closed.
- **Headless worker separation (`bloq_editor_worker`).** Both the desktop task
  pool and browser Web Workers execute compilation, lenient/checked BLOG
  analysis, `SourceSnapshot` construction, ZX simplification, and v1 session
  recovery through `bloq_editor_worker`. `bloq_editor` depends on
  `bloq_editor_worker` with `default-features = false` so WASM worker exports
  (`*_in_worker`) never enter the Bevy UI bundle. `just web` (via
  `tools/site.py worker`) compiles the standalone worker WASM module before
  bundling the UI.
- **Snapshot handoff.** Checked `SourceSnapshot` payloads transfer parsed and
  module-materialized graphs from worker analysis to the UI thread without
  repeating BLOG parsing or module geometry certification on the UI thread;
  full compilation validation still runs when compiling, and comment-only text
  edits transfer no replacement graph.

## Editing workflow

- **Edit mode (`Space` toggles View/Edit).** Select a block kind in the dock
  and click an empty grid cell; `J`/`K` step the active `z` layer. Select
  **Pipe** (`P`), click an origin block, and click a highlighted neighbor, or
  extend paths with `W`/`A`/`S`/`D` and `Up`/`Down`. Hold `H` or enable the
  **Hadamard** toggle for `-H>` pipes.
- **Extended blocks.** **Planar rotation** (2 × 2 footprint, `d` rounds),
  **Axial rotation** (`2d` rounds, cardinal step to `z + 1`), and **Walking**
  (`2(d + 1)` rounds) can start on an empty cell or replace an eligible `Port`
  (preserving its incident pipe; `Multiplex` ports are excluded). Planar
  rotation accepts one outward spatial pipe at each diagonal corner; axial
  rotation and walking attach temporal pipes (only walking accepts an incoming
  temporal Hadamard).
- **View mode and attributes.** Click, Shift-click, or box-drag on empty space
  to select elements. Press `Enter`, click **Attributes**, or double-click a
  single element to edit attributes (including `Port` block-kind conversion).
  `V` translates the selection or graph downward. `Delete`/`Backspace` removes
  selected blocks together with incident pipes and orphaned ports; middle-click
  is reserved for camera orbit (`Alt + left drag` also orbits;
  `Shift + Alt + left drag` or right-drag pans; wheel zooms).
- **Actions and live BLOG.** **Actions** opens the `ActionDag` inspector.
  **BLOG** provides a bidirectional live text view: valid edits apply after a
  250 ms debounce (`BLOG …` indicates active analysis; `BLOG !` indicates a
  diagnostic or conflict). Incomplete or invalid text pauses viewport mutation
  without discarding text; **Keep graph** reverts to the last valid graph after
  confirmation, while **Use text** resolves concurrent conflicts in favor of the
  text buffer. Visual edits canonicalize BLOG formatting and strip comments,
  whereas **Text history** retains up to 20 source versions within 8 MiB per tab
  across restarts. **Save draft** / **Download draft** writes the exact raw text
  buffer. To export the last synchronized `BlockGraph` as canonical `.blog`,
  use **File → Save** on desktop or **Download** in the browser toolbar.

## Session persistence and recovery

Desktop sessions autosave atomically with a previous-save backup in the
platform application-data directory (macOS:
`~/Library/Application Support/bloq-editor/session-v1.json`). Browser sessions
use transactional IndexedDB storage with a previous-save backup and one-time
migration from legacy `localStorage`. Up to 20 Undo/Redo snapshots, unfinished
BLOG drafts, and per-tab text history persist across restarts without silent
quota truncation. Startup recovery runs asynchronously and opens recovered tabs
beside any newly started work. Always export important `.blog` files
explicitly, as browser storage eviction or abrupt process termination can
interrupt an in-flight save.

Safari WebGPU compatibility remains tracked in
[issue #44](https://github.com/inmzhang/bloq/issues/44) without upstream Bevy
shader patches.

## Verification

```sh
just test bloq_editor
just test bloq_editor_worker
just ci-site
just web-worker
```
