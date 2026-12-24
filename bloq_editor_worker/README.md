# bloq_editor_worker

Headless workspace library shared by the native `bloq_editor` background task
pool and the browser editor's Web Workers.

## Responsibilities and ABI boundary

- **Operations:** Cooperative compilation with stage progress and
  `CancellationToken` support (`compile_graph`), lenient and checked BLOG
  parsing/analysis with `SourceSnapshot` handoff (`blog`), ZX diagram layout
  and simplification (`zx`), and version-1 session serialization and recovery
  (`session`, `recovery`).
- **Dual build modes:**
  - *Native Rust library (`default-features = false`):* linked by `bloq_editor`
    without GUI or `wasm-bindgen` worker exports.
  - *Standalone WebAssembly worker (`--target wasm32-unknown-unknown` with
    default `worker` feature):* exports `*_in_worker` entry points consumed by
    `compile_worker.js` and `recovery_worker.js`.
- **Feature-unification guard:** `bloq_editor` must never enable
  `bloq_editor_worker/worker`; `tools/site.py` builds the worker in an isolated
  Cargo invocation (`just web-worker`) and rejects any UI bundle whose
  `bloq_editor.js` exposes `*_in_worker` symbols or unremapped host paths.

## Verification

```sh
just test bloq_editor_worker
cargo check -p bloq_editor_worker --target wasm32-unknown-unknown --locked
just web-worker
```
