# Interactive Editor

Bloq Editor is an interactive 3D environment for constructing surface-code
block graphs, editing live `BLOG` specifications, inspecting correlation
surfaces and action dependencies, and compiling programs to Bloq IR or Stim. It
runs natively on desktop (`bloq_editor` / `just editor`) and in WebGPU-capable
browsers ([bloqec.com/editor/](https://bloqec.com/editor/) / `just web`).

## Workspace views and bidirectional BLOG sync

Each open document tab owns a synchronized `BlockGraph`, camera and selection
state, and linked inspection panels:

- **3D Viewport (`Edit` / `View` modes, toggled by `Space`):** Place blocks on
  integer `[x, y, z]` spacetime cells (`J`/`K` step the active time layer $z$)
  and join adjacent faces with ordinary (`->`) or Hadamard (`-H>`) pipes (`P`,
  `W`/`A`/`S`/`D`, `Up`/`Down`). Planar rotations ($2\times 2$ footprint,
  $d$ rounds), axial rotations ($2d$ rounds) and walking blocks ($2(d+1)$
  rounds) take two clicks. Start on an empty cell or an eligible
  non-multiplex `Port` while retaining its incident pipe.
- **[Gradual rotations](../circuit-constructions.md#gradual-rotation)** take
  one click. Choose **Sequential rotation**, **Balanced rotation** or
  **Extended rotation** in the dock. Press `R` to turn the growth direction
  or axis and `Shift+R` to swap the input basis. The status bar shows the BLOG
  spelling. A translucent preview appears wherever the whole footprint fits,
  including a compatible half of a shared Balanced corridor. Click the center
  cell, then use `P` to connect the lower and upper faces. Double-click a
  placed rotation to edit its basis or growth.
- **Live BLOG panel:** Edits in the 3D viewport immediately regenerate canonical
  BLOG text. Conversely, typing in the BLOG buffer triggers background parsing
  and module certification after a 250 ms pause (`BLOG …` while analyzing;
  `BLOG !` on syntax, validation, or concurrent-edit conflicts). Invalid or
  incomplete text never overwrites the viewport and is never discarded
  automatically: viewport editing pauses until the text parses and materializes
  cleanly (full graph degree and compilation checks still run during
  validation/compilation), **Use text** resolves a conflict, or **Keep graph**
  explicitly reverts to the last synchronized graph.
- **Modules, Actions, and ZX / IR views:** Inspect hierarchical module ownership
  and open child definitions in linked tabs; view the analyzed `ActionDag` for
  named measurements, Boolean bindings, branch resolves, feedback, and discards;
  inspect simplified ZX diagrams; and compile at a chosen odd distance $d$ to
  inspect the resulting Bloq IR dependency graph or export `.bloqir`, `.bloq`,
  and `.stim` artifacts.

## Drafts, canonical saves, and session recovery

Because visual edits serialize the in-memory `BlockGraph` in canonical form,
they normalize whitespace and strip `#` comments. The editor therefore separates
canonical source export from raw draft preservation:

| Operation | Stored representation |
| --- | --- |
| **File → Save** (desktop) / **Download** (browser toolbar) | Canonical `.blog` export of the last synchronized `BlockGraph` (including all resolved module definitions) |
| **Save draft** / **Download draft** | Exact raw text buffer, preserving comments and incomplete or invalid edits |
| **Text history** | Up to 20 recent text buffers (bounded at 8 MiB per tab), retained across restarts |
| **Session autosave** | Open tabs, up to 20 Undo/Redo snapshots per tab, active drafts, and text history |

Desktop sessions autosave atomically with a previous-save backup in the
platform application-data directory; browser sessions use transactional
IndexedDB storage with a previous-save backup. Startup recovery runs
asynchronously and opens recovered tabs alongside any newly created tabs.
Browser storage can be cleared by the user agent, so always export permanent
`.blog` artifacts explicitly.

## Execution off the UI thread

Both the native task pool and browser Web Workers delegate compilation, BLOG
analysis, ZX simplification, and session recovery to the headless
`bloq_editor_worker` library. Checked `SourceSnapshot` payloads transfer
certified graphs back to the UI thread without repeating BLOG parsing or module
certification during frame rendering. In the browser build, physical compilation
and Stim text export run locally in WebAssembly; native C++ Stim flow
verification (`verify`) and VM simulation (`bloq_vm`) belong to the native Rust
and Python toolchains.

For the complete keyboard and mouse reference, open **Help** inside the editor
or consult the [bloq_editor README](../../bloq_editor/README.md).
