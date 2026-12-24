# CLI Reference

The `bloq` command-line executable compiles `BLOG` specifications into
[Bloq IR](../backends/ir.md) or [Stim](../backends/emission.md#stim) circuits,
converts and audits saved IR artifacts, and exports 3D geometry viewers and IR
dependency SVGs. Both native `bloq-cli` installations and the `bloq-py` Python
distribution execute the same Rust command runner (`bloq_cli::run`).

## Synopsis and exit codes

```text
bloq [OPTIONS] -d <DISTANCE> (<INPUT> | --gallery <ID>)   # root shortcut for `bloq compile`
bloq compile [OPTIONS] -d <DISTANCE> (<INPUT> | --gallery <ID>)
bloq emit [OPTIONS] <INPUT>
bloq validate <INPUT>
bloq stats <INPUT>
bloq view [OPTIONS] (<INPUT> | --gallery <ID>)
bloq gallery
bloq completion <SHELL>
```

- **Global verbosity flags:** `-v, --verbose` (stage diagnostics on `stderr`)
  and `-q, --quiet` (suppress status messages while retaining errors and
  requested `stdout` payloads) are global flags accepted before or after any
  subcommand; passing both is a parse error.
- **Exit status:** `0` on success (including `--help`, `--version`, and broken
  output pipes closed early by downstream readers), `1` on domain/compile/I/O
  failure, and `2` on CLI argument-parsing conflicts.

## `bloq compile`

```sh
bloq compile memory.blog -d 3 --backend ir-text -o memory.bloqir
bloq compile --gallery y_memory -d 3,5 --backend ir-binary -o memory.bloq
bloq compile --gallery cnot -d 3 --fill 0 -o cnot-memory.stim
```

| Option | Semantics |
| --- | --- |
| `-d, --distance <D[,D...]>` | Required odd code distance(s) in `3..=255` (repeatable or comma-separated) |
| `--backend <BACKEND>` | `stim` (default), `ir-text` (`.bloqir`), or `ir-binary` (`.bloq`) |
| `--auto-fill` | Close open ports of a static Clifford graph into a covering set of compatible memory experiments (via greedy incompatibility-graph coloring) and compile each variant (conflicts with `--fill`) |
| `--fill <N>` | Compile only zero-indexed auto-fill variant `N` (conflicts with `--auto-fill` at parse time) |
| `-j, --jobs <N>` | Maximum concurrent `(distance, fill)` compilation targets (default: `min(cores, 4)`) |
| `--limit <FIELD=COUNT\|unlimited>` | Override a `ModuleCertificationLimits` field (repeatable; last value per field wins) |
| `--prepare-t-with-mpps` | Skip cultivation retries using product-state resets, one physical `T` gate, and a noiseless stabilizer `MPP` per `T` block |
| `--align-moments` | Merge compatible Clifford moments within each $z$ layer (`--backend stim` only) |
| `--clifford-proxy` | Replace `T` blocks with ideal Clifford ports and sample one jointly reachable static selective path |
| `--proxy-seed <SEED>` | Deterministic RNG seed for `--clifford-proxy` (requires `--clifford-proxy`; recorded in IR metadata) |
| `-o, --output <PATH>` | Destination path (or base stem when emitting multiple targets; conflicts with `--print`) |
| `-p, --print` | Stream compiled artifact to `stdout` (conflicts with `--output`; IR backends reject multi-target `--print`) |

### Output naming, preflight checks, and file safety

- **Default filenames:** Omitting `--output` writes `<stem>-d<D>[-fill<N>].<ext>`
  beside the input `.blog` file (or in the current working directory for
  `--gallery`). A `-fill<N>` suffix is appended whenever `--auto-fill` or
  `--fill <N>` is active.
- **Explicit `--output`:** Used verbatim when a run produces a single target
  (even with `--fill <N>`). Otherwise, `-d<D>` is inserted before `<PATH>`'s
  extension when multiple distances are requested, and `-fill<N>` is inserted
  independently when multiple fill variants are emitted.
- **Collision preflight and atomic write checks:** Before compiling, `bloq`
  rejects duplicate resolved output paths (such as `-d 3,3`) and output paths
  aliasing the input file (including hard links). Symlink destinations and
  missing parent directories fail during atomic file writing. Multi-target runs
  are not transactional across separate files.

### Semantic and budget constraints

Compilation preserves open `Port`s unless `--auto-fill` or `--fill` is passed
(both materialize a flat Clifford projection and reject `T` or selective graphs).
`--backend stim` rejects `RepeatUntilSuccess` regions, unpinned quantum guards,
and `Discard` effects; use `ir-text` or `ir-binary` to retain dynamic control.
With `--prepare-t-with-mpps`, `bloq stats` reports `Static: Yes` if cultivation
retries were the only source of dynamic control. Static Stim emission still
rejects the physical `T` gate. For distance analysis, `--clifford-proxy`
substitutes ideal Clifford ports and pins selective caps without projecting
structural `branch` regions or simulating non-Clifford channels.

Exhausting a `--limit` field aborts compilation with a resource-budget refusal
rather than proving the input graph invalid (see
[Verification and Limitations](../backends/verification.md#resource-budget-refusals-versus-semantic-invalidity)).

## `bloq emit`

Converts or lowers a saved Bloq IR v2 file without recompiling `BLOG`:

```sh
bloq emit memory.bloq -o memory.stim
bloq emit memory.bloq --backend ir-text -o memory.bloqir
bloq emit memory.bloqir --backend ir-binary -o memory.bloq
bloq emit memory.bloqir --validate --print
```

| Option | Semantics |
| --- | --- |
| `--backend <BACKEND>` | `stim` (default), `ir-text`, or `ir-binary` |
| `--validate` | Run the full whole-program `Bloq::validate` audit prior to emission |
| `--align-moments` | Emit moment-aligned noiseless Stim (`--backend stim` only) |
| `-o, --output <PATH>` | Output path (defaults to replacing input extension; must not overwrite input) |
| `-p, --print` | Stream output to `stdout` |

**Input codec dispatch:** `.bloq` selects binary and `.bloqir` selects text. For
other extensions, the CLI attempts text parsing first—preserving text/version
diagnostics whenever a `BLOQIR` header is present—and falls back to binary
decoding otherwise. (Python's `Bloq.load`/`Bloq.save` instead require explicit
`.bloqir` or `.bloq` extensions.)

## `bloq stats` and `bloq validate`

```sh
bloq stats program.bloqir
bloq validate program.bloq
```

- **`bloq stats <INPUT>`:** Decodes `.bloqir` or `.bloq` and prints template,
  node, and edge counts summed across all nested `SubGraph` levels (counting
  each stored `RepeatUntilSuccess` body once), plus `Static: Yes/No`. A program
  is `Static` if and only if it contains no `RepeatUntilSuccess` region,
  node/region `activation` predicate, quantum membership guard, guarded quantum
  edge, or `Discard` node (`Static: Yes` does not by itself imply Stim
  emittability if backend-unsupported constructs exist).
- **`bloq validate <INPUT>`:** Executes `Bloq::validate()` on saved IR (not
  `.blog` source) and reports the first structural or semantic violation.

## `bloq view`, `bloq gallery`, and `bloq completion`

```sh
bloq view --gallery cnot --html
bloq view --gallery three_bit_adder --module-view --html
bloq view cnot.bloqir --svg --include-classical -o cnot-ir.svg
bloq gallery
bloq completion zsh > _bloq
```

| `bloq view` option | Target | Semantics |
| --- | --- | --- |
| `--gltf` / `--html` | `BLOG` / `--gallery` | Export glTF 2.0 model and/or embedded HTML viewer (both enabled by default for `BLOG`) |
| `--module-view` | `BLOG` / `--gallery` | Color geometry by module definition with an interactive legend while preserving hierarchy |
| `--pipe-length <FLOAT>` | `BLOG` / `--gallery` | Visual pipe length scaling (default `2.0`) |
| `--pop-face <DIR>` | `BLOG` / `--gallery` | Hide outward faces along `+X`, `-X`, `+Y`, `-Y`, `+Z`, or `-Z` (repeatable) |
| `--svg` | `.bloqir` / `.bloq` | Render nested IR dependency DAG as SVG (default for saved IR) |
| `--include-classical` | `.bloqir` / `.bloq` | Include `Observable`, `Compute`, and `Discard` nodes and classical edges in IR SVG |
| `-o, --output <PATH>` | `.bloqir` / `.bloq` | Explicit output path for IR SVG |

`bloq gallery` lists all compiled-in gallery IDs and category tags;
`bloq completion <bash|elvish|fish|powershell|zsh>` writes shell completion
scripts to `stdout`.
