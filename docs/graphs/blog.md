# BLOG Format

**BLOG** (`BLOG 1.0`) is Bloq's textual domain-specific language for specifying
surface-code spacetime layouts, actions, and hierarchical module definitions.

## Bijection with `BlockGraph`

`BLOG` and the in-memory `BlockGraph` structure share the same semantic data
model: parsing `BLOG` constructs a hierarchical `BlockGraph`, and programmatic
`BlockGraph` construction serializes directly back to canonical `BLOG` without
flattening module instances.

| Operation | Python | Rust |
| --- | --- | --- |
| Parse inline text | `BlockGraph.from_text(text)` | `BlockGraph::from_text(text)` |
| Load file (resolving `import`s) | `BlockGraph.load(path)` | `BlockGraph::load(path)` |
| Format canonical `BLOG` | `graph.to_text()` | `graph.to_blog_text()` |
| Write self-contained `.blog` file | `graph.save(path)` | `graph.to_file(path)` |

Loading resolves external `import` statements and embeds all referenced
definitions into the `BlockGraph`; saving emits a self-contained file with
canonical indentation, normalized module-local block IDs, and canonicalized
selective-cap spellings (`YX` $\to$ `XY` with negated selector), omitting
original whitespace and comments.

## Lexical and document structure

An executable document begins with the version header `BLOG 1.0`, followed by
optional `import` declarations, optional helper `module` definitions, and the
entry-point `module main`:

```blog
BLOG 1.0
import "cnot.blog" as CNOT

module main {
  # Interface declarations, blocks, pipes, child instances, seams, and actions
}
```

- **Line structure and comments:** Statements occupy single lines; `{` follows a
  `module`, `branch`, `false`, or `true` header, and `}` occupies its own line.
  Outside double-quoted import paths (`"..."`) and angle-bracketed tags
  (`<...>`), `#` begins a comment to end of line (`#` characters inside `"..."`
  and `<...>` remain literal). Keywords and block kinds are case-insensitive on
  input and uppercase/lowercase-canonicalized on output.
- **Identifiers:** Module, instance, and interface names match
  `[A-Za-z_][A-Za-z0-9_+-]*`, excluding reserved keywords. Module and quantum
  port names may contain `__`. Classical interface names, child instance names,
  branch names, and local action bindings reserve `__` for flattened instance
  paths and cannot contain it. Local action bindings also allow `/`. A dot
  separates `child.output` references. Tags `<tag>` accept any nonempty Unicode
  string without whitespace, control characters, `<`, or `>`.

## Grammar reference

### Blocks and pipes

| Production | Syntax |
| --- | --- |
| Standard block | `id: KIND [x, y, z] [attr=value ...] [<tag>]` |
| Walking block | `id: walk BOUNDARY [x0, y0, z0] -> [x1, y1, z1] [<tag>]` |
| Patch rotation | `id: rotate BASIS [x0, y0, z0] -> [x1, y1, z1] [<tag>]` |
| One-sided gradual rotation | `id: rotate BASIS sequential DIR [x, y, z] [<tag>]` |
| Two-sided gradual rotation | `id: rotate BASIS balanced AXIS [x, y, z] [<tag>]` or `id: rotate BASIS extended AXIS [x, y, z] [<tag>]` |
| Pipe | `src -> dst [<tag>]` or `src -H> dst [<tag>]` |

- **Identifiers and coordinates:** `id` is an unsigned integer scoped locally to
  the enclosing `module`. Coordinates `[x, y, z]` are signed 32-bit integers.
  Pipe endpoints reference blocks by `id` or `[x, y, z]`; `dst` may also be a
  signed lattice direction (`+X`, `-X`, `+Y`, `-Y`, `+Z`, `-Z`). `-H>` denotes a
  Hadamard pipe; neither arrow performs implicit multi-cell routing.
- **Block kinds:**
  - Cubes: `XZZ`, `ZXZ`, `ZZX`, `ZXX`, `XZX`, `XXZ`.
  - Boundaries, resources, and caps: `Port`, `Y`, `T`, fixed caps `X`, `Z`, and
    selective caps `XY`/`YX`, `XZ`/`ZX`, `YZ`/`ZY`.
  - Walking `BOUNDARY`: `XZZ`, `ZXZ`, `ZXX`, or `XZX` ($z_1 = z_0 + 1$ with unit
    cardinal slide or unit diagonal glide in $(x, y)$).
  - Rotation `BASIS`: `X` or `Z` (unit cardinal step with $z_1 = z_0 + 1$
    selects $2d$-round axial rotation; unit diagonal step with $z_1 = z_0$
    selects $d$-round $2\times 2$ planar rotation, addressed at its two active
    corners via `id -> dir`).
  - For [gradual rotations](../circuit-constructions.md#gradual-rotation),
    `BASIS` names the input X-axis boundary. `DIR` is `+X`, `-X`, `+Y` or `-Y`.
    `AXIS` is `X` or `Y`. All three forms keep the same spatial anchor.
    `id -> -Z` leaves the input cell and `id -> +Z` leaves the output cell,
    one layer higher for `sequential` and at the anchor for the other two.
    Either pipe can carry a Hadamard.
- **Attributes:**
  - `height=<expr>` (cubes only): `<expr>` has form `[k]d[/m][±n]` (such as
    `d`, `2d`, `d/2`, `3d/2 + 1`), yielding $\lceil (k/m)d \rceil \pm n$
    syndrome rounds across $\lceil k/m \rceil$ time cells.
  - `role=auto|input|output|multiplex` (`Port` only): `auto` infers temporal
    direction; spatial ports require explicit `input`, `output`, or `multiplex`.
  - `color=<6-hex-digits>` (`Port` only): RGB visualization tint without `#`
    (for example, `color=7396ff`).

### Module interfaces, instances, and seams

| Production | Syntax |
| --- | --- |
| Quantum port declaration | `in name: resource = port_id` / `out name: resource = port_id` |
| Classical port declaration | `in name` / `out name = expr` |
| Child instance placement | `inst: ModuleName @ [tx, ty, tz] [rotate X\|Y\|Z deg]` |
| Quantum seam connection | `ep0 -> ep1` or `ep0 -H> ep1` |
| Classical input binding | `source_value => inst.input_name` |

- `resource` (such as `data` or `ccz`) is a type tag checked for equality across
  quantum connections; it does not synthesize state-preparation circuits.
- Rigid-body `rotate` angles must be integer multiples of $90^\circ$ (for
  example, `rotate Z -90` or `rotate Z 180`), applied about the child's local
  origin prior to translation `@ [tx, ty, tz]`.
- Quantum endpoints (`ep0`, `ep1`) are either `inst.port_name` or a parent block
  `id`. Every quantum port (`in` and `out`) and every classical input (`in`)
  of every child instance must be connected or bound exactly once.

### Branch regions and actions

```{literalinclude} ../../bloq_graph/assets/t_gate_structural_branch.blog
:language: blog
:start-at:   branch b0 {
:end-at:   resolve b0 if mzz
:dedent: 2
```

A `branch` declares mutually exclusive `false` and `true` block/pipe subgraphs
within the containing module (block IDs remain unique across the entire module,
including across both arms; no nested branches, `Port`s, `T` blocks, or
selective caps may appear inside arms).

| Action statement | Syntax |
| --- | --- |
| Named measurement | `name = measure ref [-> dir]` |
| Boolean binding | `name = expr` |
| Choice resolution | `resolve ref_or_branch if expr` |
| Pauli feedback | `feedback P ref [-> dir] [, P ref [-> dir] ...] [if expr]` |
| Shot discard | `discard if expr` |

Boolean expressions combine value identifiers and `child.out_name` references
using `!`, `&`, `^`, `|` (in decreasing precedence) and parentheses. See
[Actions](actions.md) for readout closure and feedback semantics.

### File imports

`import "relative/path.blog" as Alias` loads the target file relative to the
importing file's directory, binding its `main` module to `Alias` and prefixing
any helper modules under `Alias`. Import graphs and module instantiation graphs
must be strictly acyclic. Complete self-contained `BLOG` programs are cataloged
in [Examples](../gallery/index.md).
