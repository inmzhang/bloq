<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/bloq-logo-dark.png">
    <img src="docs/assets/logos/bloq-logo-light.png" alt="Bloq logo: interlocking coral b and blue q above the Bloq wordmark" width="180">
  </picture>
</p>

# Bloq

<!-- bloq-intro-start -->

Executing a logical quantum algorithm on a rotated surface code requires
lowering logical operations through spacetime layout design into fault-tolerant
physical circuits and real-time classical control:

![Compilation pipeline from quantum algorithm to circuit, ZX diagram, BlockGraph, physical program, and backend target. Bloq compiles the BlockGraph into the physical program.](docs/assets/compilation-toolchain.svg)

**Bloq** compiles surface-code spacetime layouts into physical quantum-classical
programs containing physical gate schedules, syndrome detectors, logical
observables, and classical control dependencies.

The compiler takes a `BlockGraph`—a 3D spacetime layout of topological blocks,
lattice-surgery pipes, hierarchical module instances, and measurement-driven
actions—and emits **Bloq IR**, a structured intermediate representation consumed
by static circuit emitters, dynamic verification simulators, and custom hardware
backends. Hierarchical definitions and flat layouts share a single source
representation and compilation entry point.

Bloq provides Rust and Python libraries, a command-line interface, and an
interactive 3D desktop and WebGPU browser editor.

<!-- bloq-intro-end -->

Consult the [development documentation](https://bloqec.com/docs/dev/), the
[latest release documentation](https://bloqec.com/docs/stable/), or the
[browser editor](https://bloqec.com/editor/).

## Feature highlights

- **Topological Building Blocks** Memory and junction cubes, lattice-surgery
  pipes, 90° axial and planar patch rotations, sliding and gliding patch
  translations, temporal and spatial `Y`-basis blocks, temporal and spatial
  Hadamard transitions, and magic-state cultivation (`T`).
- **Adaptive Quantum-Classical Control** Named logical parities, Boolean
  bindings, conditional Pauli feedback, runtime basis selection, structural
  geometry branching, repeat-until-success regions, and shot postselection.
- **Hierarchical Module Composition** Parameterized definitions with typed
  quantum ports and Boolean interfaces, rigid-body placement transforms, and
  compositional correlation-surface solving across module seams.
- **Guarded Correlation Surfaces** Symbolic ROBDD-guarded GF(2)
  stabilizer analysis derives causal readout recipes, decoder flip targets, and
  output Pauli frames across all reachable control paths without enumerating
  all 2ˢ paths for `s` selectors.
- **Fault-Tolerant Circuit Realization** Shared circuit templates, compatible
  multi-patch CNOT and flagged domain-wall schedules, and automatic detector and
  observable flow composition.
- **Structured Physical IR** Compact template, detector-bundle, and
  readout-recipe pools with level-scoped dependency graphs, transactional
  memory-round padding, and text (`.bloqir`) and binary (`.bloq`) codecs.
- **Visualization and Simulation** Export 3D glTF/HTML block and module viewers,
  action-DAG and IR dependency SVGs, static Stim circuits, and dynamic
  trajectories via the factored near-Clifford `bloq_sim` engine and Bloq VM.

## Relationship with TQEC

Bloq originated from research on [TQEC](https://github.com/tqec/tqec) and
rearchitects topological block-graph compilation in Rust around hierarchical
modules, guarded correlation surfaces for adaptive Clifford+T control, and an
explicit physical-program IR.

## Installation

The commands below install the latest published stable release (`0.2.0`); match
installed release packages with the
[stable documentation](https://bloqec.com/docs/stable/). Unreleased features on
`main` (including `BLOQIR 2`, `bloq::viz`, and `bloq::sim`) require Rust 1.100.0+
and a [source checkout](https://bloqec.com/docs/dev/getting-started/installation.html#source-and-development-setup).

Install the CLI via Cargo (Rust 1.98.0+) or `uv` (Python 3.10+):

```sh
cargo install bloq-cli --version 0.2.0 --locked
# or, in an isolated Python tool environment:
uv tool install "bloq-py==0.2.0"
```

Add the library to a Rust or Python project:

```sh
cargo add bloq@=0.2.0
pip install "bloq-py==0.2.0"
```

The PyPI distribution is `bloq-py` (do not install the unrelated `bloq` package
on PyPI); both the Python module and CLI executable are named `bloq`. See
[CONTRIBUTING.md](CONTRIBUTING.md) and the
[installation guide](https://bloqec.com/docs/dev/getting-started/installation.html)
for prebuilt desktop editor archives and development setup.

## Usage

The BLOG specification below implements a logical `T` gate by teleportation.
Block `3` prepares a |T⟩ state via cultivation and lattice-surgery escape. The
spatial pipe `[0, 0, 1] -> +X` measures the joint logical `ZZ` parity `mzz`
against the data patch. The action `resolve 5 if mzz` selects the `Y/X`
measurement basis on the consumed ancilla patch. ([Interactive viewer](https://bloqec.com/docs/dev/getting-started/quickstart.html#dynamic-logical-t-gate).)

Save the specification as `t-gate.blog`:

```blog
BLOG 1.0

module main {
  in q_in: data = 0
  out q_out: data = 2

  0: Port [0, 0, 0]
  1: XZX [0, 0, 1]
  2: Port [0, 0, 2]
  3: T [1, 0, 0]
  4: XZX [1, 0, 1]
  5: YX [1, 0, 2]
  [0, 0, 0] -> +Z
  [0, 0, 1] -> +Z
  [0, 0, 1] -> +X
  [1, 0, 0] -> +Z
  [1, 0, 2] -> -Z

  mzz = measure 1 -> +X
  resolve 5 if mzz
}
```

Compile at code distance `d = 11` to text Bloq IR:

### CLI

```sh
bloq compile t-gate.blog -d 11 --backend ir-text -o t-gate.bloqir
bloq validate t-gate.bloqir
bloq view t-gate.blog --html
```

### Rust

```rust,no_run
use bloq::prelude::*;

fn main() -> Result {
    let graph = BlockGraph::load("t-gate.blog")?;
    let program = compile(&graph, 11)?;
    std::fs::write("t-gate.bloqir", program.to_text())?;
    Ok(())
}
```

### Python

```python
import bloq

graph = bloq.BlockGraph.load("t-gate.blog")
program = bloq.compile(graph, distance=11)
program.save("t-gate.bloqir")
```

The emitted Bloq IR preserves the repeat-until-success cultivation region,
decoded basis selection, detector and observable recipes, and output Pauli-frame
equations:

[![Compiled T-gate Bloq IR showing quantum nodes, classical dependencies, and the nested repeat-until-success cultivation region.](docs/assets/t-gate-program.svg)](docs/assets/t-gate-program.svg)

## Documentation

- [Quick Start](https://bloqec.com/docs/dev/getting-started/quickstart.html)
- [User Guide](https://bloqec.com/docs/dev/user-guide.html)
- [CLI Reference](https://bloqec.com/docs/dev/reference/cli.html)
- [Python API Reference](https://bloqec.com/docs/dev/api/python.html)
- [Rust API Reference](https://bloqec.com/docs/dev/api/rust.html)
- [Browser Editor](https://bloqec.com/editor/)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for workspace setup, verification suites,
and contribution policy.

## Citation

```bibtex
@misc{zhang2026bloq,
  author       = {Zhang, Yiming},
  title        = {{Bloq}: Compiling dynamic Clifford+T surface code computations to fault-tolerant programs},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/inmzhang/bloq}
}
```

## AI Acknowledgement

Generative AI tools assist Bloq's software engineering and documentation under
human review and architectural ownership. Contributors remain responsible for
design, correctness, verification, and release decisions; see the
[AI contribution policy](CONTRIBUTING.md#ai-assisted-contributions).

Licensed under [Apache-2.0](LICENSE).
