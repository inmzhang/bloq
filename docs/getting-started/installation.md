# Installation

:::{important}
**Matching documentation and package versions.** The latest published release is
**`0.2.0`** ([GitHub Release `v0.2.0`](https://github.com/inmzhang/bloq/releases/tag/v0.2.0);
select `Stable` or `v0.2.0` in the documentation header's version menu), which
serializes Bloq IR version 1. The development documentation at `/docs/dev/`
tracks `main` (`0.2.1-dev`), which introduces `BLOQIR 2`, `bloq::viz`, and
`bloq::sim`. To run unreleased `dev` APIs or exchange `BLOQIR 2` artifacts,
build from a [source checkout](#source-and-development-setup).
:::

## Published release (`0.2.0`)

### Python package (`bloq-py`)

Requires Python 3.10 or newer. The PyPI distribution is `bloq-py`, while both
the imported module and CLI executable are named `bloq`. Do not install the
unrelated `bloq` distribution from PyPI in the same environment.

::::{md-tab-set}
:::{md-tab-item} uv
```sh
uv add "bloq-py==0.2.0"
```
:::
:::{md-tab-item} pip
```sh
pip install "bloq-py==0.2.0"
```
:::
::::

Prebuilt `abi3` wheels are published for Linux `x86_64` (`manylinux`), macOS
`arm64` (Apple Silicon), and Windows `x86_64`. Other platforms build `0.2.0`
from its source distribution and require Rust 1.98.0+ and a C++ toolchain (the
C++ requirement is removed on `main` starting after `0.2.0`).

### Rust library (`bloq`)

Requires Rust 1.98.0 or newer:

```sh
cargo add bloq@=0.2.0
```

See [Rust Feature Flags](../guide.md#cargo-feature-flags) for optional Cargo
features on the development branch (`0.2.0` uses `gltf` prior to the `bloq_viz`
and `bloq_sim` extractions).

### Command-line interface (`bloq`)

The `bloq` CLI is included in `bloq-py` and distributed separately as the native
`bloq-cli` crate:

::::{md-tab-set}
:::{md-tab-item} uv
```sh
uv tool install "bloq-py==0.2.0"
```
:::
:::{md-tab-item} cargo-binstall
```sh
cargo binstall bloq-cli --version 0.2.0
```
:::
:::{md-tab-item} Cargo
```sh
cargo install bloq-cli --version 0.2.0 --locked
```
:::
::::

### Interactive editor

#### Browser editor

Open [bloqec.com/editor/](https://bloqec.com/editor/) in a WebGPU-capable
browser:

- **Chromium / Chrome:** WebGPU is enabled by default on supported GPUs with
  hardware acceleration active.
- **Firefox:** Enable `dom.webgpu.enabled` in `about:config` and restart if
  WebGPU is inactive.
- **Safari:** WebGPU shader compatibility remains tracked in
  [issue #44](https://github.com/inmzhang/bloq/issues/44).

#### Desktop application

Install via Cargo or download a prebuilt release archive from
[GitHub Releases (`v0.2.0`)](https://github.com/inmzhang/bloq/releases/tag/v0.2.0):

```sh
cargo binstall bloq_editor --version 0.2.0
# or compile from crates.io:
cargo install bloq_editor --version 0.2.0 --locked
```

| Platform | Desktop bundle (app / launcher) | Standalone binary archive |
| --- | --- | --- |
| macOS ARM64 | [bloq_editor-desktop-aarch64-apple-darwin.tar.gz](https://github.com/inmzhang/bloq/releases/download/v0.2.0/bloq_editor-desktop-aarch64-apple-darwin.tar.gz) (`Bloq Editor.app`) | [bloq_editor-aarch64-apple-darwin.tar.gz](https://github.com/inmzhang/bloq/releases/download/v0.2.0/bloq_editor-aarch64-apple-darwin.tar.gz) |
| Linux x86_64 | [bloq_editor-desktop-x86_64-unknown-linux-gnu.tar.gz](https://github.com/inmzhang/bloq/releases/download/v0.2.0/bloq_editor-desktop-x86_64-unknown-linux-gnu.tar.gz) (launcher + `install.py`) | [bloq_editor-x86_64-unknown-linux-gnu.tar.gz](https://github.com/inmzhang/bloq/releases/download/v0.2.0/bloq_editor-x86_64-unknown-linux-gnu.tar.gz) |
| Windows x86_64 | — | [bloq_editor-x86_64-pc-windows-msvc.zip](https://github.com/inmzhang/bloq/releases/download/v0.2.0/bloq_editor-x86_64-pc-windows-msvc.zip) |

Extract `.tar.gz` archives with `tar -xzf <archive>` (or `Expand-Archive` on
Windows PowerShell). Release binaries are unsigned.

## Source and development setup

### System and toolchain prerequisites

Building from `main` requires Rust 1.100.0 or newer (`rust-toolchain.toml`
automatically selects the pinned toolchain under `rustup`). Routine Python wheel
builds and Stim emission use pure Rust. The optional `verify` Cargo feature
and tests using the native Stim bindings require a C++20 compiler.
Regenerating TropiDist certificates requires a C compiler.

On Debian/Ubuntu Linux, building or running the native desktop editor (`bevy`)
requires system audio, input, and X11/Wayland headers:

```sh
sudo apt-get update && sudo apt-get install --no-install-recommends \
  libasound2-dev libudev-dev libxcb-render0-dev libxcb-shape0-dev \
  libxcb-xfixes0-dev libwayland-dev libxkbcommon-dev
```

### Checkout and workspace tools

| Tool | Role |
| --- | --- |
| [rustup](https://rustup.rs/) | Pinned Rust toolchain, `rustfmt`, and `clippy` |
| Python 3.10+ (3.11+ for Sphinx/packaging scripts) | `bloq_py` bindings, tests, and site assembly |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | Locked Python virtual environments |
| [just](https://just.systems/man/en/) | Workspace build and test recipes |
| [jq](https://jqlang.org/) | Extract the minimum supported Rust version from Cargo metadata for `just msrv` |
| [cargo-nextest](https://github.com/nextest-rs/nextest) | Rust test runner |

```sh
git clone https://github.com/inmzhang/bloq.git
cd bloq
rustup toolchain install
cargo install just cargo-nextest --locked
```

### Python bindings (`bloq_py`)

Build an editable extension into `bloq_py/.venv` with locked development
dependencies:

```sh
just py-develop
uv run --project bloq_py --no-sync python -c "import bloq; print(bloq.__version__)"
uv run --project bloq_py --no-sync bloq --help
```

Distributable wheels and source archives are built into `target/wheels/` via
`just py-build` and `just py-sdist`. Regenerate `.pyi` stubs with `just py-stub`
after modifying PyO3 annotations.

### Rust crates and CLI

Public geometry types in `bloq_graph` expose `glam` `0.33` (`IVec3`), matching
`bevy` `0.20`.

```sh
cargo build -p bloq --locked
cargo run -p bloq-cli --locked -- --help
cargo install --path bloq_cli --locked
```

(web-editor-development)=
### Desktop and WebAssembly editor

Launch the native editor with `just editor` (or install via
`cargo install --path bloq_editor --locked`).

Building the browser editor locally requires the `wasm32-unknown-unknown`
target, the pinned Bevy CLI, and the `wasm-bindgen-cli` version matching
`Cargo.lock`:

```sh
rustup target add wasm32-unknown-unknown
cargo install --git https://github.com/TheBevyFlock/bevy_cli \
  --tag cli-v0.1.0-alpha.2 --locked bevy_cli
cargo install --locked --version "$(just _wasm-bindgen-version)" wasm-bindgen-cli
just web
```

`just web` compiles the standalone headless worker (`just web-worker`) before
bundling and serving the UI. See [Interactive Editor](editor.md) for usage.

### Workspace verification

```sh
just fmt-check
just test bloq    # Clippy, nextest, and doctests for the facade
just py-test      # Python pytest suite
just ci           # All native CI suites (fast checks, Rust, MSRV, Python + Sphinx)
just ci-site      # Sphinx documentation plus wasm32 checks for editor and worker
```

Consult `just --list` and [Contributing](../development/contributing.md) for the
complete verification matrix.
