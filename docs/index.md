---
hide-navigation: true
---

# bloq

```{raw} html
<img class="bloq-intro-logo" src="_static/bloq-logo-light.png" alt="bloq: interlocking coral b and blue q above the wordmark" width="220" height="220">
```

<p class="bloq-intro-tagline">A compiler for fault-tolerant surface-code computation.</p>

---

## Overview

```{include} ../README.md
:start-after: <!-- bloq-intro-start -->
:end-before: <!-- bloq-intro-end -->
```

## Core capabilities

:::{container} grid cards
```{include} ../README.md
:start-after: "## Feature highlights"
:end-before: "## Relationship with TQEC"
```
:::

## Representative compilation: adaptive logical $T$ gate

The following `BLOG 1.0` specification defines a logical $T$ gate via magic-state
cultivation (`T`), lattice-surgery $\overline{Z}\otimes\overline{Z}$ parity
measurement (`mzz`), and decoded $Y/X$ basis selection (`resolve 5 if mzz`):

::::{container} bloq-example-layout
```{literalinclude} examples/t-gate.blog
:language: blog
```

:::{container} bloq-example-render
```{bloq-view} home-t-gate
:source: examples/t-gate.blog
```
:::
::::

Compile `t-gate.blog` at code distance $d = 11$ to Bloq IR and inspect its
structural summary:

::::{md-tab-set}
:::{md-tab-item} Python
```{literalinclude} examples/t_gate.py
:language: python
:start-after: "# [example-start]"
:end-before: "# [example-end]"
```
:::
:::{md-tab-item} Rust
```{literalinclude} examples/rust/t_gate.rs
:language: rust
```
:::
:::{md-tab-item} CLI
```{literalinclude} examples/t_gate.sh
:language: sh
:start-after: "# [example-start]"
:end-before: "# [example-end]"
```
:::
::::

```{literalinclude} examples/t_gate_stats.txt
:language: text
```

At $d \ge 11$, compilation also emits an advisory `CompileWarning` noting that a
single-round transversal closing cap adjacent to a spatial split can reduce
effective circuit fault distance unless preceded by memory-round or
decoder-latency padding; see
[Readout padding and nearby observables](circuit-constructions.md#padding-and-nearby-observables).

```{toctree}
:hidden:
:maxdepth: 1
:caption: Home

Home <self>
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Getting Started

getting-started/installation
getting-started/quickstart
getting-started/editor
```

```{toctree}
:hidden:
:maxdepth: 3

User Guide <user-guide>
```

```{toctree}
:hidden:
:maxdepth: 2

Examples <gallery/index>
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Reference

reference/cli
Python API <api/python>
api/rust
Rust Feature Flags <guide>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Development

development/contributing
development/benchmarks
releasing
site-maintenance
```
