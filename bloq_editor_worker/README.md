# Bloq editor worker

The desktop and web editors use this Rust library for compilation, BLOG analysis,
ZX simplification and version 1 session recovery. The standalone WebAssembly build
exports the same operations to the browser’s module workers without linking a GUI.

Run `just web-worker` at the workspace root to build the worker and its JavaScript
bindings. The editor depends on the library with default features disabled.
