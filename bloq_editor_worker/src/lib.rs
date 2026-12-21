//! Headless editor operations used by the desktop task pool and web workers.
//!
//! Depend on this library with default features disabled to use the Rust API.
//! The standalone WebAssembly build adds the JavaScript worker entry points.

pub mod blog;
pub mod recovery;
pub mod session;
mod types;
#[cfg(all(target_arch = "wasm32", feature = "worker"))]
pub mod wasm;
pub mod zx;
pub use types::*;

use bloq_compile::{CompileArtifacts, CompileConfig, CompileError, CompileStage};
use bloq_graph::{BlockGraph, CancellationToken};

/// Compile a document with per-request progress and cooperative cancellation.
///
/// # Errors
///
/// Returns the compiler's diagnostic if the graph cannot be lowered or the
/// request was cancelled. Compilation includes structural validation.
pub fn compile_graph(
    graph: &BlockGraph,
    config: CompileConfig,
    progress: impl Fn(CompileStage) + Send + Sync + 'static,
    cancellation: CancellationToken,
) -> Result<CompileArtifacts, CompileError> {
    bloq_compile::CompileContext::new(config)
        .with_progress_observer(progress)
        .with_cancellation(cancellation)
        .compile(graph)
}
