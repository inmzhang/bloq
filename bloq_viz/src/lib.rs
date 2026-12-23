//! Render block graphs, stabilizer surfaces and action dependencies.
//!
//! Import [`prelude`] for method syntax on [`bloq_graph::BlockGraph`] and
//! [`bloq_graph::ActionDag`]. The same operations are available as free functions.
//!
//! ```
//! use bloq_graph::GalleryItem;
//! use bloq_viz::prelude::*;
//!
//! let source = GalleryItem::T.build();
//! let dag = source.analyze_action_graph()?;
//! assert_eq!(dag.to_svg()?, bloq_viz::to_svg(&dag)?);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::path::PathBuf;

use thiserror::Error;

pub mod gltf;
pub mod module_view;
pub mod svg;

mod private {
    pub trait Sealed {}

    impl Sealed for bloq_graph::BlockGraph {}
    impl Sealed for bloq_graph::ActionDag {}
}

pub use gltf::{
    BlockGraphVizExt, EDITOR_AMBIENT_BRIGHTNESS, EDITOR_DIRECTIONAL_ILLUMINANCE, GltfData,
    GltfFaceSelector, TextLabel, block_as_gltf_data, block_as_gltf_data_with_pipe_length,
    block_graph_as_gltf_data, block_graph_as_gltf_data_with_popped_faces, pipe_as_gltf_data,
    pipe_between_positions_as_gltf_data, stabilizer_as_gltf_data, write_module_gltf_file,
    write_module_html_viewer, write_to_gltf_file, write_to_gltf_html_viewer,
};
pub use module_view::{ModuleView, ModuleViewModule, module_color};
pub use svg::{ActionDagVizExt, to_svg};

/// Extension traits for the graph types in `bloq_graph`.
pub mod prelude {
    #[doc(no_inline)]
    pub use crate::{ActionDagVizExt, BlockGraphVizExt};
}

/// A graph, serialization or file error encountered while rendering.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum VizError {
    /// A graph or action DAG cannot be rendered as requested.
    #[error(transparent)]
    Graph(#[from] bloq_graph::BlockGraphError),
    /// Expanding the authored hierarchy for a module view failed.
    #[error(transparent)]
    Materialization(#[from] bloq_graph::ModuleCertificationError),
    /// A glTF model or viewer payload could not be serialized.
    #[error("glTF JSON serialization failed")]
    GltfSerialize(#[from] gltf_json::Error),
    /// A visualization file could not be created or written.
    #[error("failed to write {}: {source}", path.display())]
    Io {
        /// Requested output file.
        path: PathBuf,
        /// Underlying file error.
        #[source]
        source: std::io::Error,
    },
}
