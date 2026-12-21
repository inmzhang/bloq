//! Prepare versioned autosaves off the UI thread, sharing repeated documents
//! between current tabs and undo history.

use std::collections::HashMap;
use std::sync::Arc;

use bloq_graph::{BlockGraph, SourceSnapshot};
use eyre::Result;
use serde::{Deserialize, Serialize};

use crate::session::{
    GraphDocument, SavedArm, SavedDocument, Session, recovery_sync, resolve_graph,
};

/// Worker response. Each tab's current graph precedes its undo history.
/// A matching history cursor reuses the current graph without a second reference.
#[derive(Debug, Serialize, Deserialize)]
pub struct PreparedSession {
    /// Original save retained for incremental snapshots after recovery.
    pub session: Session,
    /// Unique parsed graph documents.
    pub documents: Vec<PreparedDocument>,
    /// Indices into the document pool in restoration order.
    pub order: Vec<usize>,
    /// Synchronized BLOG text and conflict status for each tab.
    pub sync: Vec<(Option<String>, bool)>,
}

/// Parsed graph and optional source program and unfinished branch capture.
#[derive(Debug, Serialize, Deserialize)]
pub struct PreparedDocument {
    graph: SourceSnapshot,
    source: Option<SourceSnapshot>,
    pending: Option<SavedArm<SourceSnapshot>>,
}

impl PreparedDocument {
    fn capture(
        saved: &SavedDocument,
        state: &GraphDocument,
        container: Option<BlockGraph>,
    ) -> Self {
        Self {
            graph: state.graph.source_snapshot(),
            source: state
                .source_graph
                .as_deref()
                .map(BlockGraph::source_snapshot),
            pending: saved
                .pending_arm
                .as_ref()
                .zip(container)
                .map(|(arm, graph)| SavedArm {
                    name: arm.name.clone(),
                    captured_true: arm.captured_true,
                    graph: graph.source_snapshot(),
                    owned: arm.owned.clone(),
                }),
        }
    }

    /// Rebuild a document from checked snapshots without re-parsing BLOG.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic for invalid graph snapshots or captured-arm ownership.
    pub fn restore(self) -> Result<GraphDocument> {
        // Keep incomplete authored actions from saved drafts, while checking
        // the same geometry and hierarchy as a live worker response.
        let graph = BlockGraph::from_source_snapshot_lenient(self.graph)?;
        let source_graph = self
            .source
            .map(BlockGraph::from_source_snapshot_lenient)
            .transpose()?
            .map(Arc::new);
        let pending_branch_arm = self
            .pending
            .map(|arm| -> Result<_> {
                let saved = SavedArm {
                    name: arm.name,
                    captured_true: arm.captured_true,
                    graph: BlockGraph::from_source_snapshot_lenient(arm.graph)?,
                    owned: arm.owned,
                };
                saved.restore(&saved.graph)
            })
            .transpose()?;
        Ok(GraphDocument {
            graph,
            source_graph,
            pending_branch_arm,
        })
    }
}

/// Validate a save and serialize the parsed documents and draft decisions for
/// the browser host. The persisted version-1 JSON itself remains unchanged.
///
/// # Errors
///
/// Reports malformed session data, invalid documents or serialization failures.
pub fn prepare(json: &str) -> Result<String> {
    let session = Session::from_json(json)?;
    session.validate()?;
    // Index by borrowed documents. Current graphs usually also occur in the
    // undo stack. Never serialize a second copy just to form a cache key.
    let mut indices = HashMap::new();
    let mut unique = Vec::new();
    let mut order = Vec::new();
    for (tab_index, tab) in session.tabs.iter().enumerate() {
        let history = tab
            .history
            .iter()
            .flat_map(|history| history.documents_to_restore(&tab.document).flatten());
        for (offset, saved) in std::iter::once(tab.document.as_ref())
            .chain(history)
            .enumerate()
        {
            let index = *indices.entry(saved).or_insert_with(|| {
                unique.push((saved, Vec::new()));
                unique.len() - 1
            });
            order.push(index);
            if offset == 0 {
                unique[index].1.push(tab_index);
            }
        }
    }

    // Each graph is parsed, checked and released before moving to the next.
    // Tabs sharing a graph may have different drafts.
    let mut documents = Vec::with_capacity(unique.len());
    let mut sync = vec![(None, false); session.tabs.len()];
    for (saved, tabs) in unique {
        let (state, container) = saved.restore_with_container()?;
        documents.push(PreparedDocument::capture(saved, &state, container));
        if !tabs.is_empty() {
            let program = resolve_graph(
                &state.graph,
                state.source_graph.as_deref(),
                state.pending_branch_arm.as_ref(),
            )
            .ok();
            for index in tabs {
                sync[index] = recovery_sync(program.as_ref(), &session.tabs[index].blog);
            }
        }
    }
    Ok(serde_json::to_string(&PreparedSession {
        session,
        documents,
        order,
        sync,
    })?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn version_one_capture_keeps_cut_endpoints_outside_the_owned_arm() {
        // Original saves wrote an unordered set of coordinate triples. The
        // container includes the prefix block for its cut pipe.
        let mut wire = json!({
            "graph": "BLOG 1.0\n0: ZXZ [0,0,0]\n",
            "inputs": [], "false_arms": [], "module_program": null,
            "pending_arm": {
                "name": "choice", "captured_true": false,
                "graph": "BLOG 1.0\n0: ZXZ [0,0,0]\n1: ZXZ [0,0,1]\n2: ZXZ [0,0,2]\n0 -> +Z\n1 -> +Z\n",
                "owned": [[0,0,2], [0,0,1]]
            }
        });
        let saved: SavedDocument = serde_json::from_value(wire.clone()).unwrap();
        wire["pending_arm"]["owned"]
            .as_array_mut()
            .unwrap()
            .reverse();
        let reordered: SavedDocument = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(reordered, saved);

        let (native, container) = saved.restore_with_container().unwrap();
        let prepared = PreparedDocument::capture(&saved, &native, container);
        let recovered = prepared.restore().unwrap();
        let arm = recovered.pending_branch_arm.unwrap();
        assert_eq!(arm.arm.blocks().count(), 2);
        assert_eq!(arm.arm.pipes().count(), 2);
        assert_eq!(arm.arm, native.pending_branch_arm.unwrap().arm);
        let resaved = SavedDocument::capture_parts(&recovered.graph, None, Some(&arm)).unwrap();
        assert_eq!(
            serde_json::to_value(&resaved).unwrap()["pending_arm"]["owned"],
            wire["pending_arm"]["owned"]
        );
        let reopened = resaved.restore().unwrap().pending_branch_arm.unwrap();
        assert_eq!(reopened.arm, arm.arm);
        assert_eq!(reopened.name, "choice");
        assert!(!reopened.captured_true);

        wire["pending_arm"]["owned"] = json!([[99, 0, 0]]);
        let broken: SavedDocument = serde_json::from_value(wire).unwrap();
        assert!(
            broken
                .restore()
                .unwrap_err()
                .to_string()
                .contains("Invalid captured arm")
        );
    }
}
