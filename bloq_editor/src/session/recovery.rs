//! Install checked source snapshots without parsing BLOG or recomputing draft
//! synchronization on the UI thread.

use super::*;
use bloq_editor_worker::recovery::PreparedSession;
#[cfg(test)]
pub(super) use bloq_editor_worker::recovery::prepare;

/// Called after the browser owner resolves the pending-recovery edit guard.
/// This never reparses saved BLOG; incomplete drafts remain untouched strings.
#[cfg(test)]
pub(crate) fn restore_prepared_json(json: &str) -> Result<EditorTabs, String> {
    restore_prepared_with_cache(json).map(|(tabs, _)| tabs)
}

pub(super) fn restore_prepared_with_cache(json: &str) -> Result<(EditorTabs, Session), String> {
    (|| -> Result<_> {
        let prepared: PreparedSession = serde_json::from_str(json)?;
        let mut remaining = vec![0usize; prepared.documents.len()];
        for &index in &prepared.order {
            *remaining
                .get_mut(index)
                .wrap_err("Invalid prepared recovery document index")? += 1;
        }
        let mut states = prepared
            .documents
            .into_iter()
            .map(|document| document.restore().map(Some))
            .collect::<Result<Vec<_>>>()?;
        let mut order = prepared.order.into_iter();
        let mut session = prepared.session;
        let tabs = restore_with(
            session.clone(),
            |_| {
                let index = order
                    .next()
                    .wrap_err("Missing prepared recovery document")?;
                remaining[index] -= 1;
                // Shared current/history documents still need independent state.
                // Move the last occurrence to avoid a redundant graph clone.
                if remaining[index] == 0 {
                    states[index].take()
                } else {
                    states[index].clone()
                }
                .wrap_err("Missing prepared recovery document")
            },
            Some(prepared.sync),
        )?;
        ensure!(order.next().is_none(), "Unused prepared recovery document");
        for (saved, state) in session.tabs.iter_mut().zip(tabs.tabs()) {
            saved.graph_revision = state.graph_state.revision;
            saved.blog_revision = state.import_export.bloq_revision;
            if saved.text_history.len() != state.import_export.text_history().len() {
                saved.text_history = Arc::from(state.import_export.text_history());
            }
            saved.text_history_revision = state.import_export.text_history_revision();
            saved.text_conflict = state.import_export.sync_conflict;
            if let Some(history) = &mut saved.history {
                Arc::make_mut(history).cache_ids = state
                    .graph_state
                    .history
                    .iter()
                    .map(|entry| entry.cache_id)
                    .collect();
            }
        }
        Ok((tabs, session))
    })()
    .map_err(|error| format!("{error:#}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bloq_graph::{Block, BlockKind};

    fn roundtrip(session: &Session) -> EditorTabs {
        let prepared = prepare(&serde_json::to_string(session).unwrap()).unwrap();
        restore_prepared_json(&prepared).unwrap()
    }

    #[test]
    fn prepared_recovery_preserves_incomplete_actions_drafts_and_history() {
        let mut tabs = EditorTabs::default();
        let state = tabs.active_mut();
        state.graph_state.graph = bloq_graph::lower_blog_ast_lenient(
            &bloq_graph::parse_blog_to_ast("BLOG 1.0\n0: ZXZ [0,0,0]\ndiscard if missing\n")
                .unwrap(),
            [],
        )
        .unwrap();
        assert!(state.graph_state.graph.action_graph_error().is_some());
        state.graph_state.commit();
        state.import_export.set_bloq_buffer("unfinished {".into());
        state
            .import_export
            .restore_text_history(vec!["previous draft".into()]);
        let session = capture_tabs(&tabs, &default(), None).unwrap();
        let restored = roundtrip(&session);
        let actual = restored.active();
        assert!(actual.graph_state.graph.action_graph_error().is_some());
        assert_eq!(actual.graph_state.graph.actions(), state_actions(&session));
        assert_eq!(actual.import_export.bloq_buffer, "unfinished {");
        assert_eq!(actual.import_export.text_history(), ["previous draft"]);
        assert_eq!(
            actual.graph_state.history.len(),
            tabs.tabs()[0].graph_state.history.len()
        );
    }

    fn state_actions(session: &Session) -> Vec<bloq_graph::Action> {
        session.tabs[0].document.restore().unwrap().graph.actions()
    }

    #[test]
    fn deduplicated_recovery_documents_remain_independent() {
        let mut tabs = EditorTabs::default();
        tabs.add_empty_tab();
        let session = capture_tabs(&tabs, &default(), None).unwrap();
        let json = prepare(&serde_json::to_string(&session).unwrap()).unwrap();
        let wire: PreparedSession = serde_json::from_str(&json).unwrap();
        assert_eq!(wire.documents.len(), 1);
        assert!(wire.order.len() > 1);
        let mut restored = restore_prepared_json(&json).unwrap();
        let state = &mut restored.active_mut().graph_state;
        state.graph.add_block(Block::new(
            [0, 0, 0],
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        ));
        assert!(state.history[state.current_index].graph.is_empty());
        assert!(restored.tabs()[1].graph_state.graph.is_empty());
    }

    #[test]
    fn identical_documents_keep_independent_draft_decisions() {
        let mut tabs = EditorTabs::default();
        let first = tabs.active().id;
        let second = tabs.add_empty_tab();
        let clean = format!(
            "{}\n# keep this comment\n",
            tabs.active().graph_state.graph.to_blog_text()
        );
        tabs.tab_mut(first)
            .unwrap()
            .import_export
            .set_bloq_buffer(clean.clone());
        tabs.tab_mut(second)
            .unwrap()
            .import_export
            .set_bloq_buffer("unfinished {".into());
        let saved = capture_tabs(&tabs, &default(), None).unwrap();
        let restored = roundtrip(&saved);
        let clean_text = &restored.tab(first).unwrap().import_export;
        assert_eq!(clean_text.bloq_buffer, clean);
        assert!(!clean_text.blocks_graph_editing());
        let draft = &restored.tab(second).unwrap().import_export;
        assert_eq!(draft.bloq_buffer, "unfinished {");
        assert!(draft.blocks_graph_editing());
    }

    #[test]
    fn prepared_recovery_matches_native_and_deduplicates_history() {
        let tabs = EditorTabs::default();
        let session = capture_tabs(&tabs, &default(), None).unwrap();
        let json = prepare(&serde_json::to_string(&session).unwrap()).unwrap();
        let wire: PreparedSession = serde_json::from_str(&json).unwrap();
        assert!(wire.documents.len() <= wire.order.len());
        let (restored, cache) = restore_prepared_with_cache(&json).unwrap();
        let captured = capture_tabs(&restored, &default(), Some(&cache)).unwrap();
        assert!(Arc::ptr_eq(
            &captured.tabs[0].document,
            &cache.tabs[0].document
        ));
        let native = restore_tabs(session).unwrap();
        assert_eq!(restored.active().id, native.active().id);
        assert_eq!(
            restored.active().graph_state.graph.to_blog_text(),
            native.active().graph_state.graph.to_blog_text()
        );
        assert_eq!(
            restored.active().import_export.recovery_sync(),
            native.active().import_export.recovery_sync()
        );
    }
}
