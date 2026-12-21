//! Durable editor documents and undo history. Runtime assets, jobs and caches are rebuilt.

use bevy::prelude::*;
use bloq_editor_worker::session::{
    GraphDocument, SESSION_VERSION, SavedCompile, SavedDocument, SavedHistory, SavedTab, SavedView,
    Session,
};
use bloq_graph::UDirection;
use color_eyre::eyre::{ContextCompat, Result, ensure};
use std::sync::Arc;

use crate::components::CameraSettings;
use crate::resources::{
    EditorState, EditorTab, EditorTabId, EditorTabs, GlobalUiSettings, GraphState,
};

#[cfg(target_arch = "wasm32")]
pub(crate) mod browser;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod native;

#[cfg(any(target_arch = "wasm32", test))]
mod retry;

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) mod recovery;

/// Protect work created while an asynchronous startup recovery is pending.
struct RecoveryGuard {
    tab: EditorTabId,
    title: String,
    view: SavedView,
    camera: CameraSettings,
}

impl RecoveryGuard {
    fn capture(world: &World) -> Self {
        let tab = world.resource::<EditorTabs>().active();
        Self {
            tab: tab.id,
            title: tab.title.clone(),
            view: capture_view(&tab.editor_state, world.resource()),
            camera: tab.camera_settings,
        }
    }

    fn pristine(&self, world: &World) -> bool {
        let tabs = world.resource::<EditorTabs>();
        let tab = tabs.active();
        let graph = &tab.graph_state;
        let text = &tab.import_export;
        tab.camera_settings == self.camera
            && tabs.tabs().len() == 1
            && tab.id == self.tab
            && tab.title == self.title
            && graph.graph.is_empty()
            && graph.history.len() == 1
            && graph.source_graph.is_none()
            && graph.pending_branch_arm.is_none()
            && text.text_history().is_empty()
            && (text.bloq_buffer.is_empty() || text.bloq_buffer == graph.graph.to_blog_text())
            && capture_view(&tab.editor_state, world.resource()) == self.view
    }
}

fn install_recovered(
    world: &mut World,
    tabs: EditorTabs,
    cache: Session,
    guard: &RecoveryGuard,
    label: &str,
) -> Result<Option<Session>, String> {
    if !guard.pristine(world) {
        let count = world.resource_mut::<EditorTabs>().append_recovered(tabs)?;
        world
            .resource_mut::<crate::resources::Notifications>()
            .push_info(format!(
                "Recovered {count} saved tab(s) beside your new work"
            ));
        return Ok(None);
    }
    let settings = session_settings(&cache).map_err(|error| error.to_string())?;
    let tab = tabs.active();
    for mut visibility in world
        .query_filtered::<&mut Visibility, With<crate::components::AxisHelper>>()
        .iter_mut(world)
    {
        *visibility = tab.editor_state.axis_visibility();
    }
    world.resource_mut::<ClearColor>().0 = settings.bg_color;
    let preset = settings.theme_preset;
    world.insert_resource(settings);
    for mut transform in world
        .query_filtered::<&mut Transform, With<crate::components::EditorCamera>>()
        .iter_mut(world)
    {
        crate::systems::camera::apply_camera_setting(&mut transform, &tab.camera_settings);
    }
    world.insert_resource(tabs);
    for mut context in world.query::<&mut bevy_egui::EguiContext>().iter_mut(world) {
        crate::theme::setup_theme(context.get_mut(), preset);
    }
    world
        .resource_mut::<crate::resources::Notifications>()
        .push_info(format!("Restored {label} session"));
    Ok(Some(cache))
}

/// Version 1 stores the window settings in each view. Follow the saved
/// active view when restoring an older file with different tab themes.
fn session_settings(session: &Session) -> Result<GlobalUiSettings> {
    let view = &session
        .tabs
        .iter()
        .find(|tab| tab.id == session.active)
        .wrap_err("Missing active tab")?
        .view;
    let [r, g, b, a] = view.bg_color;
    Ok(GlobalUiSettings {
        theme_preset: view.theme_preset,
        bg_color: Color::srgba(r, g, b, a),
    })
}

/// Browser pagehide can only flush the last captured snapshot. Keep edits
/// current for that callback, coalescing view-only changes with the save timer.
#[cfg(any(target_arch = "wasm32", test))]
fn documents_changed(session: &Session, tabs: &EditorTabs) -> bool {
    session.active != tabs.active().id
        || session.tabs.len() != tabs.tabs().len()
        || session.tabs.iter().zip(tabs.tabs()).any(|(saved, tab)| {
            let graph = &tab.graph_state;
            let import = &tab.import_export;
            saved.id != tab.id
                || saved.title != tab.title
                || saved.graph_revision != graph.revision
                || saved.blog_revision != import.bloq_revision
                || saved.text_history_revision != import.text_history_revision()
                || saved.text_conflict != import.conflict_for_save()
        })
}

fn capture_tabs(
    tabs: &EditorTabs,
    settings: &GlobalUiSettings,
    previous: Option<&Session>,
) -> Result<Session> {
    let saved = tabs
        .tabs()
        .iter()
        .map(|tab| {
            let graph = &tab.graph_state;
            let import = &tab.import_export;
            let previous =
                previous.and_then(|session| session.tabs.iter().find(|saved| saved.id == tab.id));
            let document = match previous {
                Some(saved)
                    if saved.graph_revision == graph.revision
                        && saved
                            .history
                            .as_ref()
                            .and_then(|history| history.cache_ids.get(history.current))
                            == graph
                                .history
                                .get(graph.current_index)
                                .map(|entry| &entry.cache_id) =>
                {
                    Arc::clone(&saved.document)
                }
                _ => Arc::new(capture_document(graph)?),
            };
            // Hidden clean buffers keep their old text revision across
            // graph edits. Only reuse text for the same document.
            let text_conflict = import.conflict_for_save();
            let cached = previous.filter(|saved| {
                saved.blog_revision == import.bloq_revision
                    && Arc::ptr_eq(&saved.document, &document)
                    && saved.text_conflict == text_conflict
            });
            let blog: Arc<str> = match cached {
                Some(saved) => Arc::clone(&saved.blog),
                None => import
                    .refreshed_blog_for_save(graph)
                    .map_or_else(|| Arc::from(import.bloq_buffer.as_str()), Arc::from),
            };
            let refreshed_blog = cached.map_or_else(
                || blog.as_ref() != import.bloq_buffer,
                |saved| saved.refreshed_blog,
            );
            let text_history = match previous {
                Some(saved)
                    if saved.text_history_revision == import.text_history_revision()
                        && (cached.is_some() || (!refreshed_blog && !saved.refreshed_blog)) =>
                {
                    Arc::clone(&saved.text_history)
                }
                _ => import.history_for_save(&blog),
            };
            Ok(SavedTab {
                id: tab.id,
                title: tab.title.clone(),
                document,
                history: Some(Arc::new(capture_history(
                    graph,
                    previous.and_then(|saved| saved.history.as_deref()),
                )?)),
                blog,
                text_history,
                text_conflict,
                export_path: import.export_path.clone(),
                definition_edit: import.definition_edit.clone(),
                view: capture_view(&tab.editor_state, settings),
                camera: tab.camera_settings,
                compile: SavedCompile {
                    code_distance: tab.compile_ui.code_distance_input.clone(),
                    format: tab.compile_ui.format,
                    prepare_t_with_mpps: tab.compile_ui.prepare_t_with_mpps,
                },
                graph_revision: graph.revision,
                blog_revision: import.bloq_revision,
                text_history_revision: import.text_history_revision(),
                refreshed_blog,
            })
        })
        .collect::<Result<_>>()?;
    Ok(Session {
        version: SESSION_VERSION,
        active: tabs.active().id,
        tabs: saved,
    })
}

/// Decode everything before installing anything. A broken save stays intact.
#[cfg(any(not(target_arch = "wasm32"), test))]
fn restore_tabs(session: Session) -> Result<EditorTabs> {
    restore_with(session, SavedDocument::restore, None)
}

fn restore_with(
    session: Session,
    mut document: impl FnMut(&SavedDocument) -> Result<GraphDocument>,
    sync: Option<Vec<(Option<String>, bool)>>,
) -> Result<EditorTabs> {
    if let Some(sync) = &sync {
        ensure!(
            sync.len() == session.tabs.len(),
            "Invalid recovery sync metadata"
        );
    }
    session.validate()?;
    let mut restored = Vec::with_capacity(session.tabs.len());
    let mut sync = sync.map(Vec::into_iter);
    for tab in session.tabs {
        let mut restored_tab = EditorTab::new(tab.id, tab.title);
        let current = document(&tab.document)?;
        let history = if let Some(history) = tab.history {
            let entries = history
                .documents_to_restore(&tab.document)
                .map(|saved| {
                    saved
                        .map_or_else(|| Ok(current.clone()), &mut document)
                        .map(Into::into)
                })
                .collect::<Result<_>>()?;
            Some((entries, history.current))
        } else {
            None
        };
        restored_tab.graph_state = GraphState::restored(current, history);
        restored_tab.camera_settings = tab.camera;
        restore_view(tab.view, &mut restored_tab.editor_state)?;
        restored_tab
            .editor_state
            .sync_after_graph_edit(&mut restored_tab.graph_state);
        restored_tab
            .import_export
            .set_bloq_buffer(tab.blog.to_string());
        if let Some(sync) = &mut sync {
            let (text, conflict) = sync.next().wrap_err("Missing recovery sync metadata")?;
            restored_tab.import_export.restore_recovery_sync(
                restored_tab.graph_state.revision,
                text,
                conflict,
            );
        } else {
            restored_tab
                .import_export
                .restore_graph_sync(&restored_tab.graph_state);
        }
        restored_tab
            .import_export
            .restore_text_history(tab.text_history.to_vec());
        restored_tab.import_export.sync_conflict |= tab.text_conflict;
        restored_tab.import_export.export_path = tab.export_path;
        restored_tab.import_export.definition_edit = tab.definition_edit;
        restored_tab.compile_ui.code_distance_input = tab.compile.code_distance;
        restored_tab.compile_ui.format = tab.compile.format;
        restored_tab.compile_ui.prepare_t_with_mpps = tab.compile.prepare_t_with_mpps;
        restored.push(restored_tab);
    }
    EditorTabs::from_session(restored, session.active).wrap_err("Invalid saved tab identities")
}

fn capture_history(state: &GraphState, previous: Option<&SavedHistory>) -> Result<SavedHistory> {
    ensure!(
        !state.history.is_empty() && state.current_index < state.history.len(),
        "Cannot save invalid undo history cursor"
    );
    let mut entries = Vec::with_capacity(state.history.len());
    let mut cache_ids = Vec::with_capacity(state.history.len());
    for entry in &state.history {
        let cached = previous.and_then(|saved| {
            saved
                .cache_ids
                .iter()
                .position(|id| *id == entry.cache_id)
                .and_then(|index| saved.entries.get(index))
        });
        entries.push(match cached {
            Some(document) => Arc::clone(document),
            None => Arc::new(SavedDocument::capture_parts(
                &entry.graph,
                entry.source_graph.as_deref(),
                entry.pending_branch_arm.as_ref(),
            )?),
        });
        cache_ids.push(entry.cache_id);
    }
    Ok(SavedHistory {
        entries,
        current: state.current_index,
        cache_ids,
    })
}

fn capture_document(state: &GraphState) -> Result<SavedDocument> {
    SavedDocument::capture_parts(
        &state.graph,
        state.source_graph.as_deref(),
        state.pending_branch_arm.as_ref(),
    )
}

fn capture_view(editor: &EditorState, settings: &GlobalUiSettings) -> SavedView {
    SavedView {
        block_kind: editor.block_kind,
        placement_tool: editor.placement_tool,
        mode: editor.mode,
        pipe_length: editor.pipe_length,
        transform_axis: match editor.transform_axis {
            UDirection::X => 0,
            UDirection::Y => 1,
            UDirection::Z => 2,
        },
        plane_height: editor.plane_height,
        show_axis: editor.show_axis,
        show_grid: editor.show_grid,
        show_port_tags: editor.show_port_tags,
        bg_color: settings.bg_color.to_srgba().to_f32_array(),
        selected_elements: editor.selected_elements.clone(),
        branch_name: editor.branch_name.clone(),
        view_current_layer_only: editor.view_current_layer_only,
        show_blog_buffer: editor.show_blog_buffer,
        show_help_window: editor.show_help_window,
        theme_preset: settings.theme_preset,
        gallery_panel_expanded: editor.gallery_panel_expanded,
        show_side_panel: editor.show_side_panel,
        gallery_search: editor.gallery_search.clone(),
        gallery_category: editor
            .selected_gallery_category
            .map(|category| category.to_string()),
    }
}

fn restore_view(view: SavedView, editor: &mut EditorState) -> Result<()> {
    editor.transform_axis = *[UDirection::X, UDirection::Y, UDirection::Z]
        .get(view.transform_axis)
        .wrap_err("Invalid saved transform axis")?;
    editor.block_kind = view.block_kind;
    editor.placement_tool = view.placement_tool;
    editor.mode = view.mode;
    editor.pipe_length = view.pipe_length;
    editor.plane_height = view.plane_height;
    editor.show_axis = view.show_axis;
    editor.show_grid = view.show_grid;
    editor.show_port_tags = view.show_port_tags;
    editor.selected_elements = view.selected_elements;
    editor.branch_name = view.branch_name;
    editor.view_current_layer_only = view.view_current_layer_only;
    editor.show_blog_buffer = view.show_blog_buffer;
    editor.show_help_window = view.show_help_window;
    editor.gallery_panel_expanded = view.gallery_panel_expanded;
    editor.show_side_panel = view.show_side_panel;
    editor.gallery_search = view.gallery_search;
    editor.selected_gallery_category = view
        .gallery_category
        .map(|category| category.parse())
        .transpose()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::GraphElement;
    use crate::resources::{EditorMode, PendingBranchArm};
    use crate::theme::ThemePreset;
    use bloq_editor_worker::DefinitionEdit;
    use bloq_graph::{Block, BlockKind, BranchArm};
    use serde_json::{Value, json};

    #[test]
    fn pristine_recovery_preserves_overlay_materials_and_restores_axis_visibility() {
        let mut world = World::new();
        world.init_resource::<EditorTabs>();
        world.init_resource::<crate::resources::Notifications>();
        world.init_resource::<ClearColor>();
        let mut materials = Assets::<StandardMaterial>::default();
        let mut handle = || materials.add(StandardMaterial::default());
        world.init_resource::<GlobalUiSettings>();
        let live = crate::resources::OverlayMaterials {
            highlight: handle(),
            selection: handle(),
            preview_endpoint: handle(),
            preview_endpoint_hover: handle(),
            action_candidate: handle(),
        };
        let ids = |overlay: &crate::resources::OverlayMaterials| {
            [
                overlay.highlight.id(),
                overlay.selection.id(),
                overlay.preview_endpoint.id(),
                overlay.preview_endpoint_hover.id(),
                overlay.action_candidate.id(),
            ]
        };
        let expected = ids(&live);
        world.insert_resource(live);
        let axis = world
            .spawn((crate::components::AxisHelper::X, Visibility::Visible))
            .id();
        let guard = RecoveryGuard::capture(&world);
        let mut tabs = EditorTabs::default();
        tabs.active_mut().editor_state.show_axis = false;
        let mut cache = capture(&tabs, None);
        cache.tabs[0].view.theme_preset = ThemePreset::GruvboxMaterial;
        cache.tabs[0].view.bg_color = [0.1, 0.2, 0.3, 1.0];
        install_recovered(
            &mut world,
            restore_tabs(cache.clone()).unwrap(),
            cache,
            &guard,
            "test",
        )
        .unwrap()
        .unwrap();
        assert_eq!(ids(world.resource()), expected);
        assert!(
            !world
                .resource::<EditorTabs>()
                .active()
                .editor_state
                .show_axis
        );
        assert_eq!(
            world.resource::<GlobalUiSettings>().theme_preset,
            ThemePreset::GruvboxMaterial
        );
        assert_eq!(world.resource::<ClearColor>().0, Color::srgb(0.1, 0.2, 0.3));
        assert_eq!(world.get::<Visibility>(axis), Some(&Visibility::Hidden));
    }

    #[test]
    fn recovery_does_not_replace_work_created_while_pending() {
        for draft in ["new draft", " \n\t"] {
            let mut world = World::new();
            world.init_resource::<EditorTabs>();
            world.init_resource::<GlobalUiSettings>();
            world.init_resource::<crate::resources::Notifications>();
            let guard = RecoveryGuard::capture(&world);
            let active = world.resource::<EditorTabs>().active().id;
            world
                .resource_mut::<EditorTabs>()
                .into_inner()
                .active_mut()
                .import_export
                .set_bloq_buffer(draft.into());
            let restored = EditorTabs::default();
            let cache = capture_tabs(&restored, &default(), None).unwrap();
            assert!(
                install_recovered(&mut world, restored, cache, &guard, "test")
                    .unwrap()
                    .is_none()
            );
            assert_eq!(world.resource::<EditorTabs>().active().id, active);
            assert_eq!(world.resource::<EditorTabs>().tabs().len(), 2);
            assert_eq!(
                world
                    .resource::<EditorTabs>()
                    .active()
                    .import_export
                    .bloq_buffer,
                draft
            );
        }
    }

    #[test]
    fn pending_recovery_detaches_closed_definition_parents_and_remaps_open_ones() {
        let mut world = World::new();
        world.init_resource::<EditorTabs>();
        world.init_resource::<GlobalUiSettings>();
        world.init_resource::<crate::resources::Notifications>();
        let guard = RecoveryGuard::capture(&world);
        world
            .resource_mut::<EditorTabs>()
            .open_empty()
            .set_title("New work".into());

        let mut saved = EditorTabs::default();
        let closed = saved.active().id;
        let parent = saved.add_empty_tab();
        for (owner, name) in [(closed, "Detached"), (parent, "Linked")] {
            let tab = saved.open_empty();
            tab.set_title(name.into());
            tab.import_export.definition_edit = Some(DefinitionEdit {
                parent: owner,
                name: name.into(),
                original: String::new(),
            });
        }
        saved.close(closed);
        let cache = capture(&saved, None);
        let restored = reopen(&cache).unwrap();
        install_recovered(&mut world, restored, cache, &guard, "test").unwrap();

        let tabs = world.resource::<EditorTabs>();
        let [live, _, recovered, detached, linked] = tabs.tabs() else {
            panic!("expected the new work and all three saved tabs");
        };
        assert_eq!(tabs.active().title, "New work");
        assert_eq!(live.id, closed);
        assert_ne!(recovered.id, parent);
        assert_eq!(detached.title, "Detached (recovered)");
        assert!(detached.import_export.definition_edit.is_none());
        assert_eq!(
            linked
                .import_export
                .definition_edit
                .as_ref()
                .unwrap()
                .parent,
            recovered.id
        );
    }

    #[test]
    fn browser_capture_coalesces_view_changes_but_keeps_pagehide_drafts_current() {
        let mut tabs = EditorTabs::default();
        tabs.add_empty_tab();
        let saved = capture(&tabs, None);
        tabs.active_mut().editor_state.show_axis = !tabs.active_mut().editor_state.show_axis;
        assert!(!documents_changed(&saved, &tabs));
        tabs.active_mut()
            .import_export
            .set_bloq_buffer("unsaved draft".into());
        assert!(documents_changed(&saved, &tabs));
        let saved = capture(&tabs, Some(&saved));
        assert!(!documents_changed(&saved, &tabs));
        tabs.tabs_mut()[1].graph_state.commit();
        assert!(documents_changed(&saved, &tabs));
    }

    #[test]
    fn saving_a_closed_blog_pane_updates_only_clean_text_and_retains_comments() {
        let mut tabs = EditorTabs::default();
        let original = format!(
            "{}\n# keep this\n",
            tabs.active_mut().graph_state.graph.to_blog_text()
        );
        tabs.active_mut()
            .import_export
            .set_bloq_buffer(original.clone());
        let tab = tabs.active_mut();
        tab.import_export
            .mark_synchronized(tab.graph_state.revision);
        let mut saved = capture(&tabs, None);
        for z in [0, 2] {
            tabs.active_mut().graph_state.graph.add_block(Block::new(
                IVec3::Z * z,
                BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
            ));
            tabs.active_mut().graph_state.commit();
            saved = capture(&tabs, Some(&saved));
            let expected = tabs
                .active_mut()
                .graph_state
                .resolved_graph()
                .unwrap()
                .to_blog_text();
            assert_eq!(saved.tabs[0].blog.as_ref(), expected);
            let restored = reopen(&saved).unwrap();
            let text = &restored.active().import_export;
            assert!(!text.blocks_graph_editing());
            assert_eq!(text.bloq_buffer, expected);
            assert_eq!(text.text_history(), std::slice::from_ref(&original));
            assert_eq!(tabs.active_mut().import_export.bloq_buffer, original);
        }
        tabs.active_mut()
            .import_export
            .set_bloq_buffer("unfinished {".into());
        let draft = capture(&tabs, Some(&saved));
        assert_eq!(draft.tabs[0].blog.as_ref(), "unfinished {");
        assert!(
            reopen(&draft)
                .unwrap()
                .active()
                .import_export
                .blocks_graph_editing()
        );
    }

    #[test]
    fn unopened_blog_does_not_block_finishing_a_restored_branch_arm() {
        let mut tabs = EditorTabs::default();
        tabs.active_mut().graph_state = graph("BLOG 1.0\n0: ZXZ [0,0,0]\n");
        let first = capture(&tabs, None);
        assert!(!tabs.active_mut().editor_state.show_blog_buffer);
        assert!(tabs.active_mut().import_export.bloq_buffer.is_empty());
        tabs.active_mut().graph_state.pending_branch_arm = Some(PendingBranchArm {
            name: "b0".into(),
            captured_true: false,
            arm: BranchArm::try_from_blocks([(IVec3::Z, "ZXZ")]).unwrap(),
        });
        tabs.active_mut().graph_state.commit();
        let _ = tabs.active_mut().graph_state.resolved_graph().unwrap_err();
        let saved = capture(&tabs, Some(&first));
        let mut reopened = reopen(&saved).unwrap();
        let restored = reopened.active_mut();
        assert!(restored.graph_state.pending_branch_arm.is_some());
        assert!(!restored.import_export.blocks_graph_editing());
        restored.graph_state.pending_branch_arm = None;
        restored.graph_state.commit();
        restored
            .import_export
            .refresh_from_graph(&restored.graph_state);
        assert_eq!(
            restored.import_export.bloq_buffer,
            restored
                .graph_state
                .resolved_graph()
                .unwrap()
                .to_blog_text()
        );
    }

    #[test]
    fn reopened_clean_blog_allows_finishing_an_autosaved_branch_on_both_targets() {
        use crate::resources::TestApp as _;
        use crate::systems::ui::{UiIntent, apply_intent, intent_app};
        use bloq_graph::{Direction, GalleryItem, Pipe};

        let mut app = intent_app();
        apply_intent(&mut app, UiIntent::LoadGallery(GalleryItem::YMemory));
        let initial = capture(app.world().resource(), None);
        app.insert_resource(reopen(&initial).unwrap());
        let original = app.tab().import_export.bloq_buffer.clone();
        assert!(!original.is_empty());
        assert!(!app.tab().import_export.blocks_graph_editing());
        let before = capture(app.world().resource(), None);
        let tip = IVec3::Z * 2;
        let initial_tip = app.tab().graph_state.graph.get_block(tip).unwrap().clone();
        let capture_arm = |app: &mut App, captured_true| {
            app.tab_mut()
                .editor_state
                .replace_selection([GraphElement::Block(tip), GraphElement::Pipe(IVec3::Z, tip)]);
            apply_intent(app, UiIntent::CaptureBranchArm { captured_true });
        };
        capture_arm(&mut app, false);
        assert!(app.tab().graph_state.pending_branch_arm.is_some());
        let saved = capture(app.world().resource(), Some(&before));
        assert!(saved.tabs[0].blog.is_empty());
        assert!(saved.tabs[0].refreshed_blog);
        assert!(!saved.tabs[0].text_conflict);
        assert_eq!(app.tab().import_export.bloq_buffer, original);

        for tabs in reopen_both(&saved).unwrap() {
            app.insert_resource(tabs);
            let restored = app.tab_mut();
            assert!(!restored.import_export.blocks_graph_editing());
            assert_eq!(
                restored.import_export.text_history(),
                std::slice::from_ref(&original)
            );
            let state = &mut restored.graph_state;
            assert!(state.pending_branch_arm.is_some());
            state.graph.add_block(initial_tip.clone());
            state.graph.add_pipe(Pipe::new(IVec3::Z, Direction::ZPLUS));
            state.commit();
            capture_arm(&mut app, true);
            assert!(app.tab().graph_state.pending_branch_arm.is_none());
            assert!(app.tab().graph_state.graph.branch_by_name("b0").is_some());
            assert!(!app.tab().import_export.blocks_graph_editing());
        }
    }

    #[test]
    fn incomplete_flat_edits_reopen_without_a_stale_blog_conflict() {
        let mut tabs = EditorTabs::default();
        let live = tabs.active_mut();
        live.graph_state = graph("BLOG 1.0\n0: ZXZ [0,0,0]\n");
        let state = &mut live.graph_state;
        state.source_graph = Some(Arc::new(state.graph.clone()));
        state.commit();
        live.import_export.refresh_from_graph(state);
        let original = live.import_export.bloq_buffer.clone();
        assert!(!original.is_empty());
        for draft in [
            "BLOG 1.0\n0: ZXZ [0,0,0]\n1: Port [0,0,1]\n",
            "BLOG 1.0\n0: ZXZ [0,0,0]\ndiscard if missing\n",
        ] {
            let state = &mut tabs.active_mut().graph_state;
            state.graph = graph(draft).graph;
            state.commit();
            let _ = state.resolved_graph().unwrap_err();
            let saved = capture(&tabs, None);
            assert!(saved.tabs[0].document.source_graph.is_none());
            for reopened in reopen_both(&saved).unwrap() {
                let restored = reopened.active();
                assert_eq!(
                    restored.graph_state.graph.to_blog_body_text(),
                    tabs.active().graph_state.graph.to_blog_body_text()
                );
                assert!(!restored.import_export.blocks_graph_editing());
                assert_eq!(
                    restored.import_export.text_history(),
                    std::slice::from_ref(&original)
                );
            }
        }
    }

    #[test]
    fn cleared_draft_stays_protected_when_the_graph_cannot_resolve() {
        let mut tabs = EditorTabs::default();
        let tab = tabs.active_mut();
        tab.import_export.refresh_from_graph(&tab.graph_state);
        tabs.active_mut()
            .import_export
            .set_bloq_buffer(String::new());
        tabs.active_mut().graph_state = graph("BLOG 1.0\n0: ZXZ [0,0,0]\ndiscard if missing\n");
        let _ = tabs.active_mut().graph_state.resolved_graph().unwrap_err();
        let saved = capture(&tabs, None);
        assert!(!documents_changed(&saved, &tabs));
        let reopened = reopen(&saved).unwrap();
        let text = &reopened.active().import_export;
        assert!(text.bloq_buffer.is_empty());
        assert!(text.blocks_graph_editing());
    }

    #[test]
    fn typing_reuses_recovery_history_but_history_replacement_invalidates_it() {
        let mut tabs = EditorTabs::default();
        tabs.active_mut()
            .import_export
            .replace_text_preserving_history("original".into());
        tabs.active_mut()
            .import_export
            .replace_text_preserving_history("draft".into());
        let first = capture(&tabs, None);
        tabs.active_mut()
            .import_export
            .set_bloq_buffer("typing".into());
        let typed = capture(&tabs, Some(&first));
        assert!(Arc::ptr_eq(
            &first.tabs[0].text_history,
            &typed.tabs[0].text_history
        ));
        tabs.active_mut()
            .import_export
            .replace_text_preserving_history("recovered".into());
        let recovered = capture(&tabs, Some(&typed));
        assert!(!Arc::ptr_eq(
            &typed.tabs[0].text_history,
            &recovered.tabs[0].text_history
        ));
        assert_eq!(
            recovered.tabs[0].text_history.as_ref(),
            ["original", "typing"]
        );
        tabs.active_mut()
            .import_export
            .restore_text_history(vec!["restored separately".into()]);
        let restored = capture(&tabs, Some(&recovered));
        assert_eq!(
            restored.tabs[0].text_history.as_ref(),
            ["restored separately"]
        );
    }

    #[test]
    fn legacy_session_defaults_to_empty_text_recovery_history() {
        let saved = Session::from_json(SAVED_SESSION).unwrap();
        assert!(
            saved
                .tabs
                .iter()
                .all(|tab| tab.text_history.is_empty() && !tab.text_conflict)
        );
        let tabs = restore_tabs(saved).unwrap();
        assert!(
            tabs.tabs()
                .iter()
                .all(|tab| tab.import_export.text_history().is_empty())
        );
    }

    #[test]
    fn recovery_history_is_per_tab_and_survives_repeated_restarts() {
        let mut tabs = EditorTabs::default();
        tabs.add_empty_tab();
        tabs.tabs_mut()[1]
            .import_export
            .replace_text_preserving_history("other original".into());
        tabs.tabs_mut()[1]
            .import_export
            .replace_text_preserving_history("other draft".into());
        tabs.active_mut()
            .import_export
            .replace_text_preserving_history("original commented text".into());
        tabs.active_mut()
            .import_export
            .replace_text_preserving_history("incomplete input {".into());
        tabs.active_mut().import_export.sync_conflict = true;
        let saved = capture(&tabs, None);
        tabs = reopen(&saved).unwrap();
        let restored = tabs.active();
        assert_eq!(
            restored.import_export.text_history(),
            ["original commented text"]
        );
        assert_eq!(restored.import_export.bloq_buffer, "incomplete input {");
        assert!(restored.import_export.sync_conflict);
        let second = capture(&tabs, None);
        let reopened = reopen(&second).unwrap();
        assert_eq!(
            reopened.active().import_export.text_history(),
            ["original commented text"]
        );
        assert_eq!(second.tabs[0].text_history, saved.tabs[0].text_history);
        assert_eq!(
            reopened.tabs()[1].import_export.text_history(),
            ["other original"]
        );
        assert_eq!(reopened.tabs()[1].import_export.bloq_buffer, "other draft");
    }

    #[test]
    fn recovered_invalid_text_and_later_graph_edits_refresh_cached_history() {
        let mut tabs = EditorTabs::default();
        tabs.active_mut().graph_state = graph("BLOG 1.0\n0: ZXZ [0,0,0]\n");
        let original = tabs.active_mut().graph_state.graph.to_blog_text();
        tabs.active_mut()
            .import_export
            .set_bloq_buffer(original.clone());
        let tab = tabs.active_mut();
        tab.import_export
            .mark_synchronized(tab.graph_state.revision);
        let initial = capture(&tabs, None);
        tabs.active_mut()
            .import_export
            .set_bloq_buffer("invalid draft {".into());
        tabs.active_mut()
            .import_export
            .replace_text_preserving_history(original.clone());
        let tab = tabs.active_mut();
        tab.import_export
            .mark_synchronized(tab.graph_state.revision);
        tabs.active_mut().graph_state.graph.add_block(Block::new(
            IVec3::X,
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        ));
        tabs.active_mut().graph_state.commit();
        let tab = tabs.active_mut();
        tab.import_export.refresh_from_graph(&tab.graph_state);
        let saved = capture(&tabs, Some(&initial));
        let reopened = reopen(&saved).unwrap();
        assert_eq!(
            reopened.active().import_export.text_history(),
            ["invalid draft {", original.as_str()]
        );
        let unchanged = capture(&tabs, Some(&saved));
        assert!(Arc::ptr_eq(
            &saved.tabs[0].text_history,
            &unchanged.tabs[0].text_history
        ));
    }

    #[test]
    fn restored_text_history_budget_also_updates_autosave_cache() {
        let tabs = EditorTabs::default();
        let mut saved = capture(&tabs, None);
        saved.tabs[0].text_history = (0..100).map(|i| i.to_string()).collect();
        let restored = reopen(&saved).unwrap();
        assert_eq!(restored.active().import_export.text_history().len(), 20);
        let prepared = recovery::prepare(&serde_json::to_string(&saved).unwrap()).unwrap();
        let (restored, cache) = recovery::restore_prepared_with_cache(&prepared).unwrap();
        let captured = capture(&restored, Some(&cache));
        assert_eq!(captured.tabs[0].text_history.len(), 20);
        assert_eq!(captured.tabs[0].text_history[0], "80");
    }

    // Frozen wire format, independent of the current serializer.
    const SAVED_SESSION: &str = include_str!("../tests/fixtures/session_v1_current.json");

    fn capture(tabs: &EditorTabs, previous: Option<&Session>) -> Session {
        capture_tabs(tabs, &default(), previous).unwrap()
    }

    fn reopen_both(session: &Session) -> Result<[EditorTabs; 2]> {
        let json = serde_json::to_string(session)?;
        let native = restore_tabs(Session::from_json(&json)?)?;
        let prepared = recovery::prepare(&json)?;
        let browser =
            recovery::restore_prepared_json(&prepared).map_err(color_eyre::eyre::Error::msg)?;
        Ok([native, browser])
    }

    fn reopen(session: &Session) -> Result<EditorTabs> {
        let [native, browser] = reopen_both(session)?;
        let capture_tabs = |tabs: &EditorTabs| capture_tabs(tabs, &default(), None);
        assert_eq!(
            serde_json::to_value(capture_tabs(&native)?)?,
            serde_json::to_value(capture_tabs(&browser)?)?
        );
        Ok(browser)
    }

    fn graph(source: &str) -> GraphState {
        let mut state = GraphState {
            graph: bloq_graph::lower_blog_ast_lenient(
                &bloq_graph::parse_blog_to_ast(source).unwrap(),
                [],
            )
            .unwrap(),
            ..default()
        };
        state.commit();
        state
    }

    #[test]
    fn reopen_keeps_live_drafts_and_linked_modules() {
        let mut tabs = EditorTabs::default();
        let parent = tabs.active().id;
        let program = crate::module_authoring::tests::composition();
        let parent_graph = &mut tabs.active_mut().graph_state;
        parent_graph.graph = program.flatten().unwrap();
        parent_graph.source_graph = Some(Arc::new(program.clone()));
        parent_graph.commit();
        let child = tabs.add_empty_tab();
        tabs.switch_to(child);
        let leaf = program.extract_definition("Memory").unwrap();
        tabs.active_mut().graph_state.graph = leaf.flatten().unwrap();
        tabs.active_mut().graph_state.source_graph = Some(Arc::new(leaf.clone()));
        tabs.active_mut()
            .graph_state
            .graph
            .set_block_tag(IVec3::Z, "edited")
            .unwrap();
        tabs.active_mut().graph_state.commit();
        tabs.active_mut().import_export.definition_edit = Some(DefinitionEdit {
            parent,
            name: "Memory".into(),
            original: leaf.to_blog_text(),
        });
        tabs.active_mut()
            .import_export
            .set_bloq_buffer("# 未完成 draft\nmodule main {".into());
        tabs.active_mut().camera_settings.focus = Vec3::new(9.0, 2.0, 3.0);
        tabs.active_mut().camera_settings.radius = 25.0;
        tabs.active_mut().editor_state.mode = EditorMode::Edit;
        tabs.active_mut().editor_state.show_axis = false;
        tabs.active_mut()
            .editor_state
            .selected_elements
            .insert(GraphElement::Block(IVec3::Z));
        tabs.active_mut().compile_ui.code_distance_input = "7".into();
        let saved = capture(&tabs, None);
        let json = serde_json::to_value(&saved).unwrap();
        assert!(json["tabs"][0]["document"]["module_program"].is_string());
        assert!(json["tabs"][0]["document"].get("source_graph").is_none());
        let mut reopened = reopen(&saved).unwrap();
        let restored = reopened.active();
        assert_eq!(reopened.active().id, child);
        let mut expected = serde_json::to_value(saved).unwrap();
        for (saved_tab, tab) in expected["tabs"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .zip(reopened.tabs())
        {
            saved_tab["text_conflict"] = json!(tab.import_export.sync_conflict);
        }
        assert!(restored.import_export.sync_conflict);
        assert_eq!(
            serde_json::to_value(capture(&reopened, None)).unwrap(),
            expected
        );
        assert_eq!(
            restored
                .graph_state
                .resolved_graph()
                .unwrap()
                .to_blog_text(),
            tabs.active_mut()
                .graph_state
                .resolved_graph()
                .unwrap()
                .to_blog_text()
        );
        assert_eq!(
            restored.graph_state.history.len(),
            tabs.active_mut().graph_state.history.len()
        );
        assert_ne!(reopened.add_empty_tab(), child);
    }

    #[test]
    fn capture_tracks_edits_and_closed_tabs_without_rebuilding_unchanged_graphs() {
        let mut tabs = EditorTabs::default();
        let other = tabs.add_empty_tab();
        let saved = capture(&tabs, None);
        assert_eq!(capture(&tabs, Some(&saved)), saved);
        tabs.active_mut().camera_settings.radius = 20.0;
        let next = capture(&tabs, Some(&saved));
        assert!(Arc::ptr_eq(&saved.tabs[0].document, &next.tabs[0].document));
        tabs.active_mut().graph_state = graph("BLOG 1.0\n0: ZXZ [0,0,0]\n");
        tabs.active_mut()
            .import_export
            .set_bloq_buffer("unfinished draft".into());
        tabs.close(other);
        let next = capture(&tabs, Some(&next));
        let reopened = reopen(&next).unwrap();
        assert_eq!(reopened.tabs().len(), 1);
        assert_eq!(reopened.active().graph_state.graph.block_count(), 1);
        assert_eq!(
            reopened.active().import_export.bloq_buffer,
            "unfinished draft"
        );
    }

    #[test]
    fn saved_session_restores_and_resaves_without_losing_drafts() {
        let saved = Session::from_json(SAVED_SESSION).unwrap();
        let mut expected: Value = serde_json::from_str(SAVED_SESSION).unwrap();
        let settings = session_settings(&saved).unwrap();
        let tabs = restore_tabs(saved).unwrap();
        // Version 1 gains optional recovery fields; old document/text values
        // are unchanged, while mismatched drafts acquire an explicit conflict.
        for (saved_tab, tab) in expected["tabs"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .zip(tabs.tabs())
        {
            saved_tab["text_history"] = json!([]);
            saved_tab["text_conflict"] = json!(tab.import_export.sync_conflict);
        }
        let saved = capture_tabs(&tabs, &settings, None).unwrap();
        for (tab, saved_tab) in expected["tabs"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .zip(&saved.tabs)
        {
            tab["history"] = serde_json::to_value(&saved_tab.history).unwrap();
        }
        assert_eq!(
            serde_json::from_str::<Value>(&serde_json::to_string(&saved).unwrap()).unwrap(),
            expected
        );
        let reopened = reopen(&saved).unwrap();
        assert_eq!(
            serde_json::to_value(capture_tabs(&reopened, &settings, None).unwrap()).unwrap(),
            serde_json::to_value(saved).unwrap()
        );
    }

    #[test]
    fn placement_kinds_preserve_parameters() {
        use bloq_graph::{Basis, PatchRotationKind, WalkingBoundaryKind, WalkingKind};

        let mut kinds = BlockKind::all_kinds().to_vec();
        for x in -1..=1 {
            for y in -1..=1 {
                let movement = IVec2::new(x, y);
                kinds.extend(WalkingBoundaryKind::ALL.into_iter().filter_map(|boundary| {
                    WalkingKind::new(boundary, movement)
                        .ok()
                        .map(BlockKind::Walking)
                }));
                kinds.extend([Basis::X, Basis::Z].into_iter().filter_map(|basis| {
                    PatchRotationKind::new(basis, movement)
                        .ok()
                        .map(BlockKind::PatchRotation)
                }));
            }
        }
        let mut json: Value = serde_json::from_str(SAVED_SESSION).unwrap();
        for kind in kinds {
            let block = Block::new(IVec3::ZERO, kind);
            json["tabs"][0]["view"]["block_kind"] = json!(block.to_string());
            let tabs = Session::from_json(&serde_json::to_string(&json).unwrap())
                .and_then(restore_tabs)
                .unwrap();
            let snapshot = tabs.active();
            assert_eq!(snapshot.editor_state.block_kind, kind);
            let reopened = reopen(&capture(&tabs, None)).unwrap();
            assert_eq!(reopened.active().editor_state.block_kind, kind);
        }
    }

    #[test]
    fn unsupported_versions_are_reported_before_decoding_the_payload() {
        let error =
            Session::from_json(r#"{"version":999,"tabs":"future representation"}"#).unwrap_err();
        assert!(
            error
                .to_string()
                .starts_with("Unsupported editor session version 999")
        );
    }

    #[test]
    fn history_capture_reuses_entries_and_invalidates_in_place_promotion() {
        let mut tabs = EditorTabs::default();
        tabs.active_mut().graph_state.graph.add_block(Block::new(
            IVec3::ZERO,
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        ));
        tabs.active_mut().graph_state.commit();
        let first = capture(&tabs, None);
        tabs.active_mut().graph_state.graph.add_block(Block::new(
            IVec3::X,
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        ));
        tabs.active_mut().graph_state.commit();
        let second = capture(&tabs, Some(&first));
        assert!(Arc::ptr_eq(
            &first.tabs[0].history.as_ref().unwrap().entries[1],
            &second.tabs[0].history.as_ref().unwrap().entries[1]
        ));
        tabs.active_mut().graph_state.undo();
        let undone = capture(&tabs, Some(&second));
        for (a, b) in second.tabs[0]
            .history
            .as_ref()
            .unwrap()
            .entries
            .iter()
            .zip(&undone.tabs[0].history.as_ref().unwrap().entries)
        {
            assert!(Arc::ptr_eq(a, b));
        }
        let index = tabs.active_mut().graph_state.current_index;
        tabs.active_mut()
            .graph_state
            .graph
            .set_block_tag(IVec3::ZERO, "validated")
            .unwrap();
        let graph = tabs.active_mut().graph_state.graph.clone();
        let entry = &mut tabs.active_mut().graph_state.history[index];
        entry.graph = graph;
        entry.invalidate_snapshot_cache();
        let promoted = capture(&tabs, Some(&undone));
        assert!(!Arc::ptr_eq(
            &undone.tabs[0].document,
            &promoted.tabs[0].document
        ));
        assert!(!Arc::ptr_eq(
            &undone.tabs[0].history.as_ref().unwrap().entries[index],
            &promoted.tabs[0].history.as_ref().unwrap().entries[index]
        ));
        assert!(
            promoted.tabs[0].history.as_ref().unwrap().entries[index]
                .graph
                .contains("validated")
        );
    }

    #[test]
    fn reopen_preserves_undo_redo_cursor_and_new_edits_replace_redo_branch() {
        let mut tabs = EditorTabs::default();
        for pos in [IVec3::ZERO, IVec3::X] {
            tabs.active_mut()
                .graph_state
                .graph
                .add_block(Block::new(pos, BlockKind::Cube(bloq_graph::CubeKind::ZXZ)));
            tabs.active_mut().graph_state.commit();
        }
        let end = capture(&tabs, None);
        tabs.active_mut().graph_state.undo();
        let mid = capture(&tabs, Some(&end));
        let mut reopened = reopen(&mid).unwrap();
        let state = &mut reopened.active_mut().graph_state;
        assert_eq!(state.graph.block_count(), 1);
        assert_eq!(state.history.len(), 3);
        state.redo();
        assert_eq!(state.graph.block_count(), 2);
        state.undo();
        state.graph.add_block(Block::new(
            IVec3::Y,
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        ));
        state.commit();
        let branch = capture(&reopened, Some(&mid));
        let mut reopened = reopen(&branch).unwrap();
        let state = &mut reopened.active_mut().graph_state;
        state.redo();
        assert!(state.graph.has_block_at(IVec3::Y));
        assert!(!state.graph.has_block_at(IVec3::X));
        state.undo();
        assert_eq!(state.graph.block_count(), 1);
    }

    #[test]
    fn first_flat_edit_after_native_recovery_updates_the_authored_leaf() {
        let mut tabs = EditorTabs::default();
        let leaf = crate::module_authoring::tests::stage();
        let graph = &mut tabs.active_mut().graph_state;
        graph.graph = leaf.flatten().unwrap();
        graph.source_graph = Some(Arc::new(leaf.clone()));
        graph.commit();

        let json = serde_json::to_string(&capture(&tabs, None)).unwrap();
        let mut restored = restore_tabs(Session::from_json(&json).unwrap()).unwrap();
        let graph = &mut restored.active_mut().graph_state;
        graph.graph.set_block_tag(IVec3::Z, "edited").unwrap();
        graph.commit();
        let edited = graph.resolved_graph().unwrap().to_blog_text();
        assert!(edited.contains("edited"));
        assert_eq!(graph.source_graph.as_ref().unwrap().to_blog_text(), edited);
        graph.undo();
        assert_eq!(
            graph.source_graph.as_ref().unwrap().to_blog_text(),
            leaf.to_blog_text()
        );
        graph.redo();
        assert_eq!(graph.source_graph.as_ref().unwrap().to_blog_text(), edited);
    }

    #[test]
    fn redo_after_restart_restores_authored_module_hierarchy() {
        let mut tabs = EditorTabs::default();
        let program = crate::module_authoring::tests::composition();
        tabs.active_mut().graph_state.graph = program.flatten().unwrap();
        tabs.active_mut().graph_state.source_graph = Some(Arc::new(program));
        tabs.active_mut().graph_state.commit();
        let transaction = capture_document(&tabs.active_mut().graph_state).unwrap();
        tabs.active_mut().graph_state.undo();
        let saved = capture(&tabs, None);
        let mut reopened = reopen(&saved).unwrap();
        let state = &mut reopened.active_mut().graph_state;
        assert!(state.source_graph.is_none());
        state.redo();
        assert!(state.source_graph.as_ref().unwrap().has_module_structure());
        assert_eq!(capture_document(state).unwrap(), transaction);
    }

    #[test]
    fn redo_after_restart_restores_hierarchy_and_captured_arm_transaction() {
        let mut tabs = EditorTabs::default();
        tabs.active_mut().graph_state = graph("BLOG 1.0\n0: ZXZ [0,0,0]\n");
        tabs.active_mut().graph_state.source_graph =
            Some(Arc::new(tabs.active_mut().graph_state.graph.clone()));
        let arm = graph("BLOG 1.0\n0: ZXZ [0,0,0]\n1: ZXZ [0,0,1]\n0 -> +Z\n");
        tabs.active_mut().graph_state.pending_branch_arm = Some(PendingBranchArm {
            name: "b0".into(),
            captured_true: false,
            arm: BranchArm::new(
                vec![arm.graph.get_block(IVec3::Z).unwrap().clone()],
                arm.graph.pipes().cloned().collect(),
            ),
        });
        tabs.active_mut().graph_state.commit();
        let transaction = capture_document(&tabs.active_mut().graph_state).unwrap();
        tabs.active_mut().graph_state.undo();
        let saved = capture(&tabs, None);
        let mut reopened = reopen(&saved).unwrap();
        let state = &mut reopened.active_mut().graph_state;
        assert!(state.source_graph.is_none());
        assert!(state.pending_branch_arm.is_none());
        state.redo();
        assert_eq!(capture_document(state).unwrap(), transaction);
    }

    #[test]
    fn captured_arms_and_incomplete_actions_survive_reopen() {
        let mut state = graph("BLOG 1.0\n0: ZXZ [0,0,0]\n");
        let arm = graph("BLOG 1.0\n0: ZXZ [0,0,0]\n1: ZXZ [0,0,1]\n0 -> +Z\n");
        state.pending_branch_arm = Some(PendingBranchArm {
            name: "b0".into(),
            captured_true: false,
            arm: BranchArm::new(
                vec![arm.graph.get_block(IVec3::Z).unwrap().clone()],
                arm.graph.pipes().cloned().collect(),
            ),
        });
        let saved = capture_document(&state).unwrap();
        assert_eq!(
            capture_document(&GraphState::restored(saved.restore().unwrap(), None)).unwrap(),
            saved
        );
        let state = graph("BLOG 1.0\n0: ZXZ [0,0,0]\n1: XY [1,0,0]\n0 -> +X\nm0 = measure 0\n");
        let restored = capture_document(&state).unwrap().restore().unwrap();
        assert_eq!(restored.graph.actions(), state.graph.actions());
        assert!(restored.graph.action_graph_error().is_some());
    }

    #[test]
    fn restored_ids_leave_room_for_new_and_recovered_tabs() {
        let mut saved = capture(&EditorTabs::default(), None);
        for raw in [u64::from(u32::MAX), u64::MAX] {
            let id = EditorTabId::new(raw);
            saved.active = id;
            saved.tabs[0].id = id;
            assert!(saved.validate().is_err());
            assert!(
                EditorTabs::from_session(vec![EditorTab::new(id, "saved".into())], id).is_none()
            );
        }
        saved.active = EditorTabId::new(u64::from(u32::MAX) - 1);
        saved.tabs[0].id = saved.active;
        let mut other = saved.tabs[0].clone();
        other.id = EditorTabId::new(1);
        saved.tabs.push(other);
        for mut tabs in reopen_both(&saved).unwrap() {
            tabs.close(EditorTabId::new(1));
            assert_ne!(tabs.add_empty_tab(), EditorTabId::new(1));
            tabs.append_recovered(EditorTabs::default()).unwrap();
            assert_eq!(reopen(&capture(&tabs, None)).unwrap().tabs().len(), 3);
        }
    }

    #[test]
    fn corrupt_sessions_are_rejected() {
        let saved = serde_json::to_value(capture(&EditorTabs::default(), None)).unwrap();
        let mutations: &[fn(&mut Value)] = &[
            |s| s["version"] = json!(SESSION_VERSION + 1),
            |s| s["tabs"][0]["history"]["current"] = json!(999),
            |s| s["tabs"][0]["history"]["entries"] = json!([]),
            |s| s["tabs"][0]["history"]["entries"][0]["graph"] = json!("broken BLOG"),
            |s| s["active"] = json!(999),
            |s| s["tabs"][0]["view"]["transform_axis"] = json!(3),
            |s| s["tabs"][0]["view"]["gallery_category"] = json!("unknown"),
            |s| s["tabs"][0]["view"]["pipe_length"] = json!(-1),
            |s| s["tabs"][0]["camera"]["radius"] = json!(-1),
            |s| s["tabs"][0]["document"]["graph"] = json!("broken BLOG"),
            |s| {
                s["tabs"][0]["document"]
                    .as_object_mut()
                    .unwrap()
                    .remove("false_arms");
            },
            |s| s["tabs"][0]["view"]["block_kind"] = json!("broken block kind"),
            |s| {
                s["tabs"][0]["view"]["block_kind"] =
                    json!("BLOG 1.0\n0: XZZ [0,0,0]\n1: ZXZ [1,0,0]\n")
            },
            |s| {
                let tab = s["tabs"][0].clone();
                s["tabs"].as_array_mut().unwrap().push(tab);
            },
        ];
        for mutate in mutations {
            let mut json = saved.clone();
            mutate(&mut json);
            let json = serde_json::to_string(&json).unwrap();
            assert!(Session::from_json(&json).and_then(restore_tabs).is_err());
            let _ = recovery::prepare(&json).expect_err("corrupt worker recovery");
        }
    }

    #[test]
    fn gallery_documents_preserve_hierarchy_and_branch_display() {
        for item in bloq_graph::GalleryItem::iter() {
            let program = item.build();
            let mut state = GraphState {
                graph: program.flatten().unwrap(),
                source_graph: Some(Arc::new(program)),
                ..default()
            };
            let names: Vec<_> = state
                .graph
                .branch_definitions()
                .iter()
                .map(|b| b.name.clone())
                .collect();
            for (index, name) in names.into_iter().enumerate() {
                state
                    .graph
                    .set_shown_branch_arm(&name, index % 2 == 0)
                    .unwrap();
            }
            let saved = capture_document(&state).unwrap();
            let restored = saved
                .restore()
                .unwrap_or_else(|error| panic!("{item}: {error:#}"));
            assert_eq!(
                capture_document(&GraphState::restored(restored, None)).unwrap(),
                saved,
                "{item}"
            );
        }
    }
}
