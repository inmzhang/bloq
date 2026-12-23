//! Applies queued [`UiIntent`]s in order, resolving the active tab for each action.

use crate::components::{AxisHelper, EditorCamera, GraphElement};
use crate::module_authoring::{
    ModuleEdit, edit_graph, module_elements, module_instance_at, translate_module,
};
use crate::resources::{
    EditorMode, EditorState, EditorTab, EditorTabId, EditorTabs, GlobalUiSettings, GraphState,
    ImportExportState, Notifications, PendingBranchArm, ScreenshotState, TargetState,
};
use crate::systems::camera::apply_camera_setting;
use crate::systems::input::{
    TranslationTarget, insert_graph_without_overlap, rotate_selected_elements,
    rotation_degrees_label, translate_graph, translate_selected_elements,
    translate_selected_elements_by,
};
use crate::systems::jobs::{
    EditorJobs, cancel_editor_compilation, request_concurrent_ops, request_detslice,
    schedule_import_blog_file_job, schedule_parse_blog_job, schedule_stabilizers_job,
    schedule_validate_graph_job, start_viewer_compile,
};
use crate::utils::set_plane_height;
use bevy::prelude::*;
use bevy_egui::EguiContexts;
use bloq_graph::{Action, BlockGraph, BranchArm, ModuleRotation};
use color_eyre::eyre::{self, ContextCompat, ensure};

use super::intents::{ElementEditIntent, UiIntent, UiIntentBuffer};

use crate::systems::jobs::schedule_compile_job;

/// Drains the [`UiIntentBuffer`] and applies each intent to the editor state.
pub(crate) fn apply_ui_intents_system(
    mut ui_intents: ResMut<UiIntentBuffer>,
    mut tabs: ResMut<EditorTabs>,
    mut notifications: ResMut<Notifications>,
    mut jobs: ResMut<EditorJobs>,
    mut pending_tab_close: ResMut<super::PendingTabClose>,
    mut settings: ResMut<GlobalUiSettings>,
    mut screenshot: ResMut<ScreenshotState>,
    mut contexts: EguiContexts,
    mut axis_query: Query<&mut Visibility, With<AxisHelper>>,
    mut clear_color: ResMut<ClearColor>,
    mut camera_transform: Single<&mut Transform, With<EditorCamera>>,
    #[cfg(not(target_arch = "wasm32"))] mut app_exit: MessageWriter<AppExit>,
) {
    let tab = tabs.active();
    if tab.editor_state.show_blog_buffer || tab.import_export.blocks_graph_editing() {
        let tab = tabs.active_mut();
        tab.import_export.refresh_from_graph(&tab.graph_state);
        crate::systems::jobs::schedule_live_blog(&mut jobs, &mut tabs, false);
    }

    let mut pending = ui_intents
        .drain()
        .collect::<std::collections::VecDeque<_>>();
    if pending.is_empty() {
        return;
    }
    // A preceding intent can open or close a document in this same frame.
    while let Some(intent) = pending.pop_front() {
        let (active, others) = tabs.split_active_mut();
        let tab_id = active.id;
        if active.graph_state.is_composed() && intent.changes_flat_geometry() {
            notifications.push_warn("Edit a definition in Modules, or open a flat copy");
            continue;
        }
        match intent {
            UiIntent::FinishTranslation {
                tab,
                revision,
                target,
                offset,
                compact,
            } => {
                if tab != tab_id || revision != active.graph_state.revision {
                    notifications.push_warn("Document changed; drag again");
                    continue;
                }
                match target {
                    TranslationTarget::Selection(selected) => {
                        if active.graph_state.is_composed() {
                            continue;
                        }
                        if active
                            .graph_state
                            .selection_touches_pending_branch_cut(&selected)
                        {
                            notifications
                                .push_warn("Captured arm's input boundary cannot move separately");
                            continue;
                        }
                        match translate_selected_elements_by(
                            &active.graph_state.graph,
                            &selected,
                            offset,
                        ) {
                            Ok(moved) => {
                                active
                                    .replace_graph_and_select(moved.graph, moved.selected_elements);
                            }
                            Err(error) => {
                                notifications.push_error(format!("Move rejected: {error:#}"))
                            }
                        }
                    }
                    TranslationTarget::Module(name) => {
                        let result = active
                            .graph_state
                            .resolved_graph()
                            .and_then(|program| {
                                Ok(translate_module(&program, &name, offset, compact)?)
                            })
                            .and_then(|moved| {
                                let selected = module_elements(&moved.program, &name)?;
                                install_source_graph(active, moved.program)?;
                                active.editor_state.replace_selection(selected);
                                active.import_export.module_ui.select_instance(name);
                                if moved.connections > 0 {
                                    notifications.push_info(format!(
                                        "Connected {} port pairs{}",
                                        moved.connections,
                                        if moved.compacted {
                                            " with compact seams"
                                        } else {
                                            " through cubes"
                                        }
                                    ));
                                }
                                Ok(())
                            });
                        report_module_edit(result, &mut active.import_export, &mut notifications);
                    }
                }
            }
            UiIntent::ShowBlogBuffer => {
                active.editor_state.show_blog_buffer = true;
                active.import_export.refresh_from_graph(&active.graph_state);
            }
            intent @ (UiIntent::EditModule { .. }
            | UiIntent::ImportModuleTab { .. }
            | UiIntent::WrapAsModule(_)
            | UiIntent::NewModule(_)) => {
                let open = match &intent {
                    UiIntent::NewModule(name) => Some(name.clone()),
                    _ => None,
                };
                let fit = matches!(
                    &intent,
                    UiIntent::EditModule {
                        edit: ModuleEdit::AddInstance { .. }
                            | ModuleEdit::Transform { .. }
                            | ModuleEdit::Connect { .. }
                            | ModuleEdit::Disconnect { .. }
                            | ModuleEdit::RemoveInstance(_),
                        ..
                    }
                );
                let result = (|| {
                    let program = match intent {
                        UiIntent::EditModule { revision, edit } => {
                            ensure!(
                                revision == active.graph_state.revision,
                                "Composition changed; retry this edit"
                            );
                            edit_graph(&active.graph_state.resolved_graph()?, edit)?
                        }
                        UiIntent::ImportModuleTab { tab, name } => {
                            let source = others
                                .into_iter()
                                .flatten()
                                .find(|source| source.id.get() == tab)
                                .wrap_err("Source tab is no longer open")?;
                            edit_graph(
                                &active.graph_state.resolved_graph()?,
                                ModuleEdit::Import {
                                    name,
                                    program: Box::new(source.graph_state.resolved_graph()?),
                                },
                            )?
                        }
                        UiIntent::WrapAsModule(name) => {
                            let source = active.graph_state.resolved_graph()?;
                            let empty = BlockGraph::new().with_inferred_interface()?;
                            let program = edit_graph(
                                &empty,
                                ModuleEdit::Import {
                                    name: name.clone(),
                                    program: Box::new(source),
                                },
                            )?;
                            edit_graph(
                                &program,
                                ModuleEdit::AddInstance {
                                    definition: name,
                                    name: "stage".into(),
                                },
                            )?
                        }
                        UiIntent::NewModule(name) => edit_graph(
                            &active.graph_state.resolved_graph()?,
                            ModuleEdit::Import {
                                name,
                                program: Box::new(BlockGraph::new().with_inferred_interface()?),
                            },
                        )?,
                        _ => unreachable!("module mutation matched above"),
                    };
                    install_source_graph(active, program)
                })();
                if result.is_ok() {
                    if fit {
                        active.reframe();
                    }
                    if let Some(name) = open {
                        pending.push_front(UiIntent::OpenModule(name));
                    }
                }
                report_module_edit(result, &mut active.import_export, &mut notifications);
            }
            UiIntent::OpenModule(name) => {
                let result = active
                    .graph_state
                    .resolved_graph()
                    .and_then(|program| Ok(program.extract_definition(&name)?));
                let program = match result {
                    Ok(program) => program,
                    Err(error) => {
                        report_module_edit(
                            Err(error),
                            &mut active.import_export,
                            &mut notifications,
                        );
                        continue;
                    }
                };
                let origin = bloq_editor_worker::DefinitionEdit {
                    parent: tab_id,
                    name: name.clone(),
                    original: program.to_blog_text(),
                };
                let active = tabs.open_empty();
                active.set_title(format!("Edit {name}"));
                active.import_export.definition_edit = Some(origin);
                active.import_export.export_path = format!("{name}.blog");
                active.import_export.set_bloq_buffer(program.to_blog_text());
                let result = install_source_graph(active, program);
                if result.is_ok() {
                    active
                        .import_export
                        .mark_synchronized(active.graph_state.revision);
                }
                if !active.graph_state.is_composed() {
                    active
                        .editor_state
                        .set_mode(EditorMode::Edit, &mut active.graph_state);
                }
                active.reframe();
                report_module_edit(result, &mut active.import_export, &mut notifications);
            }
            UiIntent::ApplyModuleTab => {
                let Some(origin) = active.import_export.definition_edit.as_mut() else {
                    continue;
                };
                let result = (|| {
                    let source = active.graph_state.resolved_graph()?;
                    let parent = others
                        .into_iter()
                        .flatten()
                        .find(|tab| tab.id == origin.parent)
                        .wrap_err(
                            "Parent tab is closed; add this tab to another composition instead",
                        )?;
                    let current = parent.graph_state.resolved_graph()?;
                    ensure!(
                        current.extract_definition(&origin.name)?.to_blog_text() == origin.original,
                        "This definition changed in its parent. Reopen the latest definition before applying changes"
                    );
                    let program = edit_graph(
                        &current,
                        ModuleEdit::Replace {
                            name: origin.name.clone(),
                            program: Box::new(source),
                        },
                    )?;
                    let graph = program.flatten()?;
                    let updated_source = program.extract_definition(&origin.name)?.to_blog_text();
                    Ok((program, graph, parent, updated_source))
                })();
                match result {
                    Ok((program, graph, parent, updated_source)) => {
                        origin.original = updated_source;
                        crate::systems::jobs::install_graph_into_tab(
                            parent,
                            graph,
                            Some(program),
                            None,
                        );
                        // A module edit changes the graph, not the parent's draft.
                        // Refresh clean text, or preserve pending text as a conflict.
                        if parent.editor_state.show_blog_buffer
                            || parent.import_export.blocks_graph_editing()
                        {
                            parent.import_export.refresh_from_graph(&parent.graph_state);
                        }
                        parent.import_export.module_ui.error = None;
                        parent
                            .editor_state
                            .set_mode(EditorMode::Module, &mut parent.graph_state);
                        notifications
                            .push_info(format!("Updated all instances of {}", origin.name));
                        let id = origin.parent;
                        tabs.switch_to(id);
                    }
                    Err(error) => report_module_edit(
                        Err(error),
                        &mut active.import_export,
                        &mut notifications,
                    ),
                }
            }
            intent @ (UiIntent::InspectModuleInstance(_) | UiIntent::InspectModuleElement(_)) => {
                if let Ok(program) = active.graph_state.resolved_graph() {
                    let name = match intent {
                        UiIntent::InspectModuleInstance(name) => Some(name),
                        UiIntent::InspectModuleElement(element) => {
                            module_instance_at(&program, element).ok().flatten()
                        }
                        _ => unreachable!("instance inspection matched above"),
                    };
                    if let Some(name) = name
                        && let Ok(elements) = module_elements(&program, &name)
                    {
                        active.import_export.module_ui.select_instance(name);
                        active.editor_state.replace_selection(elements);
                    }
                }
            }
            UiIntent::OpenFlatCopy => {
                let graph = active.graph_state.graph.clone();
                let title = format!("{} flat", active.title);
                let active = tabs.open_empty();
                active.set_title(title);
                active.replace_graph(graph);
                active
                    .editor_state
                    .set_mode(EditorMode::Edit, &mut active.graph_state);
                active.reframe();
            }
            UiIntent::Error(message) => notifications.push_error(message),
            UiIntent::RerenderGraph => {
                active.graph_state.needs_rerender = true;
            }
            UiIntent::SetMode(mode) => {
                if mode == EditorMode::Edit && active.graph_state.is_composed() {
                    notifications.push_warn("Edit a definition in Modules, or open a flat copy");
                    continue;
                }
                let entering_circuit =
                    active.editor_state.mode != EditorMode::Bloq && mode == EditorMode::Bloq;
                if active.editor_state.mode == EditorMode::Bloq && mode != EditorMode::Bloq {
                    active.circuit_viewer.set_hovered_node(None);
                    active.circuit_viewer.hovered_region = None;
                }
                active.editor_state.set_mode(mode, &mut active.graph_state);
                if entering_circuit {
                    start_viewer_compile(
                        &mut jobs,
                        tab_id,
                        &active.graph_state,
                        &active.compile_ui,
                        &mut active.circuit_viewer,
                        &mut notifications,
                    );
                }
            }
            UiIntent::SelectPlacementTool(tool) => {
                active.editor_state.set_placement_tool(tool);
                pending.push_front(UiIntent::SetMode(EditorMode::Edit));
            }
            UiIntent::SelectPlacementBlock(kind) => {
                active.editor_state.select_block_kind(kind);
                pending.push_front(UiIntent::SetMode(EditorMode::Edit));
            }
            UiIntent::CompileForViewer => {
                start_viewer_compile(
                    &mut jobs,
                    tab_id,
                    &active.graph_state,
                    &active.compile_ui,
                    &mut active.circuit_viewer,
                    &mut notifications,
                );
            }
            UiIntent::CancelCompilation(tab_id) => {
                cancel_editor_compilation(&mut jobs, tab_id, &mut tabs, &mut notifications);
            }
            UiIntent::SetCircuitMoment(moment) => {
                active.circuit_viewer.set_current_moment(moment);
            }
            UiIntent::SelectBloqNode(node_id) => {
                active.circuit_viewer.set_selected_node(node_id);
            }
            UiIntent::ToggleBloqNode(node_id) => {
                active.circuit_viewer.toggle_selected_node(node_id);
            }
            UiIntent::HoverBloqNode { tab, node } => {
                if tab == tab_id && active.editor_state.mode == EditorMode::Bloq {
                    active.circuit_viewer.set_hovered_node(node);
                }
            }
            UiIntent::SetConcurrentOps(enabled) => {
                request_concurrent_ops(
                    &mut jobs,
                    tab_id,
                    &mut active.circuit_viewer,
                    &mut notifications,
                    enabled,
                );
            }
            UiIntent::SetConcurrentLayer(layer) => {
                active.circuit_viewer.set_concurrent_layer(layer);
            }
            UiIntent::SetShowClassical(show) => {
                active.circuit_viewer.show_classical = show;
                // Hiding classical nodes must not leave a now-invisible node
                // selected with its attributes window floating.
                if !show {
                    active.circuit_viewer.deselect_hidden_nodes();
                }
            }
            UiIntent::SetSliceVisibility(visibility) => {
                request_detslice(
                    &mut jobs,
                    tab_id,
                    &mut active.circuit_viewer,
                    &mut notifications,
                    visibility,
                );
            }
            UiIntent::PinViewerBranches(pins) => {
                crate::systems::jobs::request_viewer_branch_pins(
                    &mut jobs,
                    tab_id,
                    active.graph_state.revision,
                    &mut active.circuit_viewer,
                    &mut notifications,
                    pins,
                );
            }
            UiIntent::CaptureBranchArm { captured_true } => {
                let selected_blocks = active
                    .editor_state
                    .selected_elements()
                    .filter_map(|element| match element {
                        GraphElement::Block(position) => Some(position),
                        GraphElement::Pipe(..) => None,
                    })
                    .collect::<Vec<_>>();
                if selected_blocks.is_empty() {
                    notifications.push_warn("Select at least one arm block first");
                    continue;
                }
                let selected_pipes = active
                    .editor_state
                    .selected_elements()
                    .filter_map(|element| match element {
                        GraphElement::Pipe(src, dst) => Some((src, dst)),
                        GraphElement::Block(_) => None,
                    })
                    .collect::<Vec<_>>();
                let mut candidate = active.graph_state.graph.clone();
                let arm = match candidate.take_branch_arm(selected_blocks, selected_pipes) {
                    Ok(arm) => arm,
                    Err(err) => {
                        notifications.push_error(format!("Could not capture branch arm: {err}"));
                        continue;
                    }
                };
                if let Some(pending) = active.graph_state.pending_branch_arm.clone() {
                    let (on_false, on_true) = if pending.captured_true {
                        (arm, pending.arm)
                    } else {
                        (pending.arm, arm)
                    };
                    if let Err(err) =
                        candidate.try_add_branch_region(pending.name.clone(), on_false, on_true)
                    {
                        notifications.push_error(format!("Could not create branch region: {err}"));
                        continue;
                    }
                    active.graph_state.pending_branch_arm = None;
                    active.replace_graph(candidate);
                    active.editor_state.branch_name = next_branch_name(&active.graph_state.graph);
                    notifications.push_info(format!(
                        "Created branch region '{}'; add its Resolve action",
                        pending.name
                    ));
                } else {
                    let name = active.editor_state.branch_name.trim().to_owned();
                    if name.is_empty() {
                        notifications.push_warn("Branch name cannot be empty");
                        continue;
                    }
                    if active.graph_state.graph.branch_by_name(&name).is_some() {
                        notifications.push_warn(format!("Branch '{name}' already exists"));
                        continue;
                    }
                    active.graph_state.pending_branch_arm = Some(PendingBranchArm {
                        name,
                        arm,
                        captured_true,
                    });
                    active.replace_graph(candidate);
                    notifications.push_info(format!(
                        "{} arm hidden; build and select the {} arm",
                        if captured_true { "True" } else { "False" },
                        if captured_true { "false" } else { "true" }
                    ));
                }
            }
            UiIntent::CancelBranchArm => {
                let Some(pending) = active.graph_state.pending_branch_arm.clone() else {
                    continue;
                };
                let mut candidate = active.graph_state.graph.clone();
                match candidate.restore_branch_arm(&pending.arm) {
                    Ok(()) => {
                        active.graph_state.pending_branch_arm = None;
                        active.replace_graph(candidate);
                        notifications.push_info("Cancelled branch arm capture");
                    }
                    Err(err) => notifications
                        .push_error(format!("Could not restore captured branch arm: {err}")),
                }
            }
            UiIntent::ShowBranchArm { name, show_true } => {
                let mut candidate = active.graph_state.graph.clone();
                match candidate.set_shown_branch_arm(&name, show_true) {
                    Ok(()) => {
                        active.replace_graph(candidate);
                        notifications.push_info(format!(
                            "Showing {} arm of {name}",
                            if show_true { "true" } else { "false" }
                        ));
                    }
                    Err(err) => notifications.push_error(format!("Could not show arm: {err}")),
                }
            }
            UiIntent::SetBackgroundColor(color) => {
                settings.bg_color = color;
                clear_color.0 = color;
            }
            UiIntent::SetAxisVisibility(show_axis) => {
                active.editor_state.show_axis = show_axis;
            }
            UiIntent::SetViewCurrentLayerOnly(enabled) => {
                active.editor_state.view_current_layer_only = enabled;
                active.graph_state.needs_rerender = true;
                if active.editor_state.mode == EditorMode::View {
                    active.editor_state.clear_stabilizers();
                }
            }
            UiIntent::SetPortTagVisibility(enabled) => {
                active.editor_state.show_port_tags = enabled;
                active.graph_state.needs_rerender = true;
            }
            UiIntent::SetPlaneHeight(plane_height) => {
                set_plane_height(
                    plane_height,
                    &mut active.editor_state,
                    &mut active.graph_state,
                );
            }
            UiIntent::ToggleTheme => {
                use crate::theme::ThemePreset;
                let theme_preset = match settings.theme_preset {
                    ThemePreset::Light => ThemePreset::GruvboxMaterial,
                    ThemePreset::GruvboxMaterial => ThemePreset::Light,
                };
                *settings = GlobalUiSettings::new(theme_preset);
                clear_color.0 = settings.bg_color;
                active.graph_state.needs_rerender = true;
            }
            UiIntent::ResetCamera => {
                active.reframe();
            }
            UiIntent::Undo | UiIntent::Redo => {
                let before = active.graph_state.current_index;
                if matches!(intent, UiIntent::Undo) {
                    active.graph_state.undo();
                } else {
                    active.graph_state.redo();
                }
                if active.graph_state.current_index != before {
                    // The draft belongs to the state that history just replaced.
                    active.target_state = TargetState::default();
                    active.editor_state.clear_hover();
                    active
                        .editor_state
                        .sync_after_graph_edit(&mut active.graph_state);
                    if active.editor_state.mode == EditorMode::Module
                        && let Some(name) = active.import_export.module_ui.selected_instance()
                    {
                        pending.push_front(UiIntent::InspectModuleInstance(name.to_owned()));
                    }
                }
            }
            UiIntent::ClearGraph => {
                active.graph_state.pending_branch_arm = None;
                active.graph_state.source_graph = None;
                active.replace_graph(BlockGraph::default());
                active.reframe();
                notifications.push_info("Graph cleared");
            }
            UiIntent::NewTab => {
                let new = tabs.open_empty();
                notifications.push_info(format!("Opened {}", new.title));
            }
            UiIntent::SelectTab(id) => tabs.switch_to(EditorTabId::new(id)),
            close_intent @ (UiIntent::RequestCloseTab(id) | UiIntent::ConfirmCloseTab(id)) => {
                let id = EditorTabId::new(id);
                if matches!(close_intent, UiIntent::RequestCloseTab(_))
                    && let Some(tab) = tabs.tab(id).filter(|tab| tab_has_work(tab))
                {
                    pending_tab_close.request = Some(super::tab_bar::PendingClose {
                        id,
                        title: tab.title.clone(),
                    });
                } else {
                    tabs.close(id);
                }
            }
            UiIntent::BeginRenameTab(id) => {
                let tab = EditorTabId::new(id);
                tabs.begin_rename(tab);
                if let Ok(ctx) = contexts.ctx_mut() {
                    ctx.memory_mut(|memory| {
                        memory.request_focus(super::tab_bar::rename_field_id(tab))
                    });
                }
            }
            UiIntent::FinishRenameTab(id) => tabs.finish_rename(EditorTabId::new(id)),
            UiIntent::CancelRenameTab(id) => tabs.cancel_rename(EditorTabId::new(id)),
            #[cfg(not(target_arch = "wasm32"))]
            UiIntent::Quit => {
                if tabs.tabs().iter().any(tab_has_work) {
                    pending_tab_close.quit_requested = true;
                } else {
                    app_exit.write(AppExit::Success);
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            UiIntent::ConfirmQuit => {
                app_exit.write(AppExit::Success);
            }
            UiIntent::RequestScreenshot => {
                screenshot.requested = true;
            }
            UiIntent::ShowShortcuts => {
                active.editor_state.show_help_window = true;
            }
            UiIntent::CopyGraphAsBlog => match active.graph_state.resolved_graph() {
                Ok(program) => {
                    pending.push_front(UiIntent::CopyToClipboard(program.to_blog_text()))
                }
                Err(error) => notifications.push_error(format!("Could not export BLOG: {error}")),
            },
            UiIntent::CopyToClipboard(text) => {
                if let Ok(ctx) = contexts.ctx_mut() {
                    ctx.copy_text(text);
                }
            }
            UiIntent::InsertGraph(inserted) => {
                // Inserting into the geometry canvas creates an independent flat copy.
                let inserted = if inserted.has_module_structure() {
                    match inserted.flatten() {
                        Ok(graph) => graph,
                        Err(err) => {
                            notifications.push_error(format!("Could not insert graph: {err}"));
                            continue;
                        }
                    }
                } else {
                    *inserted
                };
                match insert_graph_without_overlap(&active.graph_state.graph, &inserted) {
                    Ok((graph, selected_elements)) => {
                        active.replace_graph_and_select(graph, selected_elements);
                        active.reframe();
                        notifications.push_info("Inserted graph");
                    }
                    Err(err) => {
                        notifications.push_error(format!("Could not insert graph: {err:#}"))
                    }
                }
            }
            UiIntent::LoadGallery(entry) => {
                let program = entry.build();
                let graph = program.flatten().expect("gallery graph has valid geometry");
                active.import_export.set_bloq_buffer(program.to_blog_text());
                active.graph_state.pending_branch_arm = None;
                active.graph_state.source_graph = Some(std::sync::Arc::new(program));
                active.replace_graph(graph);
                active.reframe();
                active
                    .import_export
                    .mark_synchronized(active.graph_state.revision);
                active.set_title(entry.to_string());
                notifications.push_info(format!("Loaded {entry} example"));
            }
            UiIntent::FixShadowedFaces => {
                let next_graph = active.graph_state.graph.fix_shadowed_faces();
                active.replace_graph(next_graph);
                notifications.push_info("Fix shadowed face bases");
            }
            UiIntent::FillPorts => {
                apply_fill_ports(active, &mut notifications);
            }
            UiIntent::FlipXZBasis => {
                let transformed =
                    active
                        .graph_state
                        .graph
                        .flip_xz_basis_lenient()
                        .and_then(|graph| {
                            let pending = transform_pending_arm(&active.graph_state, |arm| {
                                arm.try_flip_xz_basis(&active.graph_state.graph)
                            })?;
                            Ok((graph, pending))
                        });
                let (next_graph, pending) = match transformed {
                    Ok(result) => result,
                    Err(err) => {
                        notifications.push_error(format!("Could not flip X/Z basis: {err}"));
                        continue;
                    }
                };
                active.graph_state.pending_branch_arm = pending;
                active.replace_graph(next_graph);
                notifications.push_info("Flipped X/Z basis");
            }
            UiIntent::RandomlyResolveSelectives => {
                apply_randomly_resolve_selectives(active, &mut notifications);
            }
            UiIntent::ValidateGraph => {
                schedule_validate_graph_job(
                    &mut jobs,
                    tab_id,
                    &active.graph_state,
                    &mut active.compile_ui,
                    &mut notifications,
                );
            }
            UiIntent::ToggleStabilizers {
                layer_only,
                plane_height,
            } => {
                if active.editor_state.toggle_stabilizers() {
                    active.graph_state.needs_rerender = true;
                } else {
                    schedule_stabilizers_job(
                        &mut jobs,
                        tab_id,
                        &active.graph_state,
                        layer_only,
                        plane_height,
                        &mut notifications,
                    );
                }
            }
            UiIntent::CompileGraph(request) => {
                schedule_compile_job(
                    &mut jobs,
                    tab_id,
                    &active.graph_state,
                    &mut active.compile_ui,
                    &mut notifications,
                    request,
                );
            }
            UiIntent::ExportBlog { path } => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let export_path = std::path::Path::new(&path);
                    if let Some(parent) = export_path.parent()
                        && !parent.as_os_str().is_empty()
                        && let Err(err) = std::fs::create_dir_all(parent)
                    {
                        notifications.push_error(format!(
                            "Export failed: Could not create directories ({})",
                            err
                        ));
                        continue;
                    }

                    let contents = match active
                        .graph_state
                        .resolved_graph()
                        .map(|program| program.to_blog_text())
                    {
                        Ok(blog) => blog,
                        Err(error) => {
                            notifications.push_error(format!("Export failed: {error}"));
                            continue;
                        }
                    };
                    match std::fs::write(&path, contents) {
                        Ok(_) => notifications.push_info(format!("Saved graph to {}", path)),
                        Err(err) => notifications
                            .push_error(format!("Export failed: Could not write file ({})", err)),
                    }
                }

                #[cfg(target_arch = "wasm32")]
                {
                    let file_name = std::path::Path::new(&path)
                        .file_name()
                        .and_then(|name| name.to_str())
                        .filter(|name| !name.is_empty())
                        .unwrap_or("bloq_graph.blog");
                    let contents = match active
                        .graph_state
                        .resolved_graph()
                        .map(|program| program.to_blog_text())
                    {
                        Ok(blog) => blog,
                        Err(error) => {
                            notifications.push_error(format!("Export failed: {error}"));
                            continue;
                        }
                    };
                    match crate::utils::save_download(file_name, contents.as_bytes()) {
                        Ok(Some(location)) => {
                            notifications.push_info(format!("Downloaded graph as {location}"));
                        }
                        Ok(None) => {}
                        Err(err) => {
                            notifications.push_error_report("Failed to export BLOG", &err);
                        }
                    }
                }
            }
            UiIntent::ImportBlogFromFile => {
                schedule_import_blog_file_job(&mut jobs, &mut notifications);
            }
            UiIntent::LoadBlogFile { title, buffer } => {
                if jobs.parse_blog_running() {
                    notifications.push_warn("BLOG parse is already running");
                    continue;
                }
                let destination = prepare_tab_for_import(&mut tabs, title.clone());
                // Establish the blank tab's baseline before the file becomes a draft.
                // The import worker is responsible for parsing the file.
                destination
                    .import_export
                    .refresh_from_graph(&destination.graph_state);
                schedule_parse_blog_job(
                    &mut jobs,
                    destination.id,
                    destination.graph_state.revision,
                    title,
                    &buffer,
                    &mut notifications,
                );
                destination.import_export.set_bloq_buffer(buffer);
            }
            UiIntent::LoadBlogFromBuffer => {
                crate::systems::jobs::schedule_live_blog(&mut jobs, &mut tabs, true);
            }
            UiIntent::StoreGraphToBuffer => match active
                .graph_state
                .resolved_graph()
                .map(|program| program.to_blog_text())
            {
                Ok(blog) => {
                    active.import_export.replace_text_preserving_history(blog);
                    active
                        .import_export
                        .mark_synchronized(active.graph_state.revision);
                }
                Err(error) => notifications.push_error(format!("Could not generate BLOG: {error}")),
            },
            UiIntent::SaveBlogDraft(contents) => {
                match crate::utils::save_download("bloq-draft.blog", contents.as_bytes()) {
                    Ok(Some(location)) => {
                        let action = if cfg!(target_arch = "wasm32") {
                            "Download started for"
                        } else {
                            "Saved BLOG draft to"
                        };
                        notifications.push_info(format!("{action} {location}"))
                    }
                    Ok(None) => {}
                    Err(err) => notifications.push_error_report("Failed to save BLOG draft", &err),
                }
            }
            UiIntent::SaveSvg {
                file_name,
                contents,
            } => match crate::utils::save_download(&file_name, contents.as_bytes()) {
                Ok(Some(location)) => {
                    notifications.push_info(format!("Exported SVG to {location}"))
                }
                // The user canceled the native save dialog — nothing to report.
                Ok(None) => {}
                Err(err) => notifications.push_error_report("Failed to export SVG", &err),
            },
            UiIntent::EditSelection => {
                let selected = active.editor_state.selected_elements().collect::<Vec<_>>();
                if let [element] = selected.as_slice() {
                    active.editor_state.pipe_start = None;
                    active.editor_state.clear_preview_hover();
                    crate::systems::input::open_target_editor(
                        *element,
                        &active.graph_state,
                        &mut active.target_state,
                        &mut notifications,
                    );
                }
            }
            UiIntent::ApplyElementEdit(edit) => {
                if apply_element_edit(
                    &mut active.editor_state,
                    &mut active.graph_state,
                    &mut notifications,
                    edit,
                ) {
                    close_element_editor(&mut active.editor_state, &mut active.target_state);
                }
            }
            UiIntent::CloseElementEdit => {
                close_element_editor(&mut active.editor_state, &mut active.target_state);
            }
            UiIntent::AddAction(action) => {
                let summary = action.to_string();
                let mut actions = active.graph_state.graph.actions();
                actions.push(action);
                if apply_action_edit(
                    &mut active.graph_state,
                    &mut active.editor_state,
                    actions,
                    format!("Added `{summary}`"),
                    &mut notifications,
                ) {
                    active.action_edit.cancel();
                }
            }
            UiIntent::ReplaceAction {
                index,
                expected,
                action,
            } => {
                let mut actions = active.graph_state.graph.actions();
                if actions != expected || index >= actions.len() {
                    notifications
                        .push_warn("Action changed while its draft was open; edit it again");
                    continue;
                }
                let summary = action.to_string();
                actions[index] = action;
                if apply_action_edit(
                    &mut active.graph_state,
                    &mut active.editor_state,
                    actions,
                    format!("Updated `{summary}`"),
                    &mut notifications,
                ) {
                    active.action_edit.cancel();
                }
            }
            UiIntent::RemoveAction(index) => {
                let mut actions = active.graph_state.graph.actions();
                if index >= actions.len() {
                    continue;
                }
                let summary = actions.remove(index).to_string();
                apply_action_edit(
                    &mut active.graph_state,
                    &mut active.editor_state,
                    actions,
                    format!("Removed `{summary}`"),
                    &mut notifications,
                );
            }
            UiIntent::TranslateGraph { axis, step } => {
                if selected_pending_branch_cut(&active.graph_state, &active.editor_state) {
                    notifications.push_warn("Captured arm's input boundary cannot move separately; deselect to transform the whole graph");
                    continue;
                }
                if active.editor_state.selection_count() > 0 {
                    match translate_selected_elements(
                        &active.graph_state.graph,
                        active.editor_state.selected_element_set(),
                        axis,
                        step,
                    ) {
                        Ok(result) => {
                            let delta = axis.to_ivec3() * step;
                            active.replace_graph_and_select(result.graph, result.selected_elements);
                            if result.dropped_action_count == 0 {
                                notifications
                                    .push_info(format!("Translated selection by {delta}."));
                            } else {
                                notifications.push_warn(format!(
                                    "Translated selection by {delta} and discarded {} action(s).",
                                    result.dropped_action_count
                                ));
                            }
                        }
                        Err(err) => notifications.push_warn(format!("{err:#}")),
                    }
                    continue;
                }

                let delta = axis.to_ivec3() * step;
                let transformed =
                    translate_graph(&active.graph_state.graph, axis, step).and_then(|graph| {
                        Ok((
                            graph,
                            transform_pending_arm(&active.graph_state, |arm| {
                                arm.try_with_shift(delta)
                            })?,
                        ))
                    });
                match transformed {
                    Ok((next_graph, pending)) => {
                        active.graph_state.pending_branch_arm = pending;
                        active.replace_graph(next_graph);
                        notifications.push_info(format!(
                            "Translated the whole graph by {delta}. Actions were preserved."
                        ));
                    }
                    Err(err) => notifications.push_warn(format!("{err:#}")),
                }
            }
            UiIntent::RotateGraph {
                axis,
                quarter_turns,
            } => {
                if selected_pending_branch_cut(&active.graph_state, &active.editor_state) {
                    notifications.push_warn("Captured arm's input boundary cannot move separately; deselect to transform the whole graph");
                    continue;
                }
                if active.editor_state.selection_count() > 0 {
                    match rotate_selected_elements(
                        &active.graph_state.graph,
                        active.editor_state.selected_element_set(),
                        axis,
                        quarter_turns,
                    ) {
                        Ok(result) => {
                            let axis_label = format!("{axis} axis");
                            active.replace_graph_and_select(result.graph, result.selected_elements);
                            if result.dropped_action_count == 0 {
                                notifications.push_info(format!(
                                    "Rotated selection {} around {}.",
                                    rotation_degrees_label(quarter_turns),
                                    axis_label
                                ));
                            } else {
                                notifications.push_warn(format!(
                                    "Rotated selection {} around {} and discarded {} action(s).",
                                    rotation_degrees_label(quarter_turns),
                                    axis_label,
                                    result.dropped_action_count
                                ));
                            }
                        }
                        Err(err) => notifications.push_warn(format!("{err:#}")),
                    }
                    continue;
                }

                match active
                    .graph_state
                    .graph
                    .rotate_about_origin_lenient(axis, quarter_turns)
                    .and_then(|graph| {
                        Ok((
                            graph,
                            transform_pending_arm(&active.graph_state, |arm| {
                                arm.try_with_orientation(
                                    ModuleRotation::new(axis, quarter_turns).orientation(),
                                )
                            })?,
                        ))
                    }) {
                    Ok((next_graph, pending)) => {
                        active.graph_state.pending_branch_arm = pending;
                        let dropped_action_count = active.graph_state.graph.actions().len();
                        let axis_label = format!("{axis} axis");
                        active.replace_graph(next_graph);
                        if dropped_action_count == 0 {
                            notifications.push_info(format!(
                                "Rotated the whole graph {} around {}.",
                                rotation_degrees_label(quarter_turns),
                                axis_label
                            ));
                        } else {
                            notifications.push_warn(format!(
                                "Rotated the whole graph {} around {} and discarded {} action(s).",
                                rotation_degrees_label(quarter_turns),
                                axis_label,
                                dropped_action_count
                            ));
                        }
                    }
                    Err(err) => notifications.push_warn(err.to_string()),
                }
            }
        }
    }
    // Any intent that opens, closes or imports a tab can change the active view.
    let tab = tabs.active();
    apply_camera_setting(&mut camera_transform, &tab.camera_settings);
    for mut visibility in &mut axis_query {
        visibility.set_if_neq(tab.editor_state.axis_visibility());
    }
}

fn install_source_graph(active: &mut EditorTab, program: BlockGraph) -> eyre::Result<()> {
    let graph = program.flatten()?;
    active.graph_state.source_graph = Some(std::sync::Arc::new(program));
    active.replace_graph(graph);
    active
        .editor_state
        .set_mode(EditorMode::Module, &mut active.graph_state);
    Ok(())
}

fn report_module_edit(
    result: eyre::Result<()>,
    files: &mut ImportExportState,
    notifications: &mut Notifications,
) {
    match result {
        Ok(()) => files.module_ui.error = None,
        Err(error) => {
            let message = format!("{error:#}");
            files.module_ui.error = Some(message.clone());
            notifications.push_error(message);
        }
    }
}

fn next_branch_name(graph: &BlockGraph) -> String {
    (0..)
        .map(|index| format!("b{index}"))
        .find(|name| graph.branch_by_name(name).is_none())
        .expect("an unbounded counter always escapes a finite branch set")
}

fn apply_randomly_resolve_selectives(active: &mut EditorTab, notifications: &mut Notifications) {
    if active
        .graph_state
        .graph
        .actions()
        .iter()
        .any(|action| matches!(action, bloq_graph::Action::Branch { .. }))
    {
        notifications.push_warn(
            "Project structural branches before randomly resolving selectives; graph unchanged",
        );
        return;
    }

    let (next_graph, replacements) = match active
        .graph_state
        .graph
        .randomly_resolve_selectives(rand::random())
    {
        Ok(result) => result,
        Err(err) => {
            notifications.push_error(format!("Could not resolve selectives: {err}"));
            return;
        }
    };
    let resolved_count = replacements.len();
    active.replace_graph(next_graph);
    if resolved_count == 0 {
        notifications.push_info("No selectives to resolve");
    } else {
        notifications.push_info(format!("Randomly resolved {resolved_count} selectives"));
    }
}

/// Applies the "fill ports" action: advances the cached variant cycle if one is
/// active for the current revision, otherwise computes fresh port-filling
/// variants and installs the first.
fn apply_fill_ports(active: &mut EditorTab, notifications: &mut Notifications) {
    if let Some(mut cycle) = active
        .editor_state
        .fill_ports_cycle
        .take_if(|cycle| cycle.active_revision == active.graph_state.revision)
    {
        if cycle.variants.is_empty() {
            active.editor_state.clear_fill_ports_cycle();
            notifications.push_error("Fill Ports cycle is empty");
            return;
        }

        let next_index = (cycle.current_index + 1) % cycle.variants.len();
        let total_variants = cycle.variants.len();
        let next_graph = cycle.variants[next_index].clone();
        active.replace_graph(next_graph);
        cycle.current_index = next_index;
        cycle.active_revision = active.graph_state.revision;
        active.editor_state.fill_ports_cycle = Some(cycle);
        notifications.push_info(format!(
            "Showing fill ports variant {}/{}",
            next_index + 1,
            total_variants
        ));
        return;
    }

    if !active.graph_state.graph.is_open() {
        notifications.push_warn("Graph has no open ports to fill");
        return;
    }

    match active.graph_state.graph.fill_ports_auto() {
        Ok(filled_variants) => {
            if filled_variants.is_empty() {
                notifications.push_error("Fill Ports produced no closed variants");
                return;
            }

            let variants = filled_variants
                .into_iter()
                .map(|(graph, _)| graph)
                .collect::<Vec<_>>();
            let total_variants = variants.len();
            let first_graph = variants[0].clone();
            active.replace_graph(first_graph);

            if total_variants > 1 {
                active.editor_state.fill_ports_cycle =
                    Some(crate::resources::FillPortsCycleState {
                        variants,
                        current_index: 0,
                        active_revision: active.graph_state.revision,
                    });
                notifications.push_info(format!(
                    "Filled open ports with variant 1/{}. Click Fill Ports again to cycle.",
                    total_variants
                ));
            } else {
                notifications.push_info("Filled open ports");
            }
        }
        Err(err) => {
            notifications.push_error(format!("Failed to fill open ports: {err}"));
        }
    }
}

fn transform_pending_arm(
    state: &GraphState,
    transform: impl FnOnce(&BranchArm) -> Result<BranchArm, bloq_graph::BlockGraphError>,
) -> Result<Option<PendingBranchArm>, bloq_graph::BlockGraphError> {
    state
        .pending_branch_arm
        .as_ref()
        .map(|pending| {
            Ok(PendingBranchArm {
                arm: transform(&pending.arm)?,
                ..pending.clone()
            })
        })
        .transpose()
}

fn selected_pending_branch_cut(state: &GraphState, editor: &EditorState) -> bool {
    state.selection_touches_pending_branch_cut(editor.selected_element_set())
}

/// Commits actions without physical analysis; validation adds derived metadata.
fn apply_action_edit(
    graph_state: &mut GraphState,
    editor_state: &mut EditorState,
    actions: Vec<Action>,
    success: String,
    notifications: &mut Notifications,
) -> bool {
    let mut graph = graph_state.graph.clone();
    if let Err(err) = graph.set_actions_lenient(actions) {
        notifications.push_error(format!("Action rejected: {err}"));
        return false;
    }
    let warning = match graph.action_graph_error() {
        Some(err) if err.is_incomplete_action_program() => Some(err.to_string()),
        Some(err) => {
            notifications.push_error(format!("Action rejected: {err}"));
            return false;
        }
        None => None,
    };

    graph_state.graph = graph;
    graph_state.commit_with_rerender(false);
    editor_state.sync_after_graph_edit(graph_state);
    if let Some(warning) = warning {
        notifications.push_warn(format!("{success}, but: {warning}"));
    } else {
        notifications.push_info(success);
    }
    true
}

fn apply_element_edit(
    editor_state: &mut EditorState,
    graph_state: &mut GraphState,
    notifications: &mut Notifications,
    edit: ElementEditIntent,
) -> bool {
    if !edit.tag.is_empty() && !bloq_graph::is_valid_tag(&edit.tag) {
        notifications.push_error(format!(
            "Failed to edit element: invalid tag `{}`",
            edit.tag
        ));
        return false;
    }
    let mut candidate = graph_state.graph.clone();
    let changed;
    let needs_rerender;
    match edit.target {
        GraphElement::Block(pos) => {
            if let Some(block) = candidate.get_block(pos) {
                let kind_changed = block.kind() != edit.block_kind;
                let tag_changed = block.tag().unwrap_or("") != edit.tag;
                let current_color = block.port_color().map(|color| [color.r, color.g, color.b]);
                let current_role = block.port_role();
                let desired_color = if edit.block_kind.is_port() {
                    let Some(color) = edit.block_color else {
                        notifications.push_error("A Port needs a valid RGB color");
                        return false;
                    };
                    Some(color)
                } else {
                    None
                };
                let desired_role = edit.block_kind.is_port().then_some(edit.port_role);
                let color_changed = current_color != desired_color;
                let role_changed = current_role != desired_role;
                if let Err(error) = candidate.set_block_kind(pos, edit.block_kind) {
                    notifications.push_error(format!("Failed to edit block kind: {error}"));
                    return false;
                }
                if let Err(error) = candidate.set_block_tag(pos, edit.tag.clone()) {
                    notifications.push_error(format!("Failed to edit block tag: {error}"));
                    return false;
                }
                if let Some(color) = desired_color
                    && let Err(error) = candidate.set_port_color(pos, color)
                {
                    notifications.push_error(format!("Failed to edit Port color: {error}"));
                    return false;
                }
                if let Some(role) = desired_role
                    && let Err(error) = candidate.set_port_role(pos, role)
                {
                    notifications.push_error(format!("Failed to edit Port role: {error}"));
                    return false;
                }
                changed = kind_changed || color_changed || role_changed || tag_changed;
                needs_rerender = kind_changed
                    || color_changed
                    || (tag_changed && editor_state.show_port_tags && edit.block_kind.is_port());
            } else {
                notifications.push_error(format!("Block not found at {}", pos));
                return false;
            }
        }
        GraphElement::Pipe(u, v) => {
            if let Some(pipe) = candidate.get_pipe(u, v) {
                let hadamard_changed = pipe.is_hadamard() != edit.pipe_hadamard;
                let tag_changed = pipe.tag().unwrap_or("") != edit.tag;
                if let Err(error) = candidate.set_pipe_tag(u, v, edit.tag.clone()) {
                    notifications.push_error(format!("Failed to edit pipe tag: {error}"));
                    return false;
                }
                if let Err(error) = candidate.set_pipe_hadamard(u, v, edit.pipe_hadamard) {
                    notifications.push_error(format!("Failed to edit pipe Hadamard: {error}"));
                    return false;
                }
                changed = hadamard_changed || tag_changed;
                needs_rerender = hadamard_changed;
            } else {
                notifications.push_error(format!("Pipe not found between {} and {}", u, v));
                return false;
            }
        }
    }
    if changed {
        graph_state.graph = candidate;
        graph_state.commit_with_rerender(needs_rerender);
        editor_state.sync_after_graph_edit(graph_state);
        notifications.push_info(match edit.target {
            GraphElement::Block(_) => "Block updated",
            GraphElement::Pipe(_, _) => "Pipe updated",
        });
    }
    true
}

fn close_element_editor(editor_state: &mut EditorState, target_state: &mut TargetState) {
    target_state.open_window = false;
    target_state.target = None;
    target_state.tag_buffer.clear();
    editor_state.clear_selection();
}

fn prepare_tab_for_import(tabs: &mut EditorTabs, title: Option<String>) -> &mut EditorTab {
    let tab = if tab_has_work(tabs.active()) {
        tabs.open_empty()
    } else {
        tabs.active_mut()
    };
    if let Some(title) = title {
        let title = title.trim();
        tab.set_title(if title.is_empty() { "Untitled" } else { title }.to_owned());
    }
    tab
}

fn tab_has_work(tab: &EditorTab) -> bool {
    let graph_state = &tab.graph_state;
    let import_export = &tab.import_export;
    !graph_state.graph.is_empty()
        || graph_state.source_graph.is_some()
        || graph_state.history.len() > 1
        || import_export.blocks_graph_editing()
        || !import_export.text_history().is_empty()
        || (!import_export.bloq_buffer.trim().is_empty()
            && import_export.bloq_buffer.trim() != BlockGraph::new().to_blog_text().trim())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{
        apply_action_edit, apply_element_edit, apply_randomly_resolve_selectives,
        close_element_editor, prepare_tab_for_import, tab_has_work,
    };
    use crate::components::GraphElement;
    use crate::resources::TestApp as _;
    use crate::resources::{EditorState, EditorTabs, GraphState, Notifications, TargetState};
    use crate::systems::ui::edit_element::DEFAULT_PORT_RGB;
    use crate::systems::ui::intents::ElementEditIntent;
    use bloq_graph::{
        Action, Basis, Block, BlockKind, BranchArm, CubeKind, Direction, Expr, GalleryItem,
        MeasureTarget, Pipe, SelectiveKind,
    };
    use glam::IVec3;

    pub(crate) fn intent_app() -> bevy::prelude::App {
        use bevy::prelude::*;

        let mut app = App::new();
        app.init_resource::<super::UiIntentBuffer>()
            .init_resource::<super::GlobalUiSettings>()
            .init_resource::<super::ScreenshotState>()
            .init_resource::<Notifications>()
            .init_resource::<EditorTabs>()
            .init_resource::<ClearColor>()
            .init_resource::<super::EditorJobs>()
            .init_resource::<crate::systems::ui::PendingTabClose>()
            .init_resource::<bevy_egui::EguiUserTextures>()
            .add_message::<bevy::app::AppExit>()
            .add_systems(Update, super::apply_ui_intents_system);
        app.world_mut()
            .spawn((super::EditorCamera, Transform::default()));
        app
    }

    pub(crate) fn apply_intent(app: &mut bevy::prelude::App, intent: super::UiIntent) {
        app.world_mut()
            .resource_mut::<super::UiIntentBuffer>()
            .push(intent);
        app.update();
    }

    #[test]
    fn queued_hover_cannot_rehighlight_a_node_after_leaving_bloq() {
        use super::{EditorMode, UiIntent, UiIntentBuffer};
        let mut app = intent_app();
        let tab = app.tab_mut();
        tab.editor_state.mode = EditorMode::Bloq;
        tab.circuit_viewer = crate::systems::ui::circuit_viewer::tests::compiled_viewer();
        let node = tab.circuit_viewer.nodes[0].id;
        let id = tab.id;
        let hover = || UiIntent::HoverBloqNode {
            tab: id,
            node: Some(node),
        };
        apply_intent(&mut app, hover());
        assert_eq!(app.tab().circuit_viewer.hovered_node, Some(node));

        app.tab_mut().circuit_viewer.hovered_region =
            Some(crate::resources::SliceRegionId::Observable { index: 1 });
        let mut queue = app.world_mut().resource_mut::<UiIntentBuffer>();
        queue.push(UiIntent::SetMode(EditorMode::View));
        queue.push(hover());
        app.update();
        assert_eq!(app.tab().editor_state.mode, EditorMode::View);
        assert_eq!(app.tab().circuit_viewer.hovered_node, None);
        assert_eq!(app.tab().circuit_viewer.hovered_region, None);
    }

    #[test]
    fn next_tab_clears_viewport_and_circuit_hover_without_transferring_queued_hover() {
        use super::{EditorMode, UiIntent, UiIntentBuffer};
        use crate::systems::ui::commands::{Command, CommandContext};
        let mut app = intent_app();
        let viewer = crate::systems::ui::circuit_viewer::tests::compiled_viewer();
        let node = viewer.nodes[0].id;
        let mut tabs = app.world_mut().resource_mut::<EditorTabs>();
        let first = tabs.active().id;
        let second = tabs.add_empty_tab();
        for tab in tabs.tabs_mut() {
            tab.editor_state.mode = EditorMode::Bloq;
            tab.circuit_viewer = viewer.clone();
        }
        let tab = tabs.active_mut();
        tab.editor_state.hovered_element = Some(GraphElement::Block(IVec3::Z));
        tab.circuit_viewer.set_hovered_node(Some(node));
        tab.box_selection.pending = true;
        let next = Command::NextTab.into_intent(&CommandContext {
            editor_state: &app.tab().editor_state,
            graph_state: &app.tab().graph_state,
            tabs: app.world().resource(),
            jobs: app.world().resource(),
            import_export: &app.tab().import_export,
        });
        let mut queue = app.world_mut().resource_mut::<UiIntentBuffer>();
        queue.push(next);
        queue.push(UiIntent::HoverBloqNode {
            tab: first,
            node: Some(node),
        });
        app.update();
        assert_eq!(app.tab().id, second);
        assert_eq!(app.tab().circuit_viewer.hovered_node, None);
        apply_intent(&mut app, UiIntent::SelectTab(first.get()));
        assert_eq!(app.tab().editor_state.hovered_element, None);
        assert!(!app.tab().box_selection.is_tracking());
        assert_eq!(app.tab().circuit_viewer.hovered_node, None);
    }

    #[test]
    fn placement_intents_clear_circuit_hover_when_leaving_bloq() {
        use super::{EditorMode, UiIntent};
        use crate::resources::PlacementTool;

        for intent in [
            UiIntent::SelectPlacementTool(PlacementTool::Pipe),
            UiIntent::SelectPlacementBlock(BlockKind::Cube(CubeKind::ZXZ)),
        ] {
            let mut app = intent_app();
            app.tab_mut().editor_state.mode = EditorMode::Bloq;
            app.tab_mut().circuit_viewer.hovered_node = Some(7);
            apply_intent(&mut app, intent);
            assert_eq!(app.tab().editor_state.mode, EditorMode::Edit);
            assert_eq!(app.tab().circuit_viewer.hovered_node, None);
        }
    }

    #[test]
    fn use_text_resolves_a_conflict_with_a_captured_arm_only_after_successful_parse() {
        use super::{EditorJobs, UiIntent};
        use std::time::{Duration, Instant};

        let mut app = intent_app();
        app.add_plugins(crate::systems::jobs::JobsPlugin);
        apply_intent(&mut app, UiIntent::LoadGallery(GalleryItem::YMemory));
        let tip = IVec3::Z * 2;
        app.tab_mut()
            .editor_state
            .replace_selection([GraphElement::Block(tip), GraphElement::Pipe(IVec3::Z, tip)]);
        apply_intent(
            &mut app,
            UiIntent::CaptureBranchArm {
                captured_true: false,
            },
        );
        let revision = app.tab().graph_state.revision;
        for draft in ["unfinished {", "BLOG 1.0\n0: ZXZ [4,0,0]\n"] {
            app.tab_mut().import_export.set_bloq_buffer(draft.into());
            app.update();
            assert!(app.tab().import_export.sync_conflict);
            assert!(app.tab().graph_state.pending_branch_arm.is_some());
            assert!(!app.world().resource::<EditorJobs>().is_busy());

            apply_intent(&mut app, UiIntent::LoadBlogFromBuffer);
            let deadline = Instant::now() + Duration::from_secs(5);
            while app.world().resource::<EditorJobs>().is_busy() {
                assert!(Instant::now() < deadline);
                app.update();
                std::thread::yield_now();
            }
            if draft == "unfinished {" {
                assert!(app.tab().import_export.sync_error.is_some());
                assert!(app.tab().import_export.blocks_graph_editing());
                assert_eq!(app.tab().graph_state.revision, revision);
                assert!(app.tab().graph_state.pending_branch_arm.is_some());
            }
        }
        let tab = app.tab();
        assert!(!tab.import_export.blocks_graph_editing());
        assert!(tab.graph_state.pending_branch_arm.is_none());
        assert!(tab.graph_state.graph.has_block_at(IVec3::new(4, 0, 0)));
        assert_eq!(tab.graph_state.graph.block_count(), 1);
        app.tab_mut().graph_state.undo();
        assert!(app.tab().graph_state.pending_branch_arm.is_some());
    }

    #[test]
    fn closed_blog_pane_defers_graph_refresh_and_worker_until_open() {
        let mut app = intent_app();
        let revision = app.tab().import_export.bloq_revision;
        {
            let graph = &mut app.tab_mut().graph_state;
            graph
                .graph
                .add_block(Block::new(IVec3::ZERO, BlockKind::Cube(CubeKind::ZXZ)));
            graph.commit();
        }
        app.update();
        let text = &app.tab().import_export;
        assert_eq!(text.bloq_revision, revision);
        assert!(text.bloq_buffer.is_empty());
        // Bypass the typing debounce so it cannot hide a scheduling attempt.
        let tab = app.tab_mut();
        tab.import_export
            .request_text_apply(tab.graph_state.revision);
        app.update();
        assert!(!app.world().resource::<super::EditorJobs>().is_busy());
        apply_intent(&mut app, super::UiIntent::ShowBlogBuffer);
        let text = &app.tab().import_export;
        let graph = &app.tab().graph_state;
        assert_eq!(
            text.bloq_buffer,
            graph.resolved_graph().unwrap().to_blog_text()
        );
        assert!(!text.blocks_graph_editing());
    }

    #[test]
    fn switching_tabs_preserves_graph_and_undo_history_in_place() {
        let mut app = intent_app();
        let first = app.tab().id;
        let original = {
            let graph = &mut app.tab_mut().graph_state;
            graph
                .graph
                .add_block(Block::new(IVec3::ZERO, BlockKind::Cube(CubeKind::ZXZ)));
            graph.commit();
            std::ptr::from_ref(&graph.history[1])
        };
        apply_intent(&mut app, super::UiIntent::NewTab);
        let tabs = app.world().resource::<EditorTabs>();
        assert!(tabs.active().graph_state.graph.is_empty());
        assert_eq!(
            std::ptr::from_ref(&tabs.tabs()[0].graph_state.history[1]),
            original
        );
        apply_intent(&mut app, super::UiIntent::SelectTab(first.get()));
        assert_eq!(app.tab().id, first);
        let graph = &app.tab().graph_state;
        assert_eq!(std::ptr::from_ref(&graph.history[1]), original);
        assert!(graph.graph.has_block_at(IVec3::ZERO));
    }

    #[test]
    fn queued_intents_follow_switches_and_closing_the_last_tab_creates_a_fresh_document() {
        use super::{UiIntent, UiIntentBuffer};

        let mut app = intent_app();
        let first = app.tab().id;
        let second = app.world_mut().resource_mut::<EditorTabs>().add_empty_tab();
        let mut queue = app.world_mut().resource_mut::<UiIntentBuffer>();
        queue.push(UiIntent::SelectTab(second.get()));
        queue.push(UiIntent::LoadGallery(GalleryItem::T));
        queue.push(UiIntent::SelectTab(first.get()));
        queue.push(UiIntent::ConfirmCloseTab(first.get()));
        app.update();
        assert_eq!(app.tab().id, second);
        assert!(!app.tab().graph_state.graph.is_empty());
        apply_intent(&mut app, UiIntent::ConfirmCloseTab(second.get()));
        let fresh = app.tab().id;
        assert!(fresh != first && fresh != second);
        assert!(app.tab().graph_state.graph.is_empty());
        apply_intent(&mut app, UiIntent::SelectTab(first.get()));
        apply_intent(&mut app, UiIntent::ConfirmCloseTab(first.get()));
        assert_eq!(app.tab().id, fresh);
    }

    #[test]
    fn switches_keep_window_settings_and_restore_each_tabs_axes_and_action_draft() {
        use super::UiIntent;
        use crate::resources::ActionKind;
        use crate::theme::ThemePreset;
        use bevy::prelude::*;

        let mut app = intent_app();
        app.init_resource::<crate::resources::UiInputState>()
            .init_resource::<ButtonInput<KeyCode>>()
            .add_systems(
                Update,
                crate::systems::input::action_pick_system.after(super::apply_ui_intents_system),
            );
        let axis = app
            .world_mut()
            .spawn((super::AxisHelper::Y, Visibility::Visible))
            .id();
        let first = app.tab().id;
        apply_intent(&mut app, UiIntent::SetAxisVisibility(false));
        app.tab_mut().action_edit.arm(ActionKind::Measure);
        {
            let mut state = app.world_mut().resource_mut::<super::ScreenshotState>();
            state.in_progress = true;
            state.requested = true;
        }
        apply_intent(&mut app, UiIntent::NewTab);
        assert_eq!(
            app.world().get::<Visibility>(axis),
            Some(&Visibility::Visible)
        );
        assert!(app.tab().action_edit.draft.is_none());
        {
            let mut state = app.world_mut().resource_mut::<super::ScreenshotState>();
            assert!(state.in_progress);
            state.in_progress = false;
            state.requested = false;
        }
        apply_intent(&mut app, UiIntent::ToggleTheme);
        let bg = Color::srgb(0.2, 0.3, 0.4);
        apply_intent(&mut app, UiIntent::SetBackgroundColor(bg));
        apply_intent(&mut app, UiIntent::SelectTab(first.get()));
        let state = app.world().resource::<super::GlobalUiSettings>();
        assert_eq!(state.theme_preset, ThemePreset::GruvboxMaterial);
        assert_eq!(state.bg_color, bg);
        assert_eq!(app.world().resource::<ClearColor>().0, bg);
        assert!(!app.world().resource::<super::ScreenshotState>().active());
        assert_eq!(
            app.world().get::<Visibility>(axis),
            Some(&Visibility::Hidden)
        );
        assert_eq!(app.tab().action_edit.drafting(), Some(ActionKind::Measure));
    }

    #[test]
    fn gallery_leaf_edits_keep_the_source_and_undo_history_in_sync() {
        use super::UiIntent;
        let mut app = intent_app();
        apply_intent(&mut app, UiIntent::LoadGallery(GalleryItem::T));
        let state = &mut app.tab_mut().graph_state;
        assert!(!state.is_composed());
        let pos = state.graph.blocks().next().unwrap().pos();
        let original = state.source_graph.as_ref().unwrap().to_blog_text();
        state.graph.set_block_tag(pos, "changed").unwrap();
        state.commit();
        assert_eq!(
            state
                .source_graph
                .as_ref()
                .unwrap()
                .get_block(pos)
                .unwrap()
                .tag(),
            Some("changed")
        );
        state.undo();
        assert_eq!(
            state.source_graph.as_ref().unwrap().to_blog_text(),
            original
        );
        state.redo();
        assert_eq!(
            state.source_graph.as_ref().unwrap().to_blog_text(),
            state.resolved_graph().unwrap().to_blog_text()
        );
    }

    #[test]
    fn inserting_composed_gallery_copies_complete_geometry() {
        let source = GalleryItem::ThreeBitAdder.build();
        let flat = source.flatten().unwrap();
        let mut app = intent_app();
        apply_intent(&mut app, super::UiIntent::InsertGraph(Box::new(source)));
        let state = &app.tab().graph_state;
        assert_eq!(state.graph.block_count(), flat.block_count());
        assert_eq!(state.graph.pipe_count(), flat.pipe_count());
        assert!(!state.graph.has_module_structure());
    }

    #[test]
    fn history_changes_close_element_drafts_without_clearing_selection() {
        use super::UiIntent;

        let mut app = intent_app();
        let position = IVec3::ZERO;
        {
            let state = &mut app.tab_mut().graph_state;
            state
                .graph
                .add_block(Block::new(position, BlockKind::Cube(CubeKind::ZXZ)));
            state.commit();
            state
                .graph
                .set_block_kind(position, BlockKind::Cube(CubeKind::XZZ))
                .unwrap();
            state.commit();
        }
        app.tab_mut()
            .editor_state
            .select_element(GraphElement::Block(position), false);

        for intent in [UiIntent::Undo, UiIntent::Redo] {
            app.tab_mut().target_state = TargetState {
                open_window: true,
                target: Some(GraphElement::Block(position)),
                tag_buffer: "uncommitted".into(),
                ..Default::default()
            };
            apply_intent(&mut app, intent);
            let target = &app.tab().target_state;
            assert!(!target.open_window);
            assert!(target.target.is_none());
            assert!(target.tag_buffer.is_empty());
            assert!(
                app.tab()
                    .editor_state
                    .selected_element_set()
                    .contains(&GraphElement::Block(position))
            );
        }

        // A shortcut with no available history must leave the draft alone.
        app.tab_mut().target_state.open_window = true;
        apply_intent(&mut app, UiIntent::Redo);
        assert!(app.tab().target_state.open_window);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn quitting_checks_open_work_and_waits_for_confirmation() {
        use super::UiIntent;
        use bevy::prelude::*;
        let mut empty = intent_app();
        apply_intent(&mut empty, UiIntent::Quit);
        assert!(
            !empty
                .world()
                .resource::<crate::systems::ui::PendingTabClose>()
                .quit_requested
        );
        assert!(
            !empty
                .world()
                .resource::<Messages<bevy::app::AppExit>>()
                .is_empty()
        );

        let mut app = intent_app();
        apply_intent(&mut app, UiIntent::LoadGallery(GalleryItem::CNOT));
        apply_intent(&mut app, UiIntent::NewTab);
        assert!(app.tab().graph_state.graph.is_empty());
        apply_intent(&mut app, UiIntent::Quit);
        assert!(
            app.world()
                .resource::<crate::systems::ui::PendingTabClose>()
                .quit_requested
        );
        assert!(
            app.world()
                .resource::<Messages<bevy::app::AppExit>>()
                .is_empty()
        );
        apply_intent(&mut app, UiIntent::ConfirmQuit);
        assert!(
            !app.world()
                .resource::<Messages<bevy::app::AppExit>>()
                .is_empty()
        );
    }

    #[test]
    fn copying_blog_keeps_definitions_and_instances() {
        use bevy_egui::{EguiContext, PrimaryEguiContext, egui};
        let mut app = intent_app();
        let program = crate::module_authoring::tests::composition();
        let graph = &mut app.tab_mut().graph_state;
        graph.graph = program.flatten().unwrap();
        graph.source_graph = Some(std::sync::Arc::new(program));
        let mut context = EguiContext::default();
        let ctx = context.get_mut().clone();
        app.world_mut().spawn((context, PrimaryEguiContext));
        let mut output = ctx.run_ui(Default::default(), |_| {
            apply_intent(&mut app, super::UiIntent::CopyGraphAsBlog);
        });
        output.textures_delta.clear();
        let text = output
            .platform_output
            .commands
            .iter()
            .find_map(|command| match command {
                egui::OutputCommand::CopyText(text) => Some(text),
                _ => None,
            })
            .expect("copy produces clipboard text");
        let copied = bloq_graph::BlockGraph::from_text(text).unwrap();
        assert!(copied.module("Memory").is_some());
        assert_eq!(copied.root().instances.len(), 3);
    }

    #[test]
    fn composed_adder_branch_preview_preserves_modules_and_undo() {
        use super::UiIntent;
        let program = std::sync::Arc::new(GalleryItem::ThreeBitAdder.build());
        let mut app = intent_app();
        {
            let state = &mut app.tab_mut().graph_state;
            state.graph = program.flatten().unwrap();
            state.source_graph = Some(program.clone());
            state.commit();
        }
        let names: Vec<_> = app
            .tab()
            .graph_state
            .graph
            .branch_definitions()
            .iter()
            .map(|branch| branch.name.clone())
            .collect();
        assert!(!names.is_empty());
        for name in names {
            for show_true in [false, true] {
                apply_intent(
                    &mut app,
                    UiIntent::ShowBranchArm {
                        name: name.clone(),
                        show_true,
                    },
                );
                for (intent, expected) in [
                    (None, show_true),
                    (Some(UiIntent::Undo), !show_true),
                    (Some(UiIntent::Redo), show_true),
                ] {
                    if let Some(intent) = intent {
                        apply_intent(&mut app, intent);
                    }
                    let state = &app.tab().graph_state;
                    assert_eq!(
                        state.graph.branch_by_name(&name).unwrap().shown_true(),
                        expected
                    );
                    assert!(state.is_composed());
                    assert!(std::sync::Arc::ptr_eq(
                        state.source_graph.as_ref().unwrap(),
                        &program
                    ));
                    assert!(state.needs_rerender);
                }
            }
        }
    }

    #[test]
    fn flat_adder_copy_and_store_keep_the_graph_without_analyzing_stabilizers() {
        use super::UiIntent;
        use bevy_egui::{EguiContext, PrimaryEguiContext, egui};
        let program = bloq_graph::GalleryItem::ThreeBitAdder.build();
        let mut app = intent_app();
        {
            let graph = &mut app.tab_mut().graph_state;
            graph.graph = program.flatten().unwrap();
            graph.source_graph = Some(std::sync::Arc::new(program));
        }
        apply_intent(&mut app, UiIntent::OpenFlatCopy);
        let graph = &app.tab().graph_state;
        assert!(graph.source_graph.is_none());
        let expected = graph.graph.to_blog_text();
        let mut context = EguiContext::default();
        let ctx = context.get_mut().clone();
        app.world_mut().spawn((context, PrimaryEguiContext));

        // Exercise both the new flat tab and the same document reopened as a leaf.
        for reopened in [false, true] {
            let mut output = ctx.run_ui(Default::default(), |_| {
                apply_intent(&mut app, UiIntent::CopyGraphAsBlog);
            });
            output.textures_delta.clear();
            let text = output
                .platform_output
                .commands
                .iter()
                .find_map(|command| match command {
                    egui::OutputCommand::CopyText(text) => Some(text),
                    _ => None,
                })
                .expect("copy produces clipboard text");
            assert_eq!(text, &expected, "reopened={reopened}");
            apply_intent(&mut app, UiIntent::StoreGraphToBuffer);
            assert_eq!(app.tab().import_export.bloq_buffer, expected);
            let copied = bloq_graph::lower_blog_graph_ast_deferred(
                &bloq_graph::parse_blog_program_to_ast(text).unwrap(),
            )
            .unwrap();
            let graph = &mut app.tab_mut().graph_state;
            graph.graph = copied.flatten().unwrap();
            graph.source_graph = Some(std::sync::Arc::new(copied));
        }
    }

    #[test]
    fn mouse_drop_commits_once_and_rejects_stale_or_invalid_moves() {
        use super::{TranslationTarget, UiIntent};
        for module in [false, true] {
            let mut app = intent_app();
            let program = if module {
                crate::module_authoring::tests::composition()
            } else {
                crate::module_authoring::tests::stage()
            };
            {
                let graph = &mut app.tab_mut().graph_state;
                graph.graph = program.flatten().unwrap();
                graph.source_graph = Some(std::sync::Arc::new(program));
                graph.commit();
            }
            let graph = &app.tab().graph_state;
            let before = graph.resolved_graph().unwrap().to_blog_text();
            let revision = graph.revision;
            let history = graph.current_index;
            let target = if module {
                TranslationTarget::Module("second".into())
            } else {
                TranslationTarget::Selection(GraphElement::all_in(&graph.graph).collect())
            };
            let tab = app.tab().id;
            let offset = if module {
                IVec3::new(-3, 0, 2)
            } else {
                IVec3::new(2, 3, 4)
            };
            let drop = || UiIntent::FinishTranslation {
                tab,
                revision,
                target: target.clone(),
                offset,
                compact: true,
            };
            apply_intent(&mut app, drop());
            assert_eq!(app.tab().graph_state.current_index, history + 1);
            apply_intent(&mut app, drop());
            assert_eq!(app.tab().graph_state.current_index, history + 1);
            apply_intent(&mut app, UiIntent::Undo);
            assert_eq!(
                app.tab()
                    .graph_state
                    .resolved_graph()
                    .unwrap()
                    .to_blog_text(),
                before
            );
            if module {
                let revision = app.tab().graph_state.revision;
                apply_intent(
                    &mut app,
                    UiIntent::FinishTranslation {
                        tab,
                        revision,
                        target: target.clone(),
                        offset: IVec3::new(-3, 0, 0),
                        compact: true,
                    },
                );
                assert_eq!(
                    app.tab()
                        .graph_state
                        .resolved_graph()
                        .unwrap()
                        .to_blog_text(),
                    before
                );
            }
            apply_intent(&mut app, UiIntent::NewTab);
            apply_intent(&mut app, drop());
            assert!(app.tab().graph_state.graph.is_empty());
        }
    }

    #[test]
    fn module_apply_preserves_pending_parent_text_as_conflict() {
        use super::UiIntent;
        let mut app = intent_app();
        let stage = crate::module_authoring::tests::stage();
        {
            let state = &mut app.tab_mut().graph_state;
            state.graph = stage.flatten().unwrap();
            state.source_graph = Some(std::sync::Arc::new(stage));
            state.commit();
        }
        apply_intent(&mut app, UiIntent::WrapAsModule("Memory".into()));
        apply_intent(&mut app, UiIntent::StoreGraphToBuffer);
        let parent = app.tab().id;
        apply_intent(&mut app, UiIntent::OpenModule("Memory".into()));
        {
            let state = &mut app.tab_mut().graph_state;
            state.graph.set_block_tag(IVec3::Z, "updated").unwrap();
            state.commit();
        }
        let pending = "unfinished parent draft // keep exactly\n";
        {
            let mut tabs = app.world_mut().resource_mut::<EditorTabs>();
            let parent_tab = tabs
                .tabs_mut()
                .iter_mut()
                .find(|tab| tab.id == parent)
                .unwrap();
            parent_tab.import_export.set_bloq_buffer(pending.into());
        }
        apply_intent(&mut app, UiIntent::ApplyModuleTab);
        assert_eq!(app.tab().id, parent);
        let text = &app.tab().import_export;
        assert_eq!(text.bloq_buffer, pending);
        assert!(text.sync_conflict);
        assert!(text.blocks_graph_editing());
        assert!(
            app.tab()
                .graph_state
                .resolved_graph()
                .unwrap()
                .to_blog_text()
                .contains("updated")
        );
    }

    #[test]
    fn module_editing_tabs_update_all_instances_with_undo_and_stale_edit_protection() {
        use super::{ModuleEdit, UiIntent};
        let mut app = intent_app();
        let stage = crate::module_authoring::tests::stage();
        {
            let state = &mut app.tab_mut().graph_state;
            state.graph = stage.flatten().unwrap();
            state.source_graph = Some(std::sync::Arc::new(stage));
            state.commit();
        }
        let parent = app.tab().id;
        apply_intent(&mut app, UiIntent::WrapAsModule("Memory".into()));
        let revision = app.tab().graph_state.revision;
        apply_intent(
            &mut app,
            UiIntent::EditModule {
                revision,
                edit: ModuleEdit::AddInstance {
                    definition: "Memory".into(),
                    name: "other".into(),
                },
            },
        );
        let before = app
            .tab()
            .graph_state
            .resolved_graph()
            .unwrap()
            .to_blog_text();
        apply_intent(&mut app, UiIntent::StoreGraphToBuffer);
        apply_intent(&mut app, UiIntent::OpenModule("Memory".into()));
        let child = app.tab().id;
        assert_ne!(child, parent);
        {
            let state = &mut app.tab_mut().graph_state;
            state.graph.set_block_tag(IVec3::Z, "updated").unwrap();
            state.commit();
        }
        apply_intent(&mut app, UiIntent::ApplyModuleTab);
        assert_eq!(app.tab().id, parent);
        apply_intent(&mut app, UiIntent::ShowBlogBuffer);
        let text = &app.tab().import_export;
        assert_eq!(
            text.bloq_buffer,
            app.tab()
                .graph_state
                .resolved_graph()
                .unwrap()
                .to_blog_text()
        );
        assert!(text.text_history().contains(&before));
        assert!(!text.blocks_graph_editing());
        assert_eq!(
            app.tab()
                .graph_state
                .graph
                .blocks()
                .filter(|b| b.tag() == Some("updated"))
                .count(),
            2
        );
        apply_intent(&mut app, UiIntent::Undo);
        assert_eq!(
            app.tab()
                .graph_state
                .resolved_graph()
                .unwrap()
                .to_blog_text(),
            before
        );
        apply_intent(&mut app, UiIntent::Redo);
        apply_intent(&mut app, UiIntent::StoreGraphToBuffer);
        assert!(
            app.tab()
                .import_export
                .bloq_buffer
                .contains("module Memory")
        );
        let revision = app.tab().graph_state.revision;
        apply_intent(
            &mut app,
            UiIntent::TranslateGraph {
                axis: bloq_graph::UDirection::X,
                step: 1,
            },
        );
        assert_eq!(app.tab().graph_state.revision, revision);
        apply_intent(
            &mut app,
            UiIntent::SetMode(crate::resources::EditorMode::Edit),
        );
        assert_eq!(
            app.tab().editor_state.mode,
            crate::resources::EditorMode::Module
        );

        let mut updated = crate::module_authoring::tests::stage();
        let mut body = updated.flatten().unwrap();
        body.set_block_tag(IVec3::Z, "parent_changed").unwrap();
        updated = bloq_editor_worker::session::replace_leaf_body(&updated, &body).unwrap();
        apply_intent(
            &mut app,
            UiIntent::EditModule {
                revision,
                edit: ModuleEdit::Replace {
                    name: "Memory".into(),
                    program: Box::new(updated),
                },
            },
        );
        apply_intent(&mut app, UiIntent::SelectTab(child.get()));
        apply_intent(&mut app, UiIntent::ApplyModuleTab);
        assert_eq!(app.tab().id, child);
        assert!(
            app.tab()
                .import_export
                .module_ui
                .error
                .as_ref()
                .unwrap()
                .contains("changed in its parent")
        );
        apply_intent(&mut app, UiIntent::SelectTab(parent.get()));
        apply_intent(&mut app, UiIntent::OpenFlatCopy);
        assert!(!app.tab().graph_state.is_composed());
        assert!(app.tab().graph_state.source_graph.is_none());
        apply_intent(&mut app, UiIntent::SelectTab(parent.get()));
        assert!(app.tab().graph_state.is_composed());
    }

    #[test]
    fn branch_capture_undo_redo_and_insertion_keep_hidden_geometry_owned() {
        use super::UiIntent;

        let mut app = intent_app();
        let select_arm = |app: &mut bevy::prelude::App| {
            app.tab_mut().editor_state.replace_selection([
                GraphElement::Block(IVec3::Z),
                GraphElement::Pipe(IVec3::ZERO, IVec3::Z),
            ]);
        };
        let branch_state = |app: &bevy::prelude::App| {
            let state = &app.tab().graph_state;
            (
                state.pending_branch_arm.is_some(),
                state.graph.branch_definitions().len(),
                state.graph.has_block_at(IVec3::Z),
            )
        };
        {
            let state = &mut app.tab_mut().graph_state;
            for pos in [IVec3::ZERO, IVec3::Z] {
                state
                    .graph
                    .add_block(Block::new(pos, BlockKind::Cube(CubeKind::ZXZ)));
            }
            state
                .graph
                .add_pipe(Pipe::new(IVec3::ZERO, Direction::ZPLUS));
            state.commit();
        }
        select_arm(&mut app);
        apply_intent(
            &mut app,
            UiIntent::CaptureBranchArm {
                captured_true: false,
            },
        );
        assert_eq!(branch_state(&app), (true, 0, false));
        apply_intent(&mut app, UiIntent::Undo);
        assert_eq!(branch_state(&app), (false, 0, true));
        apply_intent(&mut app, UiIntent::Redo);
        assert_eq!(branch_state(&app), (true, 0, false));

        let mut inserted = bloq_graph::BlockGraph::new();
        inserted.add_block(Block::new(IVec3::ZERO, BlockKind::Cube(CubeKind::ZXZ)));
        apply_intent(&mut app, UiIntent::InsertGraph(Box::new(inserted)));
        assert_eq!(branch_state(&app), (true, 0, false));
        apply_intent(&mut app, UiIntent::Undo);
        apply_intent(&mut app, UiIntent::CancelBranchArm);
        assert_eq!(branch_state(&app), (false, 0, true));
        apply_intent(&mut app, UiIntent::Undo);
        assert_eq!(branch_state(&app), (true, 0, false));
        {
            let state = &mut app.tab_mut().graph_state;
            state
                .graph
                .add_block(Block::new(IVec3::Z, BlockKind::Cube(CubeKind::ZXZ)));
            state
                .graph
                .add_pipe(Pipe::new(IVec3::ZERO, Direction::ZPLUS));
            state.commit();
        }
        select_arm(&mut app);
        apply_intent(
            &mut app,
            UiIntent::CaptureBranchArm {
                captured_true: true,
            },
        );
        assert_eq!(branch_state(&app), (false, 1, true));
        apply_intent(&mut app, UiIntent::Undo);
        assert_eq!(branch_state(&app), (true, 0, true));
    }

    #[test]
    fn spatial_y_basis_flip_leaves_the_graph_and_pending_arm_unchanged() {
        for pending in [false, true] {
            let mut app = intent_app();
            let (before, revision) = {
                let state = &mut app.tab_mut().graph_state;
                let host = Block::new(IVec3::ZERO, BlockKind::Cube(CubeKind::XZX));
                let cap = Block::new(IVec3::X, BlockKind::Y);
                let pipe = Pipe::new(IVec3::ZERO, Direction::XPLUS);
                state.graph.add_block(host);
                if pending {
                    state.pending_branch_arm = Some(super::PendingBranchArm {
                        name: "cap".into(),
                        arm: BranchArm::new(vec![cap], vec![pipe]),
                        captured_true: false,
                    });
                } else {
                    state.graph.add_block(cap);
                    state.graph.add_pipe(pipe);
                }
                state.commit();
                (state.graph.to_blog_text(), state.revision)
            };
            apply_intent(&mut app, super::UiIntent::FlipXZBasis);
            let state = &app.tab().graph_state;
            assert_eq!(state.revision, revision);
            assert_eq!(state.graph.to_blog_text(), before);
            assert_eq!(state.pending_branch_arm.is_some(), pending);
            if let Some(pending) = &state.pending_branch_arm {
                assert!(!pending.arm.pipes().next().unwrap().is_hadamard());
            }
            let notifications = app.world().resource::<Notifications>();
            assert!(
                notifications
                    .toasts
                    .iter()
                    .any(|toast| toast.level == crate::resources::ToastLevel::Error
                        && toast.message.contains("spatial Y"))
            );
        }
    }

    #[test]
    fn whole_graph_transforms_include_the_captured_arm_and_fail_atomically() {
        use super::UiIntent;
        let mut app = intent_app();
        {
            let state = &mut app.tab_mut().graph_state;
            state
                .graph
                .add_block(Block::new(IVec3::ZERO, BlockKind::Cube(CubeKind::ZXZ)));
            state.pending_branch_arm = Some(super::PendingBranchArm {
                name: "b0".into(),
                arm: bloq_graph::BranchArm::new(
                    vec![Block::new(IVec3::Z, BlockKind::Cube(CubeKind::ZXZ))],
                    vec![Pipe::new(IVec3::ZERO, Direction::ZPLUS)],
                ),
                captured_true: false,
            });
            state.commit();
        }
        // A partial move of the shared input must leave the capture restorable.
        app.tab_mut()
            .editor_state
            .replace_selection([GraphElement::Block(IVec3::ZERO)]);
        let revision = app.tab().graph_state.revision;
        apply_intent(
            &mut app,
            UiIntent::TranslateGraph {
                axis: bloq_graph::UDirection::X,
                step: 2,
            },
        );
        assert_eq!(app.tab().graph_state.revision, revision);
        app.tab_mut().editor_state.clear_selection();

        apply_intent(
            &mut app,
            UiIntent::TranslateGraph {
                axis: bloq_graph::UDirection::X,
                step: 2,
            },
        );
        apply_intent(
            &mut app,
            UiIntent::RotateGraph {
                axis: bloq_graph::UDirection::Z,
                quarter_turns: 1,
            },
        );
        apply_intent(&mut app, UiIntent::FlipXZBasis);
        apply_intent(&mut app, UiIntent::CancelBranchArm);
        let state = &app.tab().graph_state;
        assert!(state.pending_branch_arm.is_none());
        for pos in [IVec3::new(0, 2, 0), IVec3::new(0, 2, 1)] {
            assert_eq!(
                state.graph.get_block(pos).unwrap().kind(),
                BlockKind::Cube(CubeKind::ZXX)
            );
        }

        apply_intent(&mut app, UiIntent::Undo);
        let (before, hidden, revision) = {
            let state = &mut app.tab_mut().graph_state;
            let pending = state.pending_branch_arm.as_mut().unwrap();
            pending.arm = bloq_graph::BranchArm::new(
                pending
                    .arm
                    .blocks()
                    .cloned()
                    .chain([Block::new(
                        IVec3::new(i32::MAX, 0, 0),
                        BlockKind::Cube(CubeKind::ZXZ),
                    )])
                    .collect(),
                pending.arm.pipes().cloned().collect(),
            );
            state.commit();
            (
                state.graph.to_blog_text(),
                state.pending_branch_arm.as_ref().unwrap().arm.clone(),
                state.revision,
            )
        };
        apply_intent(
            &mut app,
            UiIntent::TranslateGraph {
                axis: bloq_graph::UDirection::X,
                step: 1,
            },
        );
        let state = &app.tab().graph_state;
        assert_eq!(state.graph.to_blog_text(), before);
        assert_eq!(state.pending_branch_arm.as_ref().unwrap().arm, hidden);
        assert_eq!(state.revision, revision);
    }

    #[test]
    fn queued_action_replacement_cannot_overwrite_a_shifted_neighbour() {
        use super::UiIntent;
        use bloq_graph::{FeedbackTarget, PauliBasis};

        let mut app = intent_app();
        let actions = [PauliBasis::X, PauliBasis::X, PauliBasis::Y].map(|pauli| Action::Feedback {
            targets: vec![FeedbackTarget {
                pauli,
                target: IVec3::ZERO,
                direction: None,
            }],
            condition: None,
        });
        {
            let state = &mut app.tab_mut().graph_state;
            state
                .graph
                .add_block(Block::new(IVec3::ZERO, BlockKind::Cube(CubeKind::ZXZ)));
            state.graph.set_actions_lenient(actions.to_vec()).unwrap();
            state.commit();
        }
        app.world_mut()
            .resource_mut::<super::UiIntentBuffer>()
            .push(UiIntent::RemoveAction(0));
        apply_intent(
            &mut app,
            UiIntent::ReplaceAction {
                index: 0,
                expected: actions.to_vec(),
                action: actions[2].clone(),
            },
        );
        assert_eq!(app.tab().graph_state.graph.actions(), actions[1..]);
    }

    #[test]
    fn switching_either_direction_between_layer_and_full_view_clears_stabilizers() {
        let mut app = intent_app();
        let stabilizers = GalleryItem::BellState
            .build()
            .flatten()
            .unwrap()
            .stabilizers()
            .unwrap();
        assert!(!stabilizers.is_empty());
        for enabled in [true, false] {
            app.tab_mut().editor_state.stabilizers = stabilizers.clone();
            apply_intent(&mut app, super::UiIntent::SetViewCurrentLayerOnly(enabled));
            assert!(app.tab().editor_state.stabilizers.is_empty());
        }
    }

    #[test]
    fn rejected_action_keeps_populated_draft_and_success_closes_it() {
        use bloq_graph::{Action, Expr};
        for replace in [false, true] {
            let mut app = intent_app();
            let original = Action::Let {
                name: "a".into(),
                expr: Expr::Var("m0".into()),
            };
            let invalid = Action::Let {
                name: "m0".into(),
                expr: Expr::Var("m0".into()),
            };
            let mut graph = bloq_graph::BlockGraph::default();
            graph
                .set_actions_with_inputs(vec![original.clone()], ["m0".into()])
                .unwrap();
            app.tab_mut().graph_state.graph = graph.clone();
            app.tab_mut().action_edit.edit(0, &invalid, &graph);
            let before = app.tab().action_edit.draft.clone();
            let revision = app.tab().graph_state.revision;
            let history_len = app.tab().graph_state.history.len();
            apply_intent(
                &mut app,
                if replace {
                    super::UiIntent::ReplaceAction {
                        index: 0,
                        expected: vec![original.clone()],
                        action: invalid,
                    }
                } else {
                    super::UiIntent::AddAction(invalid)
                },
            );
            assert_eq!(app.tab().action_edit.draft, before);
            let current = &app.tab().graph_state;
            assert_eq!(current.graph.actions(), std::slice::from_ref(&original));
            assert_eq!(current.revision, revision);
            assert_eq!(current.history.len(), history_len);
            apply_intent(
                &mut app,
                super::UiIntent::ReplaceAction {
                    index: 0,
                    expected: vec![original],
                    action: Action::Let {
                        name: "fixed".into(),
                        expr: Expr::Var("m0".into()),
                    },
                },
            );
            assert!(app.tab().action_edit.draft.is_none());
            assert_eq!(app.tab().graph_state.revision, revision + 1);
        }
    }

    #[test]
    fn action_edit_commits_without_physical_analysis() {
        let mut graph_state = GraphState {
            graph: GalleryItem::T.build().flatten().unwrap(),
            ..Default::default()
        };
        let actions = graph_state.graph.actions();

        apply_action_edit(
            &mut graph_state,
            &mut EditorState::default(),
            actions,
            "Updated actions".to_string(),
            &mut Notifications::default(),
        );

        assert_eq!(graph_state.revision, 1);
        assert!(!graph_state.graph.action_graph().is_analyzed());
    }

    #[test]
    fn failed_attribute_edit_preserves_graph_history_and_dialog_draft() {
        let mut app = intent_app();
        app.tab_mut()
            .graph_state
            .graph
            .add_block(Block::new(IVec3::ZERO, BlockKind::Cube(CubeKind::ZXZ)));
        {
            let dialog = &mut app.tab_mut().target_state;
            dialog.open_window = true;
            dialog.target = Some(GraphElement::Block(IVec3::ZERO));
            dialog.tag_buffer = "unfinished".into();
        }
        let before = app.tab().graph_state.graph.to_blog_text();
        apply_intent(
            &mut app,
            super::UiIntent::ApplyElementEdit(ElementEditIntent {
                target: GraphElement::Block(IVec3::ZERO),
                block_kind: BlockKind::Port,
                block_color: None,
                port_role: bloq_graph::PortRole::Auto,
                tag: "new_tag".into(),
                pipe_hadamard: false,
            }),
        );
        let graph = &app.tab().graph_state;
        assert_eq!(graph.graph.to_blog_text(), before);
        assert_eq!(graph.revision, 0);
        let dialog = &app.tab().target_state;
        assert!(dialog.open_window);
        assert_eq!(dialog.tag_buffer, "unfinished");
        assert_eq!(dialog.target, Some(GraphElement::Block(IVec3::ZERO)));
    }

    #[test]
    fn apply_element_edit_sets_pipe_hadamard_and_commits() {
        let pipe_start = IVec3::ZERO;
        let pipe_end = IVec3::X;
        let mut editor_state = EditorState::default();
        let mut graph_state = GraphState::default();
        graph_state
            .graph
            .add_block(Block::new(pipe_start, BlockKind::Cube(CubeKind::ZXZ)));
        graph_state
            .graph
            .add_block(Block::new(pipe_end, BlockKind::Cube(CubeKind::ZXZ)));
        graph_state
            .graph
            .add_pipe(Pipe::new(pipe_start, Direction::XPLUS));
        let initial_history_len = graph_state.history.len();

        apply_element_edit(
            &mut editor_state,
            &mut graph_state,
            &mut Notifications::default(),
            ElementEditIntent {
                target: GraphElement::Pipe(pipe_start, pipe_end),
                block_kind: BlockKind::Cube(CubeKind::ZXZ),
                block_color: None,
                port_role: bloq_graph::PortRole::Auto,
                tag: "bridge".to_string(),
                pipe_hadamard: true,
            },
        );

        let pipe = graph_state
            .graph
            .get_pipe(pipe_start, pipe_end)
            .expect("pipe should still exist after edit");
        assert!(pipe.is_hadamard());
        assert_eq!(pipe.tag(), Some("bridge"));
        assert_eq!(graph_state.history.len(), initial_history_len + 1);
        assert_eq!(graph_state.current_index, initial_history_len);
        assert_eq!(graph_state.revision, 1);
    }

    #[test]
    fn random_selective_resolution_refuses_structural_branches_without_mutation() {
        let prefix = IVec3::ZERO;
        let target = IVec3::Z;
        let reader = IVec3::new(2, 0, 0);
        let mut graph_state = GraphState::default();
        for pos in [prefix, reader] {
            graph_state
                .graph
                .add_block(Block::new(pos, BlockKind::Cube(CubeKind::ZXZ)));
        }
        let pipe = || Pipe::new(prefix, Direction::ZPLUS);
        let target = graph_state
            .graph
            .try_add_branch_region(
                "b0",
                BranchArm::new(
                    vec![Block::new(target, BlockKind::Measurement(Basis::X))],
                    vec![pipe()],
                ),
                BranchArm::new(
                    vec![Block::new(target, BlockKind::Cube(CubeKind::ZXZ))],
                    vec![pipe()],
                ),
            )
            .expect("matching terminal arms");
        graph_state
            .graph
            .set_actions(vec![
                Action::Measure {
                    target: MeasureTarget::Node(reader),
                    name: "m".into(),
                },
                Action::Branch {
                    target,
                    condition: Expr::Var("m".into()),
                },
            ])
            .expect("test branch validates");
        graph_state.graph.add_block(Block::new(
            IVec3::new(4, 0, 0),
            BlockKind::Selective(SelectiveKind::XZ),
        ));
        let before = graph_state.graph.to_blog_text();
        let mut notifications = Notifications::default();

        let mut tabs = EditorTabs::default();
        let tab = tabs.active_mut();
        tab.graph_state = graph_state;
        apply_randomly_resolve_selectives(tab, &mut notifications);

        assert_eq!(tab.graph_state.graph.to_blog_text(), before);
        assert_eq!(tab.graph_state.revision, 0);
        let toast = notifications.toasts.back().expect("warning toast");
        assert_eq!(toast.level, crate::resources::ToastLevel::Warn);
        assert!(toast.message.contains("graph unchanged"));
    }

    #[test]
    fn apply_element_edit_keeps_tag_only_pipe_edit_off_render_path() {
        let pipe_start = IVec3::ZERO;
        let pipe_end = IVec3::X;
        let mut editor_state = EditorState::default();
        let mut graph_state = GraphState::default();
        graph_state
            .graph
            .add_block(Block::new(pipe_start, BlockKind::Cube(CubeKind::ZXZ)));
        graph_state
            .graph
            .add_block(Block::new(pipe_end, BlockKind::Cube(CubeKind::ZXZ)));
        graph_state
            .graph
            .add_pipe(Pipe::new(pipe_start, Direction::XPLUS));

        apply_element_edit(
            &mut editor_state,
            &mut graph_state,
            &mut Notifications::default(),
            ElementEditIntent {
                target: GraphElement::Pipe(pipe_start, pipe_end),
                block_kind: BlockKind::Cube(CubeKind::ZXZ),
                block_color: None,
                port_role: bloq_graph::PortRole::Auto,
                tag: "metadata".to_string(),
                pipe_hadamard: false,
            },
        );

        let pipe = graph_state
            .graph
            .get_pipe(pipe_start, pipe_end)
            .expect("pipe should still exist after edit");
        assert_eq!(pipe.tag(), Some("metadata"));
        assert_eq!(graph_state.revision, 1);
        assert!(!graph_state.needs_rerender);
    }

    #[test]
    fn apply_element_edit_rerenders_block_kind_changes() {
        let pos = IVec3::ZERO;
        let mut editor_state = EditorState::default();
        let mut graph_state = GraphState::default();
        graph_state
            .graph
            .add_block(Block::new(pos, BlockKind::Cube(CubeKind::ZXZ)));

        apply_element_edit(
            &mut editor_state,
            &mut graph_state,
            &mut Notifications::default(),
            ElementEditIntent {
                target: GraphElement::Block(pos),
                block_kind: BlockKind::Cube(CubeKind::XZZ),
                block_color: None,
                port_role: bloq_graph::PortRole::Auto,
                tag: String::new(),
                pipe_hadamard: false,
            },
        );

        assert_eq!(graph_state.revision, 1);
        assert!(graph_state.needs_rerender);
    }

    #[test]
    fn apply_element_edit_rerenders_visible_port_tag_changes() {
        let pos = IVec3::ZERO;
        let mut editor_state = EditorState {
            show_port_tags: true,
            ..Default::default()
        };
        let mut graph_state = GraphState::default();
        graph_state
            .graph
            .add_block(Block::new(pos, BlockKind::Port));

        apply_element_edit(
            &mut editor_state,
            &mut graph_state,
            &mut Notifications::default(),
            ElementEditIntent {
                target: GraphElement::Block(pos),
                block_kind: BlockKind::Port,
                block_color: Some(DEFAULT_PORT_RGB),
                port_role: bloq_graph::PortRole::Auto,
                tag: "renamed".to_string(),
                pipe_hadamard: false,
            },
        );

        assert!(graph_state.needs_rerender);
    }

    #[test]
    fn apply_element_edit_sets_port_color_and_rerenders() {
        let pos = IVec3::ZERO;
        let mut editor_state = EditorState::default();
        let mut graph_state = GraphState::default();
        graph_state
            .graph
            .add_block(Block::new(pos, BlockKind::Port));

        apply_element_edit(
            &mut editor_state,
            &mut graph_state,
            &mut Notifications::default(),
            ElementEditIntent {
                target: GraphElement::Block(pos),
                block_kind: BlockKind::Port,
                block_color: Some([0xeb, 0x40, 0x34]),
                port_role: bloq_graph::PortRole::Output,
                tag: String::new(),
                pipe_hadamard: false,
            },
        );

        let color = graph_state
            .graph
            .get_block(pos)
            .and_then(Block::port_color)
            .expect("Port has a color");
        assert_eq!([color.r, color.g, color.b], [0xeb, 0x40, 0x34]);
        assert_eq!(
            graph_state.graph.get_block(pos).and_then(Block::port_role),
            Some(bloq_graph::PortRole::Output)
        );
        assert_eq!(graph_state.revision, 1);
        assert!(graph_state.needs_rerender);
    }

    #[test]
    fn invalid_block_tag_does_not_apply_kind_change() {
        let pos = IVec3::ZERO;
        let original_kind = BlockKind::Cube(CubeKind::ZXZ);
        let mut editor_state = EditorState::default();
        let mut graph_state = GraphState::default();
        graph_state.graph.add_block(Block::new(pos, original_kind));

        apply_element_edit(
            &mut editor_state,
            &mut graph_state,
            &mut Notifications::default(),
            ElementEditIntent {
                target: GraphElement::Block(pos),
                block_kind: BlockKind::Cube(CubeKind::XZZ),
                block_color: None,
                port_role: bloq_graph::PortRole::Auto,
                tag: "not a tag".to_string(),
                pipe_hadamard: false,
            },
        );

        assert_eq!(
            graph_state
                .graph
                .get_block(pos)
                .expect("block remains")
                .kind(),
            original_kind
        );
        assert_eq!(graph_state.revision, 0);
        assert_eq!(graph_state.history.len(), 1);
    }

    #[test]
    fn close_element_editor_clears_selection_and_target() {
        let mut editor_state = EditorState::default();
        editor_state.select_element(GraphElement::Block(IVec3::ZERO), false);
        let mut target_state = TargetState {
            open_window: true,
            target: Some(GraphElement::Block(IVec3::ZERO)),
            tag_buffer: "selected".to_string(),
            ..TargetState::default()
        };

        close_element_editor(&mut editor_state, &mut target_state);

        assert_eq!(editor_state.selection_count(), 0);
        assert!(!target_state.open_window);
        assert!(target_state.target.is_none());
        assert!(target_state.tag_buffer.is_empty());
    }

    #[test]
    fn import_preserves_blog_draft_even_when_graph_is_empty() {
        let mut tabs = EditorTabs::default();
        let original = tabs.active().id;
        tabs.active_mut()
            .import_export
            .set_bloq_buffer("unsaved BLOG draft".into());
        let imported = prepare_tab_for_import(&mut tabs, Some("Imported".into())).id;
        assert_ne!(imported, original);
        assert_eq!(tabs.tabs().len(), 2);
        assert_eq!(tabs.tab(imported).unwrap().title, "Imported");
        assert_eq!(
            tabs.tabs()[0].import_export.bloq_buffer,
            "unsaved BLOG draft"
        );
        assert!(tabs.active().import_export.bloq_buffer.is_empty());
    }

    #[test]
    fn close_confirmation_preserves_synced_comments_and_retained_text_history() {
        let mut tabs = EditorTabs::default();
        let tab = tabs.active_mut();
        tab.import_export
            .set_bloq_buffer(bloq_graph::BlockGraph::new().to_blog_text());
        tab.import_export
            .mark_synchronized(tab.graph_state.revision);
        assert!(!tab_has_work(tab));
        tab.import_export
            .set_bloq_buffer("BLOG 1.0\n# research notes".into());
        tab.import_export
            .mark_synchronized(tab.graph_state.revision);
        assert!(tab_has_work(tab));
        tab.import_export
            .set_bloq_buffer(bloq_graph::BlockGraph::new().to_blog_text());
        tab.import_export
            .mark_synchronized(tab.graph_state.revision);
        tab.import_export
            .restore_text_history(vec!["unfinished important draft".into()]);
        assert!(tab_has_work(tab));
    }

    #[test]
    fn close_confirmation_protects_drafts_and_redo_history() {
        let mut tabs = EditorTabs::default();
        let tab = tabs.active_mut();
        tab.import_export.set_bloq_buffer("BLOG 1.0".to_string());

        assert!(tab_has_work(tab));

        tab.import_export.bloq_buffer.clear();
        tab.graph_state
            .graph
            .add_block(Block::new(IVec3::ZERO, BlockKind::Cube(CubeKind::ZXZ)));
        tab.graph_state.commit();
        tab.graph_state.undo();
        assert!(tab_has_work(tab));
    }
}
