//! Block and pipe placement, and element deletion.
use super::*;

/// R turns the growth direction a quarter turn. Shift+R switches the
/// input basis independently, without changing the chosen footprint.
pub(super) fn rotate_gradual_tool(editor: &mut EditorState, flip_basis: bool) {
    let BlockKind::PatchRotation(kind) = editor.block_kind else {
        return;
    };
    let Some(rotation) = kind.gradual_rotation() else {
        return;
    };
    let next = if flip_basis {
        kind.with_basis(kind.basis().flip())
    } else {
        let turn = IVec3::Z.cross(rotation.direction().to_ivec3());
        let dir = bloq_graph::Direction::try_from(turn).expect("cardinal quarter turn");
        PatchRotationKind::gradual(kind.basis(), rotation.with_direction(dir))
            .expect("growth stays spatial")
    };
    editor.select_block_kind(BlockKind::PatchRotation(next));
}

pub(super) fn place_single_block(
    pos: IVec3,
    editor_state: &mut EditorState,
    graph_state: &mut GraphState,
    notifications: &mut Notifications,
) {
    let block = Block::new(pos, editor_state.block_kind);
    match graph_state.graph.try_add_block(block) {
        Ok(_) => {
            graph_state.commit();
            editor_state.sync_after_graph_edit(graph_state);
            notifications.push_info(format!("Added block at {pos}"));
        }
        Err(err) => {
            notifications.push_error(format!("Failed to add block at {pos}: {err}"));
        }
    }
}

pub(super) fn begin_moving_block(
    pos: IVec3,
    editor: &mut EditorState,
    graph: &BlockGraph,
    notifications: &mut Notifications,
) {
    let kind = editor.block_kind;
    let label = crate::resources::placement_block_label(kind);
    if !moving_block_start_has_candidate(editor, graph, pos) {
        if let Some(port) = graph.get_block(pos).filter(|b| b.kind().is_port()) {
            let reason = if port.port_role() == Some(bloq_graph::PortRole::Multiplex) {
                "A multiplex Port must retain its separate output"
            } else if kind.is_planar_rotation() {
                "Choose a spatial Port with room for a 2 × 2 rotation"
            } else if kind.is_patch_rotation() {
                "Choose a Port with a plain pipe from below and a free axial step"
            } else {
                "Choose a Port with a pipe from below and a free walking step"
            };
            notifications.push_warn(reason);
        } else {
            notifications.push_warn(format!("No room for {label} at {pos}"));
        }
        return;
    }
    editor.walking_start = Some(pos);
    editor.clear_preview_hover();
    editor.last_element_click = None;
    editor.plane_height = if kind.is_planar_rotation() {
        pos.z
    } else {
        pos.z + 1
    };
    notifications.push_info(format!(
        "{label} starts at {pos}. Choose a highlighted endpoint."
    ));
}

pub(super) fn place_moving_block_click(
    pos: IVec3,
    editor_state: &mut EditorState,
    graph_state: &mut GraphState,
    notifications: &mut Notifications,
) {
    let Some(start) = editor_state.walking_start else {
        begin_moving_block(pos, editor_state, &graph_state.graph, notifications);
        return;
    };
    if start == pos {
        editor_state.walking_start = None;
        editor_state.clear_preview_hover();
        notifications.push_info("Placement cancelled");
        return;
    }

    // Grid clicks and preview markers must accept exactly the same moves.
    let graph = &mut graph_state.graph;
    let Some(kind) = moving_block_candidate_kind(editor_state, graph, pos) else {
        notifications.push_warn("Choose a highlighted endpoint or press Esc to cancel");
        return;
    };
    let result = if graph.has_block_at(start) {
        graph.set_block_kind(start, kind)
    } else {
        graph.try_add_block(Block::new(start, kind)).map(|_| ())
    };
    match result {
        Ok(()) => {
            graph_state.commit();
            editor_state.walking_start = None;
            editor_state.clear_preview_hover();
            editor_state.sync_after_graph_edit(graph_state);
            let label = crate::resources::placement_block_label(kind);
            notifications.push_info(format!("Added {label} from {start} to {pos}"));
        }
        Err(err) => notifications.push_error(format!("Failed to place block: {err}")),
    }
}

fn promote_port_to_walking_block(
    start: IVec3,
    walking_kind: WalkingKind,
    editor_state: &mut EditorState,
    graph_state: &mut GraphState,
    notifications: &mut Notifications,
) {
    match graph_state
        .graph
        .set_block_kind(start, BlockKind::Walking(walking_kind))
    {
        Ok(()) => {
            graph_state.commit();
            editor_state.finish_pipe_step(&graph_state.graph, None);
            editor_state.sync_after_graph_edit(graph_state);
            notifications.push_info(format!(
                "Promoted port at {start} to walking block ending at {}",
                walking_kind.end_position(start)
            ));
        }
        Err(err) => {
            editor_state.pipe_start = None;
            editor_state.clear_preview_hover();
            notifications.push_error(format!("Failed to promote port to walking block: {err}"));
        }
    }
}

pub(super) fn pipe_endpoint_for_block_click(
    graph: &BlockGraph,
    block_pos: IVec3,
    hovered_grid_pos: Option<IVec3>,
    hadamard: bool,
) -> IVec3 {
    let Some(block) = graph.get_block(block_pos) else {
        return block_pos;
    };
    if let Some(endpoint) =
        patch_rotation_endpoint_for_pipe_click(graph, block_pos, hovered_grid_pos, hadamard)
    {
        return endpoint;
    }
    if let Some(endpoint) =
        tall_cube_endpoint_for_pipe_click(graph, block_pos, hovered_grid_pos, hadamard)
    {
        return endpoint;
    }
    let BlockKind::Walking(kind) = block.kind() else {
        return block_pos;
    };
    let start = block.pos();
    let end = kind.end_position(start);
    preferred_pipe_endpoint(graph, start, end, hovered_grid_pos, hadamard)
}

pub(super) fn place_pipe_or_walking_target(
    start: IVec3,
    target: IVec3,
    force_hadamard: bool,
    allow_walking: bool,
    editor_state: &mut EditorState,
    graph_state: &mut GraphState,
    notifications: &mut Notifications,
) {
    if start.manhattan_distance(target) == 1 {
        if place_pipe(start, target, force_hadamard, graph_state, notifications) {
            editor_state.last_pipe_placement = Some((start, target));
            editor_state.finish_pipe_step(&graph_state.graph, None);
            editor_state.sync_after_graph_edit(graph_state);
        } else {
            editor_state.pipe_start = None;
            editor_state.clear_preview_hover();
        }
    } else if allow_walking
        && let Some(walking_kind) =
            walking_port_promotion_candidate(&graph_state.graph, start, target)
    {
        promote_port_to_walking_block(
            start,
            walking_kind,
            editor_state,
            graph_state,
            notifications,
        );
    } else {
        editor_state.pipe_start = Some(target);
        notifications.push_warn("Pipe endpoints must be adjacent");
    }
}

pub(super) fn place_pipe(
    start: IVec3,
    end: IVec3,
    force_hadamard: bool,
    graph_state: &mut GraphState,
    notifications: &mut Notifications,
) -> bool {
    let hadamard = pipe_placement_hadamard(&graph_state.graph, start, end, force_hadamard);
    match can_place_pipe(
        &graph_state.graph,
        PipePlacementRequest {
            src: start,
            dst: end,
            hadamard,
        },
    ) {
        Ok(plan) => {
            let edit_delta = if plan.endpoint_changes.is_empty() {
                GraphEditDelta::PipeAdded {
                    src: start,
                    dst: end,
                    hadamard,
                }
            } else {
                GraphEditDelta::Unknown
            };
            plan.apply_prevalidated_to(&mut graph_state.graph);
            graph_state.commit_with_delta(true, edit_delta);
            notifications.push_info(format!("Added pipe between {start} and {end}"));
            true
        }
        Err(err) => {
            notifications.push_error(format!("Cannot place pipe: {err}"));
            false
        }
    }
}

pub(super) fn handle_pipe_keyboard_placement(
    keys: &ButtonInput<KeyCode>,
    editor_state: &mut EditorState,
    graph_state: &mut GraphState,
    notifications: &mut Notifications,
) -> bool {
    let repeat = keys.just_pressed(KeyCode::KeyR);
    let offset = [
        (KeyCode::KeyW, IVec3::Y),
        (KeyCode::KeyA, IVec3::NEG_X),
        (KeyCode::KeyS, IVec3::NEG_Y),
        (KeyCode::KeyD, IVec3::X),
        (KeyCode::ArrowUp, IVec3::Z),
        (KeyCode::ArrowDown, IVec3::NEG_Z),
    ]
    .into_iter()
    .find_map(|(key, offset)| keys.just_pressed(key).then_some(offset));
    if !repeat && offset.is_none() {
        return false;
    }

    if !editor_state.is_pipe_tool_active() {
        return false;
    }
    let (start, offset) = if repeat {
        let Some((previous_start, previous_end)) = editor_state.last_pipe_placement else {
            notifications.push_warn("Place a pipe before repeating placement");
            return true;
        };
        (
            editor_state.pipe_start.unwrap_or(previous_end),
            previous_end - previous_start,
        )
    } else {
        let Some(start) = editor_state.pipe_start else {
            notifications.push_warn("Choose a pipe start before keyboard pipe placement");
            return true;
        };
        (start, offset.expect("checked above"))
    };
    let start = graph_state
        .graph
        .get_endpoint_block(start)
        .filter(|block| block.kind().is_patch_rotation() || block.kind().is_walking())
        .and_then(|block| {
            bloq_graph::Direction::try_from(offset)
                .ok()
                .map(|dir| block.endpoint_for_direction(dir))
        })
        .unwrap_or(start);
    let Ok(end) = bloq_graph::checked_add_position(start, offset) else {
        notifications.push_error("Cannot place pipe: coordinate overflow");
        return true;
    };
    // Existing edges are navigation, not failed insertion. This also avoids
    // changing a Hadamard edge when retracing it with a different tool setting.
    if graph_state.graph.has_pipe_between(start, end) {
        notifications.push_info(format!("Pipe cursor moved to {end}"));
    } else if place_pipe(
        start,
        end,
        editor_state.pipe_hadamard || is_hadamard_pipe_modifier_pressed(keys),
        graph_state,
        notifications,
    ) {
        editor_state.sync_after_graph_edit(graph_state);
    } else {
        return true;
    }
    editor_state.last_pipe_placement = Some((start, end));
    editor_state.finish_pipe_step(&graph_state.graph, Some(end));
    true
}

pub(super) fn delete_selected_elements(
    editor_state: &mut EditorState,
    graph_state: &mut GraphState,
    notifications: &mut Notifications,
) {
    if !matches!(editor_state.mode, EditorMode::View | EditorMode::Edit) {
        notifications.push_warn("View or Edit mode is required to delete elements");
        return;
    }

    let selected = editor_state
        .selected_elements()
        .map(GraphElement::canonical)
        .collect::<Vec<_>>();
    if selected.is_empty() {
        notifications.push_warn("Select an element before deleting");
        return;
    }

    if delete_elements(&selected, editor_state, graph_state, notifications) > 0 {
        editor_state.clear_selection();
    }
}

pub(super) fn delete_elements(
    elements: &[GraphElement],
    editor_state: &mut EditorState,
    graph_state: &mut GraphState,
    notifications: &mut Notifications,
) -> usize {
    if graph_state.is_composed() {
        notifications.push_warn("Edit a definition in Modules, or open a flat copy");
        return 0;
    }
    let selected = elements
        .iter()
        .copied()
        .map(GraphElement::canonical)
        .collect::<HashSet<_>>();
    if graph_state.selection_touches_pending_branch_cut(&selected) {
        notifications.push_warn("Finish or cancel the captured branch arm before deleting its input boundary. Nothing changed.");
        return 0;
    }
    let mut removed = 0usize;
    let mut removed_delta = None;
    // Endpoints that lost a pipe, so the sweep below can retire the ports that
    // pipe placement had auto-created for them.
    let mut orphan_candidates = Vec::new();
    for element in elements.iter().copied() {
        if let GraphElement::Pipe(u, v) = element
            && let Some(pipe) = graph_state.graph.remove_pipe(u, v)
        {
            let (src, dst) = pipe.endpoints();
            orphan_candidates.extend([src, dst]);
            if removed == 0 {
                removed_delta = Some(GraphEditDelta::PipeRemoved {
                    src,
                    dst,
                    hadamard: pipe.is_hadamard(),
                });
            } else {
                removed_delta = None;
            }
            removed += 1;
        }
    }
    for element in elements.iter().copied() {
        if let GraphElement::Block(pos) = element {
            // Removing the block drops its pipes too, so its neighbours join the
            // orphan sweep; collect them while the pipes still exist.
            // Tall and moving blocks can own pipes away from their anchor.
            let neighbors = graph_state
                .graph
                .get_block(pos)
                .map(|block| {
                    block
                        .connectable_offsets()
                        .into_iter()
                        .flat_map(|offset| graph_state.graph.neighbor_positions(pos + offset))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            if graph_state.graph.remove_block(pos).is_some() {
                orphan_candidates.extend(neighbors);
                removed_delta = None;
                removed += 1;
            }
        }
    }

    if removed == 0 {
        editor_state.sync_after_graph_edit(graph_state);
        notifications.push_warn("Element was already gone");
        return 0;
    }

    if remove_isolated_ports(&mut graph_state.graph, &orphan_candidates) {
        // The delta only describes a pipe edit; dropping blocks invalidates it.
        removed_delta = None;
    }

    if let Some(delta) = removed_delta {
        graph_state.commit_with_delta(true, delta);
    } else {
        graph_state.commit();
    }
    editor_state.hovered_element = None;
    editor_state.sync_after_graph_edit(graph_state);
    notifications.push_info(format!("Removed {removed} element(s)"));
    removed
}

/// Retires the ports at `candidates` that the deletion just left with no pipes,
/// returning whether anything was removed.
///
/// Pipe placement silently creates a `Port` at an empty endpoint, so deleting
/// the pipe again has to undo that: a leftover port is a near-transparent gray
/// cube (`RGBA::PORT_GRAY` is 35% opaque) that reads as empty space but still
/// occupies the cell, so the next block placed there fails as "occupied".
///
/// This cannot distinguish an auto-created port from one the user placed by
/// hand and later piped; both are dropped once their last pipe goes.
fn remove_isolated_ports(graph: &mut BlockGraph, candidates: &[IVec3]) -> bool {
    let orphans = candidates
        .iter()
        .filter_map(|pos| graph.get_endpoint_block(*pos))
        .filter(|block| block.kind().is_port())
        .map(Block::pos)
        .filter(|pos| graph.degree(*pos) == 0)
        .collect::<HashSet<_>>();
    let mut removed_any = false;
    for pos in orphans {
        removed_any |= graph.remove_block(pos).is_some();
    }
    removed_any
}

#[cfg(test)]
mod tests {
    use super::*;
    use bloq_graph::{CubeKind, Direction, Pipe};

    fn line() -> GraphState {
        let mut state = GraphState::default();
        for pos in [IVec3::ZERO, IVec3::X, 2 * IVec3::X] {
            state
                .graph
                .add_block(Block::new(pos, BlockKind::Cube(CubeKind::ZXZ)));
        }
        state
            .graph
            .add_pipe(Pipe::new(IVec3::ZERO, Direction::XPLUS).with_hadamard());
        state.graph.add_pipe(Pipe::new(IVec3::X, Direction::XPLUS));
        state.commit();
        state
    }

    #[test]
    fn endpoint_deletion_cascades_to_pipes_and_undo_restores_metadata() {
        let mut graph = line();
        graph.graph.set_block_tag(IVec3::ZERO, "output").unwrap();
        graph.commit();
        let before = graph.graph.to_blog_text();
        assert_eq!(
            delete_elements(
                &[GraphElement::Block(IVec3::ZERO)],
                &mut EditorState::default(),
                &mut graph,
                &mut Notifications::default()
            ),
            1
        );
        assert!(!graph.graph.has_block_at(IVec3::ZERO));
        assert!(!graph.graph.has_pipe_between(IVec3::ZERO, IVec3::X));
        assert!(graph.graph.has_pipe_between(IVec3::X, 2 * IVec3::X));
        graph.undo();
        assert_eq!(graph.graph.to_blog_text(), before);
    }

    #[test]
    fn junction_deletion_cascades_to_all_incident_pipes() {
        let mut graph = line();
        let before = graph.graph.to_blog_text();
        assert_eq!(
            delete_elements(
                &[GraphElement::Block(IVec3::X)],
                &mut EditorState::default(),
                &mut graph,
                &mut Notifications::default()
            ),
            1
        );
        assert!(!graph.graph.has_block_at(IVec3::X));
        assert_eq!(graph.graph.pipe_count(), 0);
        assert!(graph.graph.has_block_at(IVec3::ZERO));
        assert!(graph.graph.has_block_at(2 * IVec3::X));
        graph.undo();
        assert_eq!(graph.graph.to_blog_text(), before);
    }

    #[test]
    fn explicit_block_and_incident_pipe_selection_removes_only_selection() {
        let mut graph = line();
        assert_eq!(
            delete_elements(
                &[
                    GraphElement::Block(IVec3::ZERO),
                    GraphElement::Pipe(IVec3::ZERO, IVec3::X)
                ],
                &mut EditorState::default(),
                &mut graph,
                &mut Notifications::default()
            ),
            2
        );
        assert!(!graph.graph.has_block_at(IVec3::ZERO));
        assert!(graph.graph.has_block_at(IVec3::X));
        assert!(graph.graph.has_pipe_between(IVec3::X, 2 * IVec3::X));
    }

    #[test]
    fn keyboard_retraces_existing_hadamard_edge_without_graph_edit() {
        let mut graph = line();
        let before = graph.graph.to_blog_text();
        let revision = graph.revision;
        let mut editor = EditorState {
            mode: EditorMode::Edit,
            placement_tool: PlacementTool::Pipe,
            pipe_start: Some(IVec3::X),
            ..EditorState::default()
        };
        let other = GraphElement::Block(2 * IVec3::X);
        editor.replace_selection([GraphElement::Block(IVec3::X), other]);
        let mut keys = ButtonInput::default();
        keys.press(KeyCode::KeyA);
        assert!(handle_pipe_keyboard_placement(
            &keys,
            &mut editor,
            &mut graph,
            &mut Notifications::default()
        ));
        assert_eq!(editor.pipe_start, Some(IVec3::ZERO));
        assert_eq!(editor.selected_element_set(), &HashSet::from([other]));
        assert_eq!(graph.graph.to_blog_text(), before);
        assert_eq!(graph.revision, revision);
    }

    #[test]
    fn repeat_follows_current_cursor_not_previous_placement_endpoint() {
        let mut graph = line();
        let mut editor = EditorState {
            mode: EditorMode::Edit,
            placement_tool: PlacementTool::Pipe,
            pipe_start: Some(IVec3::ZERO),
            last_pipe_placement: Some((IVec3::X, 2 * IVec3::X)),
            ..EditorState::default()
        };
        let revision = graph.revision;
        let mut keys = ButtonInput::default();
        keys.press(KeyCode::KeyR);
        handle_pipe_keyboard_placement(
            &keys,
            &mut editor,
            &mut graph,
            &mut Notifications::default(),
        );
        assert_eq!(editor.pipe_start, Some(IVec3::X));
        assert_eq!(graph.revision, revision);
    }

    #[test]
    fn tall_block_deletion_removes_top_pipe_and_retires_orphan_port() {
        let mut graph = GraphState::default();
        graph.graph.add_block(
            Block::new(IVec3::ZERO, BlockKind::Cube(CubeKind::XZZ))
                .with_height("2d".parse().unwrap())
                .unwrap(),
        );
        graph
            .graph
            .add_block(Block::new(2 * IVec3::Z, BlockKind::Port));
        graph.graph.add_pipe(Pipe::new(IVec3::Z, Direction::ZPLUS));
        graph.commit();
        let before = graph.graph.to_blog_text();
        assert_eq!(
            delete_elements(
                &[GraphElement::Block(IVec3::ZERO)],
                &mut EditorState::default(),
                &mut graph,
                &mut Notifications::default()
            ),
            1
        );
        assert!(graph.graph.is_empty());
        graph.undo();
        assert_eq!(graph.graph.to_blog_text(), before);
    }

    #[test]
    fn selected_endpoint_can_be_removed_in_edit_mode() {
        let mut graph = line();
        let mut editor = EditorState {
            mode: EditorMode::Edit,
            ..EditorState::default()
        };
        editor.select_elements(vec![GraphElement::Block(IVec3::ZERO)], false);
        delete_selected_elements(&mut editor, &mut graph, &mut Notifications::default());
        assert!(!graph.graph.has_block_at(IVec3::ZERO));
        assert!(!graph.graph.has_pipe_between(IVec3::ZERO, IVec3::X));
        assert_eq!(editor.selection_count(), 0);
    }

    #[test]
    fn keyboard_backtracking_can_branch_from_an_earlier_node() {
        let mut graph = line();
        let mut editor = EditorState {
            mode: EditorMode::Edit,
            placement_tool: PlacementTool::Pipe,
            pipe_start: Some(IVec3::X),
            ..EditorState::default()
        };
        let mut keys = ButtonInput::default();
        keys.press(KeyCode::KeyA);
        handle_pipe_keyboard_placement(
            &keys,
            &mut editor,
            &mut graph,
            &mut Notifications::default(),
        );
        keys.release_all();
        keys.clear();
        keys.press(KeyCode::ArrowUp);
        handle_pipe_keyboard_placement(
            &keys,
            &mut editor,
            &mut graph,
            &mut Notifications::default(),
        );
        assert_eq!(editor.pipe_start, Some(IVec3::Z));
        assert!(graph.graph.has_pipe_between(IVec3::ZERO, IVec3::Z));
        assert!(graph.graph.has_pipe_between(IVec3::ZERO, IVec3::X));
    }

    #[test]
    fn captured_branch_input_boundary_cannot_be_deleted() {
        let mut graph = GraphState::default();
        graph
            .graph
            .add_block(Block::new(IVec3::ZERO, BlockKind::Cube(CubeKind::ZXZ)));
        graph.pending_branch_arm = Some(crate::resources::PendingBranchArm {
            name: "b0".into(),
            arm: bloq_graph::BranchArm::new(
                vec![Block::new(IVec3::Z, BlockKind::Cube(CubeKind::ZXZ))],
                vec![Pipe::new(IVec3::ZERO, Direction::ZPLUS)],
            ),
            captured_true: false,
        });
        graph.commit();
        let before = graph.graph.to_blog_text();
        let revision = graph.revision;
        assert_eq!(
            delete_elements(
                &[GraphElement::Block(IVec3::ZERO)],
                &mut EditorState::default(),
                &mut graph,
                &mut Notifications::default()
            ),
            0
        );
        assert_eq!(graph.graph.to_blog_text(), before);
        assert_eq!(graph.revision, revision);
        assert!(graph.pending_branch_arm.is_some());
    }
}
