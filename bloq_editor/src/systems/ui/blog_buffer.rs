//! Cross-highlighting between the `.blog` text buffer and the 3D scene: parses
//! the buffer once and maps each source line to the graph elements it names, so
//! the cursor can highlight matching blocks, pipes, and module instances.

use std::collections::HashSet;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use super::intents::{UiIntent, UiIntentBuffer};
use super::{activated, tiled_window_rect};
use crate::components::GraphElement;
use crate::resources::{EditorState, GraphState};
use crate::theme::ThemePalette;
use bevy_egui::egui;
use bloq_editor_worker::blog::{
    BlogLanguageState, CompletionSession, apply_completion, format_blog, insert_indented_newline,
};
use bloq_graph::ast::Span;

const TEXT_HISTORY_ENTRIES: usize = 20;
const TEXT_HISTORY_BYTES: usize = 8 * 1024 * 1024;
const TEXT_HISTORY_HELP: &str = "Keeps up to 20 recent versions within 8 MiB per tab. Save or download a draft to keep it permanently.";

/// Per-tab BLOG text and export file name.
#[derive(Clone)]
pub(crate) struct ImportExportState {
    pub(crate) bloq_buffer: String,
    pub(crate) bloq_revision: u64,
    pub(crate) export_path: String,
    pub(crate) module_ui: super::module_panel::ModuleUiState,
    pub(crate) definition_edit: Option<bloq_editor_worker::DefinitionEdit>,
    language: BlogLanguageState,
    synced_text: Option<String>,
    text_history: Vec<String>,
    text_history_revision: u64,
    synced_graph_revision: Option<u64>,
    attempted_text_revision: Option<u64>,
    last_text_edit: web_time::Instant,
    requested_apply_revision: Option<(u64, u64)>,
    pub(crate) sync_error: Option<String>,
    pub(crate) sync_conflict: bool,
    confirm_replace_text: bool,
}

impl Default for ImportExportState {
    fn default() -> Self {
        Self {
            bloq_buffer: String::new(),
            bloq_revision: next_blog_revision(),
            export_path: "bloq_graph.blog".to_string(),
            module_ui: super::module_panel::ModuleUiState::default(),
            definition_edit: None,
            language: BlogLanguageState::default(),
            synced_text: None,
            text_history: Vec::new(),
            text_history_revision: next_blog_revision(),
            synced_graph_revision: None,
            attempted_text_revision: None,
            last_text_edit: web_time::Instant::now(),
            requested_apply_revision: None,
            sync_error: None,
            sync_conflict: false,
            confirm_replace_text: false,
        }
    }
}

impl ImportExportState {
    pub(crate) fn text_history_revision(&self) -> u64 {
        self.text_history_revision
    }

    pub(crate) fn text_history(&self) -> &[String] {
        &self.text_history
    }

    pub(crate) fn restore_text_history(&mut self, history: Vec<String>) {
        self.text_history = history;
        Self::trim_text_history(&mut self.text_history);
        self.text_history_revision = next_blog_revision();
    }

    fn trim_text_history(history: &mut Vec<String>) {
        let mut bytes = 0;
        let keep = history
            .iter()
            .rev()
            .take(TEXT_HISTORY_ENTRIES)
            .take_while(|text| {
                bytes += text.len();
                bytes <= TEXT_HISTORY_BYTES
            })
            .count();
        history.drain(..history.len() - keep);
    }

    pub(crate) fn set_bloq_buffer(&mut self, buffer: String) {
        self.bloq_buffer = buffer;
        self.touch_bloq_buffer();
    }

    /// Only a baseline attached to this exact graph revision is safe for
    /// background semantic no-op comparison. Conflicts intentionally opt out.
    pub(crate) fn comparison_source(&self, revision: u64) -> Option<&str> {
        (self.synced_graph_revision == Some(revision) && !self.sync_conflict)
            .then_some(self.synced_text.as_deref())
            .flatten()
    }

    pub(crate) fn blocks_graph_editing(&self) -> bool {
        self.sync_conflict || self.synced_text.as_deref().unwrap_or_default() != self.bloq_buffer
    }

    /// An intentionally cleared draft needs an explicit conflict bit. Otherwise
    /// its empty text is indistinguishable from a pane that never initialized.
    pub(crate) fn conflict_for_save(&self) -> bool {
        self.sync_conflict || (self.bloq_buffer.is_empty() && self.blocks_graph_editing())
    }

    /// Refresh clean text after graph edits; never overwrite a pending text edit.
    pub(crate) fn refresh_from_graph(&mut self, graph: &GraphState) {
        if self.synced_graph_revision == Some(graph.revision) {
            return;
        }
        // Unassociated nonempty text may be a restored unresolved conflict.
        if self.synced_text.is_none() && !self.bloq_buffer.is_empty() {
            self.restore_graph_sync(graph);
            return;
        }
        if self.blocks_graph_editing() {
            self.sync_conflict = true;
            return;
        }
        if let Ok(program) = graph.resolved_graph() {
            self.replace_text_preserving_history(program.to_blog_text());
            self.mark_synchronized(graph.revision);
        }
    }

    /// A hidden pane may lag behind the graph. Save the same clean text as
    /// opening the pane would produce, without scheduling language analysis
    /// or changing the live buffer while capturing a session.
    pub(crate) fn refreshed_blog_for_save(&self, graph: &GraphState) -> Option<String> {
        if self.synced_graph_revision == Some(graph.revision) || self.blocks_graph_editing() {
            return None;
        }
        match graph.resolved_graph() {
            Ok(program) => Some(program.to_blog_text()),
            // An unfinished edit has no BLOG baseline. Keep the old clean text
            // in history so recovery won't mistake it for a conflicting draft.
            Err(_) => (!self.bloq_buffer.is_empty()).then(String::new),
        }
    }

    pub(crate) fn history_for_save(&self, saved_blog: &str) -> std::sync::Arc<[String]> {
        if saved_blog == self.bloq_buffer || !self.keep_replaced_text() {
            return self.text_history.as_slice().into();
        }
        let mut history = self.text_history.clone();
        history.push(self.bloq_buffer.clone());
        Self::trim_text_history(&mut history);
        history.into()
    }

    fn keep_replaced_text(&self) -> bool {
        !self.bloq_buffer.is_empty() && self.text_history.last() != Some(&self.bloq_buffer)
    }

    /// Restored text and graph are independent saved values. Never decide which
    /// one wins unless they represent the same graph; retain original comments.
    pub(crate) fn restore_graph_sync(&mut self, graph: &GraphState) {
        let (text, conflict) = bloq_editor_worker::session::recovery_sync(
            graph.resolved_graph().ok().as_ref(),
            &self.bloq_buffer,
        );
        self.restore_recovery_sync(graph.revision, text, conflict);
        if !conflict {
            self.sync_error = None;
        }
    }

    /// Transfer the worker's recovery decision without reparsing the saved draft.
    #[cfg(test)]
    pub(crate) fn recovery_sync(&self) -> (Option<String>, bool) {
        (self.synced_text.clone(), self.sync_conflict)
    }

    pub(crate) fn restore_recovery_sync(
        &mut self,
        graph_revision: u64,
        synced_text: Option<String>,
        conflict: bool,
    ) {
        self.synced_text = synced_text;
        self.synced_graph_revision = Some(graph_revision);
        self.sync_conflict = conflict;
    }

    /// Graph refresh and history recovery both retain the text they replace.
    pub(crate) fn replace_text_preserving_history(&mut self, next: String) {
        if self.bloq_buffer == next {
            return;
        }
        if self.keep_replaced_text() {
            self.text_history.push(self.bloq_buffer.clone());
            Self::trim_text_history(&mut self.text_history);
            self.text_history_revision = next_blog_revision();
        }
        self.set_bloq_buffer(next);
    }

    pub(crate) fn mark_synchronized(&mut self, revision: u64) {
        self.synced_text = Some(self.bloq_buffer.clone());
        self.synced_graph_revision = Some(revision);
        self.sync_error = None;
        self.sync_conflict = false;
    }

    pub(crate) fn request_text_apply(&mut self, graph_revision: u64) {
        self.requested_apply_revision = Some((self.bloq_revision, graph_revision));
    }

    /// Do not parse while typing. The graph stays unchanged until a current
    /// background result arrives; language analysis follows the same debounce.
    pub(crate) fn take_analysis_request(&mut self, graph: &GraphState) -> Option<bool> {
        // A queued "Use text" may replace a captured arm only for the exact
        // draft and graph the user chose, even if another job delayed it.
        let revision = graph.revision;
        let force = self.requested_apply_revision == Some((self.bloq_revision, revision));
        if !force
            && (graph.pending_branch_arm.is_some()
                || self.last_text_edit.elapsed() < std::time::Duration::from_millis(250)
                || self.attempted_text_revision == Some(self.bloq_revision))
        {
            return None;
        }
        if self.synced_graph_revision != Some(revision) && self.blocks_graph_editing() {
            self.sync_conflict = true;
        }
        self.attempted_text_revision = Some(self.bloq_revision);
        self.requested_apply_revision = None;
        Some(self.blocks_graph_editing() && (force || !self.sync_conflict))
    }

    pub(crate) fn install_language(&mut self, language: BlogLanguageState) {
        self.language = language;
    }

    pub(crate) fn elements_at_cursor(&self, cursor: usize) -> Option<&HashSet<GraphElement>> {
        self.language.elements_at_cursor(cursor)
    }

    fn touch_bloq_buffer(&mut self) {
        self.confirm_replace_text = false;
        self.sync_error = None;
        self.last_text_edit = web_time::Instant::now();
        self.requested_apply_revision = None;
        self.language.invalidate();
        self.bloq_revision = next_blog_revision();
    }
}

fn next_blog_revision() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

fn set_text_cursor(ctx: &egui::Context, id: egui::Id, character: usize) {
    let Some(mut state) = egui::TextEdit::load_state(ctx, id) else {
        return;
    };
    let cursor = egui::text::CCursor::new(character);
    state
        .cursor
        .set_char_range(Some(egui::text::CCursorRange::one(cursor)));
    egui::TextEdit::store_state(ctx, id, state);
}

/// Draws the editable BLOG buffer in the lower-left floating-window tile.
pub(crate) fn draw_blog_buffer(
    ctx: &egui::Context,
    viewport: egui::Rect,
    tab_id: crate::resources::EditorTabId,
    editor_state: &mut EditorState,
    state: &mut ImportExportState,
    intents: &mut UiIntentBuffer,
    palette: &ThemePalette,
) {
    if !editor_state.show_blog_buffer {
        editor_state.blog_hovered_elements.clear();
        return;
    }

    let default_rect = tiled_window_rect(viewport, egui::Align2::LEFT_BOTTOM);
    let mut open = true;
    egui::Window::new("BLOG")
        .open(&mut open)
        .default_rect(default_rect)
        .min_width(300.0_f32.min(default_rect.width()))
        .min_height(200.0_f32.min(default_rect.height()))
        .resizable(true)
        .show(ctx, |ui| {
            draw_contents(ui, tab_id, editor_state, state, intents, palette)
        });
    editor_state.show_blog_buffer = open;
    if !open {
        editor_state.blog_hovered_elements.clear();
    }
}

fn draw_contents(
    ui: &mut egui::Ui,
    tab_id: crate::resources::EditorTabId,
    editor_state: &mut EditorState,
    state: &mut ImportExportState,
    intents: &mut UiIntentBuffer,
    palette: &ThemePalette,
) {
    if state.sync_conflict {
        ui.label("Text and graph differ. Keep graph or use text.");
    } else if state.sync_error.is_some() {
        ui.small("Fix text to resume graph editing.");
    }
    if state.language.diagnostic.is_none()
        && let Some(error) = &state.sync_error
    {
        ui.small(error);
    }
    if state.confirm_replace_text {
        ui.horizontal_wrapped(|ui| {
            ui.label("Discard text changes?");
            if ui.button("Replace text").clicked() {
                intents.push(UiIntent::StoreGraphToBuffer);
                state.confirm_replace_text = false;
            }
            if ui.button("Keep draft").clicked() {
                state.confirm_replace_text = false;
            }
        });
    }
    let analysis_changed = state.language.cursor_char.is_none();
    let editor_id = ui.make_persistent_id(("blog_buffer_editor", tab_id));
    #[derive(Clone, Copy)]
    enum EditorKey {
        /// Open or cycle the completion list; the step is the cycle direction.
        Complete(isize),
        Accept,
        Dismiss,
        Newline,
    }
    let completion_open = state.language.completion.is_some();
    let focused = ui
        .ctx()
        .memory(|memory| memory.has_focus(editor_id) || memory.had_focus_last_frame(editor_id));
    // Only the focused editor claims keys, so the state load stays off the
    // unfocused per-frame path.
    let selection = focused
        .then(|| egui::TextEdit::load_state(ui.ctx(), editor_id))
        .flatten()
        .and_then(|state| state.cursor.char_range());
    let editor_key = focused
        .then(|| {
            ui.ctx().input_mut(|input| {
                if input.consume_key(egui::Modifiers::SHIFT, egui::Key::Tab) {
                    Some(EditorKey::Complete(-1))
                } else if input.consume_key(egui::Modifiers::NONE, egui::Key::Tab) {
                    Some(EditorKey::Complete(1))
                } else if completion_open
                    && input.consume_key(egui::Modifiers::NONE, egui::Key::Escape)
                {
                    Some(EditorKey::Dismiss)
                } else if (completion_open || selection.is_some())
                    && input.consume_key(egui::Modifiers::NONE, egui::Key::Enter)
                {
                    // An open list takes Enter; otherwise it splits the line.
                    Some(if completion_open {
                        EditorKey::Accept
                    } else {
                        EditorKey::Newline
                    })
                } else {
                    None
                }
            })
        })
        .flatten();
    // Each arm may rewrite the buffer; the revision-guarded refresh below
    // covers all of them.
    match editor_key {
        Some(EditorKey::Accept) => {
            if let Some(completion) = state.language.completion.take()
                && let Some(cursor) = apply_completion(&mut state.bloq_buffer, &completion)
            {
                state.touch_bloq_buffer();
                set_text_cursor(ui.ctx(), editor_id, cursor);
            }
        }
        Some(EditorKey::Dismiss) => state.language.completion = None,
        Some(EditorKey::Newline) => {
            let selected = selection
                .expect("Newline is only claimed with a cursor")
                .as_sorted_char_range();
            let selected = selected.start.into()..selected.end.into();
            if let Some(cursor) = insert_indented_newline(&mut state.bloq_buffer, selected) {
                state.touch_bloq_buffer();
                set_text_cursor(ui.ctx(), editor_id, cursor);
            }
        }
        Some(EditorKey::Complete(_)) | None => {}
    }

    let diagnostic_range = state
        .language
        .diagnostic
        .as_ref()
        .and_then(|diagnostic| diagnostic.span)
        .and_then(|span| visible_span(&state.bloq_buffer, span));
    let mut layouter = |ui: &egui::Ui, buffer: &dyn egui::TextBuffer, _wrap_width: f32| {
        let mut job = super::blog_highlight::highlight(
            buffer.as_str(),
            egui::TextStyle::Monospace.resolve(ui.style()),
            palette,
        );
        if let Some(range) = &diagnostic_range {
            underline_range(&mut job, range, palette.accent_error);
        }
        // Scroll long lines instead of relaying out the whole buffer on every resize.
        job.wrap.max_width = f32::INFINITY;
        ui.fonts_mut(|fonts| fonts.layout_job(job))
    };
    let row_height = ui.text_style_height(&egui::TextStyle::Monospace);
    let editor_height =
        (ui.available_height() - 2.0 * ui.spacing().interact_size.y - 12.0).max(80.0);
    let rows = (editor_height / row_height).floor().max(4.0) as usize;
    // A shift-held click must place the caret, never extend the selection.
    // `Ctrl+Shift+Z` is the usual way shift is still down on the next click,
    // but scoping this to a post-redo latch was tried three times and each
    // narrower version left the artifact reachable, so the buffer ignores
    // shift for clicks outright.
    let suppress_shift_click =
        ui.input(|input| input.pointer.primary_pressed() && input.modifiers.shift);
    if suppress_shift_click {
        ui.input_mut(|input| input.modifiers.shift = false);
    }
    let output = egui::ScrollArea::both()
        .max_height(editor_height)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            egui::TextEdit::multiline(&mut state.bloq_buffer)
                .hint_text("BLOG text...")
                .desired_width(f32::INFINITY)
                .desired_rows(rows)
                .code_editor()
                .id(editor_id)
                .layouter(&mut layouter)
                .show(ui)
        })
        .inner;
    if suppress_shift_click {
        ui.input_mut(|input| input.modifiers.shift = true);
    }
    // Out-of-band cursor writes can leave egui holding a selection drag that
    // no pointer owns any more.
    if editor_key.is_some() || output.response.changed() {
        ui.ctx().stop_dragging();
    }
    if editor_key.is_some() {
        output.response.request_focus();
    }
    if output.response.changed() {
        state.touch_bloq_buffer();
    }

    let cursor_char = (output.response.has_focus() || editor_key.is_some())
        .then(|| primary_cursor(&output).map(|cursor| cursor.index.into()))
        .flatten();
    let cursor_changed = state.language.update_cursor(cursor_char);
    if analysis_changed || cursor_changed {
        editor_state.blog_hovered_elements = cursor_char
            .and_then(|cursor| state.elements_at_cursor(cursor))
            .cloned()
            .unwrap_or_default();
    }
    // Must follow `update_cursor`, which clears any session the caret left.
    if let Some(EditorKey::Complete(step)) = editor_key {
        state.language.trigger_completion(&state.bloq_buffer, step);
    }
    if let Some(completion) = &state.language.completion {
        show_completion(&output, completion, palette);
    }

    ui.horizontal_wrapped(|ui| {
        if state.sync_conflict && ui.button("Use text").clicked() {
            intents.push(UiIntent::LoadBlogFromBuffer);
        }
        if state.blocks_graph_editing() && ui.button("Keep graph").clicked() {
            state.confirm_replace_text = true;
        }
        if activated(&ui.button("Format"))
            && let Some(formatted) = format_blog(&state.bloq_buffer)
            && formatted != state.bloq_buffer
        {
            state.set_bloq_buffer(formatted);
        }
        if !state.text_history.is_empty() {
            let mut restore = None;
            ui.menu_button("Text history", |ui| {
                restore = draw_text_history(ui, &state.text_history);
            })
            .response
            .on_hover_text(TEXT_HISTORY_HELP);
            if let Some(index) = restore {
                state.replace_text_preserving_history(state.text_history[index].clone());
            }
        }
        draw_save_draft(ui, state, intents);
        if activated(&ui.button("Copy")) {
            intents.push(UiIntent::CopyToClipboard(state.bloq_buffer.clone()));
        }
    });
    if let Some(diagnostic) = &state.language.diagnostic {
        let summary = diagnostic.message.lines().next().unwrap_or("Invalid BLOG");
        ui.label(
            egui::RichText::new(summary)
                .small()
                .color(palette.accent_error),
        )
        .on_hover_text(&diagnostic.message);
    } else if state.sync_error.is_none()
        && !state.sync_conflict
        && state.language.revision == Some(state.bloq_revision)
    {
        ui.label(
            egui::RichText::new("BLOG valid")
                .small()
                .color(palette.success),
        );
    }
}

fn draw_text_history(ui: &mut egui::Ui, history: &[String]) -> Option<usize> {
    let mut selected = None;
    let row_height = ui.spacing().interact_size.y;
    egui::ScrollArea::vertical()
        .id_salt("blog_text_history")
        .max_height(240.0)
        .show_rows(ui, row_height, history.len(), |ui, rows| {
            for row in rows {
                let index = history.len() - 1 - row;
                let response = ui.add_sized(
                    [ui.available_width(), row_height],
                    egui::Button::new(format!("Revision {}", index + 1)),
                );
                if response
                    .on_hover_text(history_preview(&history[index]))
                    .clicked()
                {
                    selected = Some(index);
                    ui.close();
                }
            }
        });
    selected
}

fn draw_save_draft(
    ui: &mut egui::Ui,
    state: &ImportExportState,
    intents: &mut UiIntentBuffer,
) -> egui::Response {
    let response = ui.button(if cfg!(target_arch = "wasm32") { "Download draft" } else { "Save draft" })
        .on_hover_text("Save the exact text, including comments and unfinished or invalid BLOG. Does not change the graph.");
    if activated(&response) {
        intents.push(UiIntent::SaveBlogDraft(state.bloq_buffer.clone()));
    }
    response
}

fn history_preview(source: &str) -> String {
    // Bound the work before splitting lines: one line can be megabytes long.
    let preview: String = source.chars().take(400).collect();
    let preview = preview.lines().take(6).collect::<Vec<_>>().join("\n");
    format!("{preview}\n({} bytes)", source.len())
}

fn visible_span(text: &str, span: Span) -> Option<Range<usize>> {
    let mut start = (span.start as usize).min(text.len());
    let mut end = (span.end as usize).min(text.len());
    if start == end {
        if end < text.len() {
            end += text[end..].chars().next()?.len_utf8();
        } else {
            start -= text[..start].chars().next_back()?.len_utf8();
        }
    }
    (start < end).then_some(start..end)
}

fn underline_range(job: &mut egui::text::LayoutJob, range: &Range<usize>, color: egui::Color32) {
    // TextEdit may relayout edited text before its changed response clears the
    // old diagnostic. Never split a newly inserted Unicode character.
    let range = job
        .text
        .floor_char_boundary(range.start.min(job.text.len()))
        ..job.text.ceil_char_boundary(range.end.min(job.text.len()));
    if range.is_empty() {
        return;
    }
    // `LayoutJob` sections are sorted, gap-free and non-overlapping, so the
    // ones the span touches form a single run. The layouter reruns every
    // frame, so only that run is rebuilt rather than the whole vector.
    let first = job
        .sections
        .partition_point(|section| section.byte_range.end.0 <= range.start);
    let last = job
        .sections
        .partition_point(|section| section.byte_range.start.0 < range.end);
    let mut patched = Vec::with_capacity(last - first + 2);
    for section in &job.sections[first..last] {
        let start = section.byte_range.start.0;
        let end = section.byte_range.end.0;
        if start < range.start {
            let mut before = section.clone();
            before.byte_range.end = egui::text::ByteIndex(range.start);
            patched.push(before);
        }
        let mut error = section.clone();
        error.byte_range = egui::text::ByteIndex(start.max(range.start))
            ..egui::text::ByteIndex(end.min(range.end));
        error.format.underline = egui::Stroke::new(1.5, color);
        patched.push(error);
        if range.end < end {
            let mut after = section.clone();
            after.byte_range.start = egui::text::ByteIndex(range.end);
            patched.push(after);
        }
    }
    job.sections.splice(first..last, patched);
}

/// egui reports the caret in `cursor_range` on the frame it moves and in the
/// stored state afterwards, so both need consulting.
fn primary_cursor(output: &egui::text_edit::TextEditOutput) -> Option<egui::text::CCursor> {
    output
        .cursor_range
        .or_else(|| output.state.cursor.char_range())
        .map(|range| range.primary)
}

fn show_completion(
    output: &egui::text_edit::TextEditOutput,
    completion: &CompletionSession,
    palette: &ThemePalette,
) {
    let Some(cursor) = primary_cursor(output) else {
        return;
    };
    let caret = output
        .galley
        .pos_from_cursor(cursor)
        .translate(output.galley_pos.to_vec2());
    let first = completion.selected.saturating_sub(4);
    egui::Popup::new(
        output.response.id.with("completion"),
        output.response.ctx.clone(),
        caret,
        output.response.layer_id,
    )
    .kind(egui::PopupKind::Tooltip)
    .interactable(false)
    .sense(egui::Sense::empty())
    .show(|ui| {
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
        for (index, item) in completion.items.iter().enumerate().skip(first).take(8) {
            egui::Frame::NONE
                .fill(if index == completion.selected {
                    palette.bg_active
                } else {
                    egui::Color32::TRANSPARENT
                })
                .inner_margin(egui::Margin::symmetric(4, 1))
                .show(ui, |ui| {
                    ui.monospace(item.trim_end());
                });
        }
    });
}

#[cfg(test)]
mod tests {
    #[test]
    fn live_blog_initializes_from_graph_and_preserves_incomplete_text() {
        let graph = crate::resources::GraphState::default();
        let mut state = super::ImportExportState::default();
        state.refresh_from_graph(&graph);
        assert_eq!(
            state.bloq_buffer,
            graph.resolved_graph().unwrap().to_blog_text()
        );
        state.set_bloq_buffer("# unfinished text".into());
        state.refresh_from_graph(&graph);
        assert_eq!(state.bloq_buffer, "# unfinished text");
        state.set_bloq_buffer(String::new());
        state.refresh_from_graph(&graph);
        assert!(
            state.bloq_buffer.is_empty(),
            "an intentionally cleared draft stays empty"
        );
    }

    #[test]
    fn graph_refresh_preserves_previous_source_in_text_history() {
        let mut graph = crate::resources::GraphState::default();
        let mut text = ImportExportState::default();
        text.refresh_from_graph(&graph);
        text.set_bloq_buffer(format!("{}\n# important comment\n", text.bloq_buffer));
        text.mark_synchronized(graph.revision);
        let original = text.bloq_buffer.clone();
        graph.graph.add_block(Block::new(
            IVec3::ZERO,
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        ));
        graph.commit();
        text.refresh_from_graph(&graph);
        assert_eq!(text.text_history.last(), Some(&original));
        assert!(!text.blocks_graph_editing());
        text.set_bloq_buffer(String::new());
        bloq_editor_worker::blog::analyze_live_blog(&text.bloq_buffer, text.bloq_revision)
            .result
            .expect_err("empty draft");
        assert!(text.blocks_graph_editing());
    }

    #[test]
    fn text_history_is_bounded_without_truncating_current_text() {
        let mut text = ImportExportState::default();
        for index in 0..=TEXT_HISTORY_ENTRIES + 2 {
            text.replace_text_preserving_history(index.to_string());
        }
        assert_eq!(text.text_history.len(), TEXT_HISTORY_ENTRIES);
        assert_eq!(text.text_history.first().unwrap(), "2");
        text.restore_text_history(vec![
            "old".into(),
            "x".repeat(TEXT_HISTORY_BYTES),
            "new".into(),
        ]);
        assert_eq!(text.text_history, ["new"]);
        let oversized = "x".repeat(TEXT_HISTORY_BYTES + 1);
        text.replace_text_preserving_history(oversized.clone());
        assert_eq!(text.bloq_buffer, oversized);
        text.replace_text_preserving_history("current".into());
        assert!(text.text_history.is_empty());
        assert_eq!(text.bloq_buffer, "current");
    }

    #[test]
    fn restored_text_requires_a_choice_unless_graphs_match() {
        let mut graph = crate::resources::GraphState::default();
        graph.graph.add_block(Block::new(
            IVec3::ZERO,
            BlockKind::Cube(bloq_graph::CubeKind::ZXZ),
        ));
        graph.commit();
        for source in ["BLOG 1.0", "BLOG 1.0\n0:", ""] {
            let mut text = ImportExportState::default();
            text.set_bloq_buffer(source.into());
            text.restore_graph_sync(&graph);
            text.refresh_from_graph(&graph);
            assert_eq!(text.bloq_buffer, source);
            assert!(text.sync_conflict);
            text.last_text_edit -= std::time::Duration::from_secs(1);
            assert_eq!(text.take_analysis_request(&graph), Some(false));
        }
        let source = format!(
            "{}\n# preserve me\n",
            graph.resolved_graph().unwrap().to_blog_text()
        );
        let mut text = ImportExportState::default();
        text.set_bloq_buffer(source.clone());
        text.restore_graph_sync(&graph);
        assert!(!text.blocks_graph_editing());
        assert_eq!(text.bloq_buffer, source);
    }

    #[test]
    fn captured_arm_blocks_debounced_edits_and_stale_use_text_requests() {
        let mut graph = GraphState::default();
        let mut text = ImportExportState::default();
        text.refresh_from_graph(&graph);
        text.set_bloq_buffer("BLOG 1.0\n0: ZXZ [0,0,0]\n".into());
        text.last_text_edit -= std::time::Duration::from_secs(1);
        text.request_text_apply(graph.revision);
        graph.pending_branch_arm = Some(crate::resources::PendingBranchArm {
            name: "b0".into(),
            arm: bloq_graph::BranchArm::try_from_blocks([(IVec3::Z, "ZXZ")]).unwrap(),
            captured_true: false,
        });
        graph.commit();
        assert_eq!(text.take_analysis_request(&graph), None);
        text.request_text_apply(graph.revision);
        assert_eq!(text.take_analysis_request(&graph), Some(true));
    }

    #[test]
    fn recovering_history_preserves_pending_text() {
        let mut text = ImportExportState::default();
        text.set_bloq_buffer("unfinished text".into());
        text.replace_text_preserving_history("BLOG 1.0".into());
        assert_eq!(text.text_history, vec!["unfinished text"]);
        text.replace_text_preserving_history("BLOG 1.0".into());
        assert_eq!(text.text_history.len(), 1);
    }

    #[test]
    fn same_caret_edit_dismisses_completion_before_background_analysis() {
        let mut text = ImportExportState::default();
        text.set_bloq_buffer("mo".into());
        text.language.update_cursor(Some(1));
        text.language.trigger_completion(&text.bloq_buffer, 1);
        assert_eq!(text.language.completion.as_ref().unwrap().replace, 0..2);

        // Forward Delete leaves the caret unchanged, so cursor tracking alone
        // would retain an out-of-bounds replacement until analysis completes.
        text.bloq_buffer.remove(1);
        text.touch_bloq_buffer();
        assert!(!text.language.update_cursor(Some(1)));
        assert!(text.language.completion.is_none());
    }

    #[test]
    fn reverting_invalid_text_clears_stale_error() {
        let graph = crate::resources::GraphState::default();
        let mut text = ImportExportState::default();
        text.refresh_from_graph(&graph);
        let original = text.bloq_buffer.clone();
        text.set_bloq_buffer("invalid".into());
        text.sync_error =
            bloq_editor_worker::blog::analyze_live_blog(&text.bloq_buffer, text.bloq_revision)
                .result
                .err();
        assert!(text.sync_error.is_some());
        text.set_bloq_buffer(original);
        assert!(!text.blocks_graph_editing());
        assert!(text.sync_error.is_none());
    }

    #[test]
    fn large_source_keystrokes_do_not_parse_before_debounce() {
        let mut text = ImportExportState::default();
        let graph = crate::resources::GraphState::default();
        text.refresh_from_graph(&graph);
        let large = "# comment\n".repeat(100_000);
        let started = std::time::Instant::now();
        for _ in 0..20 {
            text.set_bloq_buffer(large.clone());
            assert_eq!(text.take_analysis_request(&graph), None);
            assert!(text.attempted_text_revision.is_none());
        }
        eprintln!(
            "20 edits of {} bytes without parsing: {:?}",
            large.len(),
            started.elapsed()
        );
        text.last_text_edit -= std::time::Duration::from_secs(1);
        assert_eq!(text.take_analysis_request(&graph), Some(true));
        assert_eq!(text.take_analysis_request(&graph), None);
        assert!(history_preview(&large).chars().count() < 450);
        let single_line = "界".repeat(1_000_000);
        assert_eq!(
            history_preview(&single_line),
            format!("{}\n({} bytes)", "界".repeat(400), single_line.len())
        );
    }

    #[test]
    fn changed_draft_cancels_pending_replacement_confirmation() {
        let mut state = super::ImportExportState {
            confirm_replace_text: true,
            ..Default::default()
        };
        state.set_bloq_buffer("# newer draft".into());
        assert!(!state.confirm_replace_text);
    }

    use super::*;
    use bloq_graph::{Block, BlockKind};
    use glam::IVec3;

    #[test]
    fn text_history_virtualizes_rows_and_keeps_original_revision_indices() {
        let ctx = egui::Context::default();
        let history = (0..10_000)
            .map(|i| format!("# draft {i}"))
            .collect::<Vec<_>>();
        let frame = |offset: Option<f32>, events| {
            let mut selected = None;
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(300.0, 300.0),
                    )),
                    events,
                    ..Default::default()
                },
                |ui| {
                    if let Some(offset) = offset {
                        let id = ui.make_persistent_id(egui::IdSalt::new("blog_text_history"));
                        let mut state =
                            egui::scroll_area::State::load(&ctx, id).unwrap_or_default();
                        state.offset.y = offset;
                        state.store(&ctx, id);
                    }
                    selected = draw_text_history(ui, &history);
                },
            );
            let labels = output
                .shapes
                .iter()
                .filter_map(|shape| match &shape.shape {
                    egui::epaint::Shape::Text(text)
                        if text.galley.text().starts_with("Revision ") =>
                    {
                        Some((
                            text.galley.text().to_owned(),
                            text.pos + egui::vec2(3.0, 3.0),
                        ))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>();
            output.textures_delta.clear();
            (selected, labels)
        };
        let click = |pos| {
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ]
        };
        let (_, labels) = frame(None, vec![]);
        assert!(labels.len() < 20, "only viewport rows should be built");
        let newest = labels
            .iter()
            .find(|(label, _)| label == "Revision 10000")
            .unwrap()
            .1;
        assert_eq!(frame(None, click(newest)).0, Some(9999));
        frame(Some(1_000_000.0), vec![]);
        let (_, labels) = frame(None, vec![]);
        assert!(labels.len() < 20);
        let oldest = labels
            .iter()
            .find(|(label, _)| label == "Revision 1")
            .unwrap()
            .1;
        assert_eq!(frame(None, click(oldest)).0, Some(0));
        assert_eq!(history[0], "# draft 0");
        assert_eq!(history.len(), 10_000);
    }

    #[test]
    fn save_draft_exports_invalid_text_exactly_without_changing_state() {
        let ctx = egui::Context::default();
        let source = "# unfinished α draft\r\nBLOG 1.0\r\n0: ZXZ [";
        let mut state = ImportExportState::default();
        state.set_bloq_buffer(source.into());
        state.sync_error = Some("unfinished".into());
        let revision = state.bloq_revision;
        let history = state.text_history.clone();
        let mut intents = UiIntentBuffer::default();
        let mut rect = egui::Rect::NOTHING;
        let mut output = ctx.run_ui(Default::default(), |ui| {
            rect = draw_save_draft(ui, &state, &mut intents).rect;
        });
        output.textures_delta.clear();
        let pos = rect.center();
        let mut output = ctx.run_ui(
            egui::RawInput {
                events: vec![
                    egui::Event::PointerMoved(pos),
                    egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::NONE,
                    },
                    egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ui| {
                draw_save_draft(ui, &state, &mut intents);
            },
        );
        output.textures_delta.clear();
        let saved = intents.drain().collect::<Vec<_>>();
        assert!(matches!(saved.as_slice(), [UiIntent::SaveBlogDraft(text)] if text == source));
        assert_eq!(state.bloq_buffer, source);
        assert_eq!(state.bloq_revision, revision);
        assert_eq!(state.text_history, history);
        assert_eq!(state.sync_error.as_deref(), Some("unfinished"));
    }

    fn run_buffer_frame(
        context: &egui::Context,
        editor: &mut EditorState,
        state: &mut ImportExportState,
        intents: &mut UiIntentBuffer,
        events: Vec<egui::Event>,
    ) -> egui::Id {
        run_tab_buffer_frame(
            context,
            crate::resources::EditorTabId::new(1),
            editor,
            state,
            intents,
            events,
        )
    }

    fn run_tab_buffer_frame(
        context: &egui::Context,
        tab_id: crate::resources::EditorTabId,
        editor: &mut EditorState,
        state: &mut ImportExportState,
        intents: &mut UiIntentBuffer,
        events: Vec<egui::Event>,
    ) -> egui::Id {
        // UI-only fixture supplies the analysis normally delivered by jobs.
        state
            .language
            .refresh(&state.bloq_buffer, state.bloq_revision);
        let mut editor_id = egui::Id::NULL;
        let mut output = context.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(800.0, 600.0),
                )),
                events,
                ..Default::default()
            },
            |ui| {
                editor_id = ui.make_persistent_id(("blog_buffer_editor", tab_id));
                ui.memory_mut(|memory| {
                    memory.request_focus(editor_id);
                });
                draw_contents(
                    ui,
                    tab_id,
                    editor,
                    state,
                    intents,
                    crate::theme::palette(crate::theme::ThemePreset::default()),
                );
            },
        );
        output.textures_delta.clear();
        state
            .language
            .refresh(&state.bloq_buffer, state.bloq_revision);
        editor_id
    }

    #[test]
    fn blog_buffer_undo_and_redo_shortcuts() {
        let context = egui::Context::default();
        let mut editor = EditorState::default();
        let mut state = ImportExportState::default();
        let mut intents = UiIntentBuffer::default();
        let initial = "BLOG 1.0\nmodule main {\n}\n";
        state.set_bloq_buffer(initial.to_owned());

        run_buffer_frame(&context, &mut editor, &mut state, &mut intents, Vec::new());
        run_buffer_frame(
            &context,
            &mut editor,
            &mut state,
            &mut intents,
            vec![egui::Event::Text("#".to_owned())],
        );
        assert_eq!(state.bloq_buffer, format!("{initial}#"));

        let key = |modifiers| egui::Event::Key {
            key: egui::Key::Z,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers,
        };
        run_buffer_frame(
            &context,
            &mut editor,
            &mut state,
            &mut intents,
            vec![key(egui::Modifiers::COMMAND | egui::Modifiers::CTRL)],
        );
        assert_eq!(state.bloq_buffer, initial);
        run_buffer_frame(
            &context,
            &mut editor,
            &mut state,
            &mut intents,
            vec![key(egui::Modifiers::COMMAND
                | egui::Modifiers::CTRL
                | egui::Modifiers::SHIFT)],
        );
        assert_eq!(state.bloq_buffer, format!("{initial}#"));
    }

    #[test]
    fn blog_undo_stays_with_its_tab() {
        let context = egui::Context::default();
        let mut editor = EditorState::default();
        let mut intents = UiIntentBuffer::default();
        let mut a = ImportExportState::default();
        let mut b = ImportExportState::default();
        a.set_bloq_buffer("# tab A".into());
        b.set_bloq_buffer("# tab B".into());
        let mut frame = |tab, state: &mut ImportExportState, events| {
            run_tab_buffer_frame(
                &context,
                crate::resources::EditorTabId::new(tab),
                &mut editor,
                state,
                &mut intents,
                events,
            );
        };
        frame(1, &mut a, vec![]);
        frame(1, &mut a, vec![egui::Event::Text(" edited".into())]);
        frame(2, &mut b, vec![]);
        let undo = egui::Event::Key {
            key: egui::Key::Z,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::COMMAND | egui::Modifiers::CTRL,
        };
        frame(2, &mut b, vec![undo.clone()]);
        assert_eq!(b.bloq_buffer, "# tab B");
        frame(1, &mut a, vec![undo]);
        assert_eq!(a.bloq_buffer, "# tab A");
    }

    /// Sets a caret, then clicks at `pos` with `modifiers`, and reports the
    /// resulting cursor range.
    fn click_after_caret(
        context: &egui::Context,
        editor: &mut EditorState,
        state: &mut ImportExportState,
        intents: &mut UiIntentBuffer,
        editor_id: egui::Id,
        caret: usize,
        modifiers: egui::Modifiers,
    ) -> egui::text::CCursorRange {
        set_text_cursor(context, editor_id, caret);
        let rect = context
            .read_response(editor_id)
            .expect("editor response")
            .rect;
        let pos = rect.left_top() + egui::vec2(120.0, 65.0);
        assert!(rect.contains(pos));
        run_buffer_frame(
            context,
            editor,
            state,
            intents,
            vec![
                egui::Event::ModifiersChanged(modifiers),
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers,
                },
            ],
        );
        egui::TextEdit::load_state(context, editor_id)
            .and_then(|state| state.cursor.char_range())
            .expect("cursor after click")
    }

    const SELECTION_SOURCE: &str =
        "BLOG 1.0\nmodule main {\n  in q0: data = 48\n  in q1: data = 49\n}\n";

    /// `Ctrl+Shift+Z` leaves shift physically held, so without the guard the
    /// click that follows a redo extends the selection from the restored
    /// caret instead of placing it.
    #[test]
    fn redo_does_not_extend_the_next_click() {
        let context = egui::Context::default();
        let mut editor = EditorState::default();
        let mut state = ImportExportState::default();
        let mut intents = UiIntentBuffer::default();
        state.set_bloq_buffer(SELECTION_SOURCE.to_owned());

        let editor_id =
            run_buffer_frame(&context, &mut editor, &mut state, &mut intents, Vec::new());
        let redo = egui::Modifiers::COMMAND | egui::Modifiers::CTRL | egui::Modifiers::SHIFT;
        set_text_cursor(
            &context,
            editor_id,
            SELECTION_SOURCE[..SELECTION_SOURCE.find("48").unwrap() + 2]
                .chars()
                .count(),
        );
        run_buffer_frame(
            &context,
            &mut editor,
            &mut state,
            &mut intents,
            vec![
                egui::Event::ModifiersChanged(redo),
                egui::Event::Key {
                    key: egui::Key::Z,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: redo,
                },
            ],
        );
        let cursor = click_after_caret(
            &context,
            &mut editor,
            &mut state,
            &mut intents,
            editor_id,
            SELECTION_SOURCE[..SELECTION_SOURCE.find("48").unwrap() + 2]
                .chars()
                .count(),
            redo,
        );

        assert!(cursor.is_empty(), "redo artifact extended the selection");
    }

    #[test]
    fn shift_does_not_extend_the_next_click() {
        let context = egui::Context::default();
        let mut editor = EditorState::default();
        let mut state = ImportExportState::default();
        let mut intents = UiIntentBuffer::default();
        state.set_bloq_buffer(SELECTION_SOURCE.to_owned());

        let editor_id =
            run_buffer_frame(&context, &mut editor, &mut state, &mut intents, Vec::new());
        let cursor = click_after_caret(
            &context,
            &mut editor,
            &mut state,
            &mut intents,
            editor_id,
            SELECTION_SOURCE[..SELECTION_SOURCE.find("48").unwrap() + 2]
                .chars()
                .count(),
            egui::Modifiers::SHIFT,
        );

        assert!(cursor.is_empty(), "shift extended the selection on click");
    }

    /// Writing the buffer behind the widget's back can leave egui holding a
    /// selection drag that no pointer owns any more.
    #[test]
    fn blog_buffer_edit_ends_stale_pointer_drag() {
        let context = egui::Context::default();
        let mut editor = EditorState::default();
        let mut state = ImportExportState::default();
        let mut intents = UiIntentBuffer::default();
        state.set_bloq_buffer("BLOG 1.0".to_owned());

        let editor_id =
            run_buffer_frame(&context, &mut editor, &mut state, &mut intents, Vec::new());
        context.set_dragged_id(editor_id);
        run_buffer_frame(
            &context,
            &mut editor,
            &mut state,
            &mut intents,
            vec![egui::Event::Text("#".to_owned())],
        );

        assert_eq!(context.dragged_id(), None);
    }

    #[test]
    fn blog_buffer_completion_is_manual_and_undoable() {
        let context = egui::Context::default();
        let mut editor = EditorState::default();
        let mut state = ImportExportState::default();
        let mut intents = UiIntentBuffer::default();
        let initial = "BLOG 1.0\nmodule main {\n  0: ZX\n}\n";
        state.set_bloq_buffer(initial.to_owned());

        let editor_id =
            run_buffer_frame(&context, &mut editor, &mut state, &mut intents, Vec::new());
        let cursor = initial[..initial.find("ZX").unwrap() + 2].chars().count();
        let mut language = BlogLanguageState::default();
        language.update_cursor(Some(cursor));
        language.trigger_completion(initial, 1);
        assert!(language.completion.is_some());
        set_text_cursor(&context, editor_id, cursor);
        let key = |key, modifiers| egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers,
        };

        run_buffer_frame(
            &context,
            &mut editor,
            &mut state,
            &mut intents,
            vec![key(egui::Key::Tab, egui::Modifiers::NONE)],
        );
        assert_eq!(state.bloq_buffer, initial);
        assert!(state.language.completion.is_some());
        run_buffer_frame(
            &context,
            &mut editor,
            &mut state,
            &mut intents,
            vec![key(egui::Key::Enter, egui::Modifiers::NONE)],
        );
        assert_eq!(state.bloq_buffer, initial.replace("ZX", "ZXZ"));
        assert!(state.language.completion.is_none());
        run_buffer_frame(
            &context,
            &mut editor,
            &mut state,
            &mut intents,
            vec![key(egui::Key::Z, egui::Modifiers::COMMAND)],
        );
        assert_eq!(state.bloq_buffer, initial);
    }

    /// Draws a bare TextEdit plus completion popup across frames, recording
    /// what the assertions need. A struct rather than a closure keeps the
    /// per-frame outputs from having to travel as `&mut` out-parameters.
    struct PopupProbe {
        text: String,
        offset: f32,
        editor_id: egui::Id,
        editor_rect: egui::Rect,
        editor_layer: egui::LayerId,
    }

    impl PopupProbe {
        fn frame(
            &mut self,
            context: &egui::Context,
            completion: &CompletionSession,
            events: Vec<egui::Event>,
        ) {
            let mut output = context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(500.0, 500.0),
                    )),
                    events,
                    ..Default::default()
                },
                |ui| {
                    ui.set_width(400.0);
                    ui.set_height(300.0);
                    self.editor_id = ui.make_persistent_id("editor");
                    ui.memory_mut(|memory| memory.request_focus(self.editor_id));
                    let output = egui::ScrollArea::vertical()
                        .max_height(200.0)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            egui::TextEdit::multiline(&mut self.text)
                                .desired_width(f32::INFINITY)
                                .desired_rows(10)
                                .code_editor()
                                .cursor_at_end(false)
                                .id(self.editor_id)
                                .show(ui)
                        });
                    self.offset = output.state.offset.y;
                    self.editor_rect = output.inner_rect;
                    self.editor_layer = output.inner.response.layer_id;
                    show_completion(
                        &output.inner,
                        completion,
                        crate::theme::palette(crate::theme::ThemePreset::default()),
                    );
                },
            );
            output.textures_delta.clear();
        }
    }

    #[test]
    fn completion_popup_allows_editor_input() {
        let context = egui::Context::default();
        let completion = CompletionSession {
            replace: 0..0,
            items: vec!["module ".to_owned()],
            selected: 0,
        };
        let mut probe = PopupProbe {
            text: (0..100).map(|line| format!("line {line}\n")).collect(),
            offset: 0.0,
            editor_id: egui::Id::NULL,
            editor_rect: egui::Rect::NOTHING,
            editor_layer: egui::LayerId::background(),
        };

        probe.frame(
            &context,
            &completion,
            vec![egui::Event::PointerMoved(egui::pos2(20.0, 20.0))],
        );
        probe.frame(&context, &completion, Vec::new());

        // The popup must not steal the pointer: it sits over the editor, but
        // the editor's layer still owns that point.
        let pointer = context
            .read_response(probe.editor_id.with("completion"))
            .expect("completion popup response")
            .rect
            .center();
        assert!(probe.editor_rect.contains(pointer));
        assert_eq!(context.layer_id_at(pointer), Some(probe.editor_layer));

        probe.frame(
            &context,
            &completion,
            vec![
                egui::Event::PointerMoved(pointer),
                egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: egui::vec2(0.0, -100.0),
                    phase: egui::TouchPhase::Move,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        assert!(probe.offset > 0.0);
    }

    #[test]
    fn stale_diagnostic_ranges_keep_unicode_layout_valid() {
        let mut job = egui::text::LayoutJob::simple(
            "é中".into(),
            egui::FontId::monospace(12.0),
            egui::Color32::WHITE,
            f32::INFINITY,
        );
        underline_range(&mut job, &(1..3), egui::Color32::RED);
        underline_range(&mut job, &(20..30), egui::Color32::RED);
        assert!(job.sections.iter().all(|section| {
            job.text.is_char_boundary(section.byte_range.start.0)
                && job.text.is_char_boundary(section.byte_range.end.0)
        }));
        assert_eq!(job.sections.len(), 1);
        assert_eq!(job.sections[0].format.underline.color, egui::Color32::RED);
    }
}
