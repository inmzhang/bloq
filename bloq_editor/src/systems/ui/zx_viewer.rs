//! Orbitable source and 2D fully simplified ZX diagrams. Source hover
//! cross-highlights the block graph.

use super::tiled_window_rect;
use crate::components::{CameraSettings, GraphElement};
use crate::resources::{EditorState, EditorTabId, GraphState};
use crate::systems::camera::{
    CAMERA_DEFAULT_FOV_Y, camera_transform_for_settings, orbit_camera_settings,
    pan_camera_settings, zoom_camera_settings,
};
use crate::systems::jobs::{EditorJobs, schedule_zx_simplification};
use crate::theme::{ThemePalette, pauli_basis_color, with_alpha};
use crate::utils::graph_to_world;
use bevy_egui::egui::{self, Color32, Pos2, Rect, Sense, Shape, Stroke, Vec2 as EguiVec2};
use bloq_editor_worker::zx::{SimplifiedZxView, distance_to_segment};
#[cfg(test)]
use bloq_editor_worker::zx::{
    decode_zx_worker_source, decode_zx_worker_view, encode_zx_worker_source, encode_zx_worker_view,
    simplified_zx_graph,
};
use bloq_graph::{NodeKind, Pauli, PauliBasis, SelectiveKind, Stabilizer, ZXGraph, ZXNode};
use glam::{IVec3, Vec2, Vec3};
use quizx::graph::{GraphLike, VType};
use std::collections::HashSet;

// ============================================================================
// ZX-viewer state
// ============================================================================

pub(crate) type ZxViewKey = (u64, bool, u64);

/// ZX-viewer mode, camera, sampling seed, and rendered-graph cache.
#[derive(Clone, Default)]
pub(crate) struct ZxViewerState {
    pub(crate) open: bool,
    pub(crate) camera: CameraSettings,
    simplified: bool,
    sample_seed: u64,
    simplified_pan: EguiVec2,
    /// Logarithmic zoom relative to fitting the cached 2D layout.
    simplified_zoom: f32,
    /// Graph revision, view mode, and sample seed used by `cached_view`.
    cached_key: Option<ZxViewKey>,
    cached_view: Option<Result<ZxGraphView, String>>,
}

impl ZxViewerState {
    pub(crate) fn toggle(&mut self) {
        self.open = !self.open;
        // The cache can hold a large graph; rebuild it lazily after reopening.
        if !self.open {
            self.clear_cache();
        }
    }

    /// Drop the derived layout when the viewer is closed or its tab loses focus.
    pub(crate) fn clear_cache(&mut self) {
        self.cached_key = None;
        self.cached_view = None;
    }

    pub(crate) fn reset_camera(&mut self) {
        self.camera = CameraSettings::default();
        self.simplified_pan = EguiVec2::ZERO;
        self.simplified_zoom = 0.0;
    }

    pub(crate) fn set_simplified(&mut self, simplified: bool) {
        self.simplified = simplified;
        self.reset_camera();
    }

    fn resample(&mut self) {
        self.sample_seed = self.sample_seed.wrapping_add(1);
    }

    pub(crate) fn view_key(&self, revision: u64) -> ZxViewKey {
        (revision, self.simplified, self.sample_seed)
    }

    pub(crate) fn accepts_simplification(&self, revision: u64, key: ZxViewKey) -> bool {
        self.open && key.1 && self.view_key(revision) == key
    }

    pub(crate) fn cancel_simplification(&mut self, revision: u64, key: ZxViewKey) -> bool {
        self.finish_view(revision, key, Ok(ZxGraphView::Cancelled))
    }

    pub(crate) fn finish_simplification(
        &mut self,
        revision: u64,
        key: ZxViewKey,
        result: Result<SimplifiedZxView, String>,
    ) -> bool {
        self.finish_view(revision, key, result.map(ZxGraphView::Simplified))
    }

    fn finish_view(
        &mut self,
        revision: u64,
        key: ZxViewKey,
        view: Result<ZxGraphView, String>,
    ) -> bool {
        if !self.accepts_simplification(revision, key) {
            return false;
        }
        self.cached_key = Some(key);
        self.cached_view = Some(view);
        true
    }

    /// Source conversion is cheap; logical verification, simplification, and layout run
    /// on the task pool/Worker while the viewer paints its pending state.
    fn refresh_view(
        &mut self,
        graph_state: &GraphState,
        tab_id: EditorTabId,
        jobs: &mut EditorJobs,
    ) {
        let key = self.view_key(graph_state.revision);
        if self.cached_key != Some(key) {
            self.cached_key = Some(key);
            self.cached_view = None;
        }
        if self.cached_view.is_some() {
            return;
        }
        if self.simplified {
            if let Err(error) = schedule_zx_simplification(jobs, tab_id, graph_state, key) {
                self.cached_view = Some(Err(error));
            }
        } else {
            self.cached_view = Some(
                graph_state
                    .graph
                    .to_zx_graph()
                    .map(ZxGraphView::Source)
                    .map_err(|error| format!("convert block graph to ZX graph: {error}")),
            );
        }
    }
}

/// A source or fully simplified ZX graph, tagged with the source revision.
#[derive(Clone)]
enum ZxGraphView {
    Source(ZXGraph),
    Simplified(SimplifiedZxView),
    Cancelled,
}

const NODE_RADIUS: f32 = 0.16;
const EDGE_WIDTH: f32 = 2.0;
const STABILIZER_WIDTH: f32 = 3.0;
const HADAMARD_MARKER_HALF: f32 = 5.0;

/// Draws the ZX viewer window, including pending work and conversion errors.
pub(crate) fn draw_zx_viewer(
    ctx: &egui::Context,
    viewport: egui::Rect,
    graph_state: &GraphState,
    editor_state: &mut EditorState,
    zx_viewer: &mut ZxViewerState,
    tab_id: EditorTabId,
    jobs: &mut EditorJobs,
    palette: &ThemePalette,
) {
    editor_state.set_zx_hovered_elements(HashSet::new());
    if !zx_viewer.open {
        return;
    }

    let default_rect = tiled_window_rect(viewport, egui::Align2::RIGHT_TOP);
    let mut open = zx_viewer.open;
    egui::Window::new("ZX View")
        .open(&mut open)
        .default_rect(default_rect)
        .min_width(300.0_f32.min(default_rect.width()))
        .min_height(240.0_f32.min(default_rect.height()))
        .resizable(true)
        .show(ctx, |ui| {
            draw_window_contents(
                ui,
                graph_state,
                editor_state,
                zx_viewer,
                tab_id,
                jobs,
                palette,
            )
        });
    zx_viewer.open = open;
}

fn draw_window_contents(
    ui: &mut egui::Ui,
    graph_state: &GraphState,
    editor_state: &mut EditorState,
    zx_viewer: &mut ZxViewerState,
    tab_id: EditorTabId,
    jobs: &mut EditorJobs,
    palette: &ThemePalette,
) {
    let key = zx_viewer.view_key(graph_state.revision);
    ui.horizontal_wrapped(|ui| {
        ui.small(format!(
            "{} block(s), {} pipe(s)",
            graph_state.graph.block_count(),
            graph_state.graph.pipe_count()
        ));
        ui.separator();
        if ui
            .small_button(if zx_viewer.simplified {
                "Fit Graph"
            } else {
                "Reset Camera"
            })
            .clicked()
        {
            zx_viewer.reset_camera();
        }
        ui.separator();
        if ui
            .small_button(if zx_viewer.simplified {
                "Source Graph"
            } else {
                "Full Simplify"
            })
            .clicked()
        {
            jobs.cancel_zx_simplification(tab_id, key);
            zx_viewer.set_simplified(!zx_viewer.simplified);
        }
        if zx_viewer.simplified
            && graph_state.graph.has_actions()
            && ui.small_button("Resample").clicked()
        {
            jobs.cancel_zx_simplification(tab_id, key);
            zx_viewer.resample();
        }
        if jobs.zx_simplification_for(tab_id, key) {
            if ui.small_button("Cancel").clicked() {
                jobs.cancel_zx_simplification(tab_id, key);
                zx_viewer.cancel_simplification(graph_state.revision, key);
            }
        } else if zx_viewer.simplified
            && matches!(
                zx_viewer.cached_view,
                Some(Err(_)) | Some(Ok(ZxGraphView::Cancelled))
            )
            && ui.small_button("Retry").clicked()
        {
            zx_viewer.cached_view = None;
        }
        if editor_state.showing_stabilizers() {
            ui.separator();
            if let Some((_, generator)) = &editor_state.action_stabilizer {
                ui.small(format!(
                    "Measurement {}",
                    generator.measurement_name().unwrap_or("surface")
                ));
            } else {
                ui.small(format!(
                    "Stabilizer {}/{}",
                    editor_state.current_stabilizer_index + 1,
                    editor_state.stabilizers.len()
                ));
            }
        }
    });

    let height = (ui.available_height() - 4.0).max(180.0);
    let (rect, response) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), height), Sense::drag());
    handle_camera_input(ui, rect, &response, zx_viewer);

    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, palette.bg_dark);
    painter.rect_stroke(
        rect,
        4.0,
        Stroke::new(1.0, palette.border),
        egui::StrokeKind::Inside,
    );

    zx_viewer.refresh_view(graph_state, tab_id, jobs);
    let Some(cached) = zx_viewer.cached_view.as_ref() else {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "Simplifying ZX graph…",
            egui::FontId::proportional(14.0),
            palette.text_dim,
        );
        ui.ctx().request_repaint();
        return;
    };
    match cached {
        Ok(ZxGraphView::Source(zx_graph)) => {
            let stabilizer = editor_state
                .shown_stabilizer()
                .map(|generator| &generator.stabilizer);
            draw_zx_graph(
                &painter,
                rect,
                zx_viewer,
                zx_graph,
                editor_state.pipe_length,
                stabilizer,
                palette,
            );
            let hovered = response
                .hover_pos()
                .map(|pointer| {
                    hovered_elements(
                        pointer,
                        rect,
                        zx_viewer,
                        zx_graph,
                        graph_state,
                        editor_state.pipe_length,
                    )
                })
                .unwrap_or_default();
            editor_state.set_zx_hovered_elements(hovered);
            draw_revision_label(&painter, rect, graph_state.revision, palette);
        }
        Ok(ZxGraphView::Simplified(view)) => {
            draw_simplified_zx_graph(&painter, rect, zx_viewer, view, palette);
            draw_revision_label(&painter, rect, graph_state.revision, palette);
        }
        Ok(ZxGraphView::Cancelled) => {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "ZX simplification cancelled. Select Retry to run again.",
                egui::FontId::proportional(14.0),
                palette.text_dim,
            );
        }
        Err(err) => {
            ui.put(
                rect.shrink(12.0),
                egui::Label::new(
                    egui::RichText::new(format!("ZX view failed\n{err}"))
                        .monospace()
                        .color(palette.accent_error),
                )
                .wrap()
                .selectable(true),
            );
        }
    }
}

fn handle_camera_input(
    ui: &egui::Ui,
    rect: Rect,
    response: &egui::Response,
    zx_viewer: &mut ZxViewerState,
) {
    if zx_viewer.simplified {
        if response.hovered() {
            let scroll = ui.input(|input| input.smooth_scroll_delta.y);
            zx_viewer.simplified_zoom =
                (zx_viewer.simplified_zoom + scroll * 0.002).clamp(-4.0, 4.0);
        }
        if response.dragged() {
            zx_viewer.simplified_pan += ui.input(|input| input.pointer.delta());
        }
        return;
    }
    if response.hovered() {
        let scroll = ui.input(|input| input.smooth_scroll_delta.y);
        if scroll.abs() > f32::EPSILON {
            zoom_camera_settings(&mut zx_viewer.camera, scroll * 0.01);
        }
    }

    let delta = ui.input(|input| input.pointer.delta());
    if response.dragged_by(egui::PointerButton::Primary)
        || response.dragged_by(egui::PointerButton::Middle)
    {
        orbit_camera_settings(&mut zx_viewer.camera, Vec2::new(delta.x, delta.y));
    } else if response.dragged_by(egui::PointerButton::Secondary) {
        let transform = camera_transform_for_settings(&zx_viewer.camera);
        pan_camera_settings(
            &mut zx_viewer.camera,
            Vec2::new(delta.x, delta.y),
            rect.height(),
            *transform.right(),
            *transform.up(),
        );
    }
}

fn hovered_elements(
    pointer: Pos2,
    rect: Rect,
    zx_viewer: &ZxViewerState,
    zx: &ZXGraph,
    graph_state: &GraphState,
    pipe_length: f32,
) -> HashSet<GraphElement> {
    let scene = Projector::new(rect, zx_viewer, zx, pipe_length);
    let mut best_node = None;
    let mut best_node_distance = f32::INFINITY;
    for node in zx.nodes() {
        let node_pos = scene.project(world_pos(node.pos, pipe_length));
        let distance = node_pos.distance(pointer);
        if distance <= scene.node_radius(node.pos) + 3.0 && distance < best_node_distance {
            best_node = Some(node.pos);
            best_node_distance = distance;
        }
    }
    if let Some(pos) = best_node {
        return HashSet::from([GraphElement::Block(pos)]);
    }

    let mut best_edge = None;
    let mut best_edge_distance = f32::INFINITY;
    for edge in zx.edges().iter().filter(|edge| edge.n1 < edge.n2) {
        let a = zx.nodes()[edge.n1].pos;
        let b = zx.nodes()[edge.n2].pos;
        let a2 = scene.project(world_pos(a, pipe_length));
        let b2 = scene.project(world_pos(b, pipe_length));
        let [point, start, end] = [pointer, a2, b2].map(|p| Vec2::new(p.x, p.y));
        let distance = distance_to_segment(point, start, end);
        if distance <= 6.0 && distance < best_edge_distance {
            best_edge = source_pipe_for_zx_edge(a, b, graph_state);
            best_edge_distance = distance;
        }
    }
    best_edge
        .map(|element| HashSet::from([element]))
        .unwrap_or_default()
}

fn source_pipe_for_zx_edge(a: IVec3, b: IVec3, graph_state: &GraphState) -> Option<GraphElement> {
    let pipe = graph_state.graph.get_pipe_between_blocks(a, b)?;
    Some(GraphElement::Pipe(pipe.src(), pipe.dst()).canonical())
}

fn draw_zx_graph(
    painter: &egui::Painter,
    rect: Rect,
    zx_viewer: &ZxViewerState,
    zx: &ZXGraph,
    pipe_length: f32,
    stabilizer: Option<&Stabilizer>,
    palette: &ThemePalette,
) {
    let scene = Projector::new(rect, zx_viewer, zx, pipe_length);
    let mut drawables = Vec::new();

    for edge in zx.edges().iter().filter(|edge| edge.n1 < edge.n2) {
        let a = zx.nodes()[edge.n1];
        let b = zx.nodes()[edge.n2];
        let pauli = stabilizer.and_then(|stabilizer| {
            stabilizer
                .interior_edges
                .get(&(a.pos, b.pos))
                .or_else(|| stabilizer.interior_edges.get(&(b.pos, a.pos)))
                .copied()
        });
        drawables.push(Drawable {
            depth: scene
                .depth(world_pos(a.pos, pipe_length))
                .min(scene.depth(world_pos(b.pos, pipe_length))),
            kind: DrawableKind::Edge {
                a: a.pos,
                b: b.pos,
                hadamard: edge.hadamard,
                stabilizer: pauli,
            },
        });
    }

    for node in zx.nodes() {
        drawables.push(Drawable {
            depth: scene.depth(world_pos(node.pos, pipe_length)),
            kind: DrawableKind::Node(*node),
        });
    }

    drawables.sort_by(|a, b| a.depth.total_cmp(&b.depth));
    for drawable in drawables {
        match drawable.kind {
            DrawableKind::Edge {
                a,
                b,
                hadamard,
                stabilizer,
            } => draw_edge(painter, &scene, a, b, hadamard, stabilizer, palette),
            DrawableKind::Node(node) => draw_node(painter, &scene, node, palette),
        }
    }
}

fn draw_simplified_zx_graph(
    painter: &egui::Painter,
    rect: Rect,
    zx_viewer: &ZxViewerState,
    view: &SimplifiedZxView,
    palette: &ThemePalette,
) {
    let [min, max] = view.bounds;
    let size = max - min;
    let scale = (rect.width() / size.x).min(rect.height() / size.y).min(2.0)
        * zx_viewer.simplified_zoom.exp();
    let center = min.midpoint(max);
    let project = |position: Vec2| {
        let offset = (position - center) * scale;
        rect.center() + egui::vec2(offset.x, offset.y) + zx_viewer.simplified_pan
    };
    for edge in &view.edges {
        let projected = edge.points.map(project);
        // Dense ZX graphs need crossings. A background halo makes a crossing
        // visibly different from a spider/connection without changing topology.
        for stroke in [
            Stroke::new(EDGE_WIDTH + 3.0, palette.bg_dark),
            Stroke::new(EDGE_WIDTH, with_alpha(palette.text_bright, 190)),
        ] {
            painter.add(egui::epaint::QuadraticBezierShape::from_points_stroke(
                projected,
                false,
                Color32::TRANSPARENT,
                stroke,
            ));
        }
    }
    for edge in view.edges.iter().filter(|edge| edge.hadamard) {
        let marker = Rect::from_center_size(
            project(edge.marker),
            egui::vec2(2.0, 2.0) * HADAMARD_MARKER_HALF * scale.min(1.0),
        );
        painter.rect_filled(marker, 1.5, palette.yellow);
        painter.rect_stroke(
            marker,
            1.5,
            Stroke::new(1.0, palette.text_bright),
            egui::StrokeKind::Inside,
        );
    }
    for vertex in view.graph.vertices() {
        draw_simplified_node(
            painter,
            project(view.positions[&vertex]),
            12.0 * scale,
            view.graph.vertex_type(vertex),
            view.graph.phase(vertex),
            palette,
        );
    }
    // Labels retain the verifier's tensor-axis order even when crossing
    // minimization places boundaries in a different vertical order.
    for (name, vertices) in [("in", view.graph.inputs()), ("out", view.graph.outputs())] {
        for (index, vertex) in vertices.iter().enumerate() {
            let label = painter.layout_no_wrap(
                format!("{name} {index}"),
                egui::FontId::monospace((11.0 * scale).min(14.0)),
                palette.text_dim,
            );
            let label_rect = egui::Align2::CENTER_TOP.anchor_size(
                project(view.positions[vertex]) + egui::vec2(0.0, 17.0 * scale),
                label.size(),
            );
            // Labels can cross long wires even when the boundary spider is clear.
            painter.rect_filled(label_rect.expand(2.0), 0.0, palette.bg_dark);
            painter.galley(label_rect.min, label, palette.text_dim);
        }
    }
    if view.positions.is_empty() {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            format!("Scalar {}", view.graph.scalar()),
            egui::FontId::monospace(14.0),
            palette.text_bright,
        );
    }
}

fn simplified_phase_text_color(fill: Color32) -> Color32 {
    let linear = egui::Rgba::from(fill);
    let luminance = 0.2126 * linear.r() + 0.7152 * linear.g() + 0.0722 * linear.b();
    // Black and white reach equal WCAG contrast at luminance 0.179.
    if luminance > 0.179 {
        Color32::BLACK
    } else {
        Color32::WHITE
    }
}

fn draw_plain_edge(
    painter: &egui::Painter,
    scene: &Projector,
    a: Vec3,
    b: Vec3,
    hadamard: bool,
    palette: &ThemePalette,
) -> [Pos2; 2] {
    let a2 = scene.project(a);
    let b2 = scene.project(b);
    let depth_alpha = scene.edge_alpha_world(a, b);
    painter.line_segment(
        [a2, b2],
        Stroke::new(
            EDGE_WIDTH,
            with_alpha(palette.text_bright, (220.0 * depth_alpha) as u8),
        ),
    );
    if hadamard {
        let marker = Rect::from_center_size(
            a2.lerp(b2, 0.5),
            egui::vec2(2.0, 2.0) * HADAMARD_MARKER_HALF,
        );
        painter.rect_filled(marker, 1.5, palette.yellow);
        painter.rect_stroke(
            marker,
            1.5,
            Stroke::new(1.0, palette.text_bright),
            egui::StrokeKind::Inside,
        );
    }
    [a2, b2]
}

fn draw_simplified_node(
    painter: &egui::Painter,
    pos: Pos2,
    radius: f32,
    kind: VType,
    phase: quizx::phase::Phase,
    palette: &ThemePalette,
) {
    let color = match kind {
        VType::X => pauli_basis_color(PauliBasis::X, palette),
        VType::Z => pauli_basis_color(PauliBasis::Z, palette),
        VType::H => palette.yellow,
        _ => palette.grey2,
    };
    draw_node_body(painter, pos, radius, &[color], palette);
    if phase.to_f64() != 0.0 {
        painter.text(
            pos,
            egui::Align2::CENTER_CENTER,
            format!("{phase}π"),
            egui::FontId::monospace((radius * 0.8).min(14.0)),
            simplified_phase_text_color(color),
        );
    }
}

fn draw_edge(
    painter: &egui::Painter,
    scene: &Projector,
    a: IVec3,
    b: IVec3,
    hadamard: bool,
    stabilizer: Option<Pauli>,
    palette: &ThemePalette,
) {
    let [a2, b2] = draw_plain_edge(
        painter,
        scene,
        scene.world_pos(a),
        scene.world_pos(b),
        hadamard,
        palette,
    );

    if let Some(pauli) = stabilizer {
        for support in pauli.iter_xz() {
            let offset = stabilizer_offset(a, b, support);
            let color = pauli_basis_color(pauli_basis_from_support(support), palette);
            painter.line_segment(
                [a2 + offset, b2 + offset],
                Stroke::new(STABILIZER_WIDTH, with_alpha(color, 230)),
            );
        }
    }
}

fn draw_node(painter: &egui::Painter, scene: &Projector, node: ZXNode, palette: &ThemePalette) {
    let pos = scene.project(scene.world_pos(node.pos));
    let radius = scene.node_radius(node.pos);
    let colors = node_colors(node.kind, palette);
    draw_node_body(painter, pos, radius, &colors, palette);
}

fn draw_node_body(
    painter: &egui::Painter,
    pos: Pos2,
    radius: f32,
    colors: &[Color32],
    palette: &ThemePalette,
) {
    if colors.len() == 1 {
        painter.circle_filled(pos, radius, colors[0]);
    } else {
        draw_split_sphere(painter, pos, radius, colors);
    }
    painter.circle_stroke(
        pos,
        radius,
        Stroke::new(1.0, with_alpha(palette.text_bright, 190)),
    );
    let highlight = pos + egui::vec2(-radius * 0.32, -radius * 0.32);
    painter.circle_filled(highlight, radius * 0.28, Color32::from_white_alpha(90));
}

fn draw_split_sphere(painter: &egui::Painter, center: Pos2, radius: f32, colors: &[Color32]) {
    let segments = colors.len().max(1);
    let step = std::f32::consts::TAU / segments as f32;
    for (index, color) in colors.iter().enumerate() {
        let start = index as f32 * step - std::f32::consts::FRAC_PI_2;
        let end = start + step;
        let mut points = Vec::with_capacity(34);
        points.push(center);
        for i in 0..=32 {
            let t = start + (end - start) * i as f32 / 32.0;
            points.push(center + egui::vec2(t.cos() * radius, t.sin() * radius));
        }
        painter.add(Shape::convex_polygon(points, *color, Stroke::NONE));
    }
}

fn draw_revision_label(painter: &egui::Painter, rect: Rect, revision: u64, palette: &ThemePalette) {
    painter.text(
        rect.left_bottom() + egui::vec2(8.0, -8.0),
        egui::Align2::LEFT_BOTTOM,
        format!("rev {revision}"),
        egui::FontId::monospace(11.0),
        palette.text_dim,
    );
}

fn stabilizer_offset(a: IVec3, b: IVec3, pauli: Pauli) -> EguiVec2 {
    let xz_sign = match pauli {
        Pauli::X => -1.0,
        Pauli::Z => 1.0,
        _ => return EguiVec2::ZERO,
    };
    if is_temporal_edge(a, b) {
        egui::vec2(xz_sign * 5.0, 0.0)
    } else {
        egui::vec2(0.0, xz_sign * 5.0)
    }
}

fn is_temporal_edge(a: IVec3, b: IVec3) -> bool {
    a.z != b.z
}

fn node_colors(kind: NodeKind, palette: &ThemePalette) -> Vec<Color32> {
    match kind {
        NodeKind::X => vec![pauli_basis_color(PauliBasis::X, palette)],
        NodeKind::Y => vec![pauli_basis_color(PauliBasis::Y, palette)],
        NodeKind::Z => vec![pauli_basis_color(PauliBasis::Z, palette)],
        NodeKind::Port => vec![palette.grey2],
        NodeKind::T => vec![Color32::from_rgb(126, 87, 194)],
        NodeKind::Selective(kind) => selective_colors(kind, palette),
    }
}

fn selective_colors(kind: SelectiveKind, palette: &ThemePalette) -> Vec<Color32> {
    let mut colors = vec![
        spider_color(kind.pauli_if_true(), palette),
        spider_color(kind.pauli_if_false(), palette),
    ];
    colors.dedup();
    colors
}

/// Colour of the spider a basis-`P` measurement fills a selective node with.
///
/// A selective node names measurement bases, but the diagram draws the spider
/// each becomes, which swaps X and Z (`filled_node_kind` in `bloq_graph`).
fn spider_color(measured: PauliBasis, palette: &ThemePalette) -> Color32 {
    let spider = match measured {
        PauliBasis::X => PauliBasis::Z,
        PauliBasis::Y => PauliBasis::Y,
        PauliBasis::Z => PauliBasis::X,
    };
    pauli_basis_color(spider, palette)
}

fn pauli_basis_from_support(pauli: Pauli) -> PauliBasis {
    match pauli {
        Pauli::X => PauliBasis::X,
        Pauli::Z | Pauli::I => PauliBasis::Z,
        Pauli::Y => PauliBasis::Y,
    }
}

fn world_pos(pos: IVec3, pipe_length: f32) -> Vec3 {
    graph_to_world(pos.as_vec3(), pipe_length)
}

struct Drawable {
    depth: f32,
    kind: DrawableKind,
}

enum DrawableKind {
    Edge {
        a: IVec3,
        b: IVec3,
        hadamard: bool,
        stabilizer: Option<Pauli>,
    },
    Node(ZXNode),
}

struct Projector {
    rect: Rect,
    center: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    scale: f32,
    focus_offset: Vec3,
    pipe_length: f32,
}

impl Projector {
    fn new(rect: Rect, zx_viewer: &ZxViewerState, zx: &ZXGraph, pipe_length: f32) -> Self {
        let (center, _) = zx_bounds(zx, pipe_length);
        Self::with_center(rect, zx_viewer, center, pipe_length)
    }

    fn with_center(rect: Rect, zx_viewer: &ZxViewerState, center: Vec3, pipe_length: f32) -> Self {
        let transform = camera_transform_for_settings(&zx_viewer.camera);
        let visible_height = 2.0 * zx_viewer.camera.radius * (CAMERA_DEFAULT_FOV_Y * 0.5).tan();
        let scale = rect.height().max(1.0) / visible_height.max(1.0);
        Self {
            rect,
            center,
            right: *transform.right(),
            up: *transform.up(),
            forward: *transform.forward(),
            scale,
            focus_offset: zx_viewer.camera.focus,
            pipe_length,
        }
    }

    fn world_pos(&self, pos: IVec3) -> Vec3 {
        world_pos(pos, self.pipe_length)
    }

    fn project(&self, pos: Vec3) -> Pos2 {
        let relative = pos - self.center - self.focus_offset;
        let x = relative.dot(self.right);
        let y = relative.dot(self.up);
        self.rect.center() + egui::vec2(x, -y) * self.scale
    }

    fn depth(&self, pos: Vec3) -> f32 {
        (pos - self.center - self.focus_offset).dot(self.forward)
    }

    fn node_radius(&self, pos: IVec3) -> f32 {
        self.node_radius_world(self.world_pos(pos))
    }

    fn node_radius_world(&self, pos: Vec3) -> f32 {
        let depth = self.depth(pos);
        (NODE_RADIUS * self.scale * (1.0 + depth * 0.015)).clamp(5.0, 16.0)
    }

    fn edge_alpha_world(&self, a: Vec3, b: Vec3) -> f32 {
        let depth = self.depth(a).min(self.depth(b)).clamp(-10.0, 10.0);
        (0.75 + depth * 0.015).clamp(0.45, 1.0)
    }
}

fn zx_bounds(zx: &ZXGraph, pipe_length: f32) -> (Vec3, f32) {
    if zx.nodes().is_empty() {
        return (Vec3::ZERO, 1.0);
    }
    let mut min = world_pos(zx.nodes()[0].pos, pipe_length);
    let mut max = min;
    for node in zx.nodes() {
        let pos = world_pos(node.pos, pipe_length);
        min = min.min(pos);
        max = max.max(pos);
    }
    let center = (min + max) * 0.5;
    let extent = (max - min).length().max(1.0);
    (center, extent)
}

#[cfg(test)]
mod tests {
    use super::{
        SimplifiedZxView, distance_to_segment, selective_colors, simplified_zx_graph,
        source_pipe_for_zx_edge, stabilizer_offset, zx_bounds,
    };
    use crate::components::GraphElement;
    use crate::resources::GraphState;
    use crate::theme::{ThemePreset, palette, pauli_basis_color};
    use bloq_graph::{Block, BlockGraph, BlockKind, CubeKind};
    use bloq_graph::{PauliBasis, SelectiveKind};
    use glam::IVec3;
    use quizx::graph::{GraphLike, VType};

    /// Contracts a Clifford+T graph with exact arithmetic. Floating-point
    /// contraction depends on vertex order, which QuiZX's JSON decoder
    /// randomizes per process. The decoder also flags exact scalars
    /// approximate, so the flag is cleared before contracting.
    fn exact_tensor(graph: &bloq_graph::verify::QuizxGraph) -> quizx::tensor::Tensor4 {
        use quizx::tensor::ToTensor;

        let mut graph = graph.clone();
        graph.scalar_mut().set_approx(false);
        let tensor = graph.to_tensor4();
        assert!(
            tensor.iter().all(|value| !value.approx()),
            "tensor is not exact"
        );
        tensor
    }

    fn dense_graph(count: usize) -> bloq_graph::verify::QuizxGraph {
        let mut graph = bloq_graph::verify::QuizxGraph::new();
        let vertices: Vec<_> = (0..count).map(|_| graph.add_vertex(VType::Z)).collect();
        for (i, &a) in vertices.iter().enumerate() {
            for &b in &vertices[i + 1..] {
                graph.add_edge_with_type(a, b, quizx::graph::EType::H);
            }
        }
        graph
    }

    fn minimum_edge_clearance(view: &SimplifiedZxView) -> f32 {
        let mut clearance = f32::INFINITY;
        for edge in &view.edges {
            for (&vertex, &position) in &view.positions {
                if edge.vertices.contains(&vertex) {
                    continue;
                }
                for step in 0..100 {
                    clearance = clearance.min(distance_to_segment(
                        position,
                        edge.point(step as f32 / 100.0),
                        edge.point((step + 1) as f32 / 100.0),
                    ));
                }
            }
        }
        clearance
    }

    #[test]
    fn simplified_layout_is_deterministic_and_preserves_the_signed_diagram() {
        let mut graph = bloq_graph::verify::QuizxGraph::new();
        let input = graph.add_vertex(VType::B);
        let first = graph.add_vertex_with_phase(VType::Z, (1, 4));
        let second = graph.add_vertex(VType::X);
        let third = graph.add_vertex(VType::Z);
        let output = graph.add_vertex(VType::B);
        let isolated = graph.add_vertex_with_phase(VType::Z, (1, 2));
        graph.add_edge(input, first);
        graph.add_edge(first, second);
        graph.add_edge(second, third);
        graph.add_edge(third, output);
        graph.add_edge(first, third);
        graph.set_inputs(vec![input]);
        graph.set_outputs(vec![output]);
        graph.scalar_mut().mul_phase(1);
        let mut cases = vec![("coincident".to_owned(), graph)];
        cases.push(("dense_k8".to_owned(), dense_graph(8)));
        for (name, source) in [
            ("cnot", bloq_graph::GalleryItem::CNOT.build()),
            ("three_cnots", bloq_graph::GalleryItem::ThreeCNOTs.build()),
            ("t_gate", bloq_graph::GalleryItem::T.build()),
            ("and_4t", bloq_graph::GalleryItem::And4T.build()),
            ("uma", bloq_graph::GalleryItem::UMA.build()),
        ] {
            cases.push((
                name.to_owned(),
                simplified_zx_graph(&source.flatten().unwrap(), 0).unwrap(),
            ));
        }
        for (name, graph) in cases {
            let tensor = exact_tensor(&graph);
            let encoded: serde_json::Value =
                serde_json::from_str(&quizx::json::encode_graph(&graph).unwrap()).unwrap();
            let view = SimplifiedZxView::new(graph.clone());
            let repeat = SimplifiedZxView::new(graph);

            assert_eq!(view.positions, repeat.positions, "{name}");
            assert_eq!(view.edges, repeat.edges, "{name}");
            assert_eq!(view.positions.len(), view.graph.num_vertices(), "{name}");
            if name == "coincident" {
                assert_eq!(view.positions.len(), 6);
                let [min, max] = view.bounds;
                assert!(view.positions[&isolated].cmpge(min).all());
                assert!(view.positions[&isolated].cmple(max).all());
                assert_eq!(view.graph.inputs(), &[input]);
                assert_eq!(view.graph.outputs(), &[output]);
            }
            for (&a, &lhs) in &view.positions {
                for (&b, &rhs) in &view.positions {
                    if a != b {
                        assert!(
                            lhs.distance(rhs) >= 32.0,
                            "{name}: spiders {a} and {b} overlap"
                        );
                    }
                }
            }
            assert!(
                minimum_edge_clearance(&view) >= 20.0,
                "{name}: edge occludes an unrelated spider"
            );
            let actual: serde_json::Value =
                serde_json::from_str(&quizx::json::encode_graph(&view.graph).unwrap()).unwrap();
            assert_eq!(actual, encoded, "{name}");
            assert_eq!(exact_tensor(&view.graph), tensor, "{name}");
        }
    }

    #[test]
    fn simplified_phase_labels_have_readable_contrast_in_both_themes() {
        use bevy_egui::egui::{self, Color32, Pos2, Shape};

        fn luminance(color: Color32) -> f32 {
            let channel = |value: u8| {
                let value = f32::from(value) / 255.0;
                if value <= 0.04045 {
                    value / 12.92
                } else {
                    ((value + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * channel(color.r()) + 0.7152 * channel(color.g()) + 0.0722 * channel(color.b())
        }
        for theme in [ThemePreset::Light, ThemePreset::GruvboxMaterial] {
            for kind in [VType::X, VType::Z, VType::H, VType::B] {
                let ctx = egui::Context::default();
                let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
                    let painter = ui.ctx().layer_painter(egui::LayerId::background());
                    super::draw_simplified_node(
                        &painter,
                        Pos2::new(40.0, 40.0),
                        18.0,
                        kind,
                        (1, 4).into(),
                        palette(theme),
                    );
                });
                output.textures_delta.clear();
                let fill = output
                    .shapes
                    .iter()
                    .find_map(|shape| match &shape.shape {
                        Shape::Circle(circle)
                            if circle.radius == 18.0 && circle.fill != Color32::TRANSPARENT =>
                        {
                            Some(circle.fill)
                        }
                        _ => None,
                    })
                    .unwrap();
                let text = output
                    .shapes
                    .iter()
                    .find_map(|shape| match &shape.shape {
                        Shape::Text(text) => Some(
                            text.override_text_color
                                .unwrap_or(text.galley.job.sections[0].format.color),
                        ),
                        _ => None,
                    })
                    .unwrap();
                let lighter = luminance(fill).max(luminance(text));
                let darker = luminance(fill).min(luminance(text));
                assert!(
                    (lighter + 0.05) / (darker + 0.05) >= 4.5,
                    "{theme:?} {kind:?}: phase text has low contrast"
                );
            }
        }
    }

    #[test]
    fn worker_view_codec_preserves_prepared_geometry_and_rejects_incomplete_results() {
        let mut sparse = bloq_graph::verify::QuizxGraph::new();
        let removed = sparse.add_vertex(VType::Z);
        let input = sparse.add_vertex(VType::B);
        let z = sparse.add_vertex_with_phase(VType::Z, (1, 4));
        let x = sparse.add_vertex(VType::X);
        let output = sparse.add_vertex(VType::B);
        sparse.add_edge_with_type(input, z, quizx::graph::EType::H);
        sparse.add_edge(z, x);
        sparse.add_edge_with_type(x, output, quizx::graph::EType::H);
        sparse.set_inputs(vec![input]);
        sparse.set_outputs(vec![output]);
        sparse.remove_vertex(removed);
        let mut cases = vec![("renumbered".to_owned(), sparse)];
        for (name, source) in [
            ("t_gate", bloq_graph::GalleryItem::T.build()),
            ("uma", bloq_graph::GalleryItem::UMA.build()),
        ] {
            cases.push((
                name.to_owned(),
                simplified_zx_graph(&source.flatten().unwrap(), 0).unwrap(),
            ));
        }
        for (name, mut graph) in cases {
            graph.scalar_mut().mul_phase(1);
            let view = SimplifiedZxView::new(graph);
            let encoded = super::encode_zx_worker_view(&view).unwrap();
            let decoded = super::decode_zx_worker_view(&encoded).unwrap();
            let routes = |view: &SimplifiedZxView| {
                view.edges
                    .iter()
                    .map(|edge| (edge.points, edge.hadamard, edge.marker))
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                routes(&decoded),
                routes(&view),
                "{name}: prepared routes changed"
            );
            assert_eq!(decoded.bounds, view.bounds);
            // QuiZX JSON decoding flags scalars approximate; the coefficients stay exact.
            let mut scalar = *decoded.graph.scalar();
            scalar.set_approx(false);
            assert_eq!(&scalar, view.graph.scalar());
            assert_eq!(exact_tensor(&decoded.graph), exact_tensor(&view.graph));
            let boundary_positions = |view: &SimplifiedZxView| {
                view.graph
                    .inputs()
                    .iter()
                    .chain(view.graph.outputs())
                    .map(|vertex| view.positions[vertex])
                    .collect::<Vec<_>>()
            };
            assert_eq!(boundary_positions(&decoded), boundary_positions(&view));
            let repeated =
                super::decode_zx_worker_view(&super::encode_zx_worker_view(&decoded).unwrap())
                    .unwrap();
            assert_eq!(
                routes(&repeated),
                routes(&view),
                "{name}: re-encoded routes changed"
            );
            assert_eq!(boundary_positions(&repeated), boundary_positions(&view));
            assert_eq!(exact_tensor(&repeated.graph), exact_tensor(&view.graph));
            let mut original_coords: Vec<_> = view
                .graph
                .vertices()
                .map(|v| {
                    let c = view.graph.coord(v);
                    (c.x, c.y)
                })
                .collect();
            let mut decoded_coords: Vec<_> = decoded
                .graph
                .vertices()
                .map(|v| {
                    let c = decoded.graph.coord(v);
                    (c.x, c.y)
                })
                .collect();
            let sort = |a: &(f64, f64), b: &(f64, f64)| {
                a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1))
            };
            original_coords.sort_by(sort);
            decoded_coords.sort_by(sort);
            assert_eq!(original_coords, decoded_coords);
            let mut damaged: serde_json::Value = serde_json::from_str(&encoded).unwrap();
            damaged["vertices"].as_array_mut().unwrap().pop();
            assert!(
                super::decode_zx_worker_view(&damaged.to_string())
                    .unwrap_err()
                    .to_string()
                    .contains("vertex count differs")
            );
            let mut damaged: serde_json::Value = serde_json::from_str(&encoded).unwrap();
            damaged["vertices"][0][1][0] = serde_json::json!(1.0e39);
            assert!(
                super::decode_zx_worker_view(&damaged.to_string())
                    .unwrap_err()
                    .to_string()
                    .contains("non-finite coordinates")
            );
            let mut damaged: serde_json::Value = serde_json::from_str(&encoded).unwrap();
            damaged["edges"][0][0] = serde_json::json!(usize::MAX);
            assert!(
                super::decode_zx_worker_view(&damaged.to_string())
                    .unwrap_err()
                    .to_string()
                    .contains("unknown wire endpoint")
            );
        }
    }

    /// Reusable CPU-frame probe; the SVG uses the same painter as the viewer.
    #[test]
    #[ignore = "manual layout/frame timings and optional SVG previews"]
    fn measure_simplified_layout_and_cached_frames() {
        use bevy_egui::egui::{self, Pos2, Rect};
        use std::hint::black_box;
        use std::time::Instant;

        let mut cases = vec![("dense_k12".to_owned(), dense_graph(12))];
        for (name, source) in [
            ("cnot", bloq_graph::GalleryItem::CNOT.build()),
            ("and_4t", bloq_graph::GalleryItem::And4T.build()),
            ("uma", bloq_graph::GalleryItem::UMA.build()),
        ] {
            let started = Instant::now();
            let graph = simplified_zx_graph(&source.flatten().unwrap(), 0).unwrap();
            println!(
                "{}: simplify {:.3} ms",
                name,
                started.elapsed().as_secs_f64() * 1000.0
            );
            cases.push((name.to_owned(), graph));
        }
        let size = egui::vec2(1200.0, 800.0);
        let rect = Rect::from_min_size(Pos2::ZERO, size);
        let palette = palette(ThemePreset::default());
        for (name, graph) in cases {
            let started = Instant::now();
            let view = SimplifiedZxView::new(graph);
            let layout_ms = started.elapsed().as_secs_f64() * 1000.0;
            let clearance = minimum_edge_clearance(&view);
            assert!(
                clearance >= 20.0,
                "{name}: a wire occludes an unrelated spider"
            );
            let started = Instant::now();
            let transport = super::encode_zx_worker_view(&view).unwrap();
            let encode_ms = started.elapsed().as_secs_f64() * 1000.0;
            let mut decode_ms = Vec::new();
            for _ in 0..20 {
                let started = Instant::now();
                black_box(super::decode_zx_worker_view(&transport).unwrap());
                decode_ms.push(started.elapsed().as_secs_f64() * 1000.0);
            }
            decode_ms.sort_by(f64::total_cmp);
            let viewer = super::ZxViewerState::default();
            let ctx = egui::Context::default();
            crate::theme::setup_export_context(&ctx);
            let raw_input = egui::RawInput {
                screen_rect: Some(rect),
                ..Default::default()
            };
            let mut frame_ms = Vec::new();
            for index in 0..101 {
                let started = Instant::now();
                let mut output = ctx.run_ui(raw_input.clone(), |ui| {
                    let painter = ui.ctx().layer_painter(egui::LayerId::background());
                    painter.rect_filled(rect, 0.0, palette.bg_dark);
                    super::draw_simplified_zx_graph(&painter, rect, &viewer, &view, palette);
                });
                output.textures_delta.clear();
                black_box(ctx.tessellate(output.shapes, output.pixels_per_point));
                if index > 0 {
                    frame_ms.push(started.elapsed().as_secs_f64() * 1000.0);
                }
            }
            frame_ms.sort_by(f64::total_cmp);
            println!(
                "{name}: {} nodes, {} edges, layout {layout_ms:.3} ms, clearance {clearance:.2}, cached CPU frame p50 {:.3} ms, p95 {:.3} ms",
                view.graph.num_vertices(),
                view.graph.num_edges(),
                frame_ms[50],
                frame_ms[95]
            );
            println!(
                "{name}: Worker geometry encode {encode_ms:.3} ms, UI decode p50 {:.3} ms, p95 {:.3} ms",
                decode_ms[10], decode_ms[19]
            );
            if let Ok(directory) = std::env::var("BLOQ_ZX_PREVIEW_DIR") {
                let svg = crate::svg_export::render_svg(size, |painter| {
                    painter.rect_filled(rect, 0.0, palette.bg_dark);
                    super::draw_simplified_zx_graph(painter, rect, &viewer, &view, palette);
                });
                std::fs::create_dir_all(&directory).unwrap();
                std::fs::write(
                    std::path::Path::new(&directory).join(format!("{name}.svg")),
                    svg,
                )
                .unwrap();
            }
        }
    }

    /// A selective node draws the spider each measurement becomes, so an `XY`
    /// site is Z-blue / Y-green rather than the X-red / Y-green of its raw bases.
    #[test]
    fn selective_node_colors_use_the_filled_spider_not_the_measured_basis() {
        let palette = palette(ThemePreset::default());

        let colors = selective_colors(SelectiveKind::XY, palette);

        assert_eq!(
            colors,
            vec![
                pauli_basis_color(PauliBasis::Z, palette),
                pauli_basis_color(PauliBasis::Y, palette),
            ]
        );
        assert_eq!(
            selective_colors(SelectiveKind::XZ, palette),
            vec![
                pauli_basis_color(PauliBasis::Z, palette),
                pauli_basis_color(PauliBasis::X, palette),
            ]
        );
    }

    #[test]
    fn zx_bounds_cover_all_node_positions() {
        let mut graph = BlockGraph::default();
        graph.add_block(Block::new(IVec3::ZERO, BlockKind::Cube(CubeKind::ZXZ)));
        graph.add_block(Block::new(
            IVec3::new(2, 0, 0),
            BlockKind::Cube(CubeKind::ZXZ),
        ));
        let zx = graph.to_zx_graph().expect("graph converts to ZX");

        let (center, extent) = zx_bounds(&zx, 0.0);

        assert_eq!(center.x, 1.0);
        assert!(extent >= 2.0);
    }

    #[test]
    fn stabilizer_offsets_use_spatial_top_bottom_and_temporal_left_right() {
        let spatial_x = stabilizer_offset(IVec3::ZERO, IVec3::X, bloq_graph::Pauli::X);
        let spatial_z = stabilizer_offset(IVec3::ZERO, IVec3::X, bloq_graph::Pauli::Z);
        assert_eq!(spatial_x.x, 0.0);
        assert!(spatial_x.y < 0.0);
        assert_eq!(spatial_z.x, 0.0);
        assert!(spatial_z.y > 0.0);

        let temporal_x = stabilizer_offset(IVec3::ZERO, IVec3::Z, bloq_graph::Pauli::X);
        let temporal_z = stabilizer_offset(IVec3::ZERO, IVec3::Z, bloq_graph::Pauli::Z);
        assert!(temporal_x.x < 0.0);
        assert_eq!(temporal_x.y, 0.0);
        assert!(temporal_z.x > 0.0);
        assert_eq!(temporal_z.y, 0.0);
    }

    #[test]
    fn zx_edge_hover_maps_to_source_pipe() {
        let state = GraphState {
            graph: BlockGraph::from_blog_text(
                "BLOG 1.0\n0: XZX [-1,0,0]\n1: rotate X [0,0,0] -> [1,1,0]\n\
                 2: XXZ [2,1,0]\n0 -> 1\n2 -> 1",
            )
            .unwrap(),
            ..Default::default()
        };
        let zx = state.graph.to_zx_graph().unwrap();
        let hovered = zx
            .edges()
            .iter()
            .map(|edge| {
                let a = zx.nodes()[edge.n1].pos;
                let b = zx.nodes()[edge.n2].pos;
                source_pipe_for_zx_edge(a, b, &state).unwrap()
            })
            .collect::<std::collections::HashSet<_>>();
        let far = IVec3::X + IVec3::Y;
        assert_eq!(
            hovered,
            std::collections::HashSet::from([
                GraphElement::Pipe(IVec3::NEG_X, IVec3::ZERO).canonical(),
                GraphElement::Pipe(far, far + IVec3::X).canonical(),
            ])
        );
    }

    #[test]
    fn full_simplify_presamples_dynamic_measurements() {
        let source = BlockGraph::from_blog_text(
            r#"BLOG 1.0

  0: ZXZ [0,0,0]

  m = measure 0
"#,
        )
        .unwrap();

        let mut graph = simplified_zx_graph(&source, 0).unwrap();

        assert!(
            graph.vertices().all(|vertex| graph.vars(vertex).is_empty()),
            "the sampled QuiZX graph must contain no symbolic measurement variables"
        );
        assert!(
            !quizx::simplify::full_simp(&mut graph),
            "the displayed graph must already be fully simplified"
        );
    }

    #[test]
    fn simplified_results_only_update_the_requested_open_view() {
        use super::ZxViewerState;

        let mut viewer = ZxViewerState {
            open: true,
            simplified: true,
            sample_seed: 4,
            ..Default::default()
        };
        let key = viewer.view_key(7);
        assert!(!viewer.finish_simplification(8, key, Err("old revision".into())));
        viewer.resample();
        assert!(!viewer.finish_simplification(7, key, Err("old sample".into())));
        viewer.sample_seed = 4;
        viewer.set_simplified(false);
        assert!(!viewer.finish_simplification(7, key, Err("old mode".into())));
        viewer.set_simplified(true);
        viewer.toggle();
        assert!(!viewer.finish_simplification(7, key, Err("closed".into())));
        assert!(viewer.cached_view.is_none());
        viewer.toggle();
        assert!(viewer.finish_simplification(7, key, Err("current error".into())));
        assert!(matches!(viewer.cached_view, Some(Err(ref error)) if error == "current error"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn full_simplify_enters_pending_without_building_on_the_ui_thread() {
        use super::ZxViewerState;
        use crate::resources::EditorTabId;
        use crate::systems::jobs::EditorJobs;
        use bevy::tasks::{AsyncComputeTaskPool, TaskPool};

        AsyncComputeTaskPool::get_or_init(TaskPool::new);
        let graph = GraphState {
            graph: bloq_graph::GalleryItem::CNOT.build(),
            ..Default::default()
        };
        let mut viewer = ZxViewerState {
            open: true,
            simplified: true,
            ..Default::default()
        };
        let mut jobs = EditorJobs::default();
        viewer.refresh_view(&graph, EditorTabId::new(1), &mut jobs);
        assert!(jobs.is_busy());
        assert!(!jobs.compilation_running());
        assert!(
            viewer.cached_view.is_none(),
            "results arrive through job polling"
        );
        viewer.set_simplified(false);
        viewer.refresh_view(&graph, EditorTabId::new(1), &mut jobs);
        assert!(matches!(
            viewer.cached_view,
            Some(Ok(super::ZxGraphView::Source(_)))
        ));
    }

    #[test]
    fn worker_codec_preserves_external_feedback_resources_and_signed_diagrams() {
        use super::{decode_zx_worker_source, encode_zx_worker_source};
        use bloq_graph::{Action, Expr, FeedbackTarget, GalleryItem};
        let mut external = BlockGraph::from_blog_text(
            "BLOG 1.0\n0: Port [0,0,0]\n1: ZXZ [0,0,1]\n2: Port [0,0,2]\n0 -> +Z\n1 -> +Z\n",
        )
        .unwrap();
        external
            .set_actions_with_inputs(
                vec![Action::Feedback {
                    targets: vec![FeedbackTarget {
                        pauli: PauliBasis::X,
                        target: IVec3::Z,
                        direction: None,
                    }],
                    condition: Some(Expr::Var("enabled".into())),
                }],
                ["enabled".into()],
            )
            .unwrap();
        for source in [external, GalleryItem::T.build()] {
            let restored =
                decode_zx_worker_source(&encode_zx_worker_source(&source).unwrap()).unwrap();
            assert_eq!(source.to_blog_body_text(), restored.to_blog_body_text());
            assert_eq!(
                source.action_graph().inputs().collect::<Vec<_>>(),
                restored.action_graph().inputs().collect::<Vec<_>>()
            );
            for seed in [0, 1, u64::MAX] {
                let expected = simplified_zx_graph(&source, seed).unwrap();
                let actual = simplified_zx_graph(&restored, seed).unwrap();
                assert_eq!(exact_tensor(&expected), exact_tensor(&actual));
            }
        }
    }

    #[test]
    fn collapsed_viewer_clears_source_hover_without_building_its_graph() {
        use super::{ZxViewerState, draw_zx_viewer};
        use crate::resources::EditorState;
        use bevy_egui::egui;

        let ctx = egui::Context::default();
        let collapsed = egui::collapsing_header::CollapsingState::load_with_default_open(
            &ctx,
            egui::Id::new(Some("ZX View")).with("collapsing"),
            false,
        );
        collapsed.store(&ctx);
        let graph = GraphState::default();
        let mut editor = EditorState::default();
        editor.set_zx_hovered_elements([GraphElement::Block(IVec3::ZERO)].into());
        let mut viewer = ZxViewerState {
            open: true,
            ..Default::default()
        };
        ctx.run_ui(Default::default(), |ui| {
            draw_zx_viewer(
                ui.ctx(),
                ui.ctx().content_rect(),
                &graph,
                &mut editor,
                &mut viewer,
                crate::resources::EditorTabId::new(1),
                &mut crate::systems::jobs::EditorJobs::default(),
                palette(ThemePreset::default()),
            );
        })
        .drop_without_applying_deltas();

        assert!(editor.zx_hovered_element_set().is_empty());
        assert!(viewer.cached_view.is_none());
    }
}
