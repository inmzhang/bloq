//! Qubit-layout geometry and egui screen projection for the circuit viewer.

use std::collections::HashMap;

use bevy_egui::egui::{self, Pos2};
use glam::IVec2;

#[derive(Clone, Copy)]
pub(super) struct CanvasGeometry {
    pub(super) bounds: CoordBounds,
    pub(super) origin: Pos2,
    pub(super) pitch: f32,
}

#[derive(Clone, Copy)]
pub(super) struct CoordBounds {
    pub(super) min: IVec2,
    pub(super) max: IVec2,
}

pub(super) fn coord_bounds(qubit_coords: &HashMap<usize, IVec2>) -> Option<CoordBounds> {
    let mut coords = qubit_coords.values().copied();
    let first = coords.next()?;
    let mut min = first;
    let mut max = first;
    for coord in coords {
        min.x = min.x.min(coord.x);
        min.y = min.y.min(coord.y);
        max.x = max.x.max(coord.x);
        max.y = max.y.max(coord.y);
    }
    Some(CoordBounds { min, max })
}

pub(super) fn circuit_origin(
    rect: egui::Rect,
    bounds: CoordBounds,
    pitch: f32,
    pan_offset: glam::Vec2,
) -> Pos2 {
    let span = bounds.max - bounds.min;
    let span_vec = egui::vec2(span.x as f32 * pitch, span.y as f32 * pitch);
    let base = rect.center() - span_vec * 0.5;
    egui::pos2(base.x + pan_offset.x, base.y + pan_offset.y)
}

pub(super) fn fitted_pitch(rect: egui::Rect, bounds: CoordBounds) -> f32 {
    let span = bounds.max - bounds.min;
    let cols = (span.x.max(0) + 1) as f32;
    let rows = (span.y.max(0) + 1) as f32;
    let width_pitch = rect.width() / (cols + 1.0);
    let height_pitch = rect.height() / (rows + 1.0);
    width_pitch
        .min(height_pitch)
        .clamp(super::VIEWER_MIN_PITCH, 26.0)
}

pub(super) fn grid_pos(x: f32, y: f32, geometry: CanvasGeometry) -> Pos2 {
    let CanvasGeometry {
        bounds,
        origin,
        pitch,
    } = geometry;
    egui::pos2(
        origin.x + (x - bounds.min.x as f32) * pitch,
        origin.y + (bounds.max.y as f32 - y) * pitch,
    )
}

pub(super) fn qubit_pos(coord: IVec2, geometry: CanvasGeometry) -> Pos2 {
    grid_pos(coord.x as f32, coord.y as f32, geometry)
}
