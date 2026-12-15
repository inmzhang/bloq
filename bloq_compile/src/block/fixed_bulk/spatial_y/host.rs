//! A straight chain shares a single five-slot clock across its cube seams.
use std::sync::Arc;

use bloq_circuit::ChunkOrLoop;
use bloq_graph::CubeKind;
use glam::IVec2;

use super::super::build_cube_patch;
use super::super::observable::{
    build_gateway_from_patch, cube_operator_faces, resolve_gateway_measurements_at,
};
use super::super::utils::{make_indexed_surface_code_chunk, make_surface_code_cube_chunks};
use super::geometry::Face;
use super::{SLOTS, schedule::Round};
use crate::CompileError;
use crate::block::patch::{Patch, Tile};
use crate::block::{CompiledTemplate, LoweringTemplate};
use crate::signature::{Connectivity, LayerSchedule};

/// One cap uses its own frame. Opposed caps share a bisector and turn
/// the second half of the patch through 180 degrees.
fn scheduled_tile(face: &Face, opposed: bool, tile: &Tile, k: i32) -> Tile {
    let m = tile.measure_qubit();
    let center = face.to_canonical(m);
    let d = face.d;
    let reflected = opposed && center.x < d;
    let (h, y) = if reflected {
        (-center.x / 2, d - center.y / 2)
    } else {
        (center.x / 2 - d, center.y / 2)
    };
    if !opposed && h < -5 {
        return tile.clone();
    }
    let first = face.canonical_delta(IVec2::new(-1, 1));
    let clock = Round { d, k, reflected };
    let b = face.basis(tile.basis());
    let mut slots = [None; SLOTS];
    for &q in tile.data_slots().iter().flatten() {
        let delta = face.canonical_delta(q - m);
        let slot = if opposed {
            clock.opposed(h, y, b, if reflected { -delta } else { delta })
        } else {
            let Some(slot) = clock.single(h, y, b, delta, first) else {
                return tile.clone();
            };
            slot
        };
        debug_assert!(slots[slot].is_none());
        slots[slot] = Some(q);
    }
    Tile::new(tile.basis(), m, slots)
}

pub(in crate::block::fixed_bulk) fn cube(
    kind: CubeKind,
    conn: Connectivity,
    d: u32,
    caps: Connectivity,
) -> Result<CompiledTemplate, CompileError> {
    let (regular, mut init, mut meas) =
        build_cube_patch(kind, conn, d, LayerSchedule::SpatialY(caps));
    // Every cube shares the moving seam's explicit round boundaries.
    let mut chunks = Vec::with_capacity(d as usize);
    let mut measurements = crate::FxMap::default();
    let selected = if let Some(dir) = caps.spatial_pipes().next() {
        let face = Face::new(dir, kind.z(), d);
        let opposed = caps.has_pipe(dir.negate());
        // The caps own their seam column. The adjacent host data column
        // remains in the patch, including its terminal readout.
        let cube_owns = |q: IVec2| {
            let x = face.to_canonical(q).x;
            x < 2 * face.d && (!opposed || x > 0)
        };
        let regular = Patch::from_sorted_tiles(
            regular
                .tiles()
                .iter()
                .filter(|tile| cube_owns(tile.measure_qubit()))
                .cloned()
                .collect(),
        );
        init.retain(|&q, _| cube_owns(q));
        meas.retain(|&q, _| cube_owns(q));

        let patch = |k| {
            Patch::from_sorted_tiles(
                regular
                    .tiles()
                    .iter()
                    .map(|tile| scheduled_tile(&face, opposed, tile, k))
                    .collect(),
            )
        };
        for k in (1..=face.d).rev() {
            let (chunk, ids) = make_indexed_surface_code_chunk(
                &patch(k),
                (k == face.d).then_some(&init),
                (k == 1).then_some(&meas),
            )?;
            if k == face.d || k == 1 {
                measurements.insert(chunks.len(), ids);
            }
            chunks.push(ChunkOrLoop::Single(Box::new(chunk)));
        }
        let mut selected = build_gateway_from_patch(kind, conn, d, &regular);
        selected.retain_qubits(cube_owns);
        selected
    } else {
        let cube = make_surface_code_cube_chunks(&regular, Some(&init), &meas)?;
        let (first, first_ids) = cube.init.expect("cube initialization was requested");
        measurements.insert(0, first_ids);
        chunks.push(ChunkOrLoop::Single(Box::new(first)));
        chunks.extend((2..d).map(|_| ChunkOrLoop::Single(Box::new(cube.bulk.clone()))));
        measurements.insert(chunks.len(), cube.meas_ids);
        chunks.push(ChunkOrLoop::Single(Box::new(cube.meas)));
        build_gateway_from_patch(kind, conn, d, &regular)
    };
    let gateway =
        resolve_gateway_measurements_at(selected, &chunks, chunks.len() - 1, measurements, |key| {
            cube_operator_faces(kind, d, key)
        });
    Ok(Arc::new(LoweringTemplate::from_chunks(chunks, gateway)?))
}
