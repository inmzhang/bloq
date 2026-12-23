//! Every cube in a capped component uses the same five coupling slots.
use std::sync::Arc;

use bloq_circuit::ChunkOrLoop;
use bloq_graph::{Basis, CubeKind, Direction, Pauli};
use glam::IVec2;
use smallvec::SmallVec;

use super::super::build_cube_patch;
use super::super::grid::PatchData;
use super::super::observable::{
    MEAS_CHUNK, SelectedChunkMeasurements, SelectedGateway, build_gateway_from_patch,
    cube_operator_faces, resolve_gateway_measurements_at,
};
use super::super::utils::{make_indexed_surface_code_chunk, make_surface_code_cube_chunks};
use super::SLOTS;
use super::geometry::Face;
use super::schedule::{HostClock, Rim, corner};
use crate::CompileError;
use crate::block::LocalStabilizer;
use crate::block::patch::{Patch, Tile};
use crate::block::{CompiledTemplate, LoweringTemplate};
use crate::signature::{Connectivity, LayerSchedule, SpatialYHost};

/// Schedule the tile in the cap's local frame. Outside its rim, leave
/// the tile to the next cap or to the component's ordinary clock.
fn scheduled_tile(face: &Face, clock: HostClock, tile: &Tile, k: i32) -> Option<Tile> {
    let m = tile.measure_qubit();
    let center = face.to_canonical(m);
    let d = face.d;
    let h = center.x / 2 - d;
    let y = center.y / 2;
    let word = clock.slots(d, k, h, y)?;
    let mut slots = [None; SLOTS];
    for &q in tile.data_slots().iter().flatten() {
        let slot = word[corner(face.canonical_delta(q - m))];
        debug_assert!(slots[slot].is_none());
        slots[slot] = Some(q);
    }
    Some(Tile::new(tile.basis(), m, slots))
}

/// Choose both host strings on the closing face, where the reversed
/// interface is fully populated. The cap gateways supply the two ends.
fn opposed_gateway(face: &Face, conn: Connectivity, patch: &Patch) -> SelectedGateway {
    let mut selected = SelectedGateway::default();
    let d = face.d;
    let center = IVec2::splat(d);
    let row = (0..d).map(|x| center + (2 * x + 1 - d) * face.normal + (d - 1) * face.tangent);
    let checks = patch
        .tiles()
        .iter()
        .filter(|tile| tile.basis() != face.temporal)
        .map(Tile::measure_qubit);
    for (basis, qubits) in [
        (face.temporal, row.collect()),
        (face.temporal.flip(), checks.collect()),
    ] {
        selected.insert(
            LocalStabilizer::new(Pauli::from(basis), conn),
            vec![SelectedChunkMeasurements {
                chunk_index: MEAS_CHUNK,
                qubits,
            }],
        );
    }
    selected
}

/// Use one padded clock throughout the component. Reflect the dual
/// patch in y to preserve both the checkerboard and the quadrant ties.
fn junction_patch(kind: CubeKind, conn: Connectivity, d: u32) -> PatchData {
    if kind.z() == Basis::X {
        return build_cube_patch(kind, conn, d, LayerSchedule::Padded);
    }
    let dual = CubeKind::try_from(kind.bases().map(Basis::flip)).expect("dual cube");
    let arms = conn.pipe_dirs().fold(Connectivity::ISOLATED, |mask, dir| {
        mask.with_pipe(if matches!(dir, Direction::YPLUS | Direction::YMINUS) {
            dir.negate()
        } else {
            dir
        })
    });
    let (patch, init, meas) = build_cube_patch(dual, arms, d, LayerSchedule::Padded);
    let reflect = |q: IVec2| IVec2::new(q.x, 2 * d as i32 - q.y);
    let mut tiles: Vec<_> = patch
        .tiles()
        .iter()
        .map(|tile| {
            let slots = tile.data_slots().iter().map(|slot| slot.map(reflect));
            Tile::new(tile.basis().flip(), reflect(tile.measure_qubit()), slots)
        })
        .collect();
    tiles.sort_unstable();
    let data = |(q, b): (_, Basis)| (reflect(q), b.flip());
    (
        Patch::from_sorted_tiles(tiles),
        init.into_iter().map(data).collect(),
        meas.into_iter().map(data).collect(),
    )
}

pub(in crate::block::fixed_bulk) fn cube(
    kind: CubeKind,
    conn: Connectivity,
    d: u32,
    caps: Connectivity,
) -> Result<CompiledTemplate, CompileError> {
    let host = SpatialYHost::new(kind, conn, caps);
    let (regular, mut init, mut meas) = if host.junction {
        junction_patch(kind, conn, d)
    } else {
        build_cube_patch(kind, conn, d, LayerSchedule::Padded)
    };
    // Only consecutive rounds on exactly the same clock may share a body.
    let mut chunks;
    let mut measurements = crate::FxMap::default();
    let mut clocks: SmallVec<[_; 2]> = caps
        .spatial_pipes()
        .map(|dir| {
            let face = Face::new(dir, kind.z(), d);
            let clock = if host.junction {
                HostClock::Junction(Rim::new(face, conn))
            } else if host.opposed() {
                HostClock::Opposed
            } else {
                HostClock::Single
            };
            (face, clock)
        })
        .collect();
    // Opposing junction rims overlap at small distances. Give the
    // reversed sweep priority there. On a bend the second arm wins.
    if let [(a, HostClock::Junction(rim)), (b, _)] = clocks.as_slice()
        && (a.normal != -b.normal || !rim.reverse())
    {
        clocks.reverse();
    }
    let selected = if let Some((face, _)) = clocks.first() {
        let cube_owns = |q: IVec2| clocks.iter().all(|(f, _)| f.to_canonical(q).x < 2 * f.d);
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
                    .map(|tile| {
                        clocks
                            .iter()
                            .find_map(|(f, clock)| scheduled_tile(f, *clock, tile, k))
                            .unwrap_or_else(|| tile.clone())
                    })
                    .collect(),
            )
        };
        let (first, init_ids) = make_indexed_surface_code_chunk(&patch(face.d), Some(&init), None)?;
        measurements.insert(0, init_ids);
        chunks = vec![ChunkOrLoop::Single(Box::new(first))];
        let mut bulk = (2..face.d).rev().map(patch).peekable();
        while let Some(round) = bulk.next() {
            let mut repetitions = 1;
            while bulk.next_if_eq(&round).is_some() {
                repetitions += 1;
            }
            let (chunk, _) = make_indexed_surface_code_chunk(&round, None, None)?;
            chunks.push(ChunkOrLoop::Loop {
                body: vec![chunk],
                repetitions,
            });
        }
        let (last, meas_ids) = make_indexed_surface_code_chunk(&patch(1), None, Some(&meas))?;
        measurements.insert(chunks.len(), meas_ids);
        chunks.push(ChunkOrLoop::Single(Box::new(last)));
        if host.closed_memory() {
            opposed_gateway(face, conn, &regular)
        } else {
            let mut selected = build_gateway_from_patch(kind, conn, d, &regular);
            selected.retain_qubits(cube_owns);
            selected
        }
    } else {
        let cube = make_surface_code_cube_chunks(&regular, Some(&init), &meas)?;
        let (first, first_ids) = cube.init.expect("cube initialization was requested");
        measurements.insert(0, first_ids);
        chunks = super::super::syndrome_chunks(d, first, || Ok(cube.bulk), cube.meas)?;
        measurements.insert(chunks.len() - 1, cube.meas_ids);
        build_gateway_from_patch(kind, conn, d, &regular)
    };
    let gateway =
        resolve_gateway_measurements_at(selected, &chunks, chunks.len() - 1, measurements, |key| {
            cube_operator_faces(kind, d, key)
        });
    Ok(Arc::new(LoweringTemplate::from_synchronized_chunks(
        chunks, gateway,
    )?))
}
