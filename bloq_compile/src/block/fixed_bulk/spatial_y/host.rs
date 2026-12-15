//! A straight chain shares a single five-slot clock across its cube seams.
use std::sync::Arc;

use bloq_circuit::ChunkOrLoop;
use bloq_graph::{Basis, CubeKind};
use glam::IVec2;

use super::super::build_cube_patch;
use super::super::observable::{
    build_gateway_from_patch, cube_operator_faces, resolve_gateway_measurements_at,
};
use super::super::utils::{make_surface_code_chunk, make_surface_code_cube_chunks};
use super::geometry::Face;
use super::{
    SLOTS,
    schedule::{self, Round},
};
use crate::CompileError;
use crate::block::patch::{Patch, Tile};
use crate::block::{CompiledTemplate, LoweringTemplate};
use crate::signature::{Connectivity, LayerSchedule, SpatialYChain};

/// Neighboring cube origins are d+1 data columns apart. That pitch is
/// even, so their checkerboards agree. Only the cubes at a capped end
/// and the first column across a join need a non-bulk clock.
struct Sweep {
    face: Face,
    primary: bool,
    opposite: bool,
    join: bool,
    opposed: bool,
}

impl Sweep {
    fn new(chain: SpatialYChain, kind: CubeKind, d: u32) -> Self {
        let primary = chain
            .ends
            .spatial_pipes()
            .next()
            .expect("a capped chain has an end");
        Self {
            face: Face::new(primary, kind.z(), d),
            primary: chain.local.has_pipe(primary),
            opposite: chain.local.has_pipe(primary.negate()),
            join: chain.at_join,
            opposed: chain.ends.has_pipe(primary.negate()),
        }
    }

    fn tile(&self, tile: &Tile, k: i32) -> Tile {
        let m = tile.measure_qubit();
        let center = self.face.to_canonical(m);
        let d = self.face.d;
        let x = center.x / 2;
        let b = self.face.basis(tile.basis());
        // Opposed caps on one cube meet at its bisector. On separate
        // cubes the reverse clock ends at the first join from that cap.
        let pair = self.primary && self.opposite;
        let reflected = self.opposite && (!pair || 2 * x < d);
        let h = if reflected { -x } else { x - d };
        let y = if reflected {
            d - center.y / 2
        } else {
            center.y / 2
        };
        let clock = Round {
            d,
            k,
            reflected: pair && reflected,
        };
        let mut slots = [None; SLOTS];
        for &q in tile.data_slots().iter().flatten() {
            let delta = self.face.to_canonical(q) - center;
            let slot = if self.opposite && !pair && x >= d - 1 {
                schedule::join(x - d, b, delta)
            } else if self.opposed && self.join && x == 0 {
                schedule::join(1, b, delta)
            } else if self.primary || self.opposite {
                clock.host(h, y, b, if reflected { -delta } else { delta }, pair)
            } else if !self.opposed && self.face.temporal == Basis::Z {
                schedule::continuation(b, delta, self.join && x == d)
            } else {
                schedule::bulk(b, delta)
            };
            debug_assert!(slots[slot].is_none());
            slots[slot] = Some(q);
        }
        Tile::new(tile.basis(), m, slots)
    }
}

pub(in crate::block::fixed_bulk) fn cube(
    kind: CubeKind,
    conn: Connectivity,
    d: u32,
    chain: SpatialYChain,
) -> Result<CompiledTemplate, CompileError> {
    let sweep = Sweep::new(chain, kind, d);
    let (regular, mut init, mut meas) = build_cube_patch(kind, conn, d, LayerSchedule::Padded);
    // The caps own their seam column. The adjacent host data column
    // remains in the patch, including its terminal readout.
    let cube_owns = |q: IVec2| {
        let x = sweep.face.to_canonical(q).x;
        (!sweep.primary || x < 2 * sweep.face.d) && (!sweep.opposite || x > 0)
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
                .map(|tile| sweep.tile(tile, k))
                .collect(),
        )
    };
    // Interior cubes have identical bulk rounds. The moving end checks
    // still need one explicit word per round to meet the cap at each tick.
    let stationary = chain.local.is_isolated();
    let mut chunks = Vec::with_capacity(d as usize);
    let first = make_surface_code_cube_chunks(&patch(d as i32), Some(&init), &meas)?;
    let (initial, first_ids) = first.init.expect("init map supplied");
    chunks.push(ChunkOrLoop::Single(Box::new(initial)));
    for k in (2..d as i32).rev() {
        let bulk = if stationary {
            first.bulk.clone()
        } else {
            make_surface_code_chunk(&patch(k), None, None)?
        };
        chunks.push(ChunkOrLoop::Single(Box::new(bulk)));
    }
    let (readout, readout_ids) = if stationary {
        (first.meas, first.meas_ids)
    } else {
        let last_round = make_surface_code_cube_chunks(&patch(1), None, &meas)?;
        (last_round.meas, last_round.meas_ids)
    };
    let last = chunks.len();
    chunks.push(ChunkOrLoop::Single(Box::new(readout)));
    let mut selected = build_gateway_from_patch(kind, conn, d, &regular);
    selected.retain_qubits(cube_owns);
    let gateway = resolve_gateway_measurements_at(
        selected,
        &chunks,
        last,
        [(0, first_ids), (last, readout_ids)].into_iter().collect(),
        |key| cube_operator_faces(kind, d, key),
    );
    Ok(Arc::new(LoweringTemplate::from_chunks(chunks, gateway)?))
}
