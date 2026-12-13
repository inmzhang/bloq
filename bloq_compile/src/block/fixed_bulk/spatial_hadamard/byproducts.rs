//! Resolve parity-meter byproducts while the compiler still has the full wall schedule.
//! Each template sees the same corrected records, even when it only aliases a readout.

use bloq_circuit::{Op, Pauli, checked_translate_coordinate};
use glam::IVec2;

use super::super::byproducts::{self, Frames, toggle};
use super::{Extraction, Member, Pipe, Templates, WallCheck};
use crate::block::CompiledTemplate;
use crate::{CompileError, FxSet};

pub(super) fn resolve(
    compiled: &mut Templates,
    blocks: &[Member<'_>],
    pipes: &[Pipe],
    walls: &[WallCheck],
    times: &[usize],
) -> Result<(), CompileError> {
    if walls.is_empty() {
        return Ok(());
    }
    // Introduce each factor immediately after its own data visit. Different
    // links can affect the same data. Only one pipe may update that live qubit.
    let mut seeds = vec![Vec::new(); super::SLOTS];
    let mut owned = vec![Vec::new(); pipes.len()];
    let mut assigned = FxSet::default();
    for wall in walls {
        if wall.extraction != Extraction::ParityMeter {
            continue;
        }
        for (i, arm) in wall.arms.iter().enumerate() {
            for link in wall.links.iter().filter(|m| m.byproduct & (1 << i) != 0) {
                for (&q, &event) in arm.data.iter().zip(&arm.events) {
                    seeds[times[event]].push((q, link.site, Pauli::from(arm.basis)));
                    if assigned.insert(q) {
                        owned[wall.owner].push(q);
                    }
                }
            }
        }
    }
    if assigned.is_empty() {
        return Ok(());
    }
    // All rounds have identical two-qubit gates. Use the actual first round,
    // skipping preparation, so the propagation and the emitted clock agree.
    let members = blocks
        .iter()
        .zip(&compiled.blocks)
        .map(|(member, template)| (member.origin, template))
        .chain(
            pipes
                .iter()
                .zip(&compiled.pipes)
                .map(|(p, (_, t))| (p.origin, t)),
        );
    let mut layers = vec![Vec::new(); super::SLOTS];
    for (origin, template) in members {
        let circuit = &template.program_template.circuit;
        let ops = circuit
            .body(circuit.entry_body())
            .expect("entry body")
            .ops();
        for (layer, ops) in layers
            .iter_mut()
            .zip(ops.split(|op| matches!(op, Op::Tick)).skip(1))
        {
            layer.push((origin, ops));
        }
    }
    let mut frames = Frames::default();
    for (layer, seeds) in layers.into_iter().zip(seeds) {
        for (origin, ops) in layer {
            for op in ops {
                let Op::Gate { gate, qubits } = op else {
                    unreachable!("wall interaction slot")
                };
                for &[a, b] in qubits.as_chunks::<2>().0 {
                    let a = checked_translate_coordinate(a, origin)?;
                    let b = checked_translate_coordinate(b, origin)?;
                    byproducts::couple(&mut frames, *gate, a, b);
                }
            }
        }
        for (target, link, pauli) in seeds {
            toggle(&mut frames, target, link, pauli);
        }
    }
    for (block, template) in blocks.iter().zip(&mut compiled.blocks) {
        lower(template, block.origin, &frames, &[])?;
    }
    for ((pipe, (_, template)), data) in pipes.iter().zip(&mut compiled.pipes).zip(owned) {
        lower(template, pipe.origin, &frames, &data)?;
    }
    Ok(())
}

fn lower(
    template: &mut CompiledTemplate,
    origin: IVec2,
    frames: &Frames,
    owned: &[IVec2],
) -> Result<(), CompileError> {
    // A cube with no affected readout keeps the shared cache entry.
    // Pipes can also own corrections on live, unmeasured data.
    let records = template.program_template.circuit.meas_registry().records();
    if owned.is_empty()
        && records.iter().all(|record| {
            record
                .qubit
                .checked_add(origin)
                .is_some_and(|q| !frames.contains_key(&q))
        })
    {
        return Ok(());
    }
    byproducts::lower(template, origin, std::iter::repeat((frames, owned)))
}
