//! Pipelined syndrome extraction. Each round has its own local origin.
//! The seam sets the offset of the first bulk X interaction.
//! Consecutive rounds start six ticks apart, so the tail of
//! the seam overlaps the next bulk round. Measurement ids stay attached to
//! the same checks throughout retiming (including shared corner records).
use std::sync::Arc;

use bloq_circuit::{ConditionalCorrection, GateType, Op, PauliBasis};
use bloq_graph::Basis;
use glam::IVec2;

use super::mixed_seam::{LINK, TwoArmCheck};
use crate::FxMap;
use crate::block::{
    LoweringTemplate,
    patch::{Patch, Tile},
};

pub(super) const PERIOD: usize = 6;
// The longest local window runs from the first live seam coupling to
// the last flag uncompute. This is temporary storage before pipelining.
pub(super) const SLOTS: usize = 11;

#[derive(Clone, Copy)]
pub(super) enum Layer {
    Bulk,
    Hadamard,
    SpatialY,
}

impl Layer {
    pub(super) const fn offset(self) -> usize {
        match self {
            Self::Bulk => 0,
            Self::Hadamard => 1,
            Self::SpatialY => 2,
        }
    }

    fn depth(self) -> usize {
        match self {
            Self::Bulk => PERIOD,
            Self::Hadamard | Self::SpatialY => 9 + self.offset(),
        }
    }
}

/// The first pair for X is (--, ++), the first pair for Z is (-+, +-).
/// The remaining pair uses the other diagonal. On either diagonal the
/// negative-x corner comes first except on the opening Z pair.
pub(super) fn bulk(b: Basis, delta: IVec2) -> usize {
    let z = b == Basis::Z;
    let off = (delta.x > 0) != (delta.y > 0);
    2 * usize::from(z) + 2 * usize::from(off != z) + usize::from((delta.x > 0) ^ (z && off))
}

pub(super) fn map_patch(p: &Patch, slot: impl Fn(Basis, IVec2) -> usize) -> Patch {
    Patch::from_sorted_tiles(
        p.tiles()
            .iter()
            .map(|t| {
                let mut slots = [None; SLOTS];
                let m = t.measure_qubit();
                for &q in t.data_slots().iter().flatten() {
                    slots[slot(t.basis(), q - m)] = Some(q);
                }
                Tile::new(t.basis(), m, slots)
            })
            .collect(),
    )
}

/// A two-arm check with consecutive, staggered fanouts. The early arm
/// starts the protected cat and the late arm carries its syndrome.
#[derive(Clone, Copy)]
pub(super) struct Seam {
    pub(super) early: usize,
}

impl Seam {
    pub(super) fn reset(self, kind: TwoArmCheck, wire: usize) -> Basis {
        match kind {
            TwoArmCheck::FlaggedCat if wire == self.early => Basis::X,
            TwoArmCheck::FlaggedCat => Basis::Z,
            TwoArmCheck::ParityMeter => kind.reset_basis(wire),
        }
    }

    pub(super) fn data(self, kind: TwoArmCheck, arm: usize, south: bool) -> usize {
        let delay = usize::from(arm != self.early);
        delay
            + match kind {
                TwoArmCheck::FlaggedCat => 6 - usize::from(!south),
                TwoArmCheck::ParityMeter => 4 + usize::from(!south),
            }
    }

    /// The protected cat travels from a to b. Uncomputing a and the
    /// link leaves two deterministic Z flags and the X syndrome on b.
    pub(super) fn gates(self, kind: TwoArmCheck, start: usize) -> Vec<(usize, usize, usize)> {
        let a = self.early;
        let b = 1 - a;
        match kind {
            TwoArmCheck::FlaggedCat => vec![
                (start, a, LINK),
                (start + 1, LINK, b),
                (start + 3, LINK, a),
                (start + 4, b, LINK),
            ],
            TwoArmCheck::ParityMeter => vec![(start, a, LINK), (start + 1, b, LINK)],
        }
    }

    /// The cap needs two lead-in slots before the standard bulk. Its
    /// meter fires two slots earlier than the traveling cat.
    pub(super) fn cap_gates(
        self,
        kind: TwoArmCheck,
        wires: [IVec2; 3],
        round: &mut Round,
    ) -> Vec<(usize, usize, usize)> {
        let a = wires[self.early];
        let b = wires[1 - self.early];
        let link = wires[LINK];
        let start = Layer::SpatialY.offset()
            + match kind {
                TwoArmCheck::FlaggedCat => 4,
                TwoArmCheck::ParityMeter => 2,
            };
        let protected = matches!(kind, TwoArmCheck::FlaggedCat);
        round.ancilla(link, start, start + if protected { 4 } else { 1 });
        round
            .feedback
            .insert(link, if protected { link } else { b });
        round.ancilla(a, start, start + 3);
        round.ancilla(b, start + 1, start + 4);
        self.gates(kind, start)
    }
}

#[derive(Default)]
pub(super) struct Round {
    // Inclusive first and last interaction on each non-bulk ancilla.
    pub(super) bounds: FxMap<IVec2, (usize, usize)>,
    pub(super) dual: bool,
    // Link -> qubit to flip in the X frame on a negative Z readout.
    // A self-edge marks a deterministic flag reused in the next round.
    pub(super) feedback: FxMap<IVec2, IVec2>,
}

impl Round {
    pub(super) fn record(&mut self, q: IVec2, slot: usize) {
        let (start, end) = self.bounds.entry(q).or_insert((slot, slot));
        *start = (*start).min(slot);
        *end = (*end).max(slot);
    }

    pub(super) fn ancilla(&mut self, q: IVec2, start: usize, end: usize) {
        self.bounds.insert(q, (start, end));
    }
}

/// Interleave the unrolled rounds after flow stitching. A meter's Z
/// result aligns the late arm with the early one before its first gate.
/// The protected link is reset in the frame between consecutive uses.
pub(super) fn pipeline(template: &mut LoweringTemplate, layer: Layer, rounds: &[Round]) {
    let circuit = &mut Arc::make_mut(&mut template.program_template).circuit;
    let ops = circuit
        .body_mut(circuit.entry_body())
        .expect("entry body")
        .ops_mut();

    let src = std::mem::take(ops);
    let moments: Vec<_> = src.split(|op| matches!(op, Op::Tick)).collect();
    let (cycles, tail) = moments.as_chunks::<{ SLOTS + 2 }>();
    assert!(tail.is_empty());
    let n = cycles.len();
    let shift = layer.offset();
    let last = PERIOD * (n - 1) + layer.depth() + 1;
    let mut dst = vec![Vec::new(); last + 1];
    let plain = Round::default();
    let mut previous = &plain;
    for (i, cycle) in cycles.iter().enumerate() {
        let round = match rounds {
            [] => &plain,
            [one] => one,
            _ => &rounds[i],
        };
        let start = PERIOD * i;
        for (j, tick) in cycle[1..=SLOTS].iter().enumerate() {
            if !tick.is_empty() {
                dst[start + 1 + j].extend_from_slice(tick);
            }
        }
        for op in cycle[0] {
            let Op::Gate { gate, qubits } = op else {
                unreachable!()
            };
            for &q in qubits {
                if previous.feedback.get(&q) == Some(&q) {
                    continue;
                }
                let t = if let Some(&(first, _)) = round.bounds.get(&q) {
                    start + first
                } else if q.x % 2 == 0 {
                    start + shift + 2 * usize::from((*gate == GateType::RZ) != round.dual)
                } else {
                    0
                };
                dst[t].push(Op::Gate {
                    gate: *gate,
                    qubits: vec![q],
                });
            }
        }
        for op in cycle[SLOTS + 1] {
            let Op::Measure {
                basis,
                qubits,
                measurements,
                flip_probability,
            } = op
            else {
                unreachable!()
            };
            for (&q, &id) in qubits.iter().zip(measurements) {
                let t = if let Some(&(_, end)) = round.bounds.get(&q) {
                    start + end + 2
                } else if q.x % 2 == 0 {
                    start + shift + 5 + 2 * usize::from((*basis == PauliBasis::Z) != round.dual)
                } else if *basis == PauliBasis::Y {
                    // Retire only after both CSS columns have finished.
                    // The last coupling alternates with the tip color.
                    start + 9 + usize::from((n - i) % 2 == 1)
                } else {
                    last
                };
                dst[t].push(Op::Measure {
                    basis: *basis,
                    qubits: vec![q],
                    measurements: vec![id],
                    flip_probability: *flip_probability,
                });
                if let Some(&target) = round.feedback.get(&q)
                    && (target != q || i + 1 < n)
                {
                    dst[t].push(Op::ConditionalPauli(vec![ConditionalCorrection {
                        control: id,
                        target,
                        pauli: PauliBasis::X,
                    }]));
                }
            }
        }
        previous = round;
    }
    for (i, tick) in dst.into_iter().enumerate() {
        if i > 0 {
            ops.push(Op::Tick);
        }
        ops.extend(tick);
    }
}
