//! Syndrome extraction around a dislocation retiring the shared seam.
//! The canonical coordinates describe an east-facing cap, including its
//! neighbouring cube. The cap owns the extension and the two check columns
//! flanking the seam.
mod adjoint;
mod geometry;
mod host;
mod relation;
mod schedule;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::sync::Arc;

use bloq_circuit::{Chunk, ChunkOrLoop, CoordCircuit, Flow, GateType, PauliBasis, PauliMap};
use bloq_graph::{Basis, CancellationToken, Direction, Pauli};
use glam::IVec2;

use super::byproducts::{self, Frames};
use super::mixed_seam::{Extraction, LINK, SLOTS, controlled_pauli};
use super::utils::reset_gate;
use crate::CompileError;
use crate::block::gateway::{ChunkMeasurements, GatewayEntry, LocalStabilizer, ObservableGateway};
use crate::block::measurements::MeasurementIndex;
use crate::block::{CompiledTemplate, LoweringTemplate};
use crate::signature::{Connectivity, SpatialYHost};
use geometry::{Check, Face, Point, checker, data};
use relation::{Parity, Relations};

pub(super) use host::cube;

pub(super) fn compile(
    dir: Direction,
    temporal: Basis,
    distance: u32,
    host: SpatialYHost,
    width: u32,
    cancellation: Option<&CancellationToken>,
) -> Result<CompiledTemplate, CompileError> {
    let face = Face::new(dir.negate(), temporal, distance);
    let mut cap = Cap::prepare(face, width as i32, host, cancellation)?;
    let reverse = cap.reverse;
    let middle = !host.faces.has_pipe(Direction::ZPLUS) && !cap.memory;
    if reverse {
        // The source circuit shares these resets with its host. Under
        // reversal they become the closing edge readouts.
        let d = cap.face.d;
        if !cap.past {
            cap.circuit.do_gate(
                reset_gate(temporal),
                (0..d).map(|y| cap.face.local(data((d - 1, y)))),
            )?;
        }
        // A Y preparation and a Y effect differ by transposition.
        cap.gateway.negative ^= true;
    }
    for k in (1..=cap.face.d).rev() {
        cap.round(k)?;
    }
    cap.relations.check()?;
    if reverse {
        adjoint::reverse(&face, cap.finish(dir)?, middle, cancellation)
    } else {
        cap.finish(dir)
    }
}

type Syndromes = BTreeMap<Point, Parity>;
type Flags = BTreeMap<i32, Parity>;

/// Symbolic stabilizers and their physical records evolve together as k
/// descends from d to 1. A boundary bit tracks an incoming host XX pair.
struct Cap<'a> {
    face: Face,
    past: bool,
    future: bool,
    memory: bool,
    reverse: bool,
    end: i32,
    corner: Option<usize>,
    circuit: CoordCircuit,
    flows: Vec<Flow>,
    frames: Vec<(Frames, Vec<IVec2>)>,
    relations: Relations<'a>,
    boundaries: Vec<(i32, IVec2, PauliMap)>,
    previous: BTreeMap<Point, (PauliMap, Parity)>,
    previous_flags: Flags,
    gateway: Parity,
}

impl<'a> Cap<'a> {
    fn prepare(
        face: Face,
        width: i32,
        host: SpatialYHost,
        cancellation: Option<&'a CancellationToken>,
    ) -> Result<Self, CompileError> {
        let d = face.d;
        let temporal = face.temporal;
        // A connected host uses the junction sweep on straight arms too.
        let rim = schedule::Rim::new(face, host.faces);
        let reverse = if host.junction {
            rim.reverse()
        } else {
            host.opposed && face.normal.min_element() < 0
        };
        let mut past = host.faces.has_pipe(Direction::ZMINUS);
        let mut future = host.faces.has_pipe(Direction::ZPLUS);
        if reverse {
            std::mem::swap(&mut past, &mut future);
        }
        let memory = host.closed_memory();
        let end = d + width;
        let mut rel = Relations::new(cancellation);
        rel.check()?;
        let mut c = CoordCircuit::new();
        let boundaries: Vec<_> = (1..d)
            .filter(|&y| checker(d, y) == Basis::X)
            .map(|y| {
                let ends = [(d - 1, y - 1), (d - 1, y)];
                let bit = IVec2::new(end, y);
                rel.assume(
                    ends.into_iter()
                        .map(|p| (IVec2::from(p), Pauli::X))
                        .chain([(bit, Pauli::Z)]),
                );
                let op = PauliMap::from_unique_entries(
                    ends.map(|p| (face.local(data(p)), Pauli::from(temporal))),
                );
                (y, bit, op)
            })
            .collect();
        for x in d..end {
            rel.check()?;
            for y in 0..d {
                rel.assume([(IVec2::from((x, y)), Pauli::X)]);
                c.do_gate(reset_gate(temporal), [face.local(data((x, y)))])?;
            }
        }

        Ok(Self {
            face,
            past,
            future,
            memory,
            reverse,
            end,
            corner: rim.corner_slot(),
            relations: rel,
            circuit: c,
            boundaries,
            flows: Vec::new(),
            frames: Vec::new(),
            previous: BTreeMap::new(),
            previous_flags: Flags::new(),
            gateway: Parity {
                // The product of opening and pair-retirement phases
                // is (-1)^floor(d/2) in either basis. See transport.
                negative: d / 2 % 2 == 1,
                ..Parity::default()
            },
        })
    }

    fn round(&mut self, k: i32) -> Result<(), CompileError> {
        self.relations.check()?;
        let d = self.face.d;
        let checks = geometry::checks(d, k, self.end, self.corner.is_some());
        // The host emits its own checks. Their support still dephases the cap.
        let owned = &checks[checks.partition_point(|check| check.pos.0 < d)..];
        if k < d {
            self.circuit.tick();
        }
        self.couple(owned, k)?;
        let mut flags = Flags::new();
        let results = owned
            .iter()
            .map(|check| (check.pos, self.read_check(check, &mut flags)))
            .collect();
        let site = (d, k - 1);
        let q = self.face.local(data(site));
        let retired = self.circuit.measure(PauliBasis::Y, [q])[0];
        self.transport(k, retired, &results);
        self.compare(checks, k, retired, &results)?;
        self.previous_flags = flags;
        if k == d {
            self.open_boundary()?;
        }
        let p = PauliMap::from_unique_entries([(IVec2::from(site), Pauli::Y)]);
        if let Some(v) = self.relations.measure(p, Parity::record(retired))? {
            self.flows.push(v.flow(q));
        }
        self.relations.refresh()?;
        if k == 1 {
            let measured = self.read_extension()?;
            self.close_boundary(&results, &measured)?;
        }
        Ok(())
    }

    /// Reset all syndromes together, then emit exactly five coupling layers.
    fn couple(&mut self, checks: &[Check], k: i32) -> Result<(), CompileError> {
        let face = &self.face;
        let d = face.d;
        let c = &mut self.circuit;
        let front = schedule::Front::new(d, k, self.end - d);
        let mut ops = [const { Vec::new() }; SLOTS];
        let mut seeds = [const { Vec::new() }; SLOTS];
        let mut owned = Vec::new();
        for check in checks {
            self.relations.check()?;
            let (x, y) = check.pos;
            let b = checker(x, y);
            let left = IVec2::new(2 * x, 2 * y);
            if let Some(kind) = check.wall {
                let wires = [left, left + 2 * IVec2::X, data(check.pos)];
                let schedule = schedule::wall(y, kind);
                for (slot, control, target) in schedule.links {
                    ops[slot].push((GateType::CX, wires[control], wires[target]));
                }
                for wire in [LINK, 0, 1] {
                    c.do_gate(
                        reset_gate(kind.wire_basis(2, wire)),
                        [face.local(wires[wire])],
                    )?;
                }
                for (&p, &term) in &check.terms {
                    // Y at the tip is measured directly on the retiring qubit.
                    if term == Pauli::Y {
                        continue;
                    }
                    let q = data(p);
                    let arm = usize::from(p.x > x);
                    let basis = if arm == 0 { b } else { b.flip() };
                    debug_assert_eq!(term, Pauli::from(basis));
                    let slot = schedule.data[arm][usize::from(q.y < left.y)];
                    ops[slot].push((controlled_pauli(face.basis(basis)), wires[arm], q));
                    if kind == Extraction::ParityMeter && arm == 0 {
                        let target = face.local(q);
                        owned.push(target);
                        seeds[slot].push((target, face.local(wires[LINK])));
                    }
                }
            } else {
                let basis = face.basis(b);
                c.do_gate(reset_gate(basis), [face.local(left)])?;
                let mut word = front.css(x - d, y);
                if (x, y) == (d, 0)
                    && let Some(slot) = self.corner
                {
                    word[2] = slot;
                }
                for (&p, _) in &check.terms {
                    let q = data(p);
                    let slot = word[schedule::corner(q - left)];
                    let (ctrl, targ) = match basis {
                        Basis::X => (left, q),
                        Basis::Z => (q, left),
                    };
                    ops[slot].push((GateType::CX, ctrl, targ));
                }
            }
        }
        c.tick();
        // The left arm leaves a Pauli after each visit. Opposite-basis
        // checks on the straight host cross both contacts in the same
        // order, so the two contributions to their readouts cancel.
        let mut frames = Frames::default();
        for (layer, seeds) in ops.into_iter().zip(seeds) {
            for (gate, a, b) in layer {
                let (a, b) = (face.local(a), face.local(b));
                c.do_gate(gate, [a, b])?;
                byproducts::couple(&mut frames, gate, a, b);
            }
            for (target, link) in seeds {
                byproducts::toggle(&mut frames, target, link, face.temporal.into());
            }
            c.tick();
        }
        self.frames.push((frames, owned));
        Ok(())
    }

    fn read_check(&mut self, check: &Check, flags: &mut Flags) -> Parity {
        let (x, y) = check.pos;
        let b = checker(x, y);
        let face = &self.face;
        let c = &mut self.circuit;
        let left = IVec2::new(2 * x, 2 * y);
        let Some(kind) = check.wall else {
            return Parity::record(
                c.measure(PauliBasis::from(face.basis(b)), [face.local(left)])[0],
            );
        };
        let arms = [face.local(left), face.local(left + 2 * IVec2::X)];
        let link = face.local(data(check.pos));
        match kind {
            Extraction::ParityMeter => {
                // The two X records give the joined check. Odd link parity
                // complements the left control, leaving its known data frame.
                c.measure(PauliBasis::Z, [link]);
                let ids = c.measure(PauliBasis::X, arms);
                let mut syndrome = Parity::record(ids[0]);
                syndrome.toggle(ids[1]);
                syndrome
            }
            Extraction::FlaggedCat => {
                let id = c.measure(PauliBasis::X, [link])[0];
                for arm in arms {
                    let flag = c.measure(PauliBasis::Z, [arm])[0];
                    // Both arms visit south last, after the neighbor has
                    // crossed. Fold both flags into its next comparison.
                    flags.entry(y - 1).or_default().toggle(flag);
                    self.flows.push(Parity::record(flag).flow(arm));
                }
                Parity::record(id)
            }
        }
    }

    /// Sweep Z_L onto the seam with the opening Z checks. From y_rx up
    /// the initialized Xs turn Z into Y, cancelled by retiring MYs. Below,
    /// each seam X pair turns ZZ into -YY and leaves XX on the host, closed
    /// by the last mixed check and its two Z records in close_boundary.
    /// The opening phase (-1)^(floor(d/2) - y_rx/2) and y_rx/2 minus signs give
    /// (-1)^floor(d/2). Duality flips d+1 Ys, leaving the sign unchanged.
    fn transport(&mut self, k: i32, retired: u32, results: &Syndromes) {
        let d = self.face.d;
        let y = k - 1;
        self.gateway.toggle(retired);
        if self.memory {
            // Sweep the vertical parity to the closing face. At each
            // even row the last Z check before retirement carries it.
            if y % 2 == 0 {
                self.gateway.xor(&results[&(d, y)]);
            }
            return;
        }
        if k == d {
            for y in 0..=d {
                if checker(d, y) == Basis::Z
                    && let Some(syndrome) = results.get(&(d, y))
                {
                    self.gateway.xor(syndrome);
                }
            }
        }
        if y < self.face.middle_cut() && checker(d, y) == Basis::X {
            self.gateway.xor(&results[&(d, y)]);
        }
    }

    fn compare(
        &mut self,
        checks: Vec<Check>,
        k: i32,
        retired: u32,
        results: &Syndromes,
    ) -> Result<(), CompileError> {
        let d = self.face.d;
        let rel = &mut self.relations;
        let mut current = BTreeMap::new();
        for check in checks {
            let (x, y) = check.pos;
            if x < d {
                rel.dephase(&check.terms)?;
            } else {
                let mut value = results[&check.pos].clone();
                if check.wall.is_some() && y == k {
                    value.toggle(retired);
                }
                if let Some(mut result) = rel.measure(check.terms.clone(), value.clone())? {
                    // Compare successive outcomes directly when the operator
                    // survives the intervening tip retirement. This keeps a
                    // persistent data fault local in the detector model.
                    // Each extension-only X check has its own known opening sign.
                    if k == d && x > d && checker(x, y) == Basis::X {
                        result = value.clone();
                    } else if let Some((old_terms, old_value)) = self.previous.get(&check.pos)
                        && old_terms == &check.terms
                    {
                        result = value.clone();
                        result.xor(old_value);
                    }
                    if x == d
                        && let Some(flags) = self.previous_flags.get(&y)
                    {
                        result.xor(flags);
                    }
                    self.flows
                        .push(result.flow(self.face.local(IVec2::new(2 * x, 2 * y))));
                }
                current.insert(check.pos, (check.terms, value));
            }
        }
        self.previous = current;
        Ok(())
    }

    fn open_boundary(&mut self) -> Result<(), CompileError> {
        let d = self.face.d;
        for (y, bit, op) in &self.boundaries {
            if let Some(v) = self
                .relations
                .resolve(PauliMap::from_unique_entries([(*bit, Pauli::Z)]))?
            {
                let mut f = v.flow(self.face.local(IVec2::new(2 * d, 2 * y)));
                if self.past {
                    f.start = op.clone();
                }
                self.flows.push(f);
            }
        }
        Ok(())
    }

    fn read_extension(&mut self) -> Result<MeasurementIndex, CompileError> {
        let face = &self.face;
        let d = face.d;
        let rel = &mut self.relations;
        // Each surviving Z plaquette wholly inside the readout region
        // closes against its own data measurements. Use its last data
        // record as pivot in the terminal detector basis.
        let mut closures = crate::FxMap::default();
        for (terms, syndrome) in self.previous.values() {
            if terms.iter().all(|(q, &p)| q.x > d && p == Pauli::Z)
                && let Some((&last, _)) = terms.iter().next_back()
            {
                closures.insert(last, (terms, syndrome));
            }
        }
        let mut measured = MeasurementIndex::default();
        let basis = PauliBasis::from(face.basis(Basis::Z));
        for x in d + 1..self.end {
            for y in 0..d {
                let site = IVec2::new(x, y);
                let q = face.local(data(site));
                let id = self.circuit.measure(basis, [q])[0];
                measured.record(site, id);
                let p = PauliMap::from_unique_entries([(site, Pauli::Z)]);
                if let Some(mut v) = rel.measure(p, Parity::record(id))? {
                    if let Some((terms, syndrome)) = closures.get(&site) {
                        v = (*syndrome).clone();
                        for (&point, _) in terms.iter() {
                            v.toggle(measured.expect_measurement(point));
                        }
                    }
                    self.flows.push(v.flow(q));
                }
            }
        }

        Ok(measured)
    }

    fn close_boundary(
        &mut self,
        results: &Syndromes,
        measured: &MeasurementIndex,
    ) -> Result<(), CompileError> {
        let face = &self.face;
        let d = face.d;
        let future = self.future;
        let edge_readout: Vec<_> = if future {
            Vec::new()
        } else {
            (0..d)
                .map(|y| {
                    self.circuit.measure(
                        PauliBasis::from(face.temporal),
                        [face.local(data((d - 1, y)))],
                    )[0]
                })
                .collect()
        };
        for &(y, _, ref op) in &self.boundaries {
            // At k = 1 the mixed check is XXZZ. The two right-arm records
            // reduce it to the outgoing host pair, also used by the gateway.
            let mut v = results[&(d, y)].clone();
            v.toggle(measured.expect_measurement(IVec2::new(d + 1, y - 1)));
            v.toggle(measured.expect_measurement(IVec2::new(d + 1, y)));
            // The open gate uses the middle host row. The opposed
            // memory closes along the top row unless a pipe carries it on.
            if self.memory || y < self.face.middle_cut() {
                self.gateway.xor(&v);
            }
            let terms = [(d - 1, y - 1), (d - 1, y)].map(|p| (IVec2::from(p), Pauli::X));
            if self
                .relations
                .resolve(PauliMap::from_unique_entries(terms))?
                .is_none()
            {
                continue;
            }
            if let Some(flags) = self.previous_flags.get(&y) {
                v.xor(flags);
            }
            if !future {
                v.toggle(edge_readout[y as usize - 1]);
                v.toggle(edge_readout[y as usize]);
            }
            let mut f = v.flow(face.local(IVec2::new(2 * d, 2 * y)));
            if future {
                f.end = op.clone();
            }
            self.flows.push(f);
        }
        Ok(())
    }

    fn finish(self, dir: Direction) -> Result<CompiledTemplate, CompileError> {
        let mut gateway = ObservableGateway::new();
        gateway.insert(
            LocalStabilizer::new(Pauli::Y, Connectivity::ISOLATED.with_pipe(dir)),
            GatewayEntry {
                sign: self.gateway.negative,
                measurements: vec![ChunkMeasurements {
                    chunk_index: 0,
                    measurements: self.gateway.ids.into_iter().collect(),
                }],
                operator_in: PauliMap::empty(),
                operator_out: PauliMap::empty(),
            },
        );
        let mut cap = Arc::new(LoweringTemplate::from_chunks(
            vec![ChunkOrLoop::Single(Box::new(Chunk {
                circuit: self.circuit,
                flows: self.flows,
            }))],
            gateway,
        )?);
        byproducts::lower(
            &mut cap,
            IVec2::ZERO,
            self.frames
                .iter()
                .map(|(frames, owned)| (frames, owned.as_slice())),
        )?;
        Ok(cap)
    }
}
