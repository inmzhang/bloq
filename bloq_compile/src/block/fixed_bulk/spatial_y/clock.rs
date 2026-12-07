//! Align spatial Y caps and their host cube between syndrome readouts.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use batsat::{BasicCallbacks, BasicSolver, Lit, SolverInterface, lbool};
use bloq_circuit::{GateType, Op, PauliBasis};
use bloq_graph::Basis;
use glam::IVec2;

use crate::block::LoweringTemplate;
use crate::block::patch::Tile;

struct Event {
    owner: usize,
    gate: GateType,
    wires: Vec<IVec2>,
    slot: usize,
    parity_gate: bool,
}

type Wire = [i32; 2];
type Group = (usize, Wire);
pub(super) type TileSpec = (Basis, IVec2, Vec<(usize, IVec2)>);
type TileEventGroup = (Basis, IVec2, Vec<(IVec2, usize)>);

struct Clock {
    solver: BasicSolver,
    times: Vec<Vec<Lit>>,
}

impl Clock {
    fn new(events: &[Event], width: usize) -> Self {
        let mut solver = BasicSolver::new(Default::default(), BasicCallbacks::new());
        let times = events
            .iter()
            .map(|e| {
                let choices: Vec<_> = (0..width)
                    .map(|s| Lit::new(solver.new_var(lbool::from(s == e.slot), true), true))
                    .collect();
                solver.add_clause_reuse(&mut choices.clone());
                for (i, &a) in choices.iter().enumerate() {
                    for &b in &choices[..i] {
                        solver.add_clause_reuse(&mut vec![!a, !b]);
                    }
                }
                choices
            })
            .collect();
        Self { solver, times }
    }

    /// If both gates are selected, assign their relative order to `before`.
    fn order(&mut self, a: usize, b: usize, before: Lit) {
        for (left, &x) in self.times[a].iter().enumerate() {
            for (right, &y) in self.times[b].iter().enumerate() {
                let mut clause = vec![!x, !y];
                if left != right {
                    clause.push(if left < right { before } else { !before });
                }
                self.solver.add_clause_reuse(&mut clause);
            }
        }
    }

    /// Require that if `cond` is true, then gate `a` occurs strictly before gate `b`.
    fn order_if(&mut self, cond: Lit, a: usize, b: usize) {
        for (left, &x) in self.times[a].iter().enumerate() {
            for (right, &y) in self.times[b].iter().enumerate() {
                if left >= right {
                    self.solver.add_clause_reuse(&mut vec![!cond, !x, !y]);
                }
            }
        }
    }

    fn literal(&mut self) -> Lit {
        Lit::new(self.solver.new_var_default(), true)
    }
    fn require(&mut self, lit: Lit) {
        self.solver.add_clause_reuse(&mut vec![lit]);
    }
}

fn schedule(
    events: &[Event],
    width: usize,
    relax_hooks_radius: i32,
    lock_intra_mode: u8,
    preserve_pair_sweep: bool,
    preserve_arm_order: bool,
) -> Option<Vec<usize>> {
    let mut clock = Clock::new(events, width);
    let mut edges = BTreeMap::<(usize, Wire, Wire), usize>::new();
    let mut wires = BTreeMap::<Wire, Vec<usize>>::new();
    for (i, e) in events.iter().enumerate() {
        for q in &e.wires {
            wires.entry(q.to_array()).or_default().push(i);
        }
        if let [a, b] = e.wires.as_slice() {
            let [a, b] = ordered(*a, *b);
            *edges.entry((e.owner, a, b)).or_default() += 1;
        }
    }
    // Repeated edges are cat fanout/uncompute. Their odd site names
    // the shared syndrome for both even-site branches.
    let mut star = BTreeMap::<Group, Wire>::new();
    for (&(who, a, b), &n) in &edges {
        if n > 1 {
            let (link, branch) = if a[0] & 1 != 0 { (a, b) } else { (b, a) };
            star.insert((who, branch), link);
        }
    }
    // Each parity-meter CNOT joins an arm to its common link. Its
    // control commutes with the controlled data gates on the same arm.
    for event in events.iter().filter(|e| e.parity_gate) {
        star.insert(
            (event.owner, event.wires[0].to_array()),
            event.wires[1].to_array(),
        );
    }
    let mut fixed = Vec::new();
    let mut groups = BTreeMap::<Group, BTreeMap<Wire, (PauliBasis, usize)>>::new();
    let mut star_arms = BTreeMap::<Group, Vec<usize>>::new();
    for (i, e) in events.iter().enumerate() {
        let [a, b] = e.wires.as_slice() else {
            fixed.push(true);
            continue;
        };
        let [lo, hi] = ordered(*a, *b);
        let cat = e.parity_gate || edges[&(e.owner, lo, hi)] > 1;
        fixed.push(cat);
        if cat {
            continue;
        }
        let (anc, data, basis) = if a.x & 1 != 0 {
            (*b, *a, PauliBasis::Z)
        } else {
            (
                *a,
                *b,
                match e.gate {
                    GateType::CX => PauliBasis::X,
                    GateType::CZ => PauliBasis::Z,
                    GateType::CY => PauliBasis::Y,
                    _ => return None,
                },
            )
        };
        let anc_w = anc.to_array();
        if star.contains_key(&(e.owner, anc_w)) {
            star_arms.entry((e.owner, anc_w)).or_default().push(i);
        }
        let center = star.get(&(e.owner, anc_w)).copied().unwrap_or(anc_w);
        groups
            .entry((e.owner, center))
            .or_default()
            .insert(data.to_array(), (basis, i));
    }
    let mut cat_stars = BTreeMap::<Group, Vec<usize>>::new();
    for (i, &locked) in fixed.iter().enumerate() {
        if locked && let [a, b] = events[i].wires.as_slice() {
            let (link, _) = if a.x & 1 != 0 {
                (a.to_array(), b.to_array())
            } else {
                (b.to_array(), a.to_array())
            };
            cat_stars
                .entry((events[i].owner, link))
                .or_default()
                .push(i);
        }
    }
    // Each 3-ancilla wall star has 2 fanout cat gates (f0, f1) and 2 uncompute cat gates (u0, u1).
    // Allow all 4 cat gates to slide freely within 0..width while enforcing that both fanouts
    // precede both uncomputes; arm-wire ordering below enforces fanout < data < uncompute per arm.
    for ids in cat_stars.values() {
        let mut sorted = ids.clone();
        sorted.sort_by_key(|&id| events[id].slot);
        if sorted.len() == 4 {
            let [f0, f1, u0, u1] = [sorted[0], sorted[1], sorted[2], sorted[3]];
            let tr = clock.literal();
            clock.require(tr);
            for f in [f0, f1] {
                for u in [u0, u1] {
                    clock.order_if(tr, f, u);
                }
            }
        } else if !ids.iter().all(|&i| events[i].parity_gate) {
            for &id in ids {
                clock.require(*clock.times[id].get(events[id].slot)?);
            }
        }
    }
    // Prefer the canonical last data site on each arm. When the two
    // commuting arm gates swap, ReadoutFrame propagation
    // starts at the actual interaction with the designated target.
    for ids in star_arms.values() {
        if ids.len() == 2 && preserve_arm_order {
            let mut sorted = ids.clone();
            sorted.sort_by_key(|&id| events[id].slot);
            let tr = clock.literal();
            clock.require(tr);
            clock.order_if(tr, sorted[0], sorted[1]);
        }
    }
    let interface: Vec<_> = wires
        .iter()
        .filter_map(|(wire, ids)| {
            ids.iter()
                .any(|&i| events[i].owner != events[ids[0]].owner)
                .then_some(IVec2::from_array(*wire))
        })
        .collect();
    let radius: Vec<_> = events
        .iter()
        .map(|e| {
            e.wires
                .iter()
                .flat_map(|q| interface.iter().map(|p| (*p - *q).abs().max_element()))
                .min()
                .unwrap_or(i32::MAX)
        })
        .collect();
    // Preserve 4-body hook orientation on non-star plaquettes outside relax_hooks_radius,
    // and always forbid diagonal hooks on every 4-body non-star plaquette.
    for (key, a) in &groups {
        if a.len() == 4 && !cat_stars.contains_key(key) {
            let mut ids: Vec<usize> = a.values().map(|&(_, id)| id).collect();
            let min_r = ids.iter().map(|&id| radius[id]).min().unwrap_or(i32::MAX);
            if relax_hooks_radius < i32::MAX && min_r >= relax_hooks_radius {
                ids.sort_by_key(|&id| events[id].slot);
                let forward = clock.literal();
                for &u in &ids[..2] {
                    for &v in &ids[2..] {
                        clock.order(u, v, forward);
                    }
                }
                if preserve_pair_sweep {
                    // Determine whether the first pair shares y (HOR) or x (VERT).
                    let data_pos = |id: usize| {
                        let e = &events[id];
                        if e.wires[0].x & 1 != 0 {
                            e.wires[0]
                        } else {
                            e.wires[1]
                        }
                    };
                    let is_hor = data_pos(ids[0]).y == data_pos(ids[1]).y;
                    if is_hor {
                        // HOR: preserve top/bottom pair sweep (forward), allow left/right flex.
                        clock.require(forward);
                    } else {
                        // VERT: preserve top/bottom sweep inside each column, allow left/right flex.
                        let tr = clock.literal();
                        clock.require(tr);
                        clock.order_if(tr, ids[0], ids[1]);
                        clock.order_if(tr, ids[2], ids[3]);
                    }
                }
            } else {
                // Sort by (y, x): [BL, BR, TL, TR] -> hor pairs ({0,1},{2,3}), vert pairs ({0,2},{1,3}).
                let mut corners: Vec<(Wire, usize)> =
                    a.iter().map(|(&w, &(_, id))| (w, id)).collect();
                corners.sort_by_key(|&(w, _)| (w[1], w[0]));
                let [bl, br, tl, tr] = [corners[0].1, corners[1].1, corners[2].1, corners[3].1];
                let h_fwd = clock.literal();
                let h_rev = clock.literal();
                let v_fwd = clock.literal();
                let v_rev = clock.literal();
                clock
                    .solver
                    .add_clause_reuse(&mut vec![h_fwd, h_rev, v_fwd, v_rev]);
                for (cond, first, second) in [
                    (h_fwd, [bl, br], [tl, tr]),
                    (h_rev, [tl, tr], [bl, br]),
                    (v_fwd, [bl, tl], [br, tr]),
                    (v_rev, [br, tr], [bl, tl]),
                ] {
                    for u in first {
                        for v in second {
                            clock.order_if(cond, u, v);
                        }
                    }
                }
            }
        }
    }
    for list in wires.values() {
        for (j, &a) in list.iter().enumerate() {
            for &b in &list[..j] {
                if fixed[a] && fixed[b] {
                    for k in 0..width {
                        clock
                            .solver
                            .add_clause_reuse(&mut vec![!clock.times[a][k], !clock.times[b][k]]);
                    }
                } else if (fixed[a] && !events[a].parity_gate)
                    || (fixed[b] && !events[b].parity_gate)
                {
                    let order = clock.literal();
                    clock.require(if events[a].slot < events[b].slot {
                        order
                    } else {
                        !order
                    });
                    clock.order(a, b, order);
                } else {
                    for k in 0..width {
                        clock
                            .solver
                            .add_clause_reuse(&mut vec![!clock.times[a][k], !clock.times[b][k]]);
                    }
                }
            }
        }
    }
    // The flag parity is attached to a specific extension detector. Keep
    // its data interaction on the same side of the neighboring plaquette
    // readout as in the template, including when their controls commute.
    let arms: BTreeSet<_> = star_arms.values().flatten().copied().collect();
    for (wire, ids) in &wires {
        if wire[0] & 1 == 0 {
            continue;
        }
        for (j, &a) in ids.iter().enumerate() {
            for &b in &ids[..j] {
                if events[a].owner == events[b].owner
                    && !fixed[a]
                    && !fixed[b]
                    && arms.contains(&a) != arms.contains(&b)
                    && events[a].slot != events[b].slot
                {
                    let before = clock.literal();
                    clock.require(before);
                    let (first, last) = if events[a].slot < events[b].slot {
                        (a, b)
                    } else {
                        (b, a)
                    };
                    clock.order_if(before, first, last);
                }
            }
        }
    }
    let checks: Vec<_> = groups.into_iter().collect();
    for (i, ((owner, _), a)) in checks.iter().enumerate() {
        for ((other, _), b) in &checks[..i] {
            let pairs: Vec<_> = a
                .iter()
                .filter_map(|(q, (p, i))| {
                    let (r, j) = b.get(q)?;
                    (p != r).then_some((*i, *j))
                })
                .collect();
            if pairs.is_empty() {
                continue;
            }
            let parity = owner == other
                && pairs
                    .iter()
                    .filter(|&&(i, j)| events[i].slot < events[j].slot)
                    .count()
                    % 2
                    != 0;
            let first = clock.literal();
            match *pairs.as_slice() {
                [(i, j)] => {
                    clock.order(i, j, first);
                    clock.require(if parity { first } else { !first });
                }
                [(i, j), (k, l)] => {
                    clock.order(i, j, first);
                    clock.order(k, l, if parity { !first } else { first });
                    let lock_this = owner == other
                        && !parity
                        && (lock_intra_mode == 2
                            || (lock_intra_mode == 1
                                && radius[i] > 0
                                && radius[j] > 0
                                && radius[k] > 0
                                && radius[l] > 0));
                    if lock_this {
                        clock.require(if events[i].slot < events[j].slot {
                            first
                        } else {
                            !first
                        });
                    }
                }
                _ => return None,
            }
        }
    }
    // Pin timings far from the shared seam to
    // their validated template values before admitting wider changes.
    let solved = [0, 1, 2, 4, i32::MAX].iter().any(|&r| {
        let pinned: Vec<_> = events
            .iter()
            .enumerate()
            .filter(|(i, e)| radius[*i] > r && e.slot < width)
            .map(|(i, e)| clock.times[i][e.slot])
            .collect();
        clock.solver.solve_limited(&pinned) == lbool::TRUE
    });
    if !solved {
        return None;
    }
    Some(
        clock
            .times
            .iter()
            .map(|times| {
                times
                    .iter()
                    .position(|&x| clock.solver.value_lit(x) == lbool::TRUE)
                    .expect("SAT model assigns one slot per event")
            })
            .collect(),
    )
}

fn ordered(a: IVec2, b: IVec2) -> [Wire; 2] {
    let mut ab = [a.to_array(), b.to_array()];
    ab.sort_unstable();
    ab
}

// Each row of the canonical grid lists one five-slot word per check ancilla.
// a,b,c,d denote NW,NE,SW,SE respectively. A dot is an idle. Rows run from
// y=0 to y=d, then repeat for the next round. Repeated directions on a GHZ
// arm are fanout and uncomputation, in chronological order.
struct VerifiedClock {
    face: super::Face,
    origin: IVec2,
    columns: usize,
    words: Vec<&'static [u8]>,
}

impl VerifiedClock {
    fn new(
        parts: &[(IVec2, LoweringTemplate)],
        origin: IVec2,
        temporal: Basis,
        d: u32,
    ) -> Option<Self> {
        let pair = parts.len() == 3;
        let source = match (pair, d) {
            (false, 3) => include_str!("schedules/cap3.txt"),
            (false, 5) => include_str!("schedules/cap5.txt"),
            (false, 7) => include_str!("schedules/cap7.txt"),
            (false, 9) => include_str!("schedules/cap9.txt"),
            (false, 11) => include_str!("schedules/cap11.txt"),
            (false, 13) => include_str!("schedules/cap13.txt"),
            (true, 3) => include_str!("schedules/pair3.txt"),
            (true, 5) => include_str!("schedules/pair5.txt"),
            (true, 7) => include_str!("schedules/pair7.txt"),
            (true, 9) => include_str!("schedules/pair9.txt"),
            (true, 11) => include_str!("schedules/pair11.txt"),
            (true, 13) => include_str!("schedules/pair13.txt"),
            _ => return None,
        };
        let offset = parts.iter().rev().find(|(pos, _)| *pos != origin)?.0;
        let normal = (offset - origin).signum();
        let dir = bloq_graph::Direction::iter().find(|dir| dir.to_ivec3().truncate() == normal)?;
        let face = super::Face::new(dir, temporal, d);
        let origin = if pair {
            origin - normal * (2 * face.d + 2)
        } else {
            origin
        };
        let columns = if pair { 3 * d + 3 } else { 2 * d + 1 } as usize;
        let words = source.split_ascii_whitespace().map(str::as_bytes).collect();
        Some(Self {
            face,
            origin,
            columns,
            words,
        })
    }

    fn slots(&self, round: usize, events: &[Event]) -> Option<Vec<usize>> {
        let mut busy = BTreeMap::<Wire, u8>::new();
        let mut result = Vec::with_capacity(events.len());
        for event in events {
            let &[a, b] = event.wires.as_slice() else {
                return None;
            };
            let (meter, data) = if a.x & 1 == 0 { (a, b) } else { (b, a) };
            let site = self.face.to_canonical(meter - self.origin);
            let delta = self.face.to_canonical(data - self.origin) - site;
            let direction = b'a' + u8::from(delta.x > 0) + 2 * u8::from(delta.y < 0);
            let row = round * (self.face.d as usize + 1) + usize::try_from(site.y / 2).ok()?;
            let word = self
                .words
                .get(row * self.columns + usize::try_from(site.x / 2).ok()?)?;
            let used = *busy.get(&meter.to_array()).unwrap_or(&0);
            let slot = word
                .iter()
                .enumerate()
                .position(|(i, &v)| v == direction && used & (1 << i) == 0)?;
            let data_busy = busy.entry(data.to_array()).or_default();
            if *data_busy & (1 << slot) != 0 {
                return None;
            }
            *data_busy |= 1 << slot;
            *busy.entry(meter.to_array()).or_default() |= 1 << slot;
            result.push(slot);
        }
        Some(result)
    }
}

/// The cap's reset, readout, flag and detector records are already fixed.
/// Retiming affects only the native gates between two measurement barriers.
pub(crate) fn align(
    parts: &mut [(IVec2, LoweringTemplate)],
    origin: IVec2,
    temporal: Basis,
    d: u32,
) -> Option<()> {
    let mut circuits: Vec<Vec<Vec<Op>>> = parts
        .iter()
        .map(|(_, part)| {
            let c = &part.program_template.circuit;
            c.body(c.entry_body())
                .expect("circuit entry body exists")
                .ops()
                .split(|op| matches!(op, Op::Tick))
                .map(<[Op]>::to_vec)
                .collect()
        })
        .collect();
    let len = circuits.first()?.len();
    if circuits.iter().any(|c| c.len() != len) {
        return None;
    }
    let barriers: Vec<bool> = (0..len)
        .map(|tick| {
            circuits.iter().any(|c| {
                c[tick].iter().any(|op| {
                    !matches!(
                        op,
                        Op::Gate { gate, .. }
                            if !matches!(gate, GateType::RX | GateType::RY | GateType::RZ)
                    )
                })
            })
        })
        .collect();
    let rounds = barriers.iter().filter(|&&b| b).count() / 2;
    let clock = if rounds == d as usize {
        VerifiedClock::new(parts, origin, temporal, d)
    } else {
        None
    };
    let mut round = 0;
    let mut unused = vec![false; len];
    let mut start = 1;
    while start < len {
        let mut end = start;
        while end < len && !barriers[end] {
            end += 1;
        }
        let width = end - start;
        if width == 0 || end >= len {
            return None;
        }
        let mut events = Vec::new();
        for (owner, (offset, _)) in parts.iter().enumerate() {
            // After the reference round, only wall meters are reset on
            // odd data sites. A parity meter starts in Z, a GHZ link in X.
            let meters: BTreeSet<_> = circuits[owner][start - 1]
                .iter()
                .filter_map(|op| match op {
                    Op::Gate {
                        gate: GateType::RZ,
                        qubits,
                    } if start > 1 => Some(qubits),
                    _ => None,
                })
                .flatten()
                .filter(|q| q.x & 1 != 0)
                .map(IVec2::to_array)
                .collect();
            for slot in 0..width {
                for op in circuits[owner][start + slot].drain(..) {
                    let Op::Gate { gate, qubits } = op else {
                        return None;
                    };
                    for qs in qubits.chunks(if gate.is_two_qubit_gate() { 2 } else { 1 }) {
                        events.push(Event {
                            owner,
                            parity_gate: gate == GateType::CX && meters.contains(&qs[1].to_array()),
                            gate,
                            wires: qs.iter().map(|&p| p + *offset).collect(),
                            slot,
                        });
                    }
                }
            }
        }
        // The local templates encode gate order. Only the joint assignment
        // determines the physical slot count between readouts.
        let target = width.min(super::SLOTS);
        let assign = |relax, lock, sweep, arm| schedule(&events, target, relax, lock, sweep, arm);
        let times = if let Some(clock) = &clock {
            clock.slots(round, &events)?
        } else if target < width {
            [
                (2, true, true),
                (1, true, true),
                (2, false, true),
                (1, false, true),
                (0, false, true),
                (0, false, false),
            ]
            .into_iter()
            .find_map(|(lock, sweep, arm)| assign(0, lock, sweep, arm))?
        } else if parts.len() == 2 {
            events.iter().map(|e| e.slot).collect()
        } else {
            [
                (0, 2, true),
                (0, 1, true),
                (0, 2, false),
                (0, 1, false),
                (0, 0, false),
                (1, 0, false),
                (2, 0, false),
                (4, 0, false),
                (i32::MAX, 0, false),
            ]
            .into_iter()
            .find_map(|(relax, lock, sweep)| assign(relax, lock, sweep, true))
            .or_else(|| assign(i32::MAX, 0, false, false))?
        };
        unused[start + target..end].fill(true);
        for (e, s) in events.into_iter().zip(times) {
            let offset = parts[e.owner].0;
            circuits[e.owner][start + s].push(Op::Gate {
                gate: e.gate,
                qubits: e.wires.into_iter().map(|p| p - offset).collect(),
            });
        }
        round += 1;
        start = end + 2;
    }
    for ((_, part), layers) in parts.iter_mut().zip(circuits) {
        let c = &mut Arc::make_mut(&mut part.program_template).circuit;
        let entry = c.entry_body();
        let output = c.body_mut(entry)?.ops_mut();
        output.clear();
        for (i, layer) in layers.into_iter().enumerate() {
            if unused[i] {
                continue;
            }
            if i != 0 {
                output.push(Op::Tick);
            }
            output.extend(layer);
        }
    }
    Some(())
}

/// Schedule a set of cube tiles into `width` slots while preserving every 4-body hook
/// orientation and enforcing even commutation parity between all opposite-basis tiles.
/// Prefers keeping tiles farther from the centerline (`normal_dist > r`) pinned to their
/// preferred per-half canonical slots so both opposed seams retain exact interleaving.
pub(super) fn schedule_patch(
    specs: &[TileSpec],
    width: usize,
    normal: IVec2,
    d: i32,
    boundary_first: bool,
) -> Option<Vec<Tile>> {
    schedule_patch_inner(specs, width, normal, d, true, boundary_first)
        .or_else(|| schedule_patch_inner(specs, width, normal, d, false, boundary_first))
        .or_else(|| schedule_patch_inner(specs, width, normal, d, false, false))
}

fn schedule_patch_inner(
    specs: &[TileSpec],
    width: usize,
    normal: IVec2,
    d: i32,
    preserve_pair_sweep: bool,
    boundary_first: bool,
) -> Option<Vec<Tile>> {
    let mut events = Vec::new();
    let mut tile_events: Vec<TileEventGroup> = Vec::with_capacity(specs.len());
    let mut tile_dist: Vec<i32> = Vec::with_capacity(specs.len());
    for (basis, anc, gates) in specs {
        let mut pairs = Vec::with_capacity(gates.len());
        let gate_ty = if *basis == Basis::X {
            GateType::CX
        } else {
            GateType::CZ
        };
        for &(slot, data) in gates {
            let id = events.len();
            events.push(Event {
                owner: 0,
                parity_gate: false,
                gate: gate_ty,
                wires: vec![*anc, data],
                slot: slot.min(width - 1),
            });
            pairs.push((data, id));
        }
        tile_dist.push((*anc - IVec2::splat(d)).dot(normal).abs());
        tile_events.push((*basis, *anc, pairs));
    }
    let mut clock = Clock::new(&events, width);
    // Wire collisions (both ancilla and data).
    let mut wires = BTreeMap::<Wire, Vec<usize>>::new();
    for (i, e) in events.iter().enumerate() {
        for q in &e.wires {
            wires.entry(q.to_array()).or_default().push(i);
        }
    }
    for list in wires.values() {
        for (j, &a) in list.iter().enumerate() {
            for &b in &list[..j] {
                for k in 0..width {
                    clock
                        .solver
                        .add_clause_reuse(&mut vec![!clock.times[a][k], !clock.times[b][k]]);
                }
            }
        }
    }
    // Preserve every 4-body tile's hook orientation (forward or exact reverse),
    // and when `preserve_pair_sweep` is set, preserve intra-pair sweep direction as well.
    for (_, _, pairs) in &tile_events {
        if pairs.len() == 4 {
            let mut ids: Vec<usize> = pairs.iter().map(|&(_, id)| id).collect();
            ids.sort_by_key(|&id| events[id].slot);
            let forward = clock.literal();
            for &u in &ids[..2] {
                for &v in &ids[2..] {
                    clock.order(u, v, forward);
                }
            }
            if preserve_pair_sweep {
                let is_perp_to_seam =
                    (events[ids[0]].wires[1] - events[ids[1]].wires[1]).dot(normal) != 0;
                if is_perp_to_seam {
                    clock.require(forward);
                } else {
                    let tr = clock.literal();
                    clock.require(tr);
                    clock.order_if(tr, ids[0], ids[1]);
                    clock.order_if(tr, ids[2], ids[3]);
                }
            }
        }
    }
    // Enforce even commutation parity between every pair of opposite-basis tiles.
    for (i, (bi, _, pi)) in tile_events.iter().enumerate() {
        for (bj, _, pj) in &tile_events[..i] {
            if bi == bj {
                continue;
            }
            let shared: Vec<(usize, usize)> = pi
                .iter()
                .filter_map(|&(qi, ei)| {
                    pj.iter()
                        .find(|&&(qj, _)| qj == qi)
                        .map(|&(_, ej)| (ei, ej))
                })
                .collect();
            match *shared.as_slice() {
                [] => {}
                [(a, b), (c, d)] => {
                    let first = clock.literal();
                    clock.order(a, b, first);
                    clock.order(c, d, first);
                    if boundary_first {
                        if pi.len() == 2 && pj.len() == 4 {
                            clock.require(first);
                        } else if pi.len() == 4 && pj.len() == 2 {
                            clock.require(!first);
                        }
                    }
                }
                _ => return None,
            }
        }
    }
    // Pin tiles farther from the centerline first so seam-adjacent columns stay untouched.
    let solved = [1, 2, 4, i32::MAX].iter().any(|&r| {
        let mut pinned = Vec::new();
        for (ti, (_, _, pairs)) in tile_events.iter().enumerate() {
            if tile_dist[ti] > r {
                for &(_, id) in pairs {
                    pinned.push(clock.times[id][events[id].slot]);
                }
            }
        }
        clock.solver.solve_limited(&pinned) == lbool::TRUE
    });
    if !solved {
        return None;
    }
    let assigned: Vec<usize> = clock
        .times
        .iter()
        .map(|ts| {
            ts.iter()
                .position(|&x| clock.solver.value_lit(x) == lbool::TRUE)
                .expect("SAT model assigns one slot per tile gate")
        })
        .collect();
    Some(
        tile_events
            .into_iter()
            .map(|(basis, anc, pairs)| {
                let mut slots = vec![None; width];
                for (q, id) in pairs {
                    slots[assigned[id]] = Some(q);
                }
                Tile::new(basis, anc, slots)
            })
            .collect(),
    )
}
