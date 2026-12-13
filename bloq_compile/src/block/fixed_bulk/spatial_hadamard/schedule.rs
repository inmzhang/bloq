//! Five-slot scheduling of ordinary plaquettes and multi-arm wall checks.
use super::extraction::{self, AncillaSchedule};
use super::{SLOTS, TwoArmCheck};
use crate::FxMap;
use bloq_graph::{Basis, CancellationToken, UDirection};
use glam::IVec2;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Default)]
pub(super) struct Clock {
    data: Vec<IVec2>,
}

/// A plaquette's visits in compact slot order. Missing boundary corners
/// keep their gaps so untouched plaquettes retain their four-slot clock.
pub(super) struct RimCheck {
    pub(super) basis: Basis,
    pub(super) events: Vec<usize>,
    pub(super) slots: Vec<u8>,
}

impl Clock {
    pub(super) fn add(&mut self, data: IVec2) -> usize {
        let id = self.data.len();
        self.data.push(data);
        id
    }
}

#[derive(Clone)]
struct Candidate {
    slots: Vec<u8>,
    ancilla: Option<AncillaSchedule>,
}
type Choices = Arc<Vec<Candidate>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Order {
    Strict,
    PreserveHook,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Shape {
    Cube {
        preferred: Vec<u8>,
        order: Order,
    },
    Wall {
        widths: Vec<usize>,
        edges: Vec<[usize; 2]>,
        extraction: TwoArmCheck,
        require_aligned: bool,
        axis: UDirection,
    },
}

fn choices(shape: Shape) -> Choices {
    static CACHE: OnceLock<Mutex<FxMap<Shape, Choices>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Mutex::default);
    if let Some(value) = cache.lock().expect("schedule cache").get(&shape) {
        return Arc::clone(value);
    }
    let (widths, target) = match &shape {
        Shape::Cube { preferred, .. } => (vec![preferred.len()], preferred.clone()),
        Shape::Wall {
            widths,
            extraction,
            axis,
            ..
        } => {
            // Break ties between the two staggered fanouts by wall axis.
            let preferred = match extraction {
                TwoArmCheck::FlaggedCat if *axis == UDirection::Y => [[3, 2], [1, 2]],
                TwoArmCheck::FlaggedCat => [[1, 2], [3, 2]],
                TwoArmCheck::ParityMeter => [[3, 4]; 2],
            };
            let target = widths
                .iter()
                .enumerate()
                .flat_map(|(i, &len)| preferred[i.min(1)].into_iter().take(len))
                .collect();
            (widths.clone(), target)
        }
    };
    let misaligned = |slots: &[u8]| (slots[0] < slots[1]) != (slots[2] < slots[3]);
    let mut arms = Vec::new();
    for (i, &w) in widths.iter().enumerate() {
        arms.extend(std::iter::repeat_n(i, w));
    }
    let mut result = Vec::new();
    // A wall check can have an arm on each of the four surrounding cubes.
    let mut slots = vec![0u8; arms.len()];
    let mut schedules = FxMap::<Vec<u8>, Option<AncillaSchedule>>::default();
    for index in 0..SLOTS.pow(slots.len() as u32) {
        let mut value = index;
        let mut masks = vec![0u8; widths.len()];
        let mut collision = false;
        for (j, t) in slots.iter_mut().enumerate() {
            *t = (value % SLOTS) as u8;
            value /= SLOTS;
            let m = &mut masks[arms[j]];
            if *m & (1 << *t) != 0 {
                collision = true;
                break;
            }
            *m |= 1 << *t;
        }
        if collision {
            continue;
        }
        let ancilla = match &shape {
            Shape::Cube { order, .. } => {
                let allowed = match (order, slots.as_slice()) {
                    (Order::Strict, _) => slots.is_sorted(),
                    (Order::PreserveHook, &[a, b, c, d]) => {
                        a.max(b) < c.min(d) || c.max(d) < a.min(b)
                    }
                    (Order::PreserveHook, _) => true,
                };
                if !allowed {
                    continue;
                }
                None
            }
            Shape::Wall {
                extraction,
                edges,
                require_aligned,
                ..
            } => {
                // Aligned hooks fold both flags into the same neighboring check.
                if *require_aligned && misaligned(&slots) {
                    continue;
                }
                let gates = schedules
                    .entry(masks.clone())
                    .or_insert_with(|| match extraction {
                        TwoArmCheck::FlaggedCat => extraction::flagged(&masks),
                        TwoArmCheck::ParityMeter => extraction::parity_meter(&masks, edges),
                    });
                let Some(gates) = gates else { continue };
                Some(gates.clone())
            }
        };
        result.push(Candidate {
            slots: slots.clone(),
            ancilla,
        });
    }
    result.sort_by_cached_key(|v| {
        let violations = match &shape {
            Shape::Cube { .. } => v.slots.windows(2).filter(|w| w[0] > w[1]).count(),
            Shape::Wall {
                extraction: TwoArmCheck::FlaggedCat,
                ..
            } => usize::from(misaligned(&v.slots)),
            Shape::Wall { .. } => 0,
        };
        (
            violations,
            v.slots
                .iter()
                .zip(&target)
                .map(|(a, &b)| a.abs_diff(b) as usize)
                .sum::<usize>(),
        )
    });
    let result = Arc::new(result);
    cache
        .lock()
        .expect("schedule cache")
        .insert(shape, Arc::clone(&result));
    result
}

/// One mixed check, with data visits in arm order and links indexed by arm.
pub(super) struct SeamCheck<'a> {
    pub(super) arms: Vec<(Basis, &'a [usize])>,
    pub(super) edges: Vec<[usize; 2]>,
    pub(super) extraction: TwoArmCheck,
    pub(super) axis: UDirection,
}

#[derive(Clone, Copy)]
struct Intersection {
    left: usize,
    right: usize,
    anti: bool,
}
struct Edge {
    a: usize,
    b: usize,
    overlaps: Vec<Intersection>,
}
impl Edge {
    fn compatible(&self, a: &Candidate, b: &Candidate) -> bool {
        // Swapping two anticommuting data couplings induces a CZ between their
        // controls. Across the whole overlap these phases must cancel in pairs.
        let mut cross = false;
        for i in &self.overlaps {
            let left = a.slots[i.left];
            let right = b.slots[i.right];
            if left == right {
                return false;
            }
            cross ^= i.anti && left > right;
        }
        !cross
    }
}

impl Clock {
    pub(super) fn solve_rims<'a>(
        &self,
        seams: impl Iterator<Item = SeamCheck<'a>>,
        cubes: impl Iterator<Item = &'a RimCheck>,
        cancellation: Option<&CancellationToken>,
    ) -> Option<(Vec<usize>, Vec<AncillaSchedule>)> {
        let cubes: Vec<_> = cubes.collect();
        let seams: Vec<_> = seams.collect();
        let events: Vec<Vec<_>> = cubes
            .iter()
            .map(|cube| cube.events.iter().map(|&id| (id, cube.basis)).collect())
            .chain(seams.iter().map(|seam| {
                seam.arms
                    .iter()
                    .flat_map(|&(basis, ids)| ids.iter().map(move |&id| (id, basis)))
                    .collect()
            }))
            .collect();
        let graph = intersections(self, &events);
        // A closed network can force opposing ends on a flagged check. Keep
        // the full uncompute and each ordinary hook orientation in every pass.
        for aligned in [true, false] {
            for order in [Order::Strict, Order::PreserveHook] {
                if cancellation.is_some_and(CancellationToken::is_cancelled) {
                    return None;
                }
                let checks: Vec<_> = cubes
                    .iter()
                    .map(|cube| {
                        choices(Shape::Cube {
                            preferred: cube.slots.clone(),
                            order,
                        })
                    })
                    .chain(seams.iter().map(|seam| {
                        choices(Shape::Wall {
                            widths: seam.arms.iter().map(|(_, ids)| ids.len()).collect(),
                            edges: seam.edges.clone(),
                            extraction: seam.extraction,
                            require_aligned: aligned && seam.extraction == TwoArmCheck::FlaggedCat,
                            axis: seam.axis,
                        })
                    }))
                    .collect();
                if let Some(solution) = solve_checks(&checks, &graph, cubes.len(), cancellation) {
                    let mut times = vec![0; self.data.len()];
                    let mut schedules = Vec::with_capacity(seams.len());
                    for ((events, check), index) in events.iter().zip(checks).zip(solution) {
                        let candidate = &check[index];
                        for ((id, _), t) in events.iter().zip(&candidate.slots) {
                            times[*id] = *t as usize;
                        }
                        if let Some(ancilla) = &candidate.ancilla {
                            schedules.push(ancilla.clone());
                        }
                    }
                    return Some((times, schedules));
                }
            }
        }
        None
    }
}

struct Intersections {
    edges: Vec<Edge>,
    incident: Vec<Vec<usize>>,
}

fn intersections(clock: &Clock, events: &[Vec<(usize, Basis)>]) -> Intersections {
    let mut data = FxMap::<IVec2, Vec<(usize, usize, Basis)>>::default();
    let mut pairs = BTreeMap::<(usize, usize), Vec<Intersection>>::new();
    for (b, check) in events.iter().enumerate() {
        for (right, &(id, kind)) in check.iter().enumerate() {
            let seen = data.entry(clock.data[id]).or_default();
            for &(a, left, basis) in seen.iter() {
                debug_assert_ne!(a, b, "a check visits each data site only once");
                pairs.entry((a, b)).or_default().push(Intersection {
                    left,
                    right,
                    anti: kind != basis,
                });
            }
            seen.push((b, right, kind));
        }
    }
    let mut incident = vec![Vec::new(); events.len()];
    let edges = pairs
        .into_iter()
        .enumerate()
        .map(|(i, ((a, b), overlaps))| {
            incident[a].push(i);
            incident[b].push(i);
            Edge { a, b, overlaps }
        })
        .collect();
    Intersections { edges, incident }
}

fn solve_checks(
    checks: &[Choices],
    Intersections { edges, incident }: &Intersections,
    ordinary: usize,
    cancellation: Option<&CancellationToken>,
) -> Option<Vec<usize>> {
    let mut domains: Vec<Vec<usize>> = checks.iter().map(|v| (0..v.len()).collect()).collect();
    if domains.iter().any(Vec::is_empty) {
        return None;
    }
    // Wall checks first, then the smallest remaining domain. Maintain the index
    // incrementally so distant ordinary tiles cost logarithmic time per choice.
    let mut unresolved: BTreeSet<_> = domains
        .iter()
        .enumerate()
        .filter(|(_, d)| d.len() > 1)
        .map(|(i, d)| (i < ordinary, d.len(), i))
        .collect();
    let change = |index: &mut BTreeSet<_>, q: usize, old: usize, new: usize| {
        if old > 1 {
            index.remove(&(q < ordinary, old, q));
        }
        if new > 1 {
            index.insert((q < ordinary, new, q));
        }
    };
    // Give the ordered templates a small deterministic search budget before
    // solving the same compatibility constraints with clause learning.
    let mut backtracks: u8 = 32;
    let mut trail = Vec::<(usize, Vec<usize>)>::new();
    let mut pending: VecDeque<_> = (0..edges.len()).collect();
    // Keep choice points and an undo trail on the heap even for large patches.
    let mut queued = vec![true; edges.len()];
    let mut decisions = Vec::<(usize, usize, usize)>::new();
    loop {
        let mut valid = true;
        while let Some(i) = pending.pop_front() {
            if cancellation.is_some_and(CancellationToken::is_cancelled) {
                return None;
            }
            queued[i] = false;
            let e = &edges[i];
            for (q, r) in [(e.a, e.b), (e.b, e.a)] {
                let next: Vec<_> = domains[q]
                    .iter()
                    .copied()
                    .filter(|&v| {
                        domains[r].iter().any(|&w| {
                            let (a, b) = if q == e.a { (v, w) } else { (w, v) };
                            e.compatible(&checks[e.a][a], &checks[e.b][b])
                        })
                    })
                    .collect();
                if next.len() == domains[q].len() {
                    continue;
                }
                if next.is_empty() {
                    valid = false;
                    break;
                }
                change(&mut unresolved, q, domains[q].len(), next.len());
                // Root propagation is permanent. Undo only speculative reductions.
                let old = std::mem::replace(&mut domains[q], next);
                if !decisions.is_empty() {
                    trail.push((q, old));
                }
                for &j in &incident[q] {
                    if j != i && !queued[j] {
                        pending.push_back(j);
                        queued[j] = true;
                    }
                }
            }
            if !valid {
                break;
            }
        }
        if valid {
            let Some(&(_, _, q)) = unresolved.first() else {
                return Some(domains.iter().map(|v| v[0]).collect());
            };
            decisions.push((q, 0, trail.len()));
        }
        for j in pending.drain(..) {
            queued[j] = false;
        }
        loop {
            let (q, index, start) = decisions.last_mut()?;
            while trail.len() > *start {
                let (i, old) = trail.pop().expect("trail extends past this choice point");
                change(&mut unresolved, i, domains[i].len(), old.len());
                domains[i] = old;
            }
            if let Some(&chosen) = domains[*q].get(*index) {
                *index += 1;
                change(&mut unresolved, *q, domains[*q].len(), 1);
                trail.push((*q, std::mem::replace(&mut domains[*q], vec![chosen])));
                for &j in &incident[*q] {
                    pending.push_back(j);
                    queued[j] = true;
                }
                break;
            }
            decisions.pop();
            if backtracks == 0 {
                for (i, old) in trail.into_iter().rev() {
                    domains[i] = old;
                }
                return solve_intersections(checks, edges, &domains, cancellation);
            }
            backtracks -= 1;
        }
    }
}

/// Learn conflicts across distant junctions when local propagation alone stalls.
/// On an edge, candidates with the same overlap slots impose identical constraints.
fn solve_intersections(
    checks: &[Choices],
    edges: &[Edge],
    domains: &[Vec<usize>],
    cancellation: Option<&CancellationToken>,
) -> Option<Vec<usize>> {
    use batsat::{BasicCallbacks, BasicSolver, Lit, SolverInterface, lbool};
    let mut callbacks = BasicCallbacks::new();
    if let Some(token) = cancellation.cloned() {
        callbacks.set_stop(move || token.is_cancelled());
    }
    let mut solver = BasicSolver::new(Default::default(), callbacks);
    // A fixed check needs no variable: AC-3 has restricted all its neighbors.
    // With no fixed check, keep the dense encoding. BatSat's tie-breaking
    // depends on literal and clause order even for logically redundant choices.
    let has_fixed = domains.iter().any(|domain| domain.len() == 1);
    let mut selectors = Vec::with_capacity(checks.len());
    for (check, domain) in checks.iter().zip(domains) {
        if domain.len() == 1 {
            selectors.push(Vec::new());
            continue;
        }
        let mut allocate = |i| (i, Lit::new(solver.new_var_default(), true));
        let candidates: Vec<_> = if has_fixed {
            domain.iter().copied().map(&mut allocate).collect()
        } else {
            (0..check.len()).map(&mut allocate).collect()
        };
        // Every true selector must agree with all its neighbors, so any one suffices.
        solver.add_clause_reuse(&mut candidates.iter().map(|&(_, lit)| lit).collect());
        selectors.push(candidates);
    }
    for edge in edges {
        if cancellation.is_some_and(CancellationToken::is_cancelled) {
            return None;
        }
        if domains[edge.a].len() == 1 || domains[edge.b].len() == 1 {
            continue;
        }
        let mut classes = |q: usize| {
            let mut groups = BTreeMap::<Vec<u8>, (Lit, usize)>::new();
            for &(i, selector) in &selectors[q] {
                let c = &checks[q][i];
                let signature = edge
                    .overlaps
                    .iter()
                    .map(|x| c.slots[if q == edge.a { x.left } else { x.right }])
                    .collect();
                let (class, _) = *groups
                    .entry(signature)
                    .or_insert_with(|| (Lit::new(solver.new_var_default(), true), i));
                solver.add_clause_reuse(&mut vec![!selector, class]);
            }
            groups.into_values().collect::<Vec<_>>()
        };
        let left = classes(edge.a);
        let right = classes(edge.b);
        for (a, i) in left {
            for &(b, j) in &right {
                if !edge.compatible(&checks[edge.a][i], &checks[edge.b][j]) {
                    solver.add_clause_reuse(&mut vec![!a, !b]);
                }
            }
        }
    }
    (solver.solve_limited(&[]) == lbool::TRUE).then(|| {
        selectors
            .iter()
            .zip(domains)
            .map(|(choices, domain)| {
                if let [fixed] = domain.as_slice() {
                    return *fixed;
                }
                choices
                    .iter()
                    .find_map(|&(i, lit)| {
                        (solver.value_lit(lit) == lbool::TRUE && domain.binary_search(&i).is_ok())
                            .then_some(i)
                    })
                    .expect("every check has a selected schedule in its root domain")
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sat_keeps_a_forced_visit_and_resolves_the_remaining_collision() {
        // All three checks visit the same data qubit. Root propagation fixes
        // the first slot, leaving two valid permutations for its neighbors.
        let mut clock = Clock::default();
        let events: Vec<_> = (0..3)
            .map(|_| vec![(clock.add(IVec2::ZERO), Basis::X)])
            .collect();
        let graph = intersections(&clock, &events);
        let choices = Arc::new(
            (0..3)
                .map(|slot| Candidate {
                    slots: vec![slot],
                    ancilla: None,
                })
                .collect(),
        );
        let checks = vec![choices; 3];
        let domains = [vec![0], vec![1, 2], vec![1, 2]];
        let slots = solve_intersections(&checks, &graph.edges, &domains, None).unwrap();
        assert_eq!(slots[0], 0);
        assert_ne!(slots[1], slots[2]);
        assert!(
            slots
                .into_iter()
                .zip(domains)
                .all(|(i, domain)| domain.contains(&i))
        );
    }
}
