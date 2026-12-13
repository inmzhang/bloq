//! Five-slot coupling constraints for moving spatial Y rims.
use super::mixed_seam::SLOTS;
use crate::FxMap;
use batsat::{BasicCallbacks, BasicSolver, Lit, SolverInterface, lbool};
use bloq_graph::{Basis, CancellationToken};
use glam::IVec2;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

pub(super) struct Candidate {
    pub(super) slots: Vec<u8>,
}
pub(super) type Choices = Arc<Vec<Candidate>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Order {
    Strict,
    PreserveHook,
    Any,
}

/// Enumerate injective slot assignments per arm in stable base-five order.
/// Separate arms may visit disjoint data concurrently.
pub(super) fn assignments(widths: &[usize], mut visit: impl FnMut(&[u8], &[u8])) {
    let arms: Vec<_> = widths
        .iter()
        .enumerate()
        .flat_map(|(i, &w)| std::iter::repeat_n(i, w))
        .collect();
    let mut slots = vec![0u8; arms.len()];
    let mut masks = vec![0u8; widths.len()];
    'words: for mut word in 0..SLOTS.pow(slots.len() as u32) {
        masks.fill(0);
        for (slot, &arm) in slots.iter_mut().zip(&arms) {
            *slot = (word % SLOTS) as u8;
            word /= SLOTS;
            let bit = 1 << *slot;
            if masks[arm] & bit != 0 {
                continue 'words;
            }
            masks[arm] |= bit;
        }
        visit(&slots, &masks);
    }
}

pub(super) fn deviation(slots: &[u8], target: &[u8]) -> usize {
    slots
        .iter()
        .zip(target)
        .map(|(a, b)| a.abs_diff(*b) as usize)
        .sum()
}

pub(super) fn cube_choices(preferred: &[u8], order: Order) -> Choices {
    type Cache = FxMap<(Vec<u8>, Order), Choices>;
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    let cache = CACHE.get_or_init(Mutex::default);
    let key = (preferred.to_vec(), order);
    if let Some(choices) = cache.lock().expect("cube schedule cache").get(&key) {
        return Arc::clone(choices);
    }
    let mut candidates = Vec::new();
    assignments(&[preferred.len()], |slots, _| {
        let allowed = match (order, slots) {
            (Order::Strict, _) => slots.is_sorted(),
            (Order::PreserveHook, &[a, b, c, d]) => a.max(b) < c.min(d) || c.max(d) < a.min(b),
            (Order::PreserveHook | Order::Any, _) => true,
        };
        if allowed {
            candidates.push(Candidate {
                slots: slots.to_vec(),
            });
        }
    });
    candidates.sort_by_cached_key(|c| {
        (
            c.slots.windows(2).filter(|w| w[0] > w[1]).count(),
            deviation(&c.slots, preferred),
        )
    });
    let choices = Arc::new(candidates);
    cache
        .lock()
        .expect("cube schedule cache")
        .insert(key, Arc::clone(&choices));
    choices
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
    fn compatible(&self, a: &[u8], b: &[u8]) -> bool {
        // Swapping two anticommuting data couplings induces a CZ between their
        // controls. Across the whole overlap these phases must cancel in pairs.
        let mut cross = false;
        for i in &self.overlaps {
            let left = a[i.left];
            let right = b[i.right];
            if left == right {
                return false;
            }
            cross ^= i.anti && left > right;
        }
        !cross
    }
}

/// A cube plaquette or the host-facing arm of a cap in one round.
/// Data coordinates include the placement offset. Visits are in slot order.
pub(super) struct PlacedCheck {
    /// Protect hooks orthogonal in basis to the cube's temporal faces
    /// first, since they can otherwise shorten paths across an arm.
    pub(super) protect_hook: bool,
    pub(super) basis: Basis,
    pub(super) data: Vec<IVec2>,
    pub(super) slots: Vec<u8>,
}

pub(super) enum RimSolution {
    Unchanged,
    Retimed(Vec<Vec<u8>>),
}

/// Reconcile the cubes in one round, keeping the cap arms and links fixed.
pub(super) fn solve_placed_rims(
    cubes: &[PlacedCheck],
    caps: &[PlacedCheck],
    cancellation: Option<&CancellationToken>,
) -> Option<RimSolution> {
    let graph = check_intersections(
        cubes
            .iter()
            .chain(caps)
            .map(|c| c.data.iter().map(|&q| (q, c.basis))),
        cubes.len(),
    );
    // Most rounds already commute. Inspect their actual words before
    // allocating any search domains or copying the visits.
    let slots = |i: usize| {
        if i < cubes.len() {
            &cubes[i].slots
        } else {
            &caps[i - cubes.len()].slots
        }
    };
    let mut affected = vec![false; cubes.len() + caps.len()];
    for e in &graph.edges {
        if e.overlaps.iter().filter(|i| i.anti).count() % 2 != 0 {
            return None;
        }
        if !e.compatible(slots(e.a), slots(e.b)) {
            affected[e.a] = true;
            affected[e.b] = true;
        }
    }
    if !affected.contains(&true) {
        return Some(RimSolution::Unchanged);
    }
    let fixed = |c: &PlacedCheck| {
        Arc::new(vec![Candidate {
            slots: c.slots.clone(),
        }])
    };
    let mut checks: Vec<_> = cubes.iter().chain(caps).map(fixed).collect();
    // First try slot shifts. Prefer local repairs before allowing the
    // whole component to reorder the visits in a hook. Extend the region
    // one shared contact at a time up to the length of the round.
    let mut attempt = |local: Option<&[bool]>, order: Order, protected: Order, mode| {
        if cancellation.is_some_and(CancellationToken::is_cancelled) {
            return None;
        }
        for (i, cube) in cubes.iter().enumerate() {
            if local.is_some_and(|mask| !mask[i]) {
                if checks[i].len() > 1 {
                    checks[i] = fixed(cube);
                }
            } else {
                checks[i] = cube_choices(
                    &cube.slots,
                    if cube.protect_hook { protected } else { order },
                );
            }
        }
        let solution = solve_checks(&checks, &graph, cubes.len(), cancellation, mode)?;
        Some(RimSolution::Retimed(
            checks
                .iter()
                .zip(solution)
                .take(cubes.len())
                .map(|(check, i)| check[i].slots.clone())
                .collect(),
        ))
    };
    use Order::{Any, PreserveHook, Strict};
    if let Some(solution) = attempt(Some(&affected), Strict, Strict, Search::Support)
        .or_else(|| attempt(None, Strict, Strict, Search::Support))
    {
        return Some(solution);
    }
    for radius in 1..=SLOTS {
        let mut next = affected.clone();
        for e in &graph.edges {
            if affected[e.a] || affected[e.b] {
                next[e.a] = true;
                next[e.b] = true;
            }
        }
        if next == affected {
            break;
        }
        affected = next;
        // The first ring is often too narrow. Spend only the local budget
        // here. The second ring includes every first-ring assignment.
        let mode = if radius == 1 {
            Search::Local
        } else {
            Search::Support
        };
        if let Some(solution) = attempt(Some(&affected), PreserveHook, PreserveHook, mode) {
            return Some(solution);
        }
    }
    attempt(None, PreserveHook, PreserveHook, Search::Support)
        .or_else(|| attempt(None, Any, PreserveHook, Search::Support))
        .or_else(|| attempt(None, Any, Any, Search::Support))
}

pub(super) struct Intersections {
    edges: Vec<Edge>,
    incident: Vec<Vec<usize>>,
}

/// Only compare fixed cap arms against the cube checks they constrain.
pub(super) fn check_intersections(
    checks: impl Iterator<Item = impl Iterator<Item = (IVec2, Basis)>>,
    shared: usize,
) -> Intersections {
    let mut incident = Vec::with_capacity(checks.size_hint().0);
    let mut data = FxMap::<IVec2, Vec<(usize, usize, Basis)>>::default();
    let mut pairs = BTreeMap::<(usize, usize), Vec<Intersection>>::new();
    for (b, check) in checks.enumerate() {
        incident.push(Vec::new());
        for (right, (q, kind)) in check.enumerate() {
            let seen = data.entry(q).or_default();
            for &(a, left, basis) in seen.iter() {
                debug_assert_ne!(a, b, "a check visits each data site only once");
                pairs.entry((a, b)).or_default().push(Intersection {
                    left,
                    right,
                    anti: kind != basis,
                });
            }
            if b < shared {
                seen.push((b, right, kind));
            }
        }
    }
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

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Search {
    /// Bounded propagation only, followed by a larger repair region.
    Local,
    /// Propagate loss of support in both directions on moving rims.
    Support,
}

pub(super) fn solve_checks(
    checks: &[Choices],
    Intersections { edges, incident }: &Intersections,
    ordinary: usize,
    cancellation: Option<&CancellationToken>,
    mode: Search,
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
                            e.compatible(&checks[e.a][a].slots, &checks[e.b][b].slots)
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
                if mode == Search::Local {
                    return None;
                }
                for (i, old) in trail.into_iter().rev() {
                    domains[i] = old;
                }
                return solve_intersections(
                    checks,
                    edges,
                    &domains,
                    cancellation,
                    mode == Search::Support,
                );
            }
            backtracks -= 1;
        }
    }
}

/// Choices that visit the overlap at the same times have identical
/// conflicts. One representative suffices for testing compatibility.
fn overlap_classes(
    solver: &mut BasicSolver,
    choices: &Choices,
    selectors: &[(usize, Lit)],
    visits: impl Iterator<Item = usize> + Clone,
    propagate: bool,
) -> Vec<(Lit, usize)> {
    let mut groups = BTreeMap::<Vec<u8>, (Lit, usize, Vec<Lit>)>::new();
    for &(i, selector) in selectors {
        let signature = visits.clone().map(|j| choices[i].slots[j]).collect();
        let (class, _, members) = groups.entry(signature).or_insert_with(|| {
            let class = Lit::new(solver.new_var(lbool::UNDEF, !propagate), true);
            (class, i, Vec::new())
        });
        solver.add_clause_reuse(&mut vec![!selector, *class]);
        if propagate {
            members.push(selector);
        }
    }
    groups
        .into_values()
        .map(|(class, i, mut members)| {
            if propagate {
                members.push(!class);
                solver.add_clause_reuse(&mut members);
            }
            (class, i)
        })
        .collect()
}

/// Learn conflicts across distant junctions when local propagation alone stalls.
/// The optional support clauses carry root arc consistency into SAT decisions.
/// Binary conflict clauses alone suffice for the static wall clock.
fn solve_intersections(
    checks: &[Choices],
    edges: &[Edge],
    domains: &[Vec<usize>],
    cancellation: Option<&CancellationToken>,
    propagate: bool,
) -> Option<Vec<usize>> {
    let mut callbacks = BasicCallbacks::new();
    if let Some(token) = cancellation.cloned() {
        callbacks.set_stop(move || token.is_cancelled());
    }
    let mut solver = BasicSolver::new(Default::default(), callbacks);
    // AC-3 satisfies edges at singleton checks. Moving rims always use
    // only the surviving candidates. For a static wall without a fixed
    // check, preserve its original literal order for reproducible ties.
    let prune = propagate || domains.iter().any(|d| d.len() == 1);
    let mut selectors = Vec::with_capacity(checks.len());
    for (check, domain) in checks.iter().zip(domains) {
        if domain.len() == 1 {
            selectors.push(Vec::new());
            continue;
        }
        let mut allocate = |i| {
            let polarity = if propagate && i == domain[0] {
                lbool::TRUE
            } else {
                lbool::UNDEF
            };
            (i, Lit::new(solver.new_var(polarity, true), true))
        };
        let candidates: Vec<_> = if prune {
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
        if selectors[edge.a].is_empty() || selectors[edge.b].is_empty() {
            continue;
        }
        let left = overlap_classes(
            &mut solver,
            &checks[edge.a],
            &selectors[edge.a],
            edge.overlaps.iter().map(|x| x.left),
            propagate,
        );
        let right = overlap_classes(
            &mut solver,
            &checks[edge.b],
            &selectors[edge.b],
            edge.overlaps.iter().map(|x| x.right),
            propagate,
        );
        // Conflict clauses forbid incompatible pairs. On moving rims, also
        // rule out a class as soon as its last compatible neighbor disappears.
        let mut right_support = vec![Vec::new(); right.len()];
        for (a, i) in left {
            let mut support = Vec::new();
            for (&(b, j), clause) in right.iter().zip(&mut right_support) {
                if !edge.compatible(&checks[edge.a][i].slots, &checks[edge.b][j].slots) {
                    solver.add_clause_reuse(&mut vec![!a, !b]);
                } else if propagate {
                    support.push(b);
                    clause.push(a);
                }
            }
            if propagate {
                support.push(!a);
                solver.add_clause_reuse(&mut support);
            }
        }
        if propagate {
            for ((b, _), mut clause) in right.into_iter().zip(right_support) {
                clause.push(!b);
                solver.add_clause_reuse(&mut clause);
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
        let graph = check_intersections((0..3).map(|_| [(IVec2::ZERO, Basis::X)].into_iter()), 3);
        let choices = Arc::new((0..3).map(|slot| Candidate { slots: vec![slot] }).collect());
        let checks = vec![choices; 3];
        let domains = [vec![0], vec![1, 2], vec![1, 2]];
        let slots = solve_intersections(&checks, &graph.edges, &domains, None, true).unwrap();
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
