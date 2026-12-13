//! Reconcile each round in physical coordinates after the cached templates
//! have been placed. The cap owns the shared corner and all mixed gates.
use std::collections::BTreeMap;
use std::sync::Arc;

use bloq_circuit::{GateType, Op, checked_translate_coordinate};
use bloq_graph::{Basis, CancellationToken};
use glam::{IVec2, IVec3};

use super::super::coupling::{PlacedCheck, RimSolution, solve_placed_rims};
use super::SLOTS;
use crate::block::{CompiledTemplate, LoweringTemplate};
use crate::compile::BlockLayout;
use crate::{CompileError, Connectivity, FxSet};

const PERIOD: usize = SLOTS + 2;
type Layers = [Vec<IVec2>; SLOTS];

struct Site<'a> {
    part: &'a Part<'a>,
    offset: IVec2,
    moments: Vec<&'a [Op]>,
    changed: BTreeMap<usize, Layers>,
}

pub(crate) struct Part<'a> {
    pub position: IVec3,
    pub temporal: Option<Basis>,
    pub template: &'a LoweringTemplate,
}

/// Read the actual cached words, including any open corner contact. On the
/// host side of a mixed check the arm is the even-coordinate control of a
/// CX or CZ. Internal cap links never touch the cube data set.
fn site_checks(
    round: &[&[Op]],
    offset: IVec2,
    temporal: Option<Basis>,
    shared: Option<&FxSet<IVec2>>,
) -> Result<BTreeMap<[i32; 2], PlacedCheck>, CompileError> {
    let mut checks = BTreeMap::new();
    for (slot, ops) in round[1..=SLOTS].iter().enumerate() {
        for op in *ops {
            let Op::Gate { gate, qubits } = op else {
                unreachable!("native coupling layer")
            };
            for &[a, b] in qubits.as_chunks::<2>().0 {
                let (anc, q, basis) = if a.x % 2 != 0 {
                    (b, a, Basis::Z)
                } else {
                    (
                        a,
                        b,
                        if *gate == GateType::CZ {
                            Basis::Z
                        } else {
                            Basis::X
                        },
                    )
                };
                checked_translate_coordinate(anc, offset)?;
                let q = checked_translate_coordinate(q, offset)?;
                if shared.is_some_and(|data| !data.contains(&q)) {
                    continue;
                }
                let check = checks.entry(anc.to_array()).or_insert_with(|| PlacedCheck {
                    basis,
                    protect_hook: temporal.is_some_and(|t| t != basis),
                    data: Vec::new(),
                    slots: Vec::new(),
                });
                debug_assert_eq!(basis, check.basis);
                check.data.push(q);
                check.slots.push(slot as u8);
            }
        }
    }
    Ok(checks)
}

fn extract_sites<'a>(
    parts: &'a [Part<'a>],
    distance: u32,
    host: IVec3,
) -> Result<Vec<Site<'a>>, CompileError> {
    let error = || CompileError::SpatialYSchedule { pos: host };
    let layout = BlockLayout::new(distance);
    let mut sites = Vec::new();
    for part in parts {
        let circuit = &part.template.program_template.circuit;
        let ops = circuit.body(circuit.entry_body()).ok_or_else(error)?.ops();
        let moments: Vec<_> = ops.split(|op| matches!(op, Op::Tick)).collect();
        if circuit.has_repeats() || moments.len() != PERIOD * distance as usize {
            return Err(error());
        }
        sites.push(Site {
            part,
            offset: layout.offset(part.position)?,
            moments,
            changed: BTreeMap::new(),
        });
    }
    Ok(sites)
}

struct Owner {
    site: usize,
    ancillas: Vec<IVec2>,
    rows: std::ops::Range<usize>,
}

struct RoundChecks {
    cubes: Vec<PlacedCheck>,
    caps: Vec<PlacedCheck>,
    owners: Vec<Owner>,
}

/// Index the cube data first. A cap constrains only its shared contacts,
/// in the same deterministic sweep order used to place the cubes.
fn collect_round_checks(
    sites: &[Site<'_>],
    t: usize,
    key: impl Fn(IVec2) -> (i64, i64),
    paired: bool,
) -> Result<RoundChecks, CompileError> {
    let mut shared = FxSet::default();
    let mut cubes = Vec::new();
    let mut caps = Vec::new();
    let mut owners = Vec::new();
    for (i, site) in sites
        .iter()
        .enumerate()
        .filter(|(_, s)| s.part.temporal.is_some())
    {
        let checks = site_checks(
            &site.moments[t * PERIOD..],
            site.offset,
            site.part.temporal,
            None,
        )?;
        let mut checks: Vec<_> = checks.into_iter().collect();
        checks.sort_by_key(|(m, _)| key(IVec2::from_array(*m)));
        let mut ancillas = Vec::with_capacity(checks.len());
        let first = cubes.len();
        for (anc, row) in checks {
            shared.extend(row.data.iter().copied());
            ancillas.push(IVec2::from_array(anc));
            cubes.push(row);
        }
        owners.push(Owner {
            site: i,
            ancillas,
            rows: first..cubes.len(),
        });
    }
    for site in sites.iter().filter(|s| s.part.temporal.is_none()) {
        let checks = site_checks(
            &site.moments[t * PERIOD..],
            site.offset,
            None,
            Some(&shared),
        )?;
        if paired {
            // Traverse both fixed boundaries in primary coordinates
            // even when the cube sweep is reversed.
            let mut checks: Vec<_> = checks.into_iter().collect();
            checks.sort_by_key(|(m, _)| std::cmp::Reverse(key(IVec2::from_array(*m))));
            caps.extend(checks.into_iter().map(|(_, c)| c));
        } else {
            caps.extend(checks.into_values());
        }
    }
    Ok(RoundChecks {
        cubes,
        caps,
        owners,
    })
}

pub(crate) fn schedule_component(
    parts: &[Part<'_>],
    distance: u32,
    orientation: Option<(Connectivity, Connectivity)>,
    cancellation: Option<&CancellationToken>,
) -> Result<Vec<(IVec3, CompiledTemplate)>, CompileError> {
    let host = parts
        .iter()
        .find(|p| p.temporal.is_some())
        .expect("capped component has a host");
    let mut sites = extract_sites(parts, distance, host.position)?;
    // Resolve equally constrained contacts by increasing normal and
    // decreasing tangent coordinate. For an opposed pair start from the
    // reflected wall. Sort both sites and checks in the same frame.
    let frame = orientation.and_then(|(caps, conn)| {
        let basis = host.temporal?;
        let (primary, opposite) = super::geometry::host_faces(caps, conn, basis, distance)?;
        Some(opposite.unwrap_or(primary))
    });
    let paired = orientation.is_some_and(|(caps, _)| caps.spatial_pipes().count() == 2);
    // Components with several hosts have no distinguished face. Use the
    // canonical east-facing frame for the whole component in that case.
    let (normal, tangent) = frame.map_or((IVec2::X, IVec2::Y), |face| (face.normal, face.tangent));
    let key = |v: IVec2| {
        // A valid block offset may lie at the signed coordinate limit.
        let v = v.as_i64vec2();
        (v.dot(normal.as_i64vec2()), -v.dot(tangent.as_i64vec2()))
    };
    sites.sort_by_key(|site| key(site.offset));
    for t in 0..distance as usize {
        if let Some(token) = cancellation {
            token.check()?;
        }
        let RoundChecks {
            cubes,
            caps,
            owners,
        } = collect_round_checks(&sites, t, key, paired)?;
        let solution = solve_placed_rims(&cubes, &caps, cancellation);
        if let Some(token) = cancellation {
            token.check()?;
        }
        let RimSolution::Retimed(solution) =
            solution.ok_or(CompileError::SpatialYSchedule { pos: host.position })?
        else {
            continue;
        };
        for Owner {
            site,
            ancillas,
            rows,
        } in owners
        {
            sites[site].apply(t, &ancillas, &cubes[rows.clone()], &solution[rows])?;
        }
    }
    Ok(sites
        .into_iter()
        .filter(|s| !s.changed.is_empty())
        .map(Site::replacement)
        .collect())
}

impl Site<'_> {
    fn apply(
        &mut self,
        t: usize,
        ancillas: &[IVec2],
        rows: &[PlacedCheck],
        solution: &[Vec<u8>],
    ) -> Result<(), CompileError> {
        if rows
            .iter()
            .zip(solution)
            .all(|(check, times)| &check.slots == times)
        {
            return Ok(());
        }
        let mut layers = Layers::default();
        for ((&anc, check), times) in ancillas.iter().zip(rows).zip(solution) {
            for (&time, &q) in times.iter().zip(&check.data) {
                // A legal origin can be i32::MIN. Never negate it.
                let q = q.checked_sub(self.offset).ok_or(
                    CompileError::LogicalBoundaryRebaseOverflow {
                        coordinate: q,
                        offset: self.offset,
                    },
                )?;
                layers[time as usize].extend(match check.basis {
                    Basis::X => [anc, q],
                    Basis::Z => [q, anc],
                });
            }
        }
        self.changed.insert(t, layers);
        Ok(())
    }

    /// Replace only the five CX layers. Resets, readout, measurement IDs
    /// and flows keep their owners. A neighbor-dependent schedule must
    /// never leak back into the same cube's cached template.
    fn replacement(mut self) -> (IVec3, CompiledTemplate) {
        let mut template = self.part.template.clone();
        let circuit = &mut Arc::make_mut(&mut template.program_template).circuit;
        let ops = circuit
            .body_mut(circuit.entry_body())
            .expect("entry body")
            .ops_mut();
        ops.clear();
        for (i, tick) in self.moments.into_iter().enumerate() {
            if i != 0 {
                ops.push(Op::Tick);
            }
            let slot = i % PERIOD;
            if (1..=SLOTS).contains(&slot)
                && let Some(layers) = self.changed.get_mut(&(i / PERIOD))
            {
                let qubits = std::mem::take(&mut layers[slot - 1]);
                if !qubits.is_empty() {
                    ops.push(Op::Gate {
                        gate: GateType::CX,
                        qubits,
                    });
                }
            } else {
                ops.extend_from_slice(tick);
            }
        }
        (self.part.position, Arc::new(template))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_at_minimum_origin_rebases_changes_and_rejects_overflow() {
        use crate::block::gateway::ObservableGateway;
        use bloq_circuit::{Chunk, ChunkOrLoop, CoordCircuit};
        use bloq_graph::Direction;

        let run = |x| {
            let mut circuit = CoordCircuit::new();
            circuit.tick();
            // Two checks visit one data site together. The solver must
            // separate them and return local coordinates at this origin.
            let q = IVec2::new(x, 1);
            circuit
                .do_gate(GateType::CX, [IVec2::ZERO, q, 2 * IVec2::Y, q])
                .unwrap();
            for _ in 2..3 * PERIOD {
                circuit.tick();
            }
            let template = LoweringTemplate::from_chunks(
                vec![ChunkOrLoop::Single(Box::new(Chunk {
                    circuit,
                    flows: Vec::new(),
                }))],
                ObservableGateway::new(),
            )
            .unwrap();
            let part = Part {
                position: IVec3::new(i32::MIN / 8, 0, 0),
                temporal: Some(Basis::X),
                template: &template,
            };
            let caps = Connectivity::ISOLATED.with_pipe(Direction::XMINUS);
            schedule_component(&[part], 3, Some((caps, caps)), None)
        };
        let changed = run(1).unwrap();
        assert_eq!(changed.len(), 1);
        let circuit = &changed[0].1.program_template.circuit;
        let ops = circuit.body(circuit.entry_body()).unwrap().ops();
        let mut slots = Vec::new();
        for (t, tick) in ops.split(|op| matches!(op, Op::Tick)).enumerate() {
            for op in tick {
                if let Op::Gate { qubits, .. } = op {
                    assert_eq!(qubits.len(), 2);
                    assert_eq!(qubits[1], IVec2::ONE);
                    slots.push(t);
                }
            }
        }
        assert_eq!(slots.len(), 2);
        assert_ne!(slots[0], slots[1]);
        assert!(matches!(run(-1), Err(CompileError::CoordinateOverflow(_))));
    }

    #[test]
    fn collision_free_crossing_still_needs_commuting_checks() {
        let data = vec![IVec2::new(3, 1), IVec2::new(3, 3)];
        // The two shared contacts from the d3 offset cap pair, listed in
        // visit order. Neither contact collides, but only one precedes Z.
        let x = PlacedCheck {
            basis: Basis::X,
            protect_hook: true,
            data: data.iter().copied().rev().collect(),
            slots: vec![2, 4],
        };
        let z = PlacedCheck {
            basis: Basis::Z,
            protect_hook: false,
            data,
            slots: vec![0, 3],
        };
        let Some(RimSolution::Retimed(solution)) = solve_placed_rims(&[x, z], &[], None) else {
            panic!("the crossing must be retimed");
        };
        let (x, z) = (&solution[0], &solution[1]);
        assert_ne!(x[0], z[1]);
        assert_ne!(x[1], z[0]);
        assert_eq!(x[0] < z[1], x[1] < z[0]);
    }
}
