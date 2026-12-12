//! Static wall on a diagonal clock. The two perpendicular walls must have
//! different phases on the last data site next to an elbow.
use super::super::mixed_seam::LINK;
use super::*;

pub(super) fn pipeline(
    t: &mut LoweringTemplate,
    w: &diagonal::Round,
    origin: IVec2,
    owned: impl Iterator<Item = IVec2>,
) {
    let mut local = diagonal::Round::default();
    for (&q, &bounds) in &w.bounds {
        local.bounds.insert(q - origin, bounds);
    }
    for q in owned {
        local.feedback.insert(q - origin, w.feedback[&q] - origin);
    }
    diagonal::pipeline(t, diagonal::Layer::Hadamard, &[local]);
}

fn endpoint(
    wall: &WallCheck,
    w: &mut diagonal::Round,
    times: &mut [usize],
) -> Option<AncillaSchedule> {
    // A perpendicular regular edge extends one arm by a single data
    // site. The short arm starts the parity link, so its byproduct can
    // be applied to the arm before the data gate. The long arm starts
    // two ticks after the first link gate and can span two more ticks.
    if wall.arms.len() == 2
        && let Some(long) = wall.arms.iter().position(|a| a.data.len() == 2)
    {
        let short = 1 - long;
        let a = &wall.arms[long];
        let b = &wall.arms[short];
        let q = b.data[0];
        let vertical = a.anc.x != b.anc.x;
        // Phase 5 straddles the next round and leaves one slot open
        // between the two data couplings. Otherwise contact the inward
        // site first, immediately followed by the extension. At the high
        // end of a vertical seam a long arm on the left starts one slot later.
        let leads = if vertical {
            q.y > b.anc.y
        } else {
            a.basis == Basis::Z
        };
        let shift = usize::from(!leads && vertical && a.anc.x < b.anc.x);
        let start = 5 + usize::from(!leads) + shift;
        for (i, (&site, &id)) in a.data.iter().zip(&a.events).enumerate() {
            let outer = if vertical {
                site.y != q.y
            } else {
                site.x != q.x
            };
            times[id] = start + if leads { 2 * i } else { usize::from(outer) };
        }
        times[b.events[0]] = start + 1;
        w.feedback.insert(wall.wire(LINK), b.anc);
        return Some(vec![(start - 2, short, LINK), (start - 1, long, LINK)]);
    }
    if wall.arms.len() > 3 || wall.arms.iter().any(|a| a.data.len() != 1) {
        return None;
    }
    let hub = (0..wall.arms.len()).find(|i| wall.links.iter().all(|m| m.endpoints.contains(i)))?;
    let mut gates = Vec::new();
    for arm in &wall.arms {
        times[arm.events[0]] = 6 + usize::from(arm.anc.y > arm.data[0].y);
    }
    let end = |idx: usize| times[wall.arms[idx].events[0]];
    let mut edges: Vec<_> = wall
        .links
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let [a, b] = m.endpoints;
            (if a == hub { b } else { a }, i)
        })
        .collect();
    edges.sort_by_key(|&(a, _)| end(a));
    for (j, (leaf, i)) in edges.into_iter().enumerate() {
        let a = if wall.links.len() == 1 {
            end(leaf) - 2
        } else {
            end(hub) - 3 + j
        };
        let b = if end(leaf) - 3 == a {
            a + 1
        } else {
            end(leaf) - 3
        };
        if a + 2 > end(leaf) || b + 2 > end(leaf) || a + 3 < end(hub) {
            return None;
        }
        let l = wall.arms.len() + i;
        gates.push((a, hub, l));
        gates.push((b, leaf, l));
        w.feedback.insert(wall.wire(l), wall.wire(leaf));
    }
    Some(gates)
}

fn wall_schedule(
    wall: &mut WallCheck,
    pipes: &[Pipe],
    w: &mut diagonal::Round,
    times: &mut [usize],
) -> Option<AncillaSchedule> {
    let (owner, bas) = wall.pipes[0];
    let key = pipes[owner].key;
    let vertical = key.axis == UDirection::X;
    let parity_x = key.boundary_basis == Basis::Z;
    // Distinguish the two checkerboard phases at a turn. On an
    // unshared corner both like-colored arms touch the same datum.
    // Advancing one cat by a slot separates those visits. The meter
    // couplings also have to precede both of their neighboring cats.
    let early = vertical == parity_x;
    let phase = usize::from(!early);
    let gates = if wall.protected {
        wall.traveling = true;
        let seam = diagonal::Seam { early: 1 };
        w.feedback.insert(wall.wire(LINK), wall.wire(LINK));
        seam.gates(TwoArmCheck::FlaggedCat, 4 + phase)
    } else if bas == key.boundary_basis {
        return endpoint(wall, w, times);
    } else {
        let reverse = early && vertical;
        let start = if early { usize::from(!vertical) } else { 3 };
        let late = usize::from(reverse);
        w.feedback.insert(wall.wire(LINK), wall.wire(late));
        diagonal::Seam { early: 1 - late }.gates(TwoArmCheck::ParityMeter, start)
    };
    for (i, arm) in wall.arms.iter().enumerate() {
        for (&q, &event) in arm.data.iter().zip(&arm.events) {
            let delta = q - arm.anc;
            let up = if vertical { delta.y > 0 } else { delta.x > 0 };
            times[event] = if wall.protected {
                5 + phase + (1 - i) + usize::from(up != parity_x)
            } else if !early {
                5 + (1 - i) + usize::from(up == parity_x)
            } else if vertical {
                1 + 2 * i + usize::from(up)
            } else {
                2 + 2 * (1 - i) + usize::from(up != (i == 1))
            };
        }
    }
    Some(gates)
}

pub(super) fn compile(
    cubes: &[Cube],
    pipes: &[Pipe],
    distance: u32,
    geometry: &mut WallGeometry,
    events: usize,
) -> Result<Templates, CompileError> {
    let mut w = diagonal::Round::default();
    let mut times = vec![0; events];
    let mut schedules = Vec::new();
    let err = || CompileError::SpatialWallSchedule {
        pos: cubes[0].position,
    };
    for wall in &mut geometry.walls {
        let gates = wall_schedule(wall, pipes, &mut w, &mut times).ok_or_else(err)?;
        for i in wall.wires() {
            let mut slots = gates
                .iter()
                .filter(|(_, a, b)| i == *a || i == *b)
                .map(|&(t, _, _)| t)
                .chain(
                    wall.arms
                        .get(i)
                        .into_iter()
                        .flat_map(|arm| arm.events.iter().map(|&id| times[id])),
                );
            let t = slots.next().ok_or_else(err)?;
            let (a, b) = slots.fold((t, t), |(a, b), t| (a.min(t), b.max(t)));
            w.ancilla(wall.wire(i), a, b);
        }
        schedules.push(gates);
    }
    let walls = &geometry.walls;
    let protected_flags = arm_flags(walls, &times);
    let mut compiled = Templates {
        cubes: vec![],
        pipes: vec![],
    };
    for cube in cubes {
        let (patch, init, meas) = build_cube_patch(
            cube.kind,
            cube.connectivity,
            distance,
            LayerSchedule::Compact,
        );
        let patch = diagonal::map_patch(&patch, |basis, delta| {
            diagonal::Layer::Hadamard.offset() + diagonal::bulk(basis, delta)
        });
        let t = compile_scheduled_cube(
            cube.kind,
            cube.connectivity,
            distance,
            cube.rounds,
            (patch, init, meas),
            true,
        )?;
        compiled.cubes.push((cube.position, t));
    }
    bind_shared_corners(geometry, cubes, &mut compiled);
    for (cube, (_, t)) in cubes.iter().zip(&mut compiled.cubes) {
        pipeline(Arc::make_mut(t), &w, cube.origin, std::iter::empty());
    }
    for (p, pipe) in pipes.iter().enumerate() {
        let round = PipeRound {
            p,
            pipe,
            walls,
            schedules: &schedules,
            protected_flags: &protected_flags,
            times: &times,
            wave: Some(&w),
        };
        compiled
            .pipes
            .push((pipe.id, round.compile(&geometry.init, &geometry.meas)?));
    }
    Ok(compiled)
}
