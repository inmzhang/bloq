//! Physical slot, detector and signed observable regressions.
use super::*;
use bloq_graph::CubeKind;

const SINGLE: SpatialYHost = SpatialYHost {
    faces: Connectivity::ISOLATED,
    junction: false,
    opposed: false,
};

/// Physical CX visits in time order. Even coordinates identify ancillas.
fn cx_visits(circuit: &CoordCircuit) -> Vec<(usize, IVec2, IVec2)> {
    use bloq_circuit::Op;
    let mut tick = 0;
    let mut visits = Vec::new();
    for op in circuit.body(circuit.entry_body()).unwrap().ops() {
        match op {
            Op::Tick => tick += 1,
            Op::Gate {
                gate: GateType::CX,
                qubits,
            } => {
                visits.extend(qubits.as_chunks::<2>().0.iter().map(|&[a, b]| (tick, a, b)));
            }
            _ => {}
        }
    }
    visits
}

#[test]
fn a_chain_keeps_the_native_clock_outside_the_transition() {
    use super::super::{build_cube_patch, utils::make_surface_code_chunk};
    use crate::signature::LayerSchedule;
    let d = 9;
    let axis = Direction::XPLUS;
    let conn = Connectivity::ISOLATED
        .with_pipe(axis)
        .with_pipe(axis.negate());
    let (patch, _, _) = build_cube_patch(CubeKind::XZX, conn, d, LayerSchedule::Padded);
    let native = make_surface_code_chunk(&patch, None, None).unwrap();
    for (dir, radius) in [(None, 0), (Some(axis), 3), (Some(axis.negate()), 3)] {
        let caps = dir.map_or(Connectivity::ISOLATED, |d| {
            Connectivity::ISOLATED.with_pipe(d)
        });
        let template = cube(CubeKind::XZX, conn, d, caps).unwrap();
        let outside = |&(_, a, b): &(usize, IVec2, IVec2)| {
            let x = if a.x % 2 == 0 { a.x } else { b.x };
            dir.is_none_or(|side| (if side == axis { 2 * d as i32 - x } else { x }) > 2 * radius)
        };
        let expected: crate::FxSet<_> = cx_visits(&native.circuit)
            .into_iter()
            .filter(outside)
            .collect();
        let mut rounds = vec![crate::FxSet::default(); d as usize];
        for (tick, a, b) in cx_visits(&template.program_template.circuit)
            .into_iter()
            .filter(outside)
        {
            rounds[tick / 7].insert((tick % 7, a, b));
        }
        assert!(!expected.is_empty());
        assert!(rounds.iter().all(|round| *round == expected), "{dir:?}");
    }
}

#[test]
fn opposed_host_keeps_the_center_on_the_junction_clock() {
    let faces = Connectivity::ISOLATED
        .with_pipe(Direction::XPLUS)
        .with_pipe(Direction::XMINUS);
    let template = cube(CubeKind::XZX, faces, 9, faces).unwrap();
    // Use both central check columns, clear of the transition at either end.
    let mut central = 0;
    for (tick, a, b) in cx_visits(&template.program_template.circuit) {
        let (anc, q, order) = if a.x % 2 == 0 {
            (a, b, [1, 4, 3, 5])
        } else {
            (b, a, [1, 2, 3, 5])
        };
        if anc.x == 8 || anc.x == 10 {
            central += 1;
            let i = usize::from(q.x > anc.x) + 2 * usize::from(q.y < anc.y);
            assert_eq!(tick % 7, order[i]);
        }
    }
    assert!(central > 0);
}

#[test]
fn extension_hooks_turn_at_the_moving_front_and_far_diagonal() {
    let d = 7;
    let template = compile(Direction::XMINUS, Basis::X, d, SINGLE, d, None).unwrap();
    let mut visits = BTreeMap::<_, Vec<_>>::new();
    for (tick, a, b) in cx_visits(&template.program_template.circuit) {
        let (anc, q) = if a.x % 2 == 0 { (a, b) } else { (b, a) };
        // In cap-local coordinates the two wall arms lie at x=-2,0.
        let h = anc.x / 2 + 1;
        let y = anc.y / 2;
        if (2..d as i32).contains(&h) && (1..d as i32).contains(&y) {
            assert_eq!(a == anc, (h + y) % 2 != 0, "only X checks control the CX");
            visits.entry(((tick / 7) as i32, h, y)).or_default().push(q);
        }
    }
    assert_eq!(visits.len(), (d * (d - 1) * (d - 2)) as usize);
    for ((t, h, y), path) in visits {
        let [first, second, third, last] = path[..] else {
            panic!("incomplete check at {t},{h},{y}")
        };
        let k = d as i32 - t;
        let horizontal = if (h + y) % 2 == 0 {
            y < k && h + y <= d as i32
        } else {
            y >= k
        };
        assert_eq!(third.y == last.y, horizontal, "round {t} check ({h},{y})");
        assert_eq!(
            second - first,
            last - third,
            "expected a zigzag, round {t} check ({h},{y})"
        );
    }
}

#[test]
fn cap_carries_the_signed_y_to_x_flow_on_the_host_edge() {
    use bloq_stim::StimFlowVerifier;

    // Restrict the logical strings to the edge touching the cap. The
    // horizontal string meets the vertical one at the middle data site.
    for (d, width) in [(3, 3), (5, 2), (5, 5), (7, 8)] {
        for temporal in [Basis::X, Basis::Z] {
            for dir in Direction::iter().filter(|dir| dir.is_spatial()) {
                let host = SpatialYHost {
                    faces: Connectivity::ISOLATED
                        .with_pipe(Direction::ZMINUS)
                        .with_pipe(Direction::ZPLUS),
                    ..SINGLE
                };
                let cap = compile(dir, temporal, d, host, width, None).unwrap();
                let entry = cap
                    .observable_gateway
                    .lookup_ref(LocalStabilizer::new(
                        Pauli::Y,
                        Connectivity::ISOLATED.with_pipe(dir),
                    ))
                    .unwrap();
                let face = Face::new(dir.negate(), temporal, d);
                let edge = |y| face.local(data((face.d - 1, y)));
                let middle = face.d / 2;
                let input = PauliMap::from_unique_entries((0..face.d).map(|y| {
                    (
                        edge(y),
                        if y == middle {
                            Pauli::Y
                        } else {
                            temporal.flip().into()
                        },
                    )
                }));
                let output = PauliMap::from_unique_entries([(edge(middle), temporal.into())]);
                let flow = Flow::new(input, output)
                    .with_sign(entry.sign)
                    .with_measurements(
                        entry
                            .measurements
                            .iter()
                            .flat_map(|c| c.measurements.iter().copied()),
                    );
                Chunk {
                    circuit: cap.program_template.circuit.clone(),
                    flows: vec![flow],
                }
                .verify_flows(None, None)
                .unwrap_or_else(|e| panic!("d={d}, w={width}, {dir}, {temporal:?}: {e}"));
            }
        }
    }
}

#[test]
fn cancellation_stops_the_next_seam_advance() {
    let token = CancellationToken::new();
    let mut cap = Cap::prepare(
        Face::new(Direction::XPLUS, Basis::X, 5),
        5,
        SINGLE,
        Some(&token),
    )
    .unwrap();
    cap.round(5).unwrap();
    token.cancel();
    assert!(cap.round(4).unwrap_err().is_cancelled());
}
