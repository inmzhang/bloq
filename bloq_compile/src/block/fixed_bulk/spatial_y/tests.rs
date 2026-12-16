//! Physical slot, detector and signed observable regressions.
use super::*;
use bloq_graph::CubeKind;

fn single(faces: Connectivity) -> SpatialYHost {
    SpatialYHost {
        faces,
        opposed: false,
    }
}

/// Collect emitted couplings relative to the patch center, including
/// their physical slot and control direction.
fn host_couplings(
    template: &CompiledTemplate,
    d: u32,
    include: impl Fn(IVec2) -> bool,
) -> Vec<crate::FxSet<(usize, IVec2, IVec2)>> {
    use bloq_circuit::Op;
    let circuit = &template.program_template.circuit;
    let ops = circuit.body(circuit.entry_body()).unwrap().ops();
    let mut rounds = vec![crate::FxSet::default(); d as usize];
    let center = IVec2::splat(d as i32);
    for (t, moment) in ops.split(|op| matches!(op, Op::Tick)).enumerate() {
        for op in moment {
            let Op::Gate {
                gate: GateType::CX,
                qubits,
            } = op
            else {
                continue;
            };
            for &[a, b] in qubits.as_chunks::<2>().0 {
                let anc = if a.x % 2 == 0 { a } else { b };
                if include(anc - center) {
                    rounds[t / (SLOTS + 2)].insert((t % (SLOTS + 2), a - center, b - center));
                }
            }
        }
    }
    rounds
}

#[test]
fn uncapped_cubes_and_checks_beyond_the_rim_keep_the_native_slots() {
    use crate::signature::LayerSchedule;
    let d = 9;
    let center = IVec2::splat(d as i32);
    for (kind, axis) in [
        (CubeKind::XZX, Direction::XPLUS),
        (CubeKind::ZXZ, Direction::XPLUS),
        (CubeKind::ZXX, Direction::YPLUS),
        (CubeKind::XZZ, Direction::YPLUS),
    ] {
        let conn = Connectivity::ISOLATED
            .with_pipe(axis)
            .with_pipe(axis.negate());
        let (native, _, _) = super::super::build_cube_patch(kind, conn, d, LayerSchedule::Compact);
        for dir in [None, Some(axis), Some(axis.negate())] {
            let caps = dir.map_or(Connectivity::ISOLATED, |dir| {
                Connectivity::ISOLATED.with_pipe(dir)
            });
            let template = cube(kind, conn, d, caps).unwrap();
            let outside = |pos: IVec2| {
                dir.is_none_or(|dir| {
                    let n = dir.to_ivec3().truncate();
                    let radius = if kind.z() == Basis::X
                        && matches!(dir, Direction::XPLUS | Direction::YMINUS)
                    {
                        3
                    } else {
                        5
                    };
                    d as i32 - pos.dot(n) > 2 * radius
                })
            };
            let mut expected = crate::FxSet::default();
            for tile in native.tiles() {
                let m = tile.measure_qubit() - center;
                if !outside(m) {
                    continue;
                }
                for (i, q) in tile.data_slots().iter().enumerate() {
                    if let Some(q) = q {
                        let q = *q - center;
                        let (a, b) = if tile.basis() == Basis::X {
                            (m, q)
                        } else {
                            (q, m)
                        };
                        expected.insert((i + 1, a, b));
                    }
                }
            }
            assert!(!expected.is_empty());
            for actual in host_couplings(&template, d, outside) {
                assert_eq!(actual, expected, "{kind:?} {dir:?}");
            }
        }
    }
}

#[test]
fn opposed_host_keeps_the_center_on_the_junction_clock() {
    let faces = Connectivity::ISOLATED
        .with_pipe(Direction::XPLUS)
        .with_pipe(Direction::XMINUS);
    for d in [9, 11, 13, 15, 17] {
        let template = cube(CubeKind::XZX, faces, d, faces).unwrap();
        let rounds = host_couplings(&template, d, |pos| pos.x.abs() <= d as i32 - 8);
        // Away from the three transition columns nearest each end,
        // all X checks use 1435 and all Z checks use 1235 (NW, NE, SW, SE).
        assert!(!rounds[0].is_empty());
        for &(slot, a, b) in &rounds[0] {
            let (delta, order) = if a.x % 2 != 0 {
                (b - a, [1, 4, 3, 5])
            } else {
                (a - b, [1, 2, 3, 5])
            };
            let i = usize::from(delta.x > 0) + 2 * usize::from(delta.y < 0);
            assert_eq!(slot, order[i]);
        }
        assert!(rounds.iter().all(|round| round == &rounds[0]));
    }
}

#[test]
fn ordinary_checks_use_native_reset_measurement_and_cx_direction_in_both_frames() {
    let d = 3u32;
    for temporal in [Basis::X, Basis::Z] {
        let faces = Connectivity::ISOLATED
            .with_pipe(Direction::XPLUS)
            .with_pipe(Direction::ZMINUS)
            .with_pipe(Direction::ZPLUS);
        let tpl = compile(Direction::XMINUS, temporal, d, single(faces), d, None).unwrap();
        let face = Face::new(Direction::XPLUS, temporal, d);
        let circuit = &tpl.program_template.circuit;
        let body = circuit.body(circuit.entry_body()).unwrap();

        let canonical = |q| face.to_canonical(q + (2 * face.d + 2) * face.normal);
        for (t, tick) in body
            .ops()
            .split(|op| matches!(op, bloq_circuit::Op::Tick))
            .enumerate()
        {
            use bloq_circuit::Op;
            let k = face.d - (t / (SLOTS + 2)) as i32;
            let is_wall = |a: IVec2| {
                a.x % 2 == 0
                    && a.y % 2 == 0
                    && (face.d..=face.d + 1).contains(&(a.x / 2))
                    && (k..face.d).contains(&(a.y / 2))
            };
            let ordinary = |q| {
                let a = canonical(q);
                (a.x % 2 == 0 && a.y % 2 == 0 && !is_wall(a))
                    .then(|| face.basis(checker(a.x / 2, a.y / 2)))
            };
            for op in tick {
                match op {
                    Op::Gate {
                        gate: GateType::CZ,
                        qubits,
                    } => {
                        for &[anc, _] in qubits.as_chunks::<2>().0 {
                            assert!(is_wall(canonical(anc)), "CZ at {anc:?} in tick {t}");
                        }
                    }
                    Op::Gate {
                        gate: GateType::CX,
                        qubits,
                    } => {
                        for &[a, b] in qubits.as_chunks::<2>().0 {
                            if let Some(basis) = ordinary(a) {
                                assert_eq!(basis, Basis::X, "CX control {a:?} in tick {t}");
                            }
                            if let Some(basis) = ordinary(b) {
                                assert_eq!(basis, Basis::Z, "CX target {b:?} in tick {t}");
                            }
                        }
                    }
                    Op::Gate { gate, qubits } => {
                        for basis in qubits.iter().copied().filter_map(ordinary) {
                            assert_eq!(*gate, reset_gate(basis));
                        }
                    }
                    Op::Measure { basis, qubits, .. } => {
                        for b in qubits.iter().copied().filter_map(ordinary) {
                            assert_eq!(*basis, PauliBasis::from(b));
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

#[test]
fn extension_hooks_turn_at_the_moving_front_and_far_diagonal() {
    use bloq_circuit::Op;
    let d = 7;
    let faces = Connectivity::ISOLATED.with_pipe(Direction::XPLUS);
    let template = compile(Direction::XMINUS, Basis::X, d, single(faces), d, None).unwrap();
    let circuit = &template.program_template.circuit;
    let ops = circuit.body(circuit.entry_body()).unwrap().ops();
    let mut visits = BTreeMap::<_, Vec<_>>::new();
    for (tick, moment) in ops.split(|op| matches!(op, Op::Tick)).enumerate() {
        let t = (tick / (SLOTS + 2)) as i32;
        for op in moment {
            let Op::Gate {
                gate: GateType::CX,
                qubits,
            } = op
            else {
                continue;
            };
            for &[a, b] in qubits.as_chunks::<2>().0 {
                let (anc, q) = if a.x % 2 == 0 { (a, b) } else { (b, a) };
                // In cap-local coordinates the two wall arms lie at x=-2,0.
                let h = anc.x / 2 + 1;
                let y = anc.y / 2;
                if (2..d as i32).contains(&h) && (1..d as i32).contains(&y) {
                    visits.entry((t, h, y)).or_default().push(q);
                }
            }
        }
    }
    assert_eq!(visits.len(), (d * (d - 1) * (d - 2)) as usize);
    for ((t, h, y), path) in visits {
        let [a, b, c, e] = path[..] else {
            panic!("incomplete check at {t},{h},{y}")
        };
        let k = d as i32 - t;
        let horizontal = if (h + y) % 2 == 0 {
            y < k && h + y <= d as i32
        } else {
            y >= k
        };
        assert_eq!(c.y == e.y, horizontal, "round {t} check ({h},{y})");
        assert_eq!(b - a, e - c, "expected a zigzag, round {t} check ({h},{y})");
    }
}

fn mul_single(phase: &mut u8, lhs: &mut Pauli, rhs: Pauli) {
    *phase = (*phase + lhs.product_phase(rhs)) & 3;
    *lhs = *lhs ^ rhs;
}

/// Conjugate a signed tensor product, multiplying the image of the
/// control before the image of the target to preserve their phase.
fn conj_two_qubit(
    phase: &mut u8,
    paulis: &mut BTreeMap<[i32; 2], Pauli>,
    gate: GateType,
    c: [i32; 2],
    t: [i32; 2],
) {
    let mut control = paulis.remove(&c).unwrap_or(Pauli::I);
    let target = paulis.remove(&t).unwrap_or(Pauli::I);
    let axis = match gate {
        GateType::CX => Pauli::X,
        GateType::CZ => Pauli::Z,
        _ => unreachable!(),
    };
    let mut propagated = if control & Pauli::X { axis } else { Pauli::I };
    if target.anticommutes(axis) {
        mul_single(phase, &mut control, Pauli::Z);
    }
    mul_single(phase, &mut propagated, target);
    if control != Pauli::I {
        paulis.insert(c, control);
    }
    if propagated != Pauli::I {
        paulis.insert(t, propagated);
    }
}

#[test]
fn algebraic_spatial_y_gateway_propagates_exact_signed_y_to_x() {
    for d in [3, 5, 7, 9] {
        for width in [2, d, d + 1] {
            for temporal in [Basis::X, Basis::Z] {
                for dir in Direction::iter().filter(|dir| dir.is_spatial()) {
                    check_gateway(d, width, temporal, dir);
                }
            }
        }
    }
}

fn check_gateway(d: u32, width: u32, temporal: Basis, dir: Direction) {
    use bloq_circuit::Op;
    let host_faces = Connectivity::ISOLATED
        .with_pipe(Direction::ZMINUS)
        .with_pipe(Direction::ZPLUS)
        .with_pipe(dir.negate());
    let template = compile(dir, temporal, d, single(host_faces), width, None).unwrap_or_else(|e| {
        panic!("compile failed for d={d} width={width} temporal={temporal:?} dir={dir:?}: {e:?}")
    });
    let entry = template
        .observable_gateway
        .lookup_ref(LocalStabilizer::new(
            Pauli::Y,
            Connectivity::ISOLATED.with_pipe(dir),
        ))
        .expect("spatial-Y gateway entry exists");
    let mut selected: std::collections::BTreeSet<u32> = entry
        .measurements
        .iter()
        .flat_map(|cm| cm.measurements.iter().copied())
        .collect();
    let face = Face::new(dir.negate(), temporal, d);
    let di = d as i32;
    let middle = di / 2;

    let mut paulis = BTreeMap::<[i32; 2], Pauli>::new();
    for x in 0..di {
        paulis.insert(
            face.local(data((x, middle))).to_array(),
            Pauli::from(temporal),
        );
    }
    let mut phase: u8 = 0;

    let circuit = &template.program_template.circuit;
    let ops = circuit.body(circuit.entry_body()).unwrap().ops();
    for op in ops.iter().rev() {
        match op {
            Op::Tick => {}
            Op::Gate { gate, qubits } => match gate {
                GateType::CX | GateType::CZ => {
                    for &[c, t] in qubits.as_chunks::<2>().0.iter().rev() {
                        conj_two_qubit(&mut phase, &mut paulis, *gate, c.to_array(), t.to_array());
                    }
                }
                GateType::RX | GateType::RY | GateType::RZ => {
                    let rb = match gate {
                        GateType::RX => Pauli::X,
                        GateType::RY => Pauli::Y,
                        GateType::RZ => Pauli::Z,
                        _ => unreachable!(),
                    };
                    for &q in qubits {
                        let key = q.to_array();
                        let cur = paulis.get(&key).copied().unwrap_or(Pauli::I);
                        assert!(
                            cur == Pauli::I || cur == rb,
                            "d={d} width={width} temporal={temporal:?} dir={dir:?}: reset {gate:?} on {q:?} anticommutes with {cur:?}"
                        );
                        paulis.remove(&key);
                    }
                }
                other => panic!("unexpected gate {other:?}"),
            },
            Op::Measure {
                basis,
                qubits,
                measurements,
                ..
            } => {
                let mb = Pauli::from(*basis);
                for (&q, &id) in qubits.iter().zip(measurements.iter()).rev() {
                    let key = q.to_array();
                    let cur = paulis.get(&key).copied().unwrap_or(Pauli::I);
                    assert!(
                        !cur.anticommutes(mb),
                        "d={d} width={width} temporal={temporal:?} dir={dir:?}: measurement {id} ({basis:?} on {q:?}) anticommutes with {cur:?}"
                    );
                    if selected.contains(&id) {
                        let mut p = cur;
                        mul_single(&mut phase, &mut p, mb);
                        if p == Pauli::I {
                            paulis.remove(&key);
                        } else {
                            paulis.insert(key, p);
                        }
                    }
                }
            }
            Op::ConditionalPauli(corrections) => {
                // Conjugating an anticommuting observable adds the control
                // record to its parity. Two such contributions cancel.
                for correction in corrections {
                    if paulis
                        .get(&correction.target.to_array())
                        .is_some_and(|p| p.anticommutes(correction.pauli.into()))
                        && !selected.remove(&correction.control)
                    {
                        selected.insert(correction.control);
                    }
                }
            }
            other => panic!("unexpected op {other:?}"),
        }
    }

    let host_z = Pauli::from(temporal.flip());
    for y in 0..di {
        for x in [middle, di - 1] {
            let key = face.local(data((x, y))).to_array();
            let mut p = paulis.get(&key).copied().unwrap_or(Pauli::I);
            mul_single(&mut phase, &mut p, host_z);
            if p == Pauli::I {
                paulis.remove(&key);
            } else {
                paulis.insert(key, p);
            }
        }
    }

    let mut expected = BTreeMap::new();
    for i in 0..di {
        expected.insert(face.local(data((middle, i))).to_array(), host_z);
        expected.insert(
            face.local(data((i, middle))).to_array(),
            Pauli::from(temporal),
        );
    }
    expected.insert(face.local(data((middle, middle))).to_array(), Pauli::Y);
    assert_eq!(
        paulis, expected,
        "d={d} width={width} temporal={temporal:?} dir={dir:?}: Pauli support mismatch"
    );
    let expected_phase = if entry.sign { 2 } else { 0 };
    assert_eq!(
        phase, expected_phase,
        "d={d} width={width} temporal={temporal:?} dir={dir:?}: phase mismatch (got {phase}, expected {expected_phase})"
    );
}

#[test]
fn cancellation_stops_the_opening_and_the_next_seam_advance() {
    let token = CancellationToken::new();
    let faces = Connectivity::ISOLATED.with_pipe(Direction::XPLUS);
    let mut cap = Cap::prepare(
        Face::new(Direction::XPLUS, Basis::X, 5),
        5,
        single(faces),
        Some(&token),
    )
    .unwrap();
    cap.round(5).unwrap();
    token.cancel();
    assert!(cap.round(4).unwrap_err().is_cancelled());
    assert!(
        compile(
            Direction::XMINUS,
            Basis::X,
            5,
            single(faces),
            5,
            Some(&token)
        )
        .unwrap_err()
        .is_cancelled()
    );
}
