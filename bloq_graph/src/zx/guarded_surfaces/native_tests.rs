//! Unsigned differential checks for the fixed native gauge planner.

use super::*;

fn make_space(text: &str) -> GuardedSurfaceSpace {
    let source =
        crate::lower_blog_graph_ast_deferred(&crate::parse_blog_program_to_ast(text).unwrap())
            .unwrap()
            .flatten()
            .unwrap()
            .with_zero_min_z()
            .unwrap()
            .fix_shadowed_faces();
    source.validate_source().unwrap();
    let limits = ModuleCertificationLimits::DEFAULT;
    GuardedSurfaceSpace::new(
        GuardedTopology::new(&source, limits).unwrap(),
        &HashMap::new(),
        limits,
    )
    .unwrap()
}

fn canonical(rows: Vec<BooleanRow>, columns: usize) -> Vec<Vec<(usize, DecisionId)>> {
    reduce_boolean_rows(rows, 0..columns, &mut Default::default())
        .unwrap()
        .into_iter()
        .map(BooleanRow::into_terms)
        .collect()
}

const T: &str = include_str!("fixtures/native_t.blog");
const PREPARED: &str = include_str!("../../../assets/t_with_prepared_y.blog");
const MIXED: &str = include_str!("fixtures/native_mixed_t.blog");

#[test]
fn native_reference_branches_preserve_spaces_and_avoid_self_wait() {
    let t = T;
    let tdg = t.replace("resolve 5 if !t0", "resolve 5 if t0");
    let feedback = t.replace("resolve 5 if !t0", "resolve 5 if !t0\n  feedback X 1 -> +Z");
    let lateral_h = t
        .replace("1: XZX", "1: ZXZ")
        .replace("  1 -> +X", "  1 -H> +X");
    let reversed = lateral_h.replace("measure 1 -> +X", "measure 4 -> -X");
    let delayed = t.replace(
        "5: XY [1, 0, 2]",
        "5: XY [1, 0, 4]\n  6: XZX [1, 0, 2] height=d-1\n  7: XZX [1, 0, 3]\n  6 -> 7\n  7 -> 5",
    );
    let walked = t.replace(
        "5: XY [1, 0, 2]",
        "5: XY [2, 1, 4]\n  6: walk XZX [1, 0, 2] -> [2, 1, 3]\n  [2, 1, 3] -> 5",
    );
    let rotated = t.replace(
        "5: XY [1, 0, 2]",
        "5: XY [2, 0, 4]\n  6: rotate X [1, 0, 2] -> [2, 0, 3]\n  [2, 0, 3] -> 5",
    );
    let dual = t
        .replace("4: XZX", "4: ZXZ")
        .replace("  1 -> +X", "  1 -H> +X")
        .replace("3 -> +Z", "3 -H> +Z")
        .replace("4 -> +Z", "4 -H> +Z");
    let zy = dual
        .replace("5: XY", "5: ZY")
        .replace("4 -H> +Z", "4 -> +Z")
        .replace("resolve 5 if !t0", "resolve 5 if !t0\n  feedback Z 4 -> +Z");
    let yz = zy
        .replace("5: ZY", "5: YZ")
        .replace("resolve 5 if !t0", "resolve 5 if t0");
    let zx = PREPARED;
    let xz = zx
        .replace("7: ZX", "7: XZ")
        .replace("7 if mzz", "7 if !mzz");
    for text in [
        zx, &xz, &zy, &yz, &delayed, &walked, &rotated, &dual, t, &tdg, &lateral_h, &reversed,
        MIXED, &feedback,
    ] {
        let mut actual = make_space(text);
        let gauges = actual
            .certify_native_gauges()
            .unwrap()
            .unwrap_or_else(|| panic!("native gauge certificate for {text}"));
        let resolved = actual
            .topology
            .resolves
            .iter()
            .map(|(pos, _)| pos.to_array())
            .collect();
        let mut reference = actual.clone();
        reference.native_gauges = Some(gauges.clone());
        let mut reference_rows = reference.rows.clone();
        reference
            .fill_selective(&mut reference_rows, &resolved)
            .unwrap();
        assert!(
            reference_rows
                .iter()
                .all(|row| row.terms().iter().all(|&(_, bit)| bit == ONE))
        );
        // Equality of these linear functionals proves the protected-zero kernel is fixed.
        assert!(reference_rows.iter().all(|row| {
            gauges.iter().all(|gauge| {
                row.get(gauge.lambda)
                    == actual
                        .coordinates
                        .get(row, gauge.generator.last().unwrap() - 1)
            })
        }));
        let mut actual_rows = actual.rows.clone();
        actual.fill_selective(&mut actual_rows, &resolved).unwrap();
        let mut incremental = reference.clone();
        let mut fallback = reference;
        incremental.plan_causal_readouts::<true, true>().unwrap();
        if text == feedback {
            assert!(
                incremental
                    .surfaces
                    .iter()
                    .any(|surface| !surface.feedbacks.is_empty())
            );
        }
        fallback
            .plan_causal_readouts_with_fast_path::<true, true, true>(0)
            .unwrap();
        tests::assert_same_raw_plan(&fallback, &incremental);
        if text == zy || text == yz || text == zx || text == xz {
            let mut signed = incremental.clone();
            signed.lift_native_surfaces().unwrap();
            let actions = signed.topology.source.actions();
            let mut changed = false;
            for surface in signed.surfaces.clone() {
                let expected = signed
                    .feedbacks::<false>(&surface.row, &actions, &HashMap::new())
                    .unwrap();
                assert_eq!(surface.feedbacks, expected);
                changed |= expected.iter().any(|&(_, v)| v != ZERO && v != ONE);
            }
            assert!(changed, "lifted cap must carry the conditional sign");
        }
        let physical = 2 * actual.columns.len();
        for assignment in 0..1usize << actual.topology.variables.len() {
            let evaluate = |root| {
                actual
                    .topology
                    .diagram
                    .evaluate(root, |variable| assignment & (1 << variable) != 0)
            };
            let evaluated = actual_rows
                .iter()
                .filter(|row| evaluate(row.active))
                .map(|row| {
                    BooleanRow::from_terms(
                        ONE,
                        row.terms()
                            .iter()
                            .filter_map(|&(column, bit)| evaluate(bit).then_some((column, ONE))),
                    )
                })
                .collect::<Vec<_>>();
            let lift = |row: &BooleanRow| {
                let mut lifted = BooleanRow::from_terms(
                    row.active,
                    row.terms()
                        .iter()
                        .copied()
                        .filter(|&(column, _)| column < physical),
                );
                for (gauge, &(_, selector)) in gauges.iter().zip(&actual.topology.resolves) {
                    if !evaluate(selector) && row.get(gauge.lambda) == ONE {
                        for &(column, _) in gauge.row(&actual.coordinates).terms() {
                            lifted.set(column, if lifted.get(column) == ONE { ZERO } else { ONE });
                        }
                    }
                }
                lifted
            };
            let expected = canonical(evaluated.clone(), physical);
            assert_eq!(
                canonical(reference_rows.iter().map(lift).collect(), physical),
                expected
            );
            let mut with_plan = evaluated;
            with_plan.extend(
                incremental
                    .surfaces
                    .iter()
                    .map(|surface| lift(&surface.row)),
            );
            assert_eq!(canonical(with_plan, physical), expected);
        }
    }
}

#[test]
fn native_certificate_rejects_symbolic_relations() {
    let mut space = make_space(T);
    assert_eq!(
        space
            .certify_native_gauges()
            .unwrap()
            .expect("native gauge certificate")
            .len(),
        1
    );
    let column = space.rows[0].terms()[0].0;
    space.rows[0].set(column, space.topology.resolves[0].1);
    assert!(space.certify_native_gauges().unwrap().is_none());
    assert!(space.native_gauges.is_none());
}

#[test]
fn native_transport_rejects_unpaired_walls_and_crossed_selectors() {
    let t = T;
    let delayed = t.replace(
        "5: XY [1, 0, 2]",
        "5: XY [1, 0, 3]\n  6: XZX [1, 0, 2]\n  6 -> +Z",
    );
    for text in [
        PREPARED.replace(
            "resolve 7 if mzz",
            "observed = measure 4 -> +X\nresolve 7 if mzz",
        ),
        PREPARED.replace("[2, 1, 1] -> +Z", "[2, 1, 1] -H> +Z"),
        t.replace("3 -> +Z", "3 -H> +Z"),
        t.replace("4 -> +Z", "4 -H> +Z"),
        delayed.replace("6 -> +Z", "6 -H> +Z"),
        MIXED
            .replace("resolve 12 if !t0", "resolve 12 if !t2")
            .replace("resolve 16 if !t2", "resolve 16 if !t0"),
        delayed.replace("resolve 5 if !t0", "resolve 5 if !t0\n  feedback X 4 -> +Z"),
    ] {
        let mut space = make_space(&text);
        assert!(space.certify_native_gauges().unwrap().is_none(), "{text}");
        assert!(space.native_gauges.is_none());
    }
}
