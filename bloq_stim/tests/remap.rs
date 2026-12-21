//! Compare text and absolute measurement updates against native Stim.
//! No simulator is linked into the wheel.

use std::collections::{HashMap, HashSet};
use std::str::FromStr;

use bloq_circuit::NoiseModel;
use bloq_compile::{CompileConfig, CompileContext};
use bloq_stim::{
    BloqStimOptions, StimRemapError, StimRemapOptions, emit_bloq_stim_with, remap_stim_circuit,
};
use bloq_test::{TestFixture, select_test_cases_for_fixture};
use stim::{Circuit, CircuitItem, Gate, GateTarget};

// Keep the native oracle independent of the Rust parser, writer and gate table.
fn compare(text: &str, opts: &StimRemapOptions<'_>) {
    let circuit = Circuit::from_str(text)
        .expect("native Stim parses fixture")
        .flattened();
    let n = circuit.num_qubits() as u32;
    let qubits: HashMap<_, _> = (0..n).map(|q| (q, n - q - 1)).collect();
    let mut source = opts.source_measurement_start;
    let mut destination = opts.destination_measurement_start;
    let mut records = opts.measurement_map.cloned();
    let mut expected = HashMap::new();
    let mut lines = Vec::new();
    for item in circuit {
        let CircuitItem::Instruction(op) = item else {
            unreachable!()
        };
        let count = i64::try_from(op.num_measurements()).expect("small fixture");
        let name = op.name();
        if opts.skip.is_some_and(|skip| skip.contains(name)) {
            source += count;
            continue;
        }
        let mut head = name.to_owned();
        let tag = if opts.honest_t && matches!(name, "S" | "S_DAG") {
            "HONEST_T"
        } else {
            op.tag()
        };
        if !tag.is_empty() {
            bloq_stim::write_stim_tag(&mut head, tag);
        }

        let mut tail = String::new();
        let mut space = true;
        for &t in op.targets() {
            let mapped = if t.is_measurement_record_target()
                && let Some(map) = &records
            {
                let pos = map[&(source + i64::from(t.value()))];
                GateTarget::rec((pos - destination).try_into().expect("short lookback"))
                    .expect("previous record")
            } else if name != "MPAD"
                && let Some(q) = t.qubit_value()
            {
                GateTarget::pauli(qubits[&q], t.pauli_type(), t.is_inverted_result_target())
                    .expect("valid qubit permutation")
            } else {
                t
            };
            if !t.is_combiner() && space {
                tail.push(' ');
            }
            tail.push_str(&mapped.to_string());
            space = !t.is_combiner();
        }

        if name == "OBSERVABLE_INCLUDE"
            && let Some(map) = opts.observable_map
        {
            for index in map.get(&(op.gate_args()[0] as u64)).into_iter().flatten() {
                lines.push(format!("{head}({index}){tail}"));
            }
        } else {
            if !op.gate_args().is_empty() {
                let args = op
                    .gate_args()
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>();
                head.push_str(&format!("({})", args.join(",")));
            }
            lines.push(head + &tail);
        }
        if let Some(map) = &mut records {
            for i in 0..count {
                map.insert(source + i, destination + i);
                expected.insert(source + i, destination + i);
            }
        }
        source += count;
        destination += count;
    }
    let (out, updates) =
        remap_stim_circuit(text, &qubits, opts).expect("remap native Stim fixture");
    let expected_text = lines.join("\n");
    if out != expected_text {
        let difference = out
            .lines()
            .zip(lines.iter())
            .position(|(a, b)| a != b)
            .unwrap_or_else(|| out.lines().count().min(lines.len()));
        panic!(
            "first mismatch at line {}: {:?} vs {:?}",
            difference + 1,
            out.lines().nth(difference),
            lines.get(difference)
        );
    }
    assert_eq!(updates, expected);
}

#[test]
fn every_native_gate_and_alias_matches_fusion_and_measurement_counts() {
    for &gate in Gate::ALL {
        for name in gate.aliases() {
            let alias = name.to_ascii_lowercase();
            if gate == Gate::REPEAT {
                compare(
                    &format!("{alias} 3 {{\n H 0\n}}"),
                    &StimRemapOptions::default(),
                );
                continue;
            }
            let args = match gate {
                Gate::DETECTOR | Gate::QUBIT_COORDS | Gate::SHIFT_COORDS => {
                    "(1, -0.25, +3e-2)".into()
                }
                Gate::OBSERVABLE_INCLUDE => "(5)".into(),
                Gate::I_ERROR | Gate::II_ERROR => "(0.01, 0.02)".into(),
                _ => match gate
                    .num_parens_arguments_range()
                    .first()
                    .copied()
                    .unwrap_or_default()
                {
                    0 => String::new(),
                    n => format!("({})", vec!["0.01"; n.into()].join(", ")),
                },
            };
            let targets = match gate {
                Gate::TICK | Gate::SHIFT_COORDS | Gate::DETECTOR => "",
                Gate::OBSERVABLE_INCLUDE => " X0 !Y1",
                Gate::SPP | Gate::SPP_DAG | Gate::MPP => " !x0*y1 Z2*X3 Y0",
                Gate::E | Gate::ELSE_CORRELATED_ERROR => " X0 Y1 Z2",
                Gate::MPAD => " 0 1 1 0",
                _ => " 0 1 2 3",
            };
            let text =
                format!(" {alias}[tag]{args}{targets} # first\r\n\t{name}[tag]{args}{targets}");
            compare(
                &text,
                &StimRemapOptions {
                    measurement_map: Some(&HashMap::new()),
                    ..Default::default()
                },
            );
        }
    }
}

#[test]
fn padding_bits_survive_qubit_remapping_and_advance_records() {
    let text = "MPAD 0 1\nH 2\nDETECTOR rec[-2] rec[-1]";
    for qubits in [
        HashMap::from([(0, 4), (1, 5), (2, 7)]),
        HashMap::from([(0, 1), (1, 0), (2, 7)]),
        HashMap::from([(2, 7)]),
    ] {
        let (output, records) = remap_stim_circuit(
            text,
            &qubits,
            &StimRemapOptions {
                measurement_map: Some(&HashMap::new()),
                source_measurement_start: 3,
                destination_measurement_start: 8,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(output, "MPAD 0 1\nH 7\nDETECTOR rec[-2] rec[-1]");
        assert_eq!(records, HashMap::from([(3, 8), (4, 9)]));
        assert_eq!(Circuit::from_str(&output).unwrap().num_measurements(), 2);
    }
}

#[test]
fn zero_record_lookbacks_are_invalid_even_with_a_mapping() {
    let initial = HashMap::from([(0, -1)]);
    for measurement_map in [None, Some(&initial)] {
        let options = StimRemapOptions {
            measurement_map,
            ..Default::default()
        };
        for text in ["DETECTOR rec[-0]", "CX rec[-000] 2"] {
            assert!(matches!(
                remap_stim_circuit(text, &HashMap::from([(2, 7)]), &options),
                Err(StimRemapError::Parse { line: 1, .. })
            ));
        }
    }
}

#[test]
fn coordinate_overflow_is_rejected_during_accumulation_and_application() {
    for text in [
        "REPEAT 2 {\n SHIFT_COORDS(0,1e308)\n}",
        "SHIFT_COORDS(1e308)\nDETECTOR(1e308)",
        "SHIFT_COORDS(-1e308)\nQUBIT_COORDS(-1e308) 0",
    ] {
        assert_eq!(
            remap_stim_circuit(text, &HashMap::from([(0, 1)]), &Default::default()),
            Err(StimRemapError::CoordinateOverflow)
        );
    }
}

#[test]
fn extreme_numbers_round_trip_through_stim_without_changing_short_decimals() {
    let text = "DETECTOR(1e62,-1e62,1e-61,-1e-61,1.7976931348623157e308,5e-324)\nX_ERROR(1e-300) 0";
    let (output, _) =
        remap_stim_circuit(text, &HashMap::from([(0, 0)]), &Default::default()).unwrap();
    assert_eq!(
        output,
        format!(
            "DETECTOR({},-1e62,{},-1e-61,1.7976931348623157e308,5e-324)\nX_ERROR(1e-300) 0",
            1e62, 1e-61
        )
    );
    assert_eq!(
        Circuit::from_str(&output).unwrap(),
        Circuit::from_str(text).unwrap()
    );
}

#[test]
fn nested_repeats_apply_shifts_before_fusion_filtering_and_remapping() {
    let text = r"# canonicalization, tags and shifts
QUBIT_COORDS(1, 2, 3) 1
M !0
REPEAT[outer] 2 {
    MZ 1
    H[λ\B\C\n\r#] 1
    H[λ\B\C\n\r#] 2
    REPEAT 3 {
        MPP(.01) !X0 * y1*Z2 X3
        MYY !0 1 2 !3
        MRZ 3
        HERALDED_ERASE(0.125) 0
        HERALDED_PAULI_CHANNEL_1(0.1,0.2,0.3,0.4) 1
        SHIFT_COORDS(0.5,-2,1)
        QUBIT_COORDS(1,2) 3
        DETECTOR(2,3,4,5) rec[-7] rec[-2]
        CNOT rec[-1] 2
        CZ sweep[7] 1
        S[old] 3
        sqrt_z[new] 2
        S_DAG[other] 1
        OBSERVABLE_INCLUDE[o](3) rec[-1] !Y0
        OBSERVABLE_INCLUDE(2) rec[-2]
    }
    M 0
}
M 1";
    compare(text, &StimRemapOptions::default());
    compare(
        text,
        &StimRemapOptions {
            skip: Some(&HashSet::from(["MR".into(), "QUBIT_COORDS".into()])),
            honest_t: true,
            observable_map: Some(&HashMap::from([(3, vec![10, 0, 10])])),
            measurement_map: Some(&HashMap::from([(5, 97)])),
            source_measurement_start: 5,
            destination_measurement_start: 101,
            ..Default::default()
        },
    );
}

#[test]
fn clean_noisy_and_aligned_gallery_text_match_native_stim() {
    let context = CompileContext::new(CompileConfig::new(3));
    let noise = NoiseModel::uniform_depolarizing(0.001);
    for fixture in [
        TestFixture::CNOT,
        TestFixture::CZ,
        TestFixture::ThreeCnots,
        TestFixture::SpatialHadamard,
    ] {
        let case = select_test_cases_for_fixture(fixture).unwrap().remove(0);
        let program = context.compile(&case.build()).unwrap().bloq;
        for aligned in [false, true] {
            for noisy in [false, true] {
                let mut emit = BloqStimOptions::new().with_align_moments(aligned);
                if noisy {
                    emit = emit.with_noise(&noise);
                }
                let text = emit_bloq_stim_with(&program, &emit).unwrap();
                compare(
                    &text,
                    &StimRemapOptions {
                        measurement_map: Some(&HashMap::new()),
                        source_measurement_start: 101,
                        destination_measurement_start: 7,
                        ..Default::default()
                    },
                );
            }
        }
    }
}

#[test]
fn malformed_circuits_are_rejected_before_skipping_or_mapping() {
    let qubits = HashMap::from([(0, 0), (1, 1), (2, 2)]);
    let skip = HashSet::from(["M".into(), "MPP".into(), "CX".into()]);
    for bad in [
        "T 0",
        "UNKNOWN 0",
        "M wrong",
        "H[bad\\x] 1",
        "H[open\nM 0",
        "H(1) 1",
        "M(0.2,0.3) 2",
        "M(1e500) 0",
        "X_ERROR(-.1) 0",
        "M(.e-1) 0",
        "R !0",
        "MR !X0",
        "H 16777216",
        "M 0!1",
        "MPAD 2",
        "MPAD !0",
        "MPAD X1",
        "HERALDED_ERASE 0",
        "HERALDED_PAULI_CHANNEL_1(.1,.1,.1) 1",
        "PAULI_CHANNEL_1(.6,.5,0) 1",
        "DEPOLARIZE2(.1) 1",
        "MXX 0 0",
        "MPP *X1",
        "MPP X1*",
        "MPP X0**X1",
        "MPP 0 1",
        "SPP X0 !1",
        "CX 0",
        "CZ 0 0",
        "CX rec[1] 0",
        "H rec[-1]",
        "CX sweep[-1] 0",
        "DETECTOR 0",
        "DETECTOR rec[-16777216]",
        "OBSERVABLE_INCLUDE(-1) rec[-1]",
        "OBSERVABLE_INCLUDE(1.5)",
        "OBSERVABLE_INCLUDE(3) 2",
        "TICK 0",
        "REPEAT {\nM 0\n}",
        "REPEAT[hi]2 { H 1\n}",
        "REPEAT(2)2 { H 1\n}",
        "REPEAT -1 {\nM 0\n}",
        "REPEAT 2\nM 0\n}",
        "REPEAT 2 {\nM 0",
        "REPEAT 2 3 {\nM 0\n}",
        "}",
        "H 1\n}",
    ] {
        assert!(
            Circuit::from_str(bad).is_err(),
            "native Stim accepted {bad:?}"
        );
        assert!(
            matches!(
                remap_stim_circuit(
                    bad,
                    &qubits,
                    &StimRemapOptions {
                        skip: Some(&skip),
                        ..Default::default()
                    }
                ),
                Err(StimRemapError::Parse { .. })
            ),
            "expected a syntax error for {bad:?}"
        );
    }
}

#[test]
fn bloq_measurement_spellings_and_zero_repeat_have_canonical_results() {
    let text = "MEASURE 0\nREPEAT 0 {\nM 9\nSHIFT_COORDS(4)\n}\nm_z 1\nM_X 0\nM_Y 1\nMR_X 0\nMR_Y 0\nMR_Z 0\nDETECTOR(1) rec[-1]";
    let (out, updates) = remap_stim_circuit(
        text,
        &HashMap::from([(0, 1), (1, 0)]),
        &StimRemapOptions {
            measurement_map: Some(&HashMap::new()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        out,
        "M 1 0\nMX 1\nMY 0\nMRX 1\nMRY 1\nMR 1\nDETECTOR(1) rec[-1]"
    );
    assert_eq!(updates, (0..7).map(|i| (i, i)).collect());
}

#[test]
fn skipped_measurements_leave_gaps_and_prior_records_can_be_overridden() {
    let initial = HashMap::from([(9, 5), (11, 42)]);
    let opts = StimRemapOptions {
        measurement_map: Some(&initial),
        source_measurement_start: 10,
        destination_measurement_start: 21,
        skip: Some(&HashSet::from(["M".into(), "TICK".into()])),
        ..Default::default()
    };
    let text = "M 9\nMX 0\nTICK\nMX 0\nCX rec[-4] 0\nDETECTOR rec[-2] rec[-1]";
    let (out, updates) = remap_stim_circuit(text, &HashMap::from([(0, 2)]), &opts).unwrap();
    assert_eq!(out, "MX 2\nMX 2\nCX rec[-18] 2\nDETECTOR rec[-2] rec[-1]");
    assert_eq!(updates, HashMap::from([(11, 21), (12, 22)]));
    assert_eq!(initial[&11], 42);
    compare(text, &opts);
}

#[test]
fn nested_expansion_and_observable_fanout_are_bounded_before_unrolling() {
    let q = HashMap::from([(0, 1)]);
    let run = |text: &str| remap_stim_circuit(text, &q, &StimRemapOptions::default());
    let nested = |n| format!("{}M 0\n{}", "REPEAT 1 {\n".repeat(n), "}\n".repeat(n));
    assert_eq!(run(&nested(64)).unwrap().0, "M 1");
    assert!(matches!(
        run(&nested(65)),
        Err(StimRemapError::Parse { .. })
    ));
    assert!(matches!(
        run("REPEAT 9223372036854775808 {\nM 0\n}"),
        Err(StimRemapError::Parse { .. })
    ));
    assert!(matches!(
        run("REPEAT 9223372036854775807 {\n REPEAT 4 {\n M 0\n }\n}"),
        Err(StimRemapError::ExpansionLimit(_))
    ));
    assert_eq!(
        run("REPEAT 9223372036854775807 {\n REPEAT 0 { M 0\n }\n}")
            .unwrap()
            .0,
        ""
    );
    let opts = StimRemapOptions {
        observable_map: Some(&HashMap::from([(3, vec![2, 4])])),
        max_expanded_items: 5,
        ..Default::default()
    };
    assert_eq!(
        remap_stim_circuit("OBSERVABLE_INCLUDE(3) rec[-1]", &q, &opts),
        Err(StimRemapError::ExpansionLimit(5))
    );
}

#[test]
fn invalid_mappings_and_offsets_never_wrap_or_saturate() {
    use StimRemapError::*;
    let q = HashMap::from([(0, 1), (1, 1 << 24)]);
    let run = |text, opts| remap_stim_circuit(text, &q, &opts).unwrap_err();
    assert_eq!(run("H 2", StimRemapOptions::default()), UnmappedQubit(2));
    assert_eq!(
        run("H 1", StimRemapOptions::default()),
        QubitOutOfRange(1 << 24)
    );
    let empty = HashMap::new();
    let opts = StimRemapOptions {
        measurement_map: Some(&empty),
        ..Default::default()
    };
    assert_eq!(run("DETECTOR rec[-1]", opts), UnmappedRecord(-1));
    assert_eq!(
        run(
            "M 0",
            StimRemapOptions {
                source_measurement_start: i64::MAX,
                ..opts
            }
        ),
        SourceOverflow
    );
    assert_eq!(
        run(
            "M 0",
            StimRemapOptions {
                destination_measurement_start: i64::MAX,
                ..opts
            }
        ),
        DestinationOverflow
    );
    assert_eq!(
        run(
            "DETECTOR rec[-1]",
            StimRemapOptions {
                source_measurement_start: i64::MIN,
                ..opts
            }
        ),
        SourceOverflow
    );
    for (record, destination, error) in [
        (0, 0, InvalidLookback),
        (1, 0, InvalidLookback),
        (-(1 << 24), 0, InvalidLookback),
        (i64::MIN, 0, LookbackTooLarge),
        (i64::MAX, -1, LookbackOverflow),
    ] {
        let prior = HashMap::from([(-1, record)]);
        assert_eq!(
            remap_stim_circuit(
                "DETECTOR rec[-1]",
                &q,
                &StimRemapOptions {
                    measurement_map: Some(&prior),
                    destination_measurement_start: destination,
                    ..opts
                }
            )
            .unwrap_err(),
            error
        );
    }
    assert_eq!(
        remap_stim_circuit(
            "OBSERVABLE_INCLUDE(18446744073709551616)",
            &q,
            &StimRemapOptions {
                observable_map: Some(&HashMap::new()),
                ..opts
            }
        )
        .unwrap_err(),
        InvalidObservable
    );
}

#[test]
fn empty_lines_escape_sequences_and_skipped_shift_coords_match_stim() {
    for text in [
        "",
        " # no gates\n",
        "\u{000b}H 0\n\u{000c}H 1",
        "H[λ] 0",
        r"H[a\Cb] 0",
        r"H[a\Bb] 0",
        r"H[a\nb\rc] 0",
        "M() 0\nM(0) 1",
        "TICK\nTICK",
        "S[foo] 1\nS[bar] 1",
        "H 1\nSHIFT_COORDS(2,5)\nH 0\nDETECTOR(-2)\nQUBIT_COORDS(1,2,3) 1",
        "MPP !X0*Y1 !Z1\nMXX 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]",
    ] {
        compare(
            text,
            &StimRemapOptions {
                skip: Some(&HashSet::from(["SHIFT_COORDS".into()])),
                honest_t: true,
                ..Default::default()
            },
        );
    }
}
