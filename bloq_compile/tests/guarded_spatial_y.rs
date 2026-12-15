//! Guarded caps must not stall earlier layers or couple independent selectors.

use std::fmt::Write;

use bloq_graph::BlockGraph;
use bloq_stim::{BloqStimOptions, emit_bloq_stim_with};
use glam::IVec3;

fn check_pinned(program: &bloq_ir::Bloq) {
    for aligned in [false, true] {
        let text =
            emit_bloq_stim_with(program, &BloqStimOptions::new().with_align_moments(aligned))
                .expect("pinned graph emits Stim");
        let circuit: stim::Circuit = text.parse().expect("emitted circuit parses");
        circuit
            .detector_error_model()
            .expect("detectors are deterministic");
    }
}

#[test]
fn preparation_does_not_wait_for_the_next_layers_selector() {
    for preparation in ["Y", "XZX"] {
        let graph = BlockGraph::from_blog_text(&format!(
            "BLOG 1.0
module main {{
  10: ZXZ [3,0,0]
  0: {preparation} [0,0,0]
  2: Y [0,0,2]
  branch cap {{
    false {{
      1: XZX [0,0,1]
      0 -> 1
      1 -> 2
    }}
    true {{
      3: XZX [0,0,1]
      4: Y [1,0,1]
      0 -> 3
      3 -> 4
      3 -> 2
    }}
  }}
  m = measure 10
  resolve cap if m
}}"
        ))
        .unwrap();
        for d in [3, 5] {
            let program = bloq_compile::compile(&graph, d).unwrap();
            program.validate().unwrap();
            let mut starts = program
                .nodes()
                .filter(|(_, node)| node.block_members().iter().any(|m| m.pos == IVec3::ZERO));
            let (start, node) = starts.next().unwrap();
            assert!(starts.next().is_none(), "the preparation must be shared");
            assert!(node.try_quantum().unwrap().guards.is_empty());
            assert!(program.top().incoming(start).next().is_none());
            for capped in [false, true] {
                let pinned = program
                    .pin_membership(&[("cap".to_owned(), capped)].into())
                    .unwrap();
                check_pinned(&pinned);
                let vm = bloq_vm::lower(&pinned, &Default::default()).unwrap();
                if preparation == "Y" {
                    let prep = vm
                        .tasks
                        .iter()
                        .find(|t| t.source == Some(bloq_vm::SourceRole::PreparedY))
                        .unwrap();
                    // Transition and closing rounds plus ceil(d/2) bulk rounds.
                    assert_eq!(prep.duration, f64::from(14 + 6 * d.div_ceil(2)));
                }
            }
        }
    }
}

fn fixed_row(selectors: i32, toggle: bool) -> BlockGraph {
    let mut source = String::from(
        "BLOG 1.0
module main {
  599: Y [-1,0,1]
  599 -> 0
",
    );
    for x in 0..=3 * (selectors - 1) {
        writeln!(source, "  {x}: XZX [{x},0,1]").expect("write to String");
        if x > 0 {
            writeln!(source, "  {} -> {x}", x - 1).expect("write to String");
        }
    }
    for i in 0..selectors {
        let x = 3 * i;
        let (control, a, b, left, right) = (100 + i, 200 + i, 300 + i, 400 + i, 500 + i);
        writeln!(
            source,
            "  {control}: ZXZ [{x},0,0]
  branch cap{i} {{
    false {{
      {a}: XZX [{x},0,2]
      {x} -> {a}"
        )
        .expect("write to String");
        if !toggle {
            writeln!(
                source,
                "      {left}: Y [{},0,2]\n      {a} -> {left}",
                x - 1
            )
            .expect("write to String");
        }
        writeln!(
            source,
            "    }}
    true {{
      {b}: XZX [{x},0,2]
      {x} -> {b}
      {right}: Y [{},0,2]
      {b} -> {right}
    }}
  }}
  m{i} = measure {control}
  resolve cap{i} if m{i}",
            x + 1
        )
        .expect("write to String");
    }
    source.push_str("}\n");
    BlockGraph::from_blog_text(&source).expect("guarded row parses")
}

#[test]
fn fixed_capped_row_does_not_multiply_choices_above_it() {
    // 2^13 exceeds the default limit on local structural patterns.
    // Every vertical seam needs its own choice, independent of the rest.
    for toggle in [false, true] {
        let graph = fixed_row(13, toggle);
        let program = bloq_compile::compile(&graph, 3).unwrap();
        program.validate().unwrap();
        for mask in [0, 0x1555, 0x1fff] {
            let pins = (0..13)
                .map(|i| (format!("cap{i}"), mask & (1 << i) != 0))
                .collect();
            let pinned = program.pin_membership(&pins).unwrap();
            bloq_vm::lower(&pinned, &Default::default()).unwrap();
            check_pinned(&pinned);
        }
    }
}

#[test]
fn changing_only_the_incoming_pipe_preserves_the_selected_realignment() {
    let graph = BlockGraph::from_blog_text(
        "BLOG 1.0
module main {
  10: ZXZ [3,0,-1]
  0: Y [0,0,0]
  2: Y [0,0,2]
  branch seam {
    false {
      1: XZX [0,0,1]
      5: Y [1,0,1]
      0 -> 1
      1 -> 5
      1 -> 2
    }
    true {
      3: XZX [0,0,1]
      4: Y [1,0,1]
      0 -H> 3
      3 -> 4
      3 -> 2
    }
  }
  m = measure 10
  resolve seam if m
}",
    )
    .unwrap();
    let program = bloq_compile::compile(&graph, 3).unwrap();
    for hadamard in [false, true] {
        let pinned = program
            .pin_membership(&[("seam".to_owned(), hadamard)].into())
            .unwrap();
        let realigned = pinned
            .edges()
            .any(|edge| edge.edge.pipes().iter().any(|p| p.pipe.hadamard));
        assert_eq!(realigned, hadamard);
        check_pinned(&pinned);
    }
}

#[test]
fn a_cap_arm_preserves_the_other_arms_hadamard_schedule() {
    let wall = "2: XZX [0,0,1]
      3: XZX [1,0,1]
      4: ZXZ [2,0,1]
      5: ZXZ [3,0,1]
      0 -> 2
      1 -> 5
      2 -> 3
      3 -H> 4
      4 -> 5";
    let caps = "6: XZX [0,0,1]
      7: Y [1,0,1]
      8: Y [2,0,1]
      9: ZXZ [3,0,1]
      0 -> 6
      1 -> 9
      6 -> 7
      8 -> 9";
    for (a, b) in [(wall, caps), (caps, wall)] {
        let graph = BlockGraph::from_blog_text(&format!(
            "BLOG 1.0
module main {{
  10: ZXZ [5,0,-1]
  0: Y [0,0,0]
  1: Y [3,0,0]
  branch seq {{
    false {{
      {a}
    }}
    true {{
      {b}
    }}
  }}
  m = measure 10
  resolve seq if m
}}"
        ))
        .unwrap();
        for source in [&graph, &graph.flatten().unwrap()] {
            let program = bloq_compile::compile(source, 3).unwrap();
            program.validate().unwrap();
            for selected in [false, true] {
                let pins = [("seq".to_owned(), selected)].into();
                check_pinned(&program.pin_membership(&pins).unwrap());
            }
        }
    }
}

#[test]
fn independent_cap_choices_link_in_either_arm_order() {
    // Only one arm has a spatial cut. The two mixed choices each require
    // a host template absent from the all-false and all-true projections.
    for cap_on_true in [false, true] {
        let mut source = String::from("BLOG 1.0\nmodule main {\n  0: XZX [0,0,0]\n");
        for (x, name, id) in [(-1, "left", 10), (1, "right", 20)] {
            let (input, off, on, cap) = (id + 1, id + 2, id + 3, id + 4);
            let plain = format!("{off}: ZXZ [{x},2,0]\n      {input} -> {off}");
            let capped = format!(
                "{on}: ZXZ [{x},2,0]\n      {input} -> {on}\n      {cap}: Y [{x},0,0]\n      0 -> {cap}"
            );
            let (a, b) = if cap_on_true {
                (plain, capped)
            } else {
                (capped, plain)
            };
            writeln!(
                source,
                "  {id}: ZXZ [{x},3,-1]
  {input}: ZXZ [{x},2,-1]
  branch {name} {{
    false {{
      {a}
    }}
    true {{
      {b}
    }}
  }}
  m{id} = measure {id}
  resolve {name} if m{id}"
            )
            .unwrap();
        }
        source.push_str("}\n");
        let graph = BlockGraph::from_blog_text(&source).unwrap();
        let linked = bloq_compile::compile(&graph, 3).unwrap();
        let flat = bloq_compile::compile(&graph.flatten().unwrap(), 3).unwrap();
        for left in [false, true] {
            for right in [false, true] {
                let pins = [("left".to_owned(), left), ("right".to_owned(), right)].into();
                let pinned = linked.pin_membership(&pins).unwrap();
                check_pinned(&pinned);
                assert_eq!(
                    bloq_stim::emit_bloq_stim(&pinned).unwrap(),
                    bloq_stim::emit_bloq_stim(&flat.pin_membership(&pins).unwrap()).unwrap(),
                );
            }
        }
    }
}
