//! Differential tests for module frontiers and triangular terminal lifts.

use std::fmt::Write;

use super::tests::assert_same_expanded_plan;
use super::*;

#[test]
fn injective_named_lifts_match_full_causal_adder_rows() {
    for bits in [3, 10] {
        // The fixture crate depends on this crate; a BLOG round trip
        // brings its program into this test's crate instance.
        let source = bloq_test::benchmark::controlled_adder(bits);
        let program = crate::parse_inline_graph(&source.to_blog_text()).unwrap();
        let linked = crate::flatten_module_definition(&program, program.root(), "").unwrap();
        let graph = linked.graph.fix_shadowed_faces();
        let limits = ModuleCertificationLimits::DEFAULT;
        let new_space = || {
            GuardedSurfaceSpace::new(
                GuardedTopology::new(&graph, limits).unwrap(),
                &linked.sites,
                limits,
            )
            .unwrap()
        };
        let mut actual = new_space();
        actual
            .plan_causal_readouts_with_fast_path::<true, true, true>(usize::MAX)
            .unwrap();
        let mut expected = new_space();
        expected
            .plan_causal_readouts_with_fast_path::<true, true, false>(usize::MAX)
            .unwrap();
        assert_eq!(actual.topology.domain, ONE, "{bits} bits");
        assert_eq!(expected.topology.domain, ONE, "{bits} bits");
        assert_same_expanded_plan(&mut actual, &mut expected);
    }
}

#[test]
fn module_frontiers_match_flat_branch_actions_and_hadamard_seams() {
    let mut seed = 0x4a7d_0c53u32;
    let mut flip = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed & 1 == 1
    };
    let limits = ModuleCertificationLimits::DEFAULT;
    for case in 0..12 {
        let fixture = bloq_test::benchmark::controlled_adder(3 + case % 3);
        let source = crate::parse_inline_graph(&fixture.to_blog_text()).unwrap();
        let mut definitions = source
            .modules()
            .map(crate::BlockGraph::clone_local_definition)
            .collect::<Vec<_>>();
        for module in &mut definitions {
            // Vary seam frames and the signed corrections of each repeated
            // definition, keeping each action's original dependencies.
            for connection in &mut module.quantum_connections {
                if let crate::QuantumConnection::Input {
                    block, hadamard, ..
                }
                | crate::QuantumConnection::Output {
                    block, hadamard, ..
                } = connection
                    && module
                        .interface
                        .quantum_ports
                        .iter()
                        .any(|port| port.position == *block && port.resource_type == "data")
                    && flip()
                {
                    *hadamard = !*hadamard;
                }
            }
            let mut actions = module.actions();
            for action in &mut actions {
                if let Action::Feedback {
                    condition: Some(condition),
                    ..
                } = action
                    && flip()
                {
                    *condition = condition.clone().negated();
                }
            }
            module.set_actions_deferred(actions).unwrap();
        }
        let program = crate::BlockGraph::from_definitions(definitions).unwrap();
        assert_module_plan_matches_flat(&program, limits);
    }
}

fn assert_module_plan_matches_flat(program: &crate::BlockGraph, limits: ModuleCertificationLimits) {
    program.validate_with_limits(limits).unwrap();
    let summary = program
        .prepare_validated_module_relations(limits, std::num::NonZeroUsize::MIN, |_| None)
        .unwrap();
    let linked = summary.linked();
    let topology = || GuardedTopology::new(&linked.graph, limits).unwrap();
    let mut actual = summary.compose(topology(), &linked.sites).unwrap();
    actual.plan_causal_readouts::<true, true>().unwrap();
    let mut flat =
        GuardedSurfaceSpace::build::<false>(topology(), &HashMap::new(), limits, &HashMap::new())
            .unwrap();
    flat.plan_causal_readouts::<false, false>().unwrap();
    assert_same_expanded_plan(&mut actual, &mut flat);
}

#[test]
fn nested_continuing_modules_match_each_flat_equation_and_feedback_sign() {
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    let mut rng = StdRng::seed_from_u64(0x8a0d_9f07);
    for _ in 0..16 {
        let mut source = String::from("BLOG 1.0\n");
        for (name, straight, dual) in [("A", "ZXZ", "XZX"), ("B", "XZX", "ZXZ")] {
            let basis = if rng.random() { "X" } else { "Z" };
            let op = if rng.random() { "^" } else { "&" };
            let invert = if rng.random() { "!" } else { "" };
            writeln!(
                source,
                r#"module {name} {{
  in q: data = 0
  out r: data = 2
  in enable
  out fired = m
  0: Port [0,0,-1] role=input
  1: {straight} [0,0,0]
  2: Port [0,0,3] role=output
  3: {straight} [0,0,2]
  9: ZXZ [2,0,0]
  0 -> +Z
  3 -> +Z
  branch choice {{
    false {{
      4: {straight} [0,0,1]
      1 -> +Z
      4 -> +Z
    }}
    true {{
      5: {dual} [0,0,1]
      1 -H> +Z
      5 -H> +Z
    }}
  }}
  m = measure 9
  resolve choice if m {op} enable
  feedback {basis} 2 if {invert}m ^ enable
}}"#
            )
            .unwrap();
        }
        source.push_str(
            r#"module Pair {
  in q: data = 0
  out r: data = 1
  in enable
  out fired = b.fired
  0: Port [0,0,-1] role=input
  1: Port [0,0,6] role=output
  a: A @ [0,0,0]
  b: B @ [0,0,3]
  0 -> a.q
  a.r -H> b.q
  b.r -> 1
  enable => a.enable
  a.fired => b.enable
}
"#,
        );
        let count = rng.random_range(2..=5);
        writeln!(source, "module main {{\n  in start\n  in q: data = 0\n  out r: data = 1\n  0: Port [0,0,-1] role=input\n  1: Port [0,0,{}] role=output", 6 * count).unwrap();
        for index in 0..count {
            writeln!(source, "  p{index}: Pair @ [0,0,{}]", 6 * index).unwrap();
        }
        source.push_str("  0 -> p0.q\n  start => p0.enable\n");
        for index in 1..count {
            let dependency = if rng.random() {
                "start".to_owned()
            } else {
                format!("p{}.fired", rng.random_range(0..index))
            };
            writeln!(
                source,
                "  p{}.r -H> p{index}.q\n  {dependency} => p{index}.enable",
                index - 1
            )
            .unwrap();
        }
        writeln!(source, "  p{}.r -> 1\n}}", count - 1).unwrap();
        let program = crate::parse_inline_graph(&source).unwrap();
        assert_module_plan_matches_flat(&program, ModuleCertificationLimits::DEFAULT);
    }
}
