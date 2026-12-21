//! The private worker transmits source fields only. The UI restores both
//! graphs through the checked graph API, without another BLOG parse.

use bloq_graph::{BlockGraph, SourceSnapshot};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
enum ResultWire {
    Changed(Box<SourceSnapshot>, Option<Box<SourceSnapshot>>),
    Unchanged,
}

#[derive(Serialize, Deserialize)]
struct AnalysisWire {
    language: super::BlogLanguageState,
    result: Result<ResultWire, String>,
}

/// Encode analysis, omitting duplicate source snapshots.
///
/// # Errors
///
/// Returns a serialization diagnostic if the transport cannot be encoded.
pub fn encode(analysis: super::LiveBlogAnalysis) -> Result<String, String> {
    serde_json::to_string(&AnalysisWire {
        language: analysis.language,
        result: analysis.result.map(|result| match result {
            super::LiveBlogResult::Unchanged => ResultWire::Unchanged,
            super::LiveBlogResult::Changed(parsed) => {
                let graph = parsed.graph.source_snapshot();
                let source = parsed.source_graph.source_snapshot();
                let source = (source != graph).then(|| Box::new(source));
                ResultWire::Changed(Box::new(graph), source)
            }
        }),
    })
    .map_err(|e| e.to_string())
}

/// Decode analysis through the checked graph snapshot API.
///
/// # Errors
///
/// Returns a diagnostic if the JSON or a graph snapshot is invalid.
pub fn decode(json: &str) -> Result<super::LiveBlogAnalysis, String> {
    let wire: AnalysisWire = serde_json::from_str(json).map_err(|e| e.to_string())?;
    Ok(super::LiveBlogAnalysis {
        language: wire.language,
        result: wire.result.and_then(|result| match result {
            ResultWire::Unchanged => Ok(super::LiveBlogResult::Unchanged),
            ResultWire::Changed(graph, source) => {
                let graph = BlockGraph::from_source_snapshot(*graph).map_err(|e| e.to_string())?;
                let source_graph = match source {
                    Some(source) => {
                        BlockGraph::from_source_snapshot(*source).map_err(|e| e.to_string())?
                    }
                    None => graph.clone(),
                };
                Ok(super::LiveBlogResult::Changed(Box::new(
                    super::ParsedBlog {
                        graph,
                        source_graph,
                    },
                )))
            }
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use bloq_graph::{Block, BlockKind, CubeKind, Direction, ModuleInterface, Pipe, PortRole};
    use glam::IVec3;

    fn roundtrip(graph: &BlockGraph) -> BlockGraph {
        let json = serde_json::to_string(&graph.source_snapshot()).unwrap();
        let decoded = serde_json::from_str::<SourceSnapshot>(&json).unwrap();
        assert_eq!(decoded, graph.source_snapshot());
        BlockGraph::from_source_snapshot(decoded).unwrap()
    }

    fn hierarchy() -> BlockGraph {
        let gate = bloq_graph::GalleryItem::CNOT
            .build()
            .to_blog_text()
            .replace("module main", "module Gate");
        BlockGraph::from_text(
            &(gate
                + r#"
module main {
  in control_in: data = 0
  out control_out: data = 1
  in target_in: data = 2
  out target_out: data = 3
  gate: Gate @ [0, 0, 0]
  0: Port [0, 0, 0] role=input
  1: Port [0, 0, 3] role=output
  2: Port [1, 1, 0] role=input
  3: Port [1, 1, 3] role=output
  0 -> gate.control_in
  gate.control_out -> 1
  2 -> gate.target_in
  gate.target_out -> 3
}
"#),
        )
        .unwrap()
    }

    #[test]
    fn worker_snapshot_hierarchy_roundtrip_preserves_all_source_fields() {
        let graph = hierarchy();
        let restored = roundtrip(&graph);
        assert_eq!(restored.to_blog_text(), graph.to_blog_text());
        assert_eq!(
            restored.flatten().unwrap().to_blog_text(),
            graph.flatten().unwrap().to_blog_text()
        );
    }

    #[test]
    fn worker_analysis_transport_roundtrips_success_and_diagnostics() {
        for source in ["BLOG 1.0\n0: ZXZ [0,0,0]\n", "invalid BLOG"] {
            let analysis = super::super::analyze_live_blog(source, 17);
            let expected_ok = analysis.result.is_ok();
            let encoded = encode(analysis).unwrap();
            let decoded = decode(&encoded).unwrap();
            assert_eq!(decoded.result.is_ok(), expected_ok);
            assert_eq!(encode(decoded).unwrap(), encoded);
        }
    }

    #[test]
    fn worker_named_helper_requires_executable_main_before_transport() {
        let source = bloq_graph::GalleryItem::CNOT
            .build()
            .to_blog_text()
            .replace("module main", "module Gate");
        // A helper alone is not an executable BLOG document. The parser rejects
        // it before successful analysis or transport, even in definition view.
        let helper = source.as_str();
        super::super::analyze_live_blog(helper, 1)
            .result
            .expect_err("missing main");
        let json = encode(super::super::analyze_live_blog(helper, 1)).unwrap();
        decode(&json)
            .unwrap()
            .result
            .expect_err("transported parse error");
    }

    #[test]
    fn worker_branch_analysis_keeps_authored_snapshot_separate_from_projection() {
        let source = "BLOG 1.0\n8: Port [3,0,-3] role=input\n9: Z [3,0,-2]\n8 -> +Z\n11: Port [0,0,-2] role=input\n10: ZXZ [0,0,-1]\n11 -> +Z\n[0,0,-1] -> +Z\nbranch b {\n false {\n 1: Z [0,0,0]\n }\n true {\n 2: Z [0,0,0]\n }\n}\nm = measure 9\nresolve b if m\n";
        let json = encode(super::super::analyze_live_blog(source, 1)).unwrap();
        let wire: AnalysisWire = serde_json::from_str(&json).unwrap();
        let ResultWire::Changed(graph, source) = wire.result.unwrap() else {
            panic!("changed")
        };
        assert!(
            !graph.root.branches.is_empty() || source.is_some_and(|s| !s.root.branches.is_empty())
        );
        let super::super::LiveBlogResult::Changed(parsed) = decode(&json).unwrap().result.unwrap()
        else {
            panic!("changed")
        };
        assert_eq!(parsed.source_graph.branch_definitions().len(), 1);
    }

    #[test]
    fn worker_external_input_analysis_preserves_source() {
        let source = "BLOG 1.0\nmodule main {\n in enabled\n in q: data = 0\n out r: data = 2\n 0: Port [0,0,0] role=input\n 1: ZXZ [0,0,1]\n 2: Port [0,0,2] role=output\n 0 -> +Z\n 1 -> +Z\n feedback X 1 if enabled\n}\n";
        let json = encode(super::super::analyze_live_blog(source, 1)).unwrap();
        let super::super::LiveBlogResult::Changed(parsed) = decode(&json).unwrap().result.unwrap()
        else {
            panic!("changed")
        };
        assert_eq!(parsed.source_graph.interface.bit_inputs, ["enabled"]);
    }

    #[test]
    fn worker_unchanged_transport_omits_graphs() {
        let source = "BLOG 1.0\n0: ZXZ [0,0,0]\n";
        let analysis = super::super::analyze_live_blog_against(source, 9, Some(source));
        let json = encode(analysis).unwrap();
        assert!(json.contains("Unchanged"));
        assert!(!json.contains("Geometry"));
        assert!(!json.contains("Snapshot"));
        assert!(matches!(
            decode(&json).unwrap().result.unwrap(),
            super::super::LiveBlogResult::Unchanged
        ));
    }

    #[test]
    #[ignore = "manual branch snapshot reconstruction benchmark"]
    fn worker_snapshot_transport_timing() {
        use std::time::Instant;
        let source = "BLOG 1.0\n8: Port [3,0,-3] role=input\n9: Z [3,0,-2]\n8 -> +Z\n11: Port [0,0,-2] role=input\n10: ZXZ [0,0,-1]\n11 -> +Z\n[0,0,-1] -> +Z\nbranch b {\n false {\n 1: Z [0,0,0]\n }\n true {\n 2: Z [0,0,0]\n }\n}\nm = measure 9\nresolve b if m\n".to_owned()
            + &(0..3000).map(|i| format!("{}: ZXZ [{},0,0]\nm{i} = measure {}\n", i+20,i*2+20,i+20)).collect::<String>();
        let graph = BlockGraph::from_text(&source).unwrap();
        let canonical = graph.to_blog_text();
        let start = Instant::now();
        let old = BlockGraph::from_text(&canonical).unwrap();
        let old_time = start.elapsed();
        let wire = graph.source_snapshot();
        let json = serde_json::to_string(&wire).unwrap();
        let start = Instant::now();
        let restored =
            BlockGraph::from_source_snapshot(serde_json::from_str(&json).unwrap()).unwrap();
        let new_time = start.elapsed();
        assert_eq!(restored.to_blog_text(), old.to_blog_text());
        eprintln!(
            "branch + 3000 measured cubes: old parse={old_time:?}; snapshot JSON+restore={new_time:?}; bytes={}",
            json.len()
        );
    }

    #[test]
    #[ignore = "manual transport responsiveness benchmark"]
    fn worker_large_flat_transport_timing() {
        use std::time::Instant;
        let source = "BLOG 1.0\n".to_owned()
            + &(0..12000)
                .map(|i| format!("{i}: ZXZ [{},0,0]\n", i * 2))
                .collect::<String>();
        let start = Instant::now();
        let analysis = super::super::analyze_live_blog(&source, 7);
        let analyze = start.elapsed();
        let start = Instant::now();
        let json = encode(analysis).unwrap();
        let encode_time = start.elapsed();
        let wire: AnalysisWire = serde_json::from_str(&json).unwrap();
        let ResultWire::Changed(graph, original) = wire.result.unwrap() else {
            panic!("expected changed graph")
        };
        assert_eq!(graph.root.blocks.len(), 12000);
        assert!(original.is_none());
        let start = Instant::now();
        let super::super::LiveBlogResult::Changed(decoded) = decode(&json).unwrap().result.unwrap()
        else {
            panic!("expected changed graph")
        };
        let decode_time = start.elapsed();
        assert_eq!(decoded.graph.block_count(), 12000);
        eprintln!(
            "12000 blocks: worker analysis={analyze:?}; encode={encode_time:?}; UI JSON/graph reconstruction={decode_time:?}; payload={} bytes",
            json.len()
        );
    }

    #[test]
    fn worker_geometry_transport_preserves_height_tags_color_role_and_hadamard() {
        let mut graph = BlockGraph::default();
        graph.add_block(
            Block::new(IVec3::ZERO, BlockKind::Cube(CubeKind::ZXZ))
                .with_height("2d".parse().unwrap())
                .unwrap()
                .with_tag("cube")
                .unwrap(),
        );
        graph.add_block(
            Block::new(2 * IVec3::Z, BlockKind::Port)
                .with_port_color([15, 30, 90])
                .unwrap()
                .with_port_role(PortRole::Output)
                .unwrap()
                .with_tag("out")
                .unwrap(),
        );
        graph.add_pipe(
            Pipe::new(IVec3::Z, Direction::ZPLUS)
                .with_hadamard()
                .with_tag("wire")
                .unwrap(),
        );
        let decoded = roundtrip(&graph);
        assert_eq!(decoded.to_blog_body_text(), graph.to_blog_body_text());
        assert_eq!(decoded.get_block(IVec3::ZERO), graph.get_block(IVec3::ZERO));
        assert_eq!(
            decoded.get_block(2 * IVec3::Z),
            graph.get_block(2 * IVec3::Z)
        );
    }

    #[test]
    fn worker_geometry_transport_preserves_all_block_kinds() {
        for kind in BlockKind::all_kinds() {
            let mut graph = BlockGraph::default();
            graph.add_block(Block::new(IVec3::ZERO, kind));
            assert_eq!(
                roundtrip(&graph).get_block(IVec3::ZERO),
                graph.get_block(IVec3::ZERO),
                "{kind}"
            );
        }
    }

    #[test]
    fn worker_rich_transport_preserves_actions_and_module_metadata() {
        for graph in [
            bloq_graph::GalleryItem::CNOT.build(),
            bloq_graph::GalleryItem::T.build(),
        ] {
            let decoded = roundtrip(&graph);
            assert_eq!(decoded.to_blog_text(), graph.to_blog_text());
            assert_eq!(decoded.actions(), graph.actions());
            assert_eq!(decoded.interface, graph.interface);
            assert_eq!(decoded.instances, graph.instances);
            assert_eq!(decoded.quantum_connections, graph.quantum_connections);
            assert_eq!(decoded.bit_bindings, graph.bit_bindings);
        }
    }

    #[test]
    fn worker_document_transport_preserves_all_action_and_expression_fields() {
        use bloq_graph::{Action, BinaryOp, Expr, FeedbackTarget, MeasureTarget, PauliBasis};
        let expr = Expr::Binary(
            BinaryOp::Or,
            Box::new(Expr::Not(Box::new(Expr::Var("a".into())))),
            Box::new(Expr::Binary(
                BinaryOp::And,
                Box::new(Expr::Var("b".into())),
                Box::new(Expr::Binary(
                    BinaryOp::Xor,
                    Box::new(Expr::Var("c".into())),
                    Box::new(Expr::Var("d".into())),
                )),
            )),
        );
        let actions = vec![
            Action::Let {
                name: "result".into(),
                expr: expr.clone(),
            },
            Action::Measure {
                name: "node".into(),
                target: MeasureTarget::Node(IVec3::new(3, 4, 5)),
            },
            Action::Measure {
                name: "edge".into(),
                target: MeasureTarget::Edge {
                    src: IVec3::new(-2, 3, 4),
                    dir: Direction::XMINUS,
                },
            },
            Action::DiscardIf(expr.clone()),
            Action::Resolve {
                target: IVec3::Z,
                condition: expr.clone(),
            },
            Action::Feedback {
                targets: vec![
                    FeedbackTarget {
                        pauli: PauliBasis::Y,
                        target: IVec3::X,
                        direction: Some(Direction::ZMINUS),
                    },
                    FeedbackTarget {
                        pauli: PauliBasis::Z,
                        target: IVec3::Y,
                        direction: None,
                    },
                ],
                condition: Some(expr),
            },
        ];
        for action in actions {
            let json = serde_json::to_string(&action).unwrap();
            assert_eq!(serde_json::from_str::<Action>(&json).unwrap(), action);
        }
    }

    #[test]
    fn worker_document_transport_preserves_classical_outputs_and_resource_ports() {
        use bloq_graph::{BitOutput, Expr};
        let mut graph = bloq_graph::GalleryItem::T.build();
        graph.interface.quantum_ports[0].resource_type = "injected_data".into();
        graph.interface.bit_outputs.push(BitOutput {
            name: "parity".into(),
            expr: Expr::Not(Box::new(Expr::Var("mzz".into()))),
        });
        let decoded = roundtrip(&graph);
        assert_eq!(decoded.to_blog_text(), graph.to_blog_text());
        assert_eq!(decoded.interface, graph.interface);
        assert_eq!(decoded.actions(), graph.actions());
    }

    #[test]
    fn worker_complex_graphs_use_checked_snapshots() {
        use bloq_graph::{Branch, BranchArm, Expr};
        let mut graph =
            BlockGraph::from_text("BLOG 1.0\n0: ZXZ [0,0,0]\n1: ZXZ [2,0,0]\nm = measure 1\n")
                .unwrap();
        let arm = BranchArm::try_from_blocks([([0, 0, 1], "Z")]).unwrap();
        graph
            .try_add_branches(
                [Branch::new("cap", Expr::Var("m".into()), arm.clone(), arm)],
                [Pipe::new([0, 0, 0], Direction::ZPLUS)],
                [],
            )
            .unwrap();
        graph.set_shown_branch_arm("cap", false).unwrap();
        let decoded = roundtrip(&graph);
        assert!(!decoded.source_snapshot().root.branches[0].shown_true);
        assert_eq!(decoded.branch_definitions(), graph.branch_definitions());
        assert_eq!(decoded.actions(), graph.actions());
        let mut external = BlockGraph::default();
        external
            .set_actions_with_inputs(
                vec![bloq_graph::Action::DiscardIf(Expr::Var("enabled".into()))],
                ["enabled".into()],
            )
            .unwrap();
        let restored = roundtrip(&external);
        assert_eq!(restored.actions(), external.actions());
        assert_eq!(
            restored.source_snapshot().root.action_inputs,
            external.source_snapshot().root.action_inputs
        );
    }

    #[test]
    #[ignore = "manual complex-document transport benchmark"]
    fn worker_action_document_transport_timing() {
        use std::time::Instant;
        let source = "BLOG 1.0\nmodule main {\n".to_owned()
            + &(0..3000)
                .map(|i| format!("{i}: ZXZ [{},0,0]\nm{i} = measure {i}\n", i * 2))
                .collect::<String>()
            + "}\n";
        let graph = BlockGraph::from_text(&source).unwrap();
        let canonical = graph.to_blog_text();
        let start = Instant::now();
        let old = BlockGraph::from_text(&canonical).unwrap();
        let old_time = start.elapsed();
        let wire = graph.source_snapshot();
        let json = serde_json::to_string(&wire).unwrap();
        let start = Instant::now();
        let decoded =
            BlockGraph::from_source_snapshot(serde_json::from_str(&json).unwrap()).unwrap();
        let new_time = start.elapsed();
        assert_eq!(decoded.to_blog_text(), old.to_blog_text());
        assert_eq!(decoded.actions(), old.actions());
        eprintln!(
            "3000 measured cubes + main interface: canonical BLOG parse/lower={old_time:?}; snapshot JSON/reconstruct={new_time:?}; payload={} bytes; source={} bytes",
            json.len(),
            canonical.len()
        );
    }

    #[test]
    fn worker_graph_transport_does_not_drop_explicit_interfaces() {
        let graph = BlockGraph::definition(
            "main",
            BlockGraph::default(),
            ModuleInterface::default(),
            vec![],
            vec![],
            vec![],
        );
        assert!(roundtrip(&graph).has_module_structure());
    }
}
