"""IR binding tests: recorded compile provenance and structural parity terms."""

import copy

import bloq
import pytest


@pytest.fixture(scope="module")
def y_memory():
    g = bloq.GalleryItem("y_memory").load()
    return g, bloq.compile(g, distance=3)


def test_compile_records_metadata_and_preserves_it_through_codecs(y_memory):
    _, program = y_memory
    for distance, compiled in [
        (3, program),
        (5, bloq.compile(bloq.GalleryItem.CNOT.load(), distance=5)),
    ]:
        assert compiled.metadata[bloq.ir.CODE_DISTANCE_METADATA_KEY] == distance
        assert compiled.metadata[bloq.ir.CONVENTION_METADATA_KEY] == "fixed-bulk"
        for restored in [
            bloq.Bloq.from_text(compiled.to_text()),
            bloq.Bloq.from_binary(compiled.to_binary()),
        ]:
            assert restored.metadata == compiled.metadata


def test_observable_composition_and_output_ports_round_trip():
    program = bloq.Bloq.from_text("""BLOQIR 2
template t0 {
  circuit {
    R (0,0)
    M (0,0):m0
  }
}
graph {
  n0 quantum {
    instance i0 t0 @ (0,0)
  }
  n1 observable 7 measurements i0:m0*i0:m0 operators i0 input X(0,0), i0 output Z(0,0)
  n2 observable 8
  n3 compute in0^in1
  n0 -> n1 order
  n1 -> n2 compose 0
  n1 -> n3 value 0 flip
  n2 -> n3 value 1
  result n1:flip
}
""")
    for restored in [program, bloq.Bloq.from_text(program.to_text()),
                     bloq.Bloq.from_binary(program.to_binary())]:
        restored.validate()
        observable = restored.nodes()[1][1].classical
        assert isinstance(observable, bloq.ir.ClassicalNode.Observable)
        assert observable.index == 7
        assert len(observable.measurements) == 2
        assert len(observable.operators) == 2
        assert any(edge.is_compose() for edge in restored.edges())
        assert restored.data_inputs(2)[0].output is None
        outputs = {0: bloq.ir.ObservableOutput.Flip, 1: bloq.ir.ObservableOutput.Corrected}
        assert {value.slot: value.output for value in restored.value_inputs(3)} == outputs
        assert {edge.edge.slot: edge.edge.output for edge in restored.edges() if edge.is_value()} == outputs
        assert restored.value_output == bloq.ir.ValueRef(1, bloq.ir.ObservableOutput.Flip)
        assert restored.resolve_classical(1).decoder_observables == [7]
        assert restored.resolve_classical(1, output=bloq.ir.ObservableOutput.Flip).decoder_observables == [7]
        assert restored.resolve_classical(2).decoder_observables == [8]


def test_readout_recipe_pool_and_version_boundary():
    assert (bloq.ir.BLOQ_TEXT_VERSION, bloq.ir.BLOQ_BINARY_VERSION) == (2, 2)
    program = bloq.Bloq.from_text("""BLOQIR 2
template t0 {
 circuit {
  R (0,0) (1,0)
  M (0,0):m0
 }
}
recipe r0 {
 measurements i0:m0
 operators i0 output Z(1,0)
}
graph {
 n0 quantum {
  instance i0 t0 @ (0,0)
 }
 n1 observable fragment recipes r0
 n2 observable 0 recipes r0 r0
 n0 -> n1 order
 n1 -> n2 compose 7
}
""")
    text, binary = program.to_text(), program.to_binary()
    assert text.startswith("BLOQIR 2\n") and binary.startswith(b"BLOQ\x02")
    for restored in (program, bloq.Bloq.from_text(text), bloq.Bloq.from_binary(binary)):
        restored.validate()
        assert restored.recipe_count == 1
        recipe = restored.recipe(0)
        assert isinstance(recipe, bloq.ir.ReadoutRecipe)
        assert [(m.instance, m.measurement) for m in recipe.measurements] == [(0, 0)]
        assert recipe.operators[0].face == bloq.ir.BoundaryFace.Output
        assert restored.nodes()[1][1].classical.recipes == [0]
        assert restored.nodes()[2][1].classical.recipes == [0, 0]
        assert restored.resolve_classical(2).measurements == [(0, 0)]
        with pytest.raises(bloq.InvalidArgumentError, match="unknown readout recipe"):
            restored.recipe(1)
    with pytest.raises(bloq.TextParseError, match="version 2"):
        bloq.Bloq.from_text(text.replace("BLOQIR 2", "BLOQIR 1"))
    with pytest.raises(bloq.BinaryDecodeError, match="version 1"):
        bloq.Bloq.from_binary(b"BLOQ\x01" + binary[5:])


def test_observable_outputs_and_value_refs_are_stable_python_keys():
    output = bloq.ir.ObservableOutput
    refs = {bloq.ir.ValueRef(1): "decoded", bloq.ir.ValueRef(1, output.Flip): "flip"}
    assert refs[bloq.ir.ValueRef(1, output.Corrected)] == "decoded"
    assert refs[bloq.ir.ValueRef(1, output.Flip)] == "flip"
    assert {output.Corrected: "decoded", output.Flip: "flip"} == {0: "decoded", 1: "flip"}


def test_classical_expression_operand_lists_and_selection_are_public():
    program = bloq.Bloq.from_text(
        "BLOQIR 2\ngraph {\n"
        "n0 compute select(in0, xor(in1, in2, in3), and())\n}\n"
    )
    expr = program.nodes()[0][1].classical.expr
    condition, when_false, when_true = expr.operands()
    assert expr.kind == "select" and not expr.is_linear()
    assert condition.slot == 0
    assert when_false.kind == "xor"
    assert [operand.slot for operand in when_false.operands()] == [1, 2, 3]
    assert when_true.kind == "and" and when_true.operands() == []
    for symbolic in (expr, condition, when_true):
        with pytest.raises(TypeError, match="symbolic ClassicalExpr has no truth value"):
            bool(symbolic)
    parity_program = bloq.Bloq.from_text(
        "BLOQIR 2\ngraph {\nn0 compute parity(1, in2, in0, in2)\n}\n"
    )
    parity = parity_program.nodes()[0][1].classical.expr
    assert parity.kind == "parity" and parity.is_linear()
    assert parity.input_slots == [2, 0, 2] and parity.value is True
    assert parity.operands() == []
    restored = bloq.Bloq.from_binary(parity_program.to_binary())
    assert restored.nodes()[0][1].classical.expr == parity


def test_logical_output_owner_survives_exchange_roundtrips():
    program = bloq.compile(bloq.GalleryItem.CNOT.load(), distance=3)
    outputs = program.logical_outputs()
    instances = {
        instance.id
        for _, node in program.nodes()
        if node.is_quantum()
        for instance in node.quantum.instances
    }
    assert len(program.output_frames()) == len(outputs) > 0
    assert all(output.instance in instances for output in outputs)
    assert bloq.Bloq.from_text(program.to_text()).logical_outputs() == outputs
    assert bloq.Bloq.from_binary(program.to_binary()).logical_outputs() == outputs


def test_noisy_plan_exposes_expanded_source_annotations():
    program = bloq.Bloq.from_text("""BLOQIR 2
template t0 {
  circuit {
    R (0,0)
    REPEAT 3 b1
  }
  body b1 {
    M (1,0):m0
    TICK
  }
  detector body(b1) m0
}
graph {
  n0 quantum {
    instance i0 t0 @ (0,0)
  }
}
""")
    program.validate()
    for noise in (None, 0.0, -0.0):
        assert program.emission_plan(0, noise=noise).normalized_template(0) is None
    plan = program.emission_plan(0, noise=0.01)
    normalized = plan.normalized_template(0)
    assert normalized is not None
    assert len(normalized.detectors) == 3
    assert len(program.template(0).detectors) == 1
    assert normalized.circuit.body_count == 1
    assert len(plan.measurements) == 3


def test_insert_memory_rounds_uses_recorded_padding_provenance(y_memory):
    g, _ = y_memory
    p = bloq.compile(g, distance=3)
    # No source graph, no distance: the recorded edge padding provenance
    # alone drives the splice — including on a program reloaded from binary.
    reloaded = bloq.Bloq.from_binary(p.to_binary())
    for program in (p, reloaded):
        before = program.node_count
        padding = program.insert_memory_rounds(1, 2, rounds=2)
        node = program.node(padding)
        assert program.node_count > before
        assert node.is_quantum()
        assert node.memory_rounds() == 2
        assert isinstance(node.provenance, bloq.ir.NodeProvenance.MemoryPadding)
        program.validate()
    # Live ids survive the codec; the free-slot reuse order is not serialized.
    # Padding must still produce exactly the same physical instructions.
    assert bloq.emit_stim(p) == bloq.emit_stim(reloaded)


def _looped_two_cube_program():
    # Two ZXZ cubes in time; the decoder wait splices the looped padding
    # template, giving the program a REPEAT body with loop-carried state.
    g = bloq.BlockGraph.from_text(
        "BLOG 1.0\n\n0: ZXZ [0,0,0]\n1: ZXZ [0,0,1]\n0 -> +Z\n"
    )
    p = bloq.compile(g, distance=3)
    seam = next(e for e in p.edges() if isinstance(e.edge, bloq.ir.BloqEdge.Quantum))
    p.insert_memory_rounds(seam.source, seam.target, rounds=5)
    return p


def test_flatten_unrolls_repeats_preserving_detectors_and_observables():
    p = _looped_two_cube_program()
    looped = bloq.emit_stim(p)
    assert "REPEAT" in str(looped)

    p.flatten()
    p.validate()

    flat = bloq.emit_stim(p)
    assert "REPEAT" not in str(flat)
    assert flat.num_detectors == looped.num_detectors
    assert flat.num_observables == looped.num_observables


# Node-level loop-state terms are invalid without a recurrence table, but the
# codec remains structural and can expose one for parity inspection.
LOOP_TEXT = """BLOQIR 2

template t0 {
  circuit {
    M (0,0):m0
  }
}

graph {
  n0 quantum {
    instance i0 t0 @ (0,0)
    detector i0:m0*s0
  }
}
"""


def test_parity_terms_structural():
    p = bloq.Bloq.from_text(LOOP_TEXT)
    ((_, qn),) = p.quantum_nodes()
    parity = qn.detectors[0].parity

    measurement, loop = parity.terms()
    assert isinstance(measurement, bloq.ir.DetectorTerm.Measurement)
    assert str(measurement.measurement) == "i0:m0"
    assert isinstance(loop, bloq.ir.DetectorTerm.LoopState)
    assert loop.state == 0

    assert parity.loop_states() == [0]
    assert [str(m) for m in parity.measurements()] == ["i0:m0"]


@pytest.fixture(scope="module")
def t_gate():
    """A gallery program with region bodies (nested graph levels)."""
    g = bloq.GalleryItem("t_gate").load()
    return bloq.compile(g, distance=3)


def test_level_at_rejects_a_path_that_names_nothing(t_gate):
    rus = t_gate.regions_of(bloq.ir.RegionKind.RepeatUntilSuccess)[0]
    quantum = next(nid for nid, node in t_gate.nodes() if node.is_quantum())
    with pytest.raises(bloq.InvalidArgumentError):
        t_gate.level_at([(999, "body")])
    with pytest.raises(bloq.InvalidArgumentError):
        t_gate.level_at([(quantum, "body")])
    with pytest.raises(bloq.InvalidArgumentError):
        t_gate.level_at([(rus.node, "on_true")])


def test_declared_region_outputs_round_trip_independently_of_consumers():
    program = bloq.Bloq.from_text("""BLOQIR 2
graph {
  n0 rus 0 {
    body {
      n0 observable fragment
      n1 compute 1
      n2 compute !in0
      n1 -> n2 value 0
      result n1
      bindings n0
    }
  }
  result n0
  bindings n0
}
""")
    for restored in [program, bloq.Bloq.from_text(program.to_text()),
                     bloq.Bloq.from_binary(program.to_binary())]:
        assert restored.value_output == restored.level_at([]).value_output == bloq.ir.ValueRef(0)
        assert restored.boundary_outputs == restored.level_at([]).boundary_outputs == [0]
        body = restored.node(0).kind.region.body
        assert body.value_output == bloq.ir.ValueRef(1)
        assert body.boundary_outputs == [0]
        assert 1 not in body.open_value_producers()


# ---------------------------------------------------------------------------
# structural queries, seam-locating padding, resolver, stable identity
# ---------------------------------------------------------------------------


def test_regions_of_finds_every_nesting_level():
    program = bloq.Bloq.from_text("""BLOQIR 2
graph {
  n0 rus in0 source n0 {
    body {
      n0 compute 0
      n1 rus 0 {
        body {
          n0 rus 0 {
            body {
            }
          }
        }
      }
    }
  }
}
""")
    rus = program.regions_of(bloq.ir.RegionKind.RepeatUntilSuccess)
    assert len(rus) == 3

    # Every reference resolves in the program it came from, and its path is a
    # real `path=` argument: the region is reachable at the level it names.
    for ref in rus:
        assert isinstance(ref.resolve(program), bloq.ir.RegionNode)
        level = program.level_at([])
        for owner, selector in ref.path:
            level = getattr(level.node(owner).kind.region, selector)
        assert level.node(ref.node) is not None

    # The walk agrees on which nodes are regions and where they live.
    walked = {(tuple(map(tuple, visit.path)), visit.id)
              for visit in program.walk() if visit.node.is_region()}
    assert {
        (tuple(map(tuple, ref.path)), ref.node) for ref in rus
    } == walked


def test_selection_seams_include_every_input_of_one_selection():
    program = bloq.Bloq.from_text(
        """BLOQIR 2

template t0 {
  circuit {
    H (0,0)
  }
}

graph {
  n0 quantum {
    instance i0 t0 @ (0,0)
  }
  n1 quantum {
    instance i1 t0 @ (4,0)
  }
  n2 quantum {
    instance i2 t0 @ (0,0)
    guard 0 i2
  }
  n3 compute 1
  n3 -> n2 value 0
  n0 -> n2 quantum (0,0,0)>(0,0,1)
  n1 -> n2 quantum (1,0,0)>(1,0,1)
}
"""
    )

    assert program.selection_seams() == [(0, 2), (1, 2)]


def test_node_by_block_locates_source_members(y_memory):
    graph, program = y_memory
    for pos in sorted(graph.positions()):
        node = program.node_by_block(pos)
        assert node is not None
        assert program.node(node).is_quantum()
        assert pos in program.node(node).block_members()
    assert program.node_by_block((99, 99, 99)) is None


def test_quantum_tail_is_generic_and_requires_one_quantum_terminal():
    program = bloq.Bloq.from_text("""BLOQIR 2
graph {
  n0 quantum {
  }
  n1 compute 0
  n0 -> n1 order
}
""")
    assert program.quantum_tail() == 0
    for nodes, count in [("", 0), ("n0 quantum {\n}\nn1 quantum {\n}\n", 2)]:
        program = bloq.Bloq.from_text(f"BLOQIR 2\ngraph {{\n{nodes}}}\n")
        with pytest.raises(bloq.BloqError, match=f"{count} quantum tails"):
            program.quantum_tail()


def test_memory_round_batch_mixes_edges_and_region_terminals():
    program = bloq.compile(bloq.GalleryItem.T_GATE.load(), distance=3)
    targets = [bloq.ir.MemoryRoundTarget.Edge(*seam)
               for seam in program.selection_seams()]
    assert targets
    region = program.regions_of(bloq.ir.RegionKind.RepeatUntilSuccess)[0]
    path = region.path + [(region.node, "body")]
    escape = program.level_at(path).quantum_tail()
    targets.append(bloq.ir.MemoryRoundTarget.After(escape, path=path))
    sequential = copy.copy(program)
    for target in targets:
        if isinstance(target, bloq.ir.MemoryRoundTarget.Edge):
            sequential.insert_memory_rounds(target.from_node, target.to_node, 2,
                                            path=target.path)
        else:
            sequential.insert_memory_rounds_after(target.node, 2, path=target.path)
    padded = program.insert_memory_rounds_batch(targets, 2)
    assert len(padded) == len(targets)
    assert program.level_at(path).quantum_tail() == padded[-1]
    assert program.level_at(path).node(padded[-1]).memory_rounds() == 2
    assert program.to_binary() == sequential.to_binary()
    program.validate()


def test_memory_round_batch_rolls_back_after_a_later_failure():
    program = bloq.compile(bloq.GalleryItem.CNOT.load(), distance=3)
    seam = next(edge for edge in program.edges() if edge.is_quantum())
    valid = bloq.ir.MemoryRoundTarget.Edge(seam.source, seam.target)
    before = program.to_binary()
    with pytest.raises(bloq.BloqError):
        program.insert_memory_rounds_batch(
            [valid, bloq.ir.MemoryRoundTarget.Edge(99999, 99998)], 2
        )
    assert program.to_binary() == before
    with pytest.raises(bloq.BloqError):
        program.insert_memory_rounds_batch([valid, valid], 2)
    assert program.to_binary() == before


def test_memory_round_batch_resolves_all_paths_before_editing():
    program = bloq.compile(bloq.GalleryItem.T_GATE.load(), distance=3)
    valid = bloq.ir.MemoryRoundTarget.Edge(*program.selection_seams()[0])
    region = program.regions_of(bloq.ir.RegionKind.RepeatUntilSuccess)[0]
    before = program.to_binary()
    for path in [[(99999, "body")], [(region.node, "unknown")]]:
        with pytest.raises(bloq.InvalidArgumentError):
            program.insert_memory_rounds_batch(
                [valid, bloq.ir.MemoryRoundTarget.After(0, path=path)], 2
            )
        assert program.to_binary() == before


def test_memory_round_batch_rejects_zero_rounds_and_wrong_target_types():
    program = bloq.compile(bloq.GalleryItem.T_GATE.load(), distance=3)
    before = program.to_binary()
    with pytest.raises(bloq.BloqError):
        program.insert_memory_rounds_batch([], 0)
    with pytest.raises(TypeError):
        program.insert_memory_rounds_batch([(0, 1)], 2)
    assert program.to_binary() == before


def test_resolve_classical_folds_the_dataflow():
    # CNOT has affine readouts. Native T output frames can be nonlinear and
    # intentionally have no single measurement-parity recipe.
    program = bloq.compile(bloq.GalleryItem.CNOT.load(), distance=3)
    classical = [nid for nid, node in program.nodes() if node.is_classical()]
    assert classical
    resolved = [program.resolve_classical(nid, pins=False) for nid in classical]
    assert any(res.measurements for res in resolved)
    for res in resolved:
        assert isinstance(res, bloq.ir.ClassicalResolution)
        # Sites are plain tuples, keyed the way the emission-plan and plan-Stim
        # column maps are, so a recipe indexes them with no conversion.
        assert all(isinstance(m, tuple) and len(m) == 2 for m in res.measurements)
        # The set is already XOR-cancelled, so no site appears twice.
        assert len(set(res.measurements)) == len(res.measurements)

    # Every resolved site is a key of some emission plan's measurement map,
    # which is what makes a recipe usable against the lowered columns without
    # a conversion step. Region bodies hold instances too, so the union is
    # taken over every level.
    plan_measurements = {
        site
        for step in program.walk()
        for site in program.emission_plan(step.id, path=step.path).measurements
    }
    assert plan_measurements >= {site for res in resolved for site in res.measurements}


def test_resolve_classical_accepts_only_one_predicate_assignment(t_gate):
    node = next(nid for nid, n in t_gate.nodes() if n.is_classical())
    # A uniform `pins` already fixes every predicate, so nothing is left for
    # `forced_observables` to say.
    with pytest.raises(bloq.InvalidArgumentError, match="forced_observables"):
        t_gate.resolve_classical(node, pins=True, forced_observables={0: True})
    assert t_gate.resolve_classical(node, forced_observables={})
    assert t_gate.resolve_classical(node, pins=True) == t_gate.resolve_classical(node)
    with pytest.raises(TypeError):
        t_gate.resolve_classical(node, pins={})


def _selection_predicate(program):
    node_id, quantum = next((nid, q) for nid, q in program.quantum_nodes() if q.guards)
    return next(
        edge.source for edge in program.incoming(node_id)
        if edge.is_value() and edge.edge.slot == quantum.guards[0].input
    )


def test_classical_value_folds_a_selection_predicate(t_gate):
    selector = _selection_predicate(t_gate)
    observables = sorted(
        node.kind.node.index
        for _, node in t_gate.nodes()
        if node.is_classical() and isinstance(node.kind.node, bloq.ir.ClassicalNode.Observable)
        and node.kind.node.index is not None
    )
    assert observables

    values = {
        decoded: t_gate.classical_value(
            selector, forced_observables=dict.fromkeys(observables, decoded)
        )
        for decoded in (False, True)
    }
    assert values[False] != values[True]


def test_classical_value_rejects_what_the_path_does_not_fix(t_gate):
    selector = _selection_predicate(t_gate)
    with pytest.raises(bloq.BloqError, match="not fixed by the resolved path"):
        t_gate.classical_value(selector, forced_observables={})

    quantum = next(nid for nid, node in t_gate.nodes() if node.is_quantum())
    with pytest.raises(bloq.BloqError):
        t_gate.classical_value(quantum, pins=False)

    # A repeat-until-success restarts on per-attempt decoder acceptance, which
    # no assignment names.
    (rus,) = t_gate.regions_of(bloq.ir.RegionKind.RepeatUntilSuccess)
    with pytest.raises(bloq.BloqError):
        t_gate.classical_value(rus.node, pins=False)

    with pytest.raises(bloq.InvalidArgumentError, match="forced_observables"):
        t_gate.classical_value(selector, pins=True, forced_observables={0: True})


def test_stable_keys_agree_across_a_clifford_proxy(t_gate):
    proxy = bloq.compile_clifford_proxy(bloq.GalleryItem.T_GATE.load(), [True], distance=3)
    proxy.validate()
    keys = t_gate.stable_key_map()
    proxy_keys = proxy.stable_key_map()
    shared = set(keys) & set(proxy_keys)
    assert shared, "no node kept its identity across the proxy compile"
    for key in shared:
        assert t_gate.node(keys[key]).block_members() == proxy.node(proxy_keys[key]).block_members()


def test_set_template_repetitions_retunes_the_loop(y_memory):
    graph, _ = y_memory
    program = bloq.compile(graph, distance=3)
    edge = next(
        (edge.source, edge.target)
        for edge in program.edges()
        if isinstance(edge.edge, bloq.ir.BloqEdge.Quantum)
        and edge.source == 1
    )
    padding_id = program.insert_memory_rounds(*edge, rounds=5)
    # The pool holds looped templates the program never instantiates, so take
    # the one the new padding node actually placed.
    padding = program.node(padding_id).kind.node.instances
    looped = [
        instance.template_id
        for instance in padding
        if any(
            isinstance(op, bloq.ir.CircuitOp.Repeat)
            for op in program.template(instance.template_id).circuit.ops()
        )
    ]
    assert looped, "memory padding should have placed a looped template"

    before = bloq.emit_stim(program)
    program.set_template_repetitions(looped[0], 9)
    assert bloq.emit_stim(program) != before
    assert "REPEAT 9" in str(bloq.emit_stim(program))

    with pytest.raises(bloq.BloqError, match="unknown template"):
        program.set_template_repetitions(program.template_count, 2)


def test_set_template_repetitions_batch_retunes_merged_peers_atomically():
    program = bloq.Bloq.from_text("""BLOQIR 2
template t0 {
  circuit {
    REPEAT 3 b1
  }
  body b1 {
    H (0,0)
  }
}
template t1 {
  circuit {
    REPEAT 3 b1
  }
  body b1 {
    Z (0,0)
  }
}
graph {
  n0 quantum {
    instance i0 t0 @ (0,0)
    instance i1 t1 @ (1,0)
  }
}
""")
    program.validate()
    before = program.to_binary()
    program.set_template_repetitions_batch([])
    assert program.to_binary() == before
    with pytest.raises(bloq.BloqError, match="unknown template"):
        program.set_template_repetitions_batch([(0, 4), (program.template_count, 4)])
    assert program.to_binary() == before
    with pytest.raises(bloq.BloqError, match="invalid template repetition edit"):
        program.set_template_repetitions_batch([(0, 4), (1, 5)])
    assert program.to_binary() == before

    # Only the final counts must agree, including the last edit of a repeated id.
    program.set_template_repetitions_batch([(0, 4), (1, 5), (0, 5)])
    program.validate()
    for template in (0, 1):
        (repeat,) = program.template(template).circuit.ops()
        assert repeat.repetitions == 5


def test_continuing_membership_snapshots_and_pins():
    graph = bloq.BlockGraph.from_text("""BLOG 1.0
0: ZXZ [0,0,0]
1: ZXZ [0,0,2]
9: ZXZ [2,0,0]
branch b {
  false {
    2: XZX [0,0,1]
    0 -H> +Z
    [0,0,1] -H> +Z
  }
  true {
    3: ZXZ [0,0,1]
    0 -> +Z
    [0,0,1] -> +Z
  }
}
m = measure 9
resolve b if m
""")
    program = bloq.compile(graph, distance=3)
    assert program.has_conditional_membership()
    assert any(q.guards for _, q in program.quantum_nodes())
    assert all(isinstance(guard, bloq.ir.QuantumGuard)
               for _, q in program.quantum_nodes() for guard in q.guards)
    assert any(isinstance(n.provenance, bloq.ir.NodeProvenance.BranchSelector)
               for _, n in program.nodes())
    saved = program.to_binary()
    for selected in (False, True):
        pinned = program.pin_membership({"b": selected})
        pinned.validate()
        assert not pinned.has_conditional_membership()
        assert bloq.emit_stim(pinned)
    assert program.to_binary() == saved
    with pytest.raises(bloq.BloqError, match="no pin"):
        program.pin_membership({})


def test_subdivide_quantum_edge_splices_one_padding_node():
    program = bloq.compile(bloq.GalleryItem.CNOT.load(), distance=3)
    reference, padding = next(
        (ref, seam.padding)
        for ref in program.edges()
        if ref.is_quantum()
        for seam in ref.edge.pipes
        if seam.padding is not None
    )
    source, target = reference.source, reference.target
    before = program.node_count

    spliced = program.subdivide_quantum_edge(
        source,
        target,
        padding=[(padding.one_round, padding.offset)],
        rounds=1,
    )

    assert program.node_count == before + 1
    assert spliced not in (source, target)
    # The quantum edge is gone, replaced by the pair through the padding node.
    assert not any(
        ref.is_quantum() for ref in program.edges_between(source, target)
    )
    assert program.quantum_input(spliced) == source
    assert any(ref.target == target and ref.is_quantum() for ref in program.outgoing(spliced))
    program.validate()


# ---------------------------------------------------------------------------
# Side tables: detector bundles, guards, templates, resolutions
# ---------------------------------------------------------------------------


def program_instances(program):
    """Every template instance in the program, keyed by program-global id."""
    return {
        instance.id: instance
        for _, level in program.levels()
        for _, node in level.nodes()
        if node.is_quantum()
        for instance in node.quantum.instances
    }


def test_detector_bundle_uses_bind_instances_matching_the_owner_templates(t_gate):
    assert t_gate.detector_bundle_count > 0
    instances = program_instances(t_gate)
    uses = 0
    for _, level in t_gate.levels():
        for _, node in level.nodes():
            if not node.is_quantum():
                continue
            for use in node.quantum.detector_bundles:
                uses += 1
                bundle = t_gate.detector_bundle(use.bundle)
                # A bundle use may span a seam, so the bound instances need not
                # all belong to the using node — but each must match the
                # template its owner slot expects.
                assert [
                    instances[bound].template_id for bound in use.instances
                ] == bundle.owner_templates
                assert len(use.offset) == 2
                for detector in bundle.detectors:
                    assert detector.terms
                    for term in detector.terms:
                        if isinstance(term, bloq.ir.BundleDetectorTerm.Measurement):
                            template = t_gate.template(bundle.owner_templates[term.owner])
                            assert term.measurement < template.circuit.num_measurements
                    if detector.coords is not None:
                        assert len(detector.coords) >= 2
    assert uses > 0


def test_conditional_corrections_gate_on_a_real_measurement_record():
    """`and_4t` is the gallery entry whose templates carry feedforward."""
    program = bloq.compile(bloq.GalleryItem.AND_4T.load(), distance=3)
    corrections = 0
    for template_id in range(program.template_count):
        circuit = program.template(template_id).circuit
        for body in range(circuit.body_count):
            for op in circuit.ops(body):
                if not isinstance(op, bloq.ir.CircuitOp.ConditionalPauli):
                    continue
                for correction in op.corrections:
                    corrections += 1
                    # The control names a measurement this circuit produces.
                    assert 0 <= correction.control < circuit.num_measurements
                    assert correction.target in set(circuit.qubits())
                    assert correction.pauli in (
                        bloq.PauliBasis.X,
                        bloq.PauliBasis.Y,
                        bloq.PauliBasis.Z,
                    )
    assert corrections > 0
