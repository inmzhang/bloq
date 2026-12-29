"""Integration tests for the bloq bindings: exercise the real pipeline
(gallery/BLOG -> BlockGraph -> compile -> Bloq IR -> stim) rather than
mocking any layer. Distances stay small so the suite runs in seconds.
"""

import copy
import errno
import pickle
import sys
import warnings
from pathlib import Path

import pytest
import stim

import bloq
import bloq._core


def test_public_classes_have_a_custom_repr():
    for name in bloq.__all__:
        cls = getattr(bloq, name)
        if isinstance(cls, type) and not issubclass(cls, BaseException):
            assert cls.__repr__ is not object.__repr__, name


def test_ir_svg_preserves_dynamic_structure_and_filters_classical_nodes():
    from xml.etree import ElementTree

    program = bloq.compile(bloq.GalleryItem.T_GATE.load(), distance=3)
    before = program.to_binary()
    full = program.to_svg()
    quantum = program.to_svg(include_classical=False)
    assert ElementTree.fromstring(full).tag == "{http://www.w3.org/2000/svg}svg"
    assert ElementTree.fromstring(quantum).tag == "{http://www.w3.org/2000/svg}svg"
    assert "RepeatUntilSuccess" in full and "RepeatUntilSuccess" in quantum
    assert "Observable" in full and "Observable" not in quantum
    assert "Output frame" in full and "Output frame" not in quantum
    assert program.to_binary() == before


def test_stats_inventory_dynamic_ir_without_flattening():
    program = bloq.compile(bloq.GalleryItem.T_GATE.load(), distance=3)
    before = program.to_binary()
    stats = program.stats()
    assert isinstance(stats, bloq.ir.BloqStats)
    assert stats.node_count == len(program.walk()) > program.node_count
    assert stats.edge_count == sum(level.edge_count for _, level in program.levels())
    assert sum(stats.node_counts.values()) == stats.node_count
    assert sum(stats.edge_counts.values()) == stats.edge_count
    assert stats.template_count == program.template_count
    assert stats.node_counts["RepeatUntilSuccess"] > 0
    assert not stats.is_static
    assert str(stats).startswith("Bloq IR\n├── Compiled Templates: ")
    assert str(stats).endswith("└── Static: No")
    assert bloq.compile(bloq.GalleryItem.CNOT.load(), distance=3).stats().is_static
    with pytest.raises(AttributeError):
        stats.node_count = 0
    assert program.to_binary() == before


# ---------------------------------------------------------------------------
# gallery
# ---------------------------------------------------------------------------


def test_gallery_enum_covers_every_core_entry():
    ids = {entry.id for entry in bloq.GalleryItem}
    assert ids == {entry["id"] for entry in bloq._core.gallery_entries()}
    assert "one_bit_adder" not in ids


# ---------------------------------------------------------------------------
# BLOG parse round-trip
# ---------------------------------------------------------------------------


def test_gallery_executable_blog_parses_to_its_block_graph():
    entry = bloq.GalleryItem.T_GATE
    parsed = bloq.BlockGraph.from_text(entry.source())
    assert parsed == entry.load()
    assert bloq.BlockGraph.from_text(parsed.to_text()) == parsed


def test_inline_module_hierarchy_is_retained_and_compiles_as_one_input(tmp_path):
    parsed = bloq.BlockGraph.from_text("""BLOG 1.0
module Leaf {
  0: ZXZ [0,0,0]
}
module Twice {
  left: Leaf @ [0,0,0]
  right: Leaf @ [2,0,0]
}
module main {
  first: Twice @ [0,0,0]
  second: Twice @ [4,0,0]
}
""")
    assert parsed.has_module_structure
    assert set(parsed.module_names) == {"main", "Leaf", "Twice"}
    assert parsed.positions() == []
    assert not parsed.is_empty
    with pytest.raises(KeyError, match="absent"):
        parsed.module("absent")
    leaf = parsed.module("Leaf")
    assert leaf.positions() == [(0, 0, 0)]
    leaf.add_block(bloq.Block((1, 0, 0), "ZXZ"))
    assert parsed.module("Leaf").block_count == 1

    flat = parsed.flatten()
    assert not flat.has_module_structure
    assert set(flat.positions()) == {(0, 0, 0), (2, 0, 0), (4, 0, 0), (6, 0, 0)}
    assert len(parsed.stabilizers()) == len(flat.stabilizers())
    with pytest.raises(bloq.BlockGraphError, match="expanded blocks limit"):
        parsed.flatten(limits={"max_expanded_blocks": 1})
    assert parsed.flatten(limits={"max_expanded_blocks": None}) == flat
    assert "first: Twice" in parsed.to_text()
    for copied in [copy.copy(parsed), copy.deepcopy(parsed), pickle.loads(pickle.dumps(parsed))]:
        assert copied == parsed
        assert copied.module_names == parsed.module_names

    program = bloq.compile(parsed, distance=3)
    program.validate()
    assert program.qubit_count == bloq.compile(flat, distance=3).qubit_count

    child = parsed.module("Twice")
    with pytest.raises(bloq.BlockGraphError, match="expanded blocks limit"):
        parsed.module("Twice", limits={"max_expanded_blocks": 1})
    assert set(child.module_names) == {"main", "Leaf"}
    assert set(child.flatten().positions()) == {(0, 0, 0), (2, 0, 0)}
    path = tmp_path / "child.blog"
    child.save(path)
    assert bloq.BlockGraph.load(path) == child
    assert pickle.loads(pickle.dumps(child)) == child
    bloq.compile(child, distance=3).validate()


def test_module_parse_errors_keep_the_module_diagnostic():
    with pytest.raises(bloq.ParseError, match="duplicate module"):
        bloq.BlockGraph.from_text("BLOG 1.0\nmodule main {\n}\nmodule main {\n}\n")


def test_graph_load_save_and_relative_imports(tmp_path):
    graph = bloq.GalleryItem.CNOT.load()
    path = tmp_path / "saved.blog"
    graph.save(path)
    assert bloq.BlockGraph.load(path) == graph
    assert bloq.BlockGraph.load(str(path)) == graph

    child = tmp_path / "child.blog"
    child.write_text("BLOG 1.0\nmodule main {\n0: ZXZ [0,0,0]\n}\n")
    path.write_text(
        'BLOG 1.0\nimport "child.blog" as Child\n'
        "module main {\nfirst: Child @ [2,0,0]\n}\n"
    )
    imported = bloq.BlockGraph.load(path)
    assert imported.has_module_structure
    assert "Child" in imported.module_names
    assert imported.flatten().positions() == [(2, 0, 0)]
    imported.save(path)
    assert bloq.BlockGraph.load(path) == imported
    path.write_text(
        'BLOG 1.0\nimport "child.blog" as Child\n'
        "module main {\nfirst: Child @ [2,0,0]\n}\n"
    )
    child.unlink()
    with pytest.raises(FileNotFoundError) as caught:
        bloq.BlockGraph.load(path)
    assert caught.value.filename == str(child)
    assert caught.value.errno == errno.ENOENT
    path.unlink()
    with pytest.raises(FileNotFoundError) as caught:
        bloq.BlockGraph.load(path)
    assert caught.value.filename == str(path)
    path.write_text("not BLOG")
    with pytest.raises(bloq.ParseError, match="syntax error"):
        bloq.BlockGraph.load(path)
    for source, excerpt in [
        ("BLOG 1.0\n0: INVALID [0,0,0]\n", "INVALID [0,0,0]"),
        ("BLOG 1.0\nmodule main {\n0: INVALID [0,0,0]\n}\n", "INVALID [0,0,0]"),
        ("BLOG 1.0\nmodule main {\n0: ZXZ [0,0,0]\n0: ZXZ [2,0,0]\n}\n", "ZXZ [2,0,0]"),
    ]:
        path.write_text(source)
        with pytest.raises(bloq.ParseError) as loaded:
            bloq.BlockGraph.load(path)
        with pytest.raises(bloq.ParseError) as parsed:
            bloq.BlockGraph.from_text(source)
        assert str(loaded.value) == str(parsed.value)
        assert excerpt in str(loaded.value)
        assert "here" in str(loaded.value)


@pytest.mark.parametrize(
    "duplicate", [copy.copy, copy.deepcopy, lambda value: pickle.loads(pickle.dumps(value))]
)
def test_pauli_string_copy_and_pickle_keep_independent_storage(duplicate):
    original = bloq.PauliString("XZ_Y")
    copied = duplicate(original)
    assert copied == original
    copied[0] = bloq.Pauli.Z
    assert str(original) == "XZ_Y"
    assert str(copied) == "ZZ_Y"


def test_parse_error_plain_message():
    with pytest.raises(bloq.ParseError) as ei:
        bloq.BlockGraph.from_text("not a blog file")
    msg = str(ei.value)
    assert "syntax error" in msg
    assert "\x1b" not in msg  # ANSI stripped for log-friendly exceptions


# ---------------------------------------------------------------------------
# BlockGraph CRUD, validation, errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("coordinate,direction,step", [(2**31 - 1, "+X", 1), (-2**31, "-X", -1)])
def test_pipe_rejects_overflowing_destination(coordinate, direction, step):
    with pytest.raises(bloq.InvalidArgumentError):
        bloq.Pipe((coordinate, 0, 0), direction)
    pipe = bloq.Pipe((coordinate - step, 0, 0), direction)
    assert pipe.dst == (coordinate, 0, 0)


def test_spatial_port_roles_are_explicit():
    port = bloq.Block((0, 0, 0), "Port", role="input")
    assert port.role == "input"
    assert bloq.Block((0, 0, 0), "ZXZ").role is None

    graph = bloq.BlockGraph()
    graph.add_block(port)
    graph.set_port_role((0, 0, 0), "output")
    assert graph.get_block((0, 0, 0)).role == "output"
    graph.set_port_role((0, 0, 0), "multiplex")
    assert graph.get_block((0, 0, 0)).role == "multiplex"


@pytest.mark.parametrize("method", ["save", "export_gltf", "export_html_viewer"])
def test_graph_filesystem_errors_are_os_errors(tmp_path, method):
    graph = bloq.GalleryItem("x_memory").load()
    with pytest.raises(OSError) as caught:
        getattr(graph, method)(tmp_path)
    error = caught.value
    assert error.errno is not None
    assert error.filename == str(tmp_path)
    assert isinstance(error, (IsADirectoryError, PermissionError))
    if error.errno == errno.EISDIR:
        assert isinstance(error, IsADirectoryError)


def test_module_view_export_keeps_the_graph_hierarchical(tmp_path):
    graph = bloq.GalleryItem.THREE_BIT_ADDER.load()
    before = graph.to_text()
    viewer = tmp_path / "modules.html"
    graph.export_html_viewer(viewer, module_view=True)
    assert "InjectedAnd" in viewer.read_text()
    assert graph.to_text() == before


@pytest.mark.parametrize("method,extension", [("export_gltf", "gltf"), ("export_html_viewer", "html")])
def test_module_view_rejects_a_stabilizer_overlay_before_writing(tmp_path, method, extension):
    graph = bloq.GalleryItem.CNOT.load().flatten()
    generator = graph.stabilizers()[0]
    output = tmp_path / f"invalid.{extension}"
    with pytest.raises(bloq.InvalidArgumentError, match="stabilizer overlay"):
        getattr(graph, method)(output, stabilizer=generator, module_view=True)
    assert not output.exists()


@pytest.mark.parametrize("method", ["export_gltf", "export_html_viewer"])
def test_correlation_view_accepts_logical_generator_products(tmp_path, method):
    graph = bloq.GalleryItem.CNOT.load().flatten()
    rows = graph.stabilizers()
    before = graph.to_text()
    single, indexed, product = (tmp_path / name for name in ("single", "indexed", "product"))
    export = getattr(graph, method)
    export(single, stabilizer=rows[0])
    export(indexed, stabilizer=[0])
    assert single.read_bytes() == indexed.read_bytes()
    export(product, stabilizer=[1, 2])
    assert product.stat().st_size > 0
    assert product.read_bytes() != single.read_bytes()
    assert graph.to_text() == before
    for selection in ([], [len(rows)]):
        output = tmp_path / "invalid"
        with pytest.raises(bloq.InvalidArgumentError):
            export(output, stabilizer=selection)
        assert not output.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows OSError contract")
def test_graph_windows_errors_expose_winerror(tmp_path):
    graph = bloq.GalleryItem("x_memory").load()
    output = tmp_path / "missing" / "graph.blog"
    with pytest.raises(FileNotFoundError) as caught:
        graph.save(output)

    error = caught.value
    assert error.filename == str(output)
    assert error.errno == errno.ENOENT
    assert error.winerror == 3  # ERROR_PATH_NOT_FOUND


def test_project_branches_exposes_static_false_arm():
    graph = bloq.GalleryItem.CCZ_GATE_TELEPORT.load().flatten()
    targets = [action.branch_target for action in graph.actions() if action.kind == "branch"]
    projected = graph.project_branches([(target, False) for target in targets])

    assert len(targets) == 3
    assert all(
        projected.get_block(target).kind == bloq.BlockKind.measurement("X")
        for target in targets
    )
    assert all(action.kind != "branch" for action in projected.actions())
    projected.stabilizers()


def test_coordinate_transforms_reject_i32_overflow():
    max_coord = 2**31 - 1
    min_coord = -(2**31)

    high = bloq.BlockGraph()
    high.add_block(bloq.Block((max_coord, 0, 0), "ZXZ"))
    with pytest.raises(bloq.InvalidArgumentError, match="coordinate range"):
        high.shift_positions((1, 0, 0))

    low = bloq.BlockGraph()
    low.add_block(bloq.Block((min_coord, 0, min_coord), "ZXZ"))
    with pytest.raises(bloq.InvalidArgumentError, match="coordinate range"):
        low.rotate_about_origin("y", 1)

    normalized = low.with_zero_min_z()
    assert normalized.positions() == [(min_coord, 0, 0)]

    wide = bloq.BlockGraph()
    wide.add_block(bloq.Block((0, 0, -2_000_000_000), "ZXZ"))
    wide.add_block(bloq.Block((1, 0, 2_000_000_000), "ZXZ"))
    with pytest.raises(bloq.InvalidArgumentError, match="coordinate range"):
        wide.with_zero_min_z()


def test_randomly_resolve_selectives_seeded():
    source = bloq.GalleryItem("t_gate").load()
    with pytest.raises(bloq.BlockGraphError, match="flatten"):
        source.randomly_resolve_selectives(seed=1)
    tg = source.flatten()
    assert tg.selective_count == 1
    resolved, replacements = tg.randomly_resolve_selectives(seed=1)
    assert resolved.selective_count == 0
    assert len(replacements) == 1
    again, _ = tg.randomly_resolve_selectives(seed=1)
    assert again.to_text() == resolved.to_text()  # deterministic under a seed


# ---------------------------------------------------------------------------
# compile -> Bloq IR
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def y_memory_program():
    g = bloq.GalleryItem("y_memory").load()
    art = bloq.compile(g, distance=3)
    return g, art


def test_compiler_options_are_keyword_only():
    graph = bloq.GalleryItem.X_MEMORY.load()
    for compiler, args in [
        (bloq.CompileContext, (3,)),
        (bloq.CompileContext(3).compile, (graph,)),
        (bloq.compile, (graph, 3)),
        (bloq.compile_to_stim, (graph, 3)),
        (bloq.compile_clifford_proxy, (graph, [], 3)),
        (bloq.compile_random_clifford_proxy, (graph, 3)),
    ]:
        with pytest.raises(TypeError):
            compiler(*args, True)


def test_compiler_limit_overrides_and_argument_errors():
    graph = bloq.GalleryItem.X_MEMORY.load()
    compile_paths = [
        lambda limits: bloq.compile(graph, limits=limits),
        lambda limits: bloq.compile_to_stim(graph, limits=limits),
        lambda limits: bloq.compile_clifford_proxy(graph, [], limits=limits),
        lambda limits: bloq.compile_random_clifford_proxy(graph, seed=17, limits=limits),
        lambda limits: bloq.CompileContext(limits=limits).compile(graph),
        lambda limits: bloq.CompileContext(limits=limits).compile(graph, validate=True),
        lambda limits: bloq.compile(graph, validate=True, limits=limits),
    ]
    for compile_graph in compile_paths:
        with pytest.raises(bloq.CompileError, match="> 0") as refused:
            compile_graph({"max_expanded_blocks": 0})
        assert "limits=" in str(refused.value)
        compile_graph({"max_expanded_blocks": None})

    with pytest.raises(bloq.CompileError, match="Boolean work steps.*> 0"):
        bloq.compile(graph, limits={"max_boolean_steps": 0})

    field_names = [
        "max_expanded_blocks", "max_expanded_instances", "max_occupied_cells",
        "max_local_columns", "max_boolean_nodes", "max_boolean_steps",
        "max_matrix_words", "max_frontier_width", "max_witness_nodes",
        "max_normalization_states", "max_guarded_domain_size",
    ]
    bloq.CompileContext(limits=dict.fromkeys(field_names)).compile(graph)
    with pytest.raises(bloq.InvalidArgumentError, match="unknown.*not_a_limit"):
        bloq.CompileContext(limits={"not_a_limit": 1})
    with pytest.raises(OverflowError, match="negative"):
        bloq.CompileContext(limits={"max_boolean_steps": -1})
    with pytest.raises(OverflowError):
        bloq.CompileContext(limits={"max_boolean_steps": 1 << 200})
    with pytest.raises(TypeError):
        bloq.CompileContext(limits={"max_boolean_steps": 1.5})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bloq.compile(graph)
    assert not caught


def test_source_limit_overrides_apply_to_graph_bodies_modules_and_imports(tmp_path):
    body = "BLOG 1.0\n0: ZXZ [0,0,0]\n"
    module = "BLOG 1.0\nmodule main {\n0: ZXZ [0,0,0]\n}\n"
    for source in [body, module]:
        with pytest.raises(bloq.ParseError, match="> 0") as refused:
            bloq.BlockGraph.from_text(source, limits={"max_expanded_blocks": 0})
        assert "limits=" in str(refused.value)
        assert bloq.BlockGraph.from_text(
            source, limits={"max_expanded_blocks": None}
        ).block_count == 1

    (tmp_path / "child.blog").write_text(module)
    root = tmp_path / "root.blog"
    root.write_text('BLOG 1.0\nimport "child.blog" as child\nmodule main {\n}\n')
    with pytest.raises(bloq.ParseError, match="> 0") as refused:
        bloq.BlockGraph.load(root, limits={"max_expanded_blocks": 0})
    assert "limits=" in str(refused.value)
    assert bloq.BlockGraph.load(root, limits={"max_expanded_blocks": None}).is_empty


def test_compile_random_clifford_proxy_is_seeded_and_alignable():
    graph = bloq.GalleryItem("t_gate").load()
    proxy = bloq.compile_random_clifford_proxy(graph, distance=3, seed=17)

    assert proxy.metadata[bloq.ir.CLIFFORD_PROXY_SEED_METADATA_KEY] == 17
    assert "TICK" in str(bloq.emit_stim(proxy, align_moments=True))


def test_zero_noise_preserves_authored_readout_errors():
    noise = 0.0
    program = bloq.Bloq.load(Path(__file__).with_name("ideal_port_readout.bloqir"))
    expected = bloq.emit_stim(program, noise=None)
    assert "X_ERROR(0.125)" in str(expected)
    assert bloq.emit_stim(program, noise=noise) == expected
    segments = bloq.emit_stim_segments(program, noise=noise)
    assert stim.Circuit(segments.to_text()) == expected
    clean, noisy = bloq.emit_stim_segments_pair(program, noise=noise)
    assert clean.to_text() == noisy.to_text() == segments.to_text()
    assert str(program.emission_plan(0, noise=noise).circuit) == str(
        program.emission_plan(0, noise=None).circuit
    )


def test_emit_stim_segments_pair_agrees_with_emitting_twice():
    program = bloq.compile(bloq.GalleryItem.X_MEMORY.load(), distance=3)
    clean, noisy = bloq.emit_stim_segments_pair(program, noise=1e-3)

    assert stim.Circuit(clean.to_text()) == bloq.emit_stim(program)
    assert [(s.node_id, s.measurement_start) for s in noisy.segments] == [
        (s.node_id, s.measurement_start) for s in clean.segments
    ]
    assert "DEPOLARIZE" in noisy.to_text()
    assert stim.Circuit(noisy.to_text()) == bloq.emit_stim(program, noise=1e-3, validate=True)
    with pytest.raises(bloq.InvalidArgumentError):
        bloq.emit_stim_segments_pair(program, noise=2.0)


def test_compile_to_stim_checks_noise_before_compiler_options():
    with pytest.raises(bloq.InvalidArgumentError, match="noise must be finite and in"):
        bloq.compile_to_stim(bloq.GalleryItem.X_MEMORY.load(), distance=2, noise=-0.5)


def test_is_valid_distance_matches_what_compile_accepts():
    graph = bloq.GalleryItem.X_MEMORY.load()
    candidates = (-10**100, -1, 1, 2, 3, 4, 5, 255, 257, 10**100)
    assert [d for d in candidates if bloq.is_valid_distance(d)] == [3, 5, 255]
    for invalid in ("3", 3.0, None):
        with pytest.raises(TypeError):
            bloq.is_valid_distance(invalid)
    for rejected in (1, 2, 4, 257):
        with pytest.raises(bloq.InvalidArgumentError):
            bloq.compile(graph, distance=rejected)


def test_bloq_text_binary_round_trip(y_memory_program, tmp_path):
    _, p = y_memory_program

    text_path = tmp_path / f"prog.{bloq.ir.BLOQ_TEXT_EXTENSION}"
    bin_path = tmp_path / f"prog.{bloq.ir.BLOQ_BINARY_EXTENSION}"
    p.save(text_path)
    p.save(bin_path)
    assert bloq.Bloq.load(text_path).to_text() == p.to_text()
    assert bloq.Bloq.load(bin_path).to_text() == p.to_text()

    with pytest.raises(bloq.TextParseError):
        bloq.Bloq.from_text("not bloqir")


# ---------------------------------------------------------------------------
# backend-authoring read surface
# ---------------------------------------------------------------------------


def test_template_exposes_compiler_authored_boundary_flows():
    p = bloq.compile_clifford_proxy(
        bloq.GalleryItem("t_gate").load(), pins=[False], distance=3
    )
    output_port = p.logical_outputs()[0].port
    output_id, output = next(
        (node_id, node)
        for node_id, node in p.nodes()
        if node.is_quantum() and output_port in node.block_members()
    )
    instance = output.kind.node.instances[0]
    flows = p.template(instance.template_id).boundary_flows
    terminal = [
        flow
        for flow in flows
        if flow.start and not flow.end and flow.marker == "detector"
    ]
    plan = p.emission_plan(output_id)

    assert len(terminal) == 3**2 - 1
    assert all(flow.measurements for flow in terminal)
    assert all(
        (instance.id, measurement) in plan.measurements
        for flow in terminal
        for measurement in flow.measurements
    )


def _has_noise(circuit):
    return any(
        isinstance(
            op,
            (
                bloq.ir.CircuitOp.Depolarize1,
                bloq.ir.CircuitOp.Depolarize2,
                bloq.ir.CircuitOp.PauliError,
            ),
        )
        for body in range(circuit.body_count)
        for op in circuit.ops(body)
    )


@pytest.mark.parametrize("noise", [None, 0.001])
def test_emission_plan_nested_region(noise):
    p = bloq.compile(bloq.GalleryItem.T_GATE.load(), distance=3)
    node = next(w for w in p.walk() if w.path and w.node.is_quantum())
    plan = p.emission_plan(node.id, node.path, noise=noise)
    assert isinstance(plan, bloq.ir.EmissionPlan)
    assert plan.circuit.num_measurements > 0
    assert _has_noise(plan.circuit) == (noise is not None)


def test_emission_plan_materializes_optional_noise(y_memory_program):
    _, p = y_memory_program
    node_id = next(iter(p.quantum_nodes()))[0]

    assert str(p.emission_plan(node_id, noise=0).circuit) == str(
        p.emission_plan(node_id).circuit
    )
    assert _has_noise(p.emission_plan(node_id, noise=0.001).circuit)
    for noise in (-0.001, 1.001, float("inf"), float("nan")):
        with pytest.raises(bloq.InvalidArgumentError, match="noise must be finite and in"):
            p.emission_plan(node_id, noise=noise)


def test_emission_plan_bad_path():
    p = bloq.compile(bloq.GalleryItem.T_GATE.load(), distance=3)
    region_ids = [
        nid for nid, _ in p.nodes() if isinstance(p.node(nid).kind, bloq.ir.BloqNodeKind.Region)
    ]
    quantum_ids = [nid for nid, _ in p.quantum_nodes()]
    with pytest.raises(bloq.InvalidArgumentError, match="no node .* at the given level"):
        p.emission_plan(9999)
    assert region_ids
    with pytest.raises(bloq.InvalidArgumentError, match="unknown body selector"):
        p.emission_plan(0, [(region_ids[0], "not_a_body")])
    # A non-region node cannot appear as a path hop.
    with pytest.raises(bloq.InvalidArgumentError, match="is not a region node"):
        p.emission_plan(0, [(quantum_ids[0], "body")])


# ---------------------------------------------------------------------------
# stim emission
# ---------------------------------------------------------------------------


def test_emit_isolated_t_attempts():
    graph = bloq.BlockGraph.from_text(
        "BLOG 1.0\n\n"
        "0: T [0, 0, 0]\n"
        "1: Port [0, 0, 1]\n"
        "0 -> +Z\n"
    )
    program = bloq.compile(graph, distance=3)
    (rus,) = program.regions_of(bloq.ir.RegionKind.RepeatUntilSuccess)
    path = rus.path + [(rus.node, "body")]
    escape = program.level_at(path).quantum_tail()
    program.insert_memory_rounds_after(escape, rounds=2, path=path)

    with pytest.raises(bloq.InvalidArgumentError, match="finite and in"):
        bloq.emit_isolated_t_attempts(program, noise=-1.0)

    artifacts = bloq.emit_isolated_t_attempts(program, noise=0.001)
    manifest = artifacts.manifest
    assert isinstance(artifacts, bloq.IsolatedTAttemptArtifacts)
    assert isinstance(manifest, bloq.IsolatedTAttemptManifest)
    assert manifest.rus_path == path
    assert artifacts.physical_s != artifacts.physical_t
    for physical in (artifacts.physical_s, artifacts.physical_t):
        assert sum(line.startswith("EXP_VAL ") for line in physical.splitlines()) == 3
        assert sum(line.startswith("DETECTOR") for line in physical.splitlines()) == len(
            manifest.detector_signs
        )
        assert "OBSERVABLE_INCLUDE" not in physical
    assert "EXP_VAL " not in artifacts.companion
    assert "EXP_VAL " not in artifacts.sheets
    assert manifest.frame_x_gap_observable == manifest.gap_z_observable
    assert manifest.frame_z_gap_observable == manifest.gap_x_observable
    assert manifest.frame_x_measurements and manifest.frame_z_measurements
    frame = program.output_frames()[0]
    assert manifest.frame_x_sign == program.resolve_classical(frame.x, pins=False).sign
    assert manifest.frame_z_sign == program.resolve_classical(frame.z, pins=False).sign
    assert manifest.postselection_detectors
    assert max(manifest.postselection_detectors) < len(manifest.detector_signs)
    assert len(manifest.frontier_observables) == len(manifest.frontier_bases)
    assert len(manifest.frontier_observables) == len(manifest.frontier_signs)
    assert manifest.frontier_observables
    assert set(manifest.exp_val_signs) <= {-1, 1}

    companion = stim.Circuit(artifacts.companion)
    sheets = stim.Circuit(artifacts.companion + artifacts.sheets)
    assert companion.num_detectors == len(manifest.detector_signs)
    assert sheets.num_detectors == companion.num_detectors
    # Frontier ids follow the full program's observables, including ids
    # absent from the companion. Stim counts slots through the largest id.
    assert sheets.num_observables == max(manifest.frontier_observables) + 1


def test_aligned_emission_unrolls_memory_rounds(y_memory_program):
    graph, _ = y_memory_program
    padded = bloq.compile(graph, distance=3)
    padded.insert_memory_rounds(1, 2, rounds=3)
    assert "REPEAT" in str(bloq.emit_stim(padded))
    assert "REPEAT" not in str(bloq.emit_stim(padded, align_moments=True))


def test_checked_stim_emission_preserves_validation_error_type():
    program = bloq.Bloq.from_text("BLOQIR 2\ngraph {\n  n0 compute in0\n}\n")
    for emit in (bloq.emit_stim, bloq.emit_stim_segments):
        with pytest.raises(bloq.BloqValidationError, match="WF-11"):
            emit(program, validate=True)


# ---------------------------------------------------------------------------
# emission-plan lowering and the Stim dialects
# ---------------------------------------------------------------------------


def test_emit_plan_stim_lowers_a_node_against_a_caller_layout(y_memory_program):
    _, program = y_memory_program
    layout = {coord: index for index, coord in enumerate(program.sorted_layout_coords())}
    node = program.deterministic_emit_order()[0]
    plan = program.emission_plan(node)

    lowered = bloq.emit_plan_stim(plan, layout, tag="probe")
    assert "[probe]" in lowered.text
    # Every measurement the plan names lands in a column the text produces.
    assert set(lowered.measurement_columns) == set(plan.measurements)
    assert all(0 <= column < lowered.measurement_count
               for column in lowered.measurement_columns.values())
    assert lowered.measurement_count == program.node_measurement_count(node)


def test_emit_plan_stim_dialects_differ_only_in_the_non_clifford_gates():
    program = bloq.compile(bloq.GalleryItem.T_GATE.load(), distance=3)
    layout = {coord: index for index, coord in enumerate(program.sorted_layout_coords())}
    # The T gates live inside the retry body, behind the initial MPP boundary.
    node = next(w for w in program.walk() if w.path and w.node.is_quantum())
    plan = program.emission_plan(node.id, node.path)

    default = bloq.emit_plan_stim(plan, layout)
    stim_text = bloq.emit_plan_stim(plan, layout, dialect="STIM")
    clifft = bloq.emit_plan_stim(plan, layout, dialect="clifft")

    assert default.text == stim_text.text  # Stim is the default dialect
    assert "HONEST_T" in stim_text.text
    assert "HONEST_T" not in clifft.text
    assert clifft.measurement_columns == stim_text.measurement_columns
    assert bloq.stim_to_clifft_text(stim_text.text) == clifft.text

    with pytest.raises(bloq.InvalidArgumentError, match="unknown Stim dialect"):
        bloq.emit_plan_stim(plan, layout, dialect="bogus")


def test_emit_plan_stim_reports_a_missing_layout_coordinate(y_memory_program):
    _, program = y_memory_program
    node = program.deterministic_emit_order()[0]
    with pytest.raises(bloq.StimEmissionError):
        bloq.emit_plan_stim(program.emission_plan(node), {})


def test_expanded_measurement_columns_follow_the_unrolled_circuit(y_memory_program):
    _, base = y_memory_program
    program = bloq.compile(bloq.GalleryItem("y_memory").load(), distance=3)
    edge = next(
        (e.source, e.target)
        for e in program.edges()
        if isinstance(e.edge, bloq.ir.BloqEdge.Quantum) and e.source == 1
    )
    padded = program.insert_memory_rounds(*edge, rounds=5)
    circuit = program.emission_plan(padded).circuit
    columns = circuit.expanded_measurement_columns()

    # Unrolling a REPEAT gives more columns than the circuit has measurements.
    assert columns.count > len(columns)
    assert len(columns) == len(columns.as_dict())
    assert dict(columns) == columns.as_dict()
    assert list(columns) == columns.keys()
    assert set(columns) == set(columns.as_dict())
    assert dict(columns.as_dict()) == {m: columns.column(m) for m in columns.as_dict()}
    for measurement in columns.as_dict():
        assert measurement in columns
        assert columns[measurement] == columns.column(measurement)
    assert columns.column(10_000) is None
    assert 10_000 not in columns
    with pytest.raises(KeyError):
        columns[10_000]

    # A loop-free node reports one column per measurement.
    flat = base.emission_plan(0).circuit.expanded_measurement_columns()
    assert flat.count == len(flat)
    assert dict(flat) == flat.as_dict()


# ---------------------------------------------------------------------------
# dunders: pickling, copying, equality, iteration
# ---------------------------------------------------------------------------


def test_bloq_pickles_through_its_binary_codec(y_memory_program):
    _, program = y_memory_program
    revived = pickle.loads(pickle.dumps(program))
    assert revived == program
    assert revived.to_binary() == program.to_binary()
    assert bloq.emit_stim(revived) == bloq.emit_stim(program)


def test_copies_are_independent(y_memory_program):
    graph, fresh = y_memory_program
    deep = copy.deepcopy(fresh)
    assert copy.copy(fresh) == fresh and deep == fresh

    edge = next(
        (e.source, e.target)
        for e in fresh.edges()
        if isinstance(e.edge, bloq.ir.BloqEdge.Quantum) and e.source == 1
    )
    deep.insert_memory_rounds(*edge, rounds=2)
    assert deep != fresh, "mutating a deepcopy changed the original"
    assert copy.deepcopy(graph) == graph


def test_remap_stim_observable_index_does_not_saturate_to_u64_max():
    with pytest.raises(bloq.InvalidArgumentError, match="fitting u64"):
        bloq.remap_stim_circuit(
            "OBSERVABLE_INCLUDE(18446744073709551616)",
            {},
            observable_map={2**64 - 1: [2]},
        )
    largest_float_below_limit = 2**64 - 2048
    remapped, _ = bloq.remap_stim_circuit(
        f"OBSERVABLE_INCLUDE({largest_float_below_limit})",
        {},
        observable_map={largest_float_below_limit: [3]},
    )
    assert remapped == "OBSERVABLE_INCLUDE(3)"


def test_remap_stim_circuit_tracks_records_across_repeats_and_skip():
    seed = {9: 19}
    text = r"""# remapped inside a larger circuit
REPEAT 2 {
    M 2
    MPP !X0*Y1
    S[old] 1
    SHIFT_COORDS(0.5)
    DETECTOR[λ\C\B\n\r](0) rec[-1]
}
CX rec[-5] 0
OBSERVABLE_INCLUDE(3) rec[-1]
"""
    out, updates = bloq.remap_stim_circuit(
        text,
        {0: 4, 1: 5},
        skip={"M"},
        honest_t=True,
        observable_map={3: [7, 8]},
        measurement_map=seed,
        source_measurement_start=10,
        destination_measurement_start=20,
    )
    assert seed == {9: 19}
    assert updates == {11: 20, 13: 21}
    assert out == r"""MPP !X4*Y5
S[HONEST_T] 5
DETECTOR[λ\C\B\n\r](0.5) rec[-1]
MPP !X4*Y5
S[HONEST_T] 5
DETECTOR[λ\C\B\n\r](1) rec[-1]
CX rec[-3] 4
OBSERVABLE_INCLUDE(7) rec[-1]
OBSERVABLE_INCLUDE(8) rec[-1]"""


# ---------------------------------------------------------------------------
# Block-graph read and mutation accessors
# ---------------------------------------------------------------------------


def test_pipe_lookup_and_mutation_accessors_round_trip():
    graph = bloq.GalleryItem.THREE_CNOTS.load()
    pipe = graph.pipes()[0]
    u, v = pipe.src, pipe.dst

    assert graph.get_pipe(u, v) == pipe
    assert graph.get_pipe(u, (99, 99, 99)) is None

    graph.set_pipe_tag(u, v, "marked")
    graph.set_pipe_hadamard(u, v, not pipe.hadamard)
    changed = graph.get_pipe(u, v)
    assert changed.tag == "marked"
    assert changed.hadamard is not pipe.hadamard

    assert graph.remove_pipe(u, v) == changed
    assert graph.get_pipe(u, v) is None
    assert graph.remove_pipe(u, v) is None


def test_block_mutation_accessors_retarget_the_stored_block():
    graph = bloq.BlockGraph()
    graph.add_block(bloq.Block((0, 0, 0), "ZXZ"))
    graph.set_block_kind((0, 0, 0), "PORT")
    graph.set_block_tag((0, 0, 0), "named")
    stored = graph.get_block((0, 0, 0))
    assert stored.kind.is_port
    assert stored.tag == "named"

    with pytest.raises(bloq.BlockGraphError):
        graph.set_block_kind((9, 9, 9), "PORT")
    with pytest.raises(bloq.BlockGraphError):
        graph.set_block_tag((9, 9, 9), "named")


def test_planar_rotation_uses_the_attached_corner():
    graph = bloq.BlockGraph.from_text(
        "BLOG 1.0\n0: Port [-1,0,0] role=input\n1: rotate X [0,0,0] -> [1,1,0]\n"
        "2: Port [1,2,0] role=output\n0 -> 1\n1 -> 2\nfeedback X 1 -> +Y"
    )
    assert graph.get_block((0, 0, 0)).kind == bloq.BlockKind.patch_rotation("X", (1, 1))
    target = bloq.FeedbackTarget("X", (1, 1, 0), direction="+Y")
    assert graph.actions() == [bloq.Action.feedback([target])]
    zx = bloq.to_zx_graph(graph)
    assert zx.is_output_port(zx.node_at((1, 2, 0)).id)


def test_gradual_rotation_parameters_and_shared_corridor():
    kinds = bloq.BlockKind
    sequential = kinds.sequential_rotation(bloq.Basis.Z, "-y")
    assert sequential.rotation_variant == "sequential"
    assert sequential.growth_direction == bloq.Direction.Y_MINUS
    assert sequential.rotation_basis == bloq.Basis.Z
    assert sequential.movement == (0, 0)
    assert bloq.Block((1, 2, 3), sequential).reservations == {
        (1, y, z): "full" for y in (1, 2) for z in (3, 4)
    }

    graph = bloq.BlockGraph()
    kind = kinds.balanced_rotation("X", bloq.UDirection.Y)
    assert kind.is_patch_rotation and kind.is_gradual_rotation
    assert kind.growth_axis == bloq.UDirection.Y and kind.growth_direction is None
    for y, part in [(0, "south_half"), (2, "north_half")]:
        block = bloq.Block((0, y, 0), kind)
        assert block.reservations[0, 1, 0] == part
        graph.add_block(block)
        for z, direction in [(-1, "-Z"), (1, "+Z")]:
            graph.add_block(bloq.Block((0, y, z), "Port"))
            graph.add_pipe(bloq.Pipe(block.pos, direction))
    assert graph.rotate_about_origin("Z", 1).get_block((-2, 0, 0)).kind == kinds.balanced_rotation("Z", "X")
    assert bloq.BlockGraph.from_text(graph.to_text()).get_block((0, 0, 0)).kind == kind
    with pytest.raises(bloq.BlockGraphError):
        graph.add_block(bloq.Block((1, 1, 0), kinds.extended_rotation("Z", "X")))
    with pytest.raises(bloq.InvalidArgumentError):
        kinds.sequential_rotation("X", "+Z")
    with pytest.raises(bloq.InvalidArgumentError):
        kinds.extended_rotation("Z", "Z")


def test_zx_validate_and_measurement_columns():
    g = bloq.BlockGraph.from_text(
        "BLOG 1.0\n0: ZXZ [0,0,0]\n1: Z [0,0,1]\n0 -> +Z\nm = measure 1\n"
    )
    zx = bloq.to_zx_graph(g)
    zx.validate_for_program()
    assert zx.measurement_columns() == {"m": zx.node_at((0, 0, 1)).id}
    edge_zx = bloq.to_zx_graph(bloq.GalleryItem.T_GATE.load())
    edge = edge_zx.edge_between(
        edge_zx.node_at((0, 0, 1)).id, edge_zx.node_at((1, 0, 1)).id
    )
    assert edge_zx.measurement_columns() == {"mzz": edge.id}
