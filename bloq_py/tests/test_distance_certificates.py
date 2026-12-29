"""Signed logical flows and TropiDist certificates for compiled construction examples."""

import hashlib
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import bloq
import pytest
import stim

EXAMPLES = Path(__file__).parents[2] / "docs/_static/constructions"
CERTIFICATES = Path(__file__).with_name("distance_certificates.jsonl")
FLOWS = {
    "planar-rotation": ["XX", "ZZ"],
    "spatial-hadamard-x-zxz": ["XZ", "ZX"],
    "spatial-hadamard-x-xzx": ["XZ", "ZX"],
    "spatial-hadamard-y-zxz": ["XZ", "ZX"],
    "spatial-hadamard-y-xzx": ["XZ", "ZX"],
    "spatial-hadamard-elbow-xxz": ["XX", "ZZ"],
    "spatial-hadamard-elbow-zzx": ["XX", "ZZ"],
    "y-initialization-zxz": ["IY"],
    "y-initialization-xzx": ["IY"],
    "y-measurement-zxz": ["YI"],
    "y-measurement-xzx": ["YI"],
}
for variant in ("sequential", "balanced", "extended", "balanced-pair"):
    count = 2 if variant == "balanced-pair" else 1
    FLOWS[f"gradual-{variant}"] = sorted(["XX", "ZZ"] * count)
    FLOWS[f"gradual-{variant}-h"] = sorted(["XZ", "ZX"] * count)

# Map patch distance to exact circuit distance. Graphlike distance remains d.
Y_DISTANCES = {3: 3, 5: 5, 7: 6, 9: 7}
FULL_DISTANCES = {3: 3, 5: 5, 7: 7}
GRADUAL_DISTANCES = {**FULL_DISTANCES, 9: 9}
CASES = [
    (name, d, exact)
    for name in FLOWS
    for d, exact in (
        Y_DISTANCES if name.startswith("y-") else
        GRADUAL_DISTANCES if name.startswith("gradual-") else FULL_DISTANCES
    ).items()
]


def compile_example(name, d):
    example = name.removesuffix("-h")
    source = (EXAMPLES / f"{example}.blog").read_text()
    if name != example:
        rewritten = source.replace("1 -> +Z", "1 -H> +Z").replace("4 -> +Z", "4 -H> +Z")
        assert rewritten != source, f"expected outgoing pipe rewrite for {name}"
        source = rewritten
    program = bloq.compile(bloq.BlockGraph.from_text(source), distance=d)
    return bloq.emit_stim(program, noise=1e-3, validate=True, align_moments=example.endswith("-pair")).flattened()


def check_logical_flows(circuit, expected):
    assert circuit.num_observables == len(expected)
    faces = [["I", "I"] for _ in expected]
    for i, op in enumerate(circuit):
        if op.name != "OBSERVABLE_INCLUDE":
            continue
        targets = op.targets_copy()
        if targets[0].is_measurement_record_target:
            continue
        # The two logical strings of a Y boundary intersect at one physical Y.
        axes = [t.pauli_type for t in targets]
        if "Y" in axes:
            assert axes.count("Y") == 1 and set(axes) == {"X", "Y", "Z"}
            axis = "Y"
        else:
            (axis,) = set(axes)
        k = int(op.gate_args_copy()[0])
        # Parallel inputs can each include logical Paulis just before their
        # own MPP. All such projections share the initial tick.
        side = int(circuit[:i].num_ticks > 0)
        assert faces[k][side] == "I"
        faces[k][side] = axis
    assert sorted("".join(pair) for pair in faces) == expected
    # Stim includes both boundary Paulis and every record correction in the signed flow.
    for k, (p, q) in enumerate(faces):
        assert circuit.has_flow(stim.Flow(included_observables=[k])), f"observable {k}: {p} -> {q}"


def replay(circuit, dem, witness):
    """Inject actual faults before feedback so record flips propagate to live qubits."""
    errors = [op for op in dem if op.type == "error"]
    assert len(set(witness)) == len(witness) and all(0 <= i < len(errors) for i in witness)
    selected = stim.DetectorErrorModel()
    expected = set()
    for i in witness:
        selected.append(errors[i])
        expected.symmetric_difference_update(errors[i].targets_copy())
    explained = circuit.explain_detector_error_model_errors(
        dem_filter=selected, reduce_to_one_representative_error=True,
    )
    assert len(explained) == len(witness)
    injections = defaultdict(stim.Circuit)
    flips = set()
    for error in explained:
        (loc,) = error.circuit_error_locations
        if loc.flipped_measurement is not None:
            flips.add(loc.flipped_measurement.record_index)
        for term in loc.flipped_pauli_product:
            t = term.gate_target
            injections[loc.stack_frames[0].instruction_offset].append(t.pauli_type + "_ERROR", [t.value], 1)

    sim = stim.FlipSimulator(batch_size=1, disable_stabilizer_randomization=True)
    for i, op in enumerate(circuit):
        if i in injections:
            sim.do(injections[i])
        if op.name in ("M", "MX", "MY"):
            for t in op.targets_copy():
                sim.do(stim.CircuitInstruction(op.name, [t], [int(sim.num_measurements in flips)]))
        elif not stim.gate_data(op.name).is_noisy_gate or op.name == "MPP":
            sim.do(op)
    assert not sim.get_detector_flips().any()
    flipped = sim.get_observable_flips()[:, 0].nonzero()[0]
    assert expected and {stim.target_logical_observable_id(int(i)) for i in flipped} == expected


def digest(dem):
    # Unit fault weights depend on the error supports, independent of probability roundoff.
    return hashlib.sha256(str(dem.rounded(0)).encode()).hexdigest()


def gradual_css_problem(full, d, hadamard):
    """Restrict the d=9 search to pure CSS faults only after proving exactness.

    Each undetected logical fault has a nontrivial projection in at least
    one sector. Check that *every* undecomposed mechanism projects to zero
    or an actual single mechanism in the original DEM. Thus projecting never
    increases weight, and all retained columns (including hyperedges) lift
    unchanged, with their original replay indices.

    Note: assumes ``hadamard`` applies uniformly to every patch in ``full``
    (matching the uniform ``-h`` certificate suite); any mismatched partition
    fails the explicit unit-cost lifting check.
    """
    # An outgoing H changes the checkerboard phase in the final port checks.
    cut = full.nrows - (d * d - 1) * (full.nobs // 2) if hadamard else full.nrows
    rows = sum(1 << i for i, xy in enumerate(full.row_meta) if (sum(xy) % 4 == 2) ^ (i >= cut))
    labels = sum(1 << i for i in range(full.nobs) if (i % 2 == 1) ^ hadamard)
    columns = set(zip(full.h, full.l, strict=True))
    columns.add((0, 0))
    keep = []
    for i, (h, logical) in enumerate(zip(full.h, full.l, strict=True)):
        a = h & rows, logical & labels
        b = h & ~rows, logical & ~labels
        if a not in columns or b not in columns:
            raise ValueError(f"CSS projection of column {i} does not lift at unit cost")
        if (0, 0) in (a, b):
            keep.append(i)
    return replace(full, h=[full.h[i] for i in keep], l=[full.l[i] for i in keep],
                   col_meta=[full.col_meta[i] for i in keep])


def test_gradual_css_problem_lifts_and_rejects_mixed_columns():
    from dataclasses import dataclass

    @dataclass
    class FakeProblem:
        nrows: int
        nobs: int
        row_meta: list[tuple[int, int]]
        h: list[int]
        l: list[int]  # noqa: E741 - matches TropiDist DemProblem field name
        col_meta: list[tuple[int]]

    # Sector A: detector 0 (0+2=2 mod 4), logical 1; Sector B: detector 1 (0+0=0 mod 4), logical 0.
    base = FakeProblem(
        nrows=2,
        nobs=2,
        row_meta=[(0, 2), (0, 0)],
        h=[0b01, 0b10, 0b11],
        l=[0b10, 0b01, 0b11],
        col_meta=[(10,), (20,), (30,)],
    )
    reduced = gradual_css_problem(base, d=3, hadamard=False)
    assert reduced.h == [0b01, 0b10]
    assert reduced.l == [0b10, 0b01]
    assert reduced.col_meta == [(10,), (20,)]

    # Removing sector B's single mechanism makes column 2 unliftable at unit cost.
    unliftable = FakeProblem(
        nrows=2,
        nobs=2,
        row_meta=[(0, 2), (0, 0)],
        h=[0b01, 0b11],
        l=[0b10, 0b11],
        col_meta=[(10,), (30,)],
    )
    with pytest.raises(ValueError, match="does not lift at unit cost"):
        gradual_css_problem(unliftable, d=3, hadamard=False)


@pytest.mark.parametrize("name,d,exact", CASES)
def test_distance_certificate(name, d, exact):
    circuit = compile_example(name, d)
    check_logical_flows(circuit, FLOWS[name])
    circuit.detector_error_model(decompose_errors=True, block_decomposition_from_introducing_remnant_edges=True)
    dem = circuit.detector_error_model()
    assert len(dem.shortest_graphlike_error(ignore_ungraphlike_errors=True)) == d
    records = map(json.loads, CERTIFICATES.read_text().splitlines())
    (record,) = (r for r in records if r["name"] == name and r["d"] == d)
    assert digest(dem) == record["dem_sha256"], "regenerate with just distance-certificates"
    assert len(record["witness"]) == record["lower_bound"] == exact
    replay(circuit, dem, record["witness"])


if __name__ == "__main__":
    # Optional exact search on the full, undecomposed model, including hyperedges.
    from cdist import problem, search

    records = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "example.stim"
        for name, d, exact in CASES:
            circuit = compile_example(name, d)
            circuit.to_file(path)
            full = problem.load_dem_problem(str(path))
            model = gradual_css_problem(full, d, name.endswith("-h")) if d == 9 and name.startswith("gradual-") else full
            result = search.distance(model, k_table=1, kmax=d)
            if result["distance"] != exact or result["lower_bound"] != exact:
                raise ValueError(f"{name} d={d}: {result['runs']}")
            witness = [model.col_meta[j][0] for j in result["solutions"][0]]
            dem = circuit.detector_error_model()
            replay(circuit, dem, witness)
            records.append(dict(name=name, d=d, lower_bound=exact, dem_sha256=digest(dem), witness=witness))
            print(f"{name} d={d} certified distance {exact}", flush=True)
    CERTIFICATES.write_text("".join(json.dumps(r) + "\n" for r in records))
