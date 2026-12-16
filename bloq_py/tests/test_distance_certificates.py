"""Signed logical flows and TropiDist certificates for compiled construction examples."""

import hashlib
import json
from collections import defaultdict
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
# Map patch distance to exact circuit distance. Graphlike distance remains d.
Y_DISTANCES = {3: 3, 5: 5, 7: 6, 9: 7}
FULL_DISTANCES = {3: 3, 5: 5, 7: 7}
CASES = [
    (name, d, exact)
    for name in FLOWS
    for d, exact in (Y_DISTANCES if name.startswith("y-") else FULL_DISTANCES).items()
]


def compile_example(name, d):
    source = (EXAMPLES / f"{name}.blog").read_text()
    program = bloq.compile(bloq.BlockGraph.from_text(source), distance=d)
    return bloq.emit_stim(program, noise=1e-3, validate=True).flattened()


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
        side = int(circuit[:i].num_measurements > 0)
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
            result = search.distance(full, k_table=1, kmax=d)
            if result["distance"] != exact or result["lower_bound"] != exact:
                raise ValueError(f"{name} d={d}: {result['runs']}")
            witness = [full.col_meta[j][0] for j in result["solutions"][0]]
            dem = circuit.detector_error_model()
            replay(circuit, dem, witness)
            records.append(dict(name=name, d=d, lower_bound=exact, dem_sha256=digest(dem), witness=witness))
            print(f"{name} d={d} certified distance {exact}", flush=True)
    CERTIFICATES.write_text("".join(json.dumps(r) + "\n" for r in records))
