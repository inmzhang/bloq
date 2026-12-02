"""Check each plotted surface against its emitted observable and extraction schedule."""

import re
from pathlib import Path

import stim

import bloq

HERE = Path(__file__).resolve().parent
MIXED = HERE.parents[1] / "bloq_test/assets/spatial_wall_stress/mixed-ladder.blog"
PORTS = [(-1, 0, 0), (3, 1, 2), (0, -1, 2), (2, 2, 2)]
LABELS = {"mixed": {3: "XIZI", 2: "ZXXZ"}, "regular": {2: "XIXI", 3: "ZZZZ"}}


def declared_surfaces(graph, labels):
    paths = {}
    for index, label in labels.items():
        stabilizer = graph.stabilizers()[index].stabilizer
        port_terms = stabilizer.port_stabilizer
        assert (
            "".join(
                str(port_terms[p]).split(".")[-1] if p in port_terms else "I"
                for p in PORTS
            )
            == label
        )
        paths[label[0]] = {tuple(sorted(edge)) for edge in stabilizer.interior_edges}
    return paths


def check_rounds(circuit, d):
    entangling_slots = 0
    used = set()
    rounds = []
    for op in circuit.flattened():
        if op.name == "TICK":
            entangling_slots += bool(used)
            used.clear()
        elif op.name in {"CX", "CZ"}:
            targets = op.targets_copy()
            for a, b in zip(targets[::2], targets[1::2], strict=True):
                if a.is_measurement_record_target:
                    continue
                assert not used.intersection((a.value, b.value))
                used.update((a.value, b.value))
        elif op.name in {"M", "MX"} and entangling_slots:
            rounds.append(entangling_slots)
            entangling_slots = 0
    assert rounds == [5] * d, rounds


def check_emission(graph, d, labels, sample):
    segments = bloq.emit_stim_segments(bloq.compile(graph, distance=d), noise=0.001)
    circuit = stim.Circuit(segments.to_text())
    assert circuit == stim.Circuit.from_file(sample)
    check_rounds(circuit, d)
    paulis = {i: ["I"] * len(PORTS) for i in labels}
    for seg in segments.segments:
        for op in stim.Circuit(seg.text).flattened():
            if op.name != "OBSERVABLE_INCLUDE":
                continue
            index = int(op.gate_args_copy()[0])
            terms = [t for t in op.targets_copy() if not t.is_measurement_record_target]
            if index not in labels or not terms:
                continue
            coord = re.search(
                r"# node \d+: quantum blocks \((-?\d+),(-?\d+),(-?\d+)\)", seg.text
            )
            port = PORTS.index(tuple(map(int, coord.groups())))
            assert len(terms) == d and paulis[index][port] == "I"
            if all(t.is_x_target for t in terms):
                paulis[index][port] = "X"
            else:
                assert all(t.is_z_target for t in terms)
                paulis[index][port] = "Z"
    assert {i: "".join(s) for i, s in paulis.items()} == labels


if __name__ == "__main__":
    shapes = {}
    for layout, file in [("regular", HERE / "regular-ladder.blog"), ("mixed", MIXED)]:
        graph = bloq.BlockGraph.load(str(file))
        shapes[layout] = declared_surfaces(graph, LABELS[layout])
        seams = {tuple(sorted((p.src, p.dst))) for p in graph.pipes() if p.hadamard}
        assert len(seams) == (7 if layout == "mixed" else 0)
        if layout == "mixed":
            assert (
                len(shapes[layout]["Z"] & seams) == 7
                and len(shapes[layout]["X"] & seams) == 1
            )
        for d in (3, 5, 7, 9, 11):
            check_emission(
                graph, d, LABELS[layout], HERE / "samples" / layout / f"ladder-{d}.stim"
            )
    assert shapes["mixed"] == shapes["regular"]
