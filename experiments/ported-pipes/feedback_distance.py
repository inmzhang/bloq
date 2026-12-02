"""Measure per-observable graph distance with and without the seam feedback."""

import csv
from pathlib import Path

import pymatching
import stim
from bsd import classify_css_components
from grid import DISTANCES


def remove_feedback(circuit):
    result = stim.Circuit()
    for op in circuit.flattened():
        if op.name in ("CX", "CZ"):
            targets = op.targets_copy()
            quantum_pairs = [
                target
                for control, data in zip(targets[::2], targets[1::2], strict=True)
                if not control.is_measurement_record_target
                for target in (control, data)
            ]
            if quantum_pairs:
                result.append(op.name, quantum_pairs)
        else:
            result.append(op)
    return result


def graph_distance(edges):
    graph = stim.DetectorErrorModel()
    for detectors, flips in edges:
        targets = [stim.DemTarget.relative_detector_id(det) for det in detectors]
        if flips:
            targets.append(stim.DemTarget.logical_observable_id(0))
        if targets:
            # Only the number of edges enters this distance.
            graph.append("error", 0.01, targets)
    return graph.shortest_graphlike_error(ignore_ungraphlike_errors=False).num_errors


def audit():
    for d in DISTANCES:
        original = stim.Circuit.from_file(f"circuits/hadamard-{d}-1000.stim")
        sectors, _ = classify_css_components(original)
        assert sorted(labels for _, labels in sectors) == [(0,), (1,)]
        for feedback, circuit in [("on", original), ("off", remove_feedback(original))]:
            decomposed = circuit.detector_error_model(
                decompose_errors=True,
                block_decomposition_from_introducing_remnant_edges=True,
            )
            matching = pymatching.Matching.from_detector_error_model(decomposed)
            model = circuit.detector_error_model().flattened()
            for detectors, (bit,) in sectors:
                primary = set(detectors)
                projected = set()
                for op in model:
                    if op.type != "error":
                        continue
                    targets = op.targets_copy()
                    ds = tuple(
                        t.val
                        for t in targets
                        if t.is_relative_detector_id() and t.val in primary
                    )
                    flip = stim.DemTarget.logical_observable_id(bit) in targets
                    assert len(ds) <= 2 and (ds or not flip)
                    projected.add((ds, flip))
                edges = (
                    ((u,) if v is None else (u, v), bit in meta["fault_ids"])
                    for u, v, meta in matching.edges()
                )
                yield (
                    d,
                    feedback,
                    ("XZ", "ZX")[bit],
                    graph_distance(edges),
                    graph_distance(sorted(projected)),
                )


if __name__ == "__main__":
    with Path("feedback-distance.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "d",
                "feedback",
                "observable",
                "ordinary_matching_edges",
                "projected_primary_edges",
            ]
        )
        writer.writerows(audit())
