"""Compile the two BLOG inputs and verify the port Pauli products."""

import hashlib
import json
from pathlib import Path

from grid import CELLS

import bloq

dest = Path("circuits")
dest.mkdir(exist_ok=True)
manifest = []
for layout, d, ppm, shots in CELLS:
    graph = bloq.BlockGraph.load(f"{layout}.blog")
    graph.validate()
    circuit = bloq.compile_to_stim(graph, distance=d, noise=ppm / 1e6)
    assert circuit.num_observables == 2
    boundary = {0: [], 1: []}
    for inst in circuit.flattened():
        if inst.name == "OBSERVABLE_INCLUDE":
            targets = inst.targets_copy()
            if targets[0].is_measurement_record_target:
                continue
            kinds = {
                "X" if t.is_x_target else "Z" if t.is_z_target else "?" for t in targets
            }
            assert len(kinds) == 1 and len(targets) == d
            boundary[int(inst.gate_args_copy()[0])].append(kinds.pop())
    assert boundary == (
        {0: ["X", "X"], 1: ["Z", "Z"]}
        if layout == "regular"
        else {0: ["Z", "X"], 1: ["X", "Z"]}
    )  # emitter visits right port first
    det, obs = (
        circuit.without_noise()
        .compile_detector_sampler(seed=123)
        .sample(64, separate_observables=True)
    )
    assert not det.any() and not obs.any()
    path = dest / f"{layout}-{d}-{ppm}.stim"
    circuit.to_file(path)
    manifest.append(
        {
            "layout": layout,
            "d": d,
            "ppm": ppm,
            "shots": shots,
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    )
Path("manifest.json").write_text(json.dumps(manifest, indent=2))
