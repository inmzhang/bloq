"""Split the last ordinary CX layer into adjacent disjoint layers."""

import hashlib
import json
from pathlib import Path

import stim


def stretch(circuit, d, p):
    coords = circuit.get_final_qubit_coordinates()
    moments = [[]]
    for op in circuit.flattened():
        if op.name == "TICK":
            moments.append([])
        else:
            moments[-1].append(op)
    out = stim.Circuit()
    rounds = 0
    for i, moment in enumerate(moments):
        next_ops = moments[i + 1] if i + 1 < len(moments) else []
        if not (
            any(op.name == "CX" for op in moment)
            and any(op.name in ("M", "MX") for op in next_ops)
        ):
            for op in moment:
                out.append(op)
        else:
            assert {op.name for op in moment} <= {"DEPOLARIZE1", "CX", "DEPOLARIZE2"}
            assert next_ops[0].name == "DEPOLARIZE1"
            idle = {t.value for t in next_ops.pop(0).targets_copy()}
            groups = [[], []]
            all_pairs = [
                t.value for op in moment if op.name == "CX" for t in op.targets_copy()
            ]
            noisy_pairs = [
                t.value
                for op in moment
                if op.name == "DEPOLARIZE2"
                for t in op.targets_copy()
            ]
            assert noisy_pairs == all_pairs and len(set(all_pairs)) == len(all_pairs)
            assert not idle.intersection(all_pairs)
            footprint = set(all_pairs) | idle
            assert footprint == set(coords)
            for a, b in zip(all_pairs[::2], all_pairs[1::2], strict=True):
                _ax, ay = next(
                    coords[q] for q in (a, b) if all(int(u) % 2 == 0 for u in coords[q])
                )
                # On alternating ancilla rows, the final CX takes slot 5.
                groups[int(ay // 2) % 2].extend([a, b])
            for op in moment:
                if op.name == "DEPOLARIZE1":
                    out.append(op)  # previous layer's idles
            for k, pairs in enumerate(groups):
                assert (
                    min(coords[q][0] for q in pairs) < 2 * d
                    and max(coords[q][0] for q in pairs) > 2 * d + 2
                )
                out.append("CX", pairs)
                out.append("DEPOLARIZE2", pairs, p)
                out.append("TICK")
                remaining = sorted(footprint - set(pairs))
                if remaining:
                    out.append("DEPOLARIZE1", remaining, p)
            rounds += 1
            continue  # second tick already emitted
        if next_ops:
            out.append("TICK")
    assert rounds == d and out.num_ticks == circuit.num_ticks + d
    assert out.without_noise().num_measurements == circuit.num_measurements
    assert out.num_observables == 2 and out.num_detectors == circuit.num_detectors
    # Same noiseless operations, modulo reordering disjoint gates. Require
    # identical detector/observable flows and identical reference readout.
    assert (
        out.without_noise().flow_generators()
        == circuit.without_noise().flow_generators()
    )
    assert (out.reference_sample() == circuit.reference_sample()).all()
    out.detector_error_model()
    return out


if __name__ == "__main__":
    for manifest, dest in [
        ("manifest.json", "five.json"),
        ("refinement.json", "five2.json"),
    ]:
        rows = []
        for r in json.loads(Path(manifest).read_text()):
            if r["layout"] != "regular":
                continue
            path = r["path"].replace("regular", "regular5")
            c = stretch(stim.Circuit.from_file(r["path"]), r["d"], r["ppm"] / 1e6)
            c.to_file(path)
            rows.append(
                r
                | {
                    "layout": "regular5",
                    "path": path,
                    "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                }
            )
        Path(dest).write_text(json.dumps(rows, indent=2))
