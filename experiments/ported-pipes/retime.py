"""Reschedule disjoint couplings inside the five entangling slots."""

import hashlib
import json
from pathlib import Path

import stim
from flags import with_seam_flags


def repack(circuit, d, p, policy):
    moments = [[]]
    for op in circuit.flattened():
        if op.name == "TICK":
            moments.append([])
        else:
            moments[-1].append(op)
    rounds = 0
    for start in range(len(moments) - 6):
        if not any(op.name == "R" for op in moments[start]):
            continue
        layers = moments[start + 1 : start + 6]
        gates = []
        idle_sets = []
        for i, layer in enumerate(layers):
            busy = set()
            assert all(
                op.name in ("CX", "CZ", "DEPOLARIZE1", "DEPOLARIZE2") for op in layer
            )
            for op in layer:
                if op.name not in ("CX", "CZ"):
                    continue
                qs = [t.value for t in op.targets_copy()]
                for a, b in zip(qs[::2], qs[1::2], strict=True):
                    assert not busy.intersection((a, b))
                    gates.append((op.name, a, b, i))
                    busy.update([a, b])
            idle = {
                t.value
                for op in moments[start + 2 + i]
                if op.name == "DEPOLARIZE1"
                for t in op.targets_copy()
            }
            assert not idle & busy
            idle_sets.append(busy | idle)
        assert all(x == idle_sets[0] for x in idle_sets)
        packed = [[] for _ in range(5)]
        last = {}
        for name, a, b, _ in gates if policy == "early" else reversed(gates):
            pos = 1 + max(last.get(a, -1), last.get(b, -1))
            last[a] = last[b] = pos
            assert pos < 5
            packed[pos if policy == "early" else 4 - pos].append((name, a, b))
        for i, layer in enumerate(packed):
            assert layer
            active = set()
            slot = moments[start + 1 + i]
            slot[:] = [op for op in slot if op.name == "DEPOLARIZE1"]
            for gate, a, b in layer:
                active.update((a, b))
                slot.extend(
                    [
                        stim.CircuitInstruction(gate, [a, b]),
                        stim.CircuitInstruction("DEPOLARIZE2", [a, b], [p]),
                    ]
                )
            following = moments[start + 2 + i]
            following[:] = [op for op in following if op.name != "DEPOLARIZE1"]
            idle = sorted(idle_sets[i] - active)
            if idle:
                following.insert(0, stim.CircuitInstruction("DEPOLARIZE1", idle, [p]))
        rounds += 1
    assert rounds == d
    out = stim.Circuit()
    for i, m in enumerate(moments):
        if i:
            out.append("TICK")
        for op in m:
            out.append(op)
    assert out.num_ticks == circuit.num_ticks
    assert (
        out.without_noise().flow_generators()
        == circuit.without_noise().flow_generators()
    )
    return out


def support(c):
    return {
        tuple(op.targets_copy())
        for op in c.detector_error_model().flattened()
        if op.type == "error"
    }


if __name__ == "__main__":
    rows = []
    for d in (5, 7, 9):
        p = 0.003
        original = stim.Circuit.from_file(f"circuits/hadamard-{d}-3000.stim")
        for policy in ("original", "early", "late"):
            base = original if policy == "original" else repack(original, d, p, policy)
            c = with_seam_flags(base, d)
            # Every elementary detector/logical signature (including flags)
            # survives. The probabilities carried by the signatures can change.
            assert support(c) == support(with_seam_flags(original, d))
            name = f"circuits/{policy}-{d}"
            base.to_file(name + "-base.stim")
            path = name + ".stim"
            c.to_file(path)
            rows.append(
                {
                    "layout": policy,
                    "d": d,
                    "ppm": 3000,
                    "shots": 2**22,
                    "base_path": name + "-base.stim",
                    "path": path,
                    "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                }
            )
    Path("retime.json").write_text(json.dumps(rows, indent=2))
