"""Render every cut of the distance-five straight and concurrent X/Y wall rounds."""

import json
from pathlib import Path
import sys

import stim

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from stim_slices import compose, stage  # noqa: E402 (standalone sibling tool)

ASSETS = ROOT / "docs/_static/constructions"


def render(name, title, record):
    circuit = stim.Circuit.from_file(ASSETS / record["stim"])
    d = record["distance"]
    # A repeat-body boundary can contribute an empty TICK between rounds.
    # Locate the actual reset and measurement cuts in the full compiled timeline.
    starts, stops = set(), set()
    tick = 0
    for op in circuit.flattened():
        if op.name == "TICK":
            tick += 1
        elif op.name in {"R", "RX", "RY"}:
            starts.add(tick)
        elif op.name in {"M", "MX", "MY"}:
            stops.add(tick)
    starts = sorted(starts)
    assert len(starts) == d == 5 and stops == {t+6 for t in starts}
    rows = []
    for r, start in enumerate(starts):
        label = "Initialization" if r == 0 else "Final data readout" if r == d - 1 else "Bulk"
        rows.append(stage(f"Round {r + 1} · {label}", start, start + 7))
    columns = ("Prepare", *(f"CX/CZ {i}" for i in range(1, 6)), "Read out")
    svg = compose(circuit, rows, title, column_labels=columns, pin_wall_readouts=True)
    (ROOT / "docs/assets" / f"{name}-rounds.svg").write_text(svg)


if __name__ == "__main__":
    cases = {r["name"]: r for r in json.loads((ASSETS/"manifest.json").read_text())["examples"]}
    for name, title in [("spatial-hadamard-x-zxz", "Single X wall   ·   distance 5"),
                        ("spatial-hadamard-elbow-zzx", "Concurrent X/Y walls   ·   ZZX hub   ·   distance 5"),
                        ("spatial-hadamard-elbow-xxz", "Concurrent X/Y walls   ·   XXZ hub   ·   distance 5")]:
        render(name, title, cases[name])
