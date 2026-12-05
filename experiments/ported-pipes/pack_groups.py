"""Verify the 1024 equal-size seed streams and pack 16 per stored histogram."""

import json
from pathlib import Path

for folder, manifest, idx in [
    ("shards2", "refinement.json", 0),
    ("shards2", "refinement.json", 1),
    ("shards2-flagged", "flags2.json", 0),
    ("shards2-regular5", "five2.json", 0),
    ("shards2-regular5", "five2.json", 5),
]:
    row = json.loads(Path(manifest).read_text())[idx]
    streams = []
    for group in range(8):
        partial = json.loads(Path(folder, f"{idx}-{group}.group").read_text())
        counts = partial.pop("counts")
        assert partial == row and len(counts) == 128
        assert all(sum(h) == row["shots"] // 1024 for h in counts)
        streams.extend(counts)
    result = [
        [sum(col) for col in zip(*streams[j : j + 16])] for j in range(0, 1024, 16)
    ]
    Path(folder, f"{idx}.json").write_text(json.dumps(dict(**row, counts=result)))
