"""Create a second fixed-budget run for the low-noise cells."""

import json
from pathlib import Path

rows = []
for row in json.loads(Path("manifest.json").read_text()):
    d, p = row["d"], row["ppm"]
    if d >= 5 and p <= 2000:
        shots = 2**23
        if (d == 5 and p <= 200) or (d == 7 and p == 500) or (d >= 9 and p == 1000):
            shots = 2**26
        if d == 11 and p == 1000:
            shots = 2**28
        rows.append(dict(**(row | {"shots": shots}), run=2))
Path("refinement.json").write_text(json.dumps(rows, indent=2))
