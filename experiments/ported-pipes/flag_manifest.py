import hashlib
import json
from pathlib import Path

import stim
from flags import with_seam_flags

for source, target in [
    ("manifest.json", "flags.json"),
    ("refinement.json", "flags2.json"),
]:
    rows = []
    for row in json.loads(Path(source).read_text()):
        if row["layout"] == "hadamard":
            circuit = stim.Circuit.from_file(row["path"])
            augmented = with_seam_flags(circuit, row["d"])
            augmented.detector_error_model()  # rejects nondeterministic detectors
            dest = row["path"].replace("hadamard", "flagged")
            augmented.to_file(dest)
            rows.append(
                row
                | {
                    "base_path": row["path"],
                    "path": dest,
                    "sha256": hashlib.sha256(Path(dest).read_bytes()).hexdigest(),
                }
            )
    Path(target).write_text(json.dumps(rows, indent=2))
