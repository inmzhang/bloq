"""Run one manifest cell on Linux. Fork after the two decoders are built."""

import hashlib
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import stim
from bsd import BSDMWPM, Status, classify_css_components, filter_dem_observables


def sample(part):
    namespace = "ported-pipes-v2" if row.get("run") == 2 else "ported-pipes-v1"
    if row["layout"] in {"early", "late", "original"}:
        namespace = "ported-retime-v1"
    seed = int.from_bytes(
        hashlib.sha256(f"{namespace}/{row['sha256']}/{part}".encode()).digest()[:8],
        "little",
    )
    sampler = circuit.compile_detector_sampler(seed=seed)
    shots = row["shots"] // partitions
    hist = np.zeros(4, dtype=np.int64)
    for start in range(0, shots, 256):
        det, obs = sampler.sample(min(256, shots - start), separate_observables=True)
        pred = np.zeros_like(obs)
        for i, syndrome in enumerate(det):
            if syndrome.any():
                for bit, decoder in decoders:
                    result = decoder.decode_shot(syndrome)
                    assert result.status == Status.OK_VALID
                    pred[i, bit] = result.pred_obs[0]
        err = pred ^ obs
        hist += np.bincount(err[:, 0].astype(int) + 2 * err[:, 1], minlength=4)
    return hist.tolist()


if __name__ == "__main__":
    idx = int(sys.argv[1])
    row = json.loads(
        Path(sys.argv[2] if len(sys.argv) > 2 else "manifest.json").read_text()
    )[idx]
    assert hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest() == row["sha256"]
    circuit = stim.Circuit.from_file(row["path"])
    dem = circuit.detector_error_model()
    base = stim.Circuit.from_file(row.get("base_path", row["path"]))
    comps, heralds = classify_css_components(base)
    assert not heralds and sorted(ls for ds, ls in comps) == [(0,), (1,)]
    decoders = []
    for primary, (bit,) in comps:
        opposite = sorted(set(range(circuit.num_detectors)) - set(primary))
        decoder = BSDMWPM(
            None,
            filter_dem_observables(dem, [bit]),
            sector_map=(primary, opposite, ()),
            iterations=10,
            zero_iterations=10,
        )
        assert decoder._has_fast_weights
        quiet = decoder.decode_shot(np.zeros(circuit.num_detectors, dtype=np.uint8))
        assert quiet.status == Status.OK_VALID and not quiet.pred_obs.any()
        decoders.append((bit, decoder))
    group = int(sys.argv[3]) if len(sys.argv) > 3 else None
    partitions = 1024 if group is not None else 64
    parts = range(group * 128, (group + 1) * 128) if group is not None else range(64)
    with mp.get_context("fork").Pool(
        int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    ) as pool:
        counts = pool.map(sample, parts, chunksize=1)
    assert sum(map(sum, counts)) == row["shots"] * len(parts) // partitions
    out = Path("shards2" if row.get("run") == 2 else "shards")
    if "base_path" in row:
        out = Path(str(out) + "-flagged")
    if row["layout"] == "regular5":
        out = Path(str(out) + "-regular5")
    if row["layout"] in {"early", "late", "original"}:
        out = Path("shards-retime")
    out.mkdir(exist_ok=True)
    path = out / f"{idx}.json"
    if group is not None:
        path = out / f"{idx}-{group}.group"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(dict(**row, counts=counts)))
    tmp.replace(path)
