"""Sample one ordinary-MWPM shard for an archived two-port circuit on Linux."""

import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np
import pymatching
import stim


def sample_chunk(part):
    name = f"minimal-h-mc1/full/{seed_arm}/{distance}/{ppm}/{part}"
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    sampler = circuit.compile_detector_sampler(seed=seed)
    hist = np.zeros(4, dtype=np.int64)
    for _ in range(8):
        det, obs = sampler.sample(512, separate_observables=True, bit_packed=True)
        native = det[:, : (native_detectors + 7) // 8].copy()
        if native_detectors % 8:
            native[:, -1] &= (1 << (native_detectors % 8)) - 1
        pred = matching.decode_batch(
            native, bit_packed_shots=True, bit_packed_predictions=True
        )
        hist += np.bincount((pred ^ obs)[:, 0], minlength=4)
    return hist


def main():
    global circuit, matching, native_detectors, seed_arm, distance, ppm
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", choices=["regular", "regular5", "hadamard"])
    parser.add_argument("distance", type=int)
    parser.add_argument("ppm", type=int)
    parser.add_argument("shard", type=int)
    parser.add_argument("shots", type=int, help="Shots for the entire sampling cell")
    args = parser.parse_args()
    distance, ppm = args.distance, args.ppm
    seed_arm = {"regular": "R4", "regular5": "R", "hadamard": "H"}[args.layout]
    block = 2097152
    start = args.shard * block
    if args.shots % 4096 or not 0 <= start < args.shots:
        parser.error("Expected a valid shard and a cell shot count divisible by 4096")
    n = min(block, args.shots - start)
    path = Path("circuits", f"{args.layout}-{distance}-{ppm}.stim")
    base = stim.Circuit.from_file(path)
    circuit = (
        stim.Circuit.from_file(path.with_name(f"flagged-{distance}-{ppm}.stim"))
        if args.layout == "hadamard"
        else base
    )
    native_detectors = base.num_detectors
    matching = pymatching.Matching.from_detector_error_model(
        base.detector_error_model(
            decompose_errors=True,
            block_decomposition_from_introducing_remnant_edges=True,
        )
    )
    parts = range(start // 4096, (start + n) // 4096)
    workers = min(len(parts), int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        hist = sum(pool.imap_unordered(sample_chunk, parts))
    assert sum(hist) == n
    print(json.dumps(hist.tolist()))


if __name__ == "__main__":
    main()
