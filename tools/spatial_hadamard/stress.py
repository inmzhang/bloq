"""Certify connected spatial Hadamard networks and optionally sample both matching decoders."""

import argparse
import csv
import hashlib
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import bloq
from certify import certificate, masks
from verify_corpus import check_rounds


def ladder(colors, four_ports):
    """Place an H wall on each edge whose endpoint colors differ."""
    sites = [(x, y, 1) for x in range(3) for y in range(2)]
    blocks = {p: "ZZX" if bit else "XXZ" for p, bit in zip(sites, colors, strict=True)}
    pipes = []
    for x, y, z in sites:
        source = (x, y, z)
        for target in [(x + 1, y, z), (x, y + 1, z)]:
            if target in blocks:
                pipes.append((source, target, blocks[source] != blocks[target]))

    # Temporal terminals sit on leaves so the two spatial cycles remain intact.
    terminals = [(sites[0], (-1, 0), True, -1), (sites[-1], (1, 0), True, 1)]
    if four_ports:
        terminals.extend([(sites[0], (0, -1), False, 1), (sites[-1], (0, 1), False, 1)])
    ports = []
    for hub, (dx, dy), wall, dz in terminals:
        x, y, z = hub
        leaf = (x + dx, y + dy, z)
        kind = "ZXZ" if dx else "XZZ"
        if (blocks[hub] == "ZZX") ^ wall:
            kind = kind.translate(str.maketrans("XZ", "ZX"))
        blocks[leaf] = kind
        port = (leaf[0], leaf[1], z + dz)
        blocks[port] = "Port"
        ports.append((port, "in" if dz < 0 else "out"))
        pipes.extend([(hub, leaf, wall), (leaf, port, False)])

    ids = {p: i for i, p in enumerate(blocks)}
    lines = ["BLOG 1.0", "", "module main {"]
    for i, (port, role) in enumerate(ports):
        lines.append(f"  {role} p{i}: data = {ids[port]}")
    for (x, y, z), kind in blocks.items():
        lines.append(f"  {ids[x, y, z]}: {kind} [{x},{y},{z}]")
    for left, right, wall in pipes:
        a, b = sorted((left, right))
        lines.append(f"  {ids[a]} {'-H>' if wall else '->'} {ids[b]}")
    return "\n".join([*lines, "}"]) + "\n"


def layouts(fixtures):
    if fixtures:
        root = (
            Path(__file__).resolve().parents[2] / "bloq_test/assets/spatial_wall_stress"
        )
        for name, observables, layers in [
            ("ring", 3, 1),
            ("double-cross", 6, 1),
            ("mixed-ladder", 6, 1),
            ("staircase", 2, 1),
            ("stacked-staircase", 2, 2),
            ("wide-corner-regular", 3, 1),
            ("wide-corner-spatial-port", 3, 1),
        ]:
            yield name, (root / f"{name}.blog").read_text(), observables, layers
    else:
        for colors in itertools.product(range(2), repeat=6):
            for four_ports in [False, True]:
                name = "".join(map(str, colors)) + ("-four" if four_ports else "-two")
                yield name, ladder(colors, four_ports), 6 if four_ports else 4, 1


def sample(circuit, dem, name, distance, shots):
    import numpy as np
    import pymatching

    seed = int.from_bytes(
        hashlib.sha256(f"{name}/d{distance}".encode()).digest()[:8], "little"
    )
    detections, observables = circuit.compile_detector_sampler(seed=seed).sample(
        shots, separate_observables=True, bit_packed=True
    )
    failures = []
    for correlated in (False, True):
        decoder = pymatching.Matching.from_detector_error_model(
            dem, enable_correlations=correlated
        )
        predictions = decoder.decode_batch(
            detections,
            enable_correlations=correlated,
            bit_packed_shots=True,
            bit_packed_predictions=True,
        )
        failures.append(
            int(np.count_nonzero(np.any(predictions != observables, axis=1)))
        )
    return shots, seed, *failures


def run(job):
    (name, source, observables, layers), distance, out, verify, shots = job
    folder = out / name / f"d{distance}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "source.blog").write_text(source)
    graph = bloq.BlockGraph.from_text(source)
    graph.validate()
    circuit = bloq.compile_to_stim(graph, distance=distance, noise=0.001)
    path = folder / "wall.stim"
    path.write_text(str(circuit))
    check_rounds(circuit, layers * distance)
    if circuit.num_observables != observables:
        raise ValueError(f"{name}: missing a port or cycle observable")
    raw = circuit.detector_error_model(flatten_loops=True)
    max_degree = max(len(masks(op)[0]) for op in raw if op.type == "error")
    dem = circuit.detector_error_model(
        decompose_errors=True, block_decomposition_from_introducing_remnant_edges=True
    )
    exact = certificate(path, folder / "certificate.json", verify=verify)
    if exact != distance:
        raise ValueError(f"{name}: requested {distance}, certified {exact}")
    result = (name, distance, exact, max_degree)
    return result + sample(circuit, dem, name, distance, shots) if shots else result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distances", type=int, nargs="+", default=[3])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parents[2] / "target/spatial-wall-stress/ladder"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="replay the saved certificates against freshly compiled circuits",
    )
    parser.add_argument(
        "--fixtures",
        action="store_true",
        help="use the seven fixed networks instead of the two-cycle ladder sweep",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=0,
        help="sample this many shots per circuit at p=0.001 with ordinary and correlated matching",
    )
    args = parser.parse_args()
    if args.shots < 0:
        parser.error("--shots must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = itertools.product(
        layouts(args.fixtures),
        args.distances,
        [args.output],
        [args.verify],
        [args.shots],
    )
    with (
        ProcessPoolExecutor(args.jobs) as pool,
        (args.output / ("sampled-results.csv" if args.shots else "results.csv")).open(
            "w", newline=""
        ) as f,
    ):
        writer = csv.writer(f)
        writer.writerow(
            [
                "layout",
                "requested_distance",
                "exact_distance",
                "max_detectors_per_fault",
            ]
            + (
                ["shots", "seed", "ordinary_failures", "correlated_failures"]
                if args.shots
                else []
            )
        )
        for row in pool.map(run, jobs):
            writer.writerow(row)
            f.flush()


if __name__ == "__main__":
    main()
