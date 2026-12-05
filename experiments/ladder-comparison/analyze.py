"""Pool paired bit-error counts and compare the two five-slot ladder geometries."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs/assets/experiments/ladder-comparison"
BITS = {"regular": {"X": 2, "Z": 3}, "mixed": {"X": 3, "Z": 2}}


def interval(e, n, alpha):
    return (
        beta.ppf(alpha / 2, e, n - e + 1) if e else 0,
        beta.ppf(1 - alpha / 2, e + 1, n - e) if e < n else 1,
    )


def save(name, rows):
    with (ASSETS / name).open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def aggregate():
    base = HERE / "samples"
    joint = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    for layout, folder in [
        ("mixed", "results"),
        ("mixed", "counts"),
        ("regular", "counts"),
    ]:
        for path in sorted((base / layout / folder).glob("*.json")):
            row = json.loads(path.read_text())
            masks = np.fromiter(map(int, row["counts"]), dtype=int)
            counts = np.fromiter(row["counts"].values(), dtype=np.int64)
            assert (
                np.all(counts >= 0)
                and counts.sum() == row["n"]
                and np.all((masks >= 0) & (masks < 4096))
            )
            for basis, bit in BITS[layout].items():
                ordinary = (masks // 64 >> bit) & 1
                bsd = (masks % 64 >> bit) & 1
                hist = np.bincount(
                    2 * ordinary + bsd, weights=counts, minlength=4
                ).astype(np.int64)
                joint[layout, row["d"], row["ppm"], basis] += hist
    # The first three mixed p=0.001 runs retained paired marginals directly.
    for path in sorted((base / "mixed/shards").glob("ladder-*.json")):
        row = json.loads(path.read_text())
        for basis, bit in BITS["mixed"].items():
            counts = np.array(row["counts"][bit + 1], dtype=np.int64)
            assert counts.shape == (4,) and np.all(counts >= 0) and counts.sum() == 4096
            joint["mixed", row["d"], 1000, basis] += counts
    return joint


def fit_distance(errors, shots, p):
    # Inverse sampling variance of log(errors/shots), in the weighted sum of squares.
    weights = errors / (1 - errors / shots)
    x = np.log(p)
    center = (weights * x).sum(axis=-1) / weights.sum(axis=-1)
    dx = x - center[..., None]
    y = np.log(np.maximum(errors, 1) / shots)
    return 2 * (weights * dx * y).sum(axis=-1) / (weights * dx**2).sum(axis=-1) - 1


def fit_nine(joint):
    ppms = (500, 700, 1000)  # Same window as the earlier mixed-ladder confirmation.
    p = np.asarray(ppms) / 1e6
    rng = np.random.default_rng(17513)
    rows = []
    for layout in BITS:
        for basis in ("X", "Z"):
            hist = np.array([joint[layout, 9, ppm, basis] for ppm in ppms])
            n = hist.sum(axis=1)
            draws = np.stack(
                [
                    rng.multinomial(k, h / k, size=10000)
                    for k, h in zip(n, hist, strict=True)
                ],
                axis=1,
            )
            for decoder, k in [("ordinary", 2), ("bsd", 1)]:
                errors = hist[:, k] + hist[:, 3]
                assert np.all(errors > 0)
                simulated = draws[:, :, k] + draws[:, :, 3]
                ok = (simulated > 0).sum(axis=1) >= 2
                bounds = np.quantile(fit_distance(simulated[ok], n, p), [0.025, 0.975])
                rows.append(
                    {
                        "layout": layout,
                        "basis": basis,
                        "decoder": decoder,
                        "d": 9,
                        "ppm": " ".join(map(str, ppms)),
                        "errors": " ".join(map(str, errors)),
                        "shots": " ".join(map(str, n)),
                        "deff": fit_distance(errors, n, p),
                        "lo95": bounds[0],
                        "hi95": bounds[1],
                    }
                )
    save("distance-9-fits.csv", rows)


def main():
    joint = aggregate()
    budgets = json.loads((HERE / "samples/regular/budgets.json").read_text())
    rates, ratios = [], []
    assert len(joint) == len(budgets) * 4
    for d, ppm, n in budgets:
        for basis in ("X", "Z"):
            cells = {}
            for layout in BITS:
                hist = joint[layout, d, ppm, basis]
                assert hist.sum() == n
                for decoder, e in [
                    ("ordinary", hist[2] + hist[3]),
                    ("bsd", hist[1] + hist[3]),
                ]:
                    lo, hi = interval(e, n, 0.05)
                    rates.append(
                        {
                            "layout": layout,
                            "basis": basis,
                            "L": BITS[layout][basis],
                            "d": d,
                            "p": ppm / 1e6,
                            "decoder": decoder,
                            "shots": n,
                            "errors": e,
                            "both_wrong": hist[3],
                            "rate": e / n,
                            "lo95": lo,
                            "hi95": hi,
                        }
                    )
                    cells[layout, decoder] = e
            for decoder in ("ordinary", "bsd"):
                m, r = cells["mixed", decoder], cells["regular", decoder]
                ml, mu = interval(m, n, 0.025)
                rl, ru = interval(r, n, 0.025)
                ratios.append(
                    {
                        "basis": basis,
                        "d": d,
                        "p": ppm / 1e6,
                        "decoder": decoder,
                        "shots_per_layout": n,
                        "mixed_errors": m,
                        "regular_errors": r,
                        "ratio": m / r if r else "",
                        "lo95": ml / ru,
                        "hi95": mu / rl if rl else "inf",
                    }
                )
    fit_nine(joint)
    save("rates.csv", rates)
    save("ratios.csv", ratios)


if __name__ == "__main__":
    main()
