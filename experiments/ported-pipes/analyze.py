"""Verify experiment shards, aggregate counts and draw pointwise intervals."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from grid import DISTANCES, PPM
from matplotlib.lines import Line2D
from scipy.stats import beta


def interval(k, n, confidence=0.95):
    tail = (1 - confidence) / 2
    return (
        beta.ppf(tail, k, n - k + 1) if k else 0.0,
        beta.ppf(1 - tail, k + 1, n - k) if k < n else 1.0,
    )


def save(name, rows):
    with Path(name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


counts = {}
for manifest, folder in [
    ("manifest.json", "shards"),
    ("refinement.json", "shards2"),
    ("flags.json", "shards-flagged"),
    ("flags2.json", "shards2-flagged"),
    ("five.json", "shards-regular5"),
    ("five2.json", "shards2-regular5"),
    ("retime.json", "shards-retime"),
]:
    rows = json.loads(Path(manifest).read_text())
    assert len(list(Path(folder).glob("*.json"))) == len(rows)
    for idx, row in enumerate(rows):
        shard = json.loads(Path(folder, f"{idx}.json").read_text())
        hist = np.array(shard.pop("counts"))
        assert shard == row and hist.shape == (64, 4) and np.all(hist >= 0)
        assert np.all(hist.sum(axis=1) == row["shots"] // 64)
        assert (
            hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest() == row["sha256"]
        )
        layout = row["layout"]
        if layout == "hadamard" and "base_path" not in row:
            layout = "hadamard_frame_only"
        key = layout, row["d"], row["ppm"]
        counts[key] = hist.sum(axis=0)  # independent refinement supersedes pilot
ordinary_counts = {}
for cell in json.loads(Path("mwpm-shards.json").read_text()):
    layout, d, ppm = cell["layout"], cell["d"], cell["ppm"]
    for variant, digest in cell["circuit_hashes"].items():
        path = Path("circuits", f"{variant}-{d}-{ppm}.stim")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    shards = np.array(cell["shards"], dtype=np.int64)
    shots = max(
        sum(counts["hadamard", d, ppm]), 4194304 if d == 3 and ppm <= 200 else 0
    )
    assert shards.shape == ((shots + 2097151) // 2097152, 4) and np.all(shards >= 0)
    assert np.all(
        shards.sum(axis=1)
        == np.minimum(2097152, shots - 2097152 * np.arange(len(shards)))
    )
    assert (layout, d, ppm) not in ordinary_counts
    ordinary_counts[layout, d, ppm] = shards.sum(axis=0)

pairs = [("hadamard", "regular"), ("hadamard", "regular5"), ("regular5", "regular")]
titles = {
    "regular": "Regular · 4 slots",
    "regular5": "Regular · 5 slots",
    "hadamard": "Hadamard · 5 slots",
}
assert set(ordinary_counts) == {
    (layout, d, p) for layout in titles for d in DISTANCES for p in PPM
}


def tabulate(counts, prefix):
    rates, ratios, lookup = [], [], {}
    for (layout, d, p), hist in sorted(counts.items()):
        ok, x, z, both = map(int, hist)
        n = int(sum(hist))
        row = {
            "layout": layout,
            "d": d,
            "p": p / 1e6,
            "shots": n,
            "neither": ok,
            "only_x": x,
            "only_z": z,
            "both": both,
        }
        for metric, k in [("word", x + z + both), ("x", x + both), ("z", z + both)]:
            lo, hi = interval(k, n)
            row.update(
                {
                    metric + "_failures": k,
                    metric + "_rate": k / n,
                    metric + "_lo95": lo,
                    metric + "_hi95": hi,
                }
            )
            lookup[layout, d, p, metric] = k, n
        rates.append(row)
    for num, den in pairs:
        for d in DISTANCES:
            for p in PPM:
                for metric in ["word", "x", "z"]:
                    a, n = lookup[num, d, p, metric]
                    b, m = lookup[den, d, p, metric]
                    al, au = interval(a, n, 0.975)
                    bl, bu = interval(b, m, 0.975)
                    ratios.append(
                        {
                            "d": d,
                            "p": p / 1e6,
                            "observable": metric,
                            "numerator": num,
                            "denominator": den,
                            "numerator_errors": a,
                            "denominator_errors": b,
                            "numerator_shots": n,
                            "denominator_shots": m,
                            "ratio": (a / n) / (b / m) if b else "",
                            "lo95": al / bu,
                            "hi95": au / bl if bl else "inf",
                        }
                    )
    save(prefix + "rates.csv", rates)
    save(prefix + "ratios.csv", ratios)
    return rates, lookup


rates, lookup = tabulate(counts, "")
mwpm_rates, _ = tabulate(ordinary_counts, "mwpm-")
retiming = []
for d in (5, 7, 9):
    for policy in ("early", "late"):
        for metric in ("word", "x", "z"):
            a, n = lookup[policy, d, 3000, metric]
            b, m = lookup["original", d, 3000, metric]
            al, au = interval(a, n, 0.975)
            bl, bu = interval(b, m, 0.975)
            retiming.append(
                {
                    "d": d,
                    "p": 0.003,
                    "policy": policy,
                    "observable": metric,
                    "failures": a,
                    "original_failures": b,
                    "shots_per_arm": n,
                    "ratio": (a / n) / (b / m),
                    "lo95": al / bu,
                    "hi95": au / bl,
                }
            )
save("retiming.csv", retiming)

colors = ["#3365a3", "#ae521d", "#3c804f", "#884593", "#3b8295"]


def rates_panel(ax, layout, metric):
    for d, color in zip(DISTANCES, colors, strict=True):
        for data, style, marker, offset in [
            (mwpm_rates, "--", "s", -0.013),
            (rates, "-", "o", 0.013),
        ]:
            sel = [r for r in data if r["d"] == d and r["layout"] == layout]
            assert len(sel) == len(PPM)
            xx = np.array([r["p"] for r in sel])
            yy = np.array([r[metric + "_rate"] for r in sel])
            lo = np.array([r[metric + "_lo95"] for r in sel])
            hi = np.array([r[metric + "_hi95"] for r in sel])
            keep = yy > 0
            ax.plot(xx, np.where(keep, yy, np.nan), color=color, lw=1.4, ls=style)
            ax.errorbar(
                xx[keep],
                yy[keep],
                yerr=[yy[keep] - lo[keep], hi[keep] - yy[keep]],
                fmt=marker,
                mfc="white" if style == "--" else color,
                ms=3.6,
                color=color,
                capsize=1.5,
                elinewidth=0.75,
            )
            # Offset only the upper limits to distinguish coincident zero counts.
            ax.scatter(
                xx[~keep] * np.exp(0.025 * ((d - 7) / 2) + offset),
                hi[~keep],
                marker="v",
                s=24,
                facecolors="none",
                edgecolors=color,
            )
    ax.set(xscale="log", yscale="log")
    ax.grid(True, alpha=0.2)


handles = [
    Line2D([], [], color=c, lw=2.5, label=f"d = {d}") for d, c in zip(DISTANCES, colors)
]
limit = Line2D(
    [],
    [],
    marker="v",
    mfc="none",
    ls="",
    color="0.35",
    label="95% upper endpoint · zero failures",
)
# Use the same probability scale for comparing both observables across figures.
lowest = min(
    r[metric + "_lo95"]
    for r in [*rates, *mwpm_rates]
    if r["layout"] in titles
    for metric in ("x", "z")
    if r[metric + "_failures"]
)
for metric in ("x", "z"):
    basis = metric.upper()
    fig, axes = plt.subplots(
        1, 3, sharex=True, sharey=True, figsize=(12.8, 4.9), layout="constrained"
    )
    fig.suptitle(f"{basis}-basis logical observable", fontsize=16, fontweight="bold")
    for ax, (layout, title) in zip(axes, titles.items(), strict=True):
        other = ("Z" if basis == "X" else "X") if layout == "hadamard" else basis
        rates_panel(ax, layout, metric)
        ax.set_title(f"{title}  ({basis}{other})", fontsize=12)
        ax.set_ylim(lowest * 0.7, 1)
    axes[1].set_xlabel("Physical error probability, p")
    fig.supylabel(f"Probability of a left-{basis} parity error per circuit")
    fig.legend(
        handles=[
            *handles,
            Line2D(
                [],
                [],
                color="0.2",
                ls="--",
                marker="s",
                mfc="white",
                label="Ordinary MWPM",
            ),
            Line2D([], [], color="0.2", marker="o", label="BSD+MWPM"),
            limit,
        ],
        loc="outside lower center",
        ncols=8,
        frameon=False,
        fontsize=9,
    )
    fig.savefig(f"observable-{metric}.png", dpi=180)
    plt.close(fig)
