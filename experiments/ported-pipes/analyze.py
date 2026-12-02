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
save("rates.csv", rates)
pairs = [("hadamard", "regular"), ("hadamard", "regular5"), ("regular5", "regular")]
titles = {
    "regular": "Regular · 4 slots",
    "regular5": "Regular · 5 slots",
    "hadamard": "Hadamard · 5 slots",
}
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
save("ratios.csv", ratios)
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
    for d, c in zip(DISTANCES, colors):
        sel = [r for r in rates if r["d"] == d and r["layout"] == layout]
        xx = np.array([r["p"] for r in sel])
        yy = np.array([r[metric + "_rate"] for r in sel])
        lo = np.array([r[metric + "_lo95"] for r in sel])
        hi = np.array([r[metric + "_hi95"] for r in sel])
        keep = yy > 0
        ax.plot(xx, np.where(keep, yy, np.nan), color=c, lw=1.4)
        ax.errorbar(
            xx[keep],
            yy[keep],
            yerr=[yy[keep] - lo[keep], hi[keep] - yy[keep]],
            fmt="o",
            ms=4,
            color=c,
            capsize=2,
        )
        ax.scatter(
            xx[~keep] * 1.026 ** ((d - 7) / 2),
            hi[~keep],
            marker="v",
            s=33,
            facecolors="none",
            edgecolors=c,
        )
    ax.set(xscale="log", yscale="log")
    ax.grid(True, alpha=0.2)


handles = [
    Line2D([], [], marker="o", color=c, label=f"d = {d}")
    for d, c in zip(DISTANCES, colors)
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
for name, metrics in [("logical-error", ["word"]), ("observables", ["x", "z"])]:
    fig, axes = plt.subplots(
        len(metrics),
        3,
        squeeze=False,
        sharex=True,
        sharey=True,
        figsize=(13, 4.8 * len(metrics)),
        layout="constrained",
    )
    for pair, metric in zip(axes, metrics):
        for ax, layout in zip(pair, ("regular", "regular5", "hadamard")):
            rates_panel(ax, layout, metric)
            label = {
                "word": "Either parity",
                "x": "Left X parity",
                "z": "Left Z parity",
            }[metric]
            ax.set_title(f"{titles[layout]}\n{label}")
    fig.legend(
        handles=[*handles, limit], loc="outside upper center", ncols=3, frameon=False
    )
    fig.supxlabel("Physical error probability, p")
    fig.supylabel("Logical failure probability per circuit")
    fig.savefig(name + ".png", dpi=180)
    plt.close(fig)
fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), sharey=True, layout="constrained")
for ax, (num, den) in zip(axes, pairs):
    for d, c in zip(DISTANCES, colors):
        sel = [
            r
            for r in ratios
            if r["d"] == d
            and r["observable"] == "word"
            and (r["numerator"], r["denominator"]) == (num, den)
        ]
        x = np.array([r["p"] for r in sel])
        y = np.array(
            [
                r["ratio"]
                if min(r["numerator_errors"], r["denominator_errors"]) >= 10
                else np.nan
                for r in sel
            ]
        )
        lo = np.array([r["lo95"] for r in sel])
        hi = np.array([float(r["hi95"]) for r in sel])
        mask = np.isfinite(y)
        ax.plot(x, y, color=c, lw=1.4)
        ax.errorbar(
            x[mask],
            y[mask],
            yerr=[y[mask] - lo[mask], hi[mask] - y[mask]],
            fmt="o",
            ms=4,
            capsize=2,
            color=c,
        )
    ax.axhline(1, color=".3", ls="--", lw=1)
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Physical error probability, p",
        title=f"{titles[num]} / {titles[den]}",
    )

    ax.grid(True, alpha=0.2)
fig.supylabel("Ratio of word-error probabilities")
fig.supxlabel(
    "Points shown with at least 10 failures per arm · conservative pointwise 95% intervals",
    fontsize=10,
)
fig.legend(handles=handles, ncols=5, frameon=False, loc="outside upper center")
fig.savefig("ratio.png", dpi=180)
