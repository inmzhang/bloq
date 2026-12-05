"""Draw the native correlation surfaces above their per-observable Monte Carlo curves."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs/assets/experiments/ladder-comparison"
COLORS = {3: "#3365a3", 5: "#ae521d", 7: "#3c804f", 9: "#884593", 11: "#3b8295"}
LABELS = {
    "X": {"regular": (2, "XIXI"), "mixed": (3, "XIZI")},
    "Z": {"regular": (3, "ZZZZ"), "mixed": (2, "ZXXZ")},
}
# Centers of the four ports in the fixed 1600 x 1200 native camera used by render.py.
PORTS = [
    ((570, 867), (492, 933)),
    ((1000, 368), (1088, 307)),
    ((790, 634), (1088, 719)),
    ((807, 350), (690, 277)),
]


def surface(ax, layout, basis):
    index, label = LABELS[basis][layout]
    capture = plt.imread(HERE / "captures" / f"{layout}-{basis.lower()}.png")
    assert capture.shape[:2] == (1200, 1600)
    ax.imshow(capture)
    for i, ((center, text), pauli) in enumerate(zip(PORTS, label, strict=True)):
        ax.annotate(
            f"$p_{i}$ · {pauli}",
            xy=center,
            xytext=text,
            ha="center",
            va="center",
            fontsize=9,
            color="#273447",
            arrowprops={
                "arrowstyle": "-",
                "lw": 0.8,
                "color": "#535e6b",
                "shrinkA": 2,
                "shrinkB": 2,
            },
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
    ax.set(xlim=(428, 1160), ylim=(975, 230))
    ax.axis("off")
    title = "All-regular ladder" if layout == "regular" else "Mixed ladder"
    ax.set_title(f"{title} · L{index}  {label}", fontsize=12)


def plot_basis(basis, rates, lower):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10.5, 8.3),
        height_ratios=(0.84, 1),
        layout="constrained",
        sharey="row",
    )
    for i, layout in enumerate(("regular", "mixed")):
        surface(axes[0, i], layout, basis)
        ax = axes[1, i]
        for d, color in COLORS.items():
            for method, style, marker in [("ordinary", "--", "s"), ("bsd", "-", "o")]:
                grid = sorted(
                    (
                        r
                        for r in rates
                        if (r["layout"], r["basis"], int(r["d"]), r["decoder"])
                        == (layout, basis, d, method)
                    ),
                    key=lambda r: float(r["p"]),
                )
                assert len(grid) == 11
                x, y, lo, hi = np.array(
                    [[float(r[k]) for r in grid] for k in ("p", "rate", "lo95", "hi95")]
                )
                positive = y > 0
                ax.plot(x, np.where(positive, y, np.nan), ls=style, color=color, lw=1.3)
                ax.errorbar(
                    x[positive],
                    y[positive],
                    yerr=[y[positive] - lo[positive], hi[positive] - y[positive]],
                    fmt=marker,
                    ms=3.5,
                    mfc="white" if method == "ordinary" else color,
                    color=color,
                    elinewidth=0.7,
                    capsize=1.5,
                )
                shift = 0.017 * ((d - 7) / 2) + (0.009 if method == "bsd" else -0.009)
                ax.scatter(
                    x[~positive] * np.exp(shift),
                    hi[~positive],
                    marker="v",
                    s=24,
                    facecolors="none",
                    edgecolors=color,
                )
        ax.set(
            xscale="log",
            yscale="log",
            ylim=(lower, 1),
            xlabel="Physical error probability",
        )
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1, 0].set_ylabel(f"Input-{basis} observable error probability")
    handles = [
        Line2D([], [], color=c, lw=2, label=f"d = {d}") for d, c in COLORS.items()
    ]
    handles += [
        Line2D(
            [], [], color=".2", ls="--", marker="s", mfc="white", label="Ordinary MWPM"
        ),
        Line2D([], [], color=".2", marker="o", label="Adapted BSD+MWPM"),
        Line2D(
            [],
            [],
            color=".35",
            marker="v",
            ls="",
            mfc="none",
            label="Zero errors · 95% upper limit",
        ),
    ]
    fig.legend(
        handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=9
    )
    fig.suptitle(
        f"Input-{basis} correlation · five-slot ladders", fontsize=16, fontweight="bold"
    )
    fig.savefig(ASSETS / f"input-{basis.lower()}.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    with (ASSETS / "rates.csv").open() as f:
        rates = list(csv.DictReader(f))
    lower = min(float(r["lo95"]) for r in rates if int(r["errors"])) * 0.7
    for b in "XZ":
        plot_basis(b, rates, lower)
