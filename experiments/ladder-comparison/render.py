"""Capture the two input-sensitive correlation surfaces with the native editor."""

import argparse
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--editor", type=Path, default=ROOT / "target/debug/bloq_editor"
    )
    args = parser.parse_args()
    out = HERE / "captures"
    out.mkdir(exist_ok=True)
    for layout, graph, indices in [
        (
            "mixed",
            ROOT / "bloq_test/assets/spatial_wall_stress/mixed-ladder.blog",
            (3, 2),
        ),
        ("regular", HERE / "regular-ladder.blog", (2, 3)),
    ]:
        for basis, index in zip("xz", indices, strict=True):
            subprocess.run(
                [
                    args.editor,
                    "--render-blog",
                    graph,
                    "--output",
                    out / f"{layout}-{basis}.png",
                    "--azimuth",
                    "-32",
                    "--elevation",
                    "34",
                    "--stabilizer",
                    str(index),
                    "--pop-face",
                    "-x",
                    "--pop-face",
                    "-y",
                    "--pop-face",
                    "+z",
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
