"""Capture both BLOG graphs with the native editor and label the paired figure."""

import argparse
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LABELS = ("Regular spatial pipe", "Hadamard spatial pipe")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--editor", type=Path, default=ROOT / "target/debug/bloq_editor"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs/assets/experiments/ported-pipes/block-graphs.png",
    )
    args = parser.parse_args()
    panels = []
    with tempfile.TemporaryDirectory() as directory:
        for layout in ("regular", "hadamard"):
            image_path = Path(directory) / f"{layout}.png"
            subprocess.run(
                [
                    args.editor,
                    "--render-blog",
                    HERE / f"{layout}.blog",
                    "--output",
                    image_path,
                ],
                check=True,
            )
            with Image.open(image_path) as capture:
                panel = capture.convert("RGB")
            if panel.getpixel((0, 0)) != (255, 255, 255):
                raise ValueError(f"Expected a white editor capture for {layout}")
            panels.append(panel)

    # Crop identical margins from both native captures to preserve their scale.
    if panels[0].size != panels[1].size:
        raise ValueError("Editor captures have different dimensions")
    white = Image.new("RGB", panels[0].size, "white")
    bounds = [ImageChops.difference(panel, white).getbbox() for panel in panels]
    if any(box is None for box in bounds):
        raise ValueError("Empty graph in editor capture")
    left, top, right, bottom = zip(*bounds, strict=True)
    crop = (min(left), min(top), max(right), max(bottom))
    width, height = crop[2] - crop[0], crop[3] - crop[1]
    margin, heading = 32, 68
    canvas = Image.new(
        "RGB", (2 * width + 4 * margin, height + heading + margin), "white"
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=29)
    for i, (panel, label) in enumerate(zip(panels, LABELS, strict=True)):
        x = margin + i * (width + 2 * margin)
        canvas.paste(panel.crop(crop), (x, heading))
        draw.text(
            (x + width / 2, heading / 2), label, font=font, fill="#222", anchor="mm"
        )
    canvas.save(args.output)


if __name__ == "__main__":
    main()
