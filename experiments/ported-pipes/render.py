"""Project Bloq's native mesh using the repository's glTF thumbnail renderer."""

import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from resvg_py import svg_to_bytes

import bloq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from render_block_thumbnails import thumbnail

fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
for ax, layout in zip(axes, ("regular", "hadamard"), strict=True):
    graph = bloq.BlockGraph.load(f"{layout}.blog")
    graph.export_gltf(f"{layout}.gltf")
    path = Path(f"{layout}.svg")
    thumbnail(graph, path, f"{layout.title()} spatial pipe")
    img = np.asarray(
        Image.open(io.BytesIO(svg_to_bytes(svg_string=path.read_text(), zoom=7.0)))
    )
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(f"{layout.title()} spatial pipe", fontsize=15)
fig.savefig("block-graphs.png", dpi=190)
