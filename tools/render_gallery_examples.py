"""Regenerate Examples pages and thumbnails from the compiler's gallery.

Run with: uv run --project bloq_py --no-sync python tools/render_gallery_examples.py
Build the native editor first with cargo build -p bloq_editor --locked.
Its off-screen gallery renderer supplies the PNG images (--editor overrides its
path; --skip-thumbnails refreshes Markdown using existing PNGs).
BLOG and viewer geometry are read from the native gallery during the site build.
"""

import argparse
import html
from pathlib import Path
import re
import subprocess

import bloq

EXAMPLES = {
    "cnot": ("CNOT", "Open-port logical CNOT implemented via an ancilla patch, spatial ZZ and XX lattice-surgery merges, and terminal ancilla Z readout."),
    "cz_spatial_h": ("CZ with a spatial Hadamard", "Open-port logical CZ coupling control and target wires across a basis-exchanging spatial Hadamard domain wall."),
    "cz_temporal_h": ("CZ with a temporal Hadamard", "Open-port logical CZ realized by sandwiching a standard CNOT geometry between temporal Hadamard transitions on the target wire."),
    "s_gate": ("S gate", "Open-port logical S gate coupling a continuing data patch to an X-initialized ancilla terminated in a temporal Y-basis measurement."),
    "t_gate": ("T gate", "Adaptive logical T gate consuming a cultivated T block via a spatial ZZ merge (`mzz`) that selects an X- or Y-basis ancilla readout."),
    "t_gate_structural_branch": ("T gate with a structural branch", "Logical T gate variant in which the decoded ZZ merge parity resolves a structural `branch` selecting an explicit Y-cap and Z-feedback S correction."),
    "t_with_prepared_y": ("T gate with a prepared Y state", "Logical T gate teleportation supplying a pre-initialized Y ancilla for the conditional Clifford S correction."),
    "t_comparison": ("T-state comparison", "Consistency check comparing two cultivated T blocks via a joint parity merge, selective X/Y readout, and `discard` postselection on disagreement."),
    "phase_gradient": ("Phase-gradient sequence", "Hierarchical single-qubit sequence of 22 signed π/4 X/Z rotations assembled from four reusable T-injection definitions and a closing Hadamard seam."),
    "and_4t": ("Four-T AND", "Temporary logical AND gadget (`z = x ∧ y`) consuming four cultivated T states while preserving both control inputs via `Multiplex` Z-ports."),
    "ccz_injected_and": ("CCZ-injected AND", "Temporary logical AND slice coupling two `Multiplex` control wires to three caller-supplied `ccz` resource ports with selective caps and conditional feedback."),
    "ccz_injected_maj": ("CCZ-injected MAJ", "Ripple-carry majority (`MAJ`) module consuming one external `ccz` triple and exporting the carry and intermediate wires required by `UMA`."),
    "uma": ("UMA", "Unmajority-and-add (`UMA`) module uncomputing temporary carry state from `MAJ` and extracting the modular sum bit via adaptive measurements."),
    "three_bit_adder": ("Three-bit controlled adder", "Hierarchical three-bit controlled ripple-carry adder (`|q⟩|i⟩|t⟩ ↦ |q⟩|i⟩|t + q·i mod 8⟩`) consuming five external CCZ triples with structural CZ cleanup."),
    "ten_bit_adder": ("Ten-bit controlled adder", "Ten-bit hierarchical controlled ripple-carry adder scaling the `InjectedAnd`/`MAJ`/`UMA` module library across nineteen external CCZ triples."),
    "toffoli_from_and_delayed_cz": ("Toffoli from AND", "Logical Toffoli gate (`z ⊕ (x ∧ y)`) combining a four-T temporary AND with adaptive delayed-CZ uncomputation via two selective `XZ` caps."),
    "ccz_4x3x7_tels": ("CCZ factory with TELS", "8T-to-1CCZ distillation factory in a 4×3 footprint using temporally encoded lattice surgery (TELS, ⌈2d/3⌉-round cubes) and a five-readout Z-parity `discard` check."),
    "ccz_4x3x6": ("CCZ factory without TELS", "Baseline 8T-to-1CCZ distillation factory in a 4×3×6 layout with full d-round surgery merges and terminal X-parity `discard` postselection."),
    "ccz_2x3x16": ("Serial CCZ factory", "Compact 2×3×16 serial CCZ distillation factory accepting eight external T inputs along one boundary and coupling conditional checks to a shared comparator. ([Latte reference](https://github.com/Strilanc/magic-state-cultivation/blob/871e68ff6df2f75190b1bfd6351459d1b5a037e3/testdata/surgery_scripts/ccz_1p2x3_17.lat))"),
    "ccz_4x2x12": ("CCZ factory with a selective parity check", "Compact 4×2×12 CCZ distillation factory with eight lateral T inputs, structural Y-preparation S-correction branches, and a selective YZ comparator cap. ([Latte reference](https://github.com/Strilanc/magic-state-cultivation/blob/871e68ff6df2f75190b1bfd6351459d1b5a037e3/testdata/surgery_scripts/ccz_1p4x2_12.lat))"),
    "perfect_3x3x13": ("Ten-to-two factory, 3×3", "10T-to-2T† distillation factory in a 3×3×13 footprint (following Latte's T† output convention). ([Latte reference](https://github.com/Strilanc/magic-state-cultivation/blob/871e68ff6df2f75190b1bfd6351459d1b5a037e3/testdata/surgery_scripts/perfect_3x3_13.lat))"),
    "perfect_2x3x28": ("Ten-to-two factory, 2×3", "10T-to-2T† distillation factory in a narrow 2×3×28 footprint using six selective `YX` caps, two feeding `discard` postselection checks. ([Latte reference](https://github.com/Strilanc/magic-state-cultivation/blob/871e68ff6df2f75190b1bfd6351459d1b5a037e3/testdata/surgery_scripts/perfect_2x3_28.lat))"),
    "ccz_gate_teleport": ("CCZ gate teleportation", "Three-qubit CCZ gate teleportation coupling three `Multiplex` data wires to an external `ccz` triple with three structural CZ branches and quadratic Z feedback."),
    "bell_state": ("Bell state", "Two-qubit Bell-pair preparation via spatial lattice surgery exported through two open output `Port`s."),
    "ghz": ("GHZ state", "Four-qubit GHZ preparation around a central `XXZ` hub with four spatial arms and open temporal output `Port`s."),
    "ghz_slide_then_glide": ("GHZ with slides and glides", "Cardinal slides and diagonal glides (`walk` blocks) translate all four patches. The output is a GHZ state with a Hadamard applied to each qubit."),
    "ghz_patch_rotations": ("GHZ with patch rotations", "Explicit 90° `rotate` blocks reorient patch boundaries. The output is a four-qubit GHZ state with a Hadamard applied to each qubit."),
    "1d-yoked": ("1D yoked layout", "Six-wire 1D yoked surface-code memory/routing layout combining variable-height cubes and patch rotations behind open temporal `Port`s."),
    "thth": ("T–H–T–H sequence", "Single-qubit H·T·H·T sequence interleaving two cultivated T-gate teleportations and two Hadamards, exhibiting cross-gate causal readout coupling."),
    "three_cnots": ("Compressed three CNOTs", "Compact three-wire (`a, b, c`) network of three CNOT interactions exposing a mixed spatial and temporal `Port` boundary."),
    "steane_encoding": ("Steane encoding", "Seven-qubit Steane `[[7, 1, 3]]` logical encoding network realized via compressed spatial merge-and-split surgery."),
    "x_memory": ("X-basis memory", "Closed single-patch X-basis memory experiment initializing, maintaining, and transversally reading out logical `|+⟩`."),
    "y_memory": ("Y-basis memory", "Closed single-patch Y-basis memory experiment bracketing a memory cube with twist-based temporal Y initialization and readout."),
    "move_rotation": ("Rotation through movement", "Boundary-basis rotation achieved solely by cornering a patch through orthogonal spatial cubes without an explicit `rotate` primitive."),
    "stability": ("Stability experiment", "Closed zero-logical-qubit spatial-cube stability experiment testing macroscopic stabilizer parity conservation across time."),
}

CATEGORIES = {
    "clifford": "Clifford", "non_clifford": "Non-Clifford",
    "factory": "Factory", "external_resource": "External resource",
    "adaptive": "Adaptive", "arithmetic": "Arithmetic", "addition": "Addition",
}


def has_spatial_hadamard(graph):
    # Canonical flat BLOG resolves child rotations and seams, retains both
    # branch arms, and always writes pipe destinations as signed directions.
    # Inspect it without enumerating runtime outcomes or deriving readouts.
    return re.search(r"-H>\s+[+-][XY]\b", graph.flatten().to_text()) is not None


SPATIAL_HADAMARD_NOTE = """The flagged spatial Hadamard schedule uses five entangling slots per round.
See [the tested distance and noise model](../circuit-constructions.md#distance-boundary).

"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--editor", type=Path)
    parser.add_argument("--skip-thumbnails", action="store_true",
                        help="Regenerate Markdown pages using existing PNG thumbnails")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    pages = root / "docs" / "gallery"
    images = root / "docs" / "_static" / "gallery"
    pages.mkdir(exist_ok=True)
    images.mkdir(exist_ok=True)
    if not args.skip_thumbnails:
        editor = args.editor or root / "target" / "debug" / "bloq_editor"
        subprocess.run([str(editor), "--export-gallery-thumbnails", str(images)], check=True)
    entries = list(bloq.GalleryItem)
    assert set(EXAMPLES) == {item.id for item in entries}, "Every gallery entry needs an explanation"
    assert set(CATEGORIES) == {category for item in entries for category in item.categories}
    cards, tree = [], []
    for item in entries:
        title, explanation = EXAMPLES[item.id]
        assert (images / f"{item.id}.png").is_file(), item.id
        cards.append(
            f'<a class="bloq-gallery-card" href="{item.id}.html" aria-label="{html.escape(title)}" data-categories="{" ".join(item.categories)}">'
            f'<img src="../_static/gallery/{item.id}.png" alt="{html.escape(title)} block graph" '
            f'width="128" height="104" loading="lazy">'
            f'<span>{html.escape(title)}</span></a>'
        )
        tree.append(item.id)
        note = SPATIAL_HADAMARD_NOTE if has_spatial_hadamard(item.load()) else ""
        (pages / f"{item.id}.md").write_text(
            f"# {title}\n\n{explanation}\n\n"
            + note
            + f"## Block graph\n\n```{{bloq-view}} {item.id}\n```\n\n"
            "## BLOG source\n\n"
            f"```{{gallery-blog}} {item.id}\n```\n\n"
            "See [BLOG Format](../graphs/blog.md) for syntax details or return to\n"
            "[all examples](index.md).\n"
        )
        print(item.id)
    (pages / "index.md").write_text(
        "---\nhide-toc: true\n---\n\n# Examples\n\n"
        f"Catalog of {len(entries)} built-in surface-code block graphs spanning Clifford primitives, magic-state cultivation and distillation factories, and modular arithmetic.\n\n"
        "```{raw} html\n<div class=\"bloq-gallery-filters\" role=\"group\" aria-label=\"Gallery category\" hidden>\n"
        '<button type="button" data-category="all" aria-pressed="true">All</button>\n'
        + "\n".join(f'<button type="button" data-category="{key}" aria-pressed="false">{label}</button>'
                    for key, label in CATEGORIES.items())
        + '\n</div>\n<p class="bloq-gallery-count" aria-live="polite"></p>\n<div class="bloq-gallery-grid">\n'
        + "\n".join(cards) + "\n</div>\n```\n\n"
        "```{toctree}\n:hidden:\n:maxdepth: 1\n\n"
        + "\n".join(tree) + "\n```\n"
    )
    print(f"Rendered {len(entries)} examples and thumbnails")


if __name__ == "__main__":
    main()
