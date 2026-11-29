"""Compose labeled vector detector slices for the construction guides."""

import math
import re
import xml.etree.ElementTree as ET

import stim


SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)


def stage(label: str, start: int, stop: int, repetitions: int = 1, meaning: str = "") -> dict:
    assert start < stop and repetitions >= 1
    return dict(label=label, tick_start=start, tick_stop=stop,
                repetitions=repetitions, repeat_meaning=meaning)


def y_up(circuit: stim.Circuit) -> stim.Circuit:
    """Reflect coordinate annotations only; preserve the entire compiled circuit."""
    out = stim.Circuit()
    for op in circuit.flattened():
        args = op.gate_args_copy()
        if op.name in {"QUBIT_COORDS", "DETECTOR"} and len(args) >= 2:
            args[1] = -args[1]
        out.append(op.name, op.targets_copy(), args, tag=op.tag)
    return out


def compose(
    circuit: stim.Circuit, stages: list[dict], title: str, *, column_labels: tuple[str, ...] = ()
) -> str:
    """Stack native Stim diagrams, each with a visible stage/repetition label."""
    panels = []
    reflected = y_up(circuit)
    columns = len(column_labels) or 3
    for i, item in enumerate(stages):
        assert item["tick_stop"] <= circuit.num_ticks + 1
        ticks = range(item["tick_start"], item["tick_stop"])
        raw = str(reflected.diagram("detslice-with-ops-svg", tick=ticks, rows=math.ceil(len(ticks) / columns)))
        raw = re.sub(r'<text[^>]*>Tick \d+</text>', "", raw)
        # Native Stim uses repeated ids (qubit_dots, tick_borders, clip paths).
        # Prefix them so combining panels cannot change another panel's references.
        root = ET.fromstring(raw)
        ids = {element.attrib["id"] for element in root.iter() if "id" in element.attrib}
        for element in root.iter():
            for key, value in list(element.attrib.items()):
                if key == "id":
                    element.set(key, f"p{i}-{value}")
                else:
                    value = re.sub(r"url\(#([^)]+)\)",
                                   lambda m: f"url(#p{i}-{m[1]})" if m[1] in ids else m[0], value)
                    if value.startswith("#") and value[1:] in ids:
                        value = f"#p{i}-{value[1:]}"
                    element.set(key, value)
        box = list(map(float, root.attrib["viewBox"].split()))
        panels.append((item, root, box))
    width = 1200
    heights = [box[3] * (width-32)/box[2] + 48 for _, _, box in panels]
    header_height = 40 if column_labels else 0
    height = header_height + 44 + sum(heights)
    root = ET.Element(f"{{{SVG}}}svg", {"viewBox": f"0 0 {width} {height:.2f}",
                                      "width": str(width), "height": f"{height:.2f}", "role": "img"})
    ET.SubElement(root, f"{{{SVG}}}title").text = title
    ET.SubElement(root, f"{{{SVG}}}rect", {"width": str(width), "height": f"{height:.2f}", "fill": "white"})
    for i, label in enumerate(column_labels):
        x = 16 + (i + 0.5) * (width - 32) / len(column_labels)
        ET.SubElement(root, f"{{{SVG}}}text", {
            "x": f"{x:.2f}", "y": "28", "text-anchor": "middle",
            "font-family": "sans-serif", "font-size": "18", "fill": "#111",
        }).text = label
    top = 16 + header_height
    for (item, panel, box), panel_height in zip(panels, heights):
        label = f"{item['label']} — moments {item['tick_start']}–{item['tick_stop'] - 1}"
        if item["repetitions"] > 1:
            label += f" — repeats {item['repetitions']} times"
        ET.SubElement(root, f"{{{SVG}}}text", {"x": "16", "y": str(top+22), "font-family": "sans-serif", "font-size": "22", "fill": "#111"}).text = label
        inner_height = panel_height - 48
        panel.attrib.update(x="16", y=str(top+36), width=str(width-32), height=f"{inner_height:.2f}")
        panel.insert(0, ET.Element(f"{{{SVG}}}rect", {"x": str(box[0]), "y": str(box[1]), "width": str(box[2]), "height": str(box[3]), "fill": "white"}))
        root.append(panel)
        top += panel_height
    return ET.tostring(root, encoding="unicode") + "\n"
