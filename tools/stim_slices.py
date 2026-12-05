"""Compose labeled vector detector slices for the construction guides."""

import math
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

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


def readout_events(circuit: stim.Circuit) -> dict:
    """Index a flattened circuit's measurements and record-controlled Paulis in instruction order."""
    events = defaultdict(list)
    tick = 0
    for op in circuit:
        if op.name == "TICK":
            tick += 1
        elif op.name in {"M", "MX", "MY"}:
            events[tick].extend((q.value, op.name, None) for q in op.targets_copy())
        elif op.name in {"CX", "CY", "CZ"}:
            targets = op.targets_copy()
            for a, b in zip(targets[::2], targets[1::2], strict=True):
                if a.is_measurement_record_target:
                    events[tick].append((b.value, op.name[1] + "rec", a.value))
                elif b.is_measurement_record_target and op.name == "CZ":
                    events[tick].append((a.value, "Zrec", b.value))
    return events


def pin_readout_labels(panel: ET.Element, ticks: range, events: dict) -> None:
    """Place readouts on the native qubit dots. Give each feedback control its own label."""
    operations = [(tick, q, label, record) for tick in ticks for q, label, record in events.get(tick, ())]
    if not operations:
        return
    # Stim 1.16 reuses a dot's tick suffix across rows of a multirow diagram.
    # The panels themselves are chronological in reading order.
    dots = defaultdict(list)
    for dot in panel.find(f"{{{SVG}}}g[@id='qubit_dots']"):
        q = int(dot.attrib["id"].split(":")[1])
        dots[q].append((float(dot.attrib["cx"]), float(dot.attrib["cy"])))
    for positions in dots.values():
        positions.sort(key=lambda xy: (xy[1], xy[0]))

    labels = {"M", "MX", "MY", "Xrec", "Yrec", "Zrec"}
    children = list(panel)
    glyphs = [(children[i-1], node) for i, node in enumerate(children)
              if node.tag == f"{{{SVG}}}text" and "".join(node.itertext()) in labels]
    measured = {(t, q) for t, q, _, record in operations if record is None}
    counts = Counter((t, q) for t, q, _, record in operations if record is not None)
    used = Counter()
    for (rect, text), (tick, q, label, record) in zip(glyphs, operations, strict=True):
        if rect.tag != f"{{{SVG}}}rect" or "".join(text.itertext()) != label:
            raise ValueError("Unexpected Stim readout glyph")
        site = tick, q
        x, y = dots[q][tick - ticks.start]
        width, height = float(rect.attrib["width"]), float(rect.attrib["height"])
        if record is not None:
            width, height = 26, 16
            x += (used[site] - (counts[site] - 1) / 2) * width
            used[site] += 1
            if site in measured:
                y -= 24  # The feedback strip touches the top of the centered measurement box.
        rect.attrib.update(x=f"{x - width / 2:.3f}", y=f"{y - height / 2:.3f}",
                           width=f"{width:g}", height=f"{height:g}")
        text.attrib.update(x=str(x), y=str(y))
        rect.set("data-qubit", str(q))
        rect.set("data-tick", str(tick))
        rect.set("data-op", label)
        if record is not None:
            rect.set("data-rec", str(record))


def compose(
    circuit: stim.Circuit, stages: list[dict], title: str, *, column_labels: tuple[str, ...] = (),
    pin_wall_readouts: bool = False,
) -> str:
    """Stack native Stim diagrams, each with a visible stage/repetition label."""
    panels = []
    reflected = y_up(circuit)
    events = readout_events(reflected) if pin_wall_readouts else {}
    columns = len(column_labels) or 3
    for i, item in enumerate(stages):
        assert item["tick_stop"] <= circuit.num_ticks + 1
        ticks = range(item["tick_start"], item["tick_stop"])
        raw = str(reflected.diagram("detslice-with-ops-svg", tick=ticks, rows=math.ceil(len(ticks) / columns)))
        raw = re.sub(r'<text[^>]*>Tick \d+</text>', "", raw)
        # Native Stim uses repeated ids (qubit_dots, tick_borders, clip paths).
        # Prefix them so combining panels cannot change another panel's references.
        root = ET.fromstring(raw)
        if events:
            pin_readout_labels(root, ticks, events)
        ids = {element.attrib["id"] for element in root.iter() if "id" in element.attrib}
        for element in root.iter():
            for key, value in list(element.attrib.items()):
                if key == "id":
                    element.set(key, f"p{i}-{value}")
                else:
                    value = re.sub(r"url\(#([^)]+)\)",
                                   lambda m, i=i, ids=ids: f"url(#p{i}-{m[1]})" if m[1] in ids else m[0], value)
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
