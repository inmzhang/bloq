"""Expose deterministic Z readouts of the uncomputed seam ancillas to BSD."""

import stim


def with_seam_flags(circuit, d):
    coords = circuit.get_final_qubit_coordinates()
    measured = 0
    flags = []
    for op in circuit.flattened():
        if op.name == "M":
            for i, target in enumerate(op.targets_copy()):
                # Odd data x coordinates stop at 2d-1 on the left and
                # resume at 2d+3 on the right. These three columns are the seam.
                if 2 * d <= coords[target.value][0] <= 2 * d + 2:
                    flags.append(measured + i)
        measured += op.num_measurements
    assert measured == circuit.num_measurements and flags
    augmented = circuit.copy()
    for m in flags:
        augmented.append("DETECTOR", [stim.target_rec(m - measured)])
    assert augmented.num_detectors == circuit.num_detectors + len(flags)
    return augmented
