"""Fixed budgets per arm, independent of observed failures."""

DISTANCES = (3, 5, 7, 9, 11)
PPM = (100, 200, 500, 1000, 2000, 3000, 5000, 7000, 10000)


def budget(d, p):
    if p <= 1000:
        return 1048576 if d <= 7 or p == 1000 else 262144
    if p <= 3000:
        return 262144
    return 65536


CELLS = [
    (layout, d, p, budget(d, p))
    for d in reversed(DISTANCES)
    for p in (1000, 2000, 3000, 100, 200, 500, 5000, 7000, 10000)
    for layout in ("regular", "hadamard")
]
