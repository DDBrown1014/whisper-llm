"""Reference calculations on a single vector. The actual comparison used FP32 on GPU."""
from math import floor, fsum, isfinite

SCALES = (1.0, 0.875, 0.75, 0.625, 0.5)


def _code(value):
    return max(-7, min(7, floor(value)))


def choose(values):
    """Use normalized v after rotation, and keep the larger step on exact ties."""
    values = tuple(values)
    if not values or not all(map(isfinite, values)):
        raise ValueError("Expected a finite, non-empty vector")
    target = [max(-7, min(7, x - .5)) for x in values]
    best = None
    for step in SCALES:
        if step == 1:
            q = [_code(v) for v in values]
        else:
            q = [_code(v / step + .5) for v in target]
        error = fsum((v - step * code) ** 2 for v, code in zip(target, q))
        if best is None or error < best[0]:
            best = (error, step, q)
    return best


def evaluate(report):
    rows = [report[k] for k in ("tw", "iv", "en")]
    d = [r["ce"][1] - r["ce"][0] for r in rows]
    wrong = [r["wrong"][1] - r["wrong"][0] for r in rows]
    effect = (d[0] + d[1] + 2 * d[2]) / 4
    return effect, (effect <= -.004 and max(d) <= 0 and sum(wrong[:2]) <= 0 and wrong[2] <= 0)


def split_energy(report):
    """Return the search / fixed error at identical local inputs, by source and by mask."""
    result = {}
    for key in ("tw", "iv", "en"):
        detail = report[key]["detail"]
        result[key] = []
        for kind in (0, 1):
            total = [sum(entry[kind][j] for entry in detail) for j in range(9)]
            result[key].append((total[1] / total[0], total[4] / total[3]))
    return result
