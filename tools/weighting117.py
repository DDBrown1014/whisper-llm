"""Reference arithmetic for the per-source gradient comparisons in study 117.

All examples are synthetic. Only the training loop has access to data and gradients.
"""
from math import fsum, isfinite, sqrt
from statistics import median


def _checked(values):
    row = tuple(float(x) for x in values)
    if not row or not all(isfinite(x) and x > 0 for x in row):
        raise ValueError("Expected finite positive gradient energies and coefficients")
    return row


def effective(energies):
    """Kish effective count with each contribution measured as squared norm."""
    row = _checked(energies)
    largest = max(row)
    scaled = [x / largest for x in row]
    return fsum(scaled) ** 2 / fsum(x * x for x in scaled)


def _multiplier(norm, center):
    return max(0.5, min(2.0, sqrt(center / norm)))


def calibrate(groups, energies, masses):
    """Get the gradient norm median and mean raw factor under the label weights."""
    coeff = _checked(masses)
    norms = [sqrt(x) for x in _checked(energies)]
    if len(groups) != len(norms) or len(coeff) != len(groups):
        raise ValueError("Mismatched lengths")
    stats = {}
    for group in sorted(set(groups)):
        selected = [i for i, g in enumerate(groups) if g == group]
        center = median(norms[i] for i in selected)
        mean = fsum(coeff[i] * _multiplier(norms[i], center) for i in selected)
        stats[group] = center, mean / fsum(coeff[i] for i in selected)
    return stats


def apply(groups, energies, stats):
    """117A calibrates per batch. 117B freezes the calibration for later use."""
    values = _checked(energies)
    if len(groups) != len(values):
        raise ValueError("Mismatched lengths")
    result = []
    for label, energy in zip(groups, values):
        center, mean = _checked(stats[label])
        result.append(_multiplier(sqrt(energy), center) / mean)
    return result


def decision_a(row):
    old, new = row["neff"]
    before, after = row["dominance"]
    pair = row["paired"]
    return (pair["pairs"] >= 220 and pair["ci"][0] > 0
            and new >= 1.15 * old and after <= before)


def decision_b(row):
    """The first three means are the controls and the last entry is the main effect."""
    lo, mean = row["lo"], row["mean"]
    old, new = row["neff"]
    before, after = row["dominance"]
    if len(lo) != 10 or len(mean) != 10 or set(row["mass"]) != {"tw", "iv", "en", "cv", "lib"}:
        raise ValueError("Incomplete comparison")
    return dict(control=min(lo[:3]) > 0, gain=lo[-1] > 0, parts=min(mean[6:9]) >= 0,
                effective=new >= 1.15 * old, dominance=after <= before,
                proportions=all(0.9 <= ratio <= 1.1 for ratio in row["mass"].values()))
