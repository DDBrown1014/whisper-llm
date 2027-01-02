"""Paired deployment comparisons, grouped by meeting date, URL or account.

Each row contains the same recording under six frozen models. Resampling
takes whole groups and computes ratios of sums, keeping all models together.
No speech, identities, reference text or model files are required.
"""
import numpy as np

MODELS = ("softbase", "othercv143", "orig212", "mask212", "orig221", "mask221")
CONTRASTS = ("mask1_minus_control1", "mask2_minus_control2", "mean_mask_minus_mean_control",
             "mean_control_minus_start", "history_minus_mean_control", "control2_minus_control1",
             "mask2_minus_mask1", "mean_mask_minus_history")


def differences(edits):
    a, h, c1, m1, c2, m2 = np.moveaxis(np.asarray(edits, dtype=float), -1, 0)
    return np.stack((m1 - c1, m2 - c2, (m1 + m2 - c1 - c2) / 2, (c1 + c2) / 2 - a,
                     h - (c1 + c2) / 2, c2 - c1, m2 - m1, (m1 + m2) / 2 - h), axis=-1)


def matrix(edits, units):
    x, y = np.asarray(edits), np.asarray(units)
    if x.shape != (y.size, 6) or y.ndim != 1 or not len(y):
        raise ValueError("expected n paired rows and n reference lengths")
    if x.dtype.kind not in "iu" or y.dtype.kind not in "iu" or np.any(x < 0) or np.any(y <= 0):
        raise ValueError("use nonnegative integer edits and positive integer lengths")
    if np.max(x) > 10**9 or np.max(y) > 10**9:
        raise ValueError("invalid length")
    return np.column_stack((x.astype(np.int64), y.astype(np.int64)))


def points(edits, units):
    x = matrix(edits, units)
    sums = x.sum(axis=0)
    return dict(n=len(x), units=int(sums[-1]), edits=sums[:-1].tolist(),
                rate_pct=(sums[:-1] * 100.0 / sums[-1]).tolist(),
                delta_pp=(differences(sums[:-1]) * 100 / sums[-1]).tolist())


def paired(edits, units, groups, seed, draws=8000):
    x = matrix(edits, units)
    labels = np.asarray(groups)
    if labels.shape != (len(x),) or labels.dtype.kind not in "iuUS":
        raise ValueError("one group per row")
    if type(draws) is not int or draws < 2:
        raise ValueError("invalid draw count")
    # Encounter order makes bootstrap draws invariant to relabelling identifiers.
    table = {}
    idx = [table.setdefault(k, len(table)) for k in labels.tolist()]
    n = len(table)
    if n < 2:
        raise ValueError("need at least two groups for intervals")
    by_group = np.zeros((n, 7), dtype=np.int64)
    np.add.at(by_group, idx, x)
    rng = np.random.default_rng(seed)
    out = np.empty((draws, 8), dtype=float)
    for i in range(0, draws, 64):
        count = min(draws - i, 64)
        selected = rng.integers(n, size=(count, n))
        rep = by_group[selected].sum(axis=1)
        out[i:i + count] = differences(rep[:, :6]) * 100 / rep[:, -1:]
    lo, hi = np.quantile(out, [.025, .975], axis=0, method="linear")
    return dict(points(edits, units), groups=n, seed=seed, draws=draws,
                ci95_pp=np.stack([lo, hi], axis=1).tolist())


def verdict(tw, en):
    # Compare twice the raw count difference to avoid a rounding ambiguity at equality.
    a, h, c1, m1, c2, m2 = tw["edits"]
    same_direction = m1 < c1 and m2 < c2
    size = abs(m1 + m2 - c1 - c2) >= 2 * max(abs(m1 - m2), abs(c1 - c2))
    upper = tw["ci95_pp"][2][1]
    l, u = en["ci95_pp"][2]
    cost = "higher" if l > 0 else "lower" if u < 0 else "uncertain"
    return dict(both_lower=same_direction, at_least_seed_gap=size, below_zero=bool(upper < 0),
                reproduced=bool(same_direction and size and upper < 0), english_error=cost)
