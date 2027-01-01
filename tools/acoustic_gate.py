"""Frozen five-feature gate. No threshold search. Input rows remain private."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.second_pass import all_rows

SEED = 970120
DRAWS = 8000
FEATURES = ("seconds", "rms", "leading_quiet", "energy_range", "language_margin")


def rms(x):
    x = np.asarray(x, np.float64)
    return float(np.sqrt(np.mean(x * x)))


def energy_range(db):
    lo, hi = np.percentile(db, [10, 90], method="linear")
    return float(hi - lo)


def features(audio, margin):
    """16 kHz normalized waveform before any added second-pass shift or model padding."""
    v = np.asarray(audio, np.float64)
    if v.ndim != 1 or len(v) < 400 or not np.isfinite(v).all() or not np.isfinite(margin):
        raise ValueError("expected finite mono samples and a finite binary decision score")
    w = np.lib.stride_tricks.sliding_window_view(v, 400)[::160]
    db = 20 * np.log10(np.maximum(.0001, np.sqrt(np.mean(w*w, axis=1))))
    start = np.flatnonzero(db > -45.)
    leading = float(start[0] * .01 if start.size else len(v)/16000.)
    return [len(v)/16000., rms(v), leading, energy_range(db), abs(float(margin))]


def sigmoid(z):
    return np.exp(-np.logaddexp(0., -z))


def logistic(x, y):
    """Sum of logistic losses plus half the squared slope norm. Free intercept."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    if x.ndim != 2 or y.shape != (len(x),) or not np.isfinite(x).all() or set(y) != {0., 1.}:
        raise ValueError("both outcomes and finite data are required")
    design = np.column_stack((np.ones(len(x)), x))
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0
    b = np.zeros(design.shape[1])
    b[0] = np.log(y.sum() / (len(y)-y.sum()))

    def value(w):
        a = design @ w
        return np.logaddexp(0., (1-2*y)*a).sum() + .5*(w[1:] @ w[1:])

    for _ in range(80):
        p = sigmoid(design @ b)
        gradient = design.T @ (p-y) + penalty @ b
        if np.max(np.abs(gradient)) < 1.e-8:
            return b
        curvature = (design.T * (p*(1-p))) @ design + penalty
        step = np.linalg.solve(curvature, gradient)
        size = 1.
        while value(b-size*step) > value(b) - .0001*size*(gradient @ step) + 1.e-12:
            size /= 2.
            if size < 1.e-11:
                raise ArithmeticError("line search failed")
        b -= size * step
    raise ArithmeticError("no convergence")


def fit(rows):
    subset = [r for r in rows if r["en"] == 1 and r["err"][0] != r["err"][1]]
    if not subset:
        raise ValueError("no changed eligible segment")
    x = np.asarray([r["feat"] for r in subset], np.float64)
    if x.shape[1:] != (len(FEATURES),):
        raise ValueError("feature count")
    y = np.array([int(r["err"][1] < r["err"][0]) for r in subset])
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale == 0] = 1
    coef = logistic((x-mean)/scale, y)
    return dict(mean=mean.tolist(), scale=scale.tolist(), coefficients=coef.tolist(),
                rows=len(x), improve=int(y.sum()), worsen=int(len(y)-y.sum()))


def predict(model, x):
    x = np.asarray(x, np.float64)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
        raise ValueError("bad predictors")
    weights = np.asarray(model["coefficients"])
    return sigmoid(((x-model["mean"])/model["scale"]) @ weights[1:] + weights[0])


def auc_interval(scores, diff, seed=SEED, draws=DRAWS):
    """One account per row, unstratified account bootstrap. Ties get half credit.

    diff is zero for ineligible or unchanged rows. They remain in the resampling
    population. Only win-loss pairs enter an AUC, both in the point and draws.
    """
    scores, diff = np.asarray(scores, float), np.asarray(diff, float)
    if (scores.ndim != 1 or not scores.size or diff.shape != scores.shape or draws < 1 or
            not (np.isfinite(scores).all() and np.isfinite(diff).all())):
        raise ValueError("invalid input")
    if not ((diff < 0).any() and (diff > 0).any()):
        return dict(auc=None, ci95=[None, None], valid_draws=0)
    levels, inv = np.unique(scores[diff != 0], return_inverse=True)
    groups = np.zeros(len(scores), dtype=np.int64)
    groups[diff != 0] = 1 + inv + (diff[diff != 0] > 0).astype(int) * len(levels)
    width = 2 * len(levels) + 1

    def score(counts):
        w = counts[:, 1:1 + len(levels)]
        l = counts[:, 1 + len(levels):]
        wins = (w * (l.cumsum(1) - .5*l)).sum(1)
        pairs = w.sum(1) * l.sum(1)
        return np.divide(wins, pairs, out=np.full_like(wins, np.nan), where=pairs > 0)

    point = float(score(np.bincount(groups, minlength=width)[None, :])[0])
    rng = np.random.default_rng(seed)
    results = []
    for i in range(0, draws, 128):
        k = min(draws-i, 128)
        resampled = groups[rng.integers(0, len(groups), size=(k, len(groups)))]
        bins = resampled + np.arange(k)[:, None] * width
        counts = np.bincount(bins.ravel(), minlength=width*k).reshape(k, width)
        results.append(score(counts))
    values = np.concatenate(results)
    valid = np.isfinite(values)
    bounds = np.percentile(values[valid], [2.5, 97.5]).tolist() if valid.any() else [None, None]
    return dict(auc=point, ci95=bounds, valid_draws=int(valid.sum()))


def check(rows, model, seed=SEED, draws=DRAWS):
    ids = [r["pos"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("expected one row per account per condition")
    p = predict(model, [r["feat"] for r in rows])
    table = [(r["pos"], r["units"], *r["err"], float(v), r["en"]) for r, v in zip(rows, p)]
    result = all_rows(table, .5, seed=seed, draws=draws)
    diff = np.array([(b-a)*e for _, _, a, b, _, e in table])
    result.update(auc_interval(p, diff, seed, draws))
    fired = np.array([e == 1 and v >= .5 for *_, v, e in table])
    base = sum(r["err"][0] for r in rows)
    result.update(improve=int((diff < 0).sum()), worsen=int((diff > 0).sum()),
                  eligible_unchanged=int(result["eligible"] - np.count_nonzero(diff)),
                  ineligible=len(rows)-result["eligible"], passes=int(fired.sum()),
                  wasted=int((fired & (diff == 0)).sum()), units=sum(r["units"] for r in rows),
                  baseline_edits=base, gated_edits=int(base + diff[fired].sum()),
                  always_edits=int(base + diff.sum()))
    return result


def passes(checks):
    return (set(checks) == {"clean", "difficult"} and
            all(v["ci95"][0] is not None and v["ci95"][0] > .5 for v in checks.values()))
