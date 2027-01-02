"""Compare two locked decoding pipelines on paired recordings and six models.

The final column describes how the mean mask-minus-control difference
changes across pipelines. It cannot separate individual decoder changes.
"""
import numpy as np

if __package__:
    from .speech_contrasts import matrix, differences
else:
    from speech_contrasts import matrix, differences


def compare(gpu, cpu, lengths, group, seed, draws=8000):
    x = matrix(gpu, lengths)
    y = matrix(cpu, lengths)
    key = np.asarray(group)
    if key.shape != (len(x),) or key.dtype.kind not in "iuUS":
        raise ValueError("one group per paired recording")
    if type(draws) is not int or draws < 2:
        raise ValueError("invalid number of resamples")
    # Retain all six paired edit differences. Resample each cluster as a unit.
    names = {}
    idx = [names.setdefault(label, len(names)) for label in key.tolist()]
    n = len(names)
    if n < 2:
        raise ValueError("two or more groups are needed")
    totals = np.zeros((n, 7), np.int64)
    delta = x.copy()
    delta[:, :6] -= y[:, :6]
    np.add.at(totals, idx, delta)

    def rates(z):
        per_model = z[:, :6] * 100.0 / z[:, 6:]
        gap = differences(per_model)[:, 2]
        return np.column_stack((per_model, gap))

    estimate = rates(totals.sum(axis=0, keepdims=True))[0]
    rng = np.random.default_rng(seed)
    sim = np.empty((draws, 7))
    for i in range(0, draws, 64):
        b = min(64, draws - i)
        selected = rng.integers(n, size=(b, n))
        sim[i:i + b] = rates(totals[selected].sum(axis=1))
    intervals = np.quantile(sim, [.025, .975], axis=0, method="linear").T
    return dict(groups=n, units=int(x[:, 6].sum()), n=len(x), seed=seed, draws=draws,
                delta_pp=estimate.tolist(), ci95_pp=intervals.tolist())
