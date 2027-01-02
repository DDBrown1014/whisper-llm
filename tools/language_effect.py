"""Within-CPU language routing decomposition for six fixed speech models.

A forced language may add edits. Preserve negative contributions and keep
the original denominator. Neither path selects a model or a transcript.
"""
import numpy as np

if __package__:
    from .speech_contrasts import matrix, paired, differences
else:
    from speech_contrasts import matrix, paired, differences


def decompose(auto, forced, wrong, units, group, seed, draws=8000):
    observed = matrix(auto, units)
    known = matrix(forced, units)
    flags = np.asarray(wrong)
    if flags.shape != observed[:, :6].shape or flags.dtype.kind not in "biu" or not np.isin(flags, (0, 1)).all():
        raise ValueError("binary routing status per clip and model required")
    labels = np.asarray(group)
    if labels.shape != (len(observed),) or labels.dtype.kind not in "iuUS":
        raise ValueError("one group per clip required")
    diff = observed[:, :6] - known[:, :6]
    if np.any(diff[flags == 0] != 0):
        raise ValueError("edits changed on a correct route")
    fixed = paired(forced, units, group, seed, draws)
    # A shift by the per-row minimum makes the matrix nonnegative. It would
    # change the per-model rates. Instead, resample the paired signed counts.
    names = {}
    index = [names.setdefault(k, len(names)) for k in labels.tolist()]
    n = len(names)
    totals = np.zeros((n, 7), dtype=np.int64)
    np.add.at(totals, index, np.column_stack((diff, observed[:, 6])))

    # Count independent groups with nonzero net signed contributions.
    # Cancellation within a group contributes zero to every group bootstrap.
    def nonzero_counts(rows):
        joined = np.column_stack((rows, differences(rows)))
        return dict(positive=(joined > 0).sum(0).tolist(), negative=(joined < 0).sum(0).tolist())

    def contrasts(data):
        scores = data[:, :6] * 100.0 / data[:, 6:]
        return np.column_stack((scores, differences(scores)))

    rng = np.random.default_rng(seed)
    resamples = np.empty((draws, 14))
    for i in range(0, draws, 64):
        take = rng.integers(n, size=(min(draws - i, 64), n))
        resamples[i:i + len(take)] = contrasts(totals[take].sum(axis=1))
    point = contrasts(totals.sum(axis=0, keepdims=True))[0]
    bounds = np.quantile(resamples, [.025, .975], axis=0, method="linear").T
    return dict(forced=fixed, misroutes=flags.sum(0).tolist(),
                nonzero_groups=nonzero_counts(totals[:, :6]), nonzero_clips=nonzero_counts(diff),
                forced_fewer=(diff > 0).sum(0).tolist(),
                forced_more=(diff < 0).sum(0).tolist(),
                auto_minus_forced_edits=diff.sum(0).tolist(),
                auto_minus_forced_pp=point[:6].tolist(), route_ci95_pp=bounds[:6].tolist(),
                contribution_pp=point[6:].tolist(), contribution_ci95_pp=bounds[6:].tolist())
