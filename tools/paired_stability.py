"""Paired development uncertainty. The 563 clips are sampling units, never the perturbations."""
import numpy as np


GROUPS = ("twdev", "twreserve", "endev", "reserve_en", "cvdev")
PARTS = (("twdev", "twreserve"), ("endev", "reserve_en"), ("cvdev",))
WEIGHTS = np.array([.5, .25, .25])


def _blocks(values, stratified):
    if set(values) != set(GROUPS):
        raise ValueError("Expected the five development groups")
    arrays = {}
    for group in GROUPS:
        x = np.asarray(values[group], dtype=np.float64)
        # Reference length, control mean edit count, candidate mean edit count.
        if x.ndim != 2 or not len(x) or x.shape[1] != 3:
            raise ValueError("Expected one triple per clip")
        if not np.isfinite(x).all() or (x[:, 0] <= 0).any() or (x[:, 1:] < 0).any():
            raise ValueError("Invalid denominator or edit count")
        arrays[group] = x
    for part in PARTS:
        blocks = [arrays[k] for k in part]
        yield blocks if stratified else [np.concatenate(blocks)]


def paired(values, seed, draws=8000, stratified=True):
    """Bootstrap matched clips after averaging their repeated measurements.

    Resample within either five groups or three pooled sources. The numerator and
    denominator are resampled together. Keep source weights fixed in every draw.
    """
    if not isinstance(draws, int) or draws <= 0:
        raise ValueError("Expected a positive draw count")
    rng = np.random.default_rng(seed)
    rates = np.empty((2, 4), dtype=float)
    boot = np.zeros((draws, 4))
    n = 0
    for col, blocks in enumerate(_blocks(values, stratified)):
        sums = np.zeros((draws, 3))
        for b in blocks:
            n += len(b)
            for pos in range(0, draws, 200):
                count = min(200, draws - pos)
                indices = rng.integers(0, len(b), size=(count, len(b)))
                sums[pos:pos + count] += b[indices].sum(1)
        boot[:, col] = 100 * (sums[:, 2] - sums[:, 1]) / sums[:, 0]
        totals = np.concatenate(blocks).sum(0)
        rates[:, col] = totals[1:] * 100 / totals[0]
    rates[:, 3] = rates[:, :3] @ WEIGHTS
    boot[:, 3] = boot[:, :3] @ WEIGHTS
    return dict(clips=n, groups=5 if stratified else 3, seed=seed, draws=draws,
                control=rates[0].tolist(), candidate=rates[1].tolist(),
                delta_pp=(rates[1] - rates[0]).tolist(),
                ci95_pp=np.quantile(boot, [.025, .975], axis=0).T.tolist())
