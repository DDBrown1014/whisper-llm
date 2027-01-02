"""Account-paired contrasts in an observational training-source diagnostic."""
import numpy as np


def coverage(effect, low, high, base_gap, ratio_gap):
    if not np.isfinite([effect, low, high, base_gap, ratio_gap]).all() or low > high:
        raise ValueError("invalid bounds")
    if abs(base_gap) > 2.0 or effect * ratio_gap < 0:
        return "uncertain"
    if effect >= 2.0 and low > 0:
        return "supported"
    if high < 2.0:
        return "below"
    return "uncertain"


def rounding(point, lower_denominator):
    if lower_denominator <= 0:
        return "uninterpretable"
    if not np.isfinite(point):
        raise ValueError("invalid ratio")
    return "primary" if point >= .5 else "secondary" if point < .25 else "uncertain"


def summarize(x):
    if x.shape[-1] != 13 or not np.isfinite(x).all():
        raise ValueError("13 finite totals required")
    units, tokens = x[..., 0:1], x[..., 1:2]
    if np.any(units <= 0) or np.any(tokens <= 0):
        raise ValueError("invalid denominator")
    return np.concatenate([100 * x[..., 2:6] / units, x[..., 6:10] / tokens, x[..., 10:13] / tokens], axis=-1)


def paired(old, fresh, seed, draws=8000):
    """Each input is an n by 13 table aggregated by account, or by swap cycle."""
    if not isinstance(draws, int) or draws < 2:
        raise ValueError("invalid draw count")
    rng = np.random.default_rng(seed)
    estimates = []
    reps = []
    for group in (old, fresh):
        values = np.asarray(group, dtype=np.float64)
        if values.ndim != 2 or len(values) < 2 or np.any(values < 0):
            raise ValueError("need multiple nonnegative observations")
        summarize(values)
        n = len(values)
        estimates.append(summarize(values.sum(axis=0)))
        buf = np.empty((draws, 11))
        for i in range(0, draws, 32):
            select = rng.integers(n, size=(min(32, draws - i), n))
            buf[i:i + len(select)] = summarize(values[select].sum(axis=1))
        reps.append(buf)
    return np.stack(estimates), np.stack(reps)


def interval(value, samples):
    s = np.asarray(samples, dtype=float)
    if s.ndim != 1 or len(s) < 2 or not np.isfinite(s).all() or not np.isfinite(value):
        raise ValueError("invalid input")
    return dict(value=float(value), ci95=np.quantile(s, [.025, .975]).tolist())


def contrast(estimates, reps):
    def quantities(x):
        old, fresh = x
        shift = fresh - old
        if np.any(x[..., 0] <= 0):
            raise ValueError("zero base error")
        return [shift[..., 2] - shift[..., 0], shift[..., 0],
                fresh[..., 2] / fresh[..., 0] - old[..., 2] / old[..., 0],
                fresh[..., 2] - fresh[..., 3], fresh[..., 2] - fresh[..., 1],
                shift[..., 6] - shift[..., 4], shift[..., 10] - shift[..., 8]]
    names = ["exposure_pp", "base_gap_pp", "ratio_gap", "quant_minus_continuous_pp",
             "quant_minus_teacher_pp", "token_gap", "swap_gap"]
    z = {k: interval(a, b) for k, a, b in zip(names, quantities(estimates), quantities(reps))}
    effect = z["exposure_pp"]
    z["exposure"] = coverage(effect["value"], *effect["ci95"], z["base_gap_pp"]["value"], z["ratio_gap"]["value"])
    denominator = z["quant_minus_teacher_pp"]
    if denominator["ci95"][0] > 0 and denominator["value"] > 0:
        nums, dens = quantities(reps)[3:5]
        keep = dens != 0
        point = z["quant_minus_continuous_pp"]["value"] / denominator["value"]
        z["fraction"] = interval(point, nums[keep] / dens[keep])
        z["fraction"]["used"] = int(keep.sum())
        z["rounding"] = rounding(point, denominator["ci95"][0])
    else:
        z["rounding"] = "uninterpretable"
    return z
