"""Fixed six-environment comparison with joint resampling by recording.

Input rows are private numeric counts. Axis order within each source is
clip, environment, then reference length followed by the five edit counts.
The final two strategies are descriptive. The shared English route is the
only cost candidate. Lower edit rates are better.
"""
import numpy as np

SOURCES = ("tw", "fleurs", "cv")
CONDITIONS = ("clean", "near", "office", "difficult", "fan", "crowd")
STRATEGIES = ("single", "dual_en", "shared_en", "dual_all", "shared_all")
PAIRS = ((2, 0), (2, 1), (1, 0), (4, 0), (4, 3))
WEIGHTS = np.array([.5, .25, .25])


def evaluate(blocks, *, seed=127041, draws=8000, strict=False, sensitivity=False):
    if set(blocks) != set(SOURCES) or type(draws) is not int or draws < 2:
        raise ValueError("three sources and at least two draws are required")
    data = []
    for j, key in enumerate(SOURCES):
        z = np.asarray(blocks[key])
        if z.ndim != 3 or z.shape[1:] != (6, 6) or len(z) < 2 or z.dtype.kind not in "iu":
            raise ValueError("expected at least two paired rows of six integer columns across six conditions")
        if np.any(z < 0) or np.any(z > 10**7) or np.any(z[:, :, 0] == 0):
            raise ValueError("nonnegative edits and positive denominators required")
        a = z.astype(np.int64)
        if not np.all(a[:, :, 0] == a[:, :1, 0]):
            raise ValueError("reference lengths must match within a recording")
        if strict and (len(a), a[:, 0, 0].sum()) != ((286, 2221), (149, 3090), (128, 1232))[j]:
            raise ValueError("unexpected corpus size")
        data.append(a)

    def rates(x):
        scores = x[..., 1:] * 100. / x[..., :1]
        weighted = (scores * WEIGHTS[:, None, None, None]).sum(axis=0)
        z = np.concatenate([scores, weighted[None]], axis=0)
        return np.concatenate([z, z.mean(axis=2, keepdims=True)], axis=2)

    totals = np.stack([a.sum(0) for a in data])
    scores = rates(totals[:, None])[:, 0]
    rng = np.random.default_rng(seed)
    # For each source, reuse each index for all environments and strategies.
    boot = np.empty((3, draws, 6, 6), dtype=np.int64)
    for j, a in enumerate(data):
        for i in range(0, draws, 64):
            ix = rng.integers(len(a), size=(min(64, draws - i), len(a)))
            boot[j, i:i + len(ix)] = a[ix].sum(axis=1)
    samples = rates(boot)
    comparisons = {}
    for i, ref in PAIRS:
        name = STRATEGIES[i] + "_minus_" + STRATEGIES[ref]
        delta = samples[:, :, :, i] - samples[:, :, :, ref]
        bounds = np.quantile(delta, [.025, .975], axis=1, method="linear")
        d = np.concatenate([a[:, :, i + 1] - a[:, :, ref + 1] for a in data])
        comparisons[name] = dict(delta_pp=(scores[:, :, i] - scores[:, :, ref]).tolist(),
                                 ci95_pp=np.moveaxis(bounds, 0, -1).tolist(),
                                 wins=(d < 0).sum(0).tolist(),
                                 ties=(d == 0).sum(0).tolist(),
                                 losses=(d > 0).sum(0).tolist())
    result = dict(sources=[*SOURCES, "weighted"], conditions=[*CONDITIONS, "mean"],
                strategies=list(STRATEGIES), seed=seed, draws=draws, rows=[len(a) for a in data],
                denominators=totals[:, 0, 0].tolist(), edits=totals[:, :, 1:].tolist(),
                pct=scores.tolist(), comparisons=comparisons)

    if sensitivity:
        result["sensitivity"] = _sensitivity(data, samples, scores)
    return result


def concentration(delta, top=10):
    """Signed delta = candidate edits minus original. Stable ties use recording order."""
    a = np.asarray(delta)
    if a.ndim != 1 or a.dtype.kind != "i" or type(top) is not int or not 0 < top <= len(a):
        raise ValueError("expected signed per-recording edit deltas and a valid top count")
    if np.any(a > 10**7) or np.any(a < -10**7):
        raise ValueError("deltas outside supported range")
    a = a.astype(np.int64)
    ix = np.argsort(-np.abs(a), kind="stable")[:top]
    cut = abs(a[ix[-1]])
    ties = np.sort(a[np.abs(a) == cut])
    beyond = a[np.abs(a) > cut]
    need = top - len(beyond)
    net = int(a.sum())
    mass = int(np.abs(a).sum())
    z = int(a[ix].sum())
    change = int(np.abs(a[ix]).sum())
    return dict(n=len(a), top=top, net=net, mass=mass, top_net=z, top_mass=change,
                top_net_share=z/net if net else None, top_mass_share=change/mass if mass else None,
                tie_count=len(ties), tie_selected=need, threshold=int(cut),
                top_net_bounds=[int(beyond.sum()+ties[:need].sum()), int(beyond.sum()+ties[-need:].sum())],
                at_least_ten=[int((a <= -10).sum()), int((a >= 10).sum())],
                improvement=int(-a[a < 0].sum()), regression=int(a[a > 0].sum()),
                wins=int((a < 0).sum()), losses=int((a > 0).sum()), ties=int((a == 0).sum()))


def _sensitivity(data, samples, scores):
    """Post hoc only. Use exactly the original draws across all five retained conditions."""
    omitted = CONDITIONS.index("difficult")
    keep = [i for i in range(6) if i != omitted]
    res = {}
    for col in (2, 1):
        name = STRATEGIES[col]
        point = (scores[-1, :6, col] - scores[-1, :6, 0])
        boot = (samples[-1, :, :6, col] - samples[-1, :, :6, 0])
        x = data[SOURCES.index("fleurs")][:, omitted]
        d = x[:, 1 + col] - x[:, 1]
        effect = float(point.mean())
        cell = float(d.sum() * 100. / x[:, 0].sum() * WEIGHTS[1] / 6.)
        res[name] = dict(without_difficult_pp=float(point[keep].mean()),
                         ci95_pp=np.quantile(boot[:, keep].mean(1), [.025,.975], method="linear").tolist(),
                         leave_one_out_pp=((point.sum()-point) / 5.).tolist(),
                         difficult_share=float(point[omitted]/6./effect) if effect else None,
                         cell_share=cell/effect if effect else None, cell_pp=cell,
                         difficult_fleurs=concentration(d, min(len(d), 10)))
    return res


def decision(report, caps, route_matched, time_pass):
    # The routing comparison is an implementation invariant.
    if route_matched is not True:
        raise ValueError("language route was not held fixed")
    raw = np.asarray(report["edits"])
    hits = np.asarray(caps)
    if raw.shape != (3, 6, 5) or hits.shape != (6, 5) or hits.dtype.kind not in "iu" or np.any(hits < 0):
        raise ValueError("expected counts ordered by environment and strategy")
    q = report["comparisons"]["shared_en_minus_single"]
    v = np.asarray(q["delta_pp"])[3]
    if v.shape != (7,) or not np.isfinite(v).all() or not np.isclose(v[-1], v[:-1].mean(), rtol=0, atol=1e-12):
        raise ValueError("incorrect condition average")
    checks = dict(average=bool(v[-1] <= -.273), worst=bool(v[:6].max() <= .30),
                  clean=bool((raw[:, 0, 2] <= raw[:, 0, 0]).all()),
                  caps=bool((hits[:, 2] <= hits[:, 0]).all()), timing=time_pass is True)
    return dict(checks=checks, retain=all(checks.values()), upper_below_zero=q["ci95_pp"][3][-1][1] < 0)
