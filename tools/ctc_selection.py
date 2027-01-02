"""Anonymous score checks for the frozen English CTC reranking screen.
No model, text, recordings, or per-recording scores are distributed.
Input to report: reference length, original and selected edits, four-beam
minimum, original and selected truncation bits. Each row is one account.
"""
import math
import itertools
import unicodedata

import numpy as np

PAIRED = 128041
WEIGHTS = (0., .03, .1, .3)
ALPHA = .85
LETTERS = "abcdefghijklmnopqrstuvwxyz0123456789 '"
VOCAB = {c: i+1 for i, c in enumerate(LETTERS)}
UNK = 39


def norm(text):
    z = unicodedata.normalize('NFKC', text).casefold()
    return ' '.join(''.join(c if c.isalnum() or c == "'" else ' ' for c in z).split())


def label(text):
    return [VOCAB.get(c, UNK) for c in norm(text)]


def frames(seq):
    return len(seq) + sum(a == b for a, b in zip(seq, seq[1:]))


def minpaths(seq):
    return [x for i, x in enumerate(seq) if x and (not i or x != seq[i-1])]


def exhaustive(log, seq):
    """Log probability from all CTC alignments for a tiny test input."""
    if log.ndim != 2 or not 0 < log.shape[0] <= 6 or not 0 < log.shape[1] <= 4:
        raise ValueError("expected at most six steps and four classes")
    paths = itertools.product(range(log.shape[1]), repeat=len(log))
    p = sum(math.exp(sum(log[j,a] for j,a in enumerate(path)))
            for path in paths if minpaths(path) == list(seq))
    return math.log(p) if p else -math.inf


def eligible(hypotheses, complete, ticks):
    if len(hypotheses) != 4 or len(complete) != 4 or ticks <= 0:
        raise ValueError("expected four beams of one utterance and a positive frame count")
    if any(c.isdigit() for x in hypotheses for c in norm(x)):
        return [False] * 4
    return [bool(ok) and frames(label(t)) <= ticks for t, ok in zip(hypotheses, complete)]


def rank(raw, ln, ctc, ok, weight):
    """Lengths include EOS when present. Keep the original on exact ties."""
    raw, ln, ctc = (np.asarray(x, np.float64) for x in (raw, ln, ctc))
    mask = np.asarray(ok, bool)
    if any(x.shape != (4,) for x in (raw, ln, ctc, mask)):
        raise ValueError("expected four beams")
    if not (np.isfinite(raw).all() and np.isfinite(ln).all() and (ln > 0).all()
            and math.isfinite(weight) and weight >= 0):
        raise ValueError("invalid score, length or weight")
    z = raw / (ln ** ALPHA)
    if weight == 0:
        if max(z - z[0]) > max(1e-6, 2e-6 * abs(z[0])):
            raise ValueError("input beams are not ordered with the original first")
        return 0
    if not mask[0]:
        return 0
    if not np.isfinite(ctc[mask]).all():
        raise ValueError("nonfinite score for eligible beam")
    mix = np.full(4, -np.inf)
    mix[mask] = z[mask] + weight * (ctc[mask] - ctc[0]) / ln[0]**ALPHA
    return int(mix.argmax())


def edit_parts(ref, hyp):
    """Return total, substitutions, deletions and insertions, in that tie order."""
    row = [(j, 0, 0, j) for j in range(len(hyp)+1)]
    for i, t in enumerate(ref, 1):
        prev, row = row, [(i, 0, i, 0)]
        for j, w in enumerate(hyp, 1):
            v, m = prev[j-1], int(t != w)
            d, u = prev[j], row[-1]
            choices = [(v[0]+m, v[1]+m, v[2], v[3]),
                       (d[0]+1, d[1], d[2]+1, d[3]),
                       (u[0]+1, u[1], u[2], u[3]+1)]
            row.append(min(choices, key=lambda x: x[0]))
    return list(row[-1])


def report(matrix, which, draws=8000):
    b = np.asarray(matrix)
    if (b.ndim != 2 or b.shape[1] != 6 or len(b) < 2 or b.dtype.kind not in "iu"
            or type(draws) is not int or draws < 2 or which not in WEIGHTS):
        raise ValueError("expected one row of six integers per account and a valid weight")
    if (b.min() < 0 or b.max() > 10**7 or b[:, 0].min() == 0 or (b[:, 4:] > 1).any()
            or (b[:, 3] > b[:, 1:3].min(1)).any()):
        raise ValueError("invalid counts")
    b = b.astype(np.int64)
    summed = b.sum(0)
    rng = np.random.default_rng(PAIRED)
    samples = np.empty(draws)
    for i in range(0, draws, 64):
        ix = rng.integers(len(b), size=(min(draws-i, 64), len(b)))
        z = b[ix].sum(axis=1)
        samples[i:i+len(z)] = 100. * (z[:, 2]-z[:, 1]) / z[:, 0]
    ci = np.quantile(samples, [.025, .975]).tolist()
    d = b[:, 2] - b[:, 1]
    pp = 100. * (summed[2]-summed[1]) / summed[0]
    return dict(n=len(b), units=int(summed[0]), edits=summed[1:4].tolist(),
                rates=(100.*summed[1:4] / summed[0]).tolist(),
                delta_pp=float(pp), ci95_pp=ci, draws=draws, seed=PAIRED,
                chosen=which, hit=summed[4:].tolist(), wins=int((d < 0).sum()),
                ties=int((d == 0).sum()), losses=int((d > 0).sum()),
                exact=(b[:, 1:4] == 0).sum(0).tolist(),
                passed=bool(pp <= -.30 and ci[1] < 0 and summed[5] <= summed[4]))
