"""Tiny, independent numerical reference. No model, user data or network."""
import unicodedata

import numpy as np


def units(text, lang):
    raw = unicodedata.normalize("NFKC", text).casefold()
    if lang in ("zh", "zh-TW"):
        return [c for c in raw if c.isalnum()]
    if lang != "en":
        raise ValueError("need zh-TW or en")
    return "".join(c if c.isalnum() or c == "'" else " " for c in raw).split()


def edits(reference, hypothesis, lang):
    left, right = units(reference, lang), units(hypothesis, lang)
    row = list(range(len(right) + 1))
    for i, r in enumerate(left, 1):
        update = [i]
        for j, h in enumerate(right, 1):
            update.append(min(1 + row[j], 1 + update[-1], (r != h) + row[j - 1]))
        row = update
    return row[-1], len(left)


def tw4a(rotated, codes, step, scale, bias=None):
    """Pre-rotated inputs, output-major ternary codes, scale already includes gain."""
    x, w = np.asarray(rotated, dtype=np.float32), np.asarray(codes)
    s, a = np.asarray(step, dtype=np.float32), np.asarray(scale, dtype=np.float32)
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1] or min(*x.shape, *w.shape) < 1:
        raise ValueError("use non-empty [rows,K] and [outputs,K]")
    if w.shape[1] > np.iinfo(np.int32).max // 7 or not np.isin(w, (-1, 0, 1)).all():
        raise ValueError("unsafe accumulator or non-ternary weights")
    if s.ndim != 0 or not np.isfinite(s) or s <= 0 or not np.isfinite(x).all():
        raise ValueError("invalid step or activation")
    if a.shape != (len(w),) or not np.isfinite(a).all():
        raise ValueError("one finite scale required for each output")
    with np.errstate(over="raise", invalid="raise"):
        q = np.clip(np.floor(x / s), -7, 7).astype(np.int32)
        dots = q @ w.astype(np.int32).T
        y = dots.astype(np.float32) * (s * a)
        if bias is not None:
            b = np.asarray(bias, dtype=np.float32)
            if b.shape != a.shape or not np.isfinite(b).all():
                raise ValueError("invalid bias")
            y = y + b
    return q, dots, y


def prepend_silence(audio, samples=2320):
    """One mono 16 kHz utterance. Never discard input to make room for padding."""
    x = np.asarray(audio)
    if x.ndim != 1 or not 1 <= len(x) <= 480000 or not np.isfinite(x).all():
        raise ValueError("need 1..480000 finite samples")
    if not isinstance(samples, int) or samples < 0:
        raise ValueError("expected non-negative integer pad")
    return np.pad(x, (min(samples, 480000 - len(x)), 0))


def fuse_logits(first, second, *, first_step=False):
    """Use before beam selection. Each branch follows the same parent indices."""
    left, right = [np.asarray(a, dtype=np.float32) for a in (first, second)]
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] != 50258:
        raise ValueError("expected matching [beams, 50258] vocabulary scores")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("apply masks only after combination")
    with np.errstate(over="raise", invalid="raise"):
        mean = (left + right) * np.float32(0.5)
    if first_step:
        mean[:, [220, 50257]] = -np.inf
    return mean
