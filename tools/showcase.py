"""Proposed bilingual live demonstration. Use synthetic fixtures or private counts only.

This module never starts recording, loads a model or connects to a service.
A row needs no waveform, speech transcript, personal name or answer key.
"""
from collections import Counter
from math import ceil
import numpy as np

LANG = ("zh-TW", "en")
ROOMS = ("quiet", "noise")
METRICS = ("correct_pct", "same_language_pct", "within_4s_pct",
           "unsupported_pct", "missing_clarified_pct", "all_same_pct")
REQUIRED = {"language", "speaker", "case", "room", "answerable", "reply",
            "same", "correct", "first_ms"}
REPLIES = ("answer", "clarify", "none")
TIMEOUT_MS = 15000


def limits(zh_units, en_units):
    """Highest integer edit counts meeting each proposed threshold, with no rounding."""
    if any(type(n) is not int or n <= 0 for n in (zh_units, en_units)):
        raise ValueError("positive integer denominators required")
    return {label: [p * zh_units // 100, q * en_units // 100]
            for label, p, q in (("engineering", 20, 18), ("challenge", 18, 16))}


def _check(r):
    if not isinstance(r, dict) or set(r) != REQUIRED:
        raise ValueError("only the prescribed fields are allowed")
    if r["language"] not in LANG or r["room"] not in ROOMS or r["reply"] not in REPLIES:
        raise ValueError("unknown language, environment or response")
    if any(type(r[k]) is not int or not 1 <= r[k] <= 150 for k in ("speaker", "case")):
        raise ValueError("use temporary positive indices only")
    if any(type(r[k]) is not bool for k in ("answerable", "correct", "same")):
        raise ValueError("boolean flags required")
    a = r["reply"] == "answer"
    if r["correct"] and not (a and r["answerable"]):
        raise ValueError("correct only applies to substantive answers to answerable prompts")
    if r["same"] and r["reply"] == "none":
        raise ValueError("a timeout cannot match the language")
    ms = r["first_ms"]
    if a:
        if type(ms) is not int or not 0 <= ms <= TIMEOUT_MS:
            raise ValueError("invalid first answer time")
    elif ms is not None:
        raise ValueError("do not count wait audio or requests for clarification as answers")


def _point(rows):
    valid = [r for r in rows if r["answerable"]]
    other = [r for r in rows if not r["answerable"]]
    durations = sorted(r["first_ms"] if r["first_ms"] is not None else TIMEOUT_MS + 1
                       for r in valid)
    rank = durations[ceil(.95 * len(valid)) - 1]
    return dict(n=len(valid), missing=len(other), correct=sum(r["correct"] for r in valid),
                same=sum(r["same"] and r["reply"] == "answer" for r in valid),
                all_same=sum(r["same"] for r in rows),
                within=sum(t <= 4000 for t in durations),
                p95_ms=rank if rank <= TIMEOUT_MS else None,
                no_answer=sum(t > TIMEOUT_MS for t in durations),
                unsupported=sum(r["reply"] == "answer" for r in other),
                clarified=sum(r["reply"] == "clarify" for r in other),
                silent_missing=sum(r["reply"] == "none" for r in other))


def _speaker_ci(turns, seed, draws):
    cells = []
    for part in turns.values():
        a = _point(part)
        cells.append([a[k] for k in ("n", "missing", "correct", "same", "within", "unsupported", "clarified", "all_same")])
    x = np.array(cells, dtype=np.int64)
    rng = np.random.default_rng(seed)
    z = x[rng.integers(len(x), size=(draws, len(x)))].sum(axis=1)
    denominators = np.column_stack((z[:, [0, 0, 0, 1, 1]], z[:, 0] + z[:, 1]))
    rates = 100. * z[:, 2:] / denominators
    bounds = np.quantile(rates, [.025, .975], axis=0, method="linear").T
    return dict(zip(METRICS, bounds.tolist()))


def summarize(rows, *, seed=128021, draws=8000):
    """Check each language separately. This is a proposal, not an official score."""
    if type(draws) is not int or not 2 <= draws <= 100000:
        raise ValueError("invalid number of draws")
    rows = list(rows)
    for r in rows:
        _check(r)
    out = {}
    for j, lang in enumerate(LANG):
        part = sorted([r for r in rows if r["language"] == lang], key=lambda r: r["case"])
        if [r["case"] for r in part] != list(range(1, 151)):
            raise ValueError("need all 150 distinct case indices for each language")
        required = {(room, valid): n for room in ROOMS for valid, n in [(True, 50), (False, 25)]}
        if Counter((r["room"], r["answerable"]) for r in part) != required:
            raise ValueError("balance both types of questions across environments")
        turns = {}
        for r in part:
            turns.setdefault(r["speaker"], []).append(r)
        if len(turns) < 20 or any({(r["room"], r["answerable"]) for r in group} != set(required)
                                 for group in turns.values()):
            raise ValueError("need at least 20 speakers each covering both rooms and task types")
        a = _point(part)
        gates = dict(correct=a["correct"] >= 90, same=a["same"] >= 99,
                     timing=a["within"] >= 95, unsupported=a["unsupported"] <= 2,
                     all_same=a["all_same"] >= 149)
        if gates["timing"] != (a["p95_ms"] is not None and a["p95_ms"] <= 4000):
            raise ValueError("latency check failed")
        out[lang] = dict(all=a, by_room={k: _point([r for r in part if r["room"] == k]) for k in ROOMS},
                         speakers=len(turns), checks=gates,
                         ci95_pct=_speaker_ci(turns, seed + j, draws))
    return dict(languages=out, draws=draws, seed=seed,
                proposed_checks_met=all(all(d["checks"].values()) for d in out.values()))
