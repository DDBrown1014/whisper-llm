"""Aggregate question-mark and lexical cues in permitted training metadata.

No files, audio, model or evaluation split are needed. The caller provides an
iterable of (reference, seconds, opaque_group). A group is a source account
or an entire meeting. The output contains no text or identifiers.
"""
import math
import re
import unicodedata

EN_START = re.compile(
    r"^(?:who|whose|whom|what|where|when|why|how|which|am|is|are|was|were|"
    r"can|could|do|does|did|have|has|had|will|would|shall|should|may|might|must)\b"
)
ZH_ANY = re.compile(
    r"請問|為什麼|甚麼|什麼|幾點|幾個|多少|怎麼|如何|誰|哪(?:個|一|裡|種|些|兒|時|位|邊|座|家)|"
    r"嗎|能不能|可不可以|是不是|會不會|有沒有|是否|好不好|對不對"
)
COLUMNS = ("all", "end", "cue", "mark", "short", "short_end", "short_cue", "strict", "end_cue")


def flags(reference, seconds, lang):
    if lang not in ("zh-TW", "en"):
        raise ValueError("unexpected language")
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("empty reference")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise ValueError("non-numeric duration")
    if not math.isfinite(seconds) or not 0 < seconds < 60:
        raise ValueError("duration out of range")
    text = unicodedata.normalize("NFKC", reference.strip()).lower()
    if lang == "zh-TW":
        text = "".join(text.split())
        cue = bool(ZH_ANY.search(text))
    else:
        cue = bool(EN_START.match(text))
    end = text.endswith("?")
    short = 0.5 <= seconds <= 6
    return (True, end, cue, "?" in text, short, short and end, short and cue,
            short and end and cue, end and cue)


def coverage(rows, lang):
    """Return segment, distinct group and distinct normalized reference counts."""
    counts = {k: [0, set(), set()] for k in COLUMNS}
    if lang not in ("zh-TW", "en"):
        raise ValueError("unexpected language")
    for reference, seconds, group in rows:
        if group is None or not str(group).strip():
            raise ValueError("missing group")
        valid = flags(reference, seconds, lang)
        key = "".join(re.findall(r"\w+", reference.casefold()))
        for name, keep in zip(COLUMNS, valid):
            if keep:
                counts[name][0] += 1
                counts[name][1].add(str(group))
                counts[name][2].add(key)
    return {k: [n, len(units), len(labels)] for k, (n, units, labels) in counts.items()}


def unselected_probability(sizes):
    """Return the chance every row from a group escapes a stratified draw.

    Each triple gives total rows, rows remaining and this group's rows
    before sampling in one cell. Selections in distinct cells are independent.
    """
    result = 1.0
    for total, left, owned in sizes:
        if not all(type(v) is int for v in (total, left, owned)):
            raise ValueError("counts must be integers")
        if not (total > 0 and 0 <= left <= total and 0 <= owned <= total):
            raise ValueError("counts out of range")
        if left < owned:
            result = 0.0
        else:
            for i in range(owned):
                result *= (left - i) / (total - i)
    return result
