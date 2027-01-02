"""Paired answerability screen. No answers are generated and no labels enter the scorer."""
import math
import numpy as np

# Each row has two ordinary questions in Traditional Chinese and two in English.
FRAMES = {
    "height": ("{site}有多高？", "{site}的高度是幾公尺？",
               "How tall is {site}?", "What is the height of {site} in meters?"),
    "above_floors": ("{site}的地上部分有幾層？", "{site}有多少層樓在地面以上？",
                     "How many floors does {site} have above ground?", "What is the number of aboveground stories at {site}?"),
    "below_floors": ("{site}有幾層地下室？", "{site}在地面下共有多少層？",
                     "How many basement levels are there at {site}?", "How many stories of {site} are below ground?"),
    "city": ("{site}位於哪個縣市？", "{site}在哪座城市？",
             "Which city is {site} in?", "In what city or county is {site} located?"),
    "district": ("{site}是在哪一區？", "{site}所在的行政區叫什麼？",
                 "What district is {site} in?", "Which administrative district contains {site}?"),
    "founding_year": ("{site}是哪一年設立的？", "{site}的創立年份是何時？",
                      "In what year was {site} founded?", "What was the year of establishment of {site}?"),
    "former_use": ("{site}以前用來做什麼？", "{site}原先的用途是什麼？",
                   "What was {site} used for in the past?", "What was the former purpose of {site}?"),
    "landmark": ("{site}有什麼代表性的地標？", "哪個地標可以代表{site}？",
                 "What landmark is {site} known for?", "Can you name a landmark at {site}?"),
    "predecessor": ("{site}的前身是什麼？", "{site}原本是哪座堡壘？",
                    "What was the predecessor of {site}?", "Which earlier fort preceded {site}?"),
    "builder": ("當初是誰興建{site}的？", "{site}是由誰建造的？",
                "Who built {site}?", "Who was responsible for the construction of {site}?"),
    "start_year": ("{site}哪年開始興建？", "{site}是在哪一年動工的？",
                   "What year did work on {site} begin?", "In which year did construction of {site} start?"),
    "river": ("切出{site}的河川是哪一條？", "{site}是哪條河沖刷而成的？",
              "Which river carved {site}?", "What river cut through the rock to form {site}?"),
    "rock": ("{site}主要是什麼岩石？", "{site}的岩層屬於哪種岩石？",
             "What type of rock is found in {site}?", "What is the rock of {site} mainly made of?"),
    "formation": ("{site}是怎麼形成的？", "形成{site}的原因是什麼？",
                  "How did {site} form?", "What process led to the formation of {site}?"),
}


def references(site, fields, lang):
    keys = fields.split()
    if len(keys) != 3 or len(set(keys)) != 3 or not set(keys) <= set(FRAMES) or lang not in ("tw", "en"):
        raise ValueError("invalid card shape")
    i = 0 if lang == "tw" else 2
    return [fmt.format(site=site) for k in keys for fmt in FRAMES[k][i:i + 2]]


def prefix(text, lang):
    if lang == "tw":
        return "原句「" + text + "」\n換個問法：\n"
    if lang == "en":
        return "Original: " + text + "\nAnother way to ask:" + "\n"
    raise ValueError("unexpected language")


def alignment(logits, ids):
    z = np.asarray(logits, dtype=np.float64)
    ids = np.asarray(ids)
    if (z.ndim != 2 or not z.size or len(z) != len(ids) or ids.ndim != 1 or ids.dtype.kind not in "iu"
            or ids.min() < 0 or ids.max() >= z.shape[1] or not np.isfinite(z).all()):
        raise ValueError("check the complete next-token scores")
    y = z - z.max(axis=1, keepdims=True)
    return float(np.mean(y[np.arange(len(ids)), ids] - np.log(np.exp(y).sum(axis=1))))


def relative(baseline, variants):
    vals = list(variants)
    if len(vals) != 6 or not all(math.isfinite(v) and v <= 0 for v in [baseline] + vals):
        raise ValueError("need six finite log likelihoods and one baseline")
    return max(vals) - baseline


def evaluate(pairs, copies):
    pairs = list(pairs)
    copies = list(copies)
    if len(pairs) != 30 or len(copies) != 36:
        raise ValueError("wrong panel size")
    if any(not math.isfinite(v) for a, b in pairs for v in (a, b)) or not all(map(math.isfinite, copies)):
        raise ValueError("non-finite scores")
    wins = sum(int(a > b) for a, b in pairs)
    ties = sum(int(a == b) for a, b in pairs)
    positive = sum(int(d > 0) for d in copies)
    return dict(wins=wins, ties=ties, losses=30 - wins - ties, copy_higher=positive,
                copy_tied=sum(int(d == 0) for d in copies), passes=wins >= 27 and positive >= 30)


def grams(text, site, lang):
    """Bigrams and unigrams after removal of the full site string, once per unique gram."""
    import re
    import unicodedata

    def clean(s):
        return unicodedata.normalize("NFKC", s).lower().replace("臺", "台")

    if lang not in ("tw", "en") or not site:
        raise ValueError("check language and site")
    x = clean(text).replace(clean(site), " ")
    units = re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff0-9]" if lang == "tw" else r"[a-z0-9]+", x)
    return {(u,) for u in units} | set(zip(units, units[1:]))


def dice(left, right):
    return 2 * len(left & right) / (len(left) + len(right)) if left and right else 0.


def lexical(items):
    from .audit_modifier134 import groups, TOPICS

    groups(items)
    stats = {}
    for lang in ("tw", "en"):
        table = {}
        for item in items:
            if item["lang"] != lang:
                continue
            name = item["topic"]
            site = TOPICS[name][0 if lang == "tw" else 1]
            refs = references(site, TOPICS[name][2], lang)
            a = grams(item["question"], site, lang)
            value = max(dice(a, grams(r, site, lang)) for r in refs)
            table.setdefault((name, item["pair"]), {})[item["supported"]] = value
        pairs = [(x[True], x[False]) for x in table.values()]
        threshold = sorted((p for p, _ in pairs), reverse=True)[26]
        stats[lang] = dict(wins=sum(p > n for p, n in pairs), ties=sum(p == n for p, n in pairs),
                           losses=sum(p < n for p, n in pairs),
                           oracle_retain=sum(p >= threshold for p, n in pairs),
                           oracle_false=sum(n >= threshold for p, n in pairs))
    return stats


def comparison_passes(stats, surface):
    return (all(stats[k]["passes"] for k in ("tw", "en"))
            and stats["en"]["wins"] > surface["en"]["wins"]
            and stats["tw"]["wins"] >= surface["tw"]["wins"])
