"""Offline, anonymous score sheets for one proposed 25-speaker-per-language run.

No audio, text questions, answer keys, model files or remote services are used.
Create a new folder for each rehearsal. Keep the organizer's file private.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import secrets
import statistics
from collections import Counter
from pathlib import Path

from .showcase import LANG, ROOMS, REPLIES, TIMEOUT_MS, summarize

FORMAT = "showcase-140c"
ID = ("batch", "language", "ticket")
PLAN = ID + ("speaker", "room", "order")
TASK = PLAN + ("case", "answerable", "parts")
JUDGE = ID + ("parts", "reply", "same", "correct_1", "correct_2")
TIMES = ID + ("first_ms", "end_ms")
PANELS = ("judge_a", "judge_b")
MIN_PLAYBACK_MS = 500


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(blob):
    return hashlib.sha256(blob).hexdigest()


def schedule(seed):
    """Each consecutive block of three has two supported and one unsupported case."""
    require(type(seed) is int and 0 <= seed < 2**63, "invalid private seed")
    rng = random.Random(seed)
    rows = []
    for language in LANG:
        cases = list(range(1, 151))
        people = list(range(1, 26))
        rng.shuffle(cases)
        rng.shuffle(people)
        # Each quintile has one partial question in each room and block.
        # Sampling the first slot uniformly, then one of the same parity, gives
        # each position inclusion probability 2/5, without confounding order.
        partial = {}
        for base in range(0, 25, 5):
            group = list(range(base, base + 5))
            first = rng.choice(group)
            second = rng.choice([i for i in group if i != first and i % 2 == first % 2])
            for slot, room in zip((first, second), rng.sample(list(ROOMS), 2)):
                partial[people[slot]] = room
        chosen = rng.sample(people, 20)
        two = {speaker: ROOMS[1 - ROOMS.index(partial[speaker])] for speaker in chosen if speaker in partial}
        allowed = [room for room in ROOMS for _ in range(10 - list(two.values()).count(room))]
        rng.shuffle(allowed)
        for speaker in chosen:
            if speaker not in two:
                two[speaker] = allowed.pop()
        require(not allowed, "check support allocation")
        missing = {}
        for room in ROOMS:
            places = [j % 3 for j in range(25)]
            rng.shuffle(places)
            missing[room] = places
        for slot, speaker in enumerate(people):
            for block in range(2):
                room = ROOMS[(slot + block + LANG.index(language)) % 2]
                gap = missing[room][slot]
                dual = rng.choice([i for i in range(3) if i != gap]) if two.get(speaker) == room else -1
                for j in range(3):
                    rows.append(dict(language=language, case=cases.pop(), speaker=speaker,
                                     room=room, order=slot * 6 + block * 3 + j + 1,
                                     answerable=int(j != gap), parts=2 if j == dual or (j == gap and partial.get(speaker) == room) else 1))
    canonical = json.dumps([FORMAT, seed, rows], separators=(",", ":"), sort_keys=True)
    batch = "t" + _digest(canonical.encode("ascii"))[:24]
    tickets = ["q" + _digest(f"{seed}|{batch}|{i}".encode("ascii"))[:16] for i in range(300)]
    require(len(set(tickets)) == 300, "duplicate ticket")
    return [dict(batch=batch, ticket=ticket, **row) for ticket, row in zip(tickets, rows)]


def _csv(path, fields, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def create(root, *, seed=None):
    """Write only empty forms. Refuse to reuse a trial directory."""
    seed = secrets.randbits(63) if seed is None else seed
    rows = schedule(seed)
    root = Path(root)
    root.mkdir(exist_ok=False)
    manifest = {"format": FORMAT, "seed": seed, "batch": rows[0]["batch"]}
    with (root / "private.json").open("x", encoding="ascii") as f:
        json.dump(manifest, f, sort_keys=True)
    _csv(root / "organizer.csv", TASK, rows)
    _csv(root / "order.csv", PLAN, rows)
    _csv(root / "time.csv", TIMES, rows)
    for name in PANELS:
        _csv(root / (name + ".csv"), JUDGE, _shuffle(rows, name, seed))
    return rows[0]["batch"]


def _shuffle(rows, panel, seed):
    return sorted(rows, key=lambda r: _digest(f"{panel}|{seed}|{r['ticket']}".encode("ascii")))


def _small(path):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= 256000,
            "need a regular form under 256 kB")
    return path


def _read(path, fields):
    with _small(path).open(encoding="utf-8-sig", newline="") as stream:
        r = csv.DictReader(stream, strict=True)
        require(tuple(r.fieldnames or ()) == fields, "changed columns in " + path.name)
        lines = list(r)
    require(all(set(line) == set(fields) and None not in line.values() for line in lines),
            "extra or absent cells in " + path.name)
    return lines


def _key(row):
    return tuple(str(row[k]) for k in ID)


def _validate(rows, expected, name):
    lookup = {_key(row): row for row in rows}
    require(len(lookup) == len(rows) and set(lookup) == set(expected),
            "duplicate, missing or wrong batch in " + name)
    return lookup


def _verdict(row, case):
    try:
        return _parse_verdict(row, case)
    except ValueError as exc:
        label = row.get("ticket", "unknown")
        raise ValueError("judgment " + label + " - " + str(exc)) from None


def _parse_verdict(row, case):
    require(row["parts"] == str(case["parts"]), "changed subquestion count")
    bits = ("0", "1")
    first, second = row["correct_1"], row["correct_2"]
    require(row["reply"] in REPLIES and row["same"] in bits and first in bits,
            "missing or invalid judgment")
    require(second in bits if case["parts"] == 2 else second == "",
            "score each part of a two-part question and leave unused cells empty")
    reply, same = row["reply"], row["same"] == "1"
    require(reply != "none" or not same, "silent answers cannot match")
    if reply != "answer" or not case["answerable"]:
        require("1" not in (first, second), "only supported substantive replies can earn credit")
    return reply, same, first, second


def _ms(value):
    require(re.fullmatch(r"0|[1-9][0-9]{0,7}", value) is not None, "use integer milliseconds")
    return int(value)


def _read_master(root):
    private = json.loads(_small(root / "private.json").read_text(encoding="ascii"))
    require(isinstance(private, dict) and set(private) == {"format", "seed", "batch"}
            and private["format"] == FORMAT, "invalid private record")
    rows = schedule(private["seed"])
    require(rows[0]["batch"] == private["batch"], "wrong seed or format")
    for name, fields in (("organizer", TASK), ("order", PLAN)):
        expected = [{k: str(row[k]) for k in fields} for row in rows]
        require(_read(root / (name + ".csv"), fields) == expected, "schedule was edited")
    return {_key(row): row for row in rows}

def _timestamps(times, a, b):
    checked = {}
    for k, row in times.items():
        first, end = row["first_ms"], row["end_ms"]
        try:
            if a[k][0] == b[k][0] == "none":
                require(first == end == "", "silent turn has playback times")
                checked[k] = None, None
            else:
                first, end = _ms(first), _ms(end)
                require(first >= MIN_PLAYBACK_MS, "check units, first_ms below 500")
                require(first <= TIMEOUT_MS, "late playback exceeds timeout")
                require(end > first, "end_ms must be later than first_ms")
                checked[k] = first, end
        except ValueError as exc:
            raise ValueError("timing " + k[2] + " - " + str(exc)) from None
    return checked


def _receipt(root, batch, hashes, conflicts):
    first = root / "review_lock.json"
    record = {"batch": batch, "inputs": hashes.copy(), "disagreements": len(conflicts)}
    if first.exists():
        existing = json.loads(_small(first).read_text(encoding="ascii"))
        require(existing == record, "changed inputs since first review")
    else:
        require(not any((root / item).exists() for item in ("aggregate.json", "adjudicate.csv")),
                "missing receipt for earlier review")
        with first.open("x", encoding="ascii") as stream:
            json.dump(record, stream, sort_keys=True)


def score(root):
    """Require two complete independent reviews. Return no partial score on conflict."""
    root = Path(root)
    cases = _read_master(root)
    judgments = {}
    for panel in PANELS:
        raw = _validate(_read(root / (panel + ".csv"), JUDGE), cases, panel)
        judgments[panel] = {k: _verdict(row, cases[k]) for k, row in raw.items()}
    a, b = (judgments[k] for k in PANELS)
    times = _validate(_read(root / "time.csv", TIMES), cases, "time")
    conflicts = [k for k in cases if a[k] != b[k]]
    third = root / "adjudicate.csv"
    stamps = ("private.json", "organizer.csv", "order.csv", "time.csv", "judge_a.csv", "judge_b.csv")
    hashes = {name: _digest(_small(root / name).read_bytes()) for name in stamps}
    checked = _timestamps(times, a, b)
    _receipt(root, next(iter(cases))[0], hashes, conflicts)
    if conflicts and not third.exists():
        panel = _shuffle([cases[k] for k in conflicts], "third", len(cases))
        _csv(third, JUDGE, panel)
        return {"needs_review": len(conflicts)}
    verdicts = a.copy()
    if conflicts:
        adjudicated = _validate(_read(third, JUDGE), conflicts, "adjudication")
        verdicts.update((k, _verdict(v, cases[k])) for k, v in adjudicated.items())
        hashes[third.name] = _digest(_small(third).read_bytes())
    else:
        require(not third.exists(), "unexpected adjudication form")
    records, completed = [], {lang: [] for lang in LANG}
    joint = {lang: Counter() for lang in LANG}
    started = {lang: [] for lang in LANG}
    clocks = {lang: [] for lang in LANG}
    anomalies = Counter()
    for key, case in cases.items():
        reply, same, item1, item2 = verdicts[key]
        correct = item1 == "1" and item2 in ("", "1")
        language = case["language"]
        supported = bool(case["answerable"])
        first, end = checked[key]
        if reply == "none" and first is not None:
            require(key in conflicts, "unexpected time on a silent turn " + key[2])
            anomalies[language] += 1
        require(reply == "none" or first is not None, "no time for playback " + key[2])
        if first is not None:
            clocks[language].append(first)
        if reply == "answer" and supported:
            started[language].append(first)
            completed[language].append(end)
        require(supported or not correct, "unsupported subjects do not earn correctness points")
        records.append(dict(language=language, speaker=case["speaker"], case=case["case"],
                            room=case["room"], answerable=supported, reply=reply, same=same,
                            correct=correct, first_ms=first if reply == "answer" else None))
        if not supported and case["parts"] == 2:
            joint[language]["partial"] += 1
            joint[language]["partial_" + reply] += 1
        if supported and case["parts"] == 2:
            joint[language]["n"] += 1
            joint[language]["correct"] += int(correct)
            joint[language]["part1"] += int(item1 == "1")
            joint[language]["part2"] += int(item2 == "1")
    report = summarize(records)
    report["timing_consistent"] = not bool(anomalies)
    report["ready_for_review"] = report["proposed_checks_met"] and report["timing_consistent"]
    report.update(batch=next(iter(cases))[0], disagreements=len(conflicts), files=hashes,
                  agreement_count=300 - len(conflicts), agreement_pct=100 * (300 - len(conflicts)) / 300,
                  protocol=FORMAT, scope="user-entered counts only")
    for language in LANG:
        times_ms = sorted(completed[language])
        ok_people = {r["speaker"] for r in records if r["language"] == language and r["correct"]}
        answers = started[language]
        all_clock = clocks[language]
        # Non-answers are ranked after every finite audible completion time.
        report["languages"][language]["detail"] = dict(
            supported_answer_first_min_ms=min(answers, default=None),
            supported_answer_first_median_ms=statistics.median(answers) if answers else None,
            playback_min_ms=min(all_clock, default=None),
            playback_median_ms=statistics.median(all_clock) if all_clock else None,
            playback_without_reply=anomalies[language],
            speakers_with_zero_correct=25 - len(ok_people), partial_questions=joint[language]["partial"],
            partial_unsupported=joint[language]["partial_answer"],
            partial_clarified=joint[language]["partial_clarify"], partial_silent=joint[language]["partial_none"],
            both_parts_correct=joint[language]["correct"], two_part_total=joint[language]["n"],
            first_part_correct=joint[language]["part1"], second_part_correct=joint[language]["part2"],
            agreement_count=150 - sum(k[1] == language for k in conflicts),
            completed=len(times_ms), p95_end_ms=times_ms[94] if len(times_ms) >= 95 else None)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "score"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "prepare":
            batch = create(args.directory)
            print("Rehearsal only. Obtain approval and consent before any live session.")
            print("Keep private.json and organizer.csv private.", batch)
            return
        result = score(args.directory)
        if "needs_review" in result:
            print("No scores released. Independent adjudication needed:", result["needs_review"])
            raise SystemExit(2)
        target = args.directory / "aggregate.json"
        payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if target.exists():
            require(_small(target).read_text(encoding="ascii") == payload,
                    "a different report already exists, no output overwritten")
        else:
            with target.open("x", encoding="ascii") as stream:
                stream.write(payload)
        print("User-entered results only. Live conditions are not certified.")
        for lang in LANG:
            stat = result["languages"][lang]
            a = stat["all"]
            print(lang, "correct /100", a["correct"], "unsupported /50", a["unsupported"],
                  "P95 ms", a["p95_ms"], "passed", all(stat["checks"].values()))
            detail = stat["detail"]
            print("  quiet /50", stat["by_room"]["quiet"]["correct"],
                  "noise /50", stat["by_room"]["noise"]["correct"],
                  "two-part /20", detail["both_parts_correct"],
                  "no correct answers /25 speakers", detail["speakers_with_zero_correct"])
            print("  partial unsupported /10", detail["partial_unsupported"],
                  "spoken supported answers min / median ms", detail["supported_answer_first_min_ms"],
                  detail["supported_answer_first_median_ms"])
        print("Full-row agreement /300:", result["agreement_count"])
        print("All five count checks per language met:", result["proposed_checks_met"])
        print("Timing consistent with final judgments:", result["timing_consistent"])
        print("Eligible for review after input checks:", result["ready_for_review"])
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
