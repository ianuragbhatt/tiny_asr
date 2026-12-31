"""Compare fine-tuned Hindi models with the published one on held-out clips. Run it from the main folder.

    uv run --no-sync python training/checks/heldout.py choose                     pick the clips, once for each set
    uv run --no-sync python training/checks/heldout.py run published              transcribe them
    uv run --no-sync python training/checks/heldout.py run training/work/exp/007-first-trial-a/8bit
    uv run --no-sync python training/checks/heldout.py judge 007-first-trial-a-8bit      scores, and the rule for "better"

Every model goes through the same engine with the language hi. The rule leaves out some clips, see kept(), and in the sets
of GAPS some words. The scores with nothing left out are printed too.
The marks in the labels come from the published model, so the numbers for marks measure agreement with it, not truth.
"""

import json
import os
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "training")]
from make_mix import SHORTEST, WRONG_LABELS, has_digit, join, pieces  # noqa: E402
from punctuate import _marked_words  # noqa: E402
from score import align, count, like_reference, same, words  # noqa: E402

WORK = ROOT / "training/work"
FOLDER = WORK / "trials/heldout"
MAIN = ("mucs", "indicvoices", "spring", "ami")  # the sets of the training mix
CLEAN = "indicvoices"  # the only Hindi set where no speaker is in both parts
LONG = "joined"  # the clips of CLEAN joined to pieces of up to 28 seconds: does the model go on after a full stop?
OTHER = ("fleurs", LONG)  # not in the average. fleurs is read Hindi from a source that no trial trains on
GAPS = (
    "mucs",
    "spring",
)  # sets where labels leave out speech that is in the clip, often the end of the sentence before
GAP = 3  # in those sets, so many added words in a row are no error for any model
CLIPS = 1200  # for each set
WORKERS, THREADS = int(os.environ.get("WORKERS", 5)), 4

# The rule for "better than the published model", in WER points (0.01 is one point) on the forgiving score.
GAIN = 0.01  # the average of MAIN must fall by at least this
# No set, those in OTHER included, may rise by more than this. The training labels write English words in Latin letters and
# the labels of fleurs do not: in a test of 100 steps that alone was 0.4 points on fleurs.
WORSE = 0.01
ENDS = 0.95  # outputs that end with a mark, as a share of what the published model reaches
# F1 of each mark. On ami, where the published English model wrote the marks of the labels, the published Hindi model
# reaches 0.95, 0.60 and 0.62. Two good models differ that much, so the floors are lower.
AGREE = {".": 0.80, ",": 0.50, "?": 0.45}


def choose() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    sources = {name: [WORK / f"prepared/{name}/dev.marked.jsonl"] for name in MAIN}
    sources["fleurs"] = [WORK / f"smoke/{part}.jsonl" for part in ("dev", "a", "b")]
    for name, files in sources.items():
        out = FOLDER / f"{name}.jsonl"
        if out.exists() or not all(file.exists() for file in files):
            print(f"{name}: {'already chosen' if out.exists() else 'not there yet'}")
            continue
        rows = []
        for file in files:
            for row in map(json.loads, file.read_text(encoding="utf-8").splitlines()):
                row = {"speaker": row.get("recording", row["id"]), "marks": "none", "duration": 9.0} | row
                row["audio"] = str((file.parent / row["audio"]).relative_to(WORK))
                rows.append({key: row[key] for key in ("id", "audio", "text", "speaker", "marks", "duration")})
        rows = [row for row in rows if row["duration"] >= SHORTEST]
        rows = random.Random(name).sample(rows, min(CLIPS, len(rows)))
        out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        print(f"{name}: {len(rows)} clips, {len({row['speaker'] for row in rows})} speakers")
    out = FOLDER / f"{LONG}.jsonl"
    if not out.exists():
        rows = [row | {"audio": str(WORK / row["audio"]), "voice": row["speaker"]} for row in clips()[CLEAN]]
        groups = [group for group in pieces(rows, random.Random(LONG)) if len(group) > 1]
        rows = [
            join(group, FOLDER / f"joined/{k}.wav") | {"speaker": group[0]["voice"], "marks": "none"}
            for k, group in enumerate(groups)
        ]
        for row in rows:
            row["audio"] = str(Path(row["audio"]).relative_to(WORK))
        out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        print(f"{LONG}: {len(rows)} pieces, {sum(row['duration'] for row in rows) / len(rows):.1f} seconds on average")


def clips() -> dict[str, list[dict]]:
    files = [FOLDER / f"{name}.jsonl" for name in (*MAIN, *OTHER)]
    return {file.stem: [json.loads(line) for line in file.open(encoding="utf-8")] for file in files if file.exists()}


def _load() -> None:
    from tiny_asr.engine import Recognizer

    global _recognizer
    _recognizer = Recognizer("hi", THREADS, paragraphs=False)


def _transcribe(row: dict) -> dict:
    import soundfile

    from tiny_asr.engine import join_words

    pcm, _ = soundfile.read(WORK / row["audio"], dtype="float32")
    return {"id": row["id"], "output": join_words(_recognizer.transcribe(pcm))}


def _name(model: str) -> str:
    return model if model == "published" else "-".join(Path(model).resolve().relative_to(WORK / "exp").parts)


def run(model: str) -> None:
    os.environ.pop("TINYASR_MODELS", None)
    if model != "published":
        assert (Path(model) / "hi-mr-ur.tzf.gz").exists(), f"{model} has no hi-mr-ur.tzf.gz"
        os.environ["TINYASR_MODELS"] = model
    out = FOLDER / f"out/{_name(model)}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = outputs(_name(model)) if out.exists() else {}
    rows = [row for part in clips().values() for row in part if row["id"] not in done]
    with ProcessPoolExecutor(WORKERS, initializer=_load) as pool, out.open("a", encoding="utf-8") as file:
        for found in pool.map(_transcribe, rows, chunksize=8):
            file.write(json.dumps(found, ensure_ascii=False) + "\n")
    print(f"{out}: {len(rows)} clips transcribed, {len(done)} were there")


def outputs(name: str) -> dict[str, str]:
    lines = (FOLDER / f"out/{name}.jsonl").read_text(encoding="utf-8").splitlines()
    return {row["id"]: row["output"] for row in map(json.loads, lines)}


def marks(label: str, output: str) -> Counter:
    """Counts of (mark, "right" | "extra" | "lost"). A mark is right when it follows the same word in both texts, or when
    it ends both texts."""
    said, heard = _marked_words(label), _marked_words(output)
    places, i, j = [(said[-1][1], heard[-1][1] if heard else "")], 0, 0
    for word, other in align([word for word, _ in said], [word for word, _ in heard]):
        i, j = i + (word is not None), j + (other is not None)
        theirs = said[i - 1][1] if word is not None and i < len(said) else ""
        ours = heard[j - 1][1] if other is not None and j < len(heard) else ""
        places.append((theirs, ours))
    found = Counter()
    for theirs, ours in places:
        if ours and ours == theirs:
            found[ours, "right"] += 1
        else:
            found[ours, "extra"] += bool(ours)
            found[theirs, "lost"] += bool(theirs)
    return found


def rates(counts: Counter, sign: str) -> tuple[float, float, float]:
    """Precision, recall and F1 of one mark."""
    right, extra, lost = (counts[sign, kind] for kind in ("right", "extra", "lost"))
    return right / max(1, right + extra), right / max(1, right + lost), 2 * right / max(1, 2 * right + extra + lost)


def not_in_label(pairs: list) -> int:
    runs = [len(list(run)) for added, run in groupby(pairs, key=lambda pair: pair[0] is None) if added]
    return sum(run for run in runs if run >= GAP)


def measure(rows: list[dict], found: dict[str, str], gaps: bool = False) -> dict:
    """Errors and words for each clip (exact, then forgiving), and what the model does with marks."""
    exact, forgiving, agreement = [], [], Counter()
    for row in rows:
        said, heard = words(row["text"]), words(found[row["id"]])
        for scores, pairs, equal in (
            (exact, align(said, heard, str.__eq__), str.__eq__),
            (forgiving, align(said, like_reference(said, heard)), same),
        ):
            score = count(pairs, equal)
            errors = score.wrong + score.missed + score.added - (not_in_label(pairs) if gaps else 0)
            scores.append((errors, score.total))
        if row["marks"] == "copied":
            agreement += marks(row["text"], found[row["id"]])
    texts = [found[row["id"]].strip() for row in rows]
    return {
        "exact": np.array(exact),
        "forgiving": np.array(forgiving),
        "marks": agreement,
        "ends": sum(text[-1:] in tuple(".?!।…") for text in texts) / len(texts),
        "empty": sum(not text for text in texts),
        "digits": sum(map(has_digit, texts)),
    }


def rate(errors: np.ndarray) -> float:
    return errors[:, 0].sum() / errors[:, 1].sum()


def differences(rows: list[dict], ours: np.ndarray, theirs: np.ndarray, draws: int = 5000) -> np.ndarray:
    """Our WER minus the published one, for draws of the speakers with replacement."""
    speakers = defaultdict(list)
    for k, row in enumerate(rows):
        speakers[row["speaker"]].append(k)
    sums = np.array([[ours[k].sum(0), theirs[k].sum(0)] for k in speakers.values()])
    drawn = sums[np.random.default_rng(1).integers(len(sums), size=(draws, len(sums)))].sum(1)
    return drawn[:, 0, 0] / drawn[:, 0, 1] - drawn[:, 1, 0] / drawn[:, 1, 1]


def interval(values: np.ndarray) -> str:
    low, high = np.percentile(values, (2.5, 97.5))
    return f"{low:+.1%} to {high:+.1%}"


def hears(label: str, output: str) -> bool:
    """At least half of the words of the label are in the output."""
    said = words(label)
    pairs = align(said, like_reference(said, words(output)))
    return 2 * sum(None not in pair and same(*pair) for pair in pairs) >= len(said)


def kept(name: str, rows: list[dict], published: dict[str, str], new: dict[str, str]) -> list[dict]:
    """The clips that are fair to both models.

    Many mucs labels belong to another clip. A label counts as right when one of the two models hears half of it. With only
    the published model to ask, the clips where it fails and the new one does not would be missing: 39 of 1200 in a test.
    Clips with a digit in the label or in the published output are left out, because the published model writes "116" where
    most labels spell the number out.
    """
    rows = [row for row in rows if not has_digit(row["text"] + published[row["id"]])]
    if name not in WRONG_LABELS:
        return rows
    return [row for row in rows if row["marks"] == "copied" or hears(row["text"], new[row["id"]])]


def judge(*names: str) -> None:
    published, everything = outputs("published"), clips()
    ids = {row["id"] for rows in everything.values() for row in rows}
    for model in ("published", *names):
        assert ids <= outputs(model).keys(), f"{model} has not transcribed all clips: use run again"
    for model in ("published", *names):
        said = outputs(model)
        chosen = {name: kept(name, rows, published, said) for name, rows in everything.items()}
        base = {name: measure(rows, published, name in GAPS) for name, rows in chosen.items()}
        found = {name: measure(rows, said, name in GAPS) for name, rows in chosen.items()}
        print(f"\n{model}")
        moves = {}
        for name, rows in chosen.items():
            new, old = found[name], base[name]
            moves[name] = differences(rows, new["forgiving"], old["forgiving"])
            print(
                f"  {name:12}{len(rows):5} clips | forgiving {rate(new['forgiving']):6.1%} | exact {rate(new['exact']):6.1%}"
                f" | empty {new['empty']:3} | ends with a mark {new['ends']:6.1%} | against published "
                f"{rate(new['forgiving']) - rate(old['forgiving']):+.1%} ({interval(moves[name])})"
            )
            full = measure(everything[name], said)
            print(
                f"{'':14}{len(everything[name]):5} clips, nothing left out: forgiving {rate(full['forgiving']):6.1%},"
                f" exact {rate(full['exact']):6.1%}, empty {full['empty']}, with a digit {full['digits']}"
            )
        main = [name for name in chosen if name not in OTHER]
        average = {kind: np.mean([rate(found[name][kind]) for name in main]) for kind in ("forgiving", "exact")}
        total = sum((found[name]["marks"] for name in main), Counter())
        print(f"  average of {', '.join(main)}: forgiving {average['forgiving']:.1%}, exact {average['exact']:.1%}")
        for sign in ".,?":
            precision, recall, f1 = rates(total, sign)
            print(f"  '{sign}' as in the labels: precision {precision:.1%}, recall {recall:.1%}, F1 {f1:.2f}")
        if model == "published":
            continue
        checks = verdict(chosen, found, base, moves, total)
        for text, passed in checks:
            print(f"  {'yes' if passed else 'NO '} {text}")
        print(f"  {model} is {'BETTER than' if all(passed for _, passed in checks) else 'NOT better than'} published")


def verdict(chosen: dict, found: dict, base: dict, moves: dict, total: Counter) -> list[tuple[str, bool]]:
    change = {name: rate(found[name]["forgiving"]) - rate(base[name]["forgiving"]) for name in chosen}
    main = [name for name in chosen if name not in OTHER]
    checks = []
    for title, names, needed in (("average", main, -GAIN), (CLEAN, [CLEAN], 0)):
        mean, drawn = np.mean([change[name] for name in names]), np.mean([moves[name] for name in names], axis=0)
        text = f"{title}: {mean:+.1%} ({interval(drawn)}), needed {needed:+.1%} or lower and an interval below zero"
        checks.append((text, mean <= needed and np.percentile(drawn, 97.5) < 0))
    worst = max(change, key=change.get)
    checks.append((f"worst set: {worst} {change[worst]:+.1%}, allowed {WORSE:+.1%}", change[worst] <= WORSE))
    share = min(found[name]["ends"] / base[name]["ends"] for name in chosen)
    checks.append((f"ends with a mark: {share:.1%} of the published share in the lowest set", share >= ENDS))
    for sign, floor in AGREE.items():
        f1 = rates(total, sign)[2]
        checks.append((f"'{sign}' as in the labels: F1 {f1:.2f}, needed {floor:.2f}", f1 >= floor))
    return checks


if __name__ == "__main__":
    {"choose": choose, "run": run, "judge": judge}[sys.argv[1]](*sys.argv[2:])
