"""Is a model better on conversation than an earlier fine-tuned one? Rules 3 and 4 of experiment 012.

    uv run --no-sync python training/checks/against.py 009-fourth-trial-half-8bit 012-vaani-trial-a-half-8bit

Both must have gone through heldout.py run. The conversation score is the plain mean of the forgiving rates of the
conversation clips of IndicVoices and SPRING-INX. heldout.py judge holds the rule against the published model.
"""

import sys

import numpy as np
from heldout import GAPS, WORSE, clips, differences, interval, kept, measure, outputs, rate
from kinds import scenarios, spring_kind

BETTER = 0.005  # the conversation score must fall by at least this


def talk() -> dict:
    """The sets that have conversation, each with the kind of one of its clips."""
    scenario = scenarios()
    return {"indicvoices": lambda row: scenario[row["id"]], "spring": spring_kind}


def main(old: str, *names: str) -> None:
    published, before, kind_of = outputs("published"), outputs(old), talk()
    for model in names:
        said, scores, worst = outputs(model), [], -1.0
        print(f"\n{model} against {old}")
        for name, rows in clips().items():
            ids = {row["id"] for other in (before, said) for row in kept(name, rows, published, other)}
            rows = [row for row in rows if row["id"] in ids]
            groups = {name: rows}
            if name in kind_of:
                groups[f"{name}, conversation"] = [row for row in rows if kind_of[name](row) == "conversation"]
            for title, part in groups.items():
                a, b = (measure(part, found, name in GAPS)["forgiving"] for found in (before, said))
                moves = differences(part, b, a)
                change = rate(b) - rate(a)
                print(
                    f"  {title:26}{len(part):5} clips {rate(a):6.1%} -> {rate(b):6.1%} {change:+.2%} ({interval(moves)})"
                )
                if title == name:
                    worst = max(worst, change)
                else:
                    scores.append((rate(a), rate(b), moves))
        a, b = (np.mean([score[k] for score in scores]) for k in (0, 1))
        moves = np.mean([score[2] for score in scores], axis=0)
        print(
            f"  {'yes' if a - b >= BETTER else 'NO '} conversation score {a:.2%} -> {b:.2%} {b - a:+.2%} ({interval(moves)})"
        )
        print(f"  {'yes' if worst <= WORSE else 'NO '} worst set {worst:+.2%}, allowed {WORSE:+.1%}")


if __name__ == "__main__":
    main(*sys.argv[1:])
