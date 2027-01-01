# 008. Spelling fix for the training labels

Date: 2027-01-01. Status: done for the labels. The effect on a model is small, see the note below.

**Note, 2027-01-01.** [Experiment 009](009-fourth-trial.md) trained on these labels. Against run `b`, the results changed by 0.3 points or less. Sloppy spelling was not the main cause of the loss on read Hindi. The text below was written before that run.

## Question

Can the spelling of the published model repair sloppy spelling in the labels, without a change of words?

## Why

On [page 007](007-first-trial.md), 74 of the 175 added FLEURS errors of run `a` are spelling signs. In some places the labels write `की` where the published model writes `कि`. That this causes the errors is inferred, not proven.

## Method

[respell.py](../../training/respell.py) aligns each label with the field `output`, the text of the published model. Where both have the same word and only easily confused signs differ, the label takes the spelling of the model. Words are not added, removed or changed to another word. English words stay.

Limits, because the model is often wrong there:

- `है` and `हैं` change only when the word before shows which one is right.
- `थी` and `होगी` never get a nasal sign, and no nasal sign is removed.
- `कि` changes to `की` only when the words on both sides agree.
- Words that start with `सिल`, and `पूड़ी` and its plural, never change.

```sh
uv run --no-sync python training/respell.py FILE.jsonl
uv run --no-sync python -m pytest -q tests/test_respell.py   # 11 tests
```

It writes `train.spelled.jsonl` beside the input. The inputs were `train.filtered.jsonl` for SPRING-INX and MUCS, and `train.marked.jsonl` for IndicVoices.

## Result

| Set | Clips | Words changed | Share of words | Clips with a change |
|---|---|---|---|---|
| SPRING-INX | 151,749 | 128,053 | 4.10% | 71,170 |
| IndicVoices | 386,806 | 117,803 | 1.69% | 83,539 |
| MUCS | 42,884 | 6,492 | 1.26% | 5,798 |

A one-time check compared each output with its input. Clip counts, other fields, English words and word counts are equal. There were 0 faults.

The most common changes, all three sets (`training/work/spring-test/respell-changes.tsv`): `की` to `कि` 18,966, `है` to `हैं` 17,934, `ज्यादा` to `ज़्यादा` 10,887, `हां` to `हाँ` 7,570.

**How good the changes are.** A language model read random changes and judged them. No person checked them, and the judgements are not in the repository.

| Set | Better | Equal | Worse |
|---|---|---|---|
| SPRING-INX | 59 | 88 | 1 |
| IndicVoices | 35 | 102 | 7 |

Many changes only choose between two accepted spellings, such as `ज्यादा` and `ज़्यादा`.

## What stays

- The labels keep `ना` where the model writes `न`. In every tenth SPRING-INX clip, the label has `ना` in 337 of the 536 places where the model has `न` (one-time count).
- Words that the model heard differently stay as they were.

## Not proven

Any effect on training or on FLEURS. No run has used these files. Runs `a`, `b` and `c` of experiment 007 use the labels from before this fix.

## Next step

A run with rate 0.0015 on the same clips with these labels would show the effect. It needs the maintainer's yes, because three trials were approved.
