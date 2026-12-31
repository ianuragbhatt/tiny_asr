# 006. Punctuation for the training labels

Date: 2026-12-31. Status: done. The method works by eye. It is not used on the full data yet.

## Question

The training labels have no punctuation, and the fine-tuned model must keep writing it. Can the published model add it to the labels without a change of the words?

## Setup

- [punctuate.py](../../training/punctuate.py): the published model transcribes each clip. Its words are aligned with the label, and only its marks are copied. The marks are `.`, `,` and `?`. Each label ends with `.` or `?`. If the model heard fewer than half of the label words, the label gets only a full stop at the end.
- The full stop is `.`, not `।`. In the Hindi benchmark outputs of the published model (`bench/data/runs/*.hi.jsonl`), no output has `।`.
- Clips from the training parts of MUCS, IndicVoices and AMI, see [data.md](../fine-tuning/data.md#prepared-clips). Code as of commit `b088860`, plus `punctuate.py`, not yet committed then.
- Processor only, 5 workers with 4 threads each.

## Command

```sh
uv run --no-sync python training/punctuate.py CLIPS.jsonl hi OUT.jsonl    # en for AMI
```

The sampling, judging and counting scripts are in `training/work/punct-test/`, which Git ignores.

## Result

**Judged by eye, without audio.** A full stop on a clip that stops in mid-sentence is not counted as a fault.

| Set | Clips with no fault | Clips that stop in mid-sentence |
|---|---|---|
| IndicVoices | 86 of 100 | 32 |
| MUCS | 62 of 70 | 0 |
| AMI | 66 of 70 | 9 |

These are clips where marks were copied (`verdicts.py`). The known faults are missed question marks, some wrong commas and few marks on hesitations.

**7,500 other clips** (`derive.py`). The words are unchanged in all of them.

| Set | Clips | Too poor to align |
|---|---|---|
| IndicVoices | 3,000 | 7.0% |
| MUCS | 1,500 | 7.3% |
| AMI | 3,000 | 19.5% |

**Time.** About 3.3 hours for the three training parts. This is an estimate from those runs, on a computer that also did other work. The dev parts are not counted.

**Rejected: Qwen3.8-27B-FP8, with the text only.** On the same 60 IndicVoices clips, 42 had no fault, against 48 for the method above. It changed words in 61 of 300 IndicVoices labels. All of IndicVoices would take about 36.7 GPU hours (estimate).

## What went wrong

Nothing stopped the test. The faults are listed above.

## Retro

**Expected and happened.** We expected to add marks without a change of the words. The words stayed the same. The marks are not always right.

**What cost time.** Not recorded.

**The next run changes.** It trains on labels with punctuation, because the model must keep it. How this changes the trained model is not known.

## Next step

Decide whether to run it on the full data, with `.` as the full stop and English in lowercase. Then check the output of a trained model for punctuation.
