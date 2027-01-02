# 010. Full training

Date: 2027-01-01. Status: done. The planned average passes the rule and meets the second condition. The sections up to "Result" were written before the start or before the result.

**2027-01-01:** the planned model is recommended for mixed Hindi-English speech, see [next step](#next-step).

## Question

Does a long run on all usable clips, averaged half and half with the published weights, beat the average of [experiment 009](009-fourth-trial.md) and pass the unchanged [rule](007-first-trial.md#the-rule-for-better)?

## Setup

- Run `010-full-training`: 10,000 steps, rate 0.0015, 600 s of audio for each step.
- Data: all usable clips, with the repaired labels of [experiment 008](008-label-spelling.md). 554,264 clips, 1,101 hours with pauses. The sha256 of `training/work/trials/mix-full/ids.txt` is `b70ead5f24be9b67fe975c38cbf5d02cc78a1c3f4f1c03a365c844d218503ff9`.
- The shares of the sets are the same as in the trials, so the small sets repeat.

| Set | Hours, with pauses |
|---|---|
| MUCS | 71.1 |
| IndicVoices | 645.3 |
| SPRING-INX | 313.9 |
| AMI | 71.0 |

```sh
cd training
./container.sh .venv/bin/python make_mix.py work/trials/mix-full mucs/train.spelled.jsonl=999:60.8 indicvoices/train.spelled.jsonl=999:92.8 spring/train.spelled.jsonl=999:56.0 ami/train.marked.jsonl=999:39.1
```

One-time checks of the mix:

- No held-out clip and no dev clip is in it.
- No whole text is shared with FLEURS, Common Voice or Kathbath.
- 342 clips share a short stock phrase with MUCS. 282 of them were in the trial mix.

The run uses both DGX Sparks (code as of commit `15d5743`):

```sh
OTHER=second-computer THERE=FOLDER ./trial_both.sh 010-full-training 0.0015 10000 work/trials/mix-full
```

A short test before the start (`training/work/trials/both-test/logs/`):

| Measure | One computer | Both |
|---|---|---|
| Time for each step, steps 22 to 80 | 2.25 s | 1.22 s |
| Validation loss at step 80 | 0.1412 | 0.1378 |
| Audio for each GPU in a step | 553 s | 275 s and 274 s |

- Both together are 1.85 times as fast. The two GPUs read different clips.
- The weights on both computers had equal checksums every 20 steps. A network test gave 162 Gbit/s.
- Failures were tested. When one side was killed, the run ended in 3 s. When one side froze, it ended in about 2 minutes. A run from both can continue with `trial.sh` on one GPU.
- **Limit.** The trials ran on one GPU. On two, the gradients of the two halves are averaged, so the run is not exactly a longer trial.

The estimate for 10,000 steps is 3.4 to 3.7 hours.

## Decided before the start

- The model that is judged is the average, share 0.5, of the last checkpoint (step 10,000) and the published weights.
- It must pass the unchanged rule. Its average of the four sets must also be lower than that of the average of experiment 009.
- The averages of steps 2,500, 5,000 and 7,500 are judged for the record. They do not replace the last one.
- The public benchmarks run once, after that.

## Result

The run ran 10,000 steps on both computers in about 3 h 36 min and ended with `exit 0` (`training/work/exp/010-full-training/run.log`). Validation loss: 0.165 at the start, then 0.1182, 0.1149, 0.1104 and 0.1077 at the 10th, 20th, 30th and 40th validation.

```sh
cd training
./container.sh .venv/bin/python average.py work/exp/010-full-training 10000 0.5 work/exp/010-full-training-half/checkpoint-10000.pt
cd ..
uv run --no-sync python training/checks/heldout.py judge 010-full-training-half-8bit 010-full-training-8bit
```

### Held-out clips

**The planned average passes every item of the [rule](007-first-trial.md#the-rule-for-better).** Change from the published model, forgiving WER, in points (95% interval):

| Set | Change |
|---|---|
| MUCS | -4.4 (-6.1 to -2.8) |
| IndicVoices | -3.3 (-4.2 to -2.5) |
| SPRING-INX | -2.7 (-3.8 to -1.7) |
| AMI | -5.8 (-7.1 to -4.4) |
| FLEURS | 0.0 (-0.5 to +0.4) |
| IndicVoices, joined | -5.0 (-6.9 to -3.3) |
| Average of MUCS, IndicVoices, SPRING-INX and AMI | -4.0 (-4.7 to -3.4) |

Its average of the four sets is 14.6% forgiving. F1 of `.`, `,` and `?` is 0.98, 0.78 and 0.75.

For the record, not for the decision:

| Model | Change of the four-set average | FLEURS |
|---|---|---|
| Average of step 2,500 | -3.3 | +0.2 |
| Average of step 5,000 | -3.8 | 0.0 |
| Average of step 7,500 | -3.9 | -0.1 |
| Average of step 10,000 (the planned model) | -4.0 | 0.0 |
| Run alone, not the planned model | -4.4 | +0.6 |

The run alone passes the rule too. Most of the held-out gain is there at step 2,500.

The three averages of earlier steps are not training runs of their own:

Not uploaded: `010-full-training-half-2500`: an average of an earlier step, judged only for the record.
Not uploaded: `010-full-training-half-5000`: an average of an earlier step, judged only for the record.
Not uploaded: `010-full-training-half-7500`: an average of an earlier step, judged only for the record.

### The second condition

The rule's script chooses slightly different clips for each model, so its averages are not exactly like for like. A one-time script, not in Git, scored the models of experiments 009 and 010 and the published model on identical clips. The average of 010 minus the average of 009, in points (95% interval):

| Clips | Difference |
|---|---|
| Any of the new models or the published model hears the label | -1.1 (-1.4 to -0.8) |
| The published model hears the label | -1.0 (-1.3 to -0.7) |
| Nothing left out | -1.1 (-1.3 to -0.8) |

The condition is met in all three.

**Important limit: the MUCS gain depends on the choice of clips.** Against the published model, on MUCS:

| Clips | Published | Average of 010 | Gain | Four-set average, change |
|---|---|---|---|---|
| With the choice of the rule | 16.3% | 11.9% | 4.4 | -4.0 |
| The 998 clips that the published model hears | 10.9% | 10.3% | 0.6 | -3.1 |
| Nothing left out | 26.7% | 22.3% | 4.4 | -4.0 |

The four-set average passes each way.

### Public benchmarks

Measured once. Forgiving / exact WER in percent, 8 bits, setting `hi` (`bench/public.py score` on `bench/data/runs/010-full-training-half/` and `010-full-training/`). The run alone was **not** planned on this page. It was added because the run is uploaded too, and it did not change the choice.

**Note, 2027-01-01.** Our models were compared at 8 bits with the published 4-bit file (4 bits for the encoder, 8 for the rest).

| Set | Published | Average of 009 | Average of 010 | 010 alone |
|---|---|---|---|---|
| MUCS, Hindi with English | 14.9 / 19.4 | 12.5 / 15.6 | 12.0 / 15.0 | 12.4 / 15.6 |
| FLEURS Hindi | 7.5 / 12.2 | 7.8 / 14.3 | 7.9 / 14.4 | 9.1 / 17.6 |
| Common Voice Hindi | 9.1 / 15.3 | 9.1 / 17.5 | 9.2 / 18.5 | 11.4 / 23.9 |
| Kathbath Hindi | 7.1 / 12.6 | 7.0 / 14.4 | 6.9 / 15.0 | 8.0 / 17.9 |

IndicVoices held-out outputs with a digit: published 91, average of 009 72, average of 010 63, run alone 18.

### Added test: Vaani

The set `vaani-hi` was chosen after the other results were known. Its scoring rule was fixed before these scores (commit `1fcd9a7`). It has 5,050 clips of spontaneous speech, about 111,300 words. The set and the scoring are on [the benchmark page](../../bench/README.md#sets). The run alone and the setting `hi,en,ar` were not measured.

| | Published | Average of 009 | Average of 010 |
|---|---|---|---|
| Forgiving / exact WER | 13.9 / 22.3 | 12.2 / 23.1 | 11.8 / 22.8 |

95% intervals over speakers, in points (one-time computation):

| Difference | Forgiving | Exact |
|---|---|---|
| 010 minus published | -2.35 to -1.75 | +0.13 to +0.78 |
| 010 minus 009 | -0.51 to -0.20 | -0.43 to -0.13 |

- This is the first independent proof on spontaneous speech: about 2.0 points better than the published model (forgiving).
- Exact WER is slightly worse. A likely reason, seen in samples but not measured: our model writes more English words in Latin letters.
- The long run is better than the short one by 0.35 points. That is small.
- No whole text of the benchmark is a label in the prepared training clips. Speaker overlap between the publishers was not checked.

## Held-out clips by kind of speech

The held-out clips, with the same scoring as the rule, split by the label of the publisher ([kinds.py](../../training/checks/kinds.py)). This was decided after the result was known, so it is an observation and not a planned test.

```sh
uv run --no-sync python training/checks/kinds.py 009-fourth-trial-half-8bit 010-full-training-half-8bit 010-full-training-8bit
```

Forgiving / exact WER in percent, and the 95% interval of the change of the forgiving rate, in points. The script prints all but the last column, which is from a one-time computation with the same functions:

| Kind | Clips, speakers | Published | Average of 009 | Average of 010 | 010 minus published | 010 minus 009 |
|---|---|---|---|---|---|---|
| IndicVoices, conversation | 358, 22 | 21.6 / 27.8 | 18.9 / 21.1 | 16.6 / 18.4 | -6.9 to -3.6 | -3.5 to -1.3 |
| IndicVoices, extempore | 579, 46 | 14.0 / 18.3 | 12.0 / 14.7 | 11.4 / 14.0 | -3.6 to -1.6 | -0.8 to -0.3 |
| SPRING-INX, conversation | 370, 10 | 32.9 / 39.4 | 30.6 / 35.5 | 28.8 / 33.7 | -6.4 to -2.0 | -3.3 to -0.4 |
| SPRING-INX, monologue | 186, 10 | 18.4 / 24.9 | 17.0 / 22.0 | 16.6 / 21.5 | -2.6 to -1.0 | -0.8 to 0.0 |
| SPRING-INX, phone calls | 278, 5 recordings | 17.8 / 24.3 | 16.4 / 20.0 | 15.9 / 19.1 | -3.2 to -0.6 | -1.2 to 0.0 |

- The biggest gain is on conversation, and there the long run is clearly better than the short one.
- The four public sets hold no set labelled as conversation, so they do not show this.
- IndicVoices read speech has only 22 clips. That is too few for a conclusion.
- That the SPRING-INX file code `C` means conversation and `M` monologue is our reading of the file names. It was not checked with the publisher.
- **Limits.** The clips come from the same sources as the training data. The IndicVoices speakers are not in the training data.

## What it shows

- Against the published model, the average is 2.9 points better on mixed speech. Read Hindi is within 0.4 points either way (forgiving). Exact WER on read Hindi is 2.2 to 3.2 points worse. Inferred, not proven: English words in Latin letters explain part of the exact loss.
- Against the short runs: on MUCS it is 0.5 points better than the average of 009, but only 0.1 better than the average of `b` (12.1). Read Hindi is equal within 0.1. So about 4.4 times the data and 6.7 times the steps gave a clear gain on held-out clips from the training sources, and almost none on the first four public sets. No interval was computed for those sets. Vaani, added later, shows a gain, see [above](#added-test-vaani). Conversation is where the long run helped, see [below](#held-out-clips-by-kind-of-speech).
- The run alone is best on held-out clips and clearly worse on public read Hindi. Held-out clips come from the same sources as the training data, so they favour it. The planned average was the right choice.

## Retro

**Expected and happened.** The long run was meant to beat the average of 009 and pass the rule. It does both. The gain on public sets is small.

**What went wrong.** The work folder on the second computer was deleted before one trainer log of that side was copied. Its console output is kept (`run.other.log`: 200 batch lines, 40 validations).

**What cost time.** The run itself, about 3 h 36 min.

**The next run changes.** Not decided.

## Next step

**2027-01-01:** `010-full-training-half` is recommended for mixed Hindi-English speech. MUCS: 12.0% against 14.9% for the published model. Vaani: 11.8% against 13.9%. Read Hindi, forgiving: FLEURS 7.9% against 7.5%, Common Voice 9.2% against 9.1%, Kathbath 6.9% against 7.1%. Exact WER on read Hindi stays 2.2 to 3.2 points worse. All other models stay experimental.

Possible next steps are a test on real conversations, a 4-bit export, and more varied Hindi data such as the Vaani training set.
