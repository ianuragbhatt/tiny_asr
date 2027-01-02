# Plan

The order of work. Steps and design points are proposals unless this page says that they are decided.

## Seven steps (proposed)

| Step | Work | Done when | State |
|---|---|---|---|
| 1 | Finish the training setup | A short run trains, saves and exports | Done ([005](../experiments/005-training-setup.md)). A setup in an empty folder is not proven |
| 2 | Docs and experiment log | A new developer can follow them | Done |
| 3 | Choose training speech and check licences | Each set has a licence that allows publishing | Done: sets chosen and downloaded ([data.md](data.md)) |
| 4 | Prepare the speech | No test clip is in it | Done: four sets prepared, with punctuation ([data.md](data.md#prepared-clips)) |
| 5 | Small trials, one per DGX Spark | One setting beats the baselines | Done: the averaged model of the fourth trial passes the rule ([007](../experiments/007-first-trial.md), [009](../experiments/009-fourth-trial.md)) |
| 6 | Full training | Starts after approval | Done: the averaged model passes the rule, and was recommended for mixed Hindi-English speech ([010](../experiments/010-full-training.md)). Since 2027-01-02, `015-conversation-full-half` is recommended ([015](../experiments/015-conversation-full-training.md)) |
| 7 | Final public and private tests, then publish | The model passes the marks below | Public benchmarks measured. Private test not started |

## Decided

- Publish the model and measure it on official public benchmarks.
- The project is completely open source.
- The code is [Apache 2.0](../../LICENSE). Data sets keep their own licences. Decided on 2026-12-31:
  - MUCS training data may be used, so published models use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
  - The first mix is SPRING-INX Hindi, IndicVoices Hindi, MUCS and the headset part of AMI. Vaani is kept for later (download approved on 2027-01-01). The shares of the mix are not decided.
  - Training labels always write English words in Latin letters.
  - The fine-tuned model must keep writing punctuation. The marks are copied into the prepared sets, with `.` as the full stop and English in lowercase.
  - The terms of IndicVoices, Vaani-transcription-part and Vaani-Benchmark-V1.0 are accepted.
  - Three trials of about 1,500 steps with different learning rates, as separate runs on two DGX Sparks, named `007-first-trial-a`, `-b` and `-c`.
  - The full training of 10,000 steps starts only if a trial beats the published model on held-out clips and still writes punctuation. Otherwise the work stops until the maintainer decides.
  - The trials use all four sets. SPRING-INX is left out if its check shows poor quality. It was judged good enough.
  - A fourth trial, approved on 2027-01-01: repaired labels, rate 0.0015, then averaged half and half with the published weights ([experiment 009](../experiments/009-fourth-trial.md)). If the average passes the rule, the full training starts. Otherwise nothing starts.
  - On 2027-01-01, `010-full-training-half` is recommended for mixed Hindi-English speech. All other models stay experimental ([experiment 010](../experiments/010-full-training.md)). Changed on 2027-01-02: `015-conversation-full-half` is recommended for Hindi and Hindi-English conversation, and `010-full-training-half` is the earlier recommended model ([experiment 015](../experiments/015-conversation-full-training.md)).
  - On 2027-01-02: the training for a 4-bit file, of the new recommended model ([experiment 016](../experiments/016-four-bit-conversation.md)).
  - On 2027-01-02: two short trials with Vaani, without the clips whose label stops early. The full training follows only if a trial passes. After that, quantization-aware training for a 4-bit file, on the best model by then ([experiment 012](../experiments/012-vaani-trials.md)).
  - On 2027-01-02: two trials with a larger share of conversation, the full training right after only if a trial passes, and connecting the training monitor to our transcription test ([experiment 014](../experiments/014-conversation-trials.md)).
- Only the Hindi package is trained. English and Arabic stay as published.
- A private check with a few real conversations, in a meeting or everyday talk, recorded with everyone's agreement. These recordings are never used for training and never published.

## Design (proposed, not confirmed)

- Train on mostly Hindi and mixed speech with a small share of English, all under the code `hi`.
- Keep language detection.
- Write Hindi in Devanagari.

Rejected: the `en-es-it-pt` package with all text in Latin letters. It loses Hindi script.

## Pass marks (proposed)

Forgiving score, see [bench/README.md](../../bench/README.md#scoring).

- **Trials (step 5).** The trials are judged on held-out clips by the rule in [experiment 007](../experiments/007-first-trial.md#the-rule-for-better). The benchmark marks here stay proposed.
  - Mixed speech (`mucs`, `hi`) clearly below 14.9%.
  - Each Hindi set no worse than its baseline.
  - English through the Hindi model (`fleurs-en`, `hi`) no worse than 14.0%.
  - Far fewer than 117 empty clips on `mucs`.
- **Release (step 7).** WER on the private conversations, in a meeting or everyday talk, at least 15% lower (relative) than the shipped model, and the public marks above hold.
- **Export check (step 1).** The exported, untrained Hindi model scores within 0.5 points of the shipped one on `fleurs-hi`. Passed on 2026-12-31, see [experiment 005](../experiments/005-training-setup.md).

The thresholds are choices, not measurements.

## Training outline (proposed)

1. Trials of about 1,500 steps at three learning rates.
2. Full run of 10,000 to 20,000 steps. Check WER at saved checkpoints and average the best ones.
3. About 1,500 steps of quantization-aware training (QAT), then export and test in the engine.

At about 2.3 s for each step ([experiment 005](../experiments/005-training-setup.md), tiny data), 1,500 steps take about 58 minutes. This is an estimate.

## Risks

- The Hindi start weights are rebuilt from a 4-bit model, and we quantize again.
- We found no open meeting data in mixed Hindi and English.
- The label rule removes punctuation, and the model must keep it. A way to add it to the labels works by eye ([experiment 006](../experiments/006-punctuation.md)). The run on the full data is complete. The published model writes it in 96% to 100% of its Hindi benchmark outputs (field `output` of `bench/data/runs/*.hi.jsonl`, `fleurs-en` not counted). We expect, but have not proven, that training on these labels removes it from the output.
- The word lists for English words can change a word wrongly, and some English words stay in Devanagari.
- We do not know if TinyASR's own training data contains the MUCS tutorials.
- With detection, a mixed sentence may go to the English model, which does badly on it (71.7% WER on `mucs`).

## Next steps

In this order:

1. Done: the recommended model at 4 bits fails, and only the 8-bit file stays published ([experiment 011](../experiments/011-four-bits.md)).
2. Done: the Hindi Vaani training set is prepared, with punctuation and spelling ([data.md](data.md#vaani)).
3. Done: two trials with Vaani, neither passes ([experiment 012](../experiments/012-vaani-trials.md)).
4. No full training with Vaani, because no trial passed. Done on 2027-01-02: two trials give the conversation and phone call clips we already have (362.7 h, [data.md](data.md#prepared-clips)) a larger share, and both pass ([experiment 014](../experiments/014-conversation-trials.md)). The full training with the shares of run `b` is done. Its average passes, and on 2027-01-02 the maintainer made it the recommended model. The public benchmarks are measured ([experiment 015](../experiments/015-conversation-full-training.md)). New conversation data comes after this.
5. Done: quantization-aware training gives a 4-bit file that passes, published as a smaller experimental file ([experiment 013](../experiments/013-four-bit-training.md)).
6. Done: a small 4-bit file of `015-conversation-full-half` passes, and replaces `013-four-bit-b` as the small file, as experimental ([experiment 016](../experiments/016-four-bit-conversation.md)).
7. Test on private conversations, when the maintainer has recordings.
