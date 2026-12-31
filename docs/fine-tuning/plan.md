# Plan

The order of work. Steps and design points are proposals unless this page says that they are decided.

## Seven steps (proposed)

| Step | Work | Done when | State |
|---|---|---|---|
| 1 | Finish the training setup | A short run trains, saves and exports | Done ([005](../experiments/005-training-setup.md)). A setup in an empty folder is not proven |
| 2 | Docs and experiment log | A new developer can follow them | Done |
| 3 | Choose training speech and check licences | Each set has a licence that allows publishing | Not started |
| 4 | Prepare the speech | No test clip is in it | Not started |
| 5 | Small trials, one per DGX Spark | One setting beats the baselines | Not started |
| 6 | Full training | Starts after approval | Not started |
| 7 | Final public and private tests, then publish | The model passes the marks below | Not started |

## Decided

- Publish the model and measure it on official public benchmarks.
- The project is completely open source.
- The licence is [Apache 2.0](../../LICENSE) (decided 2026-12-31). Data sets keep their own licences.
- A private check with a few real meetings, recorded with everyone's agreement. These recordings are never used for training and never published.

## Design (proposed, not confirmed)

- Train only the Hindi package (`hi-mr-ur`), mostly on Hindi and mixed speech with a small share of English, all under the code `hi`.
- Keep the English package and language detection. Drop the English package only if the new model is as good on English.
- Write Hindi in Devanagari and English words in Latin letters.
- Arabic keeps its own model and is not part of this work.

Rejected: the `en-es-it-pt` package with all text in Latin letters. It loses Hindi script.

## Pass marks (proposed)

Forgiving score, see [bench/README.md](../../bench/README.md#scoring).

- **Trials (step 5).**
  - Mixed speech (`mucs`, `hi`) clearly below 14.9%.
  - Each Hindi set no worse than its baseline.
  - English through the Hindi model (`fleurs-en`, `hi`) no worse than 14.0%.
  - Far fewer than 117 empty clips on `mucs`.
- **Release (step 7).** WER on the private meetings at least 15% lower (relative) than the shipped model, and the public marks above hold.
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
- Training labels may not agree on the script of English words.
- Share-alike licences may reach the trained model.
- We do not know if TinyASR's own training data contains the MUCS tutorials.
- With detection, a mixed sentence may go to the English model, which does badly on it (71.7% WER on `mucs`).

## Open decisions

1. Train the Hindi package only, and keep the English one?
2. English words in Latin letters, or either script?
3. Arabic unchanged?
4. May MUCS training data be used, given the share-alike question?
5. Accept the terms of the gated datasets (IndicVoices, Vaani)?
