# Benchmarks

This folder measures TinyASR on public speech. It is the only page with the public benchmark sets and their scores.

## Scripts

| File | What it does |
|---|---|
| `public.py` | Downloads the public sets, transcribes them and prints word error rates |
| `score.py` | Compares words of mixed Hindi and English text. Tests are in `tests/test_score.py` |
| `fleurs.py` | Small FLEURS checks: one language, conversations, language detection |
| `speakers.py` | Checks who is speaking. It needs Apple Silicon |

`fleurs.py` and `speakers.py` results are in [laptop/learnings.md](../laptop/learnings.md).

## Run

Run `./setup.sh` first. It builds the engine.

```sh
uv run python bench/public.py fetch            # all sets, about 3.1 GB
uv run python bench/public.py run mucs hi      # one set, one setting
uv run python bench/public.py score            # word error rates of every finished run
```

Sets: `mucs`, `fleurs-hi`, `commonvoice-hi`, `kathbath-hi`, `fleurs-en`, `vaani-hi`.

A setting is one language code, or codes with commas. With one code, that model hears everything. With `hi,en,ar`, the tool detects the language of each piece of speech.

Audio goes to `bench/data/`. Each run goes to `bench/data/runs/`, one JSON line per clip. Git ignores both.

## Sets

| Set | Content | Clips | Source on Hugging Face | Version | Licence on the dataset page |
|---|---|---|---|---|---|
| `mucs` | Hindi mixed with English, MUCS 2021 blind test | 4,026 | [dianavdavidson/mucs-hinglish-blindtest](https://huggingface.co/datasets/dianavdavidson/mucs-hinglish-blindtest) | `07274bd850f89cfcdb2bdec078f5ae7cdf1574ec` | CC BY 4.0 (disputed, see below) |
| `fleurs-hi` | Hindi, read | 418 | [Trelis/vistaar-hi-fleurs-test](https://huggingface.co/datasets/Trelis/vistaar-hi-fleurs-test) | `8909da3625cd12d04d9468764704b68b319c67a2` | CC BY 4.0 |
| `commonvoice-hi` | Hindi, read | 1,727 | [Trelis/vistaar-hi-commonvoice-test](https://huggingface.co/datasets/Trelis/vistaar-hi-commonvoice-test) | `f26e97dcfa1977b766b57aaf1c1cdbbc6821e1e3` | CC0 1.0 |
| `kathbath-hi` | Hindi | 1,929 | [Trelis/vistaar-hi-kathbath-test](https://huggingface.co/datasets/Trelis/vistaar-hi-kathbath-test) | `8176e7f6746a7293fec6c09a26bd70c662ac1945` | CC0 1.0 |
| `fleurs-en` | English, read, full test split | 647 | [google/fleurs](https://huggingface.co/datasets/google/fleurs) | `70bb2e84b976b7e960aa89f1c648e09c59f894dd` | CC BY 4.0 |
| `vaani-hi` | Hindi, spontaneous: people describe pictures | 5,050 | [ARTPARK-IISc/Vaani-Benchmark-V1.0](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-Benchmark-V1.0), `data/hindi` | `716314fa00dd92574290e050b6f0d1c5d5434f3c` | CC BY 4.0 (gated) |

Licences were read from the Hugging Face API on 2026-12-31.

**MUCS licence conflict.** The original publisher, [OpenSLR 104](https://www.openslr.org/104/), states CC BY-SA 4.0. The copy that we download states CC BY 4.0. We follow OpenSLR. It is not settled whether share-alike reaches a model trained on MUCS data. Our published models use CC BY-SA 4.0.

**Vaani.** `vaani-hi` has 10.9 h from 1,062 speakers in 102 districts. People describe pictures in their own words, often with noise. It is spontaneous speech, **not** a talk between people. It is not the `ARTPARK-IISc/Vaani` training set. Its terms are accepted. No whole text of it, from any of the three writers, is a label in the prepared MUCS, IndicVoices, SPRING-INX or AMI training clips (one-time check with the word rule of `score.py`). We did not train on Vaani data, so the published scores are not affected. The publisher calls the benchmark a separate collection, but `Vaani-transcription-part` holds some of its clips and speakers: 304 identical clips in its first 108 of 281 files. Our preparation leaves out the benchmark speakers and texts, which dropped 2,345 training clips of benchmark speakers. Pictures are shared, so after a training on Vaani this benchmark is less independent, see [the data page](../docs/fine-tuning/data.md#vaani).

The `vistaar-hi-*` sets are open copies of test sets from [Vistaar](https://arxiv.org/abs/2305.15386), the Hindi benchmark group of AI4Bharat.

## Scoring

- **Exact** ignores only case, punctuation and Unicode form.
- **Forgiving** also counts these as the same word: Hindi spelling variants, an English word written in Hindi letters, and a word written in two parts. MUCS 2021 calls this idea transliterated WER ([arXiv 2104.00235](https://arxiv.org/abs/2104.00235)).

For `vaani-hi`, three people wrote a text for each clip. Marks for English spelling, noise and breathing are removed, and the closest of the three texts counts. The publisher counts a word as wrong only if it is wrong in all three texts, so do not compare our numbers with its leaderboard. Its English words are in Hindi letters.

Always name the score that you quote.

## Scores

Shipped models, nothing fine-tuned, measured on a DGX Spark on 2026-12-31. WER is the share of words that are wrong, missed or added. Lower is better. `uv run python bench/public.py score` printed these numbers from the saved runs.

| Set | Setting | Words | Forgiving WER | Exact WER |
|---|---|---|---|---|
| `mucs` | `hi` | 47,214 | 14.9% | 19.4% |
| `mucs` | `hi,en,ar` | 47,214 | 15.2% | 19.8% |
| `mucs` | `en` | 47,214 | 71.7% | 83.9% |
| `fleurs-hi` | `hi` | 10,319 | 7.5% | 12.2% |
| `fleurs-hi` | `hi,en,ar` | 10,319 | 8.2% | 13.1% |
| `commonvoice-hi` | `hi` | 16,550 | 9.1% | 15.3% |
| `commonvoice-hi` | `hi,en,ar` | 16,550 | 11.2% | 18.0% |
| `kathbath-hi` | `hi` | 22,598 | 7.1% | 12.6% |
| `kathbath-hi` | `hi,en,ar` | 22,598 | 7.6% | 13.3% |
| `fleurs-en` | `en` | 14,509 | 6.8% | 7.4% |
| `fleurs-en` | `hi,en,ar` | 14,509 | 7.2% | 7.8% |
| `fleurs-en` | `hi` | 14,509 | 14.0% | 14.6% |
| `vaani-hi` | `hi` | 111,313 | 13.9% | 22.3% |

The `vaani-hi` row was measured on 2027-01-01.

The scores of the fine-tuned 4-bit file are on [experiment 013](../docs/experiments/013-four-bit-training.md#public-benchmarks).

[Experiment 001](../docs/experiments/001-public-baselines.md) says what these scores show. The scores of the fine-tuned trial models are on [experiment 007](../docs/experiments/007-first-trial.md#public-benchmarks), [experiment 009](../docs/experiments/009-fourth-trial.md#public-benchmarks) and [experiment 010](../docs/experiments/010-full-training.md#public-benchmarks).

## Limits

- No set is a meeting or a talk between people. None tests people who talk over each other or phone calls. Only `vaani-hi` often has noise.
- The forgiving score compares words in different scripts by their consonants. A few wrong words can pass.
- Our scorer is our own. Do not compare these numbers with published ones without a check of the text clean-up.
- MUCS is mostly software tutorials in the samples that we read, not conversation.
- We do not know if TinyASR was trained on any of this audio. NVIDIA lists FLEURS in the training data of its speech model.
- Never use a clip from these sets as training data.
