# 004. Are the baselines right?

Date: 2026-12-31. Status: done.

## Question

Can we trust the scores of [experiment 001](001-public-baselines.md) before we publish them?

## Setup

The saved runs of the Hindi model (`mucs.hi`, `fleurs-hi.hi`, `commonvoice-hi.hi`, `kathbath-hi.hi`) in `bench/data/runs/`, and the scorer in `bench/score.py`.

## Command

The analysis and check scripts were one-off and are not in the repository.

## Result

**1. The forgiving score rarely accepts a wrong word.** We read random samples of 60 accepted pairs for each set.

| Set | Pairs accepted across scripts | Pairs accepted as spelling variants |
|---|---|---|
| `mucs` | 1,096 (2.3% of words) | 438 (0.9%) |
| `fleurs-hi` | 196 (1.9%) | 180 (1.7%) |
| `kathbath-hi` | 319 (1.4%) | 611 (2.7%) |

- Nearly all cross-script pairs in the samples were the same word. The wrong ones seen (reference and output): `like` / `लिखे`, `h` / `है`, `machine` / `मशीनमें`, `ऐश` / `age`, `एमडीटी` / `mdd`, `remote` / `remotedata`.
- We saw no wrong pair in the spelling samples.

**2. The 117 empty `mucs` clips hold speech.**

- Median loudness is -21.6 dB, against -20.0 dB for the other clips.
- With 0.5 s of silence at both ends, 79 stay empty. At double loudness, 93 stay empty.
- Short clips are empty more often:

Most clips have a length in whole seconds (4,003 of 4,026). So the limits matter: each range includes its upper limit.

| Length (s) | up to 2 | over 2 to 3 | over 3 to 5 | over 5 to 8 | over 8 |
|---|---|---|---|---|---|
| Empty clips | 19 | 22 | 45 | 30 | 1 |
| Share of the clips of that length | 7.8% | 3.8% | 3.0% | 2.3% | 0.2% |

**3. `mucs` errors sit at the clip edges.** Forgiving score, clips of 5 or more words.

| Set | First word (errors per 100 clips) | Last word (errors per 100 clips) | Middle words (WER) | Clips at least half wrong |
|---|---|---|---|---|
| `mucs` | 26 | 35 | 11.7% | 7.5% |
| Other three Hindi sets | 11 to 13 | 7 to 11 | 6.8% to 8.3% | 0.5% to 1.2% |

The first and last word counts include words added before or after the reference.

- Likely cause, not proven: the clips are cut at the wrong time.
- Against it: the MUCS paper ([arXiv 2104.00235](https://arxiv.org/abs/2104.00235)) says that the blind-test transcripts were edited by hand to match the audio.

**4. The scorer agrees with an independent one.** We gave the same words to the `jiwer` library and compared the exact WER of all 12 runs. They differ by at most 0.002 points. Only `mucs` with `hi` differs at all (19.422% ours, 19.420% `jiwer`). Likely cause, not checked: `jiwer` cannot score a clip with an empty reference, so the check skipped it.

**5. Comparison with another model.** [Tara](https://huggingface.co/Trelis/tara) has 1.55 billion parameters. We took its published outputs from [TrelisResearch/tara](https://github.com/TrelisResearch/tara), commit `45eb68c`. The references are the same as ours for all 1,929 Kathbath, 1,727 Common Voice and 418 FLEURS clips.

| Score | Model | Kathbath | Common Voice | FLEURS |
|---|---|---|---|---|
| Tara's rules (their scorer gives their published numbers) | Tara | 9.34 | 12.51 | 10.47 |
| Tara's rules | TinyASR `hi` | 12.76 | 15.33 | 12.12 |
| Our exact | Tara | 9.34 | 12.44 | 10.52 |
| Our exact | TinyASR `hi` | 12.61 | 15.26 | 12.19 |
| Our forgiving | Tara | 6.75 | 9.18 | 7.24 |
| Our forgiving | TinyASR `hi` | 7.14 | 9.08 | 7.45 |

So on these sets, most of the exact gap between the two models is spelling and script choice. The forgiving score is our own, and it accepts a few wrong words.

**6. Our numbers differ from TinyASR's published ones, and no single rule explains it.** [TinyASR's benchmark page](https://dkaraush.github.io/tinyasr/benchmark.html) does not state its clips (at most 400 for each set) or its text rules. Its Common Voice is version 17, which may be another test set.

| Set | Published WER | Ours, exact | Ours, spelling variants equal, script not | Ours, forgiving |
|---|---|---|---|---|
| FLEURS | 10.37 | 12.19 | 10.40 | 7.45 |
| Common Voice | 10.83 | 15.26 | 13.35 | 9.08 |
| Kathbath | 11.40 | 12.61 | 10.07 | 7.14 |

Only FLEURS comes close. We score every clip of open copies of these sets.

**7. A repeat gives the same outputs.** We ran all 12 runs again with the code of commit `31d6071` on the same DGX Spark. `cmp` showed that every output file is byte for byte the same as in the first run.

## Conclusion

The scores are repeatable, and the exact word counting agrees with `jiwer`. The scores in [bench/README.md](../../bench/README.md#scores) stand unchanged.

Still unexplained:

- The text rules behind TinyASR's own numbers.
- Why `mucs` clips have so many errors at their edges.

## Lesson

To compare with other models, use the exact score. To judge mixed speech, use the forgiving score.

## Next step

Keep the analysis scripts in `bench/` if we need these numbers again.
