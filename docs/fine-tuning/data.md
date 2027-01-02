# Training data

The sets of the first mix are chosen. On 2026-12-31, all four are downloaded and prepared, and punctuation is in the labels. Vaani was added on 2027-01-01, see [Vaani](#vaani). The first [trial runs](../experiments/007-first-trial.md) used a part of the clips.

## Rules

- **No test clip in training data.** Drop any training clip whose text appears in a [benchmark set](../../bench/README.md). Match on speaker too, where speaker IDs can be compared.
- Judge a model on audio from another source than its training data.
- Check the licence of each set before use. A published model needs data that allows it.
- Write English words in Latin letters in every training label.
- From MUCS, drop every training clip whose text is equal to the text of a clip in the `mucs` blind test, see [below](#mucs-shares-text-with-the-blind-test).
- Keep recordings and large files out of Git.
- Never train on the private conversation recordings.

## Format

The official `prepare_cuts.py` reads JSON lines with `audio` and `text`, and optionally `id`, `start` and `duration`. Audio is 16 kHz mono. A clip is 0.5 to 30 seconds by default. A data mix needs at least two files. Commands are in [training/README.md](../../training/README.md#use-your-own-data).

## Chosen sets

| Set | Part | Licence |
|---|---|---|
| SPRING-INX Hindi | R1 and R2 | CC BY 4.0 |
| IndicVoices | `hindi/` | CC BY 4.0 |
| MUCS | all files in `data/` | CC BY-SA 4.0 |
| AMI | `ihm/` train and validation, not test | CC BY 4.0 |

Vaani was kept for later. On 2027-01-01 the maintainer approved its download: the Hindi part of `Vaani-transcription-part`, version `418f8f160c6effbb9fd15d3bf54c9d39508e81bc`. Status: prepared, with punctuation and spelling, see [Vaani](#vaani). Two trials used it and found no gain on conversation ([experiment 012](../experiments/012-vaani-trials.md)).

Get them from the main folder. Versions and sizes are in [fetch_data.py](../../training/fetch_data.py). The files go to `training/work/data/`, which Git ignores.

```sh
uv run python training/fetch_data.py
```

## Candidates

All facts were read on 2026-12-31. "Gated" means that you accept terms before download. The terms of IndicVoices and of the two Vaani sets are accepted. Hours and sizes come from the publisher or the file list.

| Set | Hindi or useful speech | Download | Gated | Licence |
|---|---|---|---|---|
| [SPRING-INX](https://asr.iitm.ac.in/dataset) Hindi (IIT Madras) | 509.6 h | 26.8 GB (R1), 13.8 GB (R2) | no | CC BY 4.0 |
| [ai4bharat/IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) | 445,160 training clips, hours not found | 49.8 GB | yes | CC BY 4.0 |
| [ARTPARK-IISc/Vaani-transcription-part](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part) | 1,003.78 h transcribed | 114.9 GB | yes | CC BY 4.0 |
| [dianavdavidson/MUCS-Hinglish](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish) | 89.86 h, 52,825 clips | 10 GB | no | CC BY-SA 4.0 ([OpenSLR 104](https://www.openslr.org/104/)), the copy states CC BY 4.0 |
| [edinburghcstr/ami](https://huggingface.co/datasets/edinburghcstr/ami) headset part `ihm/` | 108,502 training clips, English meetings | 15.2 GB | no | CC BY 4.0 |
| [ai4bharat/Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath) | not compared | not compared | yes | CC BY 4.0 (the card also puts CC0 on the packaging) |
| [ai4bharat/Lahaja](https://huggingface.co/datasets/ai4bharat/Lahaja) | test split | not compared | yes | MIT |
| [ai4bharat/Svarah](https://huggingface.co/datasets/ai4bharat/Svarah) | not compared | not compared | yes | none listed |
| [ai4bharat/IndicCMix](https://huggingface.co/datasets/ai4bharat/IndicCMix) | not compared | not compared | yes | MIT |
| [google/fleurs](https://huggingface.co/datasets/google/fleurs) train | small, read speech | not compared | no | CC BY 4.0 |

Notes:

- **SPRING-INX.** Monologues and conversations. The [paper](https://arxiv.org/abs/2310.14654) set a guideline that about 10% of the conversation speech is mixed with English, and says that 8 kHz audio was raised to 16 kHz. Three sample recordings are 16 kHz mono, one is a talk of two people. The [Tamil recipe](community.md#tamil-with-english) dropped about 25,000 broken clips.
- **IndicVoices.** Over all languages: 76% extempore, 15% conversation, 8% read (its card). The column `text` has English words in Devanagari. The column `unsanitized_normalized` also gives the English word in brackets.
- **Vaani.** Use the transcription part, not the main set. The benchmark is another dataset, [Vaani-Benchmark-V1.0](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-Benchmark-V1.0). Never train on it. The transcription part holds clips of the benchmark, see [Vaani](#vaani).
- **MUCS.** Tutorials, close to the `mucs` test set.
- **Kathbath.** Its test set is one of our benchmarks.
- **IndicCMix.** Another author left it out: its audio is synthetic English.

Also seen:

- [hindi-duplex-conversations-3k-hours](https://huggingface.co/datasets/latentvoice/hindi-duplex-conversations-3k-hours): two-speaker conversations, fully synthetic.
- [DISPLACE](https://arxiv.org/abs/2303.00830): far-field Indian code-mixed speech. We found no access terms.
- Ruled out: [sonexis-ai/hinglish-code-switched-conversations-v1](https://huggingface.co/datasets/sonexis-ai/hinglish-code-switched-conversations-v1) (CC BY-NC 4.0; our code and models allow commercial use), [HiACC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12329218/) (non-commercial), and ungated copies of gated sets that state no licence.

A search on 2027-01-02 found no open, large set of Hindi or Hindi-English conversation with human transcripts. That does not show that none exists. Facts are from data pages and a paper. No audio was played or downloaded.

- [SAIL](https://huggingface.co/datasets/LingoIITGN/SAIL): 1,000 h of Hindi, 8,184 two-person YouTube sessions, machine transcripts, CC BY 4.0, 346 GB. Its card says "we cannot verify that every uploader held rights to every part of a recording" and "Speakers did not individually consent to speech model training." Proposed, not decided: do not use it for a published model.
- [DISPLACE 2024](https://zenodo.org/records/14097187): real talk of 3 to 5 people, human transcripts, 1 h of labelled Hindi in dev. Zenodo says CC BY 4.0, but the text asks for a signed form. Better as a test set.
- [DISPLACE-M 2026](https://displace2026.github.io/): about 30 h of Hindi-English clinic talk, signed agreement, no redistribution.
- [EdAcc](https://huggingface.co/datasets/edinburghcstr/edacc): English calls between friends, 1,004 of 19,137 clips are Indian English, CC BY-SA 4.0.
- [Open Call Hindi](https://huggingface.co/datasets/packethush-ai/open-call-hindi-v1): 5.7 h of callers to a voice agent, CC BY 4.0.
- Ruled out: Gram Vaani (commercial use needs permission), KrishiVaani (no licence), CallCenterEN (non-commercial), latentvoice and IndicTalk (synthetic).

We searched for an open Hindi and English meeting corpus and found none. That does not show that none exists.

## Prepared clips

[prepare_data.py](../../training/prepare_data.py) holds the rules: no benchmark text, no speaker or recording in both parts, the label rule, 0.5 to 30 seconds, no silent audio. It writes `train.jsonl`, `dev.jsonl` and 16 kHz mono WAV files to `training/work/prepared/SET/`.

| Set | Train clips | Train hours | Dev clips | Dev hours | Hours before |
|---|---|---|---|---|---|
| MUCS | 45,899 | 83.26 | 2,814 | 4.92 | 97.57 |
| AMI | 85,969 | 75.45 | 10,708 | 8.73 | 77.89 |
| IndicVoices | 386,806 | 737.99 | 1,153 | 1.96 | 819.36 |
| SPRING-INX | 157,466 | 366.67 | 958 | 2.04 | 508.82 |
| Vaani, Hindi | 625,666 | 938.01 | 1,022 | 1.63 | 1,003.78 |

The last column counts all clips that went in. Clips and hours out were counted from the `jsonl` files. The last column and the drops below are from the run of the script.

Hours by kind of speech in `train.spelled.jsonl`, a one-time count with the kinds of [kinds.py](../../training/checks/kinds.py). The SPRING-INX letters for conversation and monologue are our reading.

| Set | Conversation | Extempore | Monologue | Read | Phone call |
|---|---|---|---|---|---|
| IndicVoices | 153.9 | 518.5 | | 65.6 | |
| SPRING-INX | 197.0 | | 140.6 | | 11.8 |

Conversation and phone calls are 362.7 h together.

Main drops in the training parts, in clips:

| Set | Benchmark text | Label rule | Under 0.5 s | Speaker or recording of the dev part |
|---|---|---|---|---|
| MUCS | 2,098 | 4,750 | 0 | 0 |
| AMI | 18 | 2 | 21,968 | 538 |
| IndicVoices | 2,051 | 16,960 | 17,616 | 21,671 |
| SPRING-INX | 135 | 2,517 | 541 | 0 |
| Vaani | 384 | 31,989 | 0 | 1,076 |

Vaani also drops 2,345 clips of benchmark speakers and 133 with text too long for the audio.

**SPRING-INX** has its own reader, [prepare_spring.py](../../training/prepare_spring.py). The counts are from `training/work/spring-test/prepare2.log`. The archives stay in `training/work/data/spring/`, and the script unpacks them again.

- Release R2 mostly repeats R1 under other names. 58,455 clips were dropped as copies. So the set gives about 369 hours, not the 509.6 hours of its publisher.
- Other drops in train: 7 longer than 30 s, 49 with text too long for the audio, 1 silent.
- 96.0 of the 368.7 hours are 8 kHz speech (field `band`). They are kept, because calls sound like that.
- Label against the published model, on a sample of 6,188 clips before the last label fixes: pooled error rate 25.3% (`training/work/spring-test/`).
- Clear misspellings are corrected, hesitations are left out of the labels, and clips where "may" is probably a misspelled Hindi word are dropped (in the "label rule" count).
- A filter drops clips whose label lacks speech: 4 or more words in a row that the published model hears. The result is in `*.filtered.jsonl`. SPRING-INX train goes from 157,466 to 151,749 clips (366.67 to 349.44 h), and dev from 958 to 926 (2.04 to 1.96 h). The trial mix uses the same filter for MUCS: train goes from 45,899 to 42,884 clips (83.26 to 76.56 h), and dev from 2,814 to 2,516 (4.92 to 4.35 h).

Known limits:

- SPRING-INX names no speakers, so a speaker can be in both parts. The text has many misspellings.
- A MUCS narrator can be in train, dev and the blind test, because the ids name tutorials and not people.
- The IndicVoices dev part takes one in five speakers of its `valid` files, because 512 of 514 of them also train.
- In some MUCS tutorials the text belongs to a neighbouring clip. Punctuation marked a clip `end only` when the published model heard fewer than half of its words: 346 of 2,814 dev clips (0.67 of 4.92 h) and 3,424 of 45,899 train clips (5.97 of 83.26 h), in the field `marks` of `*.marked.jsonl`. Some of these clips are only hard. In a check of the dev part, 73 of the 346 fit a neighbour's audio clearly better (2 of 300 other clips). The trials leave out the `end only` clips of MUCS.
- The MUCS benchmark does not have this fault. A one-time check of `bench/data/runs/mucs.hi.jsonl` with `bench/score.py` found 1 of 314 badly scored clips whose text fits a neighbour better, and without it the forgiving rate stays at 14.9%.
- The trials use a part of the data: half of IndicVoices train and a random part of SPRING-INX. The mix is on [experiment 007](../experiments/007-first-trial.md). SPRING-INX keeps its `end only` clips.
- No clip was listened to.
- A training on Vaani makes the Vaani benchmark less independent than now, see [Vaani](#vaani).

## Vaani

Free picture descriptions by one speaker, **not** conversation. Some clips are Garhwali or Bhojpuri. All 281 files (108 GB) are downloaded and prepared (`training/work/logs/prepare-vaani.log`). Status: prepared, with punctuation and spelling. Two trials used it and found no gain on conversation ([experiment 012](../experiments/012-vaani-trials.md)).

- Train: 661,593 clips and 1,003.78 h go in. 625,666 clips and 938.01 h come out, from 62,603 speakers.
- Dev: 1,022 clips, 1.63 h, 118 speakers.
- Checked on the result: no benchmark speaker, benchmark text or benchmark file name, no speaker in both parts and no double id.
- English words are about 11% of the words in the labels (two random samples of 20,000 clips: 10.8% and 11.0%).
- The prepared set takes 103 GB.

**Punctuation and spelling**, done on 2027-01-01 with [punctuate.py](../../training/punctuate.py) and [respell.py](../../training/respell.py). The files are `train.marked.jsonl`, `train.spelled.jsonl` and `dev.marked.jsonl`.

| | Train | Dev |
|---|---|---|
| Marks copied | 619,529 | 1,009 |
| Only a full stop at the end | 6,137 (0.98%) | 13 |

- The punctuation changed no label word and no other field, and every label ends with `.` or `?`. In train, 249,946 labels have a comma, 71 end with `?`, and in 177 clips the model wrote nothing.
- Spelling changed 412,709 of 9,719,442 words in train (4.25%), most often `यहां` to `यहाँ`, `है` to `हैं` and `नजर` to `नज़र`.
- The mean clip is 5.4 s.

One-time checks of the quality:

- In 2,496 clips (0.40%) the label lacks 4 or more words in a row that the published model hears (`lacks_speech` in `prepare_spring.py`).
- Forgiving difference between label and published model, on 4,000 random clips: Vaani 12.0%, IndicVoices 16.3%, MUCS 16.1%. This is agreement with the model, not an error rate.
- **Some labels stop before the last spoken word.** For example, the label has `लिखा हुआ` and the model hears `लिखा हुआ है`. Of 20,000 random clips of each set, those with copied marks were compared (18,459 to 19,798). The published model has more words at the end in 10.3% of Vaani, 9.3% of MUCS, 8.3% of SPRING-INX and 5.1% of IndicVoices. In Vaani the extra word is mostly `है` or `हैं`. No clip was listened to. The word may be cut off in the audio, or the annotator left it out, or the model adds it.
- For the [trials of experiment 012](../experiments/012-vaani-trials.md), [drop_early.py](../../training/drop_early.py) leaves both kinds out and writes `train.complete.jsonl`: 559,944 clips, 829.94 h. It drops 64,901 clips (106.36 h) whose label stops early, and 821 clips (1.71 h) with speech that is not in the text.

**Overlap with the benchmark.** The publisher calls the benchmark a separate collection. That is not so for `Vaani-transcription-part`. In its first 108 of 281 files, 304 of the 5,050 benchmark clips are the same clips (12 of them compared by their audio). In all files, 2,345 training clips belonged to benchmark speakers and were dropped.

- [prepare_data.py](../../training/prepare_data.py) leaves out every speaker and every text of the benchmark, in train and dev. The speaker is a code in the audio file name.
- Pictures are shared and stay. Other people describe some of the same pictures. So after a training on Vaani, the Vaani benchmark is less independent than now.
- No model so far was trained on Vaani, so the published scores stay valid.

**Label rules** ([labels_vaani.py](../../training/labels_vaani.py), [tests](../../tests/test_labels_vaani.py)):

- A clip with unintelligible or inaudible speech is dropped.
- Noise marks, hesitations and single letters of a cut word are removed.
- An English word that the annotator marked is written in Latin letters, as in the other sets. A usual spelling that the annotator gave replaces the spoken one when the two are alike.
- Then [labels.py](../../training/labels.py) applies, and can drop the clip.

## MUCS shares text with the blind test

185 of the 4,026 blind test clips (4.6%) have a text that is also in the MUCS training clips. 125 of them have six words or more. The texts were compared after `words()` of [bench/score.py](../../bench/score.py). Speakers were not compared. The script drops 2,098 training clips for benchmark text, because it also compares the text after the label rule.

## Share-alike

[Creative Commons](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/) says that a publicly shared model that follows the share-alike condition uses the same licence as the original works. They call their reading of this condition cautious. Whether the law requires it is not settled. It matters for MUCS. So our published models use CC BY-SA 4.0 (decided on 2026-12-31, see the [plan](plan.md#decided)). The code stays Apache 2.0.

## Labels

English words can be in Latin letters or in Devanagari. In the MUCS training text, 25.3% of the words are in Latin letters, and 84.1% of the clips use both scripts. The rule is Latin letters (decided on 2026-12-31).

[labels.py](../../training/labels.py) applies it.

- Hindi words are in Devanagari, English words in lowercase Latin letters.
- It removes punctuation. The model must keep writing it (decided on 2026-12-31). [punctuate.py](../../training/punctuate.py) copies the marks of the published model into the labels ([experiment 006](../experiments/006-punctuation.md)). It ran on the train and dev parts of MUCS, AMI, IndicVoices, SPRING-INX and Vaani. It writes `PART.marked.jsonl` beside each input (decided on 2026-12-31, `.` as the full stop, English in lowercase).
- A clip whose text cannot be trusted is dropped. On 2026-12-31 this was 8.99% of the 52,825 MUCS training clips and 4.00% of the 445,160 IndicVoices training clips (`to_label()` run on each transcript).
- [respell.py](../../training/respell.py) then takes the spelling of the published model where only confusable signs differ, and writes `train.spelled.jsonl` ([experiment 008](../experiments/008-label-spelling.md)). [Experiment 009](../experiments/009-fourth-trial.md) trained on them and found little effect. It ran on the train parts of MUCS, IndicVoices, SPRING-INX and Vaani, and not on AMI.
- Known limit: some English words stay in Devanagari.
- For IndicVoices it reads `unsanitized_normalized`, such as `टाइम [time]`. For all sets it also uses the word lists `training/labels_*.txt`.

The training text has almost no sentence marks. In the first row group of one training file of each set, the count of clips with any of `. , ? ! । ; :` was 0.0% for IndicVoices, 2.0% for MUCS (colons and semicolons) and 3.0% for AMI.
