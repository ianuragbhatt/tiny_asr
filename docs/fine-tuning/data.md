# Training data

No set is chosen and no training data is prepared. This page lists candidates and rules.

## Rules

- **No test clip in training data.** Drop any training clip whose text appears in a [benchmark set](../../bench/README.md). Match on speaker too, where speaker IDs can be compared.
- Judge a model on audio from another source than its training data.
- Check the licence of each set before use. A published model needs data that allows it.
- Keep recordings and large files out of Git.
- Never train on the private meeting recordings.

## Format

The official `prepare_cuts.py` reads JSON lines with `audio` and `text`, and optionally `id`, `start` and `duration`. Audio is 16 kHz mono. A clip is 0.5 to 30 seconds by default. A data mix needs at least two files. Commands are in [training/README.md](../../training/README.md#use-your-own-data).

## Candidates

Gate and licence are from the Hugging Face API, read on 2026-12-31. "Gated" means that you accept terms before download. Audio quality was not checked.

| Set | Gated | Licence | Note |
|---|---|---|---|
| [ai4bharat/IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) | yes | CC BY 4.0 | Indian speech, mostly spontaneous. English words are in Devanagari in the sample that we read |
| [dianavdavidson/MUCS-Hinglish](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish) | no | CC BY 4.0 stated, but see the [MUCS conflict](../../bench/README.md#sets) | Tutorials. Close to the `mucs` test set |
| [ai4bharat/Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath) | yes | CC BY 4.0 | |
| [ai4bharat/Lahaja](https://huggingface.co/datasets/ai4bharat/Lahaja) | yes | MIT | Test split |
| [ai4bharat/Svarah](https://huggingface.co/datasets/ai4bharat/Svarah) | yes | none listed | |
| [ai4bharat/IndicCMix](https://huggingface.co/datasets/ai4bharat/IndicCMix) | yes | MIT | Another author left it out: its audio is synthetic English |
| [ARTPARK-IISc/Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani) | yes | CC BY 4.0 | The training set. The benchmark is another dataset, [Vaani-Benchmark-V1.0](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-Benchmark-V1.0). Never train on the benchmark, and check for shared clips |
| [google/fleurs](https://huggingface.co/datasets/google/fleurs) train | no | CC BY 4.0 | Small. Read speech |
| [edinburghcstr/ami](https://huggingface.co/datasets/edinburghcstr/ami) | no | CC BY 4.0 | English meetings, about 100 hours |

Also seen:

- [hindi-duplex-conversations-3k-hours](https://huggingface.co/datasets/latentvoice/hindi-duplex-conversations-3k-hours): two-speaker conversations, fully synthetic.
- [DISPLACE](https://arxiv.org/abs/2303.00830): far-field Indian code-mixed speech. We found no access terms.
- Ruled out: [HiACC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12329218/) (non-commercial), and ungated copies of gated sets that state no licence.

We searched for an open Hindi and English meeting corpus and found none. That does not show that none exists.

## Open problem: labels

English words can be in Latin letters or in Devanagari. MUCS uses mostly Latin, but not always. IndicVoices used Devanagari in the sample. The labels need one rule before training. The proposal is Latin letters, with a hand check of relabelled samples.
