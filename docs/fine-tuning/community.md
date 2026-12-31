# Community recipes

Recipes that other people published. The claims are the authors'. We did not run their recipes. Fixes 2 and 3 are close to fixes that we needed, see [experiment 002](../experiments/002-spark-build.md) and [003](../experiments/003-smoke-training.md).

## Romanised Hinglish and Telugu

Source: [model page](https://huggingface.co/Hithere07/vani-tinyasr-en-hi-te-roman).

- **Base:** `en-es-it-pt` (original float weights), `zipformer_v9a` with TDT. All audio tagged `en`. All text in Latin letters.
- **Data:** 70,901 clips, 138.63 hours, 16 kHz, 0.7 to 22 s. MUCS-Hinglish (62.84 h), two Telugu sets, FLEURS. 800 clips held out.
- **Float fine-tune:** steps 1000 to 8000, cooldown 2000, `lr_scale` 0.30, `max_duration` 700, bf16, save every 500, SpecAugment.
- **Averaging:** checkpoints 6500, 7000, 7500, 8000.
- **QAT:** steps 8000 to 9500, `lr_scale` 0.105, decoder and joiner frozen.
- **Export:** `export_tzf2.py` with the end-of-utterance head, `chunk=16`, then `gzip -9 -n`.
- **Cost:** one A100 40 GB, peak 31.2 GiB, about $4.52.
- **Result:** held-out loss 0.2511 at batch 3000, 0.2258 after averaging and quantization. No WER published.
- **Stack:** Python 3.12.3, torch 2.5.1 (CUDA 12.4), k2 1.24.4.dev20250208, lhotse 2.0.1, numba 0.68.1.

The seven environment fixes:

1. Add the venv's `nvidia/nvtx/lib` folder to `/etc/ld.so.conf.d/` and run `ldconfig`, so `k2` finds `libnvToolsExt.so.1`.
2. In `gpu_rnnt_kernel.py`, replace the two-argument `min` and `max` calls (3 places) with `if` branches. numba 0.68.1 rejects them.
3. In icefall `checkpoint.py`, return `None` when `sampler.state_dict()` raises `RuntimeError` (lhotse 2.0.1).
4. Add `import os` to `zipformer_v9a/train.py` and `support/export_tzf.py`.
5. In `train/checkpoint.py`, change `weights_only=True` to `False` (PyTorch 2.5 and later).
6. Install `kaldialign`, `dill`, `pyyaml`, `pypinyin`, `typeguard`, `num2words`, `pycantonese`.
7. With `datasets` 5.x, decode audio with `Audio(decode=False)` and `soundfile`.

Caution on fix 5 (our reasoning): `weights_only=False` lets a checkpoint run code. Use it only on files we made.

## Tamil with English

Source: [model page](https://huggingface.co/brightdesk-solutions/tinyasr-tamil-finetune).

- **Base:** `ta-te-kn-ml` (Zapformer). English words written in Latin letters.
- **Training:** several stages, about 99,000 steps. MUSAN noise, speed 0.9 to 1.1, SpecAugment. The last stage added room echo (20%) and phone or codec compression (15%).
- **Data:** IndicVoices about 60% of the mix, plus read, news and spontaneous sets. About 25,000 broken SPRING-INX clips were filtered out first.
- **Release:** an average of two runs, 30% and 70%.
- **Not stated:** GPU, learning rate, hours of audio.

| Test set (WER %) | Original | Fine-tuned |
|---|---|---|
| IndicVoices, conversation | 61.5 | 29.4 |
| Vaani noise, spontaneous | 65.1 | 33.2 |
| FLEURS, formal read | 25.7 | 27.8 |
| Common Voice, read | 30.5 | 32.4 |

The author warns that the reference style favours their model, and that one other score (SPRING-INX) is optimistic.
