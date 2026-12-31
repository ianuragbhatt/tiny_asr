# Base model, trainer and export

Source: the files of [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR/tree/main), read on 2026-12-31. The official steps are in its [training README](https://huggingface.co/TelegramMessenger/TinyASR/blob/main/train/README.md).

## The Hindi model, `hi-mr-ur`

- A Zipformer with a TDT decoder. 63,053,052 parameters in the trainer.
- Five language codes, in this order: `hi`, `hi_deva`, `mr`, `mr_deva`, `ur`. Do not reorder them.
- The five codes share one block of 1,536 text pieces. With 32 shared pieces, the checkpoint vocabulary is 1,568. The shipped `config.json` shows 7,712, which is the layout of the runtime file.
- 849 of the 1,536 pieces contain Devanagari and 224 contain Latin letters. So the model can write both scripts.
- Only a dequantized float checkpoint ships. The original precision cannot be recovered. Parts that exist only for training start new, so train with `--partial-init`.

## Which trainer

Use `zapformer_v10/train.py` with `use-zapformer` 0, which builds a Zipformer. The name looks wrong, but it is the one that fits:

- The checkpoint has a language tensor, `lang_dec`. `zipformer_v9a` has no option for it and would skip it without an error.
- `zipformer_v9a` also expects a language `en`.

Match the trainer to the tensor names of the checkpoint, not to the name of the architecture.

The unchanged `recipes/zipformer_tdt.json` sets `tokenizer_size` 1024, and this model needs 1536. Our settings are in `training/recipe.json`.

## Behaviour to know

- Partial loading takes only tensors with the same name and shape. The rest start new. Check the log line `N/M tensors loaded` in each run.
- `run.py --partial-init` starts a new run. It does not resume the optimizer state, and it refuses a folder that is not empty.

## Export

Use `support/export_tzf2.py`. It writes the TZF6 format for Hindi. The pinned engine reads TZF1 to TZF7. `training/export.py` exported the untrained weights and a test checkpoint. The engine loads both, see [experiment 005](../experiments/005-training-setup.md).

The defaults of the official scripts point at the Zapformer recipe and exporter, so set both yourself.

## Known bugs upstream

An [open pull request](https://huggingface.co/TelegramMessenger/TinyASR/discussions/1) fixes three crashes. The files that we read had all three:

1. `export_tzf_zapformer.py` imports a function that `model_io.py` does not define.
2. `support/export_tzf.py` lacks `import os`. `export_tzf2.py` imports it, so our export is affected.
3. `zipformer_v9a/train.py` lacks `import os`.
