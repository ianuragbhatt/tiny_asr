# 002. Build the training stack on a DGX Spark

Date: 2026-12-31. Status: done by hand. The setup script was not run to the end.

## Question

Can the official TinyASR training scripts run on a DGX Spark (GB10, aarch64, driver 580.178.04, CUDA 13.0)?

## Setup

NVIDIA's image `nvcr.io/nvidia/vllm:26.10-py3`, with torch 2.15.0a0 and CUDA toolkit 13.4. A `uv` environment on top of the image packages.

## Command

These were one-off trial builds. The steps are now in `training/setup.sh`, see [training/README.md](../../training/README.md).

## Result and what went wrong

**k2, the training loss library.** PyPI and the k2 download pages had no CUDA build for aarch64, so we built commit `1e5678e` from source.

| No. | Problem | Fix |
|---|---|---|
| 1 | k2 CMake does not handle the GPU architecture `sm_121` ([k2 issue 1359](https://github.com/k2-fsa/k2/issues/1359)) | `training/patches/k2-gb10.patch` |
| 2 | `nvtx3/nvToolsExt.h` not found | Tried `-DK2_ENABLE_NVTX=OFF` |
| 3 | Same header still missing: `cub.h` includes it anyway | Add the headers from [NVIDIA/NVTX](https://github.com/NVIDIA/NVTX) `aeda87d` to `CPLUS_INCLUDE_PATH` |
| 4 | The library built. Packaging failed: CMake found no target `torch_cuda` | No wheel. Put the build folder on `PYTHONPATH` |

**numba and the driver.** The loss has a numba GPU kernel.

- `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`: the image's compiler library (CUDA 13.4) made code that the older driver refused. Fix: the package `nvidia-nvvm==13.0.88` and a `CUDA_HOME` folder that links to it.
- `libnvvm.so: cannot open shared object file`: numba needs the link name `libnvvm.so.4`.
- `Signature mismatch` in the kernel: numba 0.68 rejects the two-argument `min` and `max` calls. `training/patches/tinyasr-train.patch` replaces them with `if` branches.

**cuDNN.** Training stopped in `backward()` with `CUDNN_STATUS_NOT_SUPPORTED_SUBLIBRARY_UNAVAILABLE`. The patch turns cuDNN off in the trainer.

**Is it correct with cuDNN off?** We compared GPU with CPU, using earlier versions of the check scripts. **2026-12-31, later:** the current scripts measured them again, see [experiment 005](005-training-setup.md).

- With cuDNN on, a 3x3 2D convolution failed. A 7x7 depthwise convolution and an LSTM passed.
- **Correction, 2026-12-31.** The current `checks/cudnn.py` shows that the LSTM fails with cuDNN on. [Experiment 005](005-training-setup.md) has the full results.
- With cuDNN off, single operations agreed to 6e-7 or better (relative).
- Model outputs on one clip agreed to 6.7e-6 (largest absolute difference).
- Encoder gradients agreed to 0.0019 (relative, all gradients together) with random draws fixed. 32-bit floats only. bf16, which training uses, was not compared.

A first gradient comparison differed by a median of 0.146. The cause was not the GPU: the trainer draws random numbers, and two CPU runs with different seeds differ as much.

## Lesson

- Before you blame the hardware, compare the CPU with itself under two seeds.
- A failed packaging step can still leave a usable build.

## Next step

Run `training/setup.sh` to the end, then `checks/cudnn.py`, `checks/convcheck.py` and `checks/shadowed.py`.

**Done on 2026-12-31**, see [experiment 005](005-training-setup.md).
