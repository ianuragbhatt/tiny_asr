# Rules for coding agents

This repository is about fine-tuning and measuring TinyASR for Hindi and Hindi-English meetings. `laptop/` only serves trying a model on a laptop. `bench/` imports its package, so a change in `laptop/src/` can change scores.

Read [CONTRIBUTING.md](CONTRIBUTING.md) first: it says how to set up, what to check, and where new files go. The current state and the next step are in [docs/fine-tuning/plan.md](docs/fine-tuning/plan.md).

- Clips from the sets in [bench/README.md](bench/README.md) never go into training data.
- Do not start a long training run, download a large data set or publish a model without the maintainer's yes.
- Each experiment gets a page in [docs/experiments/](docs/experiments/README.md) with its command and result, also when it fails.
- GPU work runs through `training/container.sh`. Do not install PyTorch or CUDA packages.
- Python uses `uv` only. Keep each file under 20,000 bytes.
