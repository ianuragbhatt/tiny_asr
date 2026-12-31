# Experiments

Each experiment or training run has one page. Failures count as much as successes. Do not delete a result. If it was wrong, add a dated correction beside it.

| No. | Date | Experiment | Result |
|---|---|---|---|
| [001](001-public-baselines.md) | 2026-12-31 | Shipped models on public benchmarks | Baselines recorded |
| [002](002-spark-build.md) | 2026-12-31 | Build the training stack on a DGX Spark | Worked after fixes, by hand |
| [003](003-smoke-training.md) | 2026-12-31 | Short training run on tiny data | Steps run. Learning not shown |

## Page template

Copy this to `NNN-short-name.md` and add a row above.

```markdown
# NNN. Title

Date: YYYY-MM-DD. Status: done, failed or stopped.

## Question
## Setup
Machine, code commit, model version, data.
## Command
## Result
Each number with the command or file that makes it.
## What went wrong
Symptom, cause, fix.
## Lesson
## Next step
```
