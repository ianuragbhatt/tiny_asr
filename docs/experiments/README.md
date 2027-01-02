# Experiments

Each experiment or training run has one page. Failures count as much as successes. Do not delete a result. If it was wrong, add a dated correction beside it.

| No. | Date | Experiment | Result |
|---|---|---|---|
| [001](001-public-baselines.md) | 2026-12-31 | Shipped models on public benchmarks | Baselines recorded |
| [002](002-spark-build.md) | 2026-12-31 | Build the training stack on a DGX Spark | Worked after fixes, by hand |
| [003](003-smoke-training.md) | 2026-12-31 | Short training run on tiny data | Steps run. Learning not shown |
| [004](004-baseline-validation.md) | 2026-12-31 | Are the baselines right? | Scores are repeatable. Word counting is correct |
| [005](005-training-setup.md) | 2026-12-31 | Training setup from end to end | Done. Trains, saves, exports and runs in `stt`. No improvement shown |
| [006](006-punctuation.md) | 2026-12-31 | Punctuation for the training labels | Works by eye. Done on the full data |
| [007](007-first-trial.md) | 2026-12-31 | First trial runs | Done. No run passes the rule |
| [008](008-label-spelling.md) | 2027-01-01 | Spelling fix for the training labels | Files made. Little effect on a trial |
| [009](009-fourth-trial.md) | 2027-01-01 | Fourth trial: repaired labels, then averaging | Done. The average passes the rule, the run alone does not |
| [010](010-full-training.md) | 2027-01-01 | Full training | Done. The planned average was recommended for mixed Hindi-English speech until 2027-01-02 |
| [011](011-four-bits.md) | 2027-01-01 | The recommended model at 4 bits | Failed. Not published |
| [012](012-vaani-trials.md) | 2027-01-02 | Two trials with Vaani | Done. Neither passes |
| [013](013-four-bit-training.md) | 2027-01-02 | Training for a 4-bit file | Passes. The small file until experiment 016 |
| [014](014-conversation-trials.md) | 2027-01-02 | Two trials with more conversation | Both pass |
| [015](015-conversation-full-training.md) | 2027-01-02 | Full training with more conversation | Passes. Recommended since 2027-01-02 |
| [016](016-four-bit-conversation.md) | 2027-01-02 | A 4-bit file of the recommended model | Passes. Small experimental file |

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
## Retro
What we expected and what happened. What cost time. What the next run changes, and why.
## Next step
```
