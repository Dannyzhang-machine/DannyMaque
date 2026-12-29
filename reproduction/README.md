# Reproducing the results

[Reference setup, hyperparameters and seeds](experiment-settings.md) · [Implementation details](implementation.md) · [Software citation](../CITATION.cff)

Run the commands below from the repository root. The numerical checks use saved results and work on a CPU. They do not require the Mahjong engine, human replays or any checkpoints. The analysis environment used Python 3.12.13. Install the pinned dependencies in a fresh environment.

~~~bash
python -m pip install -r reproduction/requirements.txt
python reproduction/analysis/tournament.py --bootstrap
~~~

## Table 2 and the 39-policy round robin

Each row of [tournament.npz](analysis/tournament.npz) is one simulated wall. The four policy IDs identify the initial seating. The four rotations in the places array are aligned to that seating. The file also contains aggregate numbers of hands, wins and deal-ins for each policy. It contains no recorded human games. Use the script without `--bootstrap` to skip the 200 Poisson resamples for the Elo intervals.

| Check | Expected result |
|---|---|
| Matches, walls and distinct policy pairs | 1,316,016 matches, 329,004 walls and 741 pairs |
| Mean place of the imitation, match-trained and paired policies | 2.507, 2.472 and 2.458 |
| Improvement from match training to paired training | 0.01449147 places using unrounded means |
| Residual SD and RMS sampling error for the pooled fit | 0.403 and 0.415 percentage points |

In these files, pi0 is the imitation policy, rl_v1 is the match-trained policy and it240 is the policy trained on paired continuations after rl_v1. L-3 through L+3 denote runs from imitation under different scoring rules. L0b repeats standard scoring with a second seed. The [implementation notes](implementation.md) identify the four external policies and list their checkpoint hashes, observation masks, random seeds and Lean declarations. The [v2.1 models](../models/README.md) come from separate training runs.

## Match-training plateau (B.2 / S2.2)

Run `python reproduction/monitoring.py` from the repository root. This reads the saved block means for all 20 checkpoints. The last ten evaluations average 0.002625 places worse than the first ten. See [experiment settings](experiment-settings.md) for the evaluation schedule and input format.

## Further numerical checks

~~~bash
python reproduction/analysis/contrasts.py
python reproduction/analysis/lineup_margins.py
python reproduction/analysis/close_moves.py
python reproduction/analysis/doubling.py
python reproduction/figures/src/prepare_journal.py
~~~

| Script | Result |
|---|---|
| [contrasts.py](analysis/contrasts.py) | Reader changes in S3.3, comparisons across trios in S4 and selected checks in S6 |
| [lineup_margins.py](analysis/lineup_margins.py) | Table S24. The all-stage margin narrows by 0.033736 places. |
| [close_moves.py](analysis/close_moves.py) | Table S26. The mean correlation is 0.97906. The close-pair check using all distinct held-out wall pairs gives 0.92548. |
| [doubling.py](analysis/doubling.py) | Exact private-dice comparisons and cycle counts in S6.3 |
| [prepare_journal.py](figures/src/prepare_journal.py) | Checks on saved measurements for S3, S4 and S6 |

## Numerical figures

The following commands draw Figures S1 and S3, S2, then 3 through 6. The scripts write output under [figures](figures/). They use Arial where available. Substituted fonts can change label spacing. Figures 1 and 2 are illustrations in the article.

~~~bash
python reproduction/figures/src/draw_journal.py calibration comparisons
python reproduction/figures/partA_review/phase/with_samples/draw_samples.py
python reproduction/figures/partA/draw.py en
python reproduction/figures/partB/draw.py en
python reproduction/figures/partD/draw_push.py en
python reproduction/figures/partE/draw.py en
~~~

## Proofs and input records

The formal proofs are in [Reach](../theory/Reach.lean), [Curve](../theory/Curve.lean), [Scale](../theory/Scale.lean), [Idle](../theory/Idle.lean) and [Branching](../theory/Branching.lean). Use Lean 4.19.0 and a built Mathlib v4.19.0 checkout. On Linux or Git Bash, set MATHLIB to the checkout path and run the following to check all eight files, including the three exploratory files.

~~~bash
bash theory/check.sh
~~~

The [record manifest](record_sources.json) identifies the five upstream archives by revision, filename, size and SHA-256 digest. Access is subject to the providers’ terms. No individual game logs are included. The optional --refresh modes and historical scripts in [data_summaries](data_summaries/) and [policy-order analyses](../docs/reports/20261217-policy-order/) require original run archives. For training, see [the training guide](../docs/training.md) and [experiment index](../explanation/README.md).

We release our research code and our own experimental data under [GNU AGPL-3.0-or-later](../LICENSE). This includes the individual simulated match outcomes in [tournament.npz](analysis/tournament.npz), the checkpoint block means in [monitoring.json](monitoring.json) and the numerical summaries we generated. These materials may be used for replication and other research under that license.

Third-party game records remain subject to the providers’ terms. The paper, model checkpoints and third-party components retain their own terms.
