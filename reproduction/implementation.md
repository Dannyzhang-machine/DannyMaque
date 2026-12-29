# Reproduction details

## Simulator and checkpoint identifiers (S1.1–S1.2)

The simulator builds on [libriichi in Mortal](https://github.com/Equim-chan/Mortal/commit/0cff2b52982b). The seed, key, hand number and repeat count identify a wall. The [record manifest](record_sources.json) specifies the original game archives.

| Table S3 | External checkpoint | SHA-256 |
|---|---|---|
| M-DQN | Yuchen1457/mortal-582500 | `738e0d6e3c0ce9671629554ad39abd147d2ffbac676e80b194c83f2acc0fea20` |
| M-CQL | haor/Mortal-S42 | `e5f6955b6f19007fd65315e53291b36994493046bc118b991b959e9dc596d660` |
| M-Deep | model_v4_20240308_best_min.pth | `0a88ddad649804d085491b5397d895f596b0e55f30632c549ea145bb44786563` |
| M-Unseen | VoidShine/mortal-298k | `bfb3a6c072aa0bfd4171a9cdc77cb6c02ae42cde920843f9e5784394f23447d8` |

The digests identify the external files used in the experiments. No external weights are bundled here.

## Reader inputs and tuning (S1.4–S1.5)

The following row ranges in the Mortal v4 observation use zero-based indexing and exclude the right endpoint.

| Rows | Information masked for L0 |
|---|---|
| [35, 717) | Ordered discard histories |
| [723, 751) | Unordered per-player discard summaries |
| [836, 845) | Most recent tiles discarded from the opponents' hands |
| [845, 854) | Tiles discarded to declare riichi |

The unordered reader restores [723, 751). L1 and the personalized readers use the full observation. Attacking values are recovered from the simulator's normalized value and scale channels.

The search over risk weights for the open-hand comparison with L1 gave the following means on the 134 validation positions in S1.5.

| Risk weight | 0.5 | 0.8 | 1.0 | 1.3 | 1.7 | 2.2 |
|---|---|---|---|---|---|---|
| Mean standard payoff | 0.0255 | 0.0382 | 0.0367 | 0.0440 | 0.0344 | 0.0312 |

## Plots and evaluation

- Figure 3a jitters turns and randomizes vertical positions within each outline. The logarithmic shading clips absolute point changes at 1,000 and 16,000 points.
- S2.2 (B.2 in the combined manuscript) uses [40 block means at each of 20 checkpoints](monitoring.json). The [reproduction script](monitoring.py) computes the means and intervals. See [experiment settings](experiment-settings.md) for the schedule, reference setup and selection criteria.
- Figure 4a transforms a cell percentage p by log(1 + p/0.4). In Figure 4b the tick rows show every third initial estimate from the first split, with shared walls above and separate walls below.
- S3.4 uses NumPy’s default random generator with seed 20261212 for the 200 five-fold partitions.
- S4.2 uses seed 2026120501 to draw the mixed lineups. The first draw met the coverage thresholds. S4.3 uses seed 20261213 to resample walls for the eight homogeneous trios.
- S6.3 resolves grid ties in lexicographic order (r, o, c, b), varying b fastest. In S6.5 the unmodified rules reproduced the results on the first 100 walls for the final paired policy against M-CQL.

## Lean declarations for Table S27

Use Lean 4.19.0 with Mathlib v4.19.0. The [README](README.md) gives the commands for checking the proofs.

| Section | Source | Declarations |
|---|---|---|
| S5.1 | Curve.lean, Scale.lean | three_in_one, additive_iff, order_not_additive, best_not_order |
| S5.2 | Reach.lean | vertical_iff_rated |
| S5.3 | Scale.lean | swap_loss |
| S5.5 | Branching.lean | one_sweep, after_sweeps |
| S6.6 | Idle.lean | still_equilibrium, idle |
