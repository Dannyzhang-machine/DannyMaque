# Training experiments

The main entry points are [train](../train/README.md), [value models](../utils/value/README.md), [Situation 3.0](../utils/vh_v3/README.md) and [the batch engine](../tournament/sp_batch/README.md). This tree retains the original training layout used by earlier experiments, including the GPU rollout prototypes, rank-specific training, Q distillation and standalone self-play variants.

To use the older relative paths, run `python scripts/setup_engine.py --dest training/libriichi` from the repository root before compiling the extensions under this tree. Model files live under the top-level `models/` folder. Older run names and experiment-specific paths refer to separate checkpoints and datasets.
