# Models

Binary model weights (`.pt` / `.pth`) are **not** stored in this Git repository. The latest **7 project-trained v2.1 checkpoints** (362.46 MiB total) are hosted on Hugging Face Hub ([Uppermachine/DannyMaque-models](https://huggingface.co/Uppermachine/DannyMaque-models), under **CC-BY-NC-4.0**) and indexed in [`manifest.json`](manifest.json) with exact file sizes and SHA-256 digests.

## Directory Layout

| Directory | Contents | Produced / Used By |
|---|---|---|
| `models/grp/` | Global Rank Prior (GRP) round-boundary 24-permutation predictor (`grp_v1_20261013`), required companion prior for `vh_v3` and desktop software. | `utils/grp/`, `utils/value/`, `train/` |
| `models/value/` | Latest self-view value critic $V_h$ v3 (`vh_v3_20261226`, 23.1M params). | [`utils/vh_v3/`](../utils/vh_v3/README.md) |
| `models/policy/` | Latest 5-rule merged league round-150 policy pool (`pool_r150_20261227/{AVG,J3,J3R,S3,S3R}.pt`). | `utils/policy/`, `train/`, `tournament/` |
| `models/baselines/` | Documentation and lightweight architecture metadata for external third-party Mortal baselines (**weights not redistributed**). | `utils/mortal_model.py`, `train/`, `tournament/` |

## Downloading Checkpoints

Use `scripts/download_models.py` from the repository root (`latest` is an alias for `v2.1`):

```bash
# List all 7 available v2.1 checkpoints and sizes
python scripts/download_models.py --list --group all

# Download latest / v2.1 checkpoints (7 files, 362.46 MiB) and verify SHA-256
python scripts/download_models.py --group latest --verify-sha256

# Verify already-downloaded local files without network access
python scripts/download_models.py --group all --verify-only
```

Always deserialize PyTorch checkpoints safely with `torch.load(..., weights_only=True)`.

## Multi-Rule League Benchmark Highlights (150-Round Round-Robin)

Across 360,360 hanchan (102,960 games per policy, 14 models), the `v2.1` (`pool_r150_20261227`) models achieve the top positions under their respective target objectives:

- **`v2.1/S3.pt` (`S3@150` / `Danny_Defensive_2.1.pt`)**: **#1 under Saint-3 scoring (`-12.11 ± 0.39` pt/game, `+2.48 ± 0.56` over `rl_it240`)** and **#1 under Expert-3 / J3 scoring (`+1.38 ± 0.22` pt/game)** with the lowest 4th-place rate (`23.59%`). Recommended default for Mahjong Soul Saint-3 play.
- **`v2.1/AVG.pt` (`AVG@150` / `Danny_Balanced_2.1.pt`)**: **#1 average rank (`2.4875 ± 0.0028`, Elo `1501.0 ± 0.9`)**.

## v2.1 / Latest Checkpoints (`v2.1/` on Hugging Face Hub; alias `latest`)

Latest 5-rule merged league round 150 (`pool_r150_20261227`), self-view critic `vh_v3`, and companion Global Rank Prior `grp_v1`. Total: **7 files, 380,065,633 bytes (362.46 MiB)**.

| ID | Local Path | HF Path | Software Alias | Size (Bytes / MiB) | SHA-256 | Role / Scoring Profile (1st / 2nd / 3rd / 4th) |
|---|---|---|---|---:|---|---|
| `pool_r150_avg` | `models/policy/pool_r150_20261227/AVG.pt` | `v2.1/AVG.pt` | `Danny_Balanced_2.1.pt` | 56,998,770 (54.36 MiB) | `be162f26ca5a428bad2e452bbd5d4e843237ec711f05017992bc09d6223cca31` | Balanced linear rank (`AVG`, **#1 avg rank 2.4875**) |
| `pool_r150_j3` | `models/policy/pool_r150_20261227/J3.pt` | `v2.1/J3.pt` | `Danny_Cautious_2.1.pt` | 56,998,770 (54.36 MiB) | `e035984192959555dd52d0f91f9aa099f9631290c50f1df01270ea7c5e02d9ce` | Steady (`95 / 45 / -5 / -135`, `J3`) |
| `pool_r150_j3r` | `models/policy/pool_r150_20261227/J3R.pt` | `v2.1/J3R.pt` | `Danny_Active_2.1.pt` | 56,998,770 (54.36 MiB) | `badae896a900d9bfc18ad36a25f65437b977e4ef4cc3070b9946062ee820c38b` | Forward (`135 / 5 / -45 / -95`, `J3R`) |
| `pool_r150_s3` | `models/policy/pool_r150_20261227/S3.pt` | `v2.1/S3.pt` | `Danny_Defensive_2.1.pt` | 56,998,770 (54.36 MiB) | `2daf58e33e57262cc0ee47bc9d80e3cbda3592905dc605cc0ce15aa3f3167e06` | Avoid-4th (`135 / 65 / -5 / -255`, `S3`, **#1 Saint-3 `-12.11`**) |
| `pool_r150_s3r` | `models/policy/pool_r150_20261227/S3R.pt` | `v2.1/S3R.pt` | `Danny_Aggressive_2.1.pt` | 56,998,770 (54.36 MiB) | `68db73e6969eee6dd63e1e6499f0e9aa6ed63515f28291e0e8a25a189bd92daf` | Chase-1st (`255 / 5 / -65 / -135`, `S3R`) |
| `vh_v3` | `models/value/vh_v3_20261226.pt` | `v2.1/vh_v3_20261226.pt` | `Danny_Situation_3.0.pt` | 92,610,754 (88.32 MiB) | `63f1ad3f950c779f31f210b083465e11902514aafcaef714e03443e7f036fefe` | [vh_v3_20261226.json](value/vh_v3_20261226.json) — Self-view critic $V_h$ v3 (23.1M params) |
| `grp_v1` | `models/grp/grp_v1_20261013.pt` | `v2.1/grp_v1_20261013.pt` | `Danny_Rank_1.0.pt` | 2,461,029 (2.35 MiB) | `81efc121f68f0c2e2ba44bc00e1b34c50f605ce9e6d378d5dec5343c126f662a` | [grp_v1_20261013.json](grp/grp_v1_20261013.json) — Global Rank Prior GRP v1 (612,888 params) |

## External Third-Party Mortal Baselines (Not Redistributed)

The following external Mortal checkpoints are **not** redistributed by this project. Download them directly from their official upstream repositories and verify their SHA-256 digests (see also [models/baselines/README.md](baselines/README.md)):

| Name | Alias | Expected Local Path | Architecture | Size (Bytes / MiB) | SHA-256 | Official Source | Upstream License |
|---|---|---|---|---:|---|---|---|
| `mortal_582500` | `M-DQN` | `models/baselines/mortal_community/mortal_582500.pth` | Mortal v4 (192 × 40) | 130,786,031 (124.73 MiB) | `738e0d6e3c0ce9671629554ad39abd147d2ffbac676e80b194c83f2acc0fea20` | [HF: Yuchen1457/mortal-582500](https://huggingface.co/Yuchen1457/mortal-582500) | AGPL-3.0-or-later |
| `mortal_s42` | `Mortal-S42` | `models/baselines/mortal_s42/s42-inference.pth` | Mortal v4 (192 × 40, CQL) | 43,670,035 (41.65 MiB) | `e5f6955b6f19007fd65315e53291b36994493046bc118b991b959e9dc596d660` | [HF: haor/Mortal-S42](https://huggingface.co/haor/Mortal-S42) | Apache-2.0 (weights) |
| `mortal_local` | `M-Deep` | `models/baselines/m_deep/model_bestpoint_danny.pth` | Mortal v4 (256 × 54, `model_v4_20240308_best_min.pth`) | — | `0a88ddad649804d085491b5397d895f596b0e55f30632c549ea145bb44786563` | Community Mortal v4 release (SHA-256 indexed in [haor/Mortal-S42](https://huggingface.co/haor/Mortal-S42)) | AGPL-3.0-or-later |
| `mortal_298k` | `Mortal-298k` | `models/baselines/mortal_298k/mortal_298k.pth` | Mortal v4 (192 × 40) | — | `bfb3a6c072aa0bfd...` | [HF: VoidShine/mortal-298k](https://huggingface.co/VoidShine/mortal-298k) | AGPL-3.0-or-later |
