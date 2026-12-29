# Replay Data Pipeline (`utils/data`)

This module handles downloading public MJAI replay archives with pinned revisions and SHA-256 verification, source auditing, strict 4-player rule replay validation, and player-view projection.

## Role in the Training Pipeline

- **Download**: `scripts/download_data.py` downloads pinned archives into `pretrain_data/raw/` (gitignored; raw third-party replays are not redistributed in this repository).
- **GRP preprocessing**: `utils/grp` (`python -m mjgrp.preprocess`) extracts round boundaries and deterministic platform/time splits (`data/grp_v1.npz`, 906,115 deduplicated games).
- **Value / Policy / RL replay streams**: `utils/value` (`python -m mjvalue.preprocess`) packs anonymized zstd-compressed games using the same split, and the Rust extension `mjvalue_rs` encodes Mortal v4 observations `(1012, 34)` and 46-action legal masks on the fly.
- **Strict MJAI parser & projection**: `mahjong_data` provides standalone validation, anonymized player-view projection, and JSONL export for auditing and compatibility checks.

## Commands

Run from `utils/data/`:

```bash
cd utils/data
python -m pip install -r requirements.txt
python scripts/download_data.py
python -m mahjong_data validate pretrain_data/raw/tenhou-houou-2026.tar
python -m mahjong_data prepare pretrain_data/raw/tenhou-houou-2026.tar --limit 256 --output pretrain_data/processed/starter
python -m unittest discover -s tests -v
python scripts/verify_prepared.py
python scripts/inventory_archives.py
```

Optional encoder compatibility check (after building `libriichi` via `train/scripts/build_libriichi.sh`):

```bash
python scripts/check_mortal_compat.py --bot-dir ../../train/mjselfplay
```

## Sources & Integrity Notes

- Primary archive manifest: [`sources.json`](sources.json) pins upstream revisions, byte lengths, and SHA-256 digests for [nikketryhard/tenhou-houou-mjai](https://huggingface.co/datasets/nikketryhard/tenhou-houou-mjai) (converted via [NikkeTryHard/tenhou-to-mjai](https://github.com/NikkeTryHard/tenhou-to-mjai)).
- Valid archives total 907,602 raw replay files (~6.58 GB): Tenhou Houou 2024 (184,424), 2025 (178,897), 2026 (12,188), and Mahjong Soul Throne 2023 (243,752), 2024 (288,341). After strict score-continuity and settlement-conservation checks in `mjgrp.preprocess`, 906,115 games are retained and 1,487 are rejected.
- `majsoul-throne-2025.tar` in upstream metadata was audited and quarantined in `sources.json` (`quarantined_files`) because its contents duplicated `tenhou-houou-2024.tar`; `scripts/quarantine_data.py` isolates it from training directories.
- Upstream replay data rights remain with the original platforms (e.g., Tenhou / Mahjong Soul). Individual game logs are not redistributed here.

## Player-View Isolation

Raw replays contain hidden hands of all four seats and must never be fed directly to a self-view policy. `mahjong_data.mjai.player_event` strips nicknames, opponents' hidden hands/draws, ura-dora, and future events before encoding or projection:

```bash
python -m mahjong_data project pretrain_data/raw/tenhou-houou-2026.tar --player 0 --output pretrain_data/player0-sample.jsonl
```
