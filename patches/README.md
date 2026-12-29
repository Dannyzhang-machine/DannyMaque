# External `libriichi` Engine Patches

This repository does **not** vendor or redistribute upstream `Equim-chan/Mortal` source code. Instead, `scripts/setup_engine.py` fetches upstream `libriichi` at the exact pinned commit into `external/libriichi/` (gitignored) and applies `patches/libriichi.patch`.

## Upstream Base

- **Repository**: [Equim-chan/Mortal](https://github.com/Equim-chan/Mortal) (`libriichi/` subdirectory)
- **Pinned Commit**: `0cff2b52982be5b1163aa9a62fb01f03ce91e0d2`
- **Upstream License**: `AGPL-3.0-or-later` (copied into `external/libriichi/LICENSE` during setup)

## Quick Setup

```bash
python scripts/setup_engine.py
```

By default this creates `external/libriichi/`. You can override the destination with `--dest` or the `LIBRIICHI_DIR` environment variable, or point `--mortal-repo` to a local clone for offline setups:

```bash
python scripts/setup_engine.py --dest external/libriichi
python scripts/setup_engine.py --mortal-repo /path/to/local/Mortal --check-only
```

After setup, build the native extensions as needed:

- Self-play & arena `libriichi`: `bash train/scripts/build_libriichi.sh`
- Value data pipeline `mjvalue_rs`: `bash utils/value/scripts/build_rust.sh` (or `utils/value/scripts/build_rust.ps1` on Windows)
- Frozen-eval GPU SP batch engine: `python tournament/sp_batch/build.py`

## Summary of Patches (`libriichi.patch`)

Observation encoding (`PlayerState::encode_obs` and `encode_oracle_obs` inputs/outputs) is preserved unchanged so trained policies and preprocessed datasets remain compatible with upstream `libriichi`.

1. **Per-Seat Draw Streams (`src/arena/board.rs`)**:
   Splits the first 58 of the 70 live-wall tiles into four seat-aligned streams (15/15/14/14 from dealer) with the final 12 tiles as a shared tail pool (`init_draw_streams` / `draw_live`). Because stream selection depends only on past events and the wall is uniformly permuted, single-game tile distributions are unchanged and call-free hands are identical to standard draws, while paired evaluations sharing wall seeds stay strongly correlated even when call patterns diverge.
2. **Flexible Multi-Engine Table API (`src/arena/table.rs`, `src/arena/mod.rs`)**:
   Adds `libriichi.arena.Table` (`play` and `play_with_stats`) accepting an arbitrary engine pool with per-game seat assignments and `(wall, key)` seeds, batching inference per unique Python engine object.
3. **Mid-Hand Replay & Counterfactual Rollout Simulator (`src/arena/sim.rs`, `src/arena/board.rs`)**:
   Adds `libriichi.arena.KyokuSim` and `SimDraws` to replay a hand prefix verbatim up to a decision point, apply a forced candidate action, reshuffle only unseen tiles using common random numbers, and play out to hand end.
4. **System Allocator by Default (`Cargo.toml`)**:
   Removes `mimalloc` from `default` features (`default = ["pymod"]`; `mimalloc` remains an opt-in feature) to avoid `dlopen` thread initialization crashes and cross-thread heap retention in Python extensions.
5. **Build-Time Shanten Tables, Hand Analysis Cache & SP Bounds (`build.rs`, `src/algo/shanten.rs`, `src/algo/sp/{calc,candidate,mod,state}.rs`)**:
   Decompresses the shanten lookup tables at build time into `OUT_DIR` as read-only embedded data (shared across processes), adds an opt-in bounded per-thread neighbor-shanten cache (`MJ_HAND_ANALYSIS_CACHE`, disabled by default), and guards `SPCalculator::calc` against transient 3n+2 non-discard states.
6. **Prefix Caching, 51-Row Privileged Encoding, Truncated Rollouts & GPU SP Staging (`src/arena/{board,sim,mod}.rs`, `src/agent/mortal.rs`, `src/state/{obs_repr,player_state}.rs`)**:
   Adds `libriichi.arena.PrefixCache` (`KyokuSim.prepare_prefixes`), `BoardState::set_sim_unseen`, `BoardState::encode_priv_51` (opponent hands/shanten/tenpai/furiten without leaking hidden wall tiles), `KyokuSim.run_truncated`, and GPU SP staging hooks used by `tournament/sp_batch/`.
