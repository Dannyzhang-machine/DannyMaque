"""Replay masked MJAI through the existing software's real PlayerState encoder.

This checks schema/state/encoder compatibility without loading any weights or
training a model. It intentionally does not claim local tile_token37/action labels
are Mortal's full 46-action index mapping.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mahjong_data.mjai import canonical_game_id, decode_game, iter_games, player_event, replay_game
from mahjong_data.mortal_adapter import MortalObservationAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bot-dir", type=Path, default=ROOT.parents[1] / "software" / "mjai_bot" / "example")
    parser.add_argument("--source", type=Path, default=ROOT / "pretrain_data" / "raw" / "tenhou-houou-2026.tar")
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--version", type=int, default=4)
    parser.add_argument("--report", type=Path, default=ROOT / "pretrain_data" / "mortal-compatibility-report.json")
    args = parser.parse_args()
    sys.path.insert(0, str(args.bot_dir.resolve()))
    import libriichi
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
              "python": sys.version, "libriichi_path": libriichi.__file__,
              "libriichi_sha256": hashlib.sha256(Path(libriichi.__file__).read_bytes()).hexdigest(),
              "source": str(args.source.resolve()),
              "code_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in (Path(__file__), ROOT / "mahjong_data" / "mjai.py", ROOT / "mahjong_data" / "mortal_adapter.py")},
              "obs_version": args.version, "obs_shape": list(libriichi.consts.obs_shape(args.version)),
              "action_space": libriichi.consts.ACTION_SPACE,
              "games": 0, "seat_replays": 0, "event_updates": 0, "encoded_decision_states": 0,
              "private_source_info_in_encoder": False,
              "weights_loaded": False, "models_trained": False, "verified_game_ids": []}
    for name, raw in iter_games(args.source):
        if report["games"] >= args.games:
            break
        events = decode_game(raw, name)
        gid = canonical_game_id(events)
        replay_game(events, gid, collect=False)
        for player in range(4):
            state = MortalObservationAdapter(player, args.bot_dir, args.version)
            for event in events:
                candidates = state.update(event)
                report["event_updates"] += 1
                if candidates.can_act:
                    obs, mask = state.encode(False)
                    if tuple(obs.shape) != tuple(report["obs_shape"]) or tuple(mask.shape) != (report["action_space"],):
                        raise ValueError(f"Unexpected encoder shapes: {obs.shape}, {mask.shape}")
                    if mask.dtype.kind != "b" or not mask.any():
                        raise ValueError("Encoder returned invalid decision mask")
                    report["encoded_decision_states"] += 1
            report["seat_replays"] += 1
        report["games"] += 1
        report["verified_game_ids"].append(gid)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "verified_game_ids"}, indent=2))


if __name__ == "__main__":
    main()
