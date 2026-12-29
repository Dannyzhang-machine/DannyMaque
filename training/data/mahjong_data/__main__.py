"""python -m mahjong_data: inspect, validate, prepare, project."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

from .mjai import (InvalidGame, canonical_game_id, decode_game, iter_games,
                   player_event, replay_game, split_for_game)

ROOT = Path(__file__).resolve().parents[1]


def dumps(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def scan(args: argparse.Namespace, prepare: bool = False) -> None:
    if prepare:
        args.output.mkdir(parents=True, exist_ok=True)
        # Refuse replacement of a reviewed/generated run. Choose a new output path.
        if any(args.output.iterdir()):
            raise ValueError(f"Output directory is not empty: {args.output}")
    report = {"schema": "data-audit-v1", "source": str(args.source.resolve()),
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "split_seed": args.seed,
              "games_seen": 0, "games_valid": 0, "duplicates": 0, "games_rejected": 0,
              "events": 0, "hands": 0, "observed_actions": 0, "samples": 0,
              "samples_collected": prepare, "events_by_type": {},
              "split_games": {}, "split_samples": {}, "rejections": [], "non_game_files_skipped": []}
    seen = set()
    event_types, split_games, split_samples = Counter(), Counter(), Counter()
    files = {}
    with ExitStack() as stack:
        if prepare:
            for split in ("train", "validation", "test"):
                folder = args.output / split
                folder.mkdir()
                for role in ("observations", "actions", "targets"):
                    files[split, role] = stack.enter_context(gzip.open(folder / f"{role}.jsonl.gz", "wt", encoding="utf-8"))
            index = stack.enter_context((args.output / "games.jsonl").open("w", encoding="utf-8"))
        for name, raw in iter_games(args.source, report["non_game_files_skipped"]):
            if args.limit is not None and report["games_seen"] >= args.limit:
                break
            report["games_seen"] += 1
            try:
                events = decode_game(raw, name)
                game_id = canonical_game_id(events)
                if game_id in seen:
                    report["duplicates"] += 1
                    continue
                seen.add(game_id)
                samples, stats = replay_game(events, game_id, collect=prepare)
            except (InvalidGame, ValueError, KeyError, TypeError, IndexError) as error:
                report["games_rejected"] += 1
                report["rejections"].append({"source_member": name, "error": str(error)})
                continue
            split = split_for_game(game_id, args.seed)
            report["games_valid"] += 1
            report["events"] += stats["events"]
            report["hands"] += stats["hands"]
            report["observed_actions"] += stats["actions"]
            report["samples"] += stats["samples_collected"]
            event_types.update(stats["event_types"])
            split_games[split] += 1
            split_samples[split] += len(samples)
            if prepare:
                index.write(dumps({"game_id": game_id, "source_member": name, "split": split,
                                   "raw_compressed_sha256": hashlib.sha256(raw).hexdigest(), **stats}))
                for sample in samples:
                    sample_id = f"{game_id}:{sample['event_index']}"
                    common = {"sample_id": sample_id, "game_id": game_id,
                              "hand_index": sample["hand_index"], "event_index": sample["event_index"]}
                    for role, key in (("observations", "observation"), ("actions", "action"), ("targets", "targets")):
                        files[split, role].write(dumps({**common, key: sample[key]}))
            if report["games_seen"] % 250 == 0:
                print(f"Scanned {report['games_seen']} games; valid={report['games_valid']}; rejected={report['games_rejected']}", flush=True)
    report["events_by_type"] = dict(event_types)
    report["split_games"] = dict(split_games)
    report["split_samples"] = dict(split_samples)
    report["note"] = ("Future targets are stored separately from observations. Discard risk labels record the outcome of the "
                      "human player's chosen discard. They give no probabilities or outcomes for alternative discards.")
    target = args.output / "report.json" if prepare else args.report
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "rejections"}, indent=2))
    if report["games_rejected"]:
        print(f"See {target} for rejected-game details; rejected games were not exported.", file=sys.stderr)
    if report["games_valid"] == 0:
        raise SystemExit(2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "prepare"):
        cmd = commands.add_parser(name)
        cmd.add_argument("source", type=Path)
        cmd.add_argument("--limit", type=int, default=256 if name == "prepare" else None)
        cmd.add_argument("--seed", default="dannymaque-v1")
        if name == "prepare":
            cmd.add_argument("--output", type=Path, default=ROOT / "pretrain_data" / "processed" / "starter")
        else:
            cmd.add_argument("--report", type=Path, default=ROOT / "pretrain_data" / "validation-report.json")
    cmd = commands.add_parser("project", help="One game to masked Akagi JSONL stdin arrays")
    cmd.add_argument("source", type=Path)
    cmd.add_argument("--player", type=int, choices=range(4), required=True)
    cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command in {"validate", "prepare"}:
        if args.limit is not None and args.limit <= 0:
            parser.error("--limit must be positive")
        scan(args, args.command == "prepare")
    elif args.command == "project":
        name, raw = next(iter_games(args.source))
        events = decode_game(raw, name)
        replay_game(events, canonical_game_id(events), collect=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            for event in events:
                stream.write(dumps([player_event(event, args.player)]))
        print(f"Projected {name}: player {args.player}, {len(events)} events -> {args.output}")


if __name__ == "__main__":
    main()
