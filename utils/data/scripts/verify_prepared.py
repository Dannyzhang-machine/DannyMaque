"""Verify that observation/action/future-target streams align and game splits do not overlap."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from itertools import zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=ROOT / "pretrain_data" / "processed" / "starter")
    parser.add_argument("--report", type=Path, default=ROOT / "pretrain_data" / "prepared-verification-report.json")
    args = parser.parse_args()
    memberships: dict[str, set[str]] = {}
    report = {"source": str(args.source.resolve()), "alignment_passed": True,
              "game_splits_disjoint": True, "rows": {}, "games": {}, "artifacts": []}
    forbidden = {"targets", "final_score", "hand_score_delta", "hand_win", "dealt_in_hand",
                 "ura_markers", "uradora_markers", "tehais", "opponent_hands", "names"}
    for split in ("train", "validation", "test"):
        paths = [args.source / split / f"{role}.jsonl.gz" for role in ("observations", "actions", "targets")]
        streams = [gzip.open(path, "rt", encoding="utf-8") for path in paths]
        count, games, ids = 0, set(), set()
        try:
            for rows in zip_longest(*streams):
                if any(row is None for row in rows):
                    raise ValueError(f"Stream lengths differ in {split}")
                obs, action, targets = [json.loads(row) for row in rows]
                sample_id = obs["sample_id"]
                if sample_id != action["sample_id"] or sample_id != targets["sample_id"] or sample_id in ids:
                    raise ValueError(f"Duplicate or misaligned sample {sample_id}")
                ids.add(sample_id)
                if forbidden.intersection(obs["observation"]):
                    raise ValueError("Hidden information or future targets in an observation")
                if "?" in obs["observation"]["hand"]:
                    raise ValueError("Unknown actor hand exported")
                if obs["observation"]["player"] != action["action"]["actor"]:
                    raise ValueError("Action player differs from observation player")
                games.add(obs["game_id"])
                count += 1
        finally:
            for stream in streams:
                stream.close()
        memberships[split] = games
        report["rows"][split] = count
        report["games"][split] = len(games)
        for path in paths:
            report["artifacts"].append({"path": str(path.relative_to(args.source)),
                                         "bytes": path.stat().st_size, "sha256": sha256(path)})
    if (memberships["train"] & memberships["validation"] or memberships["train"] & memberships["test"]
            or memberships["validation"] & memberships["test"]):
        raise ValueError("A game appears in multiple splits")
    expected = json.loads((args.source / "report.json").read_text(encoding="utf-8"))
    if report["rows"] != expected["split_samples"] or report["games"] != expected["split_games"]:
        raise ValueError("Export sizes disagree with parser report")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "artifacts"}, indent=2))


if __name__ == "__main__":
    main()
