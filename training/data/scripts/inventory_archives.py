"""Count real archive members and record pinned local dataset completeness."""
from __future__ import annotations

import argparse
import json
import re
import tarfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "pretrain_data" / "archive-inventory.json")
    args = parser.parse_args()
    sources = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
              "dataset": sources["dataset"], "revision": sources["revision"],
              "planned_bytes": sum(item["size"] for item in sources["files"]), "files": [],
              "quarantined_planned_bytes": sum(item["size"] for item in sources.get("quarantined_files", []))}
    candidates = [(item, "raw", True) for item in sources["files"]]
    candidates.extend((item, "quarantine", False) for item in sources.get("quarantined_files", []))
    for item, folder, eligible in candidates:
        path = ROOT / "pretrain_data" / folder / item["path"]
        if not path.exists():
            partial = path.with_suffix(path.suffix + ".part")
            partial_bytes = 0
            if partial.exists():
                with partial.open("rb") as stream:
                    partial_bytes = stream.seek(0, 2)
            report["files"].append({"file": item["path"], "eligible_candidate": eligible, "complete": False,
                                     "partial_bytes": partial_bytes})
            continue
        result = {"file": item["path"], "eligible_candidate": eligible, "complete": True, "bytes": path.stat().st_size,
                  "game_members": 0, "compressed_game_bytes": 0,
                  "tenhou_date_range_from_filenames": None, "majsoul_date_range_from_filenames": None,
                  "tenhou_style_members": 0, "majsoul_style_members": 0, "unrecognized_style_members": 0}
        dates, majsoul_dates = [], []
        with tarfile.open(path, "r|") as archive:
            for member in archive:
                if member.isfile() and member.name.endswith(".mjai.json.zst"):
                    result["game_members"] += 1
                    result["compressed_game_bytes"] += member.size
                    match = re.search(r"(?:^|/)(20\d{6})\d{2}gm-", member.name)
                    if match:
                        dates.append(match.group(1))
                        result["tenhou_style_members"] += 1
                    elif match := re.search(r"(?:^|/)(\d{6})_", member.name):
                        majsoul_dates.append("20" + match.group(1))
                        result["majsoul_style_members"] += 1
                    else:
                        result["unrecognized_style_members"] += 1
        if dates:
            result["tenhou_date_range_from_filenames"] = [min(dates), max(dates)]
        if majsoul_dates:
            result["majsoul_date_range_from_filenames"] = [min(majsoul_dates), max(majsoul_dates)]
        report["files"].append(result)
        print(json.dumps(result), flush=True)
    report["complete_bytes"] = sum(item.get("bytes", 0) for item in report["files"] if item["complete"])
    report["eligible_complete_bytes"] = sum(item.get("bytes", 0) for item in report["files"] if item["complete"] and item["eligible_candidate"])
    report["quarantined_complete_bytes"] = sum(item.get("bytes", 0) for item in report["files"] if item["complete"] and not item["eligible_candidate"])
    report["eligible_game_members"] = sum(item.get("game_members", 0) for item in report["files"] if item["eligible_candidate"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
