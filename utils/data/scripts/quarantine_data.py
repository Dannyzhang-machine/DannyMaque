"""Reversibly quarantine only pinned archives explicitly listed as invalid sources."""
from __future__ import annotations

import json
from pathlib import Path

from download_data import ROOT, sha256


def main() -> None:
    sources = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))
    results = []
    for item in sources.get("quarantined_files", []):
        source = ROOT / "pretrain_data" / "raw" / item["path"]
        target = ROOT / "pretrain_data" / "quarantine" / item["path"]
        if not source.resolve().is_relative_to(ROOT) or not target.resolve().is_relative_to(ROOT):
            raise ValueError("Quarantine path escaped the training workspace")
        if source.exists() and target.exists():
            raise ValueError("Both source and quarantine exist; refuse overwrite")
        candidate = source if source.exists() else target
        if not candidate.exists():
            raise ValueError(f"Incomplete/missing archive; wait for verified download: {source}")
        if candidate.stat().st_size != item["size"] or sha256(candidate) != item["sha256"]:
            raise ValueError("Quarantine archive differs from pinned source; preserve for investigation")
        if candidate == source:
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
        results.append({"file": str(target.relative_to(ROOT)), "bytes": target.stat().st_size,
                        "sha256": item["sha256"], "reason": item["reason"],
                        "excluded_from_default_training_directory": True})
    report = {"quarantined_files": results}
    (ROOT / "pretrain_data" / "quarantine-manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
