"""Pinned public-shard download, resumable with Range, verified before promotion."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.error
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(item: dict, destination: Path, retries: int = 4) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != item["size"] or sha256(destination) != item["sha256"]:
            raise ValueError(f"Existing shard failed verification: {destination}")
        print(f"Verified cached shard: {destination.name}", flush=True)
    else:
        partial = destination.with_suffix(destination.suffix + ".part")
        for attempt in range(retries):
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > item["size"]:
                raise ValueError(f"Partial download larger than pinned source: {partial}")
            if offset == item["size"]:
                break
            # 国内服务器可设 HF_ENDPOINT=https://hf-mirror.com；无论从哪里下载，最后都按固定 SHA256 校验
            url = item["url"].replace("https://huggingface.co", os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/"), 1)
            request = urllib.request.Request(url, headers={
                "User-Agent": "DannyMaque-educational-data-prep/1.0",
                **({"Range": f"bytes={offset}-"} if offset else {}),
            })
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    status = response.status
                    if offset and status != 206:
                        offset = 0  # A server ignoring Range must replace, never append.
                    if status == 206:
                        content_range = response.headers.get("Content-Range", "")
                        if not content_range.startswith(f"bytes {offset}-"):
                            raise ValueError(f"Unexpected Content-Range: {content_range}")
                    with partial.open("ab" if offset else "wb") as stream:
                        downloaded = offset
                        while block := response.read(1024 * 1024):
                            stream.write(block)
                            downloaded += len(block)
                            if downloaded > item["size"]:
                                raise ValueError("Response exceeded pinned source size")
                            if downloaded // (16 * 1024 * 1024) > (downloaded - len(block)) // (16 * 1024 * 1024) or downloaded == item["size"]:
                                print(f"{destination.name}: {downloaded}/{item['size']} bytes", flush=True)
                if partial.stat().st_size == item["size"]:
                    break
            except (urllib.error.URLError, OSError, TimeoutError) as error:
                if attempt + 1 == retries:
                    raise
                print(f"Retry {attempt + 1}/{retries}: {error}", flush=True)
                time.sleep(min(2 ** attempt, 8))
        if partial.stat().st_size != item["size"]:
            raise ValueError("Download incomplete; keep .part for the next attempt")
        if sha256(partial) != item["sha256"]:
            raise ValueError("Download SHA256 mismatch; .part preserved for investigation")
        partial.replace(destination)
    return {"file": str(destination.relative_to(ROOT)), "bytes": destination.stat().st_size,
            "sha256": sha256(destination), "verified_at_utc": datetime.now(timezone.utc).isoformat()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "sources.json")
    parser.add_argument("--output", type=Path, default=ROOT / "pretrain_data" / "raw")
    parser.add_argument("--only", nargs="+", help="Specific pinned archive filenames")
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    args = parser.parse_args()
    source = json.loads(args.manifest.read_text(encoding="utf-8"))
    items = [item for item in source["files"] if not args.only or item["path"] in args.only]
    if args.only and set(args.only) != {item["path"] for item in items}:
        parser.error("--only contains a file absent from the pinned manifest")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda item: download(item, args.output / Path(item["path"]).name), items))
    report = {"dataset": source["dataset"], "revision": source["revision"], "files": results}
    suffix = "-" + hashlib.sha256("|".join(sorted(args.only)).encode()).hexdigest()[:12] if args.only else ""
    path = ROOT / "pretrain_data" / f"download-manifest{suffix}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
