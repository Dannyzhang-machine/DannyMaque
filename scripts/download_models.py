#!/usr/bin/env python3
"""Download and verify DannyMaque checkpoints from Hugging Face Hub.

Examples:
    python scripts/download_models.py --list --group all
    python scripts/download_models.py --group v2.1 --verify-sha256
    python scripts/download_models.py --group latest --repo-id Uppermachine/DannyMaque-models
    python scripts/download_models.py --group all --verify-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "models" / "manifest.json"
CHUNK_SIZE = 1 << 20  # 1 MiB
GROUP_CHOICES = ("v2.1", "latest", "all")


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_group(manifest: dict[str, Any], group: str) -> str:
    aliases = manifest.get("group_aliases", {})
    return str(aliases.get(group, group))


def select_entries(manifest: dict[str, Any], group: str) -> list[dict[str, Any]]:
    files = manifest.get("files", [])
    if group == "all":
        return list(files)
    resolved = resolve_group(manifest, group)
    return [entry for entry in files if entry.get("group") == resolved]


def format_mib(size_bytes: int) -> str:
    return f"{size_bytes / (1024 * 1024):.2f} MiB"


def print_listing(entries: list[dict[str, Any]], repo_id: str, group: str, resolved: str) -> None:
    total_bytes = sum(int(e["size_bytes"]) for e in entries)
    group_label = f"{group} -> {resolved}" if resolved != group else group
    print(f"Default Hugging Face repo: {repo_id}")
    print(f"Selected group: {group_label} ({len(entries)} checkpoints, {format_mib(total_bytes)})\n")
    print(f"{'Group':<8} {'ID':<15} {'Size':>11}  {'HF Path':<30} {'Local Path':<42} {'SHA-256 (16)'}")
    print("-" * 126)
    for e in entries:
        print(
            f"{e['group']:<8} {e['id']:<15} {format_mib(int(e['size_bytes'])):>11}  "
            f"{e['hf_path']:<30} {e['local_path']:<42} {e['sha256'][:16]}"
        )


def verify_entry(entry: dict[str, Any], output_dir: Path) -> tuple[bool, str]:
    dest = output_dir / entry["local_path"]
    if not dest.is_file():
        return False, f"MISSING  {entry['local_path']}"
    expected_size = entry.get("size_bytes")
    actual_size = dest.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        return (
            False,
            f"SIZE_ERR {entry['local_path']} (got {actual_size}, expected {expected_size})",
        )
    actual_sha = compute_sha256(dest)
    expected_sha = entry["sha256"].lower()
    if actual_sha != expected_sha:
        return (
            False,
            f"SHA_ERR  {entry['local_path']} (got {actual_sha[:16]}, expected {expected_sha[:16]})",
        )
    return True, f"OK       {entry['local_path']} ({actual_sha[:16]})"


def download_entry(
    entry: dict[str, Any],
    repo_id: str,
    revision: str | None,
    output_dir: Path,
    verify_sha256: bool,
    force: bool,
    token: str | None,
) -> bool:
    dest = output_dir / entry["local_path"]
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.is_file() and not force:
        if verify_sha256:
            ok, msg = verify_entry(entry, output_dir)
            if ok:
                print(f"[skip] {msg}")
                return True
            print(f"[re-fetch] Existing file failed verification: {msg}")
        else:
            print(f"[skip] EXISTS   {entry['local_path']}")
            return True

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print(
            "Error: huggingface_hub is not installed. Run `pip install huggingface_hub`.",
            file=sys.stderr,
        )
        return False

    hf_path = entry["hf_path"]
    print(f"[fetch] {repo_id}:{hf_path} -> {entry['local_path']} ({format_mib(int(entry['size_bytes']))})")
    cached_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=hf_path,
            revision=revision,
            token=token,
        )
    )

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    try:
        shutil.copy2(cached_path, tmp_dest)
        if verify_sha256:
            actual_sha = compute_sha256(tmp_dest)
            expected_sha = entry["sha256"].lower()
            if actual_sha != expected_sha:
                tmp_dest.unlink(missing_ok=True)
                print(
                    f"[error] SHA-256 mismatch for {entry['local_path']}: "
                    f"got {actual_sha}, expected {expected_sha}",
                    file=sys.stderr,
                )
                return False
        os.replace(tmp_dest, dest)
    except Exception:
        tmp_dest.unlink(missing_ok=True)
        raise

    print(f"[done]  {entry['local_path']}")
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download and SHA-256 verify DannyMaque model weights from Hugging Face Hub."
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Hugging Face model repository ID (default: value from models/manifest.json).",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional Hugging Face branch, tag, or commit hash.",
    )
    parser.add_argument(
        "--group",
        choices=GROUP_CHOICES,
        default="latest",
        help="Checkpoint group to download: v2.1, latest (alias for v2.1), or all (default: latest).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"Path to manifest JSON (default: {DEFAULT_MANIFEST.relative_to(REPO_ROOT)}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory where models/ paths are resolved.",
    )
    parser.add_argument(
        "--verify-sha256",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify SHA-256 checksums against manifest.json (default: enabled).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing local checkpoints without downloading.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist locally.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List checkpoints in the selected group and exit.",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Optional Hugging Face access token (defaults to HF_TOKEN env var / cached login).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    repo_id = args.repo_id or manifest["default_repo_id"]
    resolved = resolve_group(manifest, args.group) if args.group != "all" else "all"
    entries = select_entries(manifest, args.group)

    if args.list:
        print_listing(entries, repo_id, args.group, resolved)
        return 0

    if not entries:
        print(f"No checkpoints matched group={args.group!r}.", file=sys.stderr)
        return 1

    if args.verify_only:
        all_ok = True
        for entry in entries:
            ok, msg = verify_entry(entry, args.output_dir)
            print(msg)
            all_ok = all_ok and ok
        return 0 if all_ok else 1

    all_ok = True
    for entry in entries:
        ok = download_entry(
            entry=entry,
            repo_id=repo_id,
            revision=args.revision,
            output_dir=args.output_dir,
            verify_sha256=args.verify_sha256,
            force=args.force,
            token=args.token,
        )
        all_ok = all_ok and ok
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
