#!/usr/bin/env python3
"""Validate and upload a prepared DannyMaque model staging folder to Hugging Face Hub.

Examples:
    python scripts/upload_to_hf.py --dry-run
    python scripts/upload_to_hf.py --staging-dir ../_hf_upload --repo-id Uppermachine/DannyMaque-models --dry-run
    python scripts/upload_to_hf.py --staging-dir ../_hf_upload --repo-id Uppermachine/DannyMaque-models
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "models" / "manifest.json"
CHUNK_SIZE = 1 << 20  # 1 MiB
FORBIDDEN_EXTENSIONS = {".pth"}
REQUIRED_ROOT_FILES = ("README.md", "SHA256SUMS.txt", "manifest.json")
IGNORE_PATTERNS = ["**/__pycache__/**", "*.pth", ".DS_Store", "Thumbs.db"]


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


def resolve_default_staging_dir() -> Path:
    candidates = (
        REPO_ROOT / "_hf_upload",
        REPO_ROOT.parent / "_hf_upload",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


def format_mib(size_bytes: int) -> str:
    return f"{size_bytes / (1024 * 1024):.2f} MiB"


def validate_staging_dir(
    staging_dir: Path,
    manifest: dict[str, Any],
    verify_sha256: bool,
) -> tuple[bool, list[Path], int]:
    errors: list[str] = []
    if not staging_dir.is_dir():
        print(f"[error] Staging directory not found: {staging_dir}", file=sys.stderr)
        return False, [], 0

    for name in REQUIRED_ROOT_FILES:
        if not (staging_dir / name).is_file():
            errors.append(f"Missing required root file: {name}")

    all_files = sorted(p for p in staging_dir.rglob("*") if p.is_file())
    for p in all_files:
        if p.suffix.lower() in FORBIDDEN_EXTENSIONS:
            rel = p.relative_to(staging_dir).as_posix()
            errors.append(f"Forbidden external baseline file found in staging dir: {rel}")

    manifest_files = manifest.get("files", [])
    expected_hf_paths = set()
    for entry in manifest_files:
        hf_path = entry["hf_path"]
        expected_hf_paths.add(hf_path)
        target = staging_dir / hf_path
        if not target.is_file():
            errors.append(f"Missing checkpoint: {hf_path}")
            continue
        actual_size = target.stat().st_size
        expected_size = entry.get("size_bytes")
        if expected_size is not None and actual_size != expected_size:
            errors.append(
                f"Size mismatch for {hf_path}: got {actual_size}, expected {expected_size}"
            )
        if verify_sha256:
            actual_sha = compute_sha256(target)
            expected_sha = entry["sha256"].lower()
            if actual_sha != expected_sha:
                errors.append(
                    f"SHA-256 mismatch for {hf_path}: got {actual_sha}, expected {expected_sha}"
                )
        hf_card = entry.get("hf_card_path")
        if hf_card and not (staging_dir / hf_card).is_file():
            errors.append(f"Missing sanitized model card: {hf_card}")

    staged_pt = {
        p.relative_to(staging_dir).as_posix()
        for p in all_files
        if p.suffix.lower() == ".pt"
    }
    extra_pt = sorted(staged_pt - expected_hf_paths)
    for rel in extra_pt:
        errors.append(f"Unexpected .pt file not listed in manifest.json: {rel}")

    total_bytes = sum(p.stat().st_size for p in all_files)
    if errors:
        for err in errors:
            print(f"[error] {err}", file=sys.stderr)
        return False, all_files, total_bytes

    return True, all_files, total_bytes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate and upload the prepared DannyMaque model bundle to Hugging Face Hub."
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=None,
        help="Path to the prepared Hugging Face upload folder (default: ./_hf_upload or ../_hf_upload).",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Target Hugging Face model repo ID (default: default_repo_id from models/manifest.json).",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Target Hugging Face branch (default: main).",
    )
    parser.add_argument(
        "--commit-message",
        default="Upload DannyMaque v2.1 checkpoints",
        help="Commit message for the Hugging Face Hub upload.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"Path to manifest JSON (default: {DEFAULT_MANIFEST.relative_to(REPO_ROOT)}).",
    )
    parser.add_argument(
        "--verify-sha256",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify SHA-256 checksums of all checkpoints before uploading (default: enabled).",
    )
    parser.add_argument(
        "--private",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Create the target Hugging Face repository as private if it does not yet exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the staging folder and print the planned upload without touching Hugging Face Hub.",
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
    staging_dir = (args.staging_dir or resolve_default_staging_dir()).resolve()

    ok, all_files, total_bytes = validate_staging_dir(
        staging_dir=staging_dir,
        manifest=manifest,
        verify_sha256=args.verify_sha256,
    )
    if not ok:
        return 1

    pt_count = sum(1 for p in all_files if p.suffix.lower() == ".pt")
    print(f"Staging dir : {staging_dir}")
    print(f"Target repo : {repo_id} (type=model, revision={args.revision})")
    print(f"Validated   : {len(all_files)} files ({pt_count} checkpoints, {format_mib(total_bytes)})")
    if args.verify_sha256:
        print("Checksums   : all checkpoint SHA-256 digests verified")

    if args.dry_run:
        print("\n[dry-run] Files queued for HfApi.upload_folder:")
        for p in all_files:
            rel = p.relative_to(staging_dir).as_posix()
            print(f"  - {rel} ({format_mib(p.stat().st_size)})")
        print(
            f"\n[dry-run] Ready to upload to https://huggingface.co/{repo_id} "
            f"(no network request made)."
        )
        return 0

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print(
            "Error: huggingface_hub is not installed. Run `pip install huggingface_hub`.",
            file=sys.stderr,
        )
        return 1

    api = HfApi(token=args.token)
    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=args.private,
        exist_ok=True,
    )
    commit_info = api.upload_folder(
        folder_path=str(staging_dir),
        repo_id=repo_id,
        repo_type="model",
        revision=args.revision,
        commit_message=args.commit_message,
        ignore_patterns=IGNORE_PATTERNS,
    )
    commit_url = getattr(commit_info, "commit_url", None) or str(commit_info)
    print(f"[done] Uploaded to {repo_id}: {commit_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
