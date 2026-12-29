"""Fetch pinned upstream Equim-chan/Mortal libriichi and apply DannyMaque patches.

Usage:
    python scripts/setup_engine.py
    python scripts/setup_engine.py --dest external/libriichi --force
    python scripts/setup_engine.py --mortal-repo /path/to/local/Mortal --check-only
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

UPSTREAM_REPO = "https://github.com/Equim-chan/Mortal.git"
UPSTREAM_COMMIT = "0cff2b52982be5b1163aa9a62fb01f03ce91e0d2"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = REPO_ROOT / "external" / "libriichi"
PATCH_FILE = REPO_ROOT / "patches" / "libriichi.patch"


def run_git(args: list[str], cwd: Path | None = None, *, capture: bool = False) -> subprocess.CompletedProcess:
    cmd = ["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", *args]
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        check=True,
        text=True,
        capture_output=capture,
    )


def export_upstream_tar(mortal_repo: str, commit: str, tar_path: Path, work_dir: Path) -> None:
    """Export `libriichi/` and `LICENSE` at `commit` into `tar_path` with pure LF blobs."""
    local_path = Path(mortal_repo)
    if local_path.exists():
        # Works for both normal clones and bare repositories (e.g. local git mirrors).
        run_git(["archive", "--format=tar", "-o", str(tar_path), commit, "libriichi", "LICENSE"], cwd=local_path)
        return

    clone_dir = work_dir / "mortal_fetch"
    clone_dir.mkdir(parents=True, exist_ok=True)
    run_git(["init", "-q"], cwd=clone_dir)
    run_git(["remote", "add", "origin", mortal_repo], cwd=clone_dir)
    try:
        run_git(["fetch", "--depth", "1", "origin", commit], cwd=clone_dir)
    except subprocess.CalledProcessError:
        # Fallback for remotes that forbid fetching an arbitrary SHA with --depth 1.
        run_git(["fetch", "origin"], cwd=clone_dir)
    run_git(["archive", "--format=tar", "-o", str(tar_path), commit, "libriichi", "LICENSE"], cwd=clone_dir)


def safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            target = (dest_dir / member.name).resolve()
            if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
                raise RuntimeError(f"Refusing to extract unsafe tar member: {member.name}")
        if hasattr(tarfile, "data_filter"):
            tf.extractall(dest_dir, filter="data")
        else:
            tf.extractall(dest_dir)


def normalize_lf(root: Path) -> None:
    """Ensure text files match the LF line endings expected by `patches/libriichi.patch`."""
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in (".rs", ".toml", ".txt", ".md"):
            raw = p.read_bytes()
            if b"\r\n" in raw:
                p.write_bytes(raw.replace(b"\r\n", b"\n"))


def apply_patch(libriichi_dir: Path, patch_file: Path) -> None:
    # Initialize an isolated temporary git directory so parent repositories cannot affect paths.
    run_git(["init", "-q"], cwd=libriichi_dir)
    run_git(["apply", "--check", str(patch_file)], cwd=libriichi_dir)
    run_git(["apply", str(patch_file)], cwd=libriichi_dir)
    shutil.rmtree(libriichi_dir / ".git")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch pinned upstream Mortal libriichi and apply DannyMaque patches."
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path(os.environ.get("LIBRIICHI_DIR", DEFAULT_DEST)),
        help="Destination directory for patched libriichi (default: $LIBRIICHI_DIR or external/libriichi).",
    )
    parser.add_argument(
        "--mortal-repo",
        default=os.environ.get("MORTAL_GIT_REPO", UPSTREAM_REPO),
        help="Upstream Mortal git URL or local git repository path.",
    )
    parser.add_argument(
        "--patch",
        type=Path,
        default=PATCH_FILE,
        help="Unified diff patch file to apply (default: patches/libriichi.patch).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite destination directory if it already exists.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify upstream extraction and patch application in a temp directory without writing --dest.",
    )
    args = parser.parse_args()

    patch_file = args.patch.resolve()
    if not patch_file.is_file():
        print(f"ERROR: patch file not found: {patch_file}", file=sys.stderr)
        return 1

    dest = args.dest.resolve()
    if not args.check_only and dest.exists():
        if not args.force:
            print(
                f"Destination already exists: {dest}\n"
                "Pass --force to recreate it, or set --dest / LIBRIICHI_DIR.",
                file=sys.stderr,
            )
            return 1

    patch_sha256 = hashlib.sha256(patch_file.read_bytes()).hexdigest()

    with tempfile.TemporaryDirectory(prefix="libriichi_setup_") as tmp:
        work_dir = Path(tmp)
        tar_path = work_dir / "upstream.tar"
        extract_dir = work_dir / "extracted"
        extract_dir.mkdir()

        print(f"[1/3] Fetching Equim-chan/Mortal @ {UPSTREAM_COMMIT[:12]} from {args.mortal_repo} ...")
        export_upstream_tar(args.mortal_repo, UPSTREAM_COMMIT, tar_path, work_dir)
        safe_extract_tar(tar_path, extract_dir)

        staged = extract_dir / "libriichi"
        if not (staged / "Cargo.toml").is_file():
            print("ERROR: upstream archive did not contain libriichi/Cargo.toml", file=sys.stderr)
            return 1

        normalize_lf(staged)
        print(f"[2/3] Applying {patch_file.name} (sha256={patch_sha256[:12]}) ...")
        apply_patch(staged, patch_file)

        upstream_license = extract_dir / "LICENSE"
        if upstream_license.is_file():
            shutil.copy2(upstream_license, staged / "LICENSE")

        (staged / ".dannymaque_patch").write_text(
            f"upstream_repo={UPSTREAM_REPO}\n"
            f"upstream_commit={UPSTREAM_COMMIT}\n"
            f"patch_sha256={patch_sha256}\n",
            encoding="utf-8",
        )

        if args.check_only:
            print("[3/3] Check passed: upstream libriichi extracted and patch applied cleanly.")
            return 0

        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(staged, dest)

    print(f"[3/3] Ready: patched libriichi installed at {dest}")
    print("\nNext steps:")
    print("  - Self-play / arena extension:  bash train/scripts/build_libriichi.sh")
    print("  - Value pipeline extension:     bash utils/value/scripts/build_rust.sh")
    print("  - GPU SP batch eval extension:  python tournament/sp_batch/build.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
