"""并行扫描原始牌谱归档，生成 GRP 训练用的紧凑数据集。

用法（在 training/grp 目录）：

    python -m mjgrp.preprocess --raw ../data/pretrain_data/raw --out data/grp_v1.npz

输出：
- grp_v1.npz          全部有效、去重后的半庄（几十 MB，训练时整个装进显存）
- grp_v1.manifest.json 来源归档、拒收原因统计、去重数、各划分的场数与日期范围

划分规则（与 v2 方案 3.1 一致，按时间留出，同一半庄的全部边界在同一划分）：
每个平台内按 (日期, 内容哈希) 排序，最后 5% 为 test，再往前 5% 为 validation；
validation 再按内容哈希一分为二：valid_select（选型/早停）与 valid_calib（温度校准）。

只有 sources.json 的 files 列表中、大小一致的归档会被读取；隔离清单中的归档一律拒绝。
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import os
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import DATA_SCHEMA_VERSION
from .extract import BOUNDARY_FIELDS, InvalidLog, extract_text

SPLITS = {"train": 0, "valid_select": 1, "valid_calib": 2, "test": 3}
PLATFORMS = {"tenhou": 0, "majsoul": 1}
_LIBRIICHI = None


def platform_of(archive: str) -> int:
    for prefix, code in PLATFORMS.items():
        if archive.startswith(prefix):
            return code
    raise ValueError(f"无法从归档名判断平台：{archive}")


def date_of(member: str, platform: int) -> int:
    """从成员文件名取 YYYYMMDD。天凤：2026010100gm-…；雀魂：240101_…"""
    base = member.rsplit("/", 1)[-1]
    if platform == PLATFORMS["tenhou"]:
        return int(base[:8])
    return 20000000 + int(base[:6])


def _worker_init(libriichi_dir: str | None):
    global _LIBRIICHI
    if libriichi_dir:
        sys.path.insert(0, libriichi_dir)
        from libriichi.dataset import Grp  # noqa: PLC0415 只在本机 Windows 对拍时可用

        _LIBRIICHI = Grp


def _crosscheck(text: str, record) -> str | None:
    """与 libriichi（Mortal 的 Rust 实现）逐项对拍；不一致返回原因。"""
    try:
        grp = _LIBRIICHI.load_log(text)
    except Exception:  # noqa: BLE001 libriichi 拒收但我们接受，也记为差异
        return "libriichi_failed"
    feature = np.asarray(grp.take_feature(), dtype=np.float64)
    mine = record.boundaries.astype(np.float64)
    mine = np.concatenate([mine[:, :3], mine[:, 3:] / 100.0], axis=1)
    if feature.shape != mine.shape or not np.allclose(feature, mine):
        return "feature"
    if tuple(grp.take_rank_by_player()) != record.rank_by_player:
        return "rank"
    if tuple(grp.take_final_scores()) != record.final_scores:
        return "final_scores"
    return None


def _process(batch):
    import zstandard  # noqa: PLC0415 每个子进程各自导入

    decompressor = zstandard.ZstdDecompressor()
    results = []
    for archive_idx, member, raw in batch:
        try:
            if member.endswith(".zst"):
                with decompressor.stream_reader(io.BytesIO(raw)) as stream:
                    raw = stream.read()
            elif member.endswith(".gz"):
                import gzip  # noqa: PLC0415

                raw = gzip.decompress(raw)
            text = raw.decode("utf-8", "replace")
            record = extract_text(text)
        except InvalidLog as error:
            results.append((archive_idx, member, None, error.reason))
            continue
        except Exception as error:  # noqa: BLE001 损坏的压缩流等
            results.append((archive_idx, member, None, f"decode:{type(error).__name__}"))
            continue
        mismatch = _crosscheck(text, record) if _LIBRIICHI is not None else None
        results.append((archive_idx, member, record, mismatch))
    return results


def _iter_batches(archives, batch_size, limit):
    for archive_idx, path in enumerate(archives):
        count = 0
        with tarfile.open(path) as tar:
            batch = []
            for member in tar:
                if not member.isfile() or not member.name.endswith((".json.zst", ".json.gz", ".json", ".mjson")):
                    continue
                batch.append((archive_idx, member.name, tar.extractfile(member).read()))
                count += 1
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
                if limit and count >= limit:
                    break
            if batch:
                yield batch


def resolve_archives(raw_dir: Path, sources_path: Path, names: list[str] | None, verify_sha256: bool):
    sources = json.loads(sources_path.read_text(encoding="utf-8"))
    allowed = {item["path"]: item for item in sources["files"]}
    quarantined = {item["path"] for item in sources.get("quarantined_files", [])}
    chosen = names or sorted(allowed)
    archives, info = [], []
    for name in chosen:
        if name in quarantined:
            raise SystemExit(f"{name} 在隔离清单中，禁止用于训练")
        if name not in allowed:
            raise SystemExit(f"{name} 不在 sources.json 的有效清单中")
        path = raw_dir / name
        if not path.exists():
            raise SystemExit(f"缺少归档 {path}")
        size = path.stat().st_size
        if size != allowed[name]["size"]:
            raise SystemExit(f"{name} 大小 {size} 与 sources.json 记录 {allowed[name]['size']} 不一致")
        entry = {"path": name, "size": size, "expected_sha256": allowed[name]["sha256"]}
        if verify_sha256:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 24), b""):
                    digest.update(chunk)
            entry["sha256"] = digest.hexdigest()
            if entry["sha256"] != entry["expected_sha256"]:
                raise SystemExit(f"{name} SHA256 不一致")
        archives.append(path)
        info.append(entry)
    return archives, info


def assign_splits(platform, date, hashes, valid_frac, test_frac):
    """每个平台内按 (日期, 哈希) 排序后取尾部作为 test / validation。"""
    split = np.zeros(len(date), dtype=np.uint8)
    hash_key = np.frombuffer(b"".join(hashes), dtype=">u8").reshape(-1, 2)[:, 0]
    for code in np.unique(platform):
        idx = np.flatnonzero(platform == code)
        order = idx[np.lexsort((hash_key[idx], date[idx]))]
        n = len(order)
        n_test, n_valid = int(round(n * test_frac)), int(round(n * valid_frac))
        test = order[n - n_test:]
        valid = order[n - n_test - n_valid:n - n_test]
        split[test] = SPLITS["test"]
        split[valid] = np.where(hash_key[valid] & 1, SPLITS["valid_calib"], SPLITS["valid_select"])
    return split


def main(argv=None):
    here = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=here.parent / "data" / "pretrain_data" / "raw")
    parser.add_argument("--sources", type=Path, default=here.parent / "data" / "sources.json")
    parser.add_argument("--archives", nargs="*", help="只处理这些归档（默认 sources.json 中全部有效归档）")
    parser.add_argument("--out", type=Path, default=here / "data" / "grp_v1.npz")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit-per-archive", type=int, default=0, help="小样本跑通测试：每个归档只读前 N 场")
    parser.add_argument("--valid-frac", type=float, default=0.05)
    parser.add_argument("--test-frac", type=float, default=0.05)
    parser.add_argument("--verify-sha256", action="store_true", help="读取前完整计算归档 SHA256（约多 1 分钟）")
    parser.add_argument("--crosscheck-libriichi", type=str, default=None,
                        help="libriichi 所在目录（如 ../../software/mjai_bot/example），逐场与 Rust 实现对拍")
    args = parser.parse_args(argv)

    archives, archive_info = resolve_archives(args.raw, args.sources, args.archives, args.verify_sha256)
    platforms = [platform_of(path.name) for path in archives]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()

    reasons, mismatches = Counter(), Counter()
    per_archive = [Counter() for _ in archives]
    kept: dict[bytes, tuple] = {}
    duplicates = 0
    with mp.Pool(args.workers, initializer=_worker_init, initargs=(args.crosscheck_libriichi,)) as pool:
        stream = pool.imap_unordered(_process, _iter_batches(archives, args.batch_size, args.limit_per_archive), chunksize=1)
        done = 0
        for results in stream:
            for archive_idx, member, record, note in results:
                done += 1
                stats = per_archive[archive_idx]
                stats["members"] += 1
                if record is None:
                    reasons[note] += 1
                    stats["rejected"] += 1
                    continue
                if note:
                    mismatches[note] += 1
                platform = platforms[archive_idx]
                key = (date_of(member, platform), member)
                previous = kept.get(record.content_hash)
                if previous is not None:
                    duplicates += 1
                    if key >= previous[0]:
                        stats["duplicates"] += 1
                        continue  # 保留日期/文件名最早的一份
                    per_archive[previous[1]]["kept"] -= 1
                    per_archive[previous[1]]["duplicates"] += 1
                kept[record.content_hash] = (key, archive_idx, platform, record)
                stats["kept"] += 1
            if done % 50000 < len(results):
                rate = done / max(time.time() - start, 1e-9)
                print(f"  {done:,} 场  {rate:,.0f} 场/秒  拒收 {sum(reasons.values()):,}  重复 {duplicates:,}", flush=True)

    hashes = sorted(kept, key=lambda h: (kept[h][0], h))
    n_games = len(hashes)
    if n_games == 0:
        raise SystemExit("没有任何有效牌谱")
    lengths = np.array([len(kept[h][3].boundaries) for h in hashes], dtype=np.int64)
    offsets = np.zeros(n_games + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    boundaries = np.concatenate([kept[h][3].boundaries for h in hashes]).astype(np.int16)
    platform = np.array([kept[h][2] for h in hashes], dtype=np.uint8)
    date = np.array([kept[h][0][0] for h in hashes], dtype=np.int32)
    archive = np.array([kept[h][1] for h in hashes], dtype=np.uint8)
    rank = np.array([kept[h][3].rank_by_player for h in hashes], dtype=np.int8)
    final = np.array([kept[h][3].final_scores for h in hashes], dtype=np.int32)
    hash_bytes = np.frombuffer(b"".join(hashes), dtype=np.uint8).reshape(n_games, 16)
    split = assign_splits(platform, date, hashes, args.valid_frac, args.test_frac)

    tmp = args.out.with_name(args.out.name + ".tmp.npz")
    np.savez_compressed(tmp, boundaries=boundaries, offsets=offsets, platform=platform, date=date, archive=archive,
                        rank=rank, final_scores=final, content_hash=hash_bytes, split=split,
                        schema_version=np.array(DATA_SCHEMA_VERSION))
    os.replace(tmp, args.out)
    file_sha = hashlib.sha256(args.out.read_bytes()).hexdigest()

    split_summary = {}
    for name, code in SPLITS.items():
        for pname, pcode in PLATFORMS.items():
            mask = (split == code) & (platform == pcode)
            if mask.any():
                split_summary[f"{name}/{pname}"] = {"games": int(mask.sum()), "boundaries": int(lengths[mask].sum()),
                                                    "date_min": int(date[mask].min()), "date_max": int(date[mask].max())}
    manifest = {
        "schema_version": DATA_SCHEMA_VERSION,
        "boundary_fields": BOUNDARY_FIELDS,
        "score_unit": 100,
        "platforms": PLATFORMS,
        "splits": SPLITS,
        "archives": [dict(info, **{k: int(v) for k, v in stats.items()}) for info, stats in zip(archive_info, per_archive)],
        "games_kept": n_games,
        "boundaries": int(len(boundaries)),
        "max_rounds_per_game": int(lengths.max()),
        "duplicates_removed": duplicates,
        "rejected": dict(reasons.most_common()),
        "libriichi_crosscheck": None if args.crosscheck_libriichi is None else {
            "checked_games": n_games + duplicates, "mismatches": dict(mismatches)},
        "split_summary": split_summary,
        "valid_frac": args.valid_frac,
        "test_frac": args.test_frac,
        "limit_per_archive": args.limit_per_archive,
        "output": args.out.name,
        "output_sha256": file_sha,
        "seconds": round(time.time() - start, 1),
        "workers": args.workers,
    }
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("games_kept", "boundaries", "duplicates_removed", "rejected",
                                                "libriichi_crosscheck", "seconds")}, ensure_ascii=False, indent=2))
    print(f"写出 {args.out}（{args.out.stat().st_size / 1e6:.1f} MB，SHA256 {file_sha[:16]}…）与 {manifest_path.name}")


if __name__ == "__main__":
    main()
