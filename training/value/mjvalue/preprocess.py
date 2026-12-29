"""场况模型数据预处理：原始牌谱 → 按划分的压缩牌谱块 + GRP 势函数 Φ 标签。

用法（在 training/value 目录）：

    python -m mjvalue.preprocess --grp-model ../../models/grp/grp_v1_20261013.pt
    python -m mjvalue.preprocess --grp-model ... --stride 400 --out data_small   # 小样本跑通测试（每归档约 500 场）
    python -m mjvalue.preprocess --grp-model ../../models/grp/grp_v1_20261013.pt --labels-only   # 只（重新）生成标签

为什么这样存：v4 观测 (1012,34) 每个样本约 34 KB（f16），6 亿个决策点全量预存需要几十 TB，
所以磁盘上只存“去昵称后的 MJAI 牌谱”（每场单独 zstd 压缩，可随机读取），观测在训练时由
Rust 扩展多线程回放生成（v2 方案 3.2/3.5：磁盘存事件与紧凑标签，不预存浮点张量）。

去重与划分完全沿用 GRP 的 grp_v1.npz：同一内容哈希、同一 train/valid_select/valid_calib/test。
这样 GRP（产生 Φ 标签）从没见过场况模型的验证/测试牌局，也保证同一半庄的所有样本在同一划分。

输出（--out，默认 data/）：
- games_<split>.bin          该划分全部牌谱，逐场 zstd 压缩后首尾相接
- games_<split>.index.npz    offsets(u64) / lengths(u32) / game_ref(u32，即 grp_v1.npz 中的半庄编号)
- labels_v1.npz              phi[边界数, 4]：冻结 GRP 在每局开始时给四家（绝对座位）的期望效用 Φ；
                             以及非 train 划分各边界的 GRP 24 排列对数概率（评估基线）
- labels_v2.npz              v2 全局场况模型用：phi 同上，外加**全部**边界的 GRP 24 排列对数概率 grp_logp（f16，
                             绝对座位排列）。V_g 的输出 = 本局开始时的 grp_logp + 修正量；TD 的局终标签 = 下一局开始时的 grp_logp
- value_v1.manifest.json     来源、计数、各文件 SHA256、GRP 数据与模型的 SHA256（标签版本）
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import DATA_SCHEMA_VERSION, import_mjgrp

SPLIT_NAMES = ("train", "valid_select", "valid_calib", "test")
ANON_START = '{"type":"start_game","names":["","","",""]}'


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def anonymize(text: str) -> str:
    """把首行 start_game（含昵称）换成匿名版本；其余事件原样保留。"""
    body = text.lstrip()
    if body.startswith('{"type":"start_game"'):
        newline = body.find("\n")
        rest = body[newline + 1:] if newline >= 0 else ""
        return ANON_START + "\n" + rest
    return text


def iter_batches(archives, batch_size: int, limit: int, stride: int):
    """逐个归档读取牌谱成员；stride>1 时每 stride 场取 1 场（小样本也覆盖全部日期，验证划分不为空）。"""
    import tarfile  # noqa: PLC0415

    for archive_idx, path in enumerate(archives):
        count, seen = 0, 0
        with tarfile.open(path) as tar:
            batch = []
            for member in tar:
                if not member.isfile() or not member.name.endswith((".json.zst", ".json.gz", ".json", ".mjson")):
                    continue
                seen += 1
                if (seen - 1) % stride:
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


def _process(batch):
    import zstandard  # noqa: PLC0415

    mjgrp = import_mjgrp()
    from mjgrp.extract import content_hash  # noqa: PLC0415

    decompressor = zstandard.ZstdDecompressor()
    compressor = zstandard.ZstdCompressor(level=6)
    out = []
    for archive_idx, member, raw in batch:
        try:
            if member.endswith(".zst"):
                with decompressor.stream_reader(io.BytesIO(raw)) as stream:
                    raw = stream.read()
            elif member.endswith(".gz"):
                import gzip  # noqa: PLC0415

                raw = gzip.decompress(raw)
            text = raw.decode("utf-8", "replace")
        except Exception as error:  # noqa: BLE001
            out.append((archive_idx, None, None, f"decode:{type(error).__name__}"))
            continue
        digest = content_hash(text)
        out.append((archive_idx, digest, compressor.compress(anonymize(text).encode("utf-8")), None))
    del mjgrp
    return out


@torch.no_grad()
def compute_phi(grp_npz: Path, grp_model: Path, device: torch.device, batch_games: int = 8192, return_all: bool = False):
    """冻结 GRP 在每个局边界上的输出（已温度校准，绝对座位）。

    返回 (phi [边界数, 4] 期望效用, eval_rows [m], eval_logp [m, 24] f16, 温度)。
    eval_* 只含非 train 划分的边界，评估时作为“只看局开始点数”的 GRP 基线。
    """
    import_mjgrp()
    from mjgrp.dataset import GRPData  # noqa: PLC0415
    from mjgrp.model import GRPConfig, GRPModel  # noqa: PLC0415

    ckpt = torch.load(grp_model, map_location=device, weights_only=False)
    model = GRPModel(GRPConfig(**ckpt["config"])).to(device)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt["model"].items()})
    model.eval()
    data = GRPData(grp_npz, device)
    phi = torch.zeros(int(data.boundaries.shape[0]), 4, dtype=torch.float32, device=device)
    logp = torch.zeros(int(data.boundaries.shape[0]), 24, dtype=torch.float16, device=device)
    order = torch.argsort(data.lengths)  # 长度相近的放一批，减少填充
    for start in range(0, data.num_games, batch_games):
        idx = order[start:start + batch_games]
        x, platform, _, lengths = data.batch(idx)
        log_probs = model.calibrated_log_probs(model(x, platform))
        util = model.expected_utility(log_probs)  # [B, T, 4]
        T = util.shape[1]
        mask = torch.arange(T, device=device)[None, :] < lengths[:, None]
        rows = (data.offsets[idx][:, None] + torch.arange(T, device=device)[None, :])[mask]
        phi[rows] = util[mask]
        logp[rows] = log_probs[mask].half()
    game_of_row = torch.repeat_interleave(torch.arange(data.num_games, device=device), data.lengths)
    eval_rows = torch.nonzero(data.split[game_of_row] != 0).squeeze(1)
    result = (phi.cpu().numpy(), eval_rows.cpu().numpy(), logp[eval_rows].cpu().numpy(), float(model.temperature))
    return (*result, logp.cpu().numpy()) if return_all else result


def write_labels(out: Path, grp_data: Path, grp_model: Path, device: torch.device) -> dict:
    """用冻结 GRP 计算全部局边界的 Φ 与 24 排列对数概率，写 labels_v1.npz 与 labels_v2.npz，返回清单条目。"""
    phi, eval_rows, eval_logp, temperature, all_logp = compute_phi(grp_data, grp_model, device, return_all=True)
    v1, v2 = out / "labels_v1.npz", out / "labels_v2.npz"
    np.savez(v1, phi=phi.astype(np.float32), grp_eval_rows=eval_rows.astype(np.int64), grp_eval_logp=eval_logp,
             schema_version=np.array(DATA_SCHEMA_VERSION))
    np.savez(v2, phi=phi.astype(np.float32), grp_logp=all_logp, schema_version=np.array(DATA_SCHEMA_VERSION))
    grp_data_sha, grp_model_sha = sha256_file(grp_data), sha256_file(grp_model)
    common = {"phi_shape": list(phi.shape), "grp_data": str(grp_data), "grp_data_sha256": grp_data_sha,
              "grp_model": str(grp_model), "grp_model_sha256": grp_model_sha, "grp_temperature": temperature}
    return {"labels": {"file": v1.name, "sha256": sha256_file(v1), **common},
            "labels_v2": {"file": v2.name, "sha256": sha256_file(v2), "grp_logp_shape": list(all_logp.shape), **common}}


def main(argv=None):
    here = Path(__file__).resolve().parents[1]
    mjgrp = import_mjgrp()
    from mjgrp.preprocess import resolve_archives  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=here.parent / "data" / "pretrain_data" / "raw")
    parser.add_argument("--sources", type=Path, default=here.parent / "data" / "sources.json")
    parser.add_argument("--archives", nargs="*", help="只处理这些归档（默认 sources.json 中全部有效归档）")
    parser.add_argument("--grp-data", type=Path, default=here.parent / "grp" / "data" / "grp_v1.npz")
    parser.add_argument("--grp-model", type=Path, required=True,
                        help="冻结的 GRP 权重（models/grp/grp_v1_20261013.pt，或某个 runs/*/best.pt）")
    parser.add_argument("--out", type=Path, default=here / "data")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit-per-archive", type=int, default=0, help="小样本跑通测试：每个归档只取 N 场")
    parser.add_argument("--stride", type=int, default=1, help="小样本跑通测试：每 stride 场取 1 场，覆盖全部日期")
    parser.add_argument("--verify-sha256", action="store_true", help="读取前完整计算归档 SHA256")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--labels-only", action="store_true",
                        help="不重新扫描归档：在已有 --out 目录里只（重新）生成 labels_v1/labels_v2 并更新清单")
    args = parser.parse_args(argv)
    if args.labels_only:
        manifest_path = args.out / "value_v1.manifest.json"
        if not manifest_path.exists():
            raise SystemExit(f"{manifest_path} 不存在：先完整预处理一次")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"用 GRP {args.grp_model} 重新计算 {args.out} 的标签 …", flush=True)
        manifest.update(write_labels(args.out, args.grp_data, args.grp_model, torch.device(args.device)))
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest["labels_v2"], ensure_ascii=False, indent=2))
        return

    start = time.time()
    archives, archive_info = resolve_archives(args.raw, args.sources, args.archives, args.verify_sha256)
    with np.load(args.grp_data) as npz:
        if int(npz["schema_version"]) != mjgrp.DATA_SCHEMA_VERSION:
            raise SystemExit("grp_v1.npz 的 schema 与 mjgrp 不一致")
        grp_hash = npz["content_hash"]
        grp_split = npz["split"].astype(np.int64)
    hash_to_ref = {bytes(row): i for i, row in enumerate(grp_hash)}
    print(f"GRP 数据 {len(hash_to_ref):,} 场；扫描 {len(archives)} 个归档，{args.workers} 进程", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    blobs = {name: (args.out / f"games_{name}.bin.tmp").open("wb") for name in SPLIT_NAMES}
    index = {name: ([], [], []) for name in SPLIT_NAMES}
    positions = dict.fromkeys(SPLIT_NAMES, 0)
    seen: set[int] = set()
    notes = Counter()
    per_archive = [Counter() for _ in archives]
    done = 0
    try:
        with mp.Pool(args.workers) as pool:
            for results in pool.imap_unordered(_process, iter_batches(archives, args.batch_size, args.limit_per_archive, args.stride)):
                for archive_idx, digest, payload, error in results:
                    done += 1
                    per_archive[archive_idx]["members"] += 1
                    if error:
                        notes[error] += 1
                        continue
                    ref = hash_to_ref.get(digest)
                    if ref is None:
                        notes["not_in_grp_data"] += 1  # GRP 预处理时被拒收（点数不连续等）
                        per_archive[archive_idx]["not_in_grp_data"] += 1
                        continue
                    if ref in seen:
                        notes["duplicate"] += 1
                        continue
                    seen.add(ref)
                    split = SPLIT_NAMES[grp_split[ref]]
                    blobs[split].write(payload)
                    offs, lens, refs = index[split]
                    offs.append(positions[split])
                    lens.append(len(payload))
                    refs.append(ref)
                    positions[split] += len(payload)
                    per_archive[archive_idx]["kept"] += 1
                if done % 50000 < len(results):
                    print(f"  {done:,} 场  {done / (time.time() - start):,.0f} 场/秒  保留 {len(seen):,}", flush=True)
    finally:
        for handle in blobs.values():
            handle.close()

    files = {}
    for name in SPLIT_NAMES:
        offs, lens, refs = index[name]
        blob = args.out / f"games_{name}.bin"
        os.replace(args.out / f"games_{name}.bin.tmp", blob)
        idx_path = args.out / f"games_{name}.index.npz"
        np.savez(idx_path, offsets=np.asarray(offs, dtype=np.uint64), lengths=np.asarray(lens, dtype=np.uint32),
                 game_ref=np.asarray(refs, dtype=np.uint32), schema_version=np.array(DATA_SCHEMA_VERSION))
        files[name] = {"games": len(refs), "bytes": blob.stat().st_size, "blob": blob.name, "blob_sha256": sha256_file(blob),
                       "index": idx_path.name, "index_sha256": sha256_file(idx_path)}
        print(f"  {name}: {len(refs):,} 场，{blob.stat().st_size / 1e9:.2f} GB", flush=True)

    print(f"用 GRP {args.grp_model} 计算每局 Φ …", flush=True)
    label_entries = write_labels(args.out, args.grp_data, args.grp_model, torch.device(args.device))

    missing = int(len(hash_to_ref) - len(seen))
    manifest = {
        "schema_version": DATA_SCHEMA_VERSION,
        "format": "每场 MJAI JSONL（start_game 已去昵称）单独 zstd 压缩，按 index 的 offsets/lengths 随机读取",
        "splits": files,
        "games_kept": len(seen),
        "grp_games_missing_from_archives": missing,
        "notes": dict(notes.most_common()),
        "archives": [dict(info, **{k: int(v) for k, v in stats.items()}) for info, stats in zip(archive_info, per_archive)],
        "limit_per_archive": args.limit_per_archive,
        "stride": args.stride,
        **label_entries,
        "seconds": round(time.time() - start, 1),
        "workers": args.workers,
    }
    (args.out / "value_v1.manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("games_kept", "grp_games_missing_from_archives", "notes", "seconds")},
                     ensure_ascii=False, indent=2))
    if missing and not args.limit_per_archive and args.stride == 1 and not args.archives:
        print(f"警告：GRP 数据中有 {missing} 场在归档里没找到（归档版本不同？）")


if __name__ == "__main__":
    main()
