"""把训练好的 GRP 打包到仓库的 models/grp/，供软件和后续训练直接加载。

    python -m mjgrp.export --run runs/grp_transformer --name grp_v2

要求先完成温度校准（evaluate --fit-temperature）。写出：
- models/grp/<name>.pt          只含推理所需内容（权重、结构配置、校准温度、数据与指标摘要）
- models/grp/<name>.json        训练配置、数据哈希、验证指标、边界局面检查结果
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from . import DATA_SCHEMA_VERSION


def main(argv=None):
    here = Path(__file__).resolve().parents[1]
    repo = here.parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="训练输出目录（含 best.pt 与评估报告）")
    parser.add_argument("--name", default="grp_v2")  # grp_v1_20261013 已定版，新训练不要覆盖
    parser.add_argument("--out-dir", type=Path, default=repo / "models" / "grp")
    parser.add_argument("--allow-uncalibrated", action="store_true")
    args = parser.parse_args(argv)

    ckpt = torch.load(args.run / "best.pt", map_location="cpu", weights_only=False)
    temperature = float(ckpt["model"]["temperature"])
    if temperature == 1.0 and not args.allow_uncalibrated:
        raise SystemExit("best.pt 尚未做温度校准：先运行 python -m mjgrp.evaluate --ckpt .../best.pt --fit-temperature")
    package = {
        "format": "dannymaque-grp", "format_version": 1, "data_schema_version": DATA_SCHEMA_VERSION,
        "model": {k: v.float() if v.is_floating_point() else v for k, v in ckpt["model"].items()},
        "config": ckpt["config"], "temperature": temperature, "parameters": ckpt["parameters"],
        "data_sha256": ckpt.get("data_sha256"), "epoch": ckpt["epoch"], "valid": ckpt["valid"],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    weights = args.out_dir / f"{args.name}.pt"
    torch.save(package, weights)

    card = {"name": args.name, "weights": weights.name, "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            "parameters": ckpt["parameters"], "config": ckpt["config"], "train_config": ckpt.get("train_config"),
            "temperature": temperature, "best_epoch": ckpt["epoch"], "data_sha256": ckpt.get("data_sha256")}
    for name in ("run_meta.json", "eval_valid_select.json", "boundary_cases.json"):
        path = args.run / name
        if path.exists():
            card[name.removesuffix(".json")] = json.loads(path.read_text(encoding="utf-8"))
    (args.out_dir / f"{args.name}.json").write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"写出 {weights}（{weights.stat().st_size / 1e6:.2f} MB）与 {args.name}.json")


if __name__ == "__main__":
    main()
