"""评估配置。

配置是一个 JSON 文件（例：configs/eval/default.json），路径都相对 training/selfplay：

    {
      "utility": "symmetric",                 # 或 4 个数：一位..四位的效用（雀圣结算版换成它）
      "reference": "rl_v1",                   # 配对比较与序贯检验的参照（当前定版）
      "challengers": {"rl_v1": "policy:../../models/policy/rl_v1_20261019.pt", ...},
      "opponents": {"mortal_582500": {"spec": "mortal:...", "enabled": true}, ...},
      "formats": [
        {"name": "mixed", "kind": "mixed", "pool": ["mortal_582500", "mortal_s42", "pi0"], "share": 0.6, "primary": true},
        {"name": "1v3_582500", "kind": "1v3", "opponent": "mortal_582500", "share": 0.2},
        ...
      ],
      "seeds": {"start": 3000000, "block": 16},
      "budget": {"hours": 3.0},
      "luck": {...}, "sprt": {...}, "resources": {...}
    }

- 换对手 / 去掉太弱的对手：改 opponents 的 enabled，或改 formats；结果按"格式 / 挑战者 / 块"存放，其余结果照样有效。
- 减少局数：改 budget.hours 或各格式的 share（例如把 1v3_s42 的 share 设成 0）。
- 每种格式有自己的种子区间（由格式名决定，加删格式不影响其他格式的种子），所以同一个输出目录里后加的挑战者
  与先前的挑战者用同一组牌山、同一种对手安排，可以直接配对比较。
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # training/selfplay
EVAL_KEY = 0x6576  # 评估牌山的 key，与训练对局的种子空间分开（与旧版 evaluate.py 相同）
SYMMETRIC = (1.0, 1.0 / 3.0, -1.0 / 3.0, -1.0)

DEFAULT_LUCK = {
    "enabled": True,
    "value_model": "../../models/value/vg_v2_20261015.pt",
    "grp": "../../models/grp/grp_v1_20261013.pt",
    "full_max_shanten": 1,  # 摸牌前向听 ≤ 这个值时枚举全部牌种
    "k_other": 4,  # 其余摸牌抽几张替代牌（0 = 不修正）
    "k_deal": 16,  # 配牌重新洗牌几次（0 = 不修正）
    "draw_seats": "all",  # all | challenger：修正谁的摸牌
    "batch": 2048,  # V_g 每次前向的局面数
    "diag_value_models": {"vh": "../../models/value/vh_v2_20261016.pt"},  # 挑战者自己摸牌处额外打分的模型（诊断用）
}
DEFAULT_SPRT = {"enabled": False, "format": None, "delta": 0.01, "alpha": 0.05, "beta": 0.05, "min_blocks": 20}
DEFAULT_RESOURCES = {
    "gpus": "auto",  # auto | "0,1"
    "play_threads": 3,  # 每张卡的对局线程
    "encode_threads": 5,  # 每张卡的编码线程
    "rayon_threads": 10,  # 每个进程的 rayon 线程（libriichi 对局时并行编码观测）
    "queue_games": 24,  # 每张卡等待编码 / 打分的牌谱上限（超过时对局线程等待）
    "max_rss_gb": 25.0,  # 每个进程的内存上限：超过时暂停对局，持续超过 5 分钟则退出（续跑即可）
    "keep_logs": True,  # 保留牌谱（gzip，每局约 15 KB）供分叉点诊断与复算
    "amp": True,
}


@dataclass
class Format:
    name: str
    kind: str  # 1v3 | mixed
    share: float
    opponent: str | None = None
    pool: list[str] = field(default_factory=list)
    primary: bool = False
    seed_offset: int = 0

    def opponents(self) -> list[str]:
        return [self.opponent] if self.kind == "1v3" else list(self.pool)


@dataclass
class EvalConfig:
    path: Path
    utility: tuple[float, float, float, float]
    reference: str | None
    challengers: dict[str, str]
    opponents: dict[str, str]
    formats: list[Format]
    seed_start: int
    block: int
    hours: float
    luck: dict
    sprt: dict
    resources: dict
    raw: dict

    @property
    def primary(self) -> Format:
        return next((f for f in self.formats if f.primary), self.formats[0])

    def format(self, name: str) -> Format:
        return next(f for f in self.formats if f.name == name)


def resolve_spec(spec: str, root: Path = HERE) -> str:
    """'kind:<相对 training/selfplay 的路径>' → 绝对路径。"""
    kind, path = spec.split(":", 1)
    p = Path(path)
    return f"{kind}:{p if p.is_absolute() else (root / p).resolve()}"


def resolve_path(path: str | None, root: Path = HERE) -> str | None:
    if not path:
        return None
    p = Path(path)
    return str(p if p.is_absolute() else (root / p).resolve())


def _seed_offset(name: str) -> int:
    # 由格式名决定、互不重叠的种子区间（每个格式 1,000,000 个种子）
    return (zlib.crc32(name.encode("utf-8")) % 997) * 1_000_000


def load(path: Path, *, challengers: dict[str, str] | None = None, reference: str | None = None,
         hours: float | None = None) -> EvalConfig:
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    util = raw.get("utility", "symmetric")
    utility = SYMMETRIC if util == "symmetric" else tuple(float(x) for x in util)
    if len(utility) != 4:
        raise ValueError("utility 要么是 symmetric，要么是一位..四位的 4 个效用")
    chal = dict(raw.get("challengers", {}))
    if challengers:
        chal.update(challengers)
    if not chal:
        raise ValueError("没有挑战者：在配置的 challengers 里写，或命令行 --challenger 名字=policy:<路径>")
    opponents = {}
    for name, o in raw.get("opponents", {}).items():
        o = {"spec": o} if isinstance(o, str) else o
        if o.get("enabled", True):
            opponents[name] = resolve_spec(o["spec"])
    clash = [n for n in set(opponents) & set(chal) if resolve_spec(chal[n]) != opponents[n]]
    if clash:
        raise ValueError(f"名字同时出现在挑战者和对手里、但权重不同：{sorted(clash)}")
    formats = []
    for f in raw.get("formats", []):
        f = dict(f)
        f.setdefault("seed_offset", _seed_offset(f["name"]))
        fmt = Format(**f)
        if fmt.kind not in ("1v3", "mixed"):
            raise ValueError(f"格式 {fmt.name}：kind 只能是 1v3 / mixed")
        if fmt.kind == "1v3" and fmt.opponent not in opponents:
            print(f"[配置] 格式 {fmt.name} 的对手 {fmt.opponent} 未启用，跳过这个格式")
            continue
        if fmt.kind == "mixed":
            fmt.pool = [p for p in fmt.pool if p in opponents]
            if not fmt.pool:
                print(f"[配置] 格式 {fmt.name} 的对手池为空，跳过")
                continue
        if fmt.share <= 0:
            continue
        formats.append(fmt)
    if not formats:
        raise ValueError("没有可用的对局格式")
    names = [f.name for f in formats]
    if len(set(names)) != len(names):
        raise ValueError(f"格式名重复：{names}")
    seeds = raw.get("seeds", {})
    luck = DEFAULT_LUCK | raw.get("luck", {})
    for k in ("value_model", "grp"):
        luck[k] = resolve_path(luck[k])
    luck["diag_value_models"] = {k: resolve_path(v) for k, v in (luck.get("diag_value_models") or {}).items()}
    if luck["draw_seats"] not in ("all", "challenger"):
        raise ValueError("luck.draw_seats 只能是 all / challenger")
    ref = reference or raw.get("reference")
    if ref is not None and ref not in chal:
        print(f"[配置] 参照 {ref} 不在挑战者里，不做配对比较")
        ref = None
    return EvalConfig(
        path=path, utility=utility, reference=ref,
        challengers={n: resolve_spec(s) for n, s in chal.items()}, opponents=opponents, formats=formats,
        seed_start=int(seeds.get("start", 3_000_000)), block=int(seeds.get("block", 16)),
        hours=float(hours if hours is not None else raw.get("budget", {}).get("hours", 3.0)),
        luck=luck, sprt=DEFAULT_SPRT | raw.get("sprt", {}), resources=DEFAULT_RESOURCES | raw.get("resources", {}),
        raw=raw,
    )


@dataclass(frozen=True)
class Unit:
    """一个评估单元：一种格式的一个种子块。所有挑战者都打这一块（同样的种子与对手安排）。"""
    fmt: str
    index: int  # 这种格式里的第几块

    @property
    def key(self) -> str:
        return f"{self.fmt}/{self.index:06d}"


def unit_seeds(cfg: EvalConfig, unit: Unit) -> range:
    f = cfg.format(unit.fmt)
    s = cfg.seed_start + f.seed_offset + unit.index * cfg.block
    return range(s, s + cfg.block)


def iter_units(cfg: EvalConfig):
    """评估单元的无限序列：各格式按 share 平滑加权轮转（任何时刻停下，各格式完成的块数都接近 share 比例）。"""
    total = sum(f.share for f in cfg.formats)
    current = {f.name: 0.0 for f in cfg.formats}
    counts = {f.name: 0 for f in cfg.formats}
    while True:
        for f in cfg.formats:
            current[f.name] += f.share
        best = max(cfg.formats, key=lambda f: current[f.name])
        current[best.name] -= total
        yield Unit(best.name, counts[best.name])
        counts[best.name] += 1


def unit_sequence(cfg: EvalConfig, n: int) -> list[Unit]:
    it = iter_units(cfg)
    return [next(it) for _ in range(n)]
