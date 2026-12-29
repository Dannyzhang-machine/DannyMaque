"""推演 Q 的数据（4080，q_v1）：在 rl_v1 的实战局面上，把候选动作各推演到本局结束，存成训练 Q 的数据块。

    python -m mjselfplay.qdata --config configs/q_v1.json --out runs/q_v1/data/train --hours 10
    python -m mjselfplay.qdata --config configs/q_v1.json --out runs/q_v1/data/test --hours 1 --test

一轮：
1. 对局：学习者 rl_v1（ε-贪心，与实战分布接近、又有一些多样性）对对手池（同 rl_v2/v3 的近贪心对手），duplicate 1v3；
2. 编码学习者座位的全部决策点（与强化学习同一套 encode_logs），算 rl_v1 的前几个动作与概率；
3. 选局面：rl_v1 次选概率 ≥ p_min 的"不确定"局面（候选 = 概率 ≥ p_min 的前 3 个），再按 control_frac 的预算
   抽一些首选确定的局面（候选 = 前 2 个），让 Q 也见过"差距大"的情况；
4. 推演（branch.Brancher，与 rl_v3 / rl_v4 训练内的推演相同）：每个候选 k 次、公共随机数，四家贪心打完本局
   （学习者座位 rl_v1，其余为这局原来的对手），价值 = 下一局开始时 GRP 给决策者的期望效用；
5. 写一个数据块 chunk_XXXXX.npz（后台线程压缩写盘，不耽误下一轮）。

测试集（--test）：不确定的局面等概率抽（weighting = uniform，换算成"每半庄多少名次"时有代表性），k = test_k（默认 16），
另外存定版 V_g（看得见他家手牌）与 V_h（自身视角）对每个候选的效用，在同一批局面上和新 Q 比较。种子区间与训练集分开。

续跑：重跑同一条命令，已有的数据块不动，从下一轮的种子接着打。可用内存低于 min_ram_gb 时写完当前块退出（退出码 75），
磁盘剩余低于 min_disk_gb 时停止采集（退出码 0）。
"""

from __future__ import annotations

import argparse
import copy
import json
import queue
import random
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import torch

from . import import_deps, trace
from .branch import DEFAULT_BRANCH, Brancher, select_positions
from .engines import PolicyEngine, load_policy
from .labels import _take, encode_logs, load_grp
from .league import League
from .rollout import play, run_slots, split_seeds
from .train_rl import RAM_EXIT, _device, _resolve, memory_gb, release_memory

import_deps()
from mjvalue.selfview import forward_sv  # noqa: E402
from mjvalue.td import forward_td  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
QDATA_KEY = 0x7164  # 牌山 key，与训练（0x7273）、评估（0x6576）分开
TEST_SEED_OFFSET = 50_000_000

DEFAULTS = {
    "models": {"policy": "../../models/policy/rl_v1_20261019.pt", "grp": "../../models/grp/grp_v1_20261013.pt",
               "vg": "../../models/value/vg_v2_20261015.pt", "vh": "../../models/value/vh_v2_20261016.pt"},
    "league": {"opponents": [], "snapshot_weight": 0.0, "self_weight": 0.3, "self_epsilon": 0.05, "max_cached": 3},
    "collect": {"seeds_per_round": 64, "opponents_per_round": 2, "play_threads": 4, "play_devices": "cuda:0,cuda:1",
                "learner_temperature": 1.0, "learner_epsilon": 0.05, "seed_base": 30_000_000, "control_frac": 0.1,
                "test_k": 16, "min_ram_gb": 10.0, "min_disk_gb": 30.0, "encode_threads": 0, "chunk": 1024,
                "critic_chunk": 512},
    "branch": dict(DEFAULT_BRANCH, enabled=True, k=2, budget_jobs=48000, max_seconds=240.0),
    "seed": 20261026,
}


def load_config(path: Path | None, overrides: list[str]) -> dict:
    """默认值 ← 配置文件 ← --set 节.项=值（值按 JSON 解析，解析不了当字符串）。"""
    cfg = json.loads(json.dumps(DEFAULTS))
    if path is not None:
        user = json.loads(Path(path).read_text(encoding="utf-8"))
        for k, v in user.items():
            if k.startswith("_"):
                continue
            if k not in cfg:
                raise SystemExit(f"{path} 中有未知配置节 {k}")
            cfg[k] = cfg[k] | v if isinstance(v, dict) else v
    for item in overrides:
        key, _, val = item.partition("=")
        sec, _, name = key.partition(".")
        try:
            val = json.loads(val)
        except json.JSONDecodeError:
            pass
        cfg[sec][name] = val
    return cfg


@torch.no_grad()
def policy_top(b: dict, policy, top_k: int, chunk: int, autocast) -> tuple[torch.Tensor, torch.Tensor]:
    """出牌模型（T=1）概率最大的 top_k 个动作与概率（同 labels._policy_outputs 的 top_a / top_p，只少算 π₀）。"""
    device = next(policy.parameters()).device
    ta, tp = [], []
    for s in range(0, b["action"].shape[0], chunk):
        c = _take(b, slice(s, s + chunk), device)
        with torch.autocast(device.type, dtype=autocast, enabled=autocast is not None):
            lg = policy(c["obs"], c["mask"], c["kan_select"]).float()
        p, a = torch.softmax(lg, -1).topk(min(top_k, lg.shape[1]), dim=-1)
        tp.append(p)
        ta.append(a)
    return torch.cat(ta), torch.cat(tp)


def control_positions(b: dict, uncertain: np.ndarray, n_jobs: int, k: int, rng: np.random.Generator,
                      fraction: float | None = None) -> tuple:
    """首选确定（次选 < p_min）、合法动作 ≥ 2 的局面里等概率抽，候选 = 前 2 个；推演次数不超过 n_jobs。"""
    keep = (b["mask"].sum(-1) > 1).cpu().numpy()
    pool = np.flatnonzero(keep & ~uncertain)
    n = int(len(pool) * fraction) if fraction is not None else min(len(pool), n_jobs // (2 * k))
    rows = rng.choice(pool, size=n, replace=False) if n else np.zeros(0, dtype=np.int64)
    top_a = b["top_a"].cpu().numpy()
    return rows, top_a[rows, :2]


@torch.no_grad()
def critic_candidates(b: dict, rows: np.ndarray, cand: np.ndarray, vg, vh, autocast,
                      chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """定版 V_g / V_h 的 Q 头对每个候选的期望效用 [P, C]（无效候选为 NaN）：把批里的动作换成候选再前向。"""
    device = next(vg.parameters()).device
    u = vh.perm_utility_self.to(device)
    P, C = cand.shape
    out_g, out_h = np.full((P, C), np.nan, np.float32), np.full((P, C), np.nan, np.float32)
    def score(s, end):
        r = torch.from_numpy(rows[s:end])
        c = _take(b, r, device)
        for ci in range(C):
            a = torch.from_numpy(cand[s:end, ci]).to(device)
            ok = (a >= 0).cpu().numpy()
            c["action"] = torch.where(a >= 0, a, c["action"])
            qg = torch.softmax(forward_td(vg, c, autocast)["q_logits"].float(), -1) @ u
            qh = torch.softmax(forward_sv(vh, c, autocast)["q_logits"].float(), -1) @ u
            out_g[s:end, ci] = np.where(ok, qg.cpu().numpy(), np.nan)
            out_h[s:end, ci] = np.where(ok, qh.cpu().numpy(), np.nan)

    s = 0
    while s < P:
        end = min(s + chunk, P)
        try:
            score(s, end)
        except torch.cuda.OutOfMemoryError:
            if chunk == 1:
                raise
        else:
            s = end
            continue
        chunk = max(1, chunk // 2)
        torch.cuda.empty_cache()
        print(f"候选打分显存不足，同一批改用 {chunk} 个局面重试", flush=True)
    return out_g, out_h


class ChunkWriter:
    """后台线程压缩写盘（一个块几百 MB，压缩十几秒）；队列最多排 2 个块，再多就让采集等一等，内存不会越积越多。"""

    def __init__(self, min_disk_gb: float):
        self.q: queue.Queue = queue.Queue(maxsize=2)
        self.min_disk_bytes = min_disk_gb * 2**30
        self.disk_stop = threading.Event()
        self.error: BaseException | None = None
        self.t = threading.Thread(target=self._run, name="chunk_writer", daemon=True)
        self.t.start()

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            path, arrays = item
            if self.disk_stop.is_set():
                continue
            try:
                with trace.current().span("qdata.write", positions=len(arrays["cand"])):
                    tmp = path.with_name(path.stem + ".tmp.npz")
                    np.savez_compressed(tmp, **arrays)
                    if shutil.disk_usage(path.parent).free < self.min_disk_bytes:
                        tmp.unlink()
                        self.disk_stop.set()
                        (path.parent / "DISK_STOP").write_text("未提交会跌破磁盘保留量的数据块\n", encoding="utf-8")
                        continue
                    tmp.replace(path)
            except BaseException as e:  # noqa: BLE001
                self.error = e

    def put(self, path: Path, arrays: dict):
        if self.error is not None:
            raise self.error
        self.q.put((path, arrays))

    def close(self):
        self.q.put(None)
        self.t.join()
        if self.error is not None:
            raise self.error


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--hours", type=float, default=0.0)
    ap.add_argument("--deadline", type=float, default=0.0, help="到这个时刻（Unix 秒）停")
    ap.add_argument("--rounds", type=int, default=0, help="最多这么多轮（测试用）")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="测试集：等概率抽不确定局面、k = test_k、存 V_g / V_h 的候选效用")
    mode.add_argument("--labels-only", action="store_true", help="保留全部不确定局面，只打 V_g / V_h 标签")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    mc, cc, bc = cfg["models"], cfg["collect"], dict(cfg["branch"])
    if cc["critic_chunk"] < 1 or not 0 <= cc["control_frac"] <= 1:
        ap.error("critic_chunk 必须为正，control_frac 必须在 [0, 1] 内")
    if args.test:
        bc |= {"k": int(cc["test_k"]), "weighting": "uniform"}
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    tracer = trace.install(out)
    t_start = time.time()
    deadline = min(x for x in (args.deadline or float("inf"), t_start + args.hours * 3600 if args.hours else float("inf")))
    device = _device(args.device if torch.cuda.is_available() else "cpu")
    autocast = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    paths = {k: _resolve(v) for k, v in mc.items()}
    missing = [f"{k}: {v}" for k, v in paths.items() if not v.exists()]
    if missing:
        raise SystemExit("缺少模型：\n  " + "\n  ".join(missing))
    policy = load_policy(paths["policy"], device)
    for p in policy.parameters():
        p.requires_grad_(False)
    grp = load_grp(paths["grp"], device)
    vg = vh = None
    if args.test or args.labels_only:
        from mjvalue.selfview import load_teacher  # noqa: PLC0415

        from .train_rl import load_selfview  # noqa: PLC0415

        vg, vh = load_teacher(paths["vg"], device), load_selfview(paths["vh"], device)
    league = League.from_config(cfg["league"], HERE)
    league.validate()

    n_slots = max(1, int(cc["play_threads"]))
    pd = cc["play_devices"]
    devs = [_device(d) for d in (pd.split(",") if isinstance(pd, str) else pd) if str(d).strip()]
    devs = [d if d.type != "cuda" or (device.type == "cuda" and d.index < torch.cuda.device_count()) else device
            for d in devs] or [device]
    slot_devices = [devs[k % len(devs)] for k in range(n_slots)]
    replicas = {d: copy.deepcopy(policy).to(d).eval() for d in set(slot_devices) if d != device}
    learners = [PolicyEngine(replicas.get(d, policy), d, name="learner", temperature=cc["learner_temperature"],
                             epsilon=cc["learner_epsilon"]) for d in slot_devices]
    self_opps = [PolicyEngine(replicas.get(d, policy), d, name="self", temperature=league.self_temperature,
                              epsilon=league.self_epsilon or 0.0) for d in slot_devices]
    from mjeval.config import SYMMETRIC  # noqa: PLC0415

    brancher = None if args.labels_only else Brancher(
        bc, paths["grp"], {d: replicas.get(d, policy) for d in dict.fromkeys(slot_devices)}, league, SYMMETRIC
    )
    done = sorted(out.glob("chunk_*.npz"))
    if done:
        prev = json.loads((out / "config.json").read_text(encoding="utf-8"))
        if prev.get("labels_only", False) != args.labels_only or prev.get("test", False) != args.test:
            ap.error("输出目录已有其他采集模式的数据块")
    (out / "config.json").write_text(json.dumps({"config": cfg, "branch_effective": bc, "test": args.test,
                                                "labels_only": args.labels_only},
                                                ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    r0 = (int(done[-1].stem.split("_")[1]) + 1) if done else 0
    kind = "仅打标签" if args.labels_only else f"每个候选推演 {bc['k']} 次"
    print(f"Q 数据 → {out}：从第 {r0} 轮开始，{kind}，"
          f"对手池 {[o.name for o, _ in league.train_pool()]}", flush=True)
    writer = ChunkWriter(cc["min_disk_gb"])
    rng = random.Random(cfg["seed"] + r0 + (1 if args.test else 0))
    per = max(1, cc["seeds_per_round"] // cc["opponents_per_round"])
    names = [o.name for o, _ in league.train_pool()]
    exit_code = 0
    r = r0
    try:
        while (not writer.disk_stop.is_set() and time.time() < deadline
               and (not args.rounds or r < r0 + args.rounds)):
            tracer.heartbeat()
            t0 = time.time()
            specs = league.sample(rng, cc["opponents_per_round"])
            parts = -(-n_slots // len(specs))
            base = cc["seed_base"] + (TEST_SEED_OFFSET if args.test else 0)
            tasks = []
            for j, spec in enumerate(specs):
                s0 = base + (r * cc["opponents_per_round"] + j) * per
                for c, (s, k) in enumerate(split_seeds(s0, per, parts)):
                    tasks.append((spec, s, k, out / "logs" / f"r{r:05d}_{j}_{c}"))

            def play_task(task, slot):
                spec, s, k, log_dir = task
                opp = self_opps[slot] if spec.kind == "self" else league.engine(spec, slot_devices[slot], slot=slot)
                with tracer.span("play.py_vs_py", opponent=spec.name, seeds=k):
                    g, _ = play(learners[slot], opp, seed_start=s, seed_count=k, key=QDATA_KEY, log_dir=log_dir)
                return g

            logs, log_specs = [], []
            for (spec, *_), g in zip(tasks, run_slots(tasks, n_slots, play_task)):
                logs += g
                log_specs += [spec] * len(g)
            t_play = time.time() - t0
            with tracer.span("encode_logs"):
                b, _, st = encode_logs(logs, grp, device, threads=cc["encode_threads"])
            b["top_a"], b["top_p"] = policy_top(b, policy, int(bc["max_cands"]), cc["chunk"], autocast)
            nprng = np.random.default_rng(cfg["seed"] * 7 + r)
            ctrl_jobs = int(bc["budget_jobs"] * cc["control_frac"]) if not args.test else 0
            budget = b["top_p"].numel() * int(bc["k"]) if args.labels_only else int(bc["budget_jobs"]) - ctrl_jobs
            sel = select_positions(b, dict(bc, budget_jobs=budget), nprng)
            c_rows, c_cand = control_positions(b, sel["uncertain"], ctrl_jobs, int(bc["k"]), nprng,
                                               cc["control_frac"] if args.labels_only else None)
            C = sel["cand"].shape[1] if sel["cand"].ndim == 2 else int(bc["max_cands"])
            c_cand = np.concatenate([c_cand, np.full((len(c_rows), C - 2), -1)], 1) if len(c_rows) else np.zeros((0, C), np.int64)
            rows = np.concatenate([sel["rows"], c_rows]).astype(np.int64)
            cand = np.concatenate([sel["cand"].reshape(-1, C), c_cand]).astype(np.int64)
            control = np.concatenate([np.zeros(len(sel["rows"]), bool), np.ones(len(c_rows), bool)])
            t1 = time.time()
            rollout_arrays = {}
            n_err = n_jobs = 0
            if brancher is not None:
                with tracer.span("branch.run"):
                    seconds = min(float(bc["max_seconds"]), max(0.0, deadline - time.time()))
                    if seconds <= 0:
                        shutil.rmtree(out / "logs", ignore_errors=True)
                        break
                    res = brancher.run(logs, log_specs, b, {"rows": rows, "cand": cand}, r, max_seconds=seconds)
                done_rows = np.isfinite(res["u"]).any((1, 2))  # 没推演到的局面整行是 NaN
                rows, cand, control = rows[done_rows], cand[done_rows], control[done_rows]
                rollout_arrays = {"u": res["u"][done_rows], "k": np.int64(bc["k"])}
                n_err, n_jobs = int(res["errors"]), int(res["jobs"])
                del res
            t_branch = time.time() - t1
            rt = torch.from_numpy(rows)

            def take(key):
                v = b[key]
                return v[rt.to(v.device)].cpu().numpy()

            keep_n = int((b["mask"].sum(-1) > 1).sum())
            arrays = {
                "obs": take("obs").astype(np.float16), "mask": take("mask"), "kan_select": take("kan_select"),
                "cand": cand.astype(np.int16), **rollout_arrays,
                "top_p": take("top_p")[:, :C].astype(np.float32), "control": control,
                **{k: take(k).astype(np.int16) for k in ("at_turn", "shanten", "kyoku", "seat", "step") if k in b},
                "opponent": np.array([names.index(log_specs[g].name) if log_specs[g].name in names else -1
                                      for g in take("game_ref")], np.int8),
                "n_games": np.int64(len(logs)), "n_decisions": np.int64(keep_n),
                "n_uncertain": np.int64(sel["n_uncertain"]), "opponent_names": np.array(names),
                "round": np.int64(r),
            }
            if vg is not None:
                with tracer.span("qdata.critics"):
                    arrays["u_qg"], arrays["u_qh"] = critic_candidates(b, rows, cand, vg, vh, autocast,
                                                                       cc["critic_chunk"])
            writer.put(out / f"chunk_{r:05d}.npz", arrays)
            del b, arrays
            shutil.rmtree(out / "logs", ignore_errors=True)
            rss = release_memory()
            _, avail = memory_gb()
            free_gb = shutil.disk_usage(out).free / 2**30
            print(f"轮 {r}：{len(logs)} 局，学习者决策 {keep_n}，不确定 {sel['n_uncertain']}，保存 {len(rows)} 个局面"
                  f"（其中首选确定 {int(control.sum())}）、{n_jobs} 次，失败 {n_err}；"
                  f"对局 {t_play:.0f}s 推演 {t_branch:.0f}s 共 {time.time() - t0:.0f}s；内存 {rss:.1f} GB（可用 {avail:.0f} GB）"
                  f" 磁盘剩 {free_gb:.0f} GB", flush=True)
            r += 1
            if avail < cc["min_ram_gb"]:
                print(f"!! 可用内存 {avail:.1f} GB < {cc['min_ram_gb']} GB：退出（退出码 {RAM_EXIT}），重跑同一条命令续采", flush=True)
                exit_code = RAM_EXIT
                break
            if free_gb < cc["min_disk_gb"]:
                print(f"!! 磁盘只剩 {free_gb:.0f} GB：停止采集", flush=True)
                (out / "DISK_STOP").write_text(f"{free_gb:.1f}\n", encoding="utf-8")
                break
            if r % 10 == 0:
                tracer.memory(r)
    finally:
        writer.close()
        tracer.close()
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
