"""五个模型一个池子，共用对局。

    python -m mjselfplay.train_league --config configs/league.json --out runs/league --target 25

一轮：
1. 四席各从 n 个模型里取一个，n^4 种坐法各打一场（5 个模型 625 场，每个模型恰好坐 500 席），每场一副新牌山。
   四席都按概率（T=1）出牌，每一席都给坐在那里的模型出训练数据；
2. 逐个模型：取它自己那些席位的决策点，选局面、分叉续打，按它自己的计分结算。续打时四家都取首选，用本轮开始时的权重；
3. 逐个模型做一次 PPO。五个模型都用本轮开始时的权重收集数据，所以先后次序不影响数据。

编码、续打、更新三段流水线并行：每张卡一个续打进程，按块领任务，先做完的多领。
"""
from __future__ import annotations

import argparse
import faulthandler
import itertools
import json
import queue
import random
import shutil
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import import_deps, load_libriichi
from .branch import branch_targets, select_positions
from .branch_service import Service, request, save_weights
from .engines import PolicyEngine, cuda_work, load_policy
from .labels import _take, attach_model_outputs, encode_logs, load_grp
from .monitor import play_style
from .ppo_inputs import PPOInputs, PPOReplicas
from .rollout import run_slots
from .table_pool import TableLog

import_deps()
from mjvalue.common import atomic_save  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
KEY = 0x7273
RAM_EXIT, STOP_EXIT = 75, 76


def seatings(n, rng):
    out = list(itertools.product(range(n), repeat=4))
    rng.shuffle(out)
    return out


def deal_tasks(quads, first_wall, devices):
    """Keep table order and wall IDs independent of the number of workers."""
    if devices < 1 or not len(quads):
        raise ValueError("Both devices and tables must be nonempty")
    count = min(devices, len(quads))
    cuts = [len(quads) * i // count for i in range(count + 1)]
    return [(i, quads[a:b], list(range(first_wall + a, first_wall + b)))
            for i, (a, b) in enumerate(zip(cuts, cuts[1:]))]


def games_of(logs, m):
    """坐着模型 m 的场，以及它坐的席位（可能不止一席）。"""
    return [TableLog(g.path, [s for s in range(4) if g.table[s] == m], g.opponent, g.seed, g.table)
            for g in logs if m in g.table]


def play(engines, quads, walls, log_dir, points, seed):
    log_dir.mkdir(parents=True)
    for i, e in enumerate(engines):
        e.branch_actions_only = False
        e.seed(seed * 31 + i)
    names = [f"{w}.json.gz" for w in walls]
    res = load_libriichi().arena.Table(log_dir=str(log_dir)).play(engines, [list(q) for q in quads], [(w, KEY) for w in walls], names)
    logs = [TableLog(log_dir / n, [], "|".join(points[i] for i in q), w, tuple(q)) for n, q, w in zip(names, quads, walls)]
    return logs, np.array([list(r[1]) for r in res], dtype=np.int64)


def ppo_step(policy, optimizer, b, pc, device, autocast, replicas=()):
    """与 train_rl 的纯续打分支相同：只用续打过的局面，每个有效批更新一次。"""
    keep = b["mask"].sum(-1) > 1
    rows = torch.nonzero(b["roll_mask"] & keep).squeeze(1)
    b["pg_w"] = torch.zeros(keep.shape[0], device=device)
    batch = _take(dict(b, adv=torch.zeros(keep.shape[0], device=device)), rows.cpu(), device)
    batch["roll_weight"] = torch.ones_like(batch["pg_w"])
    n, eff, stats, steps = len(rows), pc["minibatch"] * pc["accum"], {}, 0
    group = PPOReplicas(policy, replicas)
    inputs = PPOInputs(batch, group.devices, enabled=True, dtype=autocast, reserve_gib=pc["reserve_gb"])
    for model in group.models:
        model.train()
    try:
        for _ in range(pc["epochs"]):
            perm = torch.randperm(n, device=device)
            for s in range(0, n, eff):
                big = perm[s:s + eff]
                denom = torch.tensor(float(len(big)), device=device)
                optimizer.zero_grad(set_to_none=True)
                group.begin(denom)
                part = {}
                for m0 in range(0, len(big), pc["minibatch"]):
                    idx = big[m0:m0 + pc["minibatch"]]
                    st = group.backward(inputs, idx, autocast, defer_sync=True, temperature=1.0,
                                        clip=pc["clip"], kl_coef=0.0, ent_coef=0.0)
                    for k, v in st.items():
                        part[k] = part.get(k, 0) + v
                group.reduce()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), pc["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
                group.broadcast()
                steps += 1
                for k, v in part.items():
                    stats.setdefault(k, []).append(v)
    finally:
        for model in group.models:
            model.eval()
        inputs.close()
    return {k: float(torch.stack(v).mean()) for k, v in stats.items()} | {"steps": steps, "rows": n}


class Learner:
    def __init__(self, cfg, out, service_dir, devices, *, parallel_ppo=False):
        self.parallel_ppo = parallel_ppo
        self.cfg, self.out, self.devices = cfg, out, devices
        self.points = list(cfg["points"])
        self.utility = [np.asarray(cfg["points"][p], dtype=np.float64) for p in self.points]
        d = devices[0]
        self.policies = [load_policy(HERE / cfg["start"], d) for _ in self.points]
        self.optim = [torch.optim.AdamW(p.parameters(), lr=cfg["ppo"]["lr"], weight_decay=0.0) for p in self.policies]
        self.rng, self.nprng, self.done = random.Random(cfg["seed"]), np.random.default_rng(cfg["seed"]), 0
        torch.manual_seed(cfg["seed"])
        if (out / "last.pt").exists():
            self.load(torch.load(out / "last.pt", map_location="cpu", weights_only=False))
        self.copies = {d: self.policies}
        for e in devices[1:]:
            self.copies[e] = [load_policy(HERE / cfg["start"], e) for _ in self.points]
        self.sync()
        self.engines = {e: [PolicyEngine(p, e, name=n, temperature=1.0) for n, p in zip(self.points, ps)]
                        for e, ps in self.copies.items()}
        grp = (HERE / cfg["grp"]).resolve()
        self.grp = load_grp(grp, d)
        self.paths = self.export()
        self.services = [Service(cfg["branch"], cfg["service"], service_dir, grp, self.utility[0], e, self.paths[0], self.paths[1:])
                         for e in devices]
        self.autocast = torch.bfloat16 if torch.cuda.is_bf16_supported() else None

    def load(self, ck):
        if ck["points"] != self.points:
            raise ValueError("断点里的模型与配置不同")
        for p, o, n in zip(self.policies, self.optim, self.points):
            p.load_state_dict(ck["models"][n]); o.load_state_dict(ck["optimizers"][n])
        self.rng.setstate(ck["rng"]); self.nprng.bit_generator.state = ck["numpy_rng"]
        torch.set_rng_state(ck["torch_rng"])
        # Old checkpoints contain only the primary GPU state.
        for device, state in zip(self.devices, ck.get("cuda_rngs", [ck["cuda_rng"]])):
            torch.cuda.set_rng_state(state, device)
        self.done = ck["iteration"]
        print(f"从第 {self.done} 轮续训", flush=True)

    def save(self):
        atomic_save(dict(iteration=self.done, points=self.points, models={n: p.state_dict() for n, p in zip(self.points, self.policies)},
                         optimizers={n: o.state_dict() for n, o in zip(self.points, self.optim)}, rng=self.rng.getstate(),
                         numpy_rng=self.nprng.bit_generator.state, torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state(self.devices[0]),
                         cuda_rngs=[torch.cuda.get_rng_state(d) for d in self.devices]), self.out / "last.pt")

    def snapshot(self):
        for n, p in zip(self.points, self.policies):
            f = self.out / "snapshots" / n / f"it{self.done:05d}.pt"
            f.parent.mkdir(parents=True, exist_ok=True)
            atomic_save(dict(model=p.state_dict(), config=p.cfg.to_dict(), kind="policy_rl", iteration=self.done, point=n), f)

    def sync(self):
        for d, ps in self.copies.items():
            if ps is not self.policies:
                with cuda_work(d), torch.no_grad():
                    for a, b in zip(ps, self.policies):
                        a.load_state_dict(b.state_dict())

    def export(self):
        """本轮开始时的权重，文件名带轮次。续打进程据此判断要不要重写。"""
        folder = self.out / "weights"
        folder.mkdir(exist_ok=True)
        paths = [folder / f"r{self.done:05d}_{n}.pt" for n in self.points]
        for p, f in zip(self.policies, paths):
            save_weights(p, f)
        for f in folder.glob("r*.pt"):
            if f not in paths:
                f.unlink()
        return [str(f) for f in paths]

    def round(self):
        cfg, it, t0 = self.cfg, self.done, time.time()
        folder = self.out / "logs" / f"it{it:05d}"
        shutil.rmtree(self.out / "logs", ignore_errors=True)
        quads = seatings(len(self.points), self.rng)
        if cfg.get("limit_games"):
            quads = quads[:cfg["limit_games"]]
        w0 = cfg["walls"] + it * len(self.points) ** 4
        tasks = deal_tasks(quads, w0, len(self.devices))
        parts = run_slots(tasks, len(tasks), lambda t, _: play(self.engines[self.devices[t[0]]], t[1], t[2], folder / str(t[0]),
                                                               self.points, it * 100 + t[0]))
        logs = [g for p, _ in parts for g in p]
        ranks, seats = np.concatenate([r for _, r in parts]), np.array(quads)
        t_play = time.time() - t0

        n = len(self.points)
        ready, results = [Future() for _ in range(n)], [None] * n
        todo, slots, stop = queue.Queue(), threading.Semaphore(2), threading.Event()  # 内存里最多两个模型的整批观测
        errors = []

        def fail(e):
            errors.append(e); stop.set()
            for f in ready:
                if not f.done():
                    f.set_exception(e)

        def encode():
            try:
                for m in range(n):
                    slots.acquire()
                    if stop.is_set():
                        return
                    t = time.time()
                    mine = games_of(logs, m)
                    b, _, st = encode_logs(mine, self.grp, self.devices[0], threads=cfg["encode_threads"], with_oracle=False, with_tokens=False)
                    attach_model_outputs(b, policy=self.policies[m], reference=None, vg=None, vh=None, temperature=1.0,
                                         autocast_dtype=self.autocast, chunk=128, top_k=b["mask"].shape[1])
                    sel = select_positions(b, cfg["branch"], self.nprng)
                    P, C = sel["cand"].shape
                    if not P:
                        raise RuntimeError(f"{self.points[m]} 没有可续打的局面")
                    K = cfg["branch"]["k"]
                    res = dict(u=np.full((P, C, K), np.nan, np.float32), ranks=np.full((P, C, K, 4), np.nan, np.float32),
                               steps=np.full((P, C, K), -1, np.int32), jobs=0, errors=0, error_examples=[], done=0, seconds=0.0)
                    chunks = [c for c in np.array_split(np.arange(P), cfg["chunks"]) if len(c)]
                    left = [len(chunks)]
                    results[m] = (b, sel, res, st, time.time() - t)
                    for c in chunks:
                        q = request(mine, b, sel["rows"][c], sel["cand"][c], c, it * n + m, float(cfg["branch"]["max_seconds"]),
                                    weights=self.paths[0], paths=self.paths[1:], versioned=True, utility=self.utility[m])
                        todo.put((m, c, q, left))
            except BaseException as e:  # noqa: BLE001
                fail(e)
            finally:
                for _ in self.services:
                    todo.put(None)

        lock = threading.Lock()
        busy = [0.0] * len(self.services)

        def serve(i):
            try:
                while (item := todo.get()) is not None and not stop.is_set():
                    m, c, q, left = item
                    t = time.time()
                    r = self.services[i].ask(q)
                    busy[i] += time.time() - t
                    with lock:
                        if stop.is_set():
                            return
                        res = results[m][2]
                        for k in ("u", "ranks", "steps"):
                            res[k][c] = r[k]
                        for k in ("jobs", "errors", "done"):
                            res[k] += r[k]
                        res["error_examples"] += r["error_examples"]
                        res["seconds"] += time.time() - t
                        left[0] -= 1
                        if not left[0]:
                            ready[m].set_result(None)
            except BaseException as e:  # noqa: BLE001
                fail(e)

        threads = [threading.Thread(target=encode, name="encode", daemon=True)] + [
            threading.Thread(target=serve, args=(i,), name=f"serve{i}", daemon=True) for i in range(len(self.services))]
        for t in threads:
            t.start()
        rows = []
        t_wait = t_ppo = 0.0
        for m, name in enumerate(self.points):
            t = time.time()
            ready[m].result()
            t_wait += time.time() - t
            b, sel, res, st, sec = results[m]
            if res["errors"] or res["done"] != len(sel["rows"]):
                e = RuntimeError(f"{name}：续打失败 {res['errors']}，完成 {res['done']}/{len(sel['rows'])}：{res['error_examples'][:1]}")
                fail(e); raise e
            self.record_ranks(it + 1, name, b, sel, res, self.utility[m])
            info = branch_targets(b, sel, res, cfg["branch"]["adv_scale"])
            t = time.time()
            # Table play has finished. Branch workers read frozen exports, so the
            # other devices' table models can now serve as trainable replicas.
            mirrors = [self.copies[d][m] for d in self.devices[1:]] if self.parallel_ppo else []
            ppo = ppo_step(self.policies[m], self.optim[m], b, cfg["ppo"], self.devices[0], self.autocast, mirrors)
            t_ppo += time.time() - t
            r = ranks[seats == m]
            rows.append(dict(iteration=it + 1, point=name, seats=int(len(r)), avg_rank=float(r.mean() + 1),
                             rank_rate=(np.bincount(r, minlength=4) / len(r)).tolist(), utility=float(self.utility[m][r].mean()),
                             samples=st["samples"], uncertain=sel["n_uncertain"], selected=len(sel["rows"]), jobs=res["jobs"], errors=0,
                             gpu_seconds=res["seconds"], encode_seconds=sec, play=play_style(b), branch=info, **ppo))
            results[m] = None
            del b, sel, res
            slots.release()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        self.done = it + 1
        self.sync()
        self.paths = self.export()
        import psutil
        total = time.time() - t0
        timing = dict(iteration=self.done, ppo_gpus=len(self.devices) if self.parallel_ppo else 1, games=len(logs), seconds=total, play=t_play, wait=t_wait, ppo=t_ppo, service_busy=busy,
                      jobs=sum(r["jobs"] for r in rows), rss_gb=psutil.Process().memory_info().rss / 2**30,
                      ram_available_gb=psutil.virtual_memory().available / 2**30,
                      gpu_used_gb=[(a - f) / 2**30 for f, a in (torch.cuda.mem_get_info(d) for d in self.devices)], time=time.time())
        with (self.out / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        with (self.out / "rounds.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(timing) + "\n")
        print(f"第 {self.done} 轮  {total:.0f} 秒（对局 {t_play:.0f}，更新 {t_ppo:.0f}，续打 {timing['jobs']} 次，各卡忙 "
              f"{'/'.join(f'{x:.0f}' for x in busy)}）  可用内存 {timing['ram_available_gb']:.0f} GB", flush=True)
        for r in rows:
            print(f"   {r['point']:4s} 顺位 {r['avg_rank']:.3f}  自己计分 {r['utility']:+.3f}  放铳 {r['play']['deal_in']:.3f} 和了 {r['play']['win']:.3f}"
                  f" 副露 {r['play']['call']:.3f}  熵 {r['entropy']:.3f}  KL {r['approx_kl_old']:.5f}  续打局面 {r['branch']['positions']}", flush=True)
        shutil.rmtree(self.out / "logs", ignore_errors=True)
        return timing

    def record_ranks(self, it, name, b, sel, res, u):
        """续打的名次分布，可以按任何计分重算。"""
        d = self.out / "branch_ranks"
        d.mkdir(exist_ok=True)
        rows = sel["rows"]
        match = b["top_a"][rows].cpu().numpy()[:, None, :] == sel["cand"][:, :, None]
        p = np.where(sel["cand"] >= 0, (match * b["top_p"][rows].cpu().numpy()[:, None, :]).sum(2), 0.0)
        rank = np.full(res["ranks"].shape[:2] + (4,), np.nan, np.float32)
        ok = sel["cand"] >= 0
        rank[ok] = res["ranks"][ok].mean(1)
        np.savez_compressed(d / f"it{it:05d}_{name}.npz", rank=rank, u=res["u"], cand=sel["cand"].astype(np.int16), p=p.astype(np.float32),
                            utility=u, audit=sel["audit"], explore=sel["explore"],
                            turn=b["at_turn"][rows].cpu().numpy().astype(np.int16), shanten=b["shanten"][rows].cpu().numpy().astype(np.int16))

    def close(self):
        for s in self.services:
            s.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target", type=int, required=True)
    ap.add_argument("--seed", type=int); ap.add_argument("--walls", type=int)
    ap.add_argument("--parallel-ppo", action="store_true", help="Shard PPO across all visible game devices")
    ap.add_argument("--mini", action="store_true", help="跑通测试：100 场、每个模型 400 个局面")
    ap.add_argument("--stop-file", type=Path, default=Path("runs/STOP"))
    a = ap.parse_args(argv)
    devices = [torch.device("cuda", i) for i in range(torch.cuda.device_count())]
    if not devices:
        ap.error("The league needs CUDA. Check CUDA_VISIBLE_DEVICES.")
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    cfg.update({k: v for k, v in dict(seed=a.seed, walls=a.walls).items() if v is not None})
    cfg["branch"]["seed"] = cfg["seed"]
    if a.mini:
        cfg["limit_games"] = 100
        cfg["branch"].update(max_positions=400)
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = a.out / "config.json"
    if meta.exists() and json.loads(meta.read_text(encoding="utf-8")) != cfg:
        raise SystemExit("配置与这个目录里的不同，请换目录")
    meta.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    learner = Learner(cfg, a.out, (HERE / cfg["service"]["service"]).resolve(), devices, parallel_ppo=a.parallel_ppo)
    code = 0
    try:
        while learner.done < a.target:
            if a.stop_file.exists():
                code = STOP_EXIT; break
            if shutil.disk_usage(a.out).free < 15 * 2**30:
                raise RuntimeError("磁盘剩余不足 15 GB")
            faulthandler.dump_traceback_later(5400, exit=True)  # 一轮卡住 90 分钟就写栈退出，由脚本续训
            t = learner.round()
            learner.save()
            if learner.done % cfg["snapshot_every"] == 0 or learner.done == a.target:
                learner.snapshot()
            faulthandler.cancel_dump_traceback_later()
            if t["ram_available_gb"] < 8:
                code = RAM_EXIT; break
    finally:
        learner.close()
    if not code:
        (a.out / f"DONE_{a.target}").write_text(time.strftime("%F %T") + "\n")
        print("完成。", flush=True)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
