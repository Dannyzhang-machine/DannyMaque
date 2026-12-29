"""用独立的 GPU 牌效服务做训练里的分叉续打（一卡一个常驻进程）。

选局面、候选和随机种子仍由 branch / branch_selection 决定，这里只替换“打到本局结束”这一步：
FrozenArena 负责对局与推理，Valuer 估名次分布。返回值的字段与 ProcessBrancher 相同。
服务要求冻结权重，所以每轮续打前把学习者（和换了快照的对手）的新权重原地写进它的引擎，见 refresh。
"""
from __future__ import annotations

import atexit
import os
import signal
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SEED = (1_000_003, 7_919, 104_729)


def refresh(engine, state):
    """把一份 fp32 权重写进已预排卷积、已录图的引擎。逐个张量核对名字与形状。"""
    import torch
    used = set()
    with torch.no_grad(), torch.cuda.device(engine.device), torch.cuda.stream(engine.stream):
        for name, dst in engine.model.state_dict().items():
            if name.endswith(".suits"):
                key = name[:-len("suits")] + "suited.weight"
                src = state[key]
            elif name.endswith(".honors"):
                key = name[:-len("honors")] + "honor.weight"
                src = state[key].unsqueeze(2)
            else:
                key, src = name, state[name]
            if src.shape != dst.shape:
                raise ValueError(f"{name}: {tuple(src.shape)} != {tuple(dst.shape)}")
            dst.copy_(src.to(engine.device).to(dst.dtype))
            used.add(key)
        torch.cuda.synchronize(engine.device)
    if used != set(state):
        raise ValueError(f"没有写入的权重：{sorted(set(state) - used)[:5]}")


def slices(cand, k, jobs):
    """按次序切成任务数不超过 jobs 的段；一个局面不拆开。"""
    cost = (cand >= 0).sum(1) * k
    out, start, total = [], 0, 0
    for i, c in enumerate(cost):
        if i > start and total + c > jobs:
            out.append(np.arange(start, i)); start, total = i, 0
        total += int(c)
    if start < len(cost):
        out.append(np.arange(start, len(cost)))
    return out


class Runner:
    def __init__(self, init):
        import torch
        self.cfg, self.pool = init["cfg"], init["pool"]
        self.device = torch.device(init["device"])
        self.paths = [None, *init["paths"]]
        from arena import FrozenArena
        start = time.monotonic()
        self.ar = FrozenArena([f"policy:{init['weights']}"] + [f"policy:{p}" for p in init["paths"]], self.device.index)
        self.service = self.ar.start_service(workers=int(self.pool["producers"]))
        from mjeval.rollout import Valuer
        self.valuer = Valuer(init["grp"], init["utility"], self.device)
        self.prep = ThreadPoolExecutor(1, thread_name_prefix="prepare")
        self.load_seconds = time.monotonic() - start
        self.texts = {}

    def update(self, weights, paths, versioned=False):
        """versioned：学习者权重每轮换文件名，路径没变就不用重写。"""
        import torch
        for i, p in enumerate([weights, *paths]):
            if (i == 0 and not versioned) or p != self.paths[i]:
                refresh(self.ar.engines[i], torch.load(p, map_location="cpu", weights_only=False)["model"])
                self.paths[i] = p

    def prepare(self, idx, r):
        from .branch import kyoku_lines
        hands, where, positions, jobs, ref = [], {}, [], [], []
        K = int(self.cfg["k"])
        for n, j in enumerate(idx):
            g, e, s = int(r["game"][j]), int(r["event"][j]), int(r["seat"][j])
            lines = r["texts"][g][0]
            kl = kyoku_lines(lines, e)
            positions.append((len(hands), len(kl) - 1, s))
            hands.append(kl)
            for c, a in enumerate(r["cand"][j]):
                if a < 0:
                    continue
                for k in range(K):
                    # 与 branch.Brancher 相同：同一局面、同一个 k，各候选共用一副重洗的牌
                    seed = (r["base"] + (int(r["root_ids"][j]) + 1) * SEED[0] + k * SEED[2]) % (1 << 63)
                    jobs.append((n, int(a), seed, list(r["tables"][g])))
                    ref.append((j, c, k))
        return self.ar.prepare_branches(hands, positions), jobs, ref

    def run(self, q):
        from mjgrp.extract import extract_text
        begin = time.monotonic()
        self.update(q["weights"], q["paths"], q.get("versioned", False))
        if "utility" in q:
            self.valuer.u = np.asarray(q["utility"], dtype=np.float64)
        cand, K = q["cand"], int(self.cfg["k"])
        P, C = cand.shape
        # 同一场会被几个请求用到，只保留这一批目录里的
        folder = {g.path.parent for g in q["logs"]}
        self.texts = {k: v for k, v in self.texts.items() if k.parent in folder}
        texts = {}
        for g in np.unique(q["game"]):
            log = q["logs"][int(g)]
            if log.path not in self.texts:
                text = log.text()
                self.texts[log.path] = ([x for x in text.split("\n") if x.strip()],
                                        extract_text(text).boundaries.astype(np.int64))
            texts[int(g)] = self.texts[log.path]
        r = dict(q, texts=texts, base=(int(self.cfg["seed"]) * SEED[0] + q["iteration"] * SEED[1]) % (1 << 61))
        out = dict(u=np.full((P, C, K), np.nan, np.float32), ranks=np.full((P, C, K, 4), np.nan, np.float32),
                   steps=np.full((P, C, K), -1, np.int32), jobs=0, errors=0, error_examples=[], done=0)
        parts = slices(cand, K, int(self.pool["slice_jobs"]))
        sim = grp = 0.0
        ahead = self.prep.submit(self.prepare, parts[0], r) if parts else None
        for n, idx in enumerate(parts):
            if time.monotonic() - begin > q["max_seconds"]:
                break
            cache, jobs, ref = ahead.result()
            ahead = self.prep.submit(self.prepare, parts[n + 1], r) if n + 1 < len(parts) else None
            t = time.monotonic()
            res = self.ar.run_branches(cache, jobs)
            if len(res) != len(jobs):
                raise RuntimeError("续打结果数量不对")
            t2 = time.monotonic()
            items = [(texts[int(q["game"][j])][1], int(q["kyoku"][j]), int(q["seat"][j]), x) for (j, _, _), x in zip(ref, res)]
            values, ranks = self.valuer.values_ranks(items)
            a = tuple(np.array(ref).T)
            out["u"][a], out["ranks"][a], out["steps"][a] = values, ranks, [x[6] for x in res]
            bad = [x[0] for x in res if x[0]]
            out["jobs"] += len(jobs); out["errors"] += len(bad); out["done"] += len(idx)
            out["error_examples"] += [x[:300] for x in bad[:5 - len(out["error_examples"])]]
            sim += t2 - t; grp += time.monotonic() - t2
        if ahead is not None:
            ahead.result()
        import torch
        out["worker"] = dict(pid=os.getpid(), seconds=time.monotonic() - begin, sim_seconds=sim, grp_seconds=grp,
                             load_seconds=self.load_seconds, jobs=out["jobs"], done=out["done"],
                             peak_reserved=torch.cuda.max_memory_reserved(self.device), graph=list(self.service.sizes),
                             rows=self.service.stats["rows"], calls=self.service.stats["calls"])
        return out

    def close(self):
        self.prep.shutdown()
        self.ar.close()


def child_environment(pool, tree):
    """训练主进程的对局路径用另一套开关，进到服务前逐个清掉。"""
    for name in ("MJ_GPU_SP_LIBRARY", "MJ_INFERENCE_TRANSFER_DTYPE", "MJ_OVERLAP_GRAPH_INPUT", "MJ_HAND_ANALYSIS_CACHE",
                 "MJ_SHANTEN_CACHE_ENTRIES", "MJ_SP_CACHE_ENTRIES"):
        os.environ.pop(name, None)
    os.environ.update(MJ_FAST_EVAL="1", MJ_POLICY_FP32_GUARD_MARGIN="0", MJ_GRAPH_FIXED_BATCH="64", SPB_DEPTH="2",
                      SPB_POLICY_PACK="1", RAYON_NUM_THREADS=str(pool["rayon"]),
                      MAQUE_TRAIN_DIR=str(tree), MAQUE_ROOT=str(tree.parent))


def _main(conn, init, parent):
    try:
        if sys.platform.startswith("linux"):
            import ctypes
            ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0)  # 训练进程被杀时跟着退出
            if os.getppid() != parent:
                return
        child_environment(init["pool"], Path(init["tree"]))
        if "libriichi" in sys.modules:
            raise RuntimeError("续打进程已加载训练用的 libriichi")
        sys.path.insert(0, init["service"])
        import torch
        torch.set_num_threads(1)
        torch.cuda.set_device(torch.device(init["device"]))
        from . import import_deps
        import_deps()
        runner = None
        while (q := conn.recv()) is not None:
            runner = runner or Runner(init)
            conn.send({"result": runner.run(q)})
        if runner is not None:
            runner.close()
    except EOFError:
        pass
    except BaseException:
        error = traceback.format_exc()
        print(error, file=sys.stderr, flush=True)
        try:
            conn.send({"error": error})
        except OSError:
            pass


class Service:
    """一张卡上的续打进程。weights / paths 是启动时装载的权重，之后随请求更新。"""

    def __init__(self, cfg, pool, service, grp_path, utility, device, weights, paths):
        import torch.multiprocessing as mp
        self.cfg = cfg
        init = dict(cfg=dict(cfg), pool=dict(pool), service=str(service), grp=str(grp_path), utility=list(utility),
                    device=str(device), paths=[str(p) for p in paths], weights=str(weights),
                    tree=str(Path(__file__).resolve().parents[1]))
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_main, args=(child, init, os.getpid()), daemon=True)
        self._proc.start()
        child.close()
        self._first = True
        atexit.register(self.close)

    def ask(self, q):
        from multiprocessing.connection import wait
        self._conn.send(q)
        # 首次要装载权重、录图；其余时间只留给最后一段做完
        ready = wait([self._conn, self._proc.sentinel], q["max_seconds"] + (1200 if self._first else 600))
        if self._conn not in ready:
            self.close()
            raise RuntimeError("续打进程退出或超时")
        answer = self._conn.recv()
        if "error" in answer:
            raise RuntimeError(answer["error"])
        self._first = False
        return answer["result"]

    def close(self):
        if self._proc is None:
            return
        proc, self._proc = self._proc, None
        try:
            self._conn.send(None)
        except OSError:
            pass
        proc.join(20)
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
        self._conn.close()
        atexit.unregister(self.close)


def request(logs, batch, rows, cand, root_ids, iteration, max_seconds, **extra):
    take = lambda k: batch[k][rows].detach().cpu().numpy()
    return dict(logs=logs, tables=[g.table for g in logs], game=take("game_ref"), seat=take("seat"), kyoku=take("kyoku"),
                event=take("event_idx"), cand=cand, root_ids=root_ids, iteration=iteration, max_seconds=max_seconds, **extra)


class ServiceBrancher:
    """单线训练用，与 ProcessBrancher 同样的 run 接口。paths 由训练循环在每轮续打前更新。"""

    def __init__(self, cfg, pool, service, grp_path, policy, utility, device, paths):
        self.cfg, self.policy, self.paths = cfg, policy, [str(p) for p in paths]
        self._dir = tempfile.TemporaryDirectory(prefix="mjservice-")
        self._weights = Path(self._dir.name) / "policy.pt"
        save_weights(self.policy, self._weights)
        self._service = Service(cfg, pool, service, grp_path, utility, device, self._weights, self.paths)

    def run(self, logs, log_specs, batch, selected, iteration, max_seconds=None):
        start = time.monotonic()
        rows = selected["rows"]
        save_weights(self.policy, self._weights)
        limit = float(self.cfg["max_seconds"] if max_seconds is None else max_seconds)
        res = self._service.ask(request(logs, batch, rows, selected["cand"],
                                        np.asarray(selected.get("root_ids", np.arange(len(rows)))), iteration, limit,
                                        weights=str(self._weights), paths=self.paths))
        res["workers"] = [res.pop("worker")]
        res["seconds"] = time.monotonic() - start
        return res

    def close(self):
        self._service.close()
        self._dir.cleanup()


def save_weights(policy, path):
    import torch
    tmp = Path(path).with_suffix(".tmp")
    torch.save(dict(model={k: v.detach().cpu() for k, v in policy.state_dict().items()},
                    config=policy.cfg.to_dict(), kind="policy_rl"), tmp)
    tmp.replace(path)
