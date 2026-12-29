"""模拟、续打、训练合一。五个信号一起学：听牌、放铳、打点、顺位、牌与牌的差距。

    bash run.sh runs/v3 目标轮数        # 重跑同一条命令即续训；touch runs/STOP 停在这一轮末

一轮：
1. 六个模型（第 35 轮的 S3、J3、AVG、J3R、S3R 和 π₀）的 6^4 = 1,296 种坐法各打一场，都按概率出牌；
2. 从中随机抽 --roots 个局面，全部合法动作各续打 K 遍，同一局面各动作共用牌山，由坐着的模型接着打，局末用 GRP 换成名次分布；
3. 续打的同时在第一张卡上训练：这一轮全部决策点过一遍，每批另带一些续打过的局面（最近几轮的）。
评估用另外的牌山：没训练过的模拟对局、续打 16 遍的局面，以及真人牌局。
"""
import argparse, copy, itertools, json, os, queue, random, shutil, sys, threading, time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
POOL = HERE.parents[1] / "train"
sys.path[:0] = [str(HERE / "value"), str(HERE.parent / "value"), str(POOL)]
import net as N  # noqa: E402
from mjvalue.data import LabelTable, SplitIndex, StreamLoader, ValueData  # noqa: E402
from mjselfplay import import_deps  # noqa: E402
from mjselfplay.branch_service import Service, request  # noqa: E402
from mjselfplay.engines import PolicyEngine, load_policy  # noqa: E402
from mjselfplay.labels import grp_log_probs, load_grp  # noqa: E402
from mjselfplay.rollout import run_slots  # noqa: E402
from mjselfplay.train_league import deal_tasks, play  # noqa: E402
import_deps()
from mjgrp.extract import extract_text  # noqa: E402
import zstandard  # noqa: E402

NAMES = ["S3", "J3", "AVG", "J3R", "S3R", "pi0"]
WALLS, EVAL_WALLS = 940000000, 939000000
ROOT = HERE.parent.parent


class Data:
    """一批模拟对局：编码要用的数据块、标签表和续打要用的牌谱。"""

    def __init__(self, logs, grp, dev, path):
        zs, off, ln, bnd, rank, fin = zstandard.ZstdCompressor(level=3), [], [], [], [], []
        with path.open("wb") as f:
            for g in logs:
                t = g.text(); r = extract_text(t); c = zs.compress(t.encode())
                off.append(f.tell()); ln.append(len(c)); f.write(c)
                bnd.append(r.boundaries); rank.append(r.rank_by_player); fin.append(r.final_scores)
        self.logs = logs
        self.labels = LabelTable.from_games(bnd, np.array(rank), np.array(fin), grp_log_probs(grp, bnd, dev), dev)
        ix = self.index = object.__new__(SplitIndex)
        ix.offsets, ix.lengths, ix.game_ref = np.array(off, np.uint64), np.array(ln, np.uint32), np.arange(len(logs), dtype=np.uint32)
        ix.blob, ix.split = path, "sim"

    def loader(self, a, seed, train, kyoku=99, seats=4, batch=None):
        return stream(self.index, self.labels, a, seed, train, kyoku, seats, batch)


def stream(index, labels, a, seed, train, kyoku, seats, batch=None):
    return StreamLoader(index, labels, k_per_seat=0, batch_size=batch or a.batch, threads=a.threads, seed=seed, train=train, with_tokens=False,
                        buffer_samples=a.buffer if train else (batch or a.batch), with_oracle=True, trajectory=True, kyoku_per_game=kyoku, seats_per_kyoku=seats)


KEEP = ("obs", "oracle", "mask", "glob", "grp_start", "end_target", "ron", "game_ref", "event_idx", "seat", "kyoku", "at_turn")


class Trainer:
    def __init__(self, a):
        self.a, self.out = a, a.out
        self.dev = [torch.device("cuda", i) for i in range(torch.cuda.device_count())]
        if not self.dev:
            raise RuntimeError("Situation training requires CUDA")
        d = self.dev[0]
        self.grp_path = (ROOT / "models/grp/grp_v1_20261013.pt").resolve(); self.grp = load_grp(self.grp_path, d)
        paths = []
        for n in NAMES:
            choices = [HERE / f"models/{n}.pt"]
            if n == "pi0":
                choices.append(ROOT / "models/policy/pi0_bc_20261016.pt")
            else:
                choices.extend([ROOT / f"models/policy/pool_r35_20261225/{n}.pt",
                                POOL / f"runs/league/snapshots/{n}/it00035.pt"])
            found = next((p for p in choices if p.is_file()), None)
            if found is None:
                raise FileNotFoundError(f"Missing {n} for Situation 3.0. Looked in {choices}")
            paths.append(str(found.resolve()))
        self.eng = {e: [PolicyEngine(load_policy(p, e), e, name=n, temperature=1.0) for n, p in zip(NAMES, paths)] for e in self.dev}
        cfg = json.loads((POOL / "configs/league.json").read_text(encoding="utf-8"))
        self.bc = dict(cfg["branch"], k=a.k, seed=20261225, max_seconds=4000)
        self.paths = paths
        self.svc = [Service(self.bc, cfg["service"], (POOL / cfg["service"]["service"]).resolve(), self.grp_path, [1, 1 / 3, -1 / 3, -1], e, paths[0], paths[1:]) for e in self.dev]
        self.net = N.Net(a.blocks).to(d); self.done = self.step = 0
        ck = torch.load(a.out / "last.pt", map_location="cpu", weights_only=False) if (a.out / "last.pt").exists() else None
        if ck is None:
            self.net.warm(ROOT / "models/value/vh_v2_20261016.pt")
        else:
            self.net.load_state_dict(ck["model"]); self.done, self.step = ck["round"], ck["step"]
        self.ema = copy.deepcopy(self.net).eval().requires_grad_(False)
        dec = [p for p in self.net.parameters() if p.ndim >= 2]; oth = [p for p in self.net.parameters() if p.ndim < 2]
        self.opt = torch.optim.AdamW([dict(params=dec, weight_decay=0.05), dict(params=oth, weight_decay=0.0)], lr=a.lr, betas=(0.9, 0.98), fused=True)
        if ck is not None:
            self.ema.load_state_dict(ck["ema"]); self.opt.load_state_dict(ck["opt"]); print(f"从第 {self.done} 轮续训", flush=True)
        self.encoder = None
        if a.data_parallel:
            from mjvalue.parallel import parallel_forward
            self.encoder = parallel_forward(self.net.base, self.dev, torch.bfloat16, encode=True)
        self.run = torch.compile(self.net, dynamic=True) if a.compile else self.net
        self.pool = []  # 最近几轮续打过的局面

    # ---- 数据 ----
    def games(self, quads, w0, folder, seed):
        shutil.rmtree(folder, ignore_errors=True)
        parts = run_slots(deal_tasks(quads, w0, len(self.dev)), len(self.dev),
                          lambda t, _: play(self.eng[self.dev[t[0]]], t[1], t[2], folder / str(t[0]), NAMES, seed + t[0]))
        return Data([g for p, _ in parts for g in p], self.grp, self.dev[0], folder.with_suffix(".bin"))

    def roots(self, data, n, rng):
        """随机抽局面，全部合法动作都做候选。"""
        ld, got = data.loader(self.a, 7, False, kyoku=2, seats=2), []
        rate = min(1.0, n / (len(data.logs) * 58))
        for b in ld:
            pick = torch.nonzero((b["mask"].sum(1) > 1) & torch.from_numpy(rng.random(len(b["mask"])) < rate).to(b["mask"].device)).squeeze(1)
            got.append({k: b[k][pick].cpu() for k in KEEP})
        ld.close()
        r = {k: torch.cat([g[k] for g in got])[:n] for k in KEEP}
        m = r["mask"].numpy(); C = int(m.sum(1).max()); cand = np.full((len(m), C), -1, np.int64)
        for i, row in enumerate(m):
            x = np.flatnonzero(row); cand[i, :len(x)] = x
        r["cand"] = torch.from_numpy(cand)
        return r

    def rollout(self, data, r, iteration):
        P, C = r["cand"].shape; ranks = np.full((P, C, self.a.k, 4), np.nan, np.float32)
        q, bad, sec = queue.Queue(), [], [0.0] * len(self.svc)
        for c in np.array_split(np.arange(P), max(1, min(self.a.chunks, P // 50))):
            q.put(c)

        def serve(i):
            while not bad:
                try:
                    c = q.get_nowait()
                except queue.Empty:
                    return
                try:
                    t = time.time()
                    res = self.svc[i].ask(request(data.logs, r, torch.from_numpy(c), r["cand"].numpy()[c], c, iteration, 4000.0, weights=self.paths[0], paths=self.paths[1:], versioned=True))
                    if res["errors"] or res["done"] != len(c):
                        raise RuntimeError(f"续打失败 {res['errors']}，完成 {res['done']}/{len(c)}：{res['error_examples'][:1]}")
                    ranks[c] = res["ranks"]; sec[i] += time.time() - t
                except BaseException as e:  # noqa: BLE001
                    bad.append(e)
        ts = [threading.Thread(target=serve, args=(i,), daemon=True) for i in range(len(self.svc))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if bad:
            raise bad[0]
        return ranks

    # ---- 训练 ----
    def train_step(self, b, root):
        a = self.a; self.step += 1
        for g in self.opt.param_groups:
            g["lr"] = a.lr * min(1.0, self.step / 1000) * self.anneal
        x = {k: b[k] for k in ("obs", "oracle", "mask", "glob", "grp_start", "end_target", "ron")}
        arg = None
        if root is not None:
            x = {k: torch.cat([v, root[k].to(v.device, non_blocking=True)]) for k, v in x.items()}
            arg = (root["cand"].to(self.dev[0]), root["rank"].to(self.dev[0]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            options = (arg[0], len(arg[0])) if arg else ()
            if self.encoder is None:
                out = self.run(x["obs"], x["glob"], x["grp_start"], *options)
            else:
                tiles, h = self.encoder(x["obs"], x["glob"])
                out = self.net.heads(tiles, h, x["grp_start"], *options)
        loss, parts = N.loss_fn(out, x, arg)
        self.opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0, error_if_nonfinite=True); self.opt.step()
        k = min(a.ema, (1 + self.step) / (10 + self.step))
        with torch.no_grad():
            torch._foreach_lerp_(list(self.ema.parameters()), list(self.net.parameters()), 1 - k)
        return parts

    def fit(self, data, rng):
        a, tot, n, t0 = self.a, {}, 0, time.time()
        x = min(1.0, max(0.0, 2 * self.done / a.target - 1)); self.anneal = 0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * x))  # 后一半轮次余弦降到 5%
        steps = a.steps or None; ld = data.loader(a, self.done, True); seen = 0
        target = data.n_points * 0.98
        while (steps is None and seen < target) or (steps is not None and n < steps):
            b = next(ld); seen += len(b["mask"]); root = None
            if self.pool:
                p = self.pool[rng.integers(len(self.pool))]; i = torch.from_numpy(rng.choice(len(p["cand"]), min(a.root_batch, len(p["cand"])), replace=False))
                root = {k: p[k][i] for k in ("obs", "oracle", "mask", "glob", "grp_start", "end_target", "ron", "cand", "rank")}
            for k, v in self.train_step(b, root).items():
                s, c = tot.get(k, (0.0, 0)); tot[k] = (s + v, c + 1)
            n += 1
        ld.close()
        return {k: float(s) / c for k, (s, c) in tot.items()}, n, seen, time.time() - t0

    def round(self):
        a, it, t0 = self.a, self.done, time.time()
        rng = np.random.default_rng([20261225, it]); quads = list(itertools.product(range(len(NAMES)), repeat=4)); random.Random(it).shuffle(quads)
        quads = quads[:a.games]
        data = self.games(quads, WALLS + it * 1296, self.out / "logs" / "now", it * 100); t1 = time.time()
        r = self.roots(data, a.roots, rng); data.n_points = len(quads) * 600; t2 = time.time()
        box = {}

        def branch():
            try:
                box["ranks"] = self.rollout(data, r, it)
            except BaseException as e:  # noqa: BLE001
                box["error"] = e
        th = threading.Thread(target=branch, daemon=True); th.start()
        parts, n, seen, fit = self.fit(data, rng)
        th.join()
        if "error" in box:
            raise box["error"]
        r["rank"] = torch.from_numpy(np.nan_to_num(box["ranks"].mean(2)))
        self.pool = (self.pool + [r])[-a.keep:]
        keep = self.out / "rolls"; keep.mkdir(exist_ok=True)
        np.savez_compressed(keep / f"r{it + 1:05d}.npz", ranks=box["ranks"].astype(np.float16), cand=r["cand"].numpy().astype(np.int8), quads=np.array(quads, np.int8), wall0=WALLS + it * 1296,
                            **{k: r[k].numpy() for k in ("game_ref", "event_idx", "seat", "kyoku", "at_turn")})
        shutil.copyfile(self.out / "logs" / "now.bin", keep / f"r{it + 1:05d}.games")
        np.savez(keep / f"r{it + 1:05d}.index.npz", offsets=data.index.offsets, lengths=data.index.lengths)
        self.done = it + 1
        row = dict(round=self.done, step=self.step, seconds=time.time() - t0, play=t1 - t0, pick=t2 - t1, fit=fit, steps=n, samples=seen, roots=len(r["cand"]),
                   rollouts=int((r["cand"] >= 0).sum()) * a.k, loss=parts)
        if self.done % a.eval_every == 0 or self.done == 1:
            row["eval"] = self.evaluate({"v3": lambda b, c: self.predict(self.ema, b, c)})["v3"]
        with (self.out / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"第 {self.done} 轮 {row['seconds']:.0f} 秒（对局 {row['play']:.0f}，训练 {fit:.0f}，{n} 步，续打 {row['rollouts']} 次） " + " ".join(f"{k} {v:.4f}" for k, v in parts.items()), flush=True)
        if "eval" in row:
            print("   评估 " + json.dumps(row["eval"], ensure_ascii=False), flush=True)
        atomic = self.out / "last.tmp"
        torch.save(dict(model=self.net.state_dict(), ema=self.ema.state_dict(), opt=self.opt.state_dict(), round=self.done, step=self.step, blocks=a.blocks), atomic); atomic.replace(self.out / "last.pt")
        if self.done % 10 == 0:
            torch.save(dict(model=self.ema.state_dict(), blocks=a.blocks, round=self.done, kind="selfview_vh_v3"), self.out / f"r{self.done:05d}.pt")

    # ---- 评估 ----
    def prepare_eval(self):
        a, f = self.a, self.out / "eval.pt"
        rng = np.random.default_rng(99); q = [[int(x) for x in rng.integers(len(NAMES), size=4)] for _ in range(a.eval_games)]
        folder = self.out / "logs" / "eval"
        if f.exists():  # 续训时用同一批评估对局
            self.er, logs = torch.load(f, weights_only=False)
            self.ev = Data(logs, self.grp, self.dev[0], folder.with_suffix(".bin"))
        else:
            self.ev = self.games(q, EVAL_WALLS, folder, 5)
            r = self.roots(self.ev, a.eval_roots, rng)
            x = np.concatenate([self.rollout(self.ev, r, 900000 + i) for i in range(16 // a.k)], 2)
            r["half"] = torch.from_numpy(np.nan_to_num(np.stack([x[:, :, ::2].mean(2), x[:, :, 1::2].mean(2)]))); torch.save((r, self.ev.logs), f); self.er = r
        d = ValueData(HERE.parent / "value/data", HERE.parent / "grp/data/grp_v1.npz", self.dev[0]); h = d.split("valid_select")
        self.human = (h.subset(np.linspace(0, len(h) - 1, a.eval_games * 4).astype(int)), d.labels)
        old = N.ValueModel(N.ValueConfig(**(ck := torch.load(ROOT / "models/value/vh_v2_20261016.pt", map_location="cpu", weights_only=False))["config"]))
        old.load_state_dict(ck["model"]); old = old.to(self.dev[0]).eval()

        def v2(b, c):
            tk = b.get("tokens"); nt = b.get("n_tokens")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                m = old; n = len(b["obs"]); x = m.stem(b["obs"].float()) + m.tile_pos
                for bl in m.blocks:
                    x = bl(x)
                x = torch.nn.functional.silu(m.trunk_norm(x)); g = m.global_proj(torch.cat([x.mean(-1), x.amax(-1)], -1)) + m.glob_proj(b["glob"].float())
                ev = m.events(tk) if tk is not None else None
                if ev is not None:
                    mk = (torch.arange(ev.shape[1], device=ev.device)[None] < nt[:, None])[:, None, None]; q = torch.cat([m.tile_to_ev(x.transpose(1, 2)), m.global_to_ev(g)[:, None]], 1)
                    for l in m.fuse:
                        q = l(q, ev, mk)
                    x = x + m.ev_to_tile(q[:, :34]).transpose(1, 2); g = g + m.ev_to_global(q[:, 34])
                h = m.shared(g); o = dict(v=torch.log_softmax(m.v_head(h)[:, :24].float() + b["grp_start"], -1), tenpai=m.belief_tenpai(h).float(),
                                          ron=m.belief_tile(x).float().view(n, 3, 6, 34)[:, :, 5])
                if c is not None:
                    qq = torch.log_softmax(m.q_from(x, h, c.clamp(min=0))[..., :24].float() + b["grp_start"][:, None], -1); o["rank"] = qq.exp() @ m.rank_onehot_self
            return o
        self.v2 = v2

    def predict(self, net, b, c):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            o = net(b["obs"], b["glob"], b["grp_start"], c, len(b["obs"]) if c is not None else 0)
        if c is not None:
            o["rank"] = N.compose(o, c)
        o["points"] = o["pts"].softmax(-1) @ net.points
        return o

    def evaluate(self, models):
        a, d = self.a, self.dev[0]; res = {n: {} for n in models}; nll = torch.nn.functional.binary_cross_entropy_with_logits
        for where, (ix, lab, ky, se) in {"模拟": (self.ev.index, self.ev.labels, 2, 4), "真人": (*self.human, 1, 2)}.items():
            acc = {n: {} for n in models}
            ld = StreamLoader(ix, lab, k_per_seat=0, batch_size=512, threads=a.threads, seed=3, train=False, with_tokens=True, buffer_samples=512, with_oracle=True, trajectory=True, kyoku_per_game=ky, seats_per_kyoku=se)
            for b in ld:
                t = N.tile_of(b["action"]); disc = (t >= 0) & (b["deal_in"] >= 0) & ~b["kan_select"]
                ten = b["oracle"].float().view(-1, 3, 17, 34)[:, :, 7, 0]; e = b["end_target"]; H = (e * e.clamp_min(1e-12).log()).sum(1)
                hand = N.hand_tiles(b["mask"]) & (b["ron"].amin(1) >= 0); anyron = (b["ron"].amax(1) > 0).float()
                for n, f in models.items():
                    o = f(b, None); p = N.danger(o["ron"]).clamp(1e-6, 1 - 1e-6); s = acc[n]
                    def add(k, v, w=None):
                        x = s.setdefault(k, [0.0, 0.0]); x[0] += float(v.double().sum()); x[1] += v.numel() if w is None else w
                    pd, y = p[disc].gather(1, t[disc][:, None])[:, 0], b["deal_in"][disc].float()
                    add("放铳NLL", -(y * pd.log() + (1 - y) * (1 - pd).log())); add("放铳预测", pd); add("放铳实际", y)
                    add("手牌危险NLL", -(anyron * p.log() + (1 - anyron) * (1 - p).log())[hand]); add("听牌NLL", nll(o["tenpai"], ten, reduction="none")); add("局末KL", H - (e * o["v"]).sum(1))
                    if "points" in o:
                        w = b["ron"] > 0; add("打点误差", (o["points"][w] - b["ron"][w]).abs())
            ld.close()
            for n in models:
                res[n] |= {f"{where}/{k}": round(x / max(c, 1), 5) for k, (x, c) in acc[n].items()}
        r, u = self.er, torch.tensor([1., 2., 3., 4.])
        t1, t2 = (r["half"][i] @ u for i in (0, 1)); real = (r["cand"] >= 0).float(); cen = lambda x: (x - (x * real).sum(1, keepdim=True) / real.sum(1, keepdim=True)) * real
        t1, t2 = cen(t1), cen(t2); true = float((t1 * t2).sum() / real.sum())
        for n, f in models.items():
            pr = []
            for i in range(0, len(r["cand"]), 256):
                b = {k: r[k][i:i + 256].to(d) for k in ("obs", "glob", "grp_start")}
                if n == "v2":
                    b |= self.root_tokens(i, i + 256)
                pr.append((f(b, r["cand"][i:i + 256].to(d))["rank"].float().cpu() @ u))
            pr = torch.cat(pr); c = cen(pr); cov = float((c * (t1 + t2) / 2).sum() / real.sum()); var = float((c * c).sum() / real.sum())
            best = torch.where(real > 0, pr, 99.).argmin(1, keepdim=True)
            res[n] |= {"动作/相关": round(cov / max((var * true) ** .5, 1e-9), 4), "动作/斜率": round(cov / max(var, 1e-12), 3), "动作/真实幅度": round(true ** .5, 4),
                       "动作/选中比平均好": round(float(-((t1 + t2) / 2).gather(1, best).mean()), 4)}
        return res

    def root_tokens(self, i, j):
        from mjvalue import load_ext
        if not hasattr(self, "rtok"):
            tk = []; cache = {}
            for g, e, s in zip(*(self.er[k].tolist() for k in ("game_ref", "event_idx", "seat"))):
                L = cache.setdefault(g, [x for x in self.ev.logs[g].text().split("\n") if x.strip()])
                a0 = max(k for k in range(e + 1) if '"start_kyoku"' in L[k]); tk.append(np.asarray(load_ext().tokens_for_events(L[a0:e + 1], s)["tokens"], np.uint8))
            self.nt = torch.tensor([len(x) for x in tk]); self.rtok = torch.zeros(len(tk), int(self.nt.max()), 8, dtype=torch.uint8)
            for k, x in enumerate(tk):
                self.rtok[k, :len(x)] = torch.from_numpy(x)
        return dict(tokens=self.rtok[i:j].to(self.dev[0]), n_tokens=self.nt[i:j].to(self.dev[0]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--target", type=int, required=True)
    for k, v in dict(blocks=40, games=1296, roots=20000, k=4, chunks=16, keep=6, batch=448, root_batch=64, steps=0, threads=7, buffer=65536, eval_games=150, eval_roots=1500, eval_every=5).items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=int, default=v)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--ema", type=float, default=0.9995); ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--data-parallel", action="store_true", help="Split Situation encoder training over the visible GPUs")
    a = ap.parse_args()
    if a.data_parallel:
        a.compile = False
    a.out = a.out.resolve(); (a.out / "logs").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = torch.backends.cudnn.benchmark = True
    (a.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()} | dict(weights=N.W, names=NAMES), ensure_ascii=False, indent=1), encoding="utf-8")
    t0 = time.time(); T = Trainer(a); print(f"装载 {time.time() - t0:.0f} 秒，参数 {sum(p.numel() for p in T.net.parameters()) / 1e6:.1f}M", flush=True)
    code = 0
    try:
        T.prepare_eval(); print(f"评估集就绪 {time.time() - t0:.0f} 秒", flush=True)
        if not (a.out / "baseline.json").exists():
            b = T.evaluate({"v2": T.v2, "v3": lambda b, c: T.predict(T.ema, b, c)}); (a.out / "baseline.json").write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf-8")
            print("起点：\n   旧 " + json.dumps(b["v2"], ensure_ascii=False) + "\n   新 " + json.dumps(b["v3"], ensure_ascii=False), flush=True)
        while T.done < a.target:
            if (HERE / "runs/STOP").exists():
                code = 76; break
            if shutil.disk_usage(a.out).free < 50 * 2**30:
                raise RuntimeError("磁盘剩余不足 50 GB")
            T.round()
    finally:
        for s in T.svc:
            s.close()
    if not code:
        (a.out / f"DONE_{a.target}").write_text(time.strftime("%F %T") + "\n")
    os._exit(code) if code else print("完成。", flush=True)


if __name__ == "__main__":
    main()
