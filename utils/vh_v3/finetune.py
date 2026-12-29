"""真人牌谱微调：主干冻结，只动放铳（含打点）和听牌的输出；再在另一批真人牌局上校准放铳率。

    python finetune.py --src runs/v3 --ckpt r00080.pt --out runs/ft

几种学习率共用同一次主干计算，同时练。真人牌局分四份，互不重叠：
  微调 train；校准 valid_calib；挑学习率和步数、最后比较各用 valid_select 的一半，训练时考试用的 600 场从挑选里去掉。
校准是 logit' = 斜率 × logit + 截距，直接并进放铳头最后一层，读取模型时不用另外处理。
"""
import argparse, copy, json, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import train as T
from train import N, HERE, ROOT, StreamLoader, ValueData, load_grp

HEADS = ("ron", "tenpai")


def heads_of(net):
    return torch.nn.ModuleDict(dict(ron=copy.deepcopy(net.ron), tenpai=copy.deepcopy(net.base.belief_tenpai)))


def put(net, heads):
    net = copy.deepcopy(net)
    net.ron.load_state_dict(heads["ron"].state_dict()); net.base.belief_tenpai.load_state_dict(heads["tenpai"].state_dict())
    return net.eval()


def run_heads(m, tiles, h):
    r = m["ron"](tiles).float().view(-1, 3, 1 + N.NB, 34)
    return dict(ron=r[:, :, 0], pts=r[:, :, 1:].transpose(2, 3), tenpai=m["tenpai"](h).float())


def loss_fn(o, b):
    """与 net.loss_fn 里这几项的算法和权重一致。"""
    ron = b["ron"]; ok = (ron >= 0).float(); y = (ron > 0).float(); hand = ok * N.hand_tiles(b["mask"])[:, None]
    ten = b["oracle"].float().view(-1, 3, 17, 34)[:, :, 7, 0]
    bce = F.binary_cross_entropy_with_logits(o["ron"], y, reduction="none")
    k = torch.bucketize(ron.clamp(min=0), torch.tensor(N.EDGES, device=ron.device))
    ce = F.cross_entropy(o["pts"].reshape(-1, N.NB), k.reshape(-1), reduction="none").view_as(y)
    L = dict(tenpai=F.binary_cross_entropy_with_logits(o["tenpai"], ten), ron_all=(bce * ok).sum() / ok.sum(),
             ron_hand=(bce * hand).sum() / hand.sum().clamp(min=1), pts=(ce * y).sum() / y.sum().clamp(min=1))
    return sum(N.W[n] * v for n, v in L.items()), {n: v.detach() for n, v in L.items()}


def loader(ix, lab, a, train, seed, batch=2048, tokens=False):
    return StreamLoader(ix, lab, k_per_seat=0, batch_size=batch, threads=a.threads, seed=seed, train=train, with_tokens=tokens,
                        buffer_samples=65536 if train else batch, with_oracle=True, trajectory=True, kyoku_per_game=1, seats_per_kyoku=2)


def rows(o, b):
    """每个局面的几项误差：[是否打牌, 放铳 NLL, 预测, 实际, 手牌张数, 手牌 NLL 和, 听牌 NLL, 听牌预测, 听牌实际]。"""
    t = N.tile_of(b["action"]); disc = ((t >= 0) & (b["deal_in"] >= 0) & ~b["kan_select"]).float()
    ten = b["oracle"].float().view(-1, 3, 17, 34)[:, :, 7, 0]
    hand = (N.hand_tiles(b["mask"]) & (b["ron"].amin(1) >= 0)).float(); any_ = (b["ron"].amax(1) > 0).float()
    p = N.danger(o["ron"]).clamp(1e-6, 1 - 1e-6); pd = p.gather(1, t.clamp(min=0)[:, None])[:, 0]; y = b["deal_in"].clamp(min=0).float()
    nll = lambda q, z: -(z * q.log() + (1 - z) * (1 - q).log())
    return torch.stack([disc, disc * nll(pd, y), disc * pd, disc * y, hand.sum(1), (nll(p, any_) * hand).sum(1),
                        F.binary_cross_entropy_with_logits(o["tenpai"], ten, reduction="none").mean(1), o["tenpai"].sigmoid().mean(1), ten.mean(1)], 1)


def summary(per):
    s = per.sum(0); n = per[:, 9].sum()
    return {"放铳NLL": s[1] / s[0], "放铳预测": s[2] / s[0], "放铳实际": s[3] / s[0], "手牌危险NLL": s[5] / s[4], "听牌NLL": s[6] / n, "听牌预测": s[7] / n, "听牌实际": s[8] / n}


@torch.no_grad()
def score(fns, ix, lab, a, tokens=False, batch=2048):
    """返回 {名字: 每场牌局的合计 [G, 10]}，最后一列是局面数。"""
    acc = {n: torch.zeros(int(ix.game_ref.max()) + 1, 10, dtype=torch.float64, device=lab.device) for n in fns}; ld = loader(ix, lab, a, False, 3, batch, tokens)
    for b in ld:
        shared = {}
        for n, f in fns.items():
            r = rows(f(b, shared), b).double(); acc[n].index_add_(0, b["game_ref"], torch.cat([r, torch.ones_like(r[:, :1])], 1))
    ld.close(); g = torch.from_numpy(ix.game_ref.astype(np.int64)).to(lab.device)
    return {n: v[g].cpu().numpy() for n, v in acc.items()}


def paired(x, y, num, den, rng):
    """x − y 的差和一倍标准误，按整场重抽。"""
    f = lambda i: x[i, num].sum() / x[i, den].sum() - y[i, num].sum() / y[i, den].sum()
    return f(slice(None)), np.std([f(rng.integers(len(x), size=len(x))) for _ in range(300)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", type=Path, required=True); ap.add_argument("--ckpt", default="r00080.pt"); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--every", type=int, default=800); ap.add_argument("--batch", type=int, default=2048); ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--lrs", default="3e-5,1e-4,3e-4"); ap.add_argument("--games", type=int, default=4000)
    ap.add_argument("--data-parallel", action="store_true", help="Split the frozen encoder over the visible GPUs")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); (a.out / "logs").mkdir(exist_ok=True); dev = torch.device("cuda", 0)
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = torch.backends.cudnn.benchmark = True
    (a.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1), encoding="utf-8")
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    ck = torch.load(a.src / a.ckpt, map_location="cpu", weights_only=False)
    base = N.Net(ck["blocks"]).to(dev); base.load_state_dict(ck["model"]); base.eval().requires_grad_(False)

    # 训练时的考试原样搬来：不建续打服务，只用存好的评估局面
    E = object.__new__(T.Trainer); E.a = argparse.Namespace(eval_games=150, eval_roots=1500, threads=a.threads, k=4, batch=448, buffer=65536); E.out, E.dev = a.out, [dev]
    E.grp = load_grp((ROOT / "models/grp/grp_v1_20261013.pt").resolve(), dev)
    if not (a.out / "eval.pt").exists():
        os.symlink((a.src / "eval.pt").resolve(), a.out / "eval.pt")
    E.prepare_eval()
    data = ValueData(HERE.parent / "value/data", HERE.parent / "grp/data/grp_v1.npz", dev); lab = data.labels
    vs = data.split("valid_select"); exam = np.linspace(0, len(vs) - 1, 600).astype(int); rest = np.setdiff1d(np.arange(len(vs)), exam)
    pick, final = vs.subset(rest[::2][:a.games]), vs.subset(rest[1::2][:a.games]); calib = data.split("valid_calib")
    calib = calib.subset(np.arange(len(calib))[:3 * a.games]); log(f"挑选 {len(pick)} 场，校准 {len(calib)} 场，最后比较 {len(final)} 场")

    lrs = [float(x) for x in a.lrs.split(",")]
    live = [heads_of(base).train().requires_grad_(True) for _ in lrs]; ema = [heads_of(base).requires_grad_(False) for _ in lrs]
    opts = [torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.01, fused=True) for m, lr in zip(live, lrs)]

    encoder = None
    if a.data_parallel:
        from mjvalue.parallel import parallel_forward
        encoder = parallel_forward(base.base, list(range(torch.cuda.device_count())), torch.bfloat16, encode=True)

    def feats(b, shared):
        if "f" not in shared:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                shared["f"] = (encoder(b["obs"], b["glob"]) if encoder is not None
                               else base.base.encode(b["obs"], glob=b["glob"]))
        return shared["f"]

    def fn(m):
        def f(b, shared):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return run_heads(m, *feats(b, shared))
        return f

    start = heads_of(base).eval()
    per = score({"微调前": fn(start)}, pick, lab, a)["微调前"]; s0 = summary(per); log("微调前", {k: round(float(v), 5) for k, v in s0.items()})
    total = lambda s: s["放铳NLL"] / s0["放铳NLL"] + s["听牌NLL"] / s0["听牌NLL"]
    best, best_heads, best_name = 2.0, start, "微调前"; hist = [dict(step=0, name="微调前", **{k: float(v) for k, v in s0.items()})]
    ld = loader(data.split("train"), lab, a, True, 20261226, a.batch); tot, t0 = [{} for _ in lrs], time.time()
    for step in range(1, a.steps + 1):
        b = next(ld); sh = {}
        for i, (m, o, lr) in enumerate(zip(live, opts, lrs)):
            o.param_groups[0]["lr"] = lr * min(1, step / 200) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * step / a.steps)))
            L, parts = loss_fn(fn(m)(b, sh), b); o.zero_grad(set_to_none=True); L.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True); o.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema[i].parameters()), list(m.parameters()), 1 - min(0.998, (1 + step) / (10 + step)))
            for k, v in parts.items():
                tot[i][k] = tot[i].get(k, 0) + v
        if step % a.every == 0 or step == a.steps:
            res = score({f"{lr:g}": fn(m) for lr, m in zip(lrs, ema)}, pick, lab, a)
            log(f"第 {step} 步，{step * a.batch / (time.time() - t0):.0f} 局面/秒")
            for i, (n, p) in enumerate(res.items()):
                s = summary(p); hist.append(dict(step=step, name=n, **{k: float(v) for k, v in s.items()}))
                log(f"  lr {n} 训练", {k: round(float(v) / a.every, 5) for k, v in tot[i].items()}, "挑选", {k: round(float(v), 5) for k, v in s.items()})
                if total(s) < best:
                    best, best_heads, best_name = total(s), copy.deepcopy(ema[i]), f"lr {n} 第 {step} 步"
            tot = [{} for _ in lrs]
    ld.close(); log("选中", best_name, round(best, 5)); tuned = put(base, best_heads)

    # 校准：另一批牌局里手牌每一种能打的牌，逐家的放铳标签；同时记下真打出去的那张
    H, D = [], []; ld = loader(calib, lab, a, False, 5)
    with torch.no_grad():
        for b in ld:
            z = fn(best_heads)(b, {})["ron"]; any_ = (b["ron"].amax(1) > 0).float(); m = N.hand_tiles(b["mask"]) & (b["ron"].amin(1) >= 0)
            H.append((z.transpose(1, 2)[m], any_[m])); t = N.tile_of(b["action"]); d = (t >= 0) & (b["deal_in"] >= 0) & ~b["kan_select"]
            D.append((z.gather(2, t.clamp(min=0)[:, None, None].expand(-1, 3, 1))[:, :, 0][d], b["deal_in"][d].float()))
    ld.close(); H, D = [tuple(torch.cat(x).double() for x in zip(*q)) for q in (H, D)]

    def fit(sets):
        w = torch.tensor([1.0, 0.0], dtype=torch.float64, device=dev, requires_grad=True); opt = torch.optim.LBFGS([w], max_iter=60, line_search_fn="strong_wolfe")

        def nll(z, y):
            p = (1 - (1 - (w[0] * z + w[1]).sigmoid()).prod(1)).clamp(1e-9, 1 - 1e-9); return -(y * p.log() + (1 - y) * (1 - p).log()).mean()

        def close():
            opt.zero_grad(); L = sum(nll(*q) for q in sets); L.backward(); return L
        opt.step(close); return [float(v) for v in w.detach()]
    cal = {"手牌": fit([H]), "打出的牌": fit([D]), "两者一起": fit([H, D])}; log("校准", {k: [round(x, 4) for x in v] for k, v in cal.items()}, f"手牌 {len(H[1])} 张，打出 {len(D[1])} 张，放铳 {int(D[1].sum())} 次")
    torch.save(dict(H=[x.float().cpu() for x in H], D=[x.float().cpu() for x in D]), a.out / "calib_logits.pt")

    def scaled(w):
        m = copy.deepcopy(best_heads); c = m["ron"][2]
        with torch.no_grad():
            c.weight.view(3, 1 + N.NB, -1, 1)[:, 0] *= w[0]; q = c.bias.view(3, 1 + N.NB); q[:, 0] = q[:, 0] * w[0] + w[1]
        return m
    chosen = scaled(cal["两者一起"]); final_net = put(base, chosen)
    torch.save(dict(model=final_net.state_dict(), blocks=ck["blocks"], round=ck["round"], kind="selfview_vh_v3", finetune=best_name, calibration=cal), a.out / "vh_v3_ft.pt")
    torch.save(dict(model=tuned.state_dict(), blocks=ck["blocks"], round=ck["round"], kind="selfview_vh_v3", finetune=best_name), a.out / "vh_v3_ft_uncal.pt")

    # 最后比较：没参与微调、挑选、校准的真人牌局
    fns = {"旧": lambda b, s: E.v2(b, None), "微调前": fn(start), "微调后": fn(best_heads)} | {f"校准:{k}": fn(scaled(v)) for k, v in cal.items()}
    res = score(fns, final, lab, a, tokens=True, batch=1024); rng = np.random.default_rng(1); out = {n: {k: float(v) for k, v in summary(p).items()} for n, p in res.items()}
    for n, p in res.items():
        log("最后比较", n, {k: round(v, 5) for k, v in out[n].items()})
        if n != "旧":
            d = {k: paired(p, res["旧"], i, j, rng) for k, i, j in (("放铳NLL", 1, 0), ("手牌危险NLL", 5, 4), ("听牌NLL", 6, 9))}; out[n]["减旧"] = {k: [float(x) for x in v] for k, v in d.items()}
            log("     减旧", {k: f"{v[0]:+.5f}±{v[1]:.5f}" for k, v in d.items()})
    np.savez_compressed(a.out / "final_per_game.npz", games=final.game_ref, **res)
    exam_res = E.evaluate({"v2": E.v2, "微调前": lambda b, c: E.predict(base, b, c), "微调后": lambda b, c: E.predict(tuned, b, c), "校准后": lambda b, c: E.predict(final_net, b, c)})
    for n, r in exam_res.items():
        log("原考试", n, json.dumps(r, ensure_ascii=False))
    (a.out / "result.json").write_text(json.dumps(dict(best=best_name, calibration=cal, history=hist, final=out, exam=exam_res), ensure_ascii=False, indent=1), encoding="utf-8")
    log("完成。")


if __name__ == "__main__":
    main()
