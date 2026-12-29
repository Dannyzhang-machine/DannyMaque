"""按软件实际显示的几项给场况模型打分：放铳率、听牌率、顺位分布。

    python score.py --models vh_v2=../../models/value/vh_v2_20261016.pt --split valid_select --games 3000 --out runs/score.json

放铳率用软件的公式 1 − Π(1 − 该家听这张)，与真人这一手是否真的放铳比较；另对手里每一种能打的牌，与"有人听这张且没有振听"比较。
软件还会把对手的现物置 0，这里不做，所以各模型都略微吃亏，互相比较不受影响。误差按牌局整场重抽，一倍标准误。
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
from mjvalue.data import ValueData  # noqa: E402
from mjvalue.model import ValueConfig, ValueModel  # noqa: E402
from mjvalue.selfview import belief_targets  # noqa: E402
from mjvalue.train_vg import eval_subset, make_loader  # noqa: E402

TURNS = {"全部": (0, 99), "0-5巡": (0, 5), "6-11巡": (6, 11), "12巡后": (12, 99)}


def load(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ValueModel(ValueConfig(**ck["config"]))
    m.load_state_dict(ck["model"])
    return m.to(dev).eval()


def auc(p, y, w):
    o = np.argsort(p, kind="stable"); p, y, w = p[o], y[o], w[o]
    pos, neg = w * y, w * (1 - y)
    _, start = np.unique(p, return_index=True)
    P, N = np.add.reduceat(pos, start), np.add.reduceat(neg, start)
    return float((P * (np.cumsum(N) - N / 2)).sum() / max(P.sum() * N.sum(), 1e-9))


def nll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


@torch.no_grad()
def collect(models, a, dev):
    data = ValueData(a.data, a.grp_data, dev)
    index = eval_subset(data.split(a.split), a.games, 0, 1)
    cfg = ValueConfig(arch="b1", oracle_rows=51)
    loader = make_loader(index, data.labels, cfg, dict(threads=a.threads, buffer_samples=0), batch=512, seed=777, train=False, kyoku=2, seats=2)
    keep = {}
    add = lambda k, v: keep.setdefault(k, []).append(v.detach().float().cpu().numpy())
    for b in loader:
        o = b["oracle"].float().view(-1, 3, 17, 34)
        t = belief_targets(b["oracle"])
        ron = (t["wait"] * (1 - o[:, :, 16, :1])).amax(1)
        legal = b["mask"][:, :34].clone()
        for red, base in ((34, 4), (35, 13), (36, 22)):
            legal[:, base] |= b["mask"][:, red]
        legal &= ~b["kan_select"][:, None]
        act = b["action"].clone()
        for red, base in ((34, 4), (35, 13), (36, 22)):
            act[act == red] = base
        disc = (act < 34) & ~b["kan_select"] & (b["deal_in"] >= 0)
        for k, v in dict(game=b["game_ref"], turn=b["at_turn"], tenpai=t["tenpai"], ron=ron, legal=legal, disc=disc, act=act.clamp(max=33),
                         deal=b["deal_in"], perm=b["perm"]).items():
            add(k, v)
        add("end", b["end_target"]); add("grp", b["grp_start"])
        for name, m in models.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tiles, h = m.encode(b["obs"], b.get("tokens"), b.get("n_tokens"), glob=b["glob"])
                v, bt, tp = m.v_head(h)[:, :24], m.belief_tile(tiles), m.belief_tenpai(h)
            wait = bt.float().view(-1, 3, 6, 34)[:, :, 5].sigmoid()
            add(f"{name}/lp", torch.log_softmax(v.float() + b["grp_start"], -1))
            add(f"{name}/danger", 1 - (1 - wait).prod(1)); add(f"{name}/tenpai", tp.float().sigmoid())
    loader.close()
    return {k: np.concatenate(v) for k, v in keep.items()}


def table(D, names, boot):
    _, g = np.unique(D["game"], return_inverse=True); G = g.max() + 1
    rng = np.random.default_rng(1)
    W = [np.ones(G)] + [rng.poisson(1, G).astype(float) for _ in range(boot)]
    out = {}
    for tn, (lo, hi) in TURNS.items():
        m = (D["turn"] >= lo) & (D["turn"] <= hi)
        d = m & (D["disc"] > 0)
        row, col = np.nonzero((D["legal"] > 0) & m[:, None])
        a = D["act"][d].astype(int)
        items = {"放铳": (g[d], D["deal"][d], lambda n: D[f"{n}/danger"][d, a]),
                 "能铳牌": (g[row], D["ron"][row, col], lambda n: D[f"{n}/danger"][row, col]),
                 "听牌": (np.repeat(g[m], 3), D["tenpai"][m].ravel(), lambda n: D[f"{n}/tenpai"][m].ravel())}
        for item, (gi, y, get) in items.items():
            base = y.mean()
            stat = {n: [] for n in names}
            P = {n: get(n) for n in names}; L = {n: nll(P[n], y) for n in names}
            for j, w in enumerate(W):
                wi = w[gi]
                for n in names:
                    stat[n].append((float((L[n] * wi).sum() / wi.sum()), auc(P[n], y, wi) if j <= min(boot, 20) else np.nan, float((P[n] * wi).sum() / wi.sum())))
            for n in names:
                s = np.array(stat[n]); r = np.array(stat[names[0]])
                out[f"{tn}/{item}/{n}"] = dict(n=len(y), rate=float(base), base_nll=float(nll(np.full(1, base), np.array([base]))[0]), nll=s[0, 0], nll_se=float(s[1:, 0].std()),
                                               auc=s[0, 1], auc_se=float(np.nanstd(s[1:, 1])), mean=s[0, 2], dnll=s[0, 0] - r[0, 0], dnll_se=float((s[1:, 0] - r[1:, 0]).std()))
        e = D["end"][m]; H = (e * np.log(np.clip(e, 1e-12, None))).sum(1); pm = D["perm"][m].astype(int); gm = g[m]
        ref = None
        for n in ["grp"] + names:
            lp = D["grp"][m] if n == "grp" else D[f"{n}/lp"][m]
            if n == "grp":
                lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
            kl, fn = H - (e * lp).sum(1), -lp[np.arange(len(pm)), pm]
            s = np.array([((kl * w[gm]).sum() / w[gm].sum(), (fn * w[gm]).sum() / w[gm].sum()) for w in W])
            if n == names[0]:
                ref = s
            r = s if ref is None else ref
            out[f"{tn}/顺位/{n}"] = dict(n=int(m.sum()), end_kl=s[0, 0], final_nll=s[0, 1], dkl=s[0, 0] - r[0, 0], dkl_se=float((s[1:, 0] - r[1:, 0]).std()))
    return out


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parents[1]
    ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--split", default="valid_select")
    ap.add_argument("--games", type=int, default=3000); ap.add_argument("--threads", type=int, default=6); ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--data", type=Path, default=here / "value/data"); ap.add_argument("--grp-data", type=Path, default=here / "grp/data/grp_v1.npz")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); dev = torch.device("cuda", 0)
    torch.set_num_threads(2)
    paths = dict(x.split("=", 1) for x in a.models)
    D = collect({n: load(p, dev) for n, p in paths.items()}, a, dev)
    r = table(D, list(paths), a.boot)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(models=paths, split=a.split, games=a.games, result=r), ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in r.items():
        print(k.ljust(26), "  ".join(f"{x} {y:.5f}" if isinstance(y, float) else f"{x} {y}" for x, y in v.items()))
    for n in paths:  # 放铳率的校准
        d = D["disc"] > 0; p = D[f"{n}/danger"][d, D["act"][d].astype(int)]; y = D["deal"][d]
        edges = [0, .005, .01, .02, .04, .07, .1, .15, .25, 1]
        print(n, "放铳率 预测/实际/张数:", "  ".join(f"{p[s].mean():.3f}/{y[s].mean():.3f}/{s.sum()}" for lo, hi in zip(edges, edges[1:]) if (s := (p >= lo) & (p < hi)).any()))


if __name__ == "__main__":
    main()
