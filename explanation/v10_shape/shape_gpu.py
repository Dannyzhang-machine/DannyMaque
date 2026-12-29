"""Pig 模拟的 GPU（torch）版本：与 shape.pig_sim / pig_job 逐局一致（见 selftest），
用来跑整格规则：所有 1v3 与混合阵容的局在 GPU 上成批并行。

用法：
  python shape_gpu.py selftest
  python shape_gpu.py pig --D 3 --c 0 [--reps 5000 --mixed 1000 --batch 6000000]
  python shape_gpu.py pig --list "1:0,3:0,5:0"      # 多个 D:CD（CD 为扣者代价的整数分）
结果写到 results/full/raw/，格式与 shape.py 相同，可直接 `shape.py analyze`。
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

import shape as S

DEV = torch.device("cuda")


def pig_sim_t(K, VAR, rep, tapesT, D, CD, cap=S.CAP, flush_every=32):
    """K, VAR: (G,4) int32/int8 cuda；rep: (G,) int64 cuda；tapesT: (cap,R) uint8 cuda。
    返回 (分数 (G,4) int32, 触顶 (G,) bool, 掷骰次数 (G,) int32)，都在 GPU 上。"""
    G = rep.shape[0]
    dev = rep.device
    out = torch.zeros((G, 4), dtype=torch.int32, device=dev)
    capped = torch.zeros(G, dtype=torch.bool, device=dev)
    length = torch.zeros(G, dtype=torch.int32, device=dev)
    gid = torch.arange(G, device=dev)
    score = torch.zeros((G, 4), dtype=torch.int32, device=dev)
    seat = torch.zeros(G, dtype=torch.int64, device=dev)
    turn = torch.zeros(G, dtype=torch.int32, device=dev)
    alive = torch.ones(G, dtype=torch.bool, device=dev)
    res = torch.zeros((G, 4), dtype=torch.int32, device=dev)
    rlen = torch.zeros(G, dtype=torch.int32, device=dev)
    offs = torch.arange(1, 4, device=dev)
    Dt = torch.tensor(D, dtype=torch.int32, device=dev)

    def flush(keep_mask):
        nonlocal gid, rep, K, VAR, score, seat, turn, alive, res, rlen
        done = ~keep_mask
        out[gid[done]] = res[done]
        length[gid[done]] = rlen[done]
        gid, rep, K, VAR = gid[keep_mask], rep[keep_mask], K[keep_mask], VAR[keep_mask]
        score, seat, turn, alive = score[keep_mask], seat[keep_mask], turn[keep_mask], alive[keep_mask]
        res, rlen = res[keep_mask], rlen[keep_mask]

    n = G
    for t in range(cap):
        die = tapesT[t][rep].to(torch.int32)
        one = die == 1
        turn = torch.where(one, torch.zeros_like(turn), turn + die)
        s1 = seat[:, None]
        own = score.gather(1, s1).squeeze(1)
        k = K.gather(1, s1).squeeze(1)
        v = VAR.gather(1, s1).squeeze(1)
        k = k + (v == 2).to(torch.int32) * torch.clamp((score.amax(1) - own) // 3, max=20)
        new = own + turn
        bank = alive & ~one & ((turn >= k) | ((v >= 1) & (new >= S.TARGET)))
        score.scatter_(1, s1, torch.where(bank, new, own)[:, None])
        win = bank & (new >= S.TARGET)
        if D:
            dm = bank & ~win
            oth = (s1 + offs) % 4
            os_ = score.gather(1, oth)
            m = os_.argmax(1, keepdim=True)            # 第一个最大值 = 行动顺序上最先的一家
            lead = oth.gather(1, m)
            lv = os_.gather(1, m).squeeze(1)
            ded = torch.minimum(Dt, lv)
            score.scatter_(1, lead, torch.where(dm, lv - ded, lv)[:, None])
            if CD:
                hit = dm & (ded > 0)
                o2 = score.gather(1, s1).squeeze(1)
                score.scatter_(1, s1, torch.where(hit, torch.clamp(o2 - CD, min=0), o2)[:, None])
        turn = torch.where(bank, torch.zeros_like(turn), turn)
        seat = torch.where(one | bank, (seat + 1) % 4, seat)
        res = torch.where(win[:, None], score, res)
        rlen = torch.where(win, torch.full_like(rlen, t + 1), rlen)
        alive = alive & ~win
        if (t + 1) % flush_every == 0:
            na = int(alive.sum())
            if na == 0:
                flush(alive)
                return out, capped, length
            if na < 0.7 * n:
                flush(alive)
                n = na
    # 到上限：还活着的局按当前分数结束
    res = torch.where(alive[:, None], score, res)
    rlen = torch.where(alive, torch.full_like(rlen, cap), rlen)
    capped[gid[alive]] = True
    flush(torch.zeros_like(alive))
    return out, capped, length


def adv2_t(score):
    return torch.sign(score[:, :, None] - score[:, None, :]).sum(2).to(torch.int64)


SID_K = torch.tensor(S.SID_K, device=DEV)
SID_V = torch.tensor(S.SID_V, device=DEV)


def run_lineups(lineups, perms, R, tapesT, D, CD):
    """lineups: (nl,4) np；perms: None 或 (nl,R,4) np。返回 (nl,R,4) int8 np、触顶数、掷骰总数、局数。"""
    nl = len(lineups)
    lu = torch.as_tensor(np.asarray(lineups), device=DEV)
    l_ = torch.arange(nl, device=DEV).repeat_interleave(4 * R)
    rot = torch.arange(4, device=DEV).repeat_interleave(R).repeat(nl)
    r_ = torch.arange(R, device=DEV).repeat(4 * nl)
    slot = (torch.arange(4, device=DEV)[None, :] - rot[:, None]) % 4
    if perms is None:
        member = slot
    else:
        pt = torch.as_tensor(np.asarray(perms), device=DEV)
        member = pt[l_[:, None], r_[:, None], slot]
    sid = lu[l_[:, None], member]
    del slot
    score, capped, length = pig_sim_t(SID_K[sid], SID_V[sid], r_, tapesT, D, CD)
    a = adv2_t(score)
    flat = ((l_[:, None] * R + r_[:, None]) * 4 + member).reshape(-1)
    acc = torch.zeros(nl * R * 4, dtype=torch.int64, device=DEV)
    acc.index_add_(0, flat, a.reshape(-1))
    out = acc.reshape(nl, R, 4).to(torch.int8).cpu().numpy()
    return out, int(capped.sum()), int(length.sum()), int(r_.shape[0])


def run_pig_gpu(D, CD, reps, seed, n_mixed, batch_games):
    n = len(S.PIG_NAMES)
    tapesT = torch.as_tensor(S.pig_tapes(reps, seed), device=DEV)
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    per = max(1, batch_games // (4 * reps))
    X1 = np.zeros((reps, n, n), np.int8)
    ncap = nroll = ngame = 0
    t0 = time.time()
    for s in range(0, len(pairs), per):
        chunk = pairs[s:s + per]
        res, cp, ln, ng = run_lineups([(i, j, j, j) for i, j in chunk], None, reps, tapesT, D, CD)
        ncap += cp; nroll += ln; ngame += ng
        for q, (i, j) in enumerate(chunk):
            X1[:, i, j] = res[q, :, 0]
    rng = np.random.default_rng([seed, 99])
    mixed = np.array([rng.choice(n, 4, replace=False) for _ in range(n_mixed)])
    XM = np.zeros((reps, n_mixed, 4), np.int8)
    for s in range(0, n_mixed, per):
        ids = range(s, min(s + per, n_mixed))
        perms = np.stack([S.mix_perms(seed, l, reps) for l in ids])
        res, cp, ln, ng = run_lineups(mixed[s:s + per], perms, reps, tapesT, D, CD)
        ncap += cp; nroll += ln; ngame += ng
        XM[:, s:s + len(res)] = res.transpose(1, 0, 2)
    c = CD / D if D else 0.0
    meta = dict(game="pig", D=D, c=c, CD=CD, reps=reps, seed=seed, n_mixed=n_mixed, cap=S.CAP,
                capped_frac=ncap / ngame, mean_rolls=nroll / ngame, games=ngame,
                seconds=round(time.time() - t0, 1), device="cuda")
    return X1, XM, mixed, meta


# ---------------------------------------------------------------- 最优策略是否依赖阵容（G）
STRATA = ("all", "bottom", "middle", "top")


def br_triples(ratings, seed, per_stratum):
    """每层 per_stratum 组三家对手（互不相同）。all 层在各规则间相同；其余按本规则的 1v3 实力三等分。"""
    n = len(S.PIG_NAMES)
    order = np.argsort([ratings[nm] for nm in S.PIG_NAMES])
    thirds = {"bottom": order[:n // 3], "middle": order[n // 3:2 * n // 3], "top": order[2 * n // 3:]}
    out, lab = [], []
    for k, st in enumerate(STRATA):
        rng = np.random.default_rng([seed, 123, k])
        pool = np.arange(n) if st == "all" else thirds[st]
        for _ in range(per_stratum):
            out.append(rng.choice(pool, 3, replace=False))
            lab.append(k)
    return np.array(out), np.array(lab)


def run_br(D, CD, reps, seed, per_stratum, batch_games):
    """F[r, t, i] = 候选 i 坐进对手三家 t 的桌（每 rep 随机座次 + 四个轮换）时 i 的结果（×8 口径）。
    同一组三家对所有候选用相同的骰子带和座次排列（共同随机数）。"""
    n = len(S.PIG_NAMES)
    c = CD / D if D else 0.0
    ana = json.loads((S.OUT / "ana" / f"{S.tag_of(D, c)}.json").read_text(encoding="utf-8"))
    triples, lab = br_triples(ana["ratings"], seed, per_stratum)
    T = len(triples)
    tapesT = torch.as_tensor(S.pig_tapes(reps, seed), device=DEV)
    jobs = [(t, i) for t in range(T) for i in range(n)]
    per = max(1, batch_games // (4 * reps))
    F = np.zeros((reps, T, n), np.int8)
    ncap = nroll = ngame = 0
    t0 = time.time()
    allperm = np.stack([S.mix_perms(seed + 7, t, reps) for t in range(T)]).astype(np.int8)   # (T,R,4)
    for s in range(0, len(jobs), per):
        chunk = jobs[s:s + per]
        lus = np.array([(i, *triples[t]) for t, i in chunk])
        perms = allperm[[t for t, _ in chunk]].astype(np.int64)
        res, cp, ln, ng = run_lineups(lus, perms, reps, tapesT, D, CD)
        ncap += cp; nroll += ln; ngame += ng
        for q, (t, i) in enumerate(chunk):
            F[:, t, i] = res[q, :, 0]
    meta = dict(game="pig_br", D=D, c=c, CD=CD, reps=reps, seed=seed, per_stratum=per_stratum, strata=STRATA,
                capped_frac=ncap / ngame, mean_rolls=nroll / ngame, games=ngame,
                seconds=round(time.time() - t0, 1), device="cuda")
    return F, triples, lab, meta


def selftest(G=300000, seed=3):
    rng = np.random.default_rng(seed)
    R = 500
    tn = S.pig_tapes(R, 20261218)
    tt = torch.as_tensor(tn, device=DEV)
    for D, CD, cap in ((0, 0, S.CAP), (5, 0, S.CAP), (4, 2, S.CAP), (8, 8, S.CAP), (15, 0, 600), (7, 3, S.CAP)):
        sid = rng.integers(0, len(S.PIG_NAMES), size=(G, 4))
        rep = rng.integers(0, R, size=G)
        t0 = time.time()
        a = S.pig_sim(S.SID_K[sid], S.SID_V[sid], rep, tn, D, CD, cap)
        t1 = time.time()
        b = pig_sim_t(SID_K[torch.as_tensor(sid, device=DEV)], SID_V[torch.as_tensor(sid, device=DEV)],
                      torch.as_tensor(rep, device=DEV), tt, D, CD, cap)
        torch.cuda.synchronize()
        t2 = time.time()
        b = [x.cpu().numpy() for x in b]
        bad = int((a[0] != b[0]).any(1).sum() + (a[1] != b[1]).sum() + (a[2] != b[2]).sum())
        print(f"gpu selftest D={D} CD={CD} cap={cap}: mismatches {bad}/{G}, cpu {G / (t1 - t0) / 1e6:.2f} M games/s "
              f"(1 proc), gpu {G / (t2 - t1) / 1e6:.2f} M games/s", flush=True)
        assert bad == 0
    # pig_job 等价（含座次排列）
    lu = rng.choice(len(S.PIG_NAMES), size=(3, 4))
    ids = [0, 1, 2]
    ref = S.pig_job((None, lu, ids, R, 20261218, 6, 3))[1]
    got = run_lineups(lu, np.stack([S.mix_perms(20261218, l, R) for l in ids]), R, tt, 6, 3)[0]
    print("gpu selftest lineup accumulation equal:", bool((ref == got).all()))
    assert (ref == got).all()


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pig")
    p.add_argument("--D", type=int, default=0)
    p.add_argument("--CD", type=int, default=0, help="扣者代价（整数分）；c = CD/D")
    p.add_argument("--list", type=str, default="", help="多个格：'D:CD,D:CD,...'")
    p.add_argument("--reps", type=int, default=5000)
    p.add_argument("--mixed", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--batch", type=int, default=6_000_000)
    p.add_argument("--force", action="store_true")
    b = sp.add_parser("br")
    b.add_argument("--list", type=str, required=True, help="'D:CD,...'")
    b.add_argument("--reps", type=int, default=3000)
    b.add_argument("--per", type=int, default=60)
    b.add_argument("--seed", type=int, default=20261218)
    b.add_argument("--batch", type=int, default=6_000_000)
    b.add_argument("--force", action="store_true")
    sp.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "br":
        for D, CD in [tuple(map(int, x.split(":"))) for x in a.list.split(",")]:
            c = CD / D if D else 0.0
            path = S.OUT / "raw_br" / f"br_{S.tag_of(D, c)}.npz"
            if path.exists() and not a.force:
                print("skip", path.name)
                continue
            F, triples, lab, meta = run_br(D, CD, a.reps, a.seed, a.per, a.batch)
            S.save_raw(path, F=F, triples=triples, strata=lab, meta=json.dumps(meta))
            print(path.stem, json.dumps(meta), flush=True)
        return
    cells = [tuple(map(int, x.split(":"))) for x in a.list.split(",")] if a.list else [(a.D, a.CD)]
    for D, CD in cells:
        c = CD / D if D else 0.0
        path = S.OUT / "raw" / f"{S.tag_of(D, c)}.npz"
        if path.exists() and not a.force:
            print("skip", path.name)
            continue
        X1, XM, mixed, meta = run_pig_gpu(D, CD, a.reps, a.seed, a.mixed, a.batch)
        S.save_raw(path, X1=X1, XM=XM, lineups=mixed, meta=json.dumps(meta))
        print(path.stem, json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
