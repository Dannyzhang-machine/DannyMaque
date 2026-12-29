"""Apply the v9 patches to the copied server files in place (exact-string edits, line endings preserved)."""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def edit(rel, old, new, count=1):
    p = root / rel
    raw = p.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    n = text.count(old)
    if n != count:
        raise SystemExit(f"{rel}: expected {count} match(es), found {n}:\n{old[:200]}")
    text = text.replace(old, new)
    p.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))


# 1. Valuer: optional rank distribution of the decision maker (record only; values() untouched)
edit("mjeval/rollout.py", """        return out


def run(probe""", """        return out

    def values_ranks(self, items: list[tuple[np.ndarray, int, int, tuple]]) -> tuple[np.ndarray, np.ndarray]:
        \"\"\"v9: same values as values() (same arithmetic), plus the decision maker's rank distribution [n, 4]
        (NaN for failed jobs). Utility is linear in it, so any other scoring vector can be applied afterwards.\"\"\"
        out = np.full(len(items), np.nan)
        ranks = np.full((len(items), 4), np.nan)
        seqs, where = [], []
        for i, (bnd, k, seat, res) in enumerate(items):
            if res[0]:
                continue
            nxt, final = next_boundary(bnd[k], res)
            if final is not None:
                r = ranks_from_scores(final.tolist())[seat]
                out[i] = self.u[r]
                ranks[i] = 0.0
                ranks[i, r] = 1.0
            else:
                seqs.append(np.concatenate([bnd[:k + 1], nxt[None]], 0))
                where.append((i, seat))
        batch_size = 512
        for start in range(0, len(seqs), batch_size):
            end = start + batch_size
            lps = grp_log_probs(self.grp, seqs[start:end], self.device)
            for lp, (i, seat) in zip(lps, where[start:end]):
                p = np.exp(lp[-1].astype(np.float64))
                out[i] = float(p @ self.u[self.perm[:, seat]])
                ranks[i] = np.bincount(self.perm[:, seat], weights=p, minlength=4)
        return out, ranks


def run(probe""")

# 2. Brancher: record rank distributions when cfg["record_ranks"]
edit("mjselfplay/branch.py", """        u = np.full((P, C, K), np.nan, dtype=np.float32)
        info = {"u": u, "jobs": 0, "errors": 0, "error_examples": [], "seconds": 0.0, "done": 0}""",
"""        u = np.full((P, C, K), np.nan, dtype=np.float32)
        info = {"u": u, "jobs": 0, "errors": 0, "error_examples": [], "seconds": 0.0, "done": 0}
        if cfg.get("record_ranks"):  # v9: decision maker's rank distribution per rollout (record only)
            info["ranks"] = np.full((P, C, K, 4), np.nan, dtype=np.float32)""")
edit("mjselfplay/branch.py", """                vals = w["valuer"].values(items)
        bad = [r[0] for r in res if r[0]]
        with lock:
            for (j, ci, k), v in zip(meta, vals):
                u[j, ci, k] = v""", """                if "ranks" in info:
                    vals, rks = w["valuer"].values_ranks(items)
                else:
                    vals, rks = w["valuer"].values(items), None
        bad = [r[0] for r in res if r[0]]
        with lock:
            for (j, ci, k), v in zip(meta, vals):
                u[j, ci, k] = v
            if rks is not None:
                for (j, ci, k), rk in zip(meta, rks):
                    info["ranks"][j, ci, k] = rk""")

# 3. ProcessBrancher: merge the recorded ranks
edit("mjselfplay/branch_process.py", """        result = dict(u=np.full((count, columns, k), np.nan, dtype=np.float32), jobs=0, errors=0,
                      error_examples=[], seconds=0.0, done=0, workers=[])""", """        result = dict(u=np.full((count, columns, k), np.nan, dtype=np.float32), jobs=0, errors=0,
                      error_examples=[], seconds=0.0, done=0, workers=[])
        if self.cfg.get("record_ranks"):
            result["ranks"] = np.full((count, columns, k, 4), np.nan, dtype=np.float32)""")
edit("mjselfplay/branch_process.py", """                    result["u"][indices] = part["u"]""", """                    result["u"][indices] = part["u"]
                    if "ranks" in result:
                        result["ranks"][indices] = part["ranks"]""")

# 4. branch defaults: new key
edit("mjselfplay/branch.py", """    "seed": 0,
}""", """    "seed": 0,
    "record_ranks": False,  # v9：每次续打顺带记录决策者的名次分布（只记录，不参与训练）
}""")

# 5. train_rl: utility from config, rank records saved per iteration
edit("mjselfplay/train_rl.py", """    "seed": 20261014,
}""", """    "seed": 20261014,
    # v9：计分向量（第 1..4 名的效用）。None = 对称顺位 SYMMETRIC。只用于分叉续打的价值（GRP 名次分布的线性读出）
    "utility": None,
}""")
edit("mjselfplay/train_rl.py", """    need_ref = float(pc["kl_coef"]) != 0.0
    need_critics = bool(config["critic"]["refresh"] or not bc.get("result_only"))""", """    need_ref = float(pc["kl_coef"]) != 0.0
    need_critics = bool(config["critic"]["refresh"] or not bc.get("result_only"))
    from mjeval.config import SYMMETRIC  # noqa: PLC0415

    utility = SYMMETRIC if config["utility"] is None else tuple(float(x) for x in config["utility"])
    if len(utility) != 4:
        raise SystemExit("utility 应为 4 个数（第 1..4 名）")
    if utility != SYMMETRIC and need_critics:
        # V_g / V_h、GAE 的局末标签与在线重训仍按对称顺位：只有纯推演训练（result_only，不重训）支持别的计分
        raise SystemExit("非对称计分只支持 branch.result_only=true 且 critic.refresh=false")""")
edit("mjselfplay/train_rl.py", """    if bc["enabled"]:
        from mjeval.config import SYMMETRIC  # noqa: PLC0415

        bdevs""", """    if bc["enabled"]:
        bdevs""")
edit("mjselfplay/train_rl.py", """league, SYMMETRIC)
        if branch_type is not Brancher:""", """league, utility)
        if branch_type is not Brancher:""")
edit("mjselfplay/train_rl.py", """                res = brancher.run(logs, log_specs, b, sel, it, max_seconds=limit)""",
"""                res = brancher.run(logs, log_specs, b, sel, it, max_seconds=limit)
            if "ranks" in res:  # v9：每个候选 k 次续打的平均名次分布、续打价值与当前策略概率（只记录）
                rk_dir = out / "branch_ranks"
                rk_dir.mkdir(exist_ok=True)
                top_a_r = b["top_a"][sel["rows"]].cpu().numpy()
                top_p_r = b["top_p"][sel["rows"]].cpu().numpy()
                cand_r = sel["cand"]
                match = top_a_r[:, None, :] == cand_r[:, :, None]
                p_r = np.where(cand_r >= 0, (match * top_p_r[:, None, :]).sum(2), 0.0)
                with np.errstate(invalid="ignore"):
                    np.savez_compressed(rk_dir / f"it{it + 1:05d}.npz", rank=np.nanmean(res["ranks"], axis=2).astype(np.float32),
                                        q=np.nanmean(res["u"], axis=2).astype(np.float32), cand=cand_r.astype(np.int16),
                                        p=p_r.astype(np.float32), utility=np.asarray(utility, dtype=np.float64))""")
print("patched")
