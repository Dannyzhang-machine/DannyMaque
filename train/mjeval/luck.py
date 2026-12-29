"""运气修正打分器（AIVAT 式控制变量）。

对一局里挑战者（座位 c）的效用 U：

    Û = U − Σ_事件 luck_e,   luck_e = u_c(实际发生后) − Σ_c' w(c') · u_c(换成 c' 后)

u_c(局面) 是 V_g 在该局面（摸牌者 / 庄家视角，看三家手牌、不看牌山）给出的 24 种最终名次排列分布下，
挑战者的期望效用。每个运气项在事件发生前的历史条件下期望为 0，所以 Û 与 U 同样无偏；V_g 越准，Û 的方差越小。
效用函数可以是任意的名次效用（对称效用或雀圣结算），因为 V_g 给的是完整的名次排列分布。

编码（CPU，mjvalue_rs.luck_game，释放 GIL）在 `encode` 里，打分（GPU）在 `LuckScorer.score` 里，分开是为了让
编码线程与打分线程并行。

诊断行（场况模型可信度）：每个"实际发生"的局面记一行：局、事件下标、视角座位、摸牌前向听、
u_vg（V_g 给挑战者的期望效用）、u_grp（只看本局开始时点数的 GRP 给挑战者的期望效用）、可选的 u_vh 等。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from mjselfplay import import_deps

import_deps()
from mjgrp.extract import extract_text  # noqa: E402
from mjgrp.model import PERMUTATIONS  # noqa: E402
from mjselfplay.labels import grp_log_probs, load_grp  # noqa: E402
from mjvalue import load_ext  # noqa: E402
from mjvalue.model import ValueConfig, ValueModel  # noqa: E402

N_PERM = 24


def perm_rank_table() -> np.ndarray:
    """[24 排列, 4 相对座位] → 名次 0..3（排列按"自己 = 相对座位 0"编号，与 V_g 的输出一致）。"""
    return np.array(PERMUTATIONS, dtype=np.int64)


def rel_perm_table() -> np.ndarray:
    """table[s, k_rel] = k_abs：视角座位为 s 时，相对排列 k_rel 对应的绝对座位排列（同 mjvalue.data）。"""
    index = {p: i for i, p in enumerate(PERMUTATIONS)}
    t = np.zeros((4, 24), dtype=np.int64)
    for s in range(4):
        for k, rel in enumerate(PERMUTATIONS):
            ab = [0] * 4
            for j in range(4):
                ab[(s + j) % 4] = rel[j]
            t[s, k] = index[tuple(ab)]
    return t


def load_value(path, device) -> ValueModel:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = ValueModel(ValueConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


@dataclass
class EncodedGame:
    """一局编码好的输入（CPU 上），附带这局的元数据。"""
    meta: dict  # 调用方的元数据（格式、挑战者、种子……），原样带回结果
    seat: int  # 挑战者座位
    rank: int  # 挑战者名次 0..3
    final_score: int
    boundaries: np.ndarray  # mjgrp 格式 [局数, 7]
    luck: dict | None  # mjvalue_rs.luck_game 的输出；不做运气修正时为 None


def encode(text: str, meta: dict, seat: int, luck_cfg: dict, seed: int) -> EncodedGame:
    rec = extract_text(text)
    luck = None
    if luck_cfg.get("enabled", True):
        ext = load_ext()
        luck = dict(ext.luck_game(
            text, seed=seed, full_max_shanten=int(luck_cfg["full_max_shanten"]), k_other=int(luck_cfg["k_other"]),
            k_deal=int(luck_cfg["k_deal"]), draw_seats=None if luck_cfg["draw_seats"] == "all" else [seat],
            actual_all=True))
        if int(luck["n_kyoku"]) != len(rec.boundaries):
            raise RuntimeError(f"局数不一致：luck {luck['n_kyoku']}，GRP 边界 {len(rec.boundaries)}")
    return EncodedGame(meta, seat, int(rec.rank_by_player[seat]), int(rec.final_scores[seat]),
                       np.asarray(rec.boundaries), luck)


def encoded_bytes(g: EncodedGame) -> int:
    if g.luck is None:
        return 0
    return sum(v.nbytes for v in g.luck.values() if isinstance(v, np.ndarray))


class LuckScorer:
    """在一张卡上：V_g（运气修正）+ GRP（局况先验）+ 可选的诊断模型（V_h 等）。"""

    def __init__(self, luck_cfg: dict, utility, device, amp: bool = True):
        self.cfg = luck_cfg
        self.device = torch.device(device)
        self.amp = amp and self.device.type == "cuda"
        self.vg = load_value(luck_cfg["value_model"], self.device)
        if not self.vg.cfg.oracle_rows:
            raise ValueError("运气修正需要全局模型 V_g（oracle_rows > 0）")
        self.grp = load_grp(luck_cfg["grp"], self.device)
        self.diag = {k: load_value(p, self.device) for k, p in (luck_cfg.get("diag_value_models") or {}).items() if p}
        u = torch.tensor(utility, dtype=torch.float32)
        ranks = torch.from_numpy(perm_rank_table())  # [24, 4 相对座位]
        self.perm_util = u[ranks].to(self.device)  # [24, 4]：排列下各相对座位的效用
        self.utility = u.to(self.device)
        self.rel_perm = torch.from_numpy(rel_perm_table()).to(self.device)
        self.batch = int(luck_cfg.get("batch", 2048))

    # ---- 局况先验 ----
    def _grp_rows(self, boundaries: np.ndarray) -> torch.Tensor:
        return grp_log_probs(self.grp, [boundaries], self.device)[0]  # [局数, 24]，绝对座位排列

    def _context(self, bnd: torch.Tensor, grp_abs: torch.Tensor, kyoku: torch.Tensor, seat: torch.Tensor):
        """每个局面的 glob [n,10] 与 grp_start [n,24]（相对视角座位），同 mjvalue.data.LabelTable.attach_td。"""
        row = bnd[kyoku]
        seats = (seat[:, None] + torch.arange(4, device=self.device)[None, :]) % 4
        scores = row[:, 3:7].float().gather(1, seats) * 100.0 / 100000.0
        oya_rel = (row[:, 0].long() % 4 - seat) % 4
        glob = torch.cat([(row[:, 0].float() / 8.0)[:, None], (row[:, 1].float() / 10.0)[:, None],
                          (row[:, 2].float() / 4.0)[:, None], scores,
                          torch.nn.functional.one_hot(oya_rel, 4)[:, 1:].float()], dim=1)
        grp_start = grp_abs[kyoku].float().gather(1, self.rel_perm[seat])
        return glob, grp_start

    @torch.inference_mode()
    def _value_logp(self, model: ValueModel, obs, oracle, tokens, n_tokens, glob, grp_start) -> torch.Tensor:
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            _, h = model.encode(obs, tokens if model.cfg.arch == "b1" else None,
                                n_tokens if model.cfg.arch == "b1" else None,
                                oracle if model.cfg.oracle_rows else None, glob if model.cfg.glob_dim else None)
            v = model.v_head(h)[:, :N_PERM].float()
        if model.cfg.grp_prior:
            v = v + grp_start
        return model.calibrated(v, "v")

    @torch.inference_mode()
    def score(self, g: EncodedGame) -> dict:
        """一局 → 结果记录（原始效用、修正后效用、运气项分解）与诊断行。"""
        u_end = float(self.utility[g.rank])
        out = {**g.meta, "seat": g.seat, "rank": g.rank, "score": g.final_score, "u": u_end}
        if g.luck is None:
            return {"record": out, "diag": None}
        d = g.luck
        n = len(d["weight"])
        bnd = torch.from_numpy(g.boundaries.astype(np.int64)).to(self.device)
        grp_abs = self._grp_rows(g.boundaries)
        grp_abs = torch.as_tensor(grp_abs, device=self.device)
        ev = torch.from_numpy(d["sample_event"]).to(self.device)
        ev_seat = torch.from_numpy(d["ev_seat"]).to(self.device)
        ev_kyoku = torch.from_numpy(d["ev_kyoku"]).to(self.device)
        seat = ev_seat[ev]
        kyoku = ev_kyoku[ev]
        glob, grp_start = self._context(bnd, grp_abs, kyoku, seat)
        rel = (g.seat - seat) % 4  # 挑战者相对视角座位
        actual = torch.from_numpy(d["actual"]).to(self.device)
        u_vg = torch.empty(n, device=self.device)
        diag_u = {k: torch.full((n,), float("nan"), device=self.device) for k in self.diag}
        obs_all = torch.from_numpy(d["obs_f16_bits"].view(np.float16))
        oracle_all = torch.from_numpy(d["oracle_f16_bits"].view(np.float16))
        tok_all = torch.from_numpy(d["tokens"])
        ntok_all = torch.from_numpy(d["n_tokens"])
        for s in range(0, n, self.batch):
            sl = slice(s, min(n, s + self.batch))
            obs = obs_all[sl].to(self.device, non_blocking=True)
            oracle = oracle_all[sl].to(self.device, non_blocking=True)
            tok = tok_all[sl].to(self.device, non_blocking=True)
            ntok = ntok_all[sl].to(self.device, non_blocking=True)
            lp = self._value_logp(self.vg, obs, oracle, tok, ntok, glob[sl], grp_start[sl])
            u_vg[sl] = (lp.exp() * self.perm_util[:, rel[sl]].T).sum(-1)
            if self.diag:
                a = actual[sl]
                if bool(a.any()):
                    idx = torch.nonzero(a).squeeze(1)
                    for k, m in self.diag.items():
                        lpd = self._value_logp(m, obs[idx], oracle[idx], tok[idx], ntok[idx], glob[sl][idx],
                                               grp_start[sl][idx])
                        diag_u[k][s + idx] = (lpd.exp() * self.perm_util[:, rel[sl][idx]].T).sum(-1)
        # 每个事件：实际局面的 u 与基线 Σ w u
        m = len(d["ev_kind"])
        w = torch.from_numpy(d["weight"]).to(self.device).float()
        base = torch.zeros(m, device=self.device).index_add_(0, ev, w * u_vg)
        wsum = torch.zeros(m, device=self.device).index_add_(0, ev, w)
        u_act = torch.zeros(m, device=self.device).index_add_(0, ev, torch.where(actual, u_vg, 0.0))
        corrected = torch.from_numpy(d["ev_corrected"]).to(self.device) & (wsum > 0.5)
        luck = torch.where(corrected, u_act - base / wsum.clamp_min(1e-9), 0.0)
        kind = torch.from_numpy(d["ev_kind"]).to(self.device)
        own = ev_seat == g.seat
        luck_total = float(luck.sum())
        out |= {
            "u_corr": u_end - luck_total,
            "luck": luck_total,
            "luck_deal": float(luck[kind == 0].sum()),
            "luck_own_draw": float(luck[(kind == 1) & own].sum()),
            "luck_other_draw": float(luck[(kind == 1) & ~own].sum()),
            "n_events": int(corrected.sum()),
            "n_samples": n,
        }
        # 诊断行：每个实际局面一行
        ai = torch.nonzero(actual).squeeze(1)
        e_of = ev[ai]
        u_grp = (grp_start[ai].exp() * self.perm_util[:, rel[ai]].T).sum(-1)
        diag = {
            "kyoku": ev_kyoku[e_of].to(torch.int16),
            "event_idx": torch.from_numpy(d["ev_idx"]).to(self.device)[e_of].to(torch.int32),
            "view_rel": rel[ai].to(torch.int8),  # 挑战者相对视角座位（0 = 挑战者自己摸牌）
            "kind": kind[e_of].to(torch.int8),
            "shanten": torch.from_numpy(d["ev_shanten"]).to(self.device)[e_of].to(torch.int8),
            "u_vg": u_vg[ai].float(),
            "u_grp": u_grp.float(),
            "luck": luck[e_of].float(),
        }
        for k, v in diag_u.items():
            diag[f"u_{k}"] = v[ai].float()
        diag = {k: v.cpu().numpy() for k, v in diag.items()}
        return {"record": out, "diag": diag}
