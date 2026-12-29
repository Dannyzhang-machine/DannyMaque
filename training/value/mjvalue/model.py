"""场况模型结构与损失。

输入与软件里的 Mortal 完全相同：libriichi v4 观测 (1012, 34) + 46 维合法掩码；B1 另读玩家视角事件 token。

**B0（局面分支，v2 第 4.1 节）**
`(1012,34) → 1×1 卷积压缩到 C 通道 + 牌种嵌入 → N 个预激活残差块 → 34 个逐牌特征 + 全局特征`。
残差块用 GroupNorm + SiLU + 通道注意力（SE）。卷积“分花色”：万/筒/索三门数牌共享一组 1×3 卷积、
各自填充（九万和一筒不相邻），字牌只做逐点变换。

**B1（主线，v2 第 4.2/4.3 节）**
B0 的同一局面分支，加上事件分支：本局玩家视角事件 → 因果 Transformer（RMSNorm + RoPE + SwiGLU）。
34 个逐牌特征和全局特征作为 query，经少量交叉注意力读取事件特征，门控残差融合（门控初值为 0，
训练开始时 B1 与 B0 输出完全相同，再逐步学会使用历史）。

**输出头**
- V(s)：最终排列 24 类 logits（相对座位，0=自己），辅助 ΔΦ[4]、本局结果 7 类、本局点数变化[4]
- Q(s,a)：动作嵌入 + 动作对应牌的逐牌特征 + 共享局面向量 → 最终排列 24 类、当前窗口放铳 logit、自己的 ΔΦ
  训练时只监督人类实际选择的动作；推理时可对全部合法动作批量计算。
  期望效用 U = Σ P(排列)·u(自己名次)，u = (3,1,-1,-3)/3；优势 A = U(Q) − U(V)。

**v2 全局场况模型 V_g（`oracle_rows`/`glob_dim`/`grp_prior`）**
- 输入另拼接特权观测（对手手牌等 51 行，与 v4 观测按通道拼接）和本局开始时的精确局况向量 glob；
- `grp_prior=True` 时 V 与 Q 的排列 logits = 本局开始时冻结 GRP 的对数概率 + 网络输出的修正量（输出头零初始化，
  所以训练开始时 V_g 恰好等于 GRP），训练目标见 `mjvalue.td`。

**v2 自身视角模型 V_h / Q_h（`belief_head`）**
- 与 V_g 同样的局况向量和 GRP 先验（都是公开信息），但没有特权观测；训练目标是冻结 V_g 的输出，见 `mjvalue.selfview`；
- `belief_head=True` 时另有“猜对手手牌”的辅助头：从逐牌特征预测三家对手每种牌的张数（0..4）与听牌，
  从全局向量预测三家是否听牌。标签就是特权观测，推理时不需要。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from . import import_mjgrp

import_mjgrp()
from mjgrp.model import PERM_UTILITY, RANK_ONEHOT  # noqa: E402

OBS_CHANNELS, N_TILES, ACTION_SPACE = 1012, 34, 46
N_COUNT = 5  # 对手某种牌的张数 0..4
N_Q_ACTIONS = 2 * ACTION_SPACE  # 0..45 普通决策；46+t 为杠选牌阶段选择牌 t
N_OUTCOMES = 7
EV_FIELDS, EV_TYPES, EV_TILES = 8, 12, 39


def _action_tiles() -> torch.Tensor:
    """每个 Q 动作对应的牌种（0..33），没有对应牌时为 -1。"""
    table = torch.full((N_Q_ACTIONS,), -1, dtype=torch.long)
    for a in range(34):
        table[a] = a
        table[ACTION_SPACE + a] = a  # 杠选牌
    table[34], table[35], table[36] = 4, 13, 22  # 赤五万/筒/索
    return table


@dataclass
class ValueConfig:
    arch: str = "b1"  # b0 | b1
    channels: int = 256
    blocks: int = 16
    se_reduction: int = 8
    gn_groups: int = 32
    hidden: int = 512
    dropout: float = 0.1
    ev_dim: int = 256
    ev_layers: int = 4
    ev_heads: int = 8
    fuse_layers: int = 2
    fuse_gate_init: float = 0.0  # 事件融合门初值。0 时注意力分支起初拿不到梯度（V_g 里两个注意力门训练后仍约 0.001）
    max_events: int = 256
    oracle_rows: int = 0  # v2 全局模型：特权观测行数（51）；0 = 自身视角模型
    glob_dim: int = 0  # v2：局况向量维数（10）；0 = 不用
    grp_prior: bool = False  # v2：排列 logits 以本局开始时的 GRP 对数概率为起点
    belief_head: bool = False  # v2 自身视角模型：猜对手手牌的辅助头
    score_head: bool = False  # rl_v6：独立的终局点数（10k 单位）V/Q 预测头
    settlement_dim: int = 0  # rl_v6：结算向量维度（20 = 四家×5 或 5 = 自身）；0 = 关闭 FiLM

    def to_dict(self):
        return asdict(self)


class FiLMGenerator(nn.Module):
    """轻量 MLP：将结算向量 w [B, D] 映射为逐块与全局的 FiLM 参数 (gamma_delta, beta)。

    末层投影零初始化：初始时 gamma = 1 + 0 = 1、beta = 0，加载旧 checkpoint 热启动时前向输出严格不变。
    """

    def __init__(self, settlement_dim: int, channels: int, n_blocks: int, head_dim: int, film_hidden: int = 128):
        super().__init__()
        self.settlement_dim = settlement_dim
        self.channels = channels
        self.n_blocks = n_blocks
        self.head_dim = head_dim
        self.net = nn.Sequential(
            nn.Linear(settlement_dim, film_hidden),
            nn.SiLU(),
            nn.Linear(film_hidden, film_hidden),
            nn.SiLU(),
        )
        self.block_proj = nn.Linear(film_hidden, n_blocks * 2 * channels) if n_blocks > 0 else None
        self.head_proj = nn.Linear(film_hidden, 2 * head_dim) if head_dim > 0 else None
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
        if self.block_proj is not None:
            nn.init.zeros_(self.block_proj.weight)
            nn.init.zeros_(self.block_proj.bias)
        if self.head_proj is not None:
            nn.init.zeros_(self.head_proj.weight)
            nn.init.zeros_(self.head_proj.bias)

    def forward(self, w: torch.Tensor):
        f = self.net(w.float())
        block_film = None
        if self.block_proj is not None:
            bf = self.block_proj(f).view(w.shape[0], self.n_blocks, 2, self.channels)
            block_film = (bf[:, :, 0], bf[:, :, 1])
        head_film = None
        if self.head_proj is not None:
            hf = self.head_proj(f).view(w.shape[0], 2, self.head_dim)
            head_film = (hf[:, 0], hf[:, 1])
        return block_film, head_film


class SuitConv(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.suited = nn.Conv2d(c, c, (1, 3), padding=(0, 1), bias=False)
        self.honor = nn.Conv1d(c, c, 1, bias=False)

    def forward(self, x):  # [B, C, 34]
        B, C, _ = x.shape
        s = self.suited(x[:, :, :27].reshape(B, C, 3, 9)).reshape(B, C, 27)
        return torch.cat([s, self.honor(x[:, :, 27:])], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cfg: ValueConfig):
        super().__init__()
        c = cfg.channels
        self.norm1 = nn.GroupNorm(cfg.gn_groups, c)
        self.conv1 = SuitConv(c)
        self.norm2 = nn.GroupNorm(cfg.gn_groups, c)
        self.conv2 = SuitConv(c)
        self.se = nn.Sequential(nn.Linear(c, c // cfg.se_reduction), nn.SiLU(), nn.Linear(c // cfg.se_reduction, c))

    def forward(self, x):
        y = self.conv1(F.silu(self.norm1(x)))
        y = self.conv2(F.silu(self.norm2(y)))
        y = y * torch.sigmoid(self.se(y.mean(-1)))[:, :, None]
        return x + y


class Rotary(nn.Module):
    def __init__(self, head_dim: int, max_len: int, base: float = 10000.0):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        freqs = torch.outer(torch.arange(max_len).float(), inv)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, v):  # [B, H, T, Dh]
        T = v.shape[-2]
        cos, sin = self.cos[:T].to(v.dtype), self.sin[:T].to(v.dtype)
        v1, v2 = v[..., 0::2], v[..., 1::2]
        return torch.stack([v1 * cos - v2 * sin, v1 * sin + v2 * cos], dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, d: int, dropout: float):
        super().__init__()
        hidden = int(math.ceil(8 * d / 3 / 32) * 32)
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.down(F.silu(self.gate(x)) * self.up(x)))


class CausalBlock(nn.Module):
    def __init__(self, d: int, heads: int, rope: Rotary, dropout: float):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = nn.RMSNorm(d)
        self.ffn = SwiGLU(d, dropout)
        self.rope = rope
        self.dropout = dropout

    def forward(self, h):
        B, T, D = h.shape
        q, k, v = self.qkv(self.norm1(h)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        q, k = self.rope(q), self.rope(k)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        h = h + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return h + self.ffn(self.norm2(h))


class CrossFuse(nn.Module):
    """query（34 张牌 + 1 个全局）读取事件特征；门控残差，门初值 fuse_gate_init（默认 0）。"""

    def __init__(self, d: int, heads: int, dropout: float, gate_init: float = 0.0):
        super().__init__()
        self.heads = heads
        self.norm_q = nn.RMSNorm(d)
        self.norm_kv = nn.RMSNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm_f = nn.RMSNorm(d)
        self.ffn = SwiGLU(d, dropout)
        self.gate_attn = nn.Parameter(torch.full((), float(gate_init)))
        self.gate_ffn = nn.Parameter(torch.full((), float(gate_init)))

    def forward(self, q_in, ev, attn_mask):
        B, Q, D = q_in.shape
        L = ev.shape[1]
        hd = D // self.heads
        q = self.q(self.norm_q(q_in)).view(B, Q, self.heads, hd).transpose(1, 2)
        k, v = self.kv(self.norm_kv(ev)).view(B, L, 2, self.heads, hd).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = q_in + torch.tanh(self.gate_attn) * self.proj(a.transpose(1, 2).reshape(B, Q, D))
        return x + torch.tanh(self.gate_ffn) * self.ffn(self.norm_f(x))


class EventEncoder(nn.Module):
    def __init__(self, cfg: ValueConfig):
        super().__init__()
        d = cfg.ev_dim
        self.type_emb = nn.Embedding(EV_TYPES, d)
        self.actor_emb = nn.Embedding(4, d)
        self.tile_emb = nn.Embedding(EV_TILES, d)
        self.consumed_emb = nn.Embedding(EV_TILES, d)
        self.tsumogiri_emb = nn.Embedding(3, d)
        self.target_emb = nn.Embedding(5, d)
        rope = Rotary(d // cfg.ev_heads, cfg.max_events)
        self.blocks = nn.ModuleList(CausalBlock(d, cfg.ev_heads, rope, cfg.dropout) for _ in range(cfg.ev_layers))
        self.norm = nn.RMSNorm(d)

    def forward(self, tokens):  # [B, L, 8] uint8
        t = tokens.long()
        h = (self.type_emb(t[..., 0]) + self.actor_emb(t[..., 1]) + self.tile_emb(t[..., 2])
             + self.tsumogiri_emb(t[..., 3]) + self.consumed_emb(t[..., 4]) + self.consumed_emb(t[..., 5])
             + self.consumed_emb(t[..., 6]) + self.target_emb(t[..., 7]))
        for block in self.blocks:
            h = block(h)
        return self.norm(h)


class ValueModel(nn.Module):
    def __init__(self, cfg: ValueConfig):
        super().__init__()
        if cfg.arch not in ("b0", "b1"):
            raise ValueError(f"未知结构 {cfg.arch}")
        self.cfg = cfg
        c, h = cfg.channels, cfg.hidden
        self.stem = nn.Conv1d(OBS_CHANNELS + cfg.oracle_rows, c, 1)
        self.glob_proj = nn.Linear(cfg.glob_dim, h) if cfg.glob_dim else None
        self.tile_pos = nn.Parameter(torch.zeros(c, N_TILES))
        self.blocks = nn.ModuleList(ResBlock(cfg) for _ in range(cfg.blocks))
        self.trunk_norm = nn.GroupNorm(cfg.gn_groups, c)
        self.global_proj = nn.Linear(2 * c, h)
        if cfg.arch == "b1":
            e = cfg.ev_dim
            self.events = EventEncoder(cfg)
            self.tile_to_ev = nn.Linear(c, e)
            self.global_to_ev = nn.Linear(h, e)
            self.fuse = nn.ModuleList(CrossFuse(e, cfg.ev_heads, cfg.dropout, cfg.fuse_gate_init) for _ in range(cfg.fuse_layers))
            self.ev_to_tile = nn.Linear(e, c)
            self.ev_to_global = nn.Linear(e, h)
        self.shared = nn.Sequential(nn.RMSNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Dropout(cfg.dropout))
        self.v_head = nn.Linear(h, 24 + 4 + N_OUTCOMES + 4)
        self.act_emb = nn.Embedding(N_Q_ACTIONS, h)
        self.act_tile_proj = nn.Linear(c, h)
        self.q_mlp = nn.Sequential(nn.RMSNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Dropout(cfg.dropout))
        self.q_head = nn.Linear(h, 24 + 1 + 1)
        self.v_score_head = nn.Linear(h, 1) if cfg.score_head else None
        self.q_score_head = nn.Linear(h, 1) if cfg.score_head else None
        self.n_film_blocks = min(4, cfg.blocks) if cfg.settlement_dim > 0 else 0
        self.film = (FiLMGenerator(cfg.settlement_dim, c, self.n_film_blocks, h)
                     if cfg.settlement_dim > 0 else None)
        if cfg.belief_head:
            self.belief_tile = nn.Sequential(nn.Conv1d(c, c, 1), nn.SiLU(), nn.Conv1d(c, 3 * (N_COUNT + 1), 1))
            self.belief_tenpai = nn.Linear(h, 3)
        self.register_buffer("action_tile", _action_tiles(), persistent=False)
        self.register_buffer("perm_utility_self", PERM_UTILITY[:, 0].clone(), persistent=False)
        self.register_buffer("rank_onehot_self", RANK_ONEHOT[:, 0].clone(), persistent=False)  # [24, 4]
        self.register_buffer("temperature_v", torch.ones(()))
        self.register_buffer("temperature_q", torch.ones(()))
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="linear")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        for block in self.blocks:  # 残差分支末层置零：初始时每个残差块是恒等映射
            nn.init.zeros_(block.conv2.suited.weight)
            nn.init.zeros_(block.conv2.honor.weight)
        if self.cfg.arch == "b1":
            depth = 0.02 / math.sqrt(2 * max(1, self.cfg.ev_layers))
            for block in self.events.blocks:
                nn.init.normal_(block.proj.weight, std=depth)
                nn.init.normal_(block.ffn.down.weight, std=depth)
        for head in (self.v_head, self.q_head, self.v_score_head, self.q_score_head):  # 初始输出：均匀排列分布、ΔΦ 与点数为 0
            if head is not None:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        if self.film is not None:
            self.film.reset_parameters()

    def _prepare_w(self, w: torch.Tensor | None, batch_size: int, device: torch.device) -> torch.Tensor:
        if w is None:
            return torch.zeros((batch_size, self.cfg.settlement_dim), device=device, dtype=torch.float32)
        if w.dim() == 1:
            w = w.unsqueeze(0).expand(batch_size, -1)
        if w.shape[-1] == 5 and self.cfg.settlement_dim == 20:
            w = w.repeat(1, 4)
        if w.shape != (batch_size, self.cfg.settlement_dim):
            raise ValueError(f"结算向量 w 形状 {tuple(w.shape)} 与 (B={batch_size}, settlement_dim={self.cfg.settlement_dim}) 不匹配")
        return w

    # ---- 主干 ----
    def encode(self, obs, tokens=None, n_tokens=None, oracle=None, glob=None, w=None):
        """obs [B,1012,34]（全局模型另有 oracle [B,51,34]、glob [B,10]、可选 w [B,settlement_dim]）→ (逐牌特征 [B,C,34], 共享局面向量 [B,H])。"""
        if self.cfg.oracle_rows:
            if oracle is None:
                raise ValueError("全局模型需要特权观测 oracle")
            obs = torch.cat([obs, oracle], dim=1)
        block_film, head_film = (self.film(self._prepare_w(w, obs.shape[0], obs.device))
                                 if self.film is not None else (None, None))
        x = self.stem(obs.float()) + self.tile_pos  # autocast 下卷积自动转 bf16
        film_start = self.cfg.blocks - self.n_film_blocks
        for i, block in enumerate(self.blocks):
            x = block(x)
            if block_film is not None and i >= film_start:
                gd = block_film[0][:, i - film_start, :, None].to(x.dtype)
                bt = block_film[1][:, i - film_start, :, None].to(x.dtype)
                x = x * (1.0 + gd) + bt
        x = F.silu(self.trunk_norm(x))
        g = self.global_proj(torch.cat([x.mean(-1), x.amax(-1)], dim=-1))
        if self.glob_proj is not None:
            if glob is None:
                raise ValueError("配置了 glob_dim，需要局况向量 glob")
            g = g + self.glob_proj(glob.float())
        if head_film is not None:
            gd_g = head_film[0].to(g.dtype)
            bt_g = head_film[1].to(g.dtype)
            g = g * (1.0 + gd_g) + bt_g
        if self.cfg.arch == "b1":
            if tokens is None:
                raise ValueError("B1 需要事件 token")
            ev = self.events(tokens)
            L = ev.shape[1]
            valid = torch.arange(L, device=ev.device)[None, :] < n_tokens[:, None]  # [B, L]
            attn_mask = valid[:, None, None, :]  # [B, 1, 1, L]，True 为可见
            q = torch.cat([self.tile_to_ev(x.transpose(1, 2)), self.global_to_ev(g)[:, None, :]], dim=1)
            for layer in self.fuse:
                q = layer(q, ev, attn_mask)
            x = x + self.ev_to_tile(q[:, :N_TILES]).transpose(1, 2)
            g = g + self.ev_to_global(q[:, N_TILES])
        return x, self.shared(g)

    def _q_features(self, tiles, h, q_action):
        squeeze = q_action.dim() == 1
        a = q_action[:, None] if squeeze else q_action
        tile = self.action_tile[a]  # [B, K]
        feats = tiles.transpose(1, 2)  # [B, 34, C]
        gathered = feats.gather(1, tile.clamp(min=0)[..., None].expand(-1, -1, feats.shape[-1]))
        z = h[:, None, :] + self.act_emb(a) + self.act_tile_proj(gathered) * (tile >= 0)[..., None].to(h.dtype)
        qf = self.q_mlp(z)
        return qf[:, 0] if squeeze else qf

    def q_from(self, tiles, h, q_action):
        """q_action [B] 或 [B, K]（取值 0..91）→ [.., 26]：24 排列 logits、放铳 logit、自己 ΔΦ。"""
        return self.q_head(self._q_features(tiles, h, q_action))

    def q_score_from(self, tiles, h, q_action):
        """q_action [B] 或 [B, K] → [..] 终局点数预测（FP32，需 score_head=True）。"""
        if self.q_score_head is None:
            raise RuntimeError("q_score_from 需要 score_head=True")
        return self.q_score_head(self._q_features(tiles, h, q_action)).squeeze(-1).float()

    def forward(self, obs, action, kan_select, tokens=None, n_tokens=None, oracle=None, glob=None, grp_start=None,
                w=None) -> dict:
        tiles, h = self.encode(obs, tokens, n_tokens, oracle, glob, w=w)
        v = self.v_head(h)
        qf = self._q_features(tiles, h, action + ACTION_SPACE * kan_select.long())
        q = self.q_head(qf)
        v_logits, q_logits = v[:, :24], q[:, :24]
        if self.cfg.grp_prior:
            if grp_start is None:
                raise ValueError("grp_prior=True 需要本局开始时的 GRP 对数概率 grp_start")
            v_logits = v_logits.float() + grp_start
            q_logits = q_logits.float() + grp_start
        out = {"v_logits": v_logits, "v_dphi": v[:, 24:28], "v_outcome": v[:, 28:28 + N_OUTCOMES],
               "v_dscore": v[:, 28 + N_OUTCOMES:], "q_logits": q_logits, "q_dealin": q[:, 24], "q_dphi": q[:, 25]}
        if self.cfg.score_head:
            out["v_score"] = self.v_score_head(h).squeeze(-1).float()
            out["q_score"] = self.q_score_head(qf).squeeze(-1).float()
        if self.cfg.belief_head:
            bt = self.belief_tile(tiles).view(tiles.shape[0], 3, N_COUNT + 1, N_TILES)
            out["belief_count"] = bt[:, :, :N_COUNT].transpose(2, 3)  # [B, 3 家, 34, 5]
            out["belief_wait"] = bt[:, :, N_COUNT]  # [B, 3 家, 34]
            out["belief_tenpai"] = self.belief_tenpai(h)  # [B, 3 家]
        return out

    # ---- 推理与评估用的派生量（FP32） ----
    def utility(self, log_probs):
        return log_probs.exp() @ self.perm_utility_self

    def self_rank_probs(self, log_probs):
        return log_probs.exp() @ self.rank_onehot_self

    def calibrated(self, logits, which: str):
        t = self.temperature_v if which == "v" else self.temperature_q
        return F.log_softmax(logits.float() / t, dim=-1)


DEFAULT_LOSS_WEIGHTS = {"utility": 1.0, "q": 1.0, "dphi": 2.0, "outcome": 0.25, "dscore": 0.25, "dealin": 1.0}


def value_loss(out: dict, b: dict, perm_utility_self: torch.Tensor, w: dict):
    """主目标：V 与 Q 的最终排列 CE + 期望效用 MSE；辅助：ΔΦ、本局结果、点数变化、当前窗口放铳。

    每个样本等权：每个半庄每个座位抽相同个数的决策点，相当于每个座位-半庄总权重相同。
    返回 (loss, 统计)；统计为批内求和，便于跨卡归约。
    """
    perm, u_true = b["perm"], b["u_true"]
    v_lp = F.log_softmax(out["v_logits"].float(), -1)
    q_lp = F.log_softmax(out["q_logits"].float(), -1)
    v_nll = -v_lp.gather(1, perm[:, None]).squeeze(1)
    q_nll = -q_lp.gather(1, perm[:, None]).squeeze(1)
    v_mse = (v_lp.exp() @ perm_utility_self - u_true).pow(2)
    q_mse = (q_lp.exp() @ perm_utility_self - u_true).pow(2)
    dphi_mse = (out["v_dphi"].float() - b["dphi"]).pow(2).mean(-1)
    q_dphi_mse = (out["q_dphi"].float() - b["dphi"][:, 0]).pow(2)
    outcome_nll = F.cross_entropy(out["v_outcome"].float(), b["outcome"], reduction="none")
    dscore_mse = (out["v_dscore"].float() - b["dscore"]).pow(2).mean(-1)
    has_di = b["deal_in"] >= 0
    di_bce = F.binary_cross_entropy_with_logits(out["q_dealin"].float(), b["deal_in"].clamp(min=0).float(), reduction="none")
    di_bce = di_bce * has_di
    n = perm.shape[0]
    loss = (v_nll + w["utility"] * v_mse + w["q"] * (q_nll + w["utility"] * q_mse)
            + w["dphi"] * (dphi_mse + q_dphi_mse) + w["outcome"] * outcome_nll + w["dscore"] * dscore_mse
            + w["dealin"] * di_bce).sum() / n
    stats = torch.stack([v_nll.sum(), q_nll.sum(), v_mse.sum(), q_mse.sum(), dphi_mse.sum(), outcome_nll.sum(),
                         dscore_mse.sum(), di_bce.sum(), has_di.sum().float(), torch.tensor(float(n), device=perm.device)])
    return loss, stats.detach()


STAT_NAMES = ("v_perm_nll", "q_perm_nll", "v_utility_mse", "q_utility_mse", "dphi_mse", "outcome_nll", "dscore_mse",
              "dealin_bce", "dealin_count", "samples")


def summarize_stats(stats: torch.Tensor) -> dict:
    s = stats.tolist()
    n = max(s[9], 1.0)
    out = {name: s[i] / n for i, name in enumerate(STAT_NAMES[:7])}
    out["dealin_bce"] = s[7] / max(s[8], 1.0)
    out["samples"] = int(s[9])
    return out


def upgrade_value_state_dict(
    src_ckpt: dict | str | Path,
    *,
    score_head: bool = True,
    settlement_dim: int = 20,
) -> tuple[ValueModel, ValueConfig]:
    """将已有 ValueModel checkpoint 升级为带 score_head / FiLM 的 rl_v6 结构并校验原有权重全部精确加载。"""
    ckpt = torch.load(src_ckpt, map_location="cpu", weights_only=False) if isinstance(src_ckpt, (str, Path)) else src_ckpt
    src_cfg = dict(ckpt["config"])
    src_state = ckpt["model"]
    new_cfg = ValueConfig(**{**src_cfg, "score_head": score_head, "settlement_dim": settlement_dim})
    new_model = ValueModel(new_cfg)
    missing, unexpected = new_model.load_state_dict(src_state, strict=False)
    allowed_prefixes = []
    if score_head and not src_cfg.get("score_head", False):
        allowed_prefixes.extend(("v_score_head.", "q_score_head."))
    if settlement_dim > 0 and not src_cfg.get("settlement_dim", 0):
        allowed_prefixes.append("film.")
    bad_missing = [k for k in missing if not any(k.startswith(p) for p in allowed_prefixes)]
    if unexpected or bad_missing:
        raise RuntimeError(f"升级 ValueModel 失败：原权重缺失 {bad_missing}，多余 {unexpected}")
    return new_model, new_cfg


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
