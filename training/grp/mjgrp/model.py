"""GRP 模型结构。

两种结构共用同一个“局边界特征层”和同一个 24 排列输出头：

- transformer（主线）：因果 Transformer，第 t 局的预测能看到第 0..t 局的边界；
  Pre-RMSNorm + 多头注意力（PyTorch SDPA，因果掩码）+ SwiGLU 前馈 + RoPE 位置编码。
- mlp（对照）：只看当前这一局的边界，用来检验历史信息到底有没有用（v2 方案第 6 节）。

模型输入是原始整数边界 [B, T, 7]（见 extract.BOUNDARY_FIELDS）和平台编号 [B]；
所有派生特征在模型内部计算，训练与推理共用同一份代码，避免两边特征不一致。

输出为四家最终名次的 24 种排列的 logits。第 k 种排列 PERMUTATIONS[k] 是
“每个座位的名次”元组（0 为一位）。从排列概率可精确得到每家的一至四位概率与期望效用，
不会出现四个独立头那样“人人 60% 一位”的自相矛盾。
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

PERMUTATIONS = list(itertools.permutations(range(4)))  # 每项：座位 0..3 的名次
UTILITY_BY_RANK = (1.0, 1.0 / 3.0, -1.0 / 3.0, -1.0)  # u = (3, 1, -1, -3) / 3
NUM_ROUND_IDX = 16  # 东南西北 × 1–4 局
N_CONT_FEATURES = 33


def _perm_tables():
    rank_onehot = torch.zeros(24, 4, 4)  # [排列, 座位, 名次]
    utility = torch.zeros(24, 4)  # [排列, 座位]
    code_to_perm = torch.full((256,), -1, dtype=torch.long)
    for k, ranks in enumerate(PERMUTATIONS):
        for seat, rank in enumerate(ranks):
            rank_onehot[k, seat, rank] = 1.0
            utility[k, seat] = UTILITY_BY_RANK[rank]
        code_to_perm[ranks[0] * 64 + ranks[1] * 16 + ranks[2] * 4 + ranks[3]] = k
    return rank_onehot, utility, code_to_perm


RANK_ONEHOT, PERM_UTILITY, _CODE_TO_PERM = _perm_tables()


def ranks_to_perm_index(rank_by_player: torch.Tensor) -> torch.Tensor:
    """[..., 4] 名次 → [...] 排列编号。"""
    r = rank_by_player.long()
    code = r[..., 0] * 64 + r[..., 1] * 16 + r[..., 2] * 4 + r[..., 3]
    index = _CODE_TO_PERM.to(r.device)[code]
    if (index < 0).any():
        raise ValueError("名次不是 0..3 的排列")
    return index


@dataclass
class GRPConfig:
    arch: str = "transformer"  # transformer | mlp
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    ff_mult: float = 8.0 / 3.0
    dropout: float = 0.1
    max_len: int = 64
    score_head: bool = False

    def to_dict(self):
        return asdict(self)


def boundary_features(x: torch.Tensor) -> torch.Tensor:
    """原始边界 [B, T, 7]（整数，点数单位 100）→ 连续特征 [B, T, 33]。

    - 四家点数相对 25000 的偏差（/10000）
    - 两两点差 6 项（/10000）
    - 当前名次 one-hot 4×4（同点座位小者在前，与最终名次规则一致）
    - 庄家 one-hot 4
    - 本场（截断 8 后 /4、log1p）与供托（/2）
    """
    x = x.float()
    round_idx = x[..., 0]
    honba, kyotaku = x[..., 1], x[..., 2]
    scores = x[..., 3:7] * 100.0
    rel = (scores - 25000.0) / 10000.0
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    diffs = torch.stack([rel[..., i] - rel[..., j] for i, j in pairs], dim=-1)
    above = scores.unsqueeze(-2) > scores.unsqueeze(-1)  # [.., i, j]: j 比 i 高
    tie_before = (scores.unsqueeze(-2) == scores.unsqueeze(-1)) & torch.ones(4, 4, dtype=torch.bool, device=x.device).tril(-1)
    rank_now = (above | tie_before).sum(-1)  # [B, T, 4]
    rank_onehot = F.one_hot(rank_now, 4).float().flatten(-2)
    dealer = F.one_hot((round_idx.long() % 4), 4).float()
    counters = torch.stack([honba.clamp(max=8) / 4.0, torch.log1p(honba), kyotaku / 2.0], dim=-1)
    return torch.cat([rel, diffs, rank_onehot, dealer, counters], dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_len: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor):
        # q, k: [B, H, T, Dh]
        T = q.shape[-2]
        cos, sin = self.cos[:T].to(q.dtype), self.sin[:T].to(q.dtype)

        def rotate(v):
            v1, v2 = v[..., 0::2], v[..., 1::2]
            return torch.stack([v1 * cos - v2 * sin, v1 * sin + v2 * cos], dim=-1).flatten(-2)

        return rotate(q), rotate(k)


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int, dropout: float):
        super().__init__()
        self.w_gate = nn.Linear(d, hidden, bias=False)
        self.w_up = nn.Linear(d, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class CausalBlock(nn.Module):
    def __init__(self, cfg: GRPConfig, rope: RotaryEmbedding, hidden: int):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.norm1 = nn.RMSNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, hidden, cfg.dropout)
        self.attn_dropout = cfg.dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.rope = rope

    def forward(self, h):
        B, T, D = h.shape
        q, k, v = self.qkv(self.norm1(h)).view(B, T, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        q, k = self.rope(q, k)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.attn_dropout if self.training else 0.0)
        h = h + self.resid_dropout(self.proj(a.transpose(1, 2).reshape(B, T, D)))
        return h + self.ffn(self.norm2(h))


class MLPBlock(nn.Module):
    def __init__(self, cfg: GRPConfig, hidden: int):
        super().__init__()
        self.norm = nn.RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, hidden, cfg.dropout)

    def forward(self, h):
        return h + self.ffn(self.norm(h))


class GRPModel(nn.Module):
    def __init__(self, cfg: GRPConfig):
        super().__init__()
        if cfg.arch not in ("transformer", "mlp"):
            raise ValueError(f"未知结构 {cfg.arch}")
        if cfg.d_model % cfg.n_heads or (cfg.d_model // cfg.n_heads) % 2:
            raise ValueError("d_model 必须能被 n_heads 整除且每头维度为偶数")
        self.cfg = cfg
        d = cfg.d_model
        hidden = int(math.ceil(cfg.ff_mult * d / 32) * 32)
        self.feature_proj = nn.Linear(N_CONT_FEATURES, d)
        self.round_emb = nn.Embedding(NUM_ROUND_IDX, d)
        self.platform_emb = nn.Embedding(2, d)
        self.in_norm = nn.RMSNorm(d)
        if cfg.arch == "transformer":
            rope = RotaryEmbedding(d // cfg.n_heads, cfg.max_len)
            self.blocks = nn.ModuleList(CausalBlock(cfg, rope, hidden) for _ in range(cfg.n_layers))
        else:
            self.blocks = nn.ModuleList(MLPBlock(cfg, hidden) for _ in range(cfg.n_layers))
        self.out_norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, 24)
        self.score_head = nn.Linear(d, 4) if cfg.score_head else None
        self.register_buffer("temperature", torch.ones(()))  # 校准温度，训练时不使用
        self.register_buffer("perm_utility", PERM_UTILITY.clone(), persistent=False)
        self.register_buffer("rank_onehot", RANK_ONEHOT.clone(), persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
        depth_scale = 0.02 / math.sqrt(2 * max(1, self.cfg.n_layers))
        for block in self.blocks:
            nn.init.normal_(block.ffn.w_down.weight, std=depth_scale)
            if isinstance(block, CausalBlock):
                nn.init.normal_(block.proj.weight, std=depth_scale)
        nn.init.zeros_(self.head.weight)  # 初始输出为均匀分布（NLL = ln 24）
        nn.init.zeros_(self.head.bias)
        if self.score_head is not None:  # 初始残差为 0，输出等于当前点数（10k 单位）
            nn.init.zeros_(self.score_head.weight)
            nn.init.zeros_(self.score_head.bias)

    def forward(self, x: torch.Tensor, platform: torch.Tensor, with_score: bool = False):
        """x: [B, T, 7] 整数边界；platform: [B]（0 天凤，1 雀魂）→ logits [B, T, 24]（或 (logits, score_pred [B, T, 4])）。"""
        if x.shape[1] > self.cfg.max_len:
            raise ValueError(f"局数 {x.shape[1]} 超过 max_len={self.cfg.max_len}")
        round_idx = x[..., 0].long().clamp(0, NUM_ROUND_IDX - 1)
        h = self.feature_proj(boundary_features(x))
        h = h + self.round_emb(round_idx) + self.platform_emb(platform.long())[:, None, :]
        h = self.in_norm(h)
        for block in self.blocks:
            h = block(h)
        h = self.out_norm(h)
        logits = self.head(h)
        if with_score:
            # 边界点数单位为 100；score_norm = (points - 25000) / 10000 = (x - 250) / 100（1.0 = +10,000 点）
            current_10k = (x[..., 3:7].float() - 250.0) / 100.0
            if self.score_head is None:
                score_pred = current_10k
            else:
                score_pred = current_10k + 2.0 * self.score_head(h).float()
            return logits, score_pred
        return logits

    # ---- 由排列分布得到的派生量（均用 FP32 计算） ----
    def calibrated_log_probs(self, logits: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(logits.float() / self.temperature, dim=-1)

    def rank_probs(self, log_probs: torch.Tensor) -> torch.Tensor:
        """[..., 24] → [..., 4 座位, 4 名次]"""
        return torch.einsum("...k,ksr->...sr", log_probs.exp(), self.rank_onehot)

    def expected_utility(self, log_probs: torch.Tensor) -> torch.Tensor:
        """[..., 24] → [..., 4]，即势函数 Φ（各座位的期望顺位效用）。"""
        return log_probs.exp() @ self.perm_utility


def grp_loss(logits: torch.Tensor, target_perm: torch.Tensor, lengths: torch.Tensor,
             perm_utility: torch.Tensor, utility_weight: float,
             score_pred: torch.Tensor | None = None, target_score: torch.Tensor | None = None,
             score_weight: float = 0.0):
    """L = CE(真实排列) + λ·MSE(期望效用, 真实效用) [+ w_s·MSE(预测终局点数, 真实终局点数)]。

    同一半庄的多个边界按 1/局数 加权，每个半庄总权重为 1，避免长半庄权重过大（v2 第 6 节）。
    返回 (标量损失, 统计字典)；统计为未除以批量的总和，便于跨卡归约。
    """
    B, T, _ = logits.shape
    mask = torch.arange(T, device=logits.device)[None, :] < lengths[:, None]
    weight = mask.float() / lengths[:, None].float()
    log_probs = F.log_softmax(logits.float(), dim=-1)
    nll = -log_probs.gather(-1, target_perm[:, None, None].expand(B, T, 1)).squeeze(-1)
    pred_u = log_probs.exp() @ perm_utility
    true_u = perm_utility[target_perm][:, None, :]
    mse = (pred_u - true_u).pow(2).mean(-1)
    nll_sum = (weight * nll).sum()
    mse_sum = (weight * mse).sum()
    loss = (nll_sum + utility_weight * mse_sum) / B
    stats = {"nll_sum": nll_sum.detach(), "mse_sum": mse_sum.detach(), "games": torch.tensor(float(B), device=logits.device)}
    if score_pred is not None and target_score is not None and score_weight > 0.0:
        score_mse = (score_pred.float() - target_score[:, None, :].float()).pow(2).mean(-1)
        score_mse_sum = (weight * score_mse).sum()
        loss = loss + (score_weight * score_mse_sum) / B
        stats["score_mse_sum"] = score_mse_sum.detach()
    return loss, stats


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
