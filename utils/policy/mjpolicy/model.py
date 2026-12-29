"""π₀ 的结构与损失。

**主干**（与场况模型同一套组件，见 mjvalue.model）
`(1012,34) → 1×1 卷积 + 牌种嵌入 → N 个分花色预激活残差块（GroupNorm + SiLU + SE）→ 34 个逐牌特征 + 全局向量`。
B1 另有本局事件 Transformer，经门控交叉注意力融合（门初值 0）。软件推理时只有 v4 观测，所以默认 B0；
B1 作为对照实验，用之前需要在推理端维护事件 token。

**输出头（逐动作打分）**
46 个动作各自打一个 logit：logit(a) = MLP(全局向量 + 动作嵌入 + 杠选牌阶段嵌入 + 动作对应牌的逐牌特征)。
弃牌、赤五和杠选牌都直接读“那张牌”的特征，立直/吃/碰/杠/和/流局/pass 只用全局向量和动作嵌入。
最后一层零初始化：训练开始时对所有合法动作均匀。非法动作在 softmax 前屏蔽。

**训练信号**
人类实际动作的交叉熵（只在合法动作上做 softmax）。只有一个合法动作的决策点（例如立直后摸切）
梯度为零，也不计入指标。可选 label_smoothing：把一小部分概率均匀分给合法动作。
推理用的温度在 valid_calib 上单独拟合，不参与训练。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from . import import_mjvalue

import_mjvalue()
from mjvalue.model import (ACTION_SPACE, N_COUNT, N_TILES, OBS_CHANNELS, CrossFuse, EventEncoder,  # noqa: E402
                           FiLMGenerator, ResBlock)

# Mortal v4 动作空间
A_DISCARD_END = 37  # 0..33 普通牌，34..36 赤五万/筒/索
A_RIICHI, A_CHI_LOW, A_CHI_MID, A_CHI_HIGH, A_PON, A_KAN, A_AGARI, A_RYUKYOKU, A_PASS = range(37, 46)
CALL_ACTIONS = (A_CHI_LOW, A_CHI_MID, A_CHI_HIGH, A_PON, A_KAN)
NEG_INF = -1e9


def action_tiles() -> torch.Tensor:
    """每个动作对应的牌种（0..33），没有对应牌时为 -1。杠选牌阶段动作 t 也是牌 t。"""
    table = torch.full((ACTION_SPACE,), -1, dtype=torch.long)
    table[:34] = torch.arange(34)
    table[34], table[35], table[36] = 4, 13, 22
    return table


@dataclass
class PolicyConfig:
    arch: str = "b0"  # b0 | b1
    channels: int = 256
    blocks: int = 24
    se_reduction: int = 8
    gn_groups: int = 32
    hidden: int = 512
    dropout: float = 0.1
    ev_dim: int = 256
    ev_layers: int = 4
    ev_heads: int = 8
    fuse_layers: int = 2
    max_events: int = 256
    settlement_dim: int = 0
    film_blocks: int = 8
    belief_head: bool = False
    dealin_head: bool = False

    def to_dict(self):
        return asdict(self)


class PolicyModel(nn.Module):
    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        if cfg.arch not in ("b0", "b1"):
            raise ValueError(f"未知结构 {cfg.arch}")
        self.cfg = cfg
        c, h = cfg.channels, cfg.hidden
        self.stem = nn.Conv1d(OBS_CHANNELS, c, 1)
        self.tile_pos = nn.Parameter(torch.zeros(c, N_TILES))
        self.blocks = nn.ModuleList(ResBlock(cfg) for _ in range(cfg.blocks))
        self.trunk_norm = nn.GroupNorm(cfg.gn_groups, c)
        self.global_proj = nn.Linear(2 * c, h)
        if cfg.arch == "b1":
            e = cfg.ev_dim
            self.events = EventEncoder(cfg)
            self.tile_to_ev = nn.Linear(c, e)
            self.global_to_ev = nn.Linear(h, e)
            self.fuse = nn.ModuleList(CrossFuse(e, cfg.ev_heads, cfg.dropout) for _ in range(cfg.fuse_layers))
            self.ev_to_tile = nn.Linear(e, c)
            self.ev_to_global = nn.Linear(e, h)
        self.shared = nn.Sequential(nn.RMSNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Dropout(cfg.dropout))
        self.act_emb = nn.Embedding(ACTION_SPACE, h)
        self.kan_emb = nn.Embedding(2, h)
        self.act_tile_proj = nn.Linear(c, h)
        self.head = nn.Sequential(nn.RMSNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Dropout(cfg.dropout), nn.Linear(h, 1))
        self.n_film_blocks = min(cfg.film_blocks, cfg.blocks) if cfg.settlement_dim > 0 else 0
        self.film = (FiLMGenerator(cfg.settlement_dim, c, self.n_film_blocks, h)
                     if cfg.settlement_dim > 0 else None)
        if cfg.belief_head:
            self.belief_count_head = nn.Sequential(nn.Conv1d(c, c, 1), nn.SiLU(), nn.Conv1d(c, 3 * N_COUNT, 1))
            self.belief_tenpai_head = nn.Linear(h, 3)
        else:
            self.belief_count_head = None
            self.belief_tenpai_head = None
        if cfg.dealin_head:
            self.dealin_head = nn.Sequential(nn.RMSNorm(h), nn.Linear(h, max(1, h // 2)), nn.SiLU(), nn.Linear(max(1, h // 2), 1))
        else:
            self.dealin_head = None
        self.register_buffer("action_tile", action_tiles(), persistent=False)
        self.register_buffer("temperature", torch.ones(()))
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
            depth = 0.02 / (2 * max(1, self.cfg.ev_layers)) ** 0.5
            for block in self.events.blocks:
                nn.init.normal_(block.proj.weight, std=depth)
                nn.init.normal_(block.ffn.down.weight, std=depth)
        nn.init.zeros_(self.head[-1].weight)  # 初始对合法动作均匀
        nn.init.zeros_(self.head[-1].bias)
        if self.film is not None:
            self.film.reset_parameters()

    def _prepare_w(self, w: torch.Tensor | None, batch_size: int, device: torch.device) -> torch.Tensor:
        if w is None:
            return torch.zeros((batch_size, self.cfg.settlement_dim), device=device, dtype=torch.float32)
        if w.dim() == 1:
            w = w.unsqueeze(0).expand(batch_size, -1)
        if w.shape != (batch_size, self.cfg.settlement_dim):
            raise ValueError(f"结算向量 w 形状 {tuple(w.shape)} 与 (B={batch_size}, settlement_dim={self.cfg.settlement_dim}) 不匹配")
        return w

    def encode(self, obs, tokens=None, n_tokens=None, w=None):
        """obs [B,1012,34] → (逐牌特征 [B,C,34], 全局向量 [B,H])。与 ValueModel.encode 相同，只是没有特权输入。"""
        block_film, head_film = (self.film(self._prepare_w(w, obs.shape[0], obs.device))
                                 if self.film is not None else (None, None))
        x = self.stem(obs.float()) + self.tile_pos
        film_start = self.cfg.blocks - self.n_film_blocks
        for i, block in enumerate(self.blocks):
            x = block(x)
            if block_film is not None and i >= film_start:
                gd = block_film[0][:, i - film_start, :, None].to(x.dtype)
                bt = block_film[1][:, i - film_start, :, None].to(x.dtype)
                x = x * (1.0 + gd) + bt
        x = F.silu(self.trunk_norm(x))
        g = self.global_proj(torch.cat([x.mean(-1), x.amax(-1)], dim=-1))
        if self.cfg.arch == "b1":
            if tokens is None:
                raise ValueError("B1 需要事件 token")
            ev = self.events(tokens)
            valid = torch.arange(ev.shape[1], device=ev.device)[None, :] < n_tokens[:, None]
            q = torch.cat([self.tile_to_ev(x.transpose(1, 2)), self.global_to_ev(g)[:, None, :]], dim=1)
            for layer in self.fuse:
                q = layer(q, ev, valid[:, None, None, :])
            x = x + self.ev_to_tile(q[:, :N_TILES]).transpose(1, 2)
            g = g + self.ev_to_global(q[:, N_TILES])
        h = self.shared(g)
        if head_film is not None:
            gd_h = head_film[0].to(h.dtype)
            bt_h = head_film[1].to(h.dtype)
            h = h * (1.0 + gd_h) + bt_h
        return x, h

    def forward(self, obs, mask, kan_select, tokens=None, n_tokens=None, w=None, return_aux: bool = False):
        """→ 46 维 logits（FP32，非法动作为 -1e9）；return_aux=True 时返回 (logits, aux_dict)。"""
        tiles, h = self.encode(obs, tokens, n_tokens, w=w)
        feats = tiles.transpose(1, 2)  # [B, 34, C]
        tile = self.action_tile
        per_tile = self.act_tile_proj(feats[:, tile.clamp(min=0)]) * (tile >= 0)[None, :, None].to(h.dtype)  # [B, 46, H]
        z = h[:, None, :] + self.kan_emb(kan_select.long())[:, None, :] + self.act_emb.weight[None] + per_tile
        logits = self.head(z).squeeze(-1).float().masked_fill(~mask, NEG_INF)
        if not return_aux:
            return logits
        aux: dict[str, torch.Tensor] = {}
        if self.belief_count_head is not None and self.belief_tenpai_head is not None:
            bc = self.belief_count_head(tiles).view(tiles.shape[0], 3, N_COUNT, N_TILES).transpose(2, 3)
            aux["belief_count"] = bc.float()
            aux["belief_tenpai"] = self.belief_tenpai_head(h).float()
        if self.dealin_head is not None:
            aux["dealin_logits"] = self.dealin_head(z).squeeze(-1).float().masked_fill(~mask, NEG_INF)
        return logits, aux

    def log_probs(self, logits, calibrated: bool = True):
        t = self.temperature if calibrated else 1.0
        return F.log_softmax(logits / t, dim=-1)


def bc_loss(logits, b: dict, label_smoothing: float = 0.0):
    """人类动作的交叉熵（合法动作上的 softmax）。返回 (loss, 有效样本数)；只有一个合法动作的样本不计。"""
    mask, action = b["mask"], b["action"]
    lp = F.log_softmax(logits, dim=-1)
    nll = -lp.gather(1, action[:, None]).squeeze(1)
    n_legal = mask.sum(-1)
    if label_smoothing > 0:
        uniform = -(lp.masked_fill(~mask, 0.0)).sum(-1) / n_legal
        nll = (1 - label_smoothing) * nll + label_smoothing * uniform
    keep = (n_legal > 1).float()
    n = keep.sum().clamp(min=1.0)
    return (nll * keep).sum() / n, n


def check_batch(b: dict):
    """人类动作必须合法：数据管线或动作编号错位时尽早报错。"""
    legal = b["mask"].gather(1, b["action"][:, None]).squeeze(1)
    if not bool(legal.all()):
        bad = int((~legal).sum())
        raise RuntimeError(f"{bad} 个样本的人类动作不在合法掩码里：动作编号与 Mortal v4 动作空间不一致")


ORACLE_PER_OPP = 17  # 与 mjvalue_rs/src/game.rs 及 mjvalue/selfview.py 一致：每家 17 行


def policy_aux_loss(
    aux: dict[str, torch.Tensor],
    oracle: torch.Tensor | None,
    action: torch.Tensor | None = None,
    dealin_target: torch.Tensor | None = None,
    *,
    belief_weight: float = 1.0,
    dealin_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """计算 rl_v6 策略模型的辅助头损失（对手手牌张数/听牌 + 放铳风险）。

    oracle: [B, 51, 34]（3 家对手 × 17 行：0..4 为张数阈值，7 为 0 向听/听牌指示行）。
    dealin_target: 可选，[B]（对应已选 action 的 0/1 标签，<0 表示不适用并忽略）或 [B, 46]（逐动作标签，<0 忽略）。
    返回 (total_aux_loss, metrics_dict)。
    """
    ref_tensor = next(iter(aux.values()), oracle)
    device = ref_tensor.device if ref_tensor is not None else torch.device("cpu")
    total = torch.zeros((), device=device, dtype=torch.float32)
    metrics = {"belief_count_loss": 0.0, "belief_tenpai_loss": 0.0, "dealin_loss": 0.0}

    if oracle is not None and ("belief_count" in aux or "belief_tenpai" in aux):
        o = oracle.float().view(oracle.shape[0], 3, ORACLE_PER_OPP, N_TILES)
        if "belief_count" in aux:
            count_tgt = o[:, :, 0:4].sum(2).round().long().clamp(0, N_COUNT - 1)
            bc_loss = F.cross_entropy(aux["belief_count"].float().reshape(-1, N_COUNT), count_tgt.reshape(-1))
            total = total + belief_weight * bc_loss
            metrics["belief_count_loss"] = float(bc_loss.detach())
        if "belief_tenpai" in aux:
            tenpai_tgt = o[:, :, 7, 0]
            bt_loss = F.binary_cross_entropy_with_logits(aux["belief_tenpai"].float(), tenpai_tgt)
            total = total + belief_weight * bt_loss
            metrics["belief_tenpai_loss"] = float(bt_loss.detach())

    if "dealin_logits" in aux and dealin_target is not None:
        dl = aux["dealin_logits"].float()
        if dealin_target.dim() == 1:
            if action is None:
                raise ValueError("dealin_target 为 1D [B] 时必须提供 action")
            pred = dl.gather(1, action.long()[:, None]).squeeze(1)
            valid = (dealin_target >= 0).float()
            per = F.binary_cross_entropy_with_logits(pred, dealin_target.clamp(min=0).float(), reduction="none")
            di_loss = (per * valid).sum() / valid.sum().clamp(min=1.0)
        elif dealin_target.dim() == 2:
            valid = (dealin_target >= 0).float()
            per = F.binary_cross_entropy_with_logits(dl, dealin_target.clamp(min=0).float(), reduction="none")
            di_loss = (per * valid).sum() / valid.sum().clamp(min=1.0)
        else:
            raise ValueError(f"不支持的 dealin_target 形状：{tuple(dealin_target.shape)}")
        total = total + dealin_weight * di_loss
        metrics["dealin_loss"] = float(di_loss.detach())

    return total, metrics


def upgrade_policy_state_dict(
    src_ckpt: dict | str | Path,
    *,
    settlement_dim: int = 5,
    film_blocks: int = 8,
    belief_head: bool = True,
    dealin_head: bool = True,
) -> tuple[PolicyModel, PolicyConfig]:
    """将已有 PolicyModel checkpoint 升级为 rl_v6 结构（FiLM + belief/dealin 辅助头），校验原权重全部精确加载。"""
    ckpt = torch.load(src_ckpt, map_location="cpu", weights_only=False) if isinstance(src_ckpt, (str, Path)) else src_ckpt
    src_cfg = dict(ckpt["config"])
    src_state = ckpt["model"]
    new_cfg = PolicyConfig(**{
        **src_cfg,
        "settlement_dim": settlement_dim,
        "film_blocks": film_blocks,
        "belief_head": belief_head,
        "dealin_head": dealin_head,
    })
    new_model = PolicyModel(new_cfg)
    missing, unexpected = new_model.load_state_dict(src_state, strict=False)
    allowed_prefixes = []
    if settlement_dim > 0 and not src_cfg.get("settlement_dim", 0):
        allowed_prefixes.append("film.")
    if belief_head and not src_cfg.get("belief_head", False):
        allowed_prefixes.extend(("belief_count_head.", "belief_tenpai_head."))
    if dealin_head and not src_cfg.get("dealin_head", False):
        allowed_prefixes.append("dealin_head.")
    bad_missing = [k for k in missing if not any(k.startswith(p) for p in allowed_prefixes)]
    if unexpected or bad_missing:
        raise RuntimeError(f"升级 PolicyModel 失败：原权重缺失 {bad_missing}，多余 {unexpected}")
    return new_model, new_cfg


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
