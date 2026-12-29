"""新场况模型 V_h v3：只看自己可见的信息。主干是 V_h v2 的局面分支加深，另加放铳、打点、每张牌之后的顺位三组输出。"""
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "value"), str(HERE.parent / "value")]
from mjvalue.model import ValueConfig, ValueModel  # noqa: E402

EDGES = (1500, 2600, 3900, 5800, 7700, 8000, 12000, 18000)  # 点数分 9 档，右端含在本档
NB = len(EDGES) + 1
RED = ((34, 4), (35, 13), (36, 22))


class Net(nn.Module):
    def __init__(self, blocks=40):
        super().__init__()
        self.blocks = blocks
        self.base = ValueModel(ValueConfig(arch="b0", blocks=blocks, glob_dim=10, grp_prior=True, belief_head=True))
        c, h = self.base.cfg.channels, self.base.cfg.hidden
        self.ron = nn.Sequential(nn.Conv1d(c, c, 1), nn.SiLU(), nn.Conv1d(c, 3 * (1 + NB), 1))
        self.q_rank = nn.Linear(h, 8)  # 前四个：没放铳时的名次；后四个：放铳时的名次。都以本局开始的 GRP 为起点
        self.register_buffer("points", torch.tensor([1200., 2100., 3500., 5200., 7200., 8000., 11700., 16500., 30000.]))
        nn.init.zeros_(self.q_rank.weight); nn.init.zeros_(self.q_rank.bias)

    def warm(self, path):
        """V_h v2 的 16 个残差块原样搬来，多出的块初始为恒等。"""
        old = torch.load(path, map_location="cpu", weights_only=False)["model"]
        new = self.base.state_dict()
        hit = {k: v for k, v in old.items() if k in new and v.shape == new[k].shape}
        lost = sorted({k.split(".")[0] for k in old if k not in hit})
        assert set(lost) <= {"events", "tile_to_ev", "global_to_ev", "fuse", "ev_to_tile", "ev_to_global"}, lost
        self.base.load_state_dict(hit, strict=False)
        for i in (0, 2):  # 放铳头从旧的听牌头起步
            s = self.base.belief_tile[i].state_dict()
            if i == 0:
                self.ron[0].load_state_dict(s)
            else:
                with torch.no_grad():
                    w, b = s["weight"].view(3, 6, -1, 1)[:, 5], s["bias"].view(3, 6)[:, 5]
                    self.ron[2].weight.view(3, 1 + NB, -1, 1)[:, 0] = w; self.ron[2].bias.view(3, 1 + NB)[:, 0] = b
        return self

    def forward(self, obs, glob, grp_start, actions=None, n_root=0):
        """actions [n_root, C]（-1 为空）只对最后 n_root 个局面算。"""
        tiles, h = self.base.encode(obs, glob=glob)
        return self.heads(tiles, h, grp_start, actions, n_root)

    def heads(self, tiles, h, grp_start, actions=None, n_root=0):
        # Only the final n_root rows have continuation labels. Apply the heads
        # after features are gathered so that their global row order is intact.
        m = self.base
        r = self.ron(tiles).float().view(-1, 3, 1 + NB, 34)
        bt = m.belief_tile(tiles).float().view(-1, 3, 6, 34)
        out = dict(v=F.log_softmax(m.v_head(h)[:, :24].float() + grp_start, -1), tenpai=m.belief_tenpai(h).float(),
                   ron=r[:, :, 0], pts=r[:, :, 1:].transpose(2, 3), wait=bt[:, :, 5], count=bt[:, :, :5].transpose(2, 3))
        if actions is not None:
            prior = (grp_start[-n_root:].exp() @ m.rank_onehot_self).clamp_min(1e-6).log()[:, None]
            q = self.q_rank(m._q_features(tiles[-n_root:], h[-n_root:], actions.clamp(min=0))).float()
            out["safe"], out["dealt"] = F.log_softmax(q[..., :4] + prior, -1), F.log_softmax(q[..., 4:] + prior, -1)
        return out


def tile_of(a):
    """动作 → 打出的牌种，不是打牌为 -1。"""
    t = torch.where(a < 34, a, torch.full_like(a, -1))
    for red, base in RED:
        t = torch.where(a == red, base, t)
    return t


def hand_tiles(mask):
    m = mask[:, :34].clone()
    for red, base in RED:
        m[:, base] |= mask[:, red]
    return m


def danger(ron_logits):
    return 1 - (1 - ron_logits.sigmoid()).prod(1)


def compose(out, actions):
    """每个动作之后的名次分布 = 放铳概率 × 放铳后的 + 其余 × 没放铳的。"""
    t = tile_of(actions); n = len(actions)
    p = danger(out["ron"][-n:]).gather(1, t.clamp(min=0)) * (t >= 0)
    return p[..., None] * out["dealt"].exp() + (1 - p[..., None]) * out["safe"].exp()


W = dict(v=1.0, tenpai=1.0, wait=1.0, count=0.25, ron_all=2.0, ron_hand=2.0, pts=0.5, q=1.0, diff=10.0)


def loss_fn(out, b, root=None):
    """b：全部局面的标签。root：最后 n 个局面的 cand [n, C]、rank [n, C, 4]（续打平均）。返回总损失与各项。"""
    from mjvalue.selfview import belief_targets
    L, t = {}, belief_targets(b["oracle"])
    L["v"] = -(b["end_target"] * out["v"]).sum(-1).mean()
    L["tenpai"] = F.binary_cross_entropy_with_logits(out["tenpai"], t["tenpai"])
    L["wait"] = F.binary_cross_entropy_with_logits(out["wait"], t["wait"])
    L["count"] = F.cross_entropy(out["count"].reshape(-1, 5), t["count"].reshape(-1))
    ron = b["ron"]; ok = (ron >= 0).float(); y = (ron > 0).float()
    bce = F.binary_cross_entropy_with_logits(out["ron"], y, reduction="none")
    hand = ok * hand_tiles(b["mask"])[:, None]
    L["ron_all"] = (bce * ok).sum() / ok.sum().clamp(min=1); L["ron_hand"] = (bce * hand).sum() / hand.sum().clamp(min=1)
    k = torch.bucketize(ron.clamp(min=0), torch.tensor(EDGES, device=ron.device))
    ce = F.cross_entropy(out["pts"].reshape(-1, NB), k.reshape(-1), reduction="none").view_as(y)
    L["pts"] = (ce * y).sum() / y.sum().clamp(min=1)
    if root is not None:
        cand, r = root; n = len(cand); real = cand >= 0; td = tile_of(cand)
        dealt = real & (td >= 0) & (b["ron"][-n:].amax(1).gather(1, td.clamp(min=0)) > 0); safe = real & ~dealt
        lq = -(r * torch.where(dealt[..., None], out["dealt"], out["safe"])).sum(-1)
        L["q"] = (lq * real).sum() / real.sum()
        s = safe.float()[..., None]; c = s.sum(1, keepdim=True).clamp(min=1); p = out["safe"].exp()
        d = (p - (p * s).sum(1, keepdim=True) / c) - (r - (r * s).sum(1, keepdim=True) / c)
        L["diff"] = (d.pow(2) * s).sum() / s.sum().clamp(min=1)
    return sum(W[k] * v for k, v in L.items()), {k: v.detach() for k, v in L.items()}
