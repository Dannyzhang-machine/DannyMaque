"""Fast GPU-batched, full-menu, all-3-opponents RiskAwareReader engine.

Directly operationalizes the Section 3 decision game:
    Score(s, a) = EV_off(s, a) - lambda(s) * sum_{j=1..3} p_j(a | obs) * L_hat_j(s)

- Evaluates ALL legal discards simultaneously (not a 2-tile toy).
- Sums predicted deal-in risk across ALL 3 opponents simultaneously (not just shimocha).
- Implements native libriichi `engine_type = "mortal"` v4 batched inference, working
  directly in arena.Table, KyokuSim, and mjselfplay PPO training.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from common import BASE, KAN_SELECT_ROW, ROOT, opp_open_count_from_obs, opp_riichi_from_obs, read
from predict import RiverPredictor, load_predictor
from tables import discard_values
from mjselfplay.engines import cuda_work


def estimate_opponent_losses(obs_batch: np.ndarray, base_loss: float = 5200.0) -> np.ndarray:
    """Estimate deal-in point loss L_hat[B, 3] for opponents (rel seats 1, 2, 3) from public v4 obs.

    Accounts for dealer (oya) 1.5x multiplier, riichi declaration, visible doras, and open melds.
    """
    bsz = obs_batch.shape[0]
    # jikaze is row 26, one-hot over tile ids 27..30 (E=0, S=1, W=2, N=3).
    self_wind = np.argmax(obs_batch[:, 26, 27:31], axis=-1)  # [B]
    riichi = opp_riichi_from_obs(obs_batch).astype(np.float64)        # [B, 3]
    melds = opp_open_count_from_obs(obs_batch).astype(np.float64)     # [B, 3]
    # doras_owned: rows 718 (self), 719..721 (opponents 1..3), rescaled by 12.
    doras = obs_batch[:, 719:722, 0].astype(np.float64) * 12.0        # [B, 3]

    losses = np.empty((bsz, 3), dtype=np.float64)
    for j in range(3):
        is_oya = ((self_wind + j + 1) % 4 == 0).astype(np.float64)
        oya_mult = 1.0 + 0.5 * is_oya
        hand_mult = 1.0 + 0.35 * riichi[:, j] + 0.25 * doras[:, j] + 0.10 * melds[:, j]
        losses[:, j] = base_loss * oya_mult * hand_mult
    return losses


def score_discards(
    obs: np.ndarray,
    mask: np.ndarray,
    ron_probs: np.ndarray,
    *,
    risk_scale: float = 1.0,
    rank_multipliers: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    base_loss: float = 5200.0,
    high_shanten_out_value: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (scores[37], expected_risk_loss[37], off_value[37]) for a single state.

    ron_probs: [3, 34] predicted deal-in probability for each opponent x base tile.
    """
    ev, win, outs = discard_values(obs)
    losses = estimate_opponent_losses(obs[None], base_loss=base_loss)[0]  # [3]
    # Current rank one-hot lives at rows 15..18.
    rank_idx = int(np.argmax(obs[15:19, 0]))
    lam = float(risk_scale) * float(rank_multipliers[rank_idx])

    # Expected deal-in loss per base tile summed over all 3 opponents.
    risk_base = lam * (ron_probs.astype(np.float64) * losses[:, None]).sum(axis=0)  # [34]
    risk37 = risk_base[BASE]

    if ev.max() > 0.0:
        off_val = ev.astype(np.float64)
    else:
        off_val = outs.astype(np.float64) * float(high_shanten_out_value)

    scores = np.full(37, -1e18, dtype=np.float64)
    legal = np.flatnonzero(mask[:37])
    for a in legal:
        # Tiny deterministic tie-break favoring higher win_prob, non-aka, lower tile id.
        scores[a] = off_val[a] - risk37[a] + 1e-3 * float(win[a]) + (1e-5 if a < 34 else 0.0) - 1e-7 * a
    return scores, risk37, off_val


def choose_action_from_probs(
    obs: np.ndarray,
    mask: np.ndarray,
    ron_probs: np.ndarray,
    *,
    risk_scale: float = 1.0,
    rank_multipliers: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    base_loss: float = 5200.0,
    high_shanten_out_value: float = 40.0,
    riichi_risk_cap: float = 0.20,
) -> tuple[int, np.ndarray]:
    """Full-menu action selection given predicted 3-opponent deal-in probabilities [3, 34]."""
    q_out = np.full(46, -1e9, dtype=np.float64)
    if mask[43]:
        q_out[43] = 1e6
        return 43, q_out

    scores, risk37, _ = score_discards(
        obs,
        mask,
        ron_probs,
        risk_scale=risk_scale,
        rank_multipliers=rank_multipliers,
        base_loss=base_loss,
        high_shanten_out_value=high_shanten_out_value,
    )

    if mask[37]:
        # Gate riichi declaration by the minimum joint deal-in probability among legal discards.
        legal = np.flatnonzero(mask[:37])
        if legal.size:
            joint_any = 1.0 - np.prod(1.0 - ron_probs, axis=0)
            min_risk = float(joint_any[BASE[legal]].min())
            if min_risk <= riichi_risk_cap:
                q_out[37] = 1e5
                return 37, q_out
        else:
            q_out[37] = 1e5
            return 37, q_out

    legal = np.flatnonzero(mask[:37])
    if legal.size:
        q_out[:37] = scores
        return int(legal[np.argmax(scores[legal])]), q_out

    if mask[45]:
        q_out[45] = 0.0
        return 45, q_out
    if mask[44]:
        q_out[44] = 0.0
        return 44, q_out
    first = int(np.flatnonzero(mask)[0])
    q_out[first] = 0.0
    return first, q_out


class RiskAwareReader:
    """Native libriichi mortal-interface engine powered by a frozen RiverPredictor."""

    engine_type = "mortal"
    version = 4
    is_oracle = False
    enable_quick_eval = False
    enable_rule_based_agari_guard = False

    def __init__(self, config_path: Path | str, device: str | torch.device, name: str = "reader"):
        self.path = Path(config_path)
        cfg = read(self.path)
        self.device = torch.device(device)
        self.name = name
        raw_model = str(cfg.get("model", "")).strip()
        if raw_model.lower() in ("", "none", "null", "sp"):
            self.model: RiverPredictor | None = None
        else:
            model_path = Path(raw_model)
            if not model_path.is_absolute():
                cand = (self.path.parent / model_path).resolve()
                model_path = cand if cand.is_file() else (ROOT / model_path).resolve()
            self.model, _ = load_predictor(model_path, self.device)
        self.call_engine = None
        raw_call = str(cfg.get("call_policy", "")).strip()
        if raw_call:
            from mjselfplay.evaluate import make_engine
            kind, c_str = raw_call.split(":", 1) if ":" in raw_call else ("policy", raw_call)
            cp = Path(c_str)
            if not cp.is_absolute():
                cand = (self.path.parent / cp).resolve()
                cp = cand if cand.is_file() else (ROOT / cp).resolve()
            self.call_engine = make_engine(f"{kind}:{cp}", self.device, f"{name}_call")
        self.risk_scale = float(cfg.get("risk_scale", 1.0))
        self.rank_multipliers = tuple(float(x) for x in cfg.get("rank_multipliers", [1.0, 1.0, 1.0, 1.0]))
        self.base_loss = float(cfg.get("base_loss", 5200.0))
        self.high_shanten_out_value = float(cfg.get("high_shanten_out_value", 40.0))
        self.riichi_risk_cap = float(cfg.get("riichi_risk_cap", 0.20))

    def seed(self, seed: int):
        """Match the rollout engine interface; this frozen greedy reader is deterministic."""
        ce = getattr(self, "call_engine", None)
        if ce is not None and hasattr(ce, "seed"):
            ce.seed(seed)

    @torch.inference_mode()
    def react_batch(self, obs_list, masks_list, invisible=None):
        obs_arr = np.asarray(obs_list, dtype=np.float32)
        masks_arr = np.asarray(masks_list, dtype=bool)
        bsz = len(obs_arr)
        mdl = getattr(self, "model", None)
        if mdl is None:
            probs = np.zeros((bsz, 3, 34), dtype=np.float32)
        else:
            # PPO opponents run alongside graph-backed learners on the same GPU.
            # Respect their capture/replay lock, including transfers on this stream.
            with cuda_work(self.device):
                obs_t = torch.as_tensor(obs_arr, device=self.device, dtype=torch.float32)
                probs = mdl.predict_probs(obs_t)["ron"].cpu().numpy()  # [B, 3, 34]

        call_acts = None
        call_qs = None
        ce = getattr(self, "call_engine", None)
        if ce is not None:
            # Delegate non-discard claim/kan decisions (chi/pon/daiminkan/ankan/kakan/kan_select)
            # identically across all reader arms so ONLY discard/riichi hand-reading varies.
            kan_sel = obs_arr[:, KAN_SELECT_ROW, 0] > 0.5
            claim_turn = (~masks_arr[:, :37].any(axis=1)) & masks_arr[:, 38:43].any(axis=1) & (~masks_arr[:, 43])
            own_kan_offer = masks_arr[:, 42] & (~masks_arr[:, 43])
            need_call = np.flatnonzero(kan_sel | claim_turn | own_kan_offer)
            if need_call.size:
                sub_obs = [obs_list[i] for i in need_call]
                sub_masks = [masks_list[i] for i in need_call]
                sub_inv = [invisible[i] for i in need_call] if invisible is not None else None
                c_a, c_q, _, _ = ce.react_batch(sub_obs, sub_masks, sub_inv)
                call_acts = {}
                call_qs = {}
                for idx_pos, orig_i in enumerate(need_call):
                    ca = int(c_a[idx_pos])
                    if kan_sel[orig_i] or claim_turn[orig_i] or ca == 42:
                        call_acts[int(orig_i)] = ca
                        call_qs[int(orig_i)] = list(c_q[idx_pos])

        actions, qs = [], []
        for i in range(bsz):
            if call_acts is not None and i in call_acts:
                actions.append(call_acts[i])
                qs.append(call_qs[i])
                continue
            act, q = choose_action_from_probs(
                obs_arr[i],
                masks_arr[i],
                probs[i],
                risk_scale=self.risk_scale,
                rank_multipliers=self.rank_multipliers,
                base_loss=self.base_loss,
                high_shanten_out_value=self.high_shanten_out_value,
                riichi_risk_cap=self.riichi_risk_cap,
            )
            actions.append(act)
            qs.append(q.tolist())
        return actions, qs, masks_arr.tolist(), [True] * len(actions)
