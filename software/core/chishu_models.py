"""本项目自训模型的推理封装：出牌模型 π（rl_v1 等）、自身视角场况模型 V_h、GRP。

模型结构与预处理直接复用 training/ 下的包（mjpolicy、mjvalue、mjgrp 与 Rust 扩展 mjvalue_rs），
这里不复制网络定义：观测与掩码来自 libriichi 的 PlayerState（与 Mortal 相同的 v4 编码），
事件 token、局况向量与 GRP 先验按训练时的同一套函数生成。

- PolicyEngine：libriichi mjai.Bot 的引擎接口（与软件里的 MortalEngine 相同），q_out 返回 π 在
  温度 1 下的对数概率，所以 softmax(q_out) 就是策略本身的选择概率。
- CapturingEngine：包住任意引擎，记录每次 react_batch 的观测、掩码与输出，供展示、
  立直/鸣牌后的二段推理和场况模型使用。
- Analyzer：V_h + GRP。输出自己最终顺位分布、各动作之后的期望顺位、三家听牌概率、
  每种牌是三家听牌的概率（读牌头）。

GPU 上单个决策点用 CUDA Graph 重放（每个模型约 2 ms）；CPU 上直接执行（约 20–25 ms）。

推理精度（量化预留）：三个模型都经 place() 放到设备上，精度由 resolve_precision() 决定。
目前只实现 fp32。做 bf16 / fp8 时只需改这两个函数和 input_dtype()，并核对与 fp32 的首选动作
一致率与概率偏差；网络定义、观测编码、CUDA Graph 与调用接口都不用动。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

KAN_SELECT_ROW = 870  # v4 观测里“处于杠选牌阶段”整行为 1（与 training/selfplay/mjselfplay/engines.py 相同）
OBS_SHAPE = (1012, 34)
ACTIONS = 46

# 已实现的推理精度，与预留给量化阶段的精度（请求后者时回退 fp32 并给出提示）。
SUPPORTED_PRECISIONS = ("fp32",)
RESERVED_PRECISIONS = ("bf16", "fp16", "fp8")


def resolve_precision(requested: str | None) -> tuple[str, str | None]:
    """配置的精度 → (实际使用的精度, 回退说明或 None)。"""
    p = (requested or "").strip().lower() or "fp32"
    if p in SUPPORTED_PRECISIONS:
        return p, None
    if p in RESERVED_PRECISIONS:
        return "fp32", f"{p} 推理尚未实现（量化预留），按 fp32 运行"
    return "fp32", f"未知精度 {p!r}，按 fp32 运行"


def place(module, device, precision: str):
    """把网络放到推理设备并转换精度。量化（bf16 权重、fp8 线性层、torch.ao 等）只改这里。"""
    if precision != "fp32":
        raise NotImplementedError(f"{precision} 推理尚未实现")
    return module.to(device).eval()


def input_dtype(precision: str):
    """浮点输入（观测、局况、GRP 先验）的 dtype；输出头一律 .float() 后再算概率。"""
    import torch  # noqa: PLC0415

    return torch.float32


def training_root() -> Path:
    env = os.environ.get("ChiShu_TRAINING_DIR", "").strip()
    if env:
        return Path(env)
    bundled = Path(__file__).resolve().parent / "inference_lib"
    if (bundled / "value" / "mjvalue").is_dir():
        return bundled
    # software/mjai_bot/example → 仓库根目录 → training
    return Path(__file__).resolve().parents[3] / "training"


def import_policy():
    """仅把 policy 加入 sys.path（极简模式/仅部署出牌模型时，不导入 mjvalue / mjgrp 与 Rust 扩展）。"""
    root = training_root()
    policy_dir = root / "policy"
    if not (policy_dir / "mjpolicy").is_dir():
        raise FileNotFoundError(f"找不到出牌模型代码目录 {policy_dir}（可用环境变量 ChiShu_TRAINING_DIR 指定）")
    path = str(policy_dir)
    if path not in sys.path:
        sys.path.insert(0, path)
    return root


def import_training():
    """把 training/{value,policy,grp} 加入 sys.path（仅场况模型 V_h + GRP 需要）。"""
    root = training_root()
    if not (root / "value" / "mjvalue").is_dir():
        raise FileNotFoundError(f"找不到训练代码目录 {root}（可用环境变量 ChiShu_TRAINING_DIR 指定）")
    for sub in ("value", "policy", "grp"):
        path = str(root / sub)
        if path not in sys.path:
            sys.path.insert(0, path)
    import mjvalue  # noqa: PLC0415

    mjvalue.import_mjgrp()
    return root


def load_checkpoint_with_kind(path: str) -> tuple[str, dict | None]:
    """一次 torch.load 同时判定类型并返回 state dict，避免 55MB 权重被重复加载两遍。"""
    import torch  # noqa: PLC0415

    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and {"mortal", "current_dqn", "config"} <= set(state):
        return "mortal", state
    if isinstance(state, dict) and str(state.get("kind", "")).startswith("policy") and "model" in state:
        return "policy", state
    return "unknown", None


def checkpoint_kind(path: str) -> str:
    """'mortal' | 'policy' | 'unknown'，只读 checkpoint 的键，不建网络。"""
    kind, state = load_checkpoint_with_kind(path)
    del state
    return kind


class _Graphed:
    """单样本前向录成 CUDA Graph：输入拷进固定显存再重放。CPU 上直接调用。"""

    def __init__(self, fn, example: dict, device):
        import torch  # noqa: PLC0415

        self.fn, self.device = fn, device
        self.graph = None
        self.static = None
        self.out = None
        if device.type != "cuda" or os.environ.get("ChiShu_CUDA_GRAPH", "1").strip() == "0":
            return
        try:
            static = {k: v.clone() for k, v in example.items()}
            side = torch.cuda.Stream(device)
            side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side), torch.inference_mode():
                for _ in range(3):
                    fn(**static)
            torch.cuda.current_stream(device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph), torch.inference_mode():
                out = fn(**static)
            self.graph, self.static, self.out = graph, static, out
        except Exception as error:  # 录制失败时退回逐次执行
            print(f"CUDA graph capture failed, using eager: {error}", file=sys.stderr)
            self.graph = None

    def __call__(self, **inputs):
        import torch  # noqa: PLC0415

        with torch.inference_mode():
            if self.graph is None:
                return self.fn(**inputs)
            for k, v in inputs.items():
                self.static[k].copy_(v)
            self.graph.replay()
            return {k: v.clone() for k, v in self.out.items()} if isinstance(self.out, dict) else self.out.clone()


class PolicyEngine:
    """出牌模型 π（mjpolicy.PolicyModel，B0）的 libriichi 引擎。贪心选择；q_out 为温度 1 的对数概率。"""

    engine_type = "mortal"
    is_oracle = False
    version = 4

    def __init__(self, path: str, device, *, name: str = "policy", precision: str = "fp32", ckpt: dict | None = None):
        import gc  # noqa: PLC0415
        import torch  # noqa: PLC0415

        import_policy()
        from mjpolicy.model import PolicyConfig, PolicyModel  # noqa: PLC0415

        if ckpt is None:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if not str(ckpt.get("kind", "")).startswith("policy"):
            raise ValueError(f"{path} 不是出牌模型 checkpoint（kind={ckpt.get('kind')}）")
        cfg = PolicyConfig(**ckpt["config"])
        if cfg.arch != "b0":
            raise ValueError("软件目前只支持 B0 出牌模型（B1 需要在对局中维护事件 token）")
        model = PolicyModel(cfg)
        model.load_state_dict(ckpt["model"])
        iteration = ckpt.get("iteration")
        # Release CPU state_dict copy immediately to cut peak RAM usage.
        del ckpt
        gc.collect()
        self.model = place(model, device, precision)
        self.device = device
        self.precision = precision
        self.dtype = input_dtype(precision)
        self.name = name
        self.iteration = iteration
        self.parameters = sum(p.numel() for p in model.parameters())
        self.enable_quick_eval = True
        self.enable_rule_based_agari_guard = True
        self._forward = _Graphed(self._logits, {
            "obs": torch.zeros((1, *OBS_SHAPE), dtype=self.dtype, device=device),
            "mask": torch.ones((1, ACTIONS), dtype=torch.bool, device=device),
        }, device)

    def _logits(self, obs, mask):
        import torch  # noqa: PLC0415

        kan_select = obs[:, KAN_SELECT_ROW, 0] > 0.5
        logits = self.model(obs, mask, kan_select).float()
        return torch.log_softmax(logits.masked_fill(~mask, -torch.inf), -1)

    def warmup(self, _obs_shape=None):
        self.react_batch([np.zeros(OBS_SHAPE, dtype=np.float32)], [np.ones(ACTIONS, dtype=bool)], None)

    def react_batch(self, obs, masks, invisible_obs):
        import torch  # noqa: PLC0415

        out_logp, out_mask = [], []
        for o, m in zip(obs, masks):
            o_t = torch.as_tensor(np.asarray(o, dtype=np.float32), device=self.device).to(self.dtype)[None]
            m_t = torch.as_tensor(np.asarray(m, dtype=bool), device=self.device)[None]
            out_logp.append(self._forward(obs=o_t, mask=m_t)[0])
            out_mask.append(m_t[0])
        logp = torch.stack(out_logp)
        actions = logp.argmax(-1)
        return actions.tolist(), logp.tolist(), torch.stack(out_mask).tolist(), [True] * len(obs)


class CapturingEngine:
    """转发给内部引擎，并记下每次调用的 (观测, 掩码, 46 维输出)。libriichi 只读少数几个属性。"""

    def __init__(self, inner):
        self.inner = inner
        self.calls: list[tuple[np.ndarray, np.ndarray, list[float]]] = []
        # 每次 react_batch 的耗时（毫秒）；输出是 Python 列表，GPU 上也已同步完成。
        self.elapsed_ms: list[float] = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def react_batch(self, obs, masks, invisible_obs):
        import time  # noqa: PLC0415

        started = time.perf_counter()
        actions, q_out, masks_out, greedy = self.inner.react_batch(obs, masks, invisible_obs)
        self.elapsed_ms.append((time.perf_counter() - started) * 1000)
        for o, m, q in zip(obs, masks, q_out):
            self.calls.append((np.asarray(o, dtype=np.float32), np.asarray(m, dtype=bool), list(q)))
        return actions, q_out, masks_out, greedy


def legal_probabilities(q_out: list[float], mask: np.ndarray) -> dict[int, float]:
    """合法动作上的 softmax（温度 1）。π 的输出是对数概率，结果就是策略概率；Mortal 的输出是 Q 值，结果只是展示权重。"""
    legal = [i for i in range(min(len(q_out), ACTIONS)) if mask[i] and np.isfinite(q_out[i])]
    if not legal:
        return {}
    values = np.array([q_out[i] for i in legal], dtype=np.float64)
    weights = np.exp(values - values.max())
    weights /= weights.sum()
    return {i: float(w) for i, w in zip(legal, weights)}


class Analyzer:
    """自身视角场况模型 V_h（+ GRP 先验）。输入与训练时相同：v4 观测、本局事件 token、局况 10 维、本局开始时 GRP。"""

    def __init__(self, vh_path: str, grp_path: str, device, platform: int, precision: str = "fp32"):
        import gc  # noqa: PLC0415
        import torch  # noqa: PLC0415

        import_training()
        from mjgrp.model import GRPConfig, GRPModel  # noqa: PLC0415
        from mjvalue import load_ext  # noqa: PLC0415
        from mjvalue.data import _relative_perm_table  # noqa: PLC0415
        from mjvalue.model import ValueConfig, ValueModel  # noqa: PLC0415

        ckpt = torch.load(vh_path, map_location="cpu", weights_only=True)
        if ckpt.get("kind") != "selfview_vh":
            raise ValueError(f"{vh_path} 不是自身视角场况模型（kind={ckpt.get('kind')}）")
        cfg = ValueConfig(**ckpt["config"])
        if not (cfg.belief_head and cfg.grp_prior and cfg.glob_dim == 10):
            raise ValueError("场况模型需要 v2 结构（GRP 先验、局况 10 维、读牌头）")
        vh = ValueModel(cfg)
        vh.load_state_dict(ckpt["model"])
        del ckpt
        self.vh = place(vh, device, precision)
        g = torch.load(grp_path, map_location="cpu", weights_only=True)
        grp = GRPModel(GRPConfig(**g["config"]))
        grp.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in g["model"].items()})
        del g
        gc.collect()
        self.grp = place(grp, device, precision)
        self.precision = precision
        self.dtype = input_dtype(precision)
        self.ext = load_ext()
        self.rel_perm = torch.as_tensor(_relative_perm_table(), device=device)
        self.device = device
        self.platform = platform
        self.max_events = cfg.max_events
        self.name = Path(vh_path).stem
        self._forward = _Graphed(self._vh, {
            "obs": torch.zeros((1, *OBS_SHAPE), dtype=self.dtype, device=device),
            "tokens": torch.zeros((1, cfg.max_events, 8), dtype=torch.uint8, device=device),
            "n_tokens": torch.ones(1, dtype=torch.long, device=device),
            "glob": torch.zeros((1, 10), dtype=self.dtype, device=device),
            "grp_start": torch.zeros((1, 24), dtype=self.dtype, device=device),
            "q_action": torch.arange(ACTIONS, device=device)[None],
        }, device)

    def _vh(self, obs, tokens, n_tokens, glob, grp_start, q_action):
        import torch  # noqa: PLC0415

        m = self.vh
        tiles, h = m.encode(obs, tokens, n_tokens, glob=glob)
        v = m.calibrated(m.v_head(h)[:, :24].float() + grp_start, "v")
        q = m.q_from(tiles, h, q_action)
        q_lp = m.calibrated(q[..., :24].float() + grp_start[:, None, :], "q")
        n_count = 5
        wait = m.belief_tile(tiles).view(tiles.shape[0], 3, n_count + 1, 34)[:, :, n_count].float().sigmoid()
        return {"rank": m.self_rank_probs(v), "q_rank": torch.exp(q_lp) @ m.rank_onehot_self,
                "tenpai": m.belief_tenpai(h).float().sigmoid(), "wait": wait}

    def _situation(self, events: list[dict], seat: int):
        """本局开始时的 GRP 对数概率（相对座位排列）与局况向量，与 mjvalue.data.LabelTable.attach_td 相同。"""
        import torch  # noqa: PLC0415
        from mjgrp.extract import boundaries_from_events  # noqa: PLC0415

        b = boundaries_from_events(events).astype(np.int64)
        if not len(b):
            raise ValueError("还没有 start_kyoku")
        x = torch.as_tensor(b[-64:], device=self.device)[None]
        with torch.inference_mode():
            lp = self.grp.calibrated_log_probs(self.grp(x, torch.tensor([self.platform], device=self.device)))[0, -1]
        grp_start = lp.gather(0, self.rel_perm[seat])[None].to(self.dtype)
        round_idx, honba, kyotaku = b[-1, 0], b[-1, 1], b[-1, 2]
        scores = [b[-1, 3 + (seat + j) % 4] * 100 / 100000.0 for j in range(4)]
        oya_rel = (round_idx % 4 - seat) % 4
        glob = [round_idx / 8.0, honba / 10.0, kyotaku / 4.0, *scores, *[1.0 if oya_rel == k else 0.0 for k in (1, 2, 3)]]
        return grp_start, torch.tensor([glob], dtype=self.dtype, device=self.device)

    def analyze(self, events: list[dict], seat: int, obs: np.ndarray, mask: np.ndarray) -> dict:
        import torch  # noqa: PLC0415

        lines = [json.dumps({k: v for k, v in e.items() if k != "can_act"}, separators=(",", ":")) for e in events]
        # 一局超过 256 个事件时 Rust 端报错（训练时同样只取前 256 个），由调用方跳过这一次分析
        tok = self.ext.tokens_for_events(lines, seat)["tokens"]
        n = len(tok)
        tokens = torch.zeros((1, self.max_events, 8), dtype=torch.uint8, device=self.device)
        tokens[0, :n] = torch.as_tensor(np.asarray(tok, dtype=np.uint8), device=self.device)
        grp_start, glob = self._situation(events, seat)
        kan_select = bool(obs[KAN_SELECT_ROW, 0] > 0.5)
        out = self._forward(
            obs=torch.as_tensor(obs, device=self.device).to(self.dtype)[None],
            tokens=tokens,
            n_tokens=torch.tensor([n], device=self.device),
            glob=glob,
            grp_start=grp_start,
            q_action=(torch.arange(ACTIONS, device=self.device) + ACTIONS * int(kan_select))[None],
        )
        ranks = np.arange(1, 5)
        rank = out["rank"][0].cpu().numpy()
        q_rank = out["q_rank"][0].cpu().numpy()
        return {
            "rank_probs": [float(x) for x in rank],
            "expected_rank": float(rank @ ranks),
            "action_expected_rank": {i: float(q_rank[i] @ ranks) for i in range(ACTIONS) if mask[i]},
            "tenpai": [float(x) for x in out["tenpai"][0].cpu().numpy()],
            "wait": out["wait"][0].cpu().numpy(),  # [3 家（下家、对家、上家）, 34]
        }
