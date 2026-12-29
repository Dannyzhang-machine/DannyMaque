"""对局用的推理封装。接口是 libriichi Python agent 的约定（与软件里的 MortalEngine 相同）：

    属性 engine_type="mortal"、name、is_oracle、version、enable_quick_eval、enable_rule_based_agari_guard
    react_batch(obs, masks, invisible_obs) -> (actions, q_out[46], masks, is_greedy)

- PolicyEngine：我们的出牌模型。q_out 返回采样分布的对数概率（非法动作为 -inf），
  所以 libriichi 写进牌谱 meta 的 q_values 就是行为策略的对数概率。temperature=0 为贪心。
- MortalOpponent：Mortal 系权重（本地 Mortal、社区 582500、S42 等），Brain + DQN 来自软件里的 mortal_model.py。
  可选 Boltzmann 采样增加多样性。
- QRerankEngine：出牌模型 + 推演 Q（mjselfplay.qmodel）。出牌模型不确定的局面上，Q 认为某个候选比首选好超过 τ 就换成它；
  其余局面就是出牌模型自己的贪心。只用于评估"Q 能不能改进出牌模型"。
- GraphedForward：GPU 上两者的前向都录成 CUDA Graph（按批大小分档），对局时只重放。
- 每个引擎实例用自己的 CUDA stream：几个对局线程（rollout.run_slots）同时用一张卡时互不等待。
  同一个引擎实例不能被两个线程同时调用（锁页缓冲区与图的输入是共享的），每个线程用自己的实例。
"""

from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch

from . import import_deps, load_mortal_model_module

KAN_SELECT_ROW = 870  # v4 观测里“处于杠选牌阶段”整行为 1（libriichi obs_repr.rs，测试里用真实样本核对）


OBS_SHAPE = (1012, 34)
ACTIONS = 46
# CUDA Graph 的批大小档位：实际批量向上取到最近一档，多出来的行填充、结果丢弃
BUCKETS = (8, 16, 32, 64, 128, 256, 512, 1024)
# CUDA Graph 一次只录一个（几个对局线程第一次遇到同一档批大小时会同时录制）；
# 释放显存缓存（League.engine）、场况模型在线重训的每一步（用到 dropout 的随机数）也要拿这把锁，录制中途都不能做
CUDA_GRAPH_LOCK = threading.RLock()
_CAPTURE_STREAMS: dict[torch.device, torch.cuda.Stream] = {}
_STREAM_LOCK = threading.Lock()


@contextmanager
def cuda_work(device):
    """Opt-in conservative execution for diagnosing concurrent graph hangs.

    Keep GPU work complete before handing the shared lock to a capture or
    critic thread. This changes scheduling, not model outputs or the recipe.
    """
    serial = device.type == "cuda" and os.environ.get("MJ_SERIAL_CUDA") == "1"
    with CUDA_GRAPH_LOCK if serial else nullcontext():
        try:
            yield
        finally:
            if serial:
                torch.cuda.synchronize(device)


def capture_stream(device: torch.device) -> torch.cuda.Stream:
    """每张卡一个专用的录制流。录制由 CUDA_GRAPH_LOCK 串行，一张卡一个流就够。

    torch.cuda.Stream() 不是新建的流：每张卡、每个优先级各有 32 个流，轮流分出去。每次录制都新建一个流的话，
    几十次之后录制流就会和另一个线程正在重放的引擎流是同一个，那个线程重放时发现自己的流正在录制
    （"Cannot prepare for replay during capturing stage"，rl_v5 两台第 2 次迭代都出现），或者它的内核被录进别人的图。
    所以录制流固定一个，引擎等会和录制同时用卡的地方都用 side_stream()，从池里取时跳过它。

    不能改用高优先级的流来避开（a540039 那样）：录下的图带着流的优先级，每次重放都是高优先级，会抢占同卡上
    重训的内核；需要块间互相等待的内核（cub 扫描 / 排序、分块归约的 GEMM）被抢占后可能永远等不到，
    3090 上第 5 次迭代整卡卡死 4 小时（GPU 100%、功耗掉到 140 W）。
    """
    with _STREAM_LOCK:
        s = _CAPTURE_STREAMS.get(device)
        if s is None:
            s = _CAPTURE_STREAMS[device] = torch.cuda.Stream(device)
        return s


def side_stream(device: torch.device) -> torch.cuda.Stream:
    """从默认优先级的流池里取一个流，但不会是本卡的录制流（池是轮流分的，最多再取一次）。"""
    cap = capture_stream(device)
    with _STREAM_LOCK:
        while True:
            s = torch.cuda.Stream(device)
            if s.cuda_stream != cap.cuda_stream:
                return s


class GraphedForward:
    """把 fn(obs, mask) → logits 录成 CUDA Graph，按批大小档位各录一份，之后只重放。

    对局时每一步只有几十个局面，网络本身很快，时间主要花在逐个提交几百个小 GPU 内核上
    （Mortal 192×40 每次前向约 25 ms，GPU 利用率个位数）。录成图之后一次提交整个前向。
    权重原地更新（optimizer.step、load_state_dict）后图仍然有效，因为图读的是参数所在的显存。
    观测先 np.stack 到锁页内存再异步拷到显存。超过最大档位的批按最大档位切块。
    """

    def __init__(self, fn, device: torch.device, amp: bool, w_dim: int = 0):
        self.fn, self.device, self.amp = fn, device, amp
        self.w_dim = int(w_dim)
        self.graphs: dict[int, tuple] = {}
        self.pool = None
        # Tournament workers opt into a fixed graph, leaving training's buckets intact.
        fast_eval = os.environ.get("MJ_FAST_EVAL") == "1" or bool(os.environ.get("A_NATIVE"))
        fixed = int(os.environ.get("MJ_GRAPH_FIXED_BATCH", "64")) if fast_eval else 0
        if fixed and fixed not in BUCKETS:
            raise ValueError(f"Invalid MJ_GRAPH_FIXED_BATCH={fixed}")
        self.buckets = (fixed,) if fixed else BUCKETS
        overlap = fast_eval and os.environ.get("MJ_OVERLAP_GRAPH_INPUT", "1") == "1"
        self.input_copied = torch.cuda.Event() if overlap else None
        self.input_pending = False
        top = self.buckets[-1]
        self.host_obs = torch.empty((top, *OBS_SHAPE), dtype=torch.float32, pin_memory=True)
        self.host_mask = torch.empty((top, ACTIONS), dtype=torch.bool, pin_memory=True)
        self.host_w = (torch.empty((top, self.w_dim), dtype=torch.float32, pin_memory=True)
                       if self.w_dim > 0 else None)

    def _run(self, obs, mask, w=None):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp, cache_enabled=False):
            if self.w_dim > 0:
                return self.fn(obs, mask, w).float()
            return self.fn(obs, mask).float()

    def _graph(self, size: int):
        if size in self.graphs:
            return self.graphs[size]
        # 录制必须在本卡上、用本卡专用的录制流（capture_stream）。torch.cuda.graph 不给 stream 时用全进程共用的一个录制流
        # （建在第一次录制时的当前卡上），另一张卡上的对局线程借它录制时当前卡被切走：本卡的前向不进图，录制中还在本卡申请显存，
        # 录制失效（cudaErrorStreamCaptureInvalidated，rl_v5 两张卡对局时出现）。torch.cuda.graph 进入时的 synchronize、
        # empty_cache 也按当前卡做，所以整段放在 torch.cuda.device(self.device) 里
        with CUDA_GRAPH_LOCK, torch.cuda.device(self.device):
            obs = torch.zeros((size, *OBS_SHAPE), device=self.device)
            mask = torch.ones((size, ACTIONS), dtype=torch.bool, device=self.device)
            w_d = torch.zeros((size, self.w_dim), dtype=torch.float32, device=self.device) if self.w_dim > 0 else None
            side = capture_stream(self.device)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side), torch.inference_mode():
                for _ in range(2):  # 预热：让 cuDNN 选好算法、分配器准备好
                    self._run(obs, mask, w_d)
            torch.cuda.current_stream(self.device).wait_stream(side)
            g = torch.cuda.CUDAGraph()
            # thread_local：在线重训和其他对局线程同时用 CUDA，默认的 global 模式会让录制失败
            with torch.cuda.graph(g, pool=self.pool, stream=side, capture_error_mode="thread_local"), \
                    torch.inference_mode():
                out = self._run(obs, mask, w_d)
            self.pool = g.pool()
            self._verify(g, obs, mask, w_d, out)
            self.graphs[size] = (g, obs, mask, w_d, out)
        return self.graphs[size]

    @torch.inference_mode()
    def _verify(self, g, obs, mask, w_d, out):
        """录完核对一次：随机输入重放，结果要与直接前向一致。录空或录错的图只会重放出旧输出，
        对局照常进行但全是错的，这里直接报错。"""
        obs.uniform_()
        if w_d is not None:
            w_d.normal_()
        g.replay()
        ref = self._run(obs, mask, w_d)
        err, scale = (out - ref).abs().max().item(), ref.abs().max().item()
        if not err <= 0.02 * (1.0 + scale):
            raise RuntimeError(f"CUDA Graph 重放与直接前向不一致（{self.device}，批 {len(obs)}）：最大差 {err:.4g}，量级 {scale:.4g}")

    @torch.inference_mode()
    def __call__(self, obs: list, masks: list, w: np.ndarray | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """→ (logits [n, 46] FP32, mask [n, 46])，都在 GPU 上，是新张量（不会被下一次调用覆盖）。"""
        n, top = len(obs), self.buckets[-1]
        logits, mask_out = [], []
        w_arr = None
        if self.w_dim > 0:
            if w is None:
                w_arr = np.zeros((1, self.w_dim), dtype=np.float32)
            else:
                w_arr = np.asarray(w, dtype=np.float32)
                if w_arr.ndim == 1:
                    w_arr = w_arr[None, :]
        for s in range(0, n, top):
            k = min(top, n - s)
            size = next(b for b in self.buckets if b >= k)
            g, obs_d, mask_d, w_d, out = self._graph(size)
            # Only wait until the previous DMA has released the pinned buffers.
            if self.input_pending:
                self.input_copied.synchronize()
                self.input_pending = False
            if isinstance(obs, np.ndarray):
                self.host_obs.numpy()[:k] = obs[s:s + k]
            else:
                np.stack(obs[s:s + k], axis=0, out=self.host_obs.numpy()[:k])
            if isinstance(masks, np.ndarray):
                self.host_mask.numpy()[:k] = masks[s:s + k]
            else:
                np.stack(masks[s:s + k], axis=0, out=self.host_mask.numpy()[:k])
            obs_d[:k].copy_(self.host_obs[:k], non_blocking=True)
            mask_d[:k].copy_(self.host_mask[:k], non_blocking=True)
            mask_d[k:].fill_(True)  # 填充行：全部合法，避免除零；结果丢弃
            if w_d is not None:
                if w_arr.shape[0] == 1:
                    self.host_w.numpy()[:k] = w_arr[0]
                else:
                    self.host_w.numpy()[:k] = w_arr[s:s + k]
                w_d[:k].copy_(self.host_w[:k], non_blocking=True)
                if k < size:
                    w_d[k:].zero_()
            if self.input_copied is not None:
                self.input_copied.record(torch.cuda.current_stream(self.device))
                self.input_pending = True
            g.replay()
            logits.append(out[:k].clone())
            mask_out.append(mask_d[:k].clone())
            # 下一块会覆盖锁页缓冲区，必须等这一块拷完
            if self.input_copied is None:
                torch.cuda.current_stream(self.device).synchronize()
        return torch.cat(logits), torch.cat(mask_out)


class _EngineBase:
    engine_type = "mortal"
    gpu_sp = False
    is_oracle = False
    version = 4
    enable_quick_eval = True  # 只有一个合法弃牌时 libriichi 直接打出，不调用模型
    enable_rule_based_agari_guard = False

    def __init__(self, name: str, device: torch.device, temperature: float, amp: bool, epsilon: float = 0.0,
                 w_dim: int = 0):
        self.name = name
        self.device = device
        self.temperature = float(temperature)
        # epsilon > 0：几乎贪心。每个决策点以 1−ε 取最大，以 ε 按 softmax(logits / temperature) 抽一手。
        # 不直接用低温：我们的策略 logits 是对数概率，T=0.05 等于完全贪心；Mortal 的 Q 值差很小，T=0.05 反而相当随机，
        # 同一个温度在两类模型上随机程度差很多。ε 对两类模型含义相同：每 20 个决策点约有 1 个不取最大
        self.epsilon = float(epsilon)
        self.w_dim = int(w_dim)
        self.amp = amp and device.type == "cuda"
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(0)
        self.stream = side_stream(device) if device.type == "cuda" else None
        # CUDA Graph 只在 GPU 上用；环境变量 MJ_NO_CUDA_GRAPH=1 关掉（对拍、排查驱动问题）。
        # 图在第一次遇到某个批大小档位时才录制，所以子类可以在 super().__init__ 之后再放模型
        self.graphed = (GraphedForward(self._logits, device, self.amp, w_dim=self.w_dim)
                        if device.type == "cuda" and not os.environ.get("MJ_NO_CUDA_GRAPH") else None)

    def seed(self, value: int):
        self.generator.manual_seed(int(value))

    def _logits(self, obs: torch.Tensor, masks: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError

    def react_batch(self, obs, masks, invisible_obs):
        with cuda_work(self.device), torch.cuda.stream(self.stream) if self.stream is not None else nullcontext():
            return self._react(obs, masks)

    def react_actions(self, obs, masks, invisible_obs):
        """Greedy evaluation without log metadata. Rust opts in via branch_actions_only."""
        if self.temperature != 0 or self.epsilon != 0:
            raise ValueError("Action-only evaluation requires a greedy engine")
        with cuda_work(self.device), torch.cuda.stream(self.stream) if self.stream is not None else nullcontext():
            return self._react(obs, masks, actions_only=True)

    @torch.inference_mode()
    def _react(self, obs, masks, w_override: np.ndarray | None = None, generator=None, *, actions_only=False):
        gen = self.generator if generator is None else generator
        w_use = w_override if w_override is not None else getattr(self, "_w_np", None)
        if self.graphed is not None:
            logits, mask_t = (self.graphed(obs, masks, w=w_use) if self.w_dim > 0 else self.graphed(obs, masks))
        else:
            obs_t = torch.as_tensor(np.stack(obs, axis=0), device=self.device)
            mask_t = torch.as_tensor(np.stack(masks, axis=0), device=self.device)
            w_t = None
            if self.w_dim > 0:
                if w_use is None:
                    w_t = torch.zeros((len(obs), self.w_dim), dtype=torch.float32, device=self.device)
                else:
                    wt = torch.as_tensor(w_use, dtype=torch.float32, device=self.device)
                    w_t = wt[None, :].expand(len(obs), -1) if wt.ndim == 1 else wt
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                logits = (self._logits(obs_t, mask_t, w_t) if self.w_dim > 0 else self._logits(obs_t, mask_t)).float()
        if self.epsilon > 0:
            masked = logits.masked_fill(~mask_t, -torch.inf)
            best = masked.argmax(-1)
            q = torch.softmax(masked / max(self.temperature, 1e-6), -1)
            # 以 ε 从模型自己的分布 q 抽（不是从混合后的 p 抽，否则偏离最大的概率会被乘两次 ε）
            explore = torch.rand(len(best), device=q.device, generator=gen) < self.epsilon
            drawn = torch.multinomial(q, 1, generator=gen).squeeze(1)
            actions = torch.where(explore, drawn, best)
            greedy = actions == best
            p = q * self.epsilon
            p[torch.arange(len(best), device=p.device), best] += 1.0 - self.epsilon
            logp = p.log()  # 行为分布（ε 混合）的对数概率
        elif self.temperature > 0:
            logp = torch.log_softmax((logits / self.temperature).masked_fill(~mask_t, -torch.inf), -1)
            actions = torch.multinomial(logp.exp(), 1, generator=gen).squeeze(1)
            greedy = actions == logits.masked_fill(~mask_t, -torch.inf).argmax(-1)
        else:
            logp = torch.log_softmax(logits.masked_fill(~mask_t, -torch.inf), -1)
            actions = logp.argmax(-1)
            if actions_only:
                return actions.cpu().tolist()
            greedy = torch.ones_like(actions, dtype=torch.bool)
        # 一次拷回 CPU（原来四个 .tolist() 各同步一次 GPU）；返回的掩码就是传进来的掩码，不用从 GPU 拷回
        out = torch.cat([logp, actions[:, None].float(), greedy[:, None].float()], 1).cpu()
        return (out[:, ACTIONS].long().tolist(), out[:, :ACTIONS].tolist(), np.stack(masks, axis=0).tolist(),
                out[:, ACTIONS + 1].bool().tolist())


class BoundPolicyEngine:
    """Zero-VRAM settlement view over a shared PolicyEngine (reuses model, stream, and CUDA Graphs)."""

    engine_type = "mortal"
    is_oracle = False
    version = 4
    enable_quick_eval = True
    enable_rule_based_agari_guard = False

    def __init__(self, parent: "PolicyEngine", w, *, name: str | None = None):
        self.parent = parent
        self.name = name or parent.name
        self.device = parent.device
        self.w = None if w is None else np.asarray(w, dtype=np.float32).reshape(-1).copy()
        self.generator = torch.Generator(device=parent.device)
        self.generator.manual_seed(0)

    def seed(self, value: int):
        self.generator.manual_seed(int(value))

    def set_settlement(self, w):
        self.w = None if w is None else np.asarray(w, dtype=np.float32).reshape(-1).copy()

    def react_batch(self, obs, masks, invisible_obs):
        p = self.parent
        with cuda_work(p.device), torch.cuda.stream(p.stream) if p.stream is not None else nullcontext():
            return p._react(obs, masks, w_override=self.w, generator=self.generator)


class PolicyEngine(_EngineBase):
    """我们的出牌模型（mjpolicy.PolicyModel，B0）。支持可选 5 维结算向量 w（rl_v6），固定缓冲保持 CUDA Graph 有效。"""

    def __init__(self, model, device: torch.device, *, name: str = "policy", temperature: float = 1.0, amp: bool = True,
                 epsilon: float = 0.0, w=None):
        if model.cfg.arch != "b0":
            raise ValueError("对局引擎目前只支持 B0 出牌模型（B1 需要在对局中维护事件 token）")
        sdim = int(getattr(model.cfg, "settlement_dim", 0))
        super().__init__(name, device, temperature, amp, epsilon, w_dim=sdim)
        self.model = model.to(device).eval()
        self.w_buf = torch.zeros((1, sdim), dtype=torch.float32, device=device) if sdim > 0 else None
        self._w_np = np.zeros((sdim,), dtype=np.float32) if sdim > 0 else None
        if w is not None:
            self.set_settlement(w)

    def set_settlement(self, w):
        """原地更新本引擎的结算向量 w（不重录 CUDA Graph）。legacy 模型（settlement_dim == 0）静默忽略。"""
        if self.w_buf is None:
            return
        if w is None:
            self._w_np.fill(0.0)
            self.w_buf.zero_()
            return
        arr = np.asarray(w, dtype=np.float32).reshape(-1)
        if arr.shape[0] != self.w_dim:
            raise ValueError(f"Settlement vector dim mismatch: got {arr.shape[0]}, expected {self.w_dim}")
        self._w_np[...] = arr
        wt = torch.from_numpy(arr).to(device=self.device, dtype=torch.float32)[None, :]
        with torch.cuda.stream(self.stream) if self.stream is not None else nullcontext():
            self.w_buf.copy_(wt)

    def with_settlement(self, w, *, name: str | None = None) -> BoundPolicyEngine:
        """返回共享权重与 CUDA Graph 的轻量视角引擎，适用于 4 席异构 w 同桌对局与分叉推演。"""
        return BoundPolicyEngine(self, w, name=name)

    def _logits(self, obs, masks, w: torch.Tensor | None = None):
        kan_select = obs[:, KAN_SELECT_ROW, 0] > 0.5
        if self.w_dim > 0:
            w_in = self.w_buf.expand(obs.shape[0], -1) if w is None else w
            return self.model(obs, masks, kan_select, w=w_in)
        return self.model(obs, masks, kan_select)


def load_policy(path: Path, device: torch.device):
    """mjpolicy 的 checkpoint（kind 为 policy_*）→ PolicyModel（兼容 legacy 与 rl_v6）。"""
    import dataclasses  # noqa: PLC0415

    import_deps()
    from mjpolicy.model import PolicyConfig, PolicyModel  # noqa: PLC0415

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not str(ckpt.get("kind", "")).startswith("policy"):
        raise ValueError(f"{path} 不是出牌模型 checkpoint（kind={ckpt.get('kind')}）")
    raw_cfg = dict(ckpt["config"])
    valid = {f.name for f in dataclasses.fields(PolicyConfig)}
    unknown = set(raw_cfg) - valid
    if unknown:
        raise ValueError(f"{path} 包含当前 PolicyConfig 不认识的字段：{sorted(unknown)}")
    model = PolicyModel(PolicyConfig(**raw_cfg))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


class QRerankEngine(_EngineBase):
    """出牌模型的前 max_cands 个动作里概率 ≥ p_min 的是候选（次选 ≥ p_min 才算不确定）；不确定且 Q(最好候选) − Q(首选) > τ 时
    打出最好的候选，否则打首选。整个判断都是张量运算（没有按数据分支），可以录进 CUDA Graph。贪心，不采样。"""

    def __init__(self, model, qmodel, device: torch.device, *, name: str = "qrerank", tau: float = 0.0,
                 p_min: float = 0.05, max_cands: int = 3, amp: bool = True):
        super().__init__(name, device, 0.0, amp)
        if model.cfg.arch != "b0":
            raise ValueError("对局引擎目前只支持 B0 出牌模型")
        self.model, self.qmodel = model.to(device).eval(), qmodel.to(device).eval()
        self.tau, self.p_min, self.max_cands = float(tau), float(p_min), int(max_cands)

    def _logits(self, obs, masks):
        kan_select = obs[:, KAN_SELECT_ROW, 0] > 0.5
        lg = self.model(obs, masks, kan_select).float()
        q = self.qmodel.q(obs, masks, kan_select).float()
        tp, ta = torch.softmax(lg, -1).topk(self.max_cands, dim=-1)
        ok = tp >= self.p_min
        ok[:, 0] = True
        qc = q.gather(1, ta).masked_fill(~ok, -1e9)
        best = qc.argmax(-1, keepdim=True)
        margin = qc.gather(1, best).squeeze(1) - qc[:, 0]
        use = ok[:, 1] & (margin > self.tau)
        pick = torch.where(use, ta.gather(1, best).squeeze(1), ta[:, 0])
        return lg + torch.zeros_like(lg).scatter_(1, pick[:, None], 1e6)


class MortalOpponent(_EngineBase):
    """Mortal 系权重。geometry 优先读 checkpoint 里的 config，没有时（S42）读同目录的 model-identity.json。"""

    def __init__(self, path: Path, device: torch.device, *, name: str = "mortal", temperature: float = 0.0,
                 amp: bool = True, epsilon: float = 0.0):
        super().__init__(name, device, temperature, amp, epsilon)
        mm = load_mortal_model_module()
        state = torch.load(path, map_location="cpu", weights_only=True)
        cfg = state.get("config")
        if cfg is not None:
            version, blocks, channels = cfg["control"]["version"], cfg["resnet"]["num_blocks"], cfg["resnet"]["conv_channels"]
        else:
            ident = json.loads((Path(path).parent / "model-identity.json").read_text(encoding="utf-8"))
            version, blocks, channels = ident["observation_version"], ident["resnet"]["num_blocks"], ident["resnet"]["conv_channels"]
        if version != 4:
            raise ValueError(f"{path}：只支持 v4 观测（是 v{version}）")
        self.brain = mm.Brain(version=4, num_blocks=blocks, conv_channels=channels).to(device).eval()
        self.dqn = mm.DQN(version=4).to(device).eval()
        self.brain.load_state_dict(state["mortal"])
        self.dqn.load_state_dict(state["current_dqn"])
        self.geometry = (blocks, channels)

    def _logits(self, obs, masks):
        return self.dqn(self.brain(obs), masks)  # Q 值；temperature>0 时按 softmax(Q/T) 采样
