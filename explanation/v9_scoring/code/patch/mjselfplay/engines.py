"""对局用的推理封装。接口是 libriichi Python agent 的约定（与软件里的 MortalEngine 相同）：

    属性 engine_type="mortal"、name、is_oracle、version、enable_quick_eval、enable_rule_based_agari_guard
    react_batch(obs, masks, invisible_obs) -> (actions, q_out[46], masks, is_greedy)

- PolicyEngine：我们的出牌模型。q_out 返回采样分布的对数概率（非法动作为 -inf），
  所以 libriichi 写进牌谱 meta 的 q_values 就是行为策略的对数概率。temperature=0 为贪心。
- MortalOpponent：Mortal 系权重（本地 Mortal、社区 582500、S42 等），Brain + DQN 来自软件里的 mortal_model.py。
  可选 Boltzmann 采样增加多样性。
- QRerankEngine：出牌模型 + 推演 Q（mjselfplay.qmodel）。出牌模型不确定的局面上，Q 认为某个候选比首选好超过 τ 就换成它；
  其余局面就是出牌模型自己的贪心。只用于评估"Q 能不能改进出牌模型"。
- GraphedForward：默认每个引擎使用固定批大小的 CUDA Graph，小批补齐，大批切块。
- CUDA 工作受进程内安全锁保护，避免录图、推理和释放相互干扰；跨卡并行由常驻推演进程隔离。
  固定贪心对手可在同一张卡的线程间共享引擎，锁保护其输入缓冲区；随机策略保留独立 RNG。
"""

from __future__ import annotations

import json
import gc
import os
import threading
import weakref
import traceback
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
_max_graph_batch = int(os.environ.get("MJ_GRAPH_MAX_BATCH", "1024"))
if _max_graph_batch not in BUCKETS:
    raise ValueError("MJ_GRAPH_MAX_BATCH must be one of " + str(BUCKETS))
BUCKETS = tuple(b for b in BUCKETS if b <= _max_graph_batch)
# CUDA Graph 一次只录一个（几个对局线程第一次遇到同一档批大小时会同时录制）；
# 释放显存缓存（League.engine）、场况模型在线重训的每一步（用到 dropout 的随机数）也要拿这把锁，录制中途都不能做
CUDA_GRAPH_LOCK = threading.RLock()
_DEVICE_LOCKS: dict[torch.device, threading.RLock] = {}
_DEVICE_THREAD_COUNT: dict[threading.RLock, tuple[int, int]] = {}  # lock -> (owner_tid, depth)
_CAPTURE_STREAMS: dict[torch.device, torch.cuda.Stream] = {}
_STREAM_LOCK = threading.Lock()
_GUARD_STATS = {"policy_rows": 0, "refined_rows": 0, "refined_batches": 0}


def _device_lock(device: torch.device) -> threading.RLock:
    with _STREAM_LOCK:
        lock = _DEVICE_LOCKS.get(device)
        if lock is None:
            lock = _DEVICE_LOCKS[device] = threading.RLock()
        return lock


def _acquire_lock(lock: threading.RLock):
    lock.acquire()
    tid = threading.get_ident()
    with _STREAM_LOCK:
        _, depth = _DEVICE_THREAD_COUNT.get(lock, (tid, 0))
        _DEVICE_THREAD_COUNT[lock] = (tid, depth + 1)


def _release_lock(lock: threading.RLock) -> int:
    tid = threading.get_ident()
    with _STREAM_LOCK:
        _, depth = _DEVICE_THREAD_COUNT.get(lock, (tid, 1))
        if depth <= 1:
            _DEVICE_THREAD_COUNT.pop(lock, None)
        else:
            _DEVICE_THREAD_COUNT[lock] = (tid, depth - 1)
    lock.release()
    return depth - 1


def _release_held_device_locks() -> list[tuple[threading.RLock, int]]:
    tid = threading.get_ident()
    with _STREAM_LOCK:
        held = [(lock, depth) for lock, (owner, depth) in list(_DEVICE_THREAD_COUNT.items()) if owner == tid and depth > 0]
    for lock, depth in held:
        for _ in range(depth):
            _release_lock(lock)
    return held


def _reacquire_device_locks(held: list[tuple[threading.RLock, int]]):
    for lock, depth in held:
        for _ in range(depth):
            _acquire_lock(lock)


def fp32_guard_stats():
    return dict(_GUARD_STATS)


@contextmanager
def full_precision_guard(enabled):
    if not enabled:
        yield
        return
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.backends.cudnn.flags(enabled=False, allow_tf32=False, benchmark=False, deterministic=True):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


@contextmanager
def cuda_work(device):
    """Keep all concurrent inference/loading/cleanup outside graph capture.

    Per-device locks allow cuda:0 and cuda:1 to run inference concurrently,
    while graph_capture_guard() enforces a strict global lock order
    (CUDA_GRAPH_LOCK -> sorted device locks) so capture safety is deadlock-free.
    Synchronize before releasing the reentrant gate, including nested callers.
    """
    serial = device.type == "cuda"
    per_dev = serial and os.environ.get("MJ_RESULT_DEVICE_LOCKS", "1") != "0"
    if per_dev:
        lock = _device_lock(device)
        _acquire_lock(lock)
        try:
            yield
        finally:
            try:
                torch.cuda.synchronize(device)
            finally:
                _release_lock(lock)
    else:
        with CUDA_GRAPH_LOCK if serial else nullcontext():
            try:
                yield
            finally:
                if serial:
                    torch.cuda.synchronize(device)


@contextmanager
def graph_capture_guard():
    """Collect old cycles before capture; defer automatic GC until it ends.
    Enforce strict lock ordering (CUDA_GRAPH_LOCK -> sorted _DEVICE_LOCKS) by
    temporarily unwinding any device locks held by the current thread first.
    """
    held = _release_held_device_locks()
    try:
        with CUDA_GRAPH_LOCK:
            with _STREAM_LOCK:
                dev_locks = [lock for _, lock in sorted(_DEVICE_LOCKS.items(), key=lambda kv: (kv[0].type, kv[0].index or 0))]
            for lock in dev_locks:
                _acquire_lock(lock)
            enabled = gc.isenabled()
            gc.disable()
            try:
                gc.collect()
                yield
            finally:
                if enabled:
                    gc.enable()
                for lock in reversed(dev_locks):
                    _release_lock(lock)
    finally:
        _reacquire_device_locks(held)


class WeakForward:
    """Avoid engine -> graphed -> bound method -> engine ownership cycles."""
    def __init__(self, fn):
        self.ref = weakref.WeakMethod(fn)

    def __call__(self, *args):
        fn = self.ref()
        if fn is None:
            raise RuntimeError("CUDA graph owner has been released")
        return fn(*args)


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
    """把 fn(obs, mask) → logits 录成 CUDA Graph。默认只保留一个批大小。

    对局时每一步只有几十个局面，网络本身很快，时间主要花在逐个提交几百个小 GPU 内核上
    （Mortal 192×40 每次前向约 25 ms，GPU 利用率个位数）。录成图之后一次提交整个前向。
    权重原地更新（optimizer.step、load_state_dict）后图仍然有效，因为图读的是参数所在的显存。
    观测先 np.stack 到锁页内存再异步拷到显存。超过最大档位的批按最大档位切块。
    """

    def __init__(self, fn, device: torch.device, amp: bool, *, buckets=None, full_precision=False):
        self.fn, self.device, self.amp = fn, device, amp
        self.buckets = tuple(BUCKETS if buckets is None else buckets)
        # Read the worker's effective limit after branch_process applies its own cap.
        # Zero explicitly opts into the legacy multi-bucket mode for comparisons.
        fixed_batch = int(os.environ.get("MJ_GRAPH_FIXED_BATCH", min(64, self.buckets[-1])))
        if buckets is None and fixed_batch:
            if fixed_batch not in self.buckets:
                raise ValueError("MJ_GRAPH_FIXED_BATCH must be an enabled CUDA Graph batch size")
            self.buckets = (fixed_batch,)
        self.full_precision = full_precision
        self.graphs: dict[int, tuple] = {}
        top = self.buckets[-1]
        transfer = os.environ.get("MJ_INFERENCE_TRANSFER_DTYPE", "fp32")
        if transfer not in ("fp32", "fp16", "bf16"):
            raise ValueError("MJ_INFERENCE_TRANSFER_DTYPE must be fp32, fp16 or bf16")
        self.transfer_dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[transfer] if amp else torch.float32
        self.host_obs = torch.empty((top, *OBS_SHAPE), dtype=self.transfer_dtype, pin_memory=True)
        self.host_float = torch.empty((top, *OBS_SHAPE), dtype=torch.float32) if self.transfer_dtype == torch.bfloat16 else None
        self.host_mask = torch.empty((top, ACTIONS), dtype=torch.bool, pin_memory=True)
        # The pinned buffers can be refilled once the DMA completes, while
        # the previous chunk's inference is still executing on this stream.
        self.input_copied = (torch.cuda.Event() if os.environ.get("MJ_OVERLAP_GRAPH_INPUT") == "1"
                             else None)
        self.input_pending = False
        self.gpu_sp = None
        if (not full_precision and self.transfer_dtype == torch.bfloat16
                and os.environ.get("MJ_GPU_SP_LIBRARY")
                and float(os.environ.get("MJ_POLICY_FP32_GUARD_MARGIN", "0")) == 0):
            from .gpu_sp import GpuSP, resolve_library
            if resolve_library() is not None:
                self.gpu_sp = GpuSP(device, top)

    def stage_inputs(self, obs, masks):
        k = len(obs)
        target = self.host_float if self.host_float is not None else self.host_obs
        if isinstance(obs, np.ndarray):
            target.numpy()[:k] = obs
        else:
            np.stack(obs, axis=0, out=target.numpy()[:k])
        if self.host_float is not None:
            self.host_obs[:k].copy_(self.host_float[:k])
        if isinstance(masks, np.ndarray):
            self.host_mask.numpy()[:k] = masks
        else:
            np.stack(masks, axis=0, out=self.host_mask.numpy()[:k])

    def _run(self, obs, mask):
        if self.gpu_sp is not None:
            self.gpu_sp(obs)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp, cache_enabled=False):
            return self.fn(obs, mask).float()

    def _graph(self, size: int):
        if size in self.graphs:
            return self.graphs[size]
        # 录制必须在本卡上、用本卡专用的录制流（capture_stream）。torch.cuda.graph 不给 stream 时用全进程共用的一个录制流
        # （建在第一次录制时的当前卡上），另一张卡上的对局线程借它录制时当前卡被切走：本卡的前向不进图，录制中还在本卡申请显存，
        # 录制失效（cudaErrorStreamCaptureInvalidated，rl_v5 两张卡对局时出现）。torch.cuda.graph 进入时的 synchronize、
        # empty_cache 也按当前卡做，所以整段放在 torch.cuda.device(self.device) 里
        with graph_capture_guard(), torch.cuda.device(self.device), full_precision_guard(self.full_precision):
            # Another caller of this shared engine can finish capture while
            # graph_capture_guard temporarily releases the device lock.
            if size in self.graphs:
                return self.graphs[size]
            obs = torch.zeros((size, *OBS_SHAPE), device=self.device, dtype=self.transfer_dtype)
            mask = torch.ones((size, ACTIONS), dtype=torch.bool, device=self.device)
            side = capture_stream(self.device)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side), torch.inference_mode():
                for _ in range(2):  # 预热：让 cuDNN 选好算法、分配器准备好
                    self._run(obs, mask)
            torch.cuda.current_stream(self.device).wait_stream(side)
            g = torch.cuda.CUDAGraph()
            # thread_local：在线重训和其他对局线程同时用 CUDA，默认的 global 模式会让录制失败
            # Batch-size graphs replay in arbitrary order. Do not share a
            # private pool whose allocation lifetimes span different captures.
            with torch.cuda.graph(g, stream=side, capture_error_mode="thread_local"), \
                    torch.inference_mode():
                out = self._run(obs, mask)
            self._verify(g, obs, mask, out)
            self.graphs[size] = (g, obs, mask, out)
        return self.graphs[size]

    @torch.inference_mode()
    def _verify(self, g, obs, mask, out):
        """录完核对一次：随机输入重放，结果要与直接前向一致。录空或录错的图只会重放出旧输出，
        对局照常进行但全是错的，这里直接报错。"""
        obs.uniform_()
        g.replay()
        ref = self._run(obs, mask)
        err, scale = (out - ref).abs().max().item(), ref.abs().max().item()
        tolerance = 1e-5 if self.full_precision else 0.02
        if not err <= tolerance * (1.0 + scale):
            raise RuntimeError(f"CUDA Graph 重放与直接前向不一致（{self.device}，批 {len(obs)}）：最大差 {err:.4g}，量级 {scale:.4g}")

    @torch.inference_mode()
    def __call__(self, obs: list, masks: list) -> tuple[torch.Tensor, torch.Tensor]:
        """→ (logits [n, 46] FP32, mask [n, 46])，都在 GPU 上，是新张量（不会被下一次调用覆盖）。"""
        n, top = len(obs), self.buckets[-1]
        logits, mask_out = [], []
        for s in range(0, n, top):
            k = min(top, n - s)
            size = next(b for b in self.buckets if b >= k)
            # Capture may yield the device lock. Do not stage caller-specific
            # input until it returns, or another thread can overwrite it.
            g, obs_d, mask_d, out = self._graph(size)
            if self.input_pending:
                self.input_copied.synchronize()
                self.input_pending = False
            self.stage_inputs(obs[s:s + k], masks[s:s + k])
            obs_d[:k].copy_(self.host_obs[:k], non_blocking=True)
            mask_d[:k].copy_(self.host_mask[:k], non_blocking=True)
            if self.input_copied is not None:
                self.input_copied.record(torch.cuda.current_stream(self.device))
                self.input_pending = True
            obs_d[k:].zero_()
            mask_d[k:].fill_(True)  # 填充行：全部合法，避免除零；结果丢弃
            g.replay()
            logits.append(out[:k].clone())
            mask_out.append(mask_d[:k].clone())
            # 下一块会覆盖锁页缓冲区，必须等这一块拷完
            if self.input_copied is None:
                torch.cuda.current_stream(self.device).synchronize()
        return torch.cat(logits), torch.cat(mask_out)


class _EngineBase:
    engine_type = "mortal"
    is_oracle = False
    version = 4
    enable_quick_eval = True  # 只有一个合法弃牌时 libriichi 直接打出，不调用模型
    enable_rule_based_agari_guard = False

    def __init__(self, name: str, device: torch.device, temperature: float, amp: bool, epsilon: float = 0.0):
        self.name = name
        self.device = device
        self.temperature = float(temperature)
        # epsilon > 0：几乎贪心。每个决策点以 1−ε 取最大，以 ε 按 softmax(logits / temperature) 抽一手。
        # 不直接用低温：我们的策略 logits 是对数概率，T=0.05 等于完全贪心；Mortal 的 Q 值差很小，T=0.05 反而相当随机，
        # 同一个温度在两类模型上随机程度差很多。ε 对两类模型含义相同：每 20 个决策点约有 1 个不取最大
        self.epsilon = float(epsilon)
        self.amp = amp and device.type == "cuda"
        self.fp32_guard_margin = float(os.environ.get("MJ_POLICY_FP32_GUARD_MARGIN", "0"))
        self.supports_fp32_guard = False
        self.precise_graphed = None
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(0)
        self.stream = side_stream(device) if device.type == "cuda" else None
        # CUDA Graph 只在 GPU 上用；环境变量 MJ_NO_CUDA_GRAPH=1 关掉（对拍、排查驱动问题）。
        # 图在第一次遇到某个批大小档位时才录制，所以子类可以在 super().__init__ 之后再放模型
        self.graphed = (GraphedForward(WeakForward(self._logits), device, self.amp)
                        if device.type == "cuda" and not os.environ.get("MJ_NO_CUDA_GRAPH") else None)
        self.gpu_sp = self.graphed is not None and self.graphed.gpu_sp is not None

    def close(self):
        # Also covers LRU eviction and local engine-list destruction on workers.
        with cuda_work(self.device):
            for name in ("graphed", "precise_graphed"):
                graph = getattr(self, name, None)
                if graph is not None:
                    graph.graphs.clear()
                    setattr(self, name, None)

    def __del__(self):
        try:
            self.close()
        except Exception:
            # Interpreter teardown or a failed CUDA context must not obscure
            # the original exception. Normal lifecycle paths are tested.
            pass

    def seed(self, value: int):
        self.generator.manual_seed(int(value))

    def _logits(self, obs: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def react_batch(self, obs, masks, invisible_obs):
        try:
            with cuda_work(self.device), torch.cuda.stream(self.stream) if self.stream is not None else nullcontext():
                return self._react(obs, masks)
        except Exception:
            print(f"Inference failed: engine={self.name} device={self.device} batch={len(obs)}", flush=True)
            traceback.print_exc()
            raise

    def react_actions(self, obs, masks, invisible_obs):
        if self.temperature > 0 or self.epsilon > 0:
            raise ValueError("branch actions require a greedy continuation")
        with cuda_work(self.device), torch.cuda.stream(self.stream) if self.stream is not None else nullcontext():
            return self._react(obs, masks, actions_only=True)

    @torch.inference_mode()
    def _react(self, obs, masks, actions_only=False):
        if self.graphed is not None:
            logits, mask_t = self.graphed(obs, masks)
        else:
            obs_arr = obs if isinstance(obs, np.ndarray) else np.stack(obs, axis=0)
            mask_arr = masks if isinstance(masks, np.ndarray) else np.stack(masks, axis=0)
            obs_t = torch.as_tensor(obs_arr, device=self.device)
            mask_t = torch.as_tensor(mask_arr, device=self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                logits = self._logits(obs_t, mask_t).float()
        if (self.supports_fp32_guard and self.amp and self.fp32_guard_margin > 0
                and self.temperature == 0 and self.epsilon == 0 and getattr(self, "branch_actions_only", False)):
            _GUARD_STATS["policy_rows"] += len(obs)
            top = logits.masked_fill(~mask_t, -torch.inf).topk(2, dim=-1).values
            indices = torch.nonzero(top[:, 0] - top[:, 1] <= self.fp32_guard_margin).flatten()
            selected = indices.cpu().tolist()
            if selected:
                selected_obs, selected_masks = [obs[i] for i in selected], [masks[i] for i in selected]
                if self.graphed is not None:
                    if self.precise_graphed is None:
                        self.precise_graphed = GraphedForward(WeakForward(self._logits), self.device, False,
                                                             buckets=(16,), full_precision=True)
                    refined, _ = self.precise_graphed(selected_obs, selected_masks)
                else:
                    with full_precision_guard(True), torch.autocast(self.device.type, enabled=False):
                        refined = self._logits(torch.as_tensor(np.stack(selected_obs), device=self.device),
                                               torch.as_tensor(np.stack(selected_masks), device=self.device)).float()
                logits.index_copy_(0, indices, refined)
                _GUARD_STATS["refined_rows"] += len(selected)
                _GUARD_STATS["refined_batches"] += 1
        if self.epsilon > 0:
            masked = logits.masked_fill(~mask_t, -torch.inf)
            best = masked.argmax(-1)
            q = torch.softmax(masked / max(self.temperature, 1e-6), -1)
            # 以 ε 从模型自己的分布 q 抽（不是从混合后的 p 抽，否则偏离最大的概率会被乘两次 ε）
            explore = torch.rand(len(best), device=q.device, generator=self.generator) < self.epsilon
            drawn = torch.multinomial(q, 1, generator=self.generator).squeeze(1)
            actions = torch.where(explore, drawn, best)
            greedy = actions == best
            p = q * self.epsilon
            p[torch.arange(len(best), device=p.device), best] += 1.0 - self.epsilon
            logp = p.log()  # 行为分布（ε 混合）的对数概率
        elif self.temperature > 0:
            logp = torch.log_softmax((logits / self.temperature).masked_fill(~mask_t, -torch.inf), -1)
            actions = torch.multinomial(logp.exp(), 1, generator=self.generator).squeeze(1)
            greedy = actions == logits.masked_fill(~mask_t, -torch.inf).argmax(-1)
        else:
            if actions_only:
                masked = logits.masked_fill(~mask_t, -torch.inf)
                actions = masked.argmax(-1)
                if not mask_t.gather(1, actions[:, None]).all():
                    bad = torch.nonzero(~mask_t.gather(1, actions[:, None]).squeeze(1)).flatten().cpu().tolist()
                    print(f"[DIAG] react_actions illegal! engine={self.name} n={len(actions)} bad={bad[:4]} "
                          f"mask_sum={mask_t[bad[:4]].sum(-1).tolist()} "
                          f"legal_logits={[logits[r][mask_t[r]].tolist() for r in bad[:2]]}", flush=True)
                    safe = torch.where(torch.isfinite(logits), logits, torch.full_like(logits, -1e9))
                    actions = safe.masked_fill(~mask_t, -torch.inf).argmax(-1)
                return actions.cpu().tolist()
            logp = torch.log_softmax(logits.masked_fill(~mask_t, -torch.inf), -1)
            actions = logp.argmax(-1)
            greedy = torch.ones_like(actions, dtype=torch.bool)
        # 一次拷回 CPU（原来四个 .tolist() 各同步一次 GPU）；返回的掩码就是传进来的掩码，不用从 GPU 拷回
        out = torch.cat([logp, actions[:, None].float(), greedy[:, None].float()], 1).cpu()
        masks_list = masks.tolist() if isinstance(masks, np.ndarray) else np.stack(masks, axis=0).tolist()
        return (out[:, ACTIONS].long().tolist(), out[:, :ACTIONS].tolist(), masks_list,
                out[:, ACTIONS + 1].bool().tolist())


class PolicyEngine(_EngineBase):
    """我们的出牌模型（mjpolicy.PolicyModel，B0）。B1 需要事件 token，libriichi 的 agent 接口不提供，暂不支持。"""

    def __init__(self, model, device: torch.device, *, name: str = "policy", temperature: float = 1.0, amp: bool = True,
                 epsilon: float = 0.0):
        super().__init__(name, device, temperature, amp, epsilon)
        if model.cfg.arch != "b0":
            raise ValueError("对局引擎目前只支持 B0 出牌模型（B1 需要在对局中维护事件 token）")
        self.model = model.to(device).eval()
        self.supports_fp32_guard = True

    def _logits(self, obs, masks):
        kan_select = obs[:, KAN_SELECT_ROW, 0] > 0.5
        return self.model(obs, masks, kan_select)


def load_policy(path: Path, device: torch.device):
    """mjpolicy 的 checkpoint（kind 为 policy_*）→ PolicyModel。"""
    import_deps()
    from mjpolicy.model import PolicyConfig, PolicyModel  # noqa: PLC0415

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not str(ckpt.get("kind", "")).startswith("policy"):
        raise ValueError(f"{path} 不是出牌模型 checkpoint（kind={ckpt.get('kind')}）")
    model = PolicyModel(PolicyConfig(**ckpt["config"]))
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
