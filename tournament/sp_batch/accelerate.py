"""SP staging on a private Table extension, for frozen greedy v4 engines."""

import ctypes as ct
import gzip
import os
import weakref
from collections import Counter
from math import prod
from pathlib import Path

import numpy as np
import torch

ABI = 3
HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parents[1]
ROOT = Path(os.getenv("MAQUE_ROOT", DEFAULT_ROOT)).resolve()
RL = Path(os.getenv("MAQUE_TRAIN_DIR", ROOT / "train")).resolve()
LIB = Path(os.getenv("LIBRIICHI_DIR", ROOT / "external" / "libriichi")).resolve()
NATIVE = HERE / ("fast.pyd" if os.name == "nt" else "fast.so")
CUDA_LIB = HERE / ("dp3.dll" if os.name == "nt" else "dp3.so")


class PackedSuitConv(torch.nn.Module):
    """Frozen B0. Use NHWC Tensor Core inputs for both branches of SuitConv."""

    def __init__(self, conv):
        super().__init__()
        # A 1x1 2D convolution over the seven honors is the original pointwise
        # 1D convolution with a singleton height. Keep the suit boundaries intact.
        for name, w in (("suits", conv.suited.weight), ("honors", conv.honor.weight.unsqueeze(2))):
            self.register_buffer(name, w.detach().to(dtype=torch.bfloat16, memory_format=torch.channels_last))

    def forward(self, x):
        b, c, _ = x.shape
        # Combine the BF16 cast and layout conversion in one copy per input.
        s = x[:, :, :27].view(b, c, 3, 9).to(dtype=torch.bfloat16, memory_format=torch.channels_last)
        h = x[:, :, 27:].unsqueeze(2).to(dtype=torch.bfloat16, memory_format=torch.channels_last)
        suited = torch.nn.functional.conv2d(s, self.suits, padding=(0, 1))
        honors = torch.nn.functional.conv2d(h, self.honors)
        return torch.cat((suited.view(b, c, 27), honors.squeeze(2)), dim=-1)


def pack_policy(engine):
    model = getattr(engine, "model", None)
    if not engine.amp or getattr(getattr(model, "cfg", None), "arch", "") != "b0":
        return
    if model.training or engine.graphed.graphs:
        raise ValueError("pack only a fresh frozen policy before CUDA graph capture")
    for block in model.blocks:
        for name in ("conv1", "conv2"):
            conv = getattr(block, name)
            if (
                conv.suited.kernel_size != (1, 3)
                or conv.honor.kernel_size != (1,)
                or conv.suited.bias is not None
                or conv.honor.bias is not None
            ):
                raise ValueError("unsupported B0 convolution")
            setattr(block, name, PackedSuitConv(conv).eval())
    torch.cuda.current_stream(engine.device).synchronize()


def load_extension(path=None):
    """Call before constructing any engine. Never replace a live extension."""
    import importlib.util
    import sys

    native = sys.modules.get("libriichi")
    if native is None:
        path = Path(path or NATIVE).resolve()
        spec = importlib.util.spec_from_file_location("libriichi", str(path))
        native = importlib.util.module_from_spec(spec)
        sys.modules["libriichi"] = native
        spec.loader.exec_module(native)
    if getattr(native, "sp_batch_abi", None) != ABI:
        raise RuntimeError("load the matching private libriichi in a fresh process first")
    return native


class BatchSP:
    """Bit-exact GPU SP feature expansion & DP solver for frozen v4 policies.

    Defaults favor bit-exactness and cross-GPU stability:
      - shared_stream=True  (override with SPB_SHARED_STREAM=0)
      - precast=False       (opt-in BF16 weight precasting via SPB_PRECAST=1)
      - policy_pack=False   (opt-in NHWC SuitConv packing via SPB_POLICY_PACK=1)
    """

    def __init__(
        self,
        device,
        verify=False,
        profile=False,
        *,
        shared_stream=None,
        precast=None,
        policy_pack=None,
    ):
        load_extension()
        self.device = device
        self.verify = verify
        self.profile = profile
        self.single_stream = (
            os.getenv("SPB_SHARED_STREAM", "1") == "1" if shared_stream is None else bool(shared_stream)
        )
        self.precast = os.getenv("SPB_PRECAST", "0") == "1" if precast is None else bool(precast)
        self.policy_pack = (
            os.getenv("SPB_POLICY_PACK", "0") == "1" if policy_pack is None else bool(policy_pack)
        )
        self.stats = Counter()
        lib = ct.CDLL(str(CUDA_LIB))
        self.low = lib.sp_dp
        self.high = lib.encode_sp
        self.expand = lib.expand_batch
        p = ct.c_void_p
        self.expand.argtypes = [p, p, ct.c_int, p]
        self.low.argtypes = [p, p, p, p, ct.c_int, p]
        self.high.argtypes = [p, ct.c_int, p, p, p, p]
        self.tabs = []
        base = LIB / "src" / "algo" / "data"
        if not (base / "shanten_suhai.bin.gz").is_file():
            raise FileNotFoundError(
                f"Shanten lookup tables not found under {base}. "
                "Run `python scripts/setup_engine.py` first or set LIBRIICHI_DIR."
            )
        for name in ("suhai", "jihai"):
            a = np.frombuffer(gzip.decompress((base / f"shanten_{name}.bin.gz").read_bytes()), np.uint8)
            self.tabs.append(torch.from_numpy(np.stack([a & 15, a >> 4], axis=1)).to(device))
        self.slots = [
            (
                {},
                torch.cuda.Event(),
                [torch.cuda.Event(enable_timing=True) for _ in range(5)] if profile else [],
            )
            for _ in range(2)
        ]
        self.idx = 0
        self.count = [0, 0, 0, 0]
        self.shared_stream = None
        self.transfer = None

    def buffer(self, k, shape, dtype, host=False):
        n = prod(shape)
        if k not in self.pool or self.pool[k].numel() < n:
            self.pool[k] = torch.empty(
                1 << max(0, n - 1).bit_length(),
                dtype=dtype,
                device="cpu" if host else self.device,
                pin_memory=host,
            )
        return self.pool[k][:n].view(shape)

    def upload(self, k, x, typ):
        host = self.buffer(k + "h", x.shape, typ, True)
        dst = self.buffer(k, x.shape, typ)
        np.copyto(host.numpy(), x)
        dst.copy_(host, non_blocking=True)
        return dst

    def upload_packet(self, key, packet, stream, pinned):
        if pinned is None:
            return self.upload(key, packet.view(np.int32), torch.int32)
        # Only the dispatcher enters here. Each slot is retired by its
        # completion event before its device buffer can be reused.
        if self.transfer is None:
            self.transfer = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(self.transfer):
            d = self.buffer(key, pinned.shape, torch.int32)
            d.copy_(pinned, non_blocking=True)
        stream.wait_stream(self.transfer)
        return d

    def attach(self, engine):
        if (
            engine.device != self.device
            or engine.temperature != 0
            or engine.epsilon != 0
            or engine.version != 4
            or getattr(engine, "fp32_guard_margin", 0) > 0
            or getattr(engine, "w_dim", 0) != 0
        ):
            raise ValueError("requires greedy v4 without fp32 guard")
        if (
            engine.graphed is None
            or getattr(engine.graphed, "transfer_dtype", torch.float32) != torch.float32
        ):
            raise ValueError("requires default FP32 transfer with CUDA Graphs")
        if getattr(engine, "gpu_sp", False):
            raise ValueError("unset MJ_GPU_SP_LIBRARY before starting the private arena")
        if self.single_stream:
            if self.shared_stream is None:
                self.shared_stream = engine.stream
            engine.stream = self.shared_stream
        if self.precast and engine.amp:
            if engine.graphed.graphs:
                raise ValueError("attach to fresh evaluation models before capturing graphs")
            for attr in ("model", "brain", "dqn"):
                module = getattr(engine, attr, None)
                if module is None:
                    continue
                if module.training:
                    raise ValueError("precast requires frozen eval weights")
                for layer in module.modules():
                    if type(layer) in (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d):
                        layer.to(dtype=torch.bfloat16)
            torch.cuda.current_stream(self.device).synchronize()
        if self.policy_pack:
            pack_policy(engine)
        target = weakref.proxy(engine)
        engine.verify_sp = self.verify
        engine.branch_actions_only = True
        engine.react_sp = lambda o, m, d, r: self.react(target, o, m, d, r)
        engine.launch_sp = lambda o, m, d, r: self.react(target, o, m, d, r, True)

    @torch.inference_mode()
    def react(
        self,
        e,
        obs,
        msk,
        packet,
        ref,
        async_result=False,
        *,
        root_policy=False,
        sizes=None,
        pinned=None,
        extra=(),
    ):
        with torch.cuda.device(self.device), torch.cuda.stream(e.stream):
            self.pool, event, marks = self.slots[self.idx]
            self.idx = 1 - self.idx
            n = len(obs)
            assert obs.shape == (n, 0, 34) and msk.shape == (n, 46)
            parts = [(n, packet, pinned)]
            if extra:
                # Offsets in the SP DAG are packet-relative. Expand each DAG
                # into its own slice, then replay the network on the joint batch.
                parts.extend((len(o), d, h) for (o, _, d, _), h in extra)
                n = sum(k for k, _, _ in parts)
                msk = np.concatenate([msk] + [args[1] for args, _ in extra])
                if ref is not None:
                    ref = np.concatenate([ref] + [args[3] for args, _ in extra])
            graph = e.graphed
            buckets = sizes or graph.buckets
            cap = buckets[-1]
            runs = []
            for j in range(0, n, cap):
                k = min(n - j, cap)
                size = next(b for b in buckets if b >= k)
                tensors = graph._graph(size)
                if len(tensors) == 5:
                    g, inp, m, w, out = tensors
                    if w is not None:
                        raise ValueError("conditional policies require w")
                    tensors = g, inp, m, out
                runs.append((j, k, tensors))
            stream = e.stream.cuda_stream
            # A single graph replay can consume the expansion in place on the
            # engine's own stream. Split batches need a separate dense buffer.
            direct = len(runs) == 1 and runs[0][2][1].is_contiguous()
            x = runs[0][2][1][:n] if direct else self.buffer("x", (n, 1012, 34), torch.float32)
            if marks:
                marks[0].record(e.stream)
            mask = self.upload("m", msk, torch.bool)
            devices = [self.upload_packet(f"packet{i}", d, e.stream, h) for i, (_, d, h) in enumerate(parts)]
            tmp = self.buffer("tmp", (max(int(d[8]) for _, d, _ in parts), 3, 17), torch.float32)
            rank = self.buffer("rank", (n, 34), torch.int32)
            if marks:
                marks[1].record(e.stream)
            targets = []
            offset = 0
            for (rows, _, _), d in zip(parts, devices):
                dst = x[offset].data_ptr()
                targets.append(dst)
                err = self.expand(d.data_ptr(), dst, rows, stream)
                if err:
                    raise RuntimeError(f"GPU observation expand error {err}")
                offset += rows
            if ref is not None:
                high = x[:, 1011, 0].cpu().numpy() == -1
            err = self.high(x.data_ptr(), n, rank.data_ptr(), *[t.data_ptr() for t in self.tabs], stream)
            if err:
                raise RuntimeError(f"high shanten error {err}")
            if marks:
                marks[2].record(e.stream)
            for (rows, p, _), d, dst in zip(parts, devices, targets):
                err = self.low(p.ctypes.data, d.data_ptr(), tmp.data_ptr(), dst, rows, stream)
                if err:
                    raise RuntimeError(f"SP DP error {err}")
            if marks:
                marks[3].record(e.stream)
            if ref is not None:
                y = x.cpu().numpy()
                low = np.concatenate([p[9 : 9 + k] for k, p, _ in parts]) > 0
                self.count[0] += n
                self.count[1] += int(low.sum())
                self.count[2] += int(high.sum())
                self.count[3] += sum(int(p[8]) for _, p, _ in parts)
                if not np.array_equal(y, ref):
                    ii = np.argwhere(y != ref)
                    a, b, c = ii[0]
                    print(
                        "MISMATCH",
                        self.count,
                        len(ii),
                        ii[:6],
                        y[a, b, c],
                        ref[a, b, c],
                        "low/high",
                        low[a],
                        high[a],
                        "max",
                        np.max(abs(y - ref)),
                        flush=True,
                    )
                    Path("logs").mkdir(exist_ok=True)
                    np.savez("logs/diagnostic.npz", obs=obs, packet=packet, ref=ref, y=y)
                    raise AssertionError("SP features differ")
            outputs = []
            for j, k, (g, inp, m, out) in runs:
                if not direct:
                    inp[:k].copy_(x[j : j + k])
                m[:k].copy_(mask[j : j + k])
                if k != len(m):
                    inp[k:].zero_()
                    m[k:].fill_(True)
                g.replay()
                logits = out[:k].masked_fill(~m[:k], -torch.inf)
                outputs.append(logits if root_policy else logits.argmax(-1))
            output = torch.cat(outputs) if len(outputs) > 1 else outputs[0]
            if root_policy:
                # Match greedy react_batch, including its log-softmax before
                # argmax. Never copy the dense 1012 x 34 features to the host.
                logp = output.log_softmax(-1)
                return logp.argmax(-1).cpu().numpy(), logp.cpu().numpy(), msk
            if marks:
                marks[4].record(e.stream)
            result = self.buffer("results", (n,), torch.int64, True)
            result.copy_(output, non_blocking=True)
            event.record(e.stream)

            def collect():
                event.synchronize()
                if marks:
                    self.stats.update(
                        dict(
                            rows=n,
                            calls=1,
                            dag_nodes=sum(int(p[8]) for _, p, _ in parts),
                            bytes=sum(p.nbytes for _, p, _ in parts) + msk.nbytes,
                        )
                    )
                    for i, name in enumerate(("upload_ms", "expand_high_ms", "dp_ms", "policy_ms")):
                        self.stats[name] += marks[i].elapsed_time(marks[i + 1])
                a = result.numpy()
                if not msk[np.arange(n), a].all():
                    raise RuntimeError("illegal action")
                return a.tolist()

            return collect if async_result else collect()
