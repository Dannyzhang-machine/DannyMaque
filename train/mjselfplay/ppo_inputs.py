"""PPO-only fields and optional per-device resident observations."""
from __future__ import annotations

import time
import torch

from .engines import cuda_work
from .labels import _take
from .ppo import ppo_loss

PPO_FIELDS = (
    "obs", "mask", "kan_select", "action", "logp_old", "logits_ref", "pg_w", "pg_keep",
    "roll_mask", "roll_cand", "roll_logp_old", "roll_adv", "roll_w", "roll_weight", "adv",
)


class PPOInputs:
    def __init__(self, batch, devices, *, enabled=False, dtype=None, reserve_gib=3.0):
        rows = len(batch["action"])
        self.host = {k: batch[k] for k in PPO_FIELDS if k in batch and torch.is_tensor(batch[k])
                     and batch[k].dim() > 0 and len(batch[k]) == rows}
        self.cached = {}
        self.devices = tuple(dict.fromkeys(torch.device(d) for d in devices))
        self.info = {"requested": bool(enabled), "devices": {}, "seconds": 0.0}
        started = time.monotonic()
        if enabled:
            for device in self.devices:
                if device.type != "cuda":
                    continue
                obs = self.host["obs"]
                target_dtype = dtype or obs.dtype
                element_size = torch.empty((), dtype=target_dtype).element_size()
                required = obs.numel() * element_size + sum(
                    v.numel() * v.element_size() for k, v in self.host.items() if k != "obs")
                # Graph-private pools cannot all be reused by ordinary tensors.
                # Return truly unused allocator blocks, then use driver headroom.
                with cuda_work(device), torch.cuda.device(device):
                    torch.cuda.empty_cache()
                    available, _ = torch.cuda.mem_get_info(device)
                detail = dict(bytes=required, available=available, enabled=False,
                              reserve_bytes=int(reserve_gib * 2**30))
                self.info["devices"][str(device)] = detail
                if available < required + reserve_gib * 2**30:
                    detail["reason"] = "insufficient_headroom"
                    continue
                data = {}
                try:
                    with cuda_work(device), torch.no_grad():
                        dest = torch.empty(obs.shape, device=device, dtype=target_dtype)
                        data["obs"] = dest
                        staging = torch.empty((min(512, len(obs)), *obs.shape[1:]),
                                              dtype=target_dtype, pin_memory=True)
                        for start in range(0, len(obs), len(staging)):
                            count = min(len(staging), len(obs) - start)
                            staging[:count].copy_(obs[start:start + count])
                            dest[start:start + count].copy_(staging[:count], non_blocking=True)
                            torch.cuda.current_stream(device).synchronize()
                        del staging, dest
                        for key, value in self.host.items():
                            if key != "obs":
                                data[key] = value.to(device)
                    self.cached[device] = data
                    detail["enabled"] = True
                except torch.cuda.OutOfMemoryError:
                    # No optimizer update has started, so CPU fallback is safe.
                    data.clear()
                    if "dest" in locals():
                        del dest
                    if "staging" in locals():
                        del staging
                    with cuda_work(device):
                        torch.cuda.empty_cache()
                    detail["reason"] = "allocation_failed"
        self.info["seconds"] = time.monotonic() - started
        self.all_cached = bool(self.devices) and all(d in self.cached for d in self.devices)

    def take(self, indices, device):
        device = torch.device(device)
        if torch.is_tensor(indices):
            indices = indices.to(device, non_blocking=True) if device in self.cached else indices.cpu()
        return _take(self.cached.get(device, self.host), indices, device)

    def close(self):
        devices = tuple(self.cached)
        self.cached.clear()
        self.all_cached = False
        # Workers own other CUDA contexts: they cannot reuse the trainer's
        # allocator cache. Release unused data buffers between phases; live
        # models and CUDA graphs remain resident.
        for device in devices:
            with cuda_work(device), torch.cuda.device(device):
                torch.cuda.empty_cache()
                self.info["devices"][str(device)]["allocated_after_close"] = torch.cuda.memory_allocated(device)
                self.info["devices"][str(device)]["reserved_after_close"] = torch.cuda.memory_reserved(device)


@torch.no_grad()
def add_replica_gradients(primary, replica):
    for parameter, other in zip(primary.parameters(), replica.parameters()):
        if other.grad is not None:
            gradient = other.grad.to(parameter.device)
            parameter.grad = gradient if parameter.grad is None else parameter.grad.add_(gradient)


class PPOReplicas:
    """One optimizer on the primary, with per-device forwards and backwards.

    Replicas start each update with identical parameters. Divide by the global
    effective batch count once, including for uneven tails and accumulation.
    """

    def __init__(self, primary, replicas=()):
        self.primary = primary
        self.replicas = tuple(replicas)
        self.models = (primary, *self.replicas)
        self.devices = [next(model.parameters()).device for model in self.models]
        self.coalesce = len(self.models) > 1 and all(d.type == "cuda" for d in self.devices)

    def begin(self, denom):
        self.denoms = [denom.to(d) for d in self.devices]
        for model in self.replicas:
            model.zero_grad(set_to_none=True)

    def backward(self, inputs, indices, autocast, *, defer_sync, **loss_options):
        # Stage all shards before launching forwards. No empty shards for short tails.
        indices = indices if inputs.all_cached else indices.cpu()
        size = len(indices)
        count = min(size, len(self.models))
        if not count:
            raise ValueError("Empty PPO minibatch")
        parts = []
        for i in range(count):
            shard = indices[size * i // count:size * (i + 1) // count]
            parts.append(inputs.take(shard, self.devices[i]))

        losses, metrics = [], []
        for i, batch in enumerate(parts):
            with torch.autocast(self.devices[i].type, dtype=autocast, enabled=autocast is not None):
                logits = self.models[i](batch["obs"], batch["mask"], batch["kan_select"]).float()
            loss, stats = ppo_loss(logits, batch, batch["adv"], denom=self.denoms[i], **loss_options)
            losses.append(loss)
            metrics.append(stats)
        torch.autograd.backward(losses)
        if not defer_sync:
            self.reduce()
        total = metrics[0]
        for stats in metrics[1:]:
            for key, value in stats.items():
                total[key] = total[key] + value.to(self.devices[0])
        return total

    @torch.no_grad()
    def reduce(self):
        # Match gradients by parameter position, including unused optional heads.
        # On small tails only a subset of devices may have produced gradients.
        if not self.replicas:
            return
        if self.coalesce:
            from torch.cuda.comm import reduce_add_coalesced
            shared = []
            for row in zip(*(m.parameters() for m in self.models), strict=True):
                if all(p.grad is not None for p in row):
                    shared.append(row)
                else:
                    for replica in row[1:]:
                        if replica.grad is not None:
                            g = replica.grad.to(self.devices[0])
                            row[0].grad = g if row[0].grad is None else row[0].grad.add_(g)
            if shared:
                gradients = [[p.grad for p in column] for column in zip(*shared, strict=True)]
                totals = reduce_add_coalesced(gradients, destination=self.devices[0].index)
                for row, total in zip(shared, totals, strict=True):
                    row[0].grad = total
        else:
            for replica in self.replicas:
                add_replica_gradients(self.primary, replica)
        for replica in self.replicas:
            replica.zero_grad(set_to_none=True)

    @torch.no_grad()
    def broadcast(self):
        if not self.replicas:
            return
        if self.coalesce:
            from torch.cuda.comm import broadcast_coalesced
            # Preserve parameter addresses referenced by captured game graphs.
            sources = broadcast_coalesced(list(self.primary.parameters()), self.devices)[1:]
        else:
            sources = [self.primary.parameters() for _ in self.replicas]
        for replica, parameters in zip(self.replicas, sources, strict=True):
            for src, dst in zip(parameters, replica.parameters(), strict=True):
                dst.copy_(src)
