"""Validate the complete CUDA encoder against reference PlayerState observations."""
import argparse
import ctypes as c
from pathlib import Path
import sys
import time
import numpy as np
import torch


class Driver:
    def __init__(self, module, device=None):
        self.device = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
        self.lib = c.WinDLL("nvcuda.dll") if sys.platform == "win32" else c.CDLL("libcuda.so.1")
        with torch.cuda.device(self.device):
            torch.empty(1, device=self.device)
            self.call("cuCtxSetLimit", 2, c.c_size_t(128 << 20))
            self.call("cuCtxSetLimit", 0, c.c_size_t(65536))
            self.module = c.c_void_p()
            self.call("cuModuleLoad", c.byref(self.module), str(Path(module).resolve()).encode())
            self._fns = {}
            self.split = self.has_kernel("sp_candidates")
            self.has_truncated = self.has_kernel("step_jobs_truncated")
            self.has_seeded = self.has_kernel("start_jobs_seeded")

    def has_kernel(self, name):
        fn = c.c_void_p()
        return self.lib.cuModuleGetFunction(c.byref(fn), self.module, name.encode()) == 0

    def _get_fn(self, name):
        fn = self._fns.get(name)
        if fn is None:
            fn = c.c_void_p()
            self.call("cuModuleGetFunction", c.byref(fn), self.module, name.encode())
            self._fns[name] = fn
        return fn

    def scratch(self, n):
        if n > 2048:
            raise ValueError("maximum arena batch is 2048")
        with torch.cuda.device(self.device):
            size = 2 << 20
            self.arena = torch.empty((n, size), device=self.device, dtype=torch.uint8)
            self.kernel("setup_arenas", n, [self.arena, n, size])
            if self.split:
                if n > 1024:
                    raise ValueError("maximum parallel candidate batch is 1024")
                size = 32768
                self.sp_arena = torch.empty((n * 64, size), device=self.device, dtype=torch.uint8)
                self.kernel("setup_arenas", 64 * n, [self.sp_arena, 64 * n, size], threads=64)

    def call(self, op, *args):
        err = getattr(self.lib, op)(*args)
        if err:
            msg = c.c_char_p()
            self.lib.cuGetErrorString(err, c.byref(msg))
            raise RuntimeError(f"{op}: CUDA {err} {msg.value}")

    def kernel(self, name, n, args, threads=None):
        if n <= 0:
            return
        with torch.cuda.device(self.device):
            if threads is None:
                # A board can traverse an entirely different recursive tree from
                # its neighbor. Distribute small batches over the available SMs.
                sm = torch.cuda.get_device_properties(self.device).multi_processor_count
                threads = 1 << (min(32, max(1, n // (4 * sm))).bit_length() - 1)
            fn = self._get_fn(name)
            values = [c.c_uint64(v.data_ptr()) if isinstance(v, torch.Tensor) else c.c_uint32(v) for v in args]
            ptrs = (c.c_void_p * len(values))(*(c.addressof(v) for v in values))
            self.call("cuLaunchKernel", fn, (n + threads - 1) // threads, 1, 1, threads, 1, 1, 0,
                      c.c_void_p(torch.cuda.current_stream(self.device).cuda_stream), ptrs, None)


def device_inputs(deals, reference, count):
    f=np.load(deals)
    history=np.load(reference)["events"][:count]
    deck=f["d0"][:count]
    descriptors=np.column_stack((f["seats"][:count],f["d1"][:count],f["d2"][:count],f["d4"][:count],
                                 f["d3"][:count]*100,deck[:,9],deck[:,84:])).astype(np.int32)
    return tuple(torch.as_tensor(x,device="cuda") for x in (descriptors,history))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("module",type=Path)
    p.add_argument("deals")
    p.add_argument("reference")
    p.add_argument("--count",type=int,default=1)
    a=p.parse_args()
    drv=Driver(a.module)
    d,h=device_inputs(a.deals,a.reference,a.count)
    n=len(d)
    drv.scratch(n)
    obs=torch.empty((n,1012,34),device="cuda")
    mask=torch.empty((n,46),device="cuda",dtype=torch.uint8)
    err=torch.full((n,),255,device="cuda",dtype=torch.uint8)
    torch.cuda.synchronize()
    elapsed=[]
    if drv.split:
        deck=torch.tensor(np.load(a.deals)["d0"][:n],device="cuda",dtype=torch.int32)
        handles=torch.zeros(n,device="cuda",dtype=torch.int64)
        forced=torch.zeros(n,device="cuda",dtype=torch.int32)
        status=torch.zeros((n,10),device="cuda",dtype=torch.int32)
        ranks=torch.empty((n,34,6),device="cuda")
        drv.kernel("start_jobs",n,[d,deck,h,h.size(1),n,forced,handles,status])
        torch.cuda.synchronize()
    for rep in range(3):
        start=time.perf_counter()
        if drv.split:
            drv.kernel("root_features",n,[handles,n,obs,mask,status])
            drv.kernel("sp_candidates",64*n,[handles,n,status,obs,ranks],threads=64)
            drv.kernel("sp_finish",64*n,[n,status,obs,ranks],threads=64)
            err.copy_(status[:,0]<0)
        else:
            drv.kernel("encode_history",n,[d,h,h.size(1),n,obs,mask,err])
        torch.cuda.synchronize()
        elapsed.append(time.perf_counter()-start)
    if drv.split:
        drv.kernel("release_jobs",n,[handles,n])
    ref=torch.tensor(np.load(a.reference)["obs"][:n])
    got=obs.cpu()
    assert not err.any().item()
    assert np.array_equal(mask.cpu().numpy(),np.load(a.deals)["masks"][:n])
    diff=got.bfloat16()!=ref.bfloat16()
    print(dict(n=n,seconds=elapsed,max_error=(got-ref).abs().max().item(),
               bf16_mismatches=diff.sum().item()),flush=True)
    if diff.any():
        print(diff.nonzero()[:12]);raise SystemExit(1)


if __name__=="__main__":
    main()
