"""Windows local benchmark. Build artifacts are generated under the temp directory."""
import ctypes as c
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
TRAINING = HERE.parents[1]
P = c.c_void_p


def build(folder):
    tables = []
    for suit in ("suhai", "jihai"):
        name = "shanten_" + suit
        packed = np.frombuffer(gzip.decompress(
            (TRAINING / "libriichi/src/algo/data" / (name + ".bin.gz")).read_bytes()
        ), dtype=np.uint8)
        table = np.stack([packed & 15, packed >> 4], axis=1)
        table.tofile(folder / (name + ".raw"))
        tables.append(torch.from_numpy(table).cuda())
    rustc = shutil.which("rustc") or Path.home() / ".cargo/bin/rustc.exe"
    subprocess.run([rustc, "--edition=2021", "-O", "--crate-type", "cdylib", HERE / "reference.rs",
                    "-o", "reference.dll"], cwd=folder, check=True,
                   env=dict(os.environ, OUT_DIR=str(folder)))
    arch = "".join(map(str, torch.cuda.get_device_capability()))
    vc = os.getenv("VCVARS64", r"vcvars64.bat")
    command = f'call "{vc}" && nvcc -O3 -arch=sm_{arch} -shared "{HERE / "neighbors.cu"}" -o neighbors.dll'
    subprocess.run(command, shell=True, cwd=folder, check=True)
    return tables


def hands():
    path = TRAINING / "data/pretrain_data/processed/starter-throne2024/train/observations.jsonl.gz"
    rows = {}
    with gzip.open(path, "rt", encoding="utf8") as f:
        for line in f:
            hand = json.loads(line)["observation"]["hand_counts34"]
            n = sum(hand)
            if n % 3 not in (1, 2) or not 1 <= n <= 14:
                continue
            row = bytes(hand + [n // 3, int(n % 3 == 2)])
            rows[row] = None
            if len(rows) == 4096:
                break
    return np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(-1, 36)


def main():
    folder = Path(tempfile.mkdtemp(prefix="mahjong-neighbors-"))
    tables = build(folder)
    cpu = c.CDLL(str(folder / "reference.dll")).neighbors
    cpu.argtypes, cpu.restype = [P, c.c_size_t, P], None
    gpu = c.CDLL(str(folder / "neighbors.dll")).launch
    gpu.argtypes, gpu.restype = [P, c.c_int, P, P, P, P], c.c_int
    samples = hands()
    size = len(samples)
    host = torch.empty((size, 36), dtype=torch.uint8, pin_memory=True)
    host.numpy()[:] = samples
    dev = torch.empty_like(host, device="cuda")
    device_out = torch.empty((size, 34), dtype=torch.int8, device="cuda")
    host_out = torch.empty_like(device_out, device="cpu", pin_memory=True)
    reference = np.empty((size, 34), dtype=np.int8)
    cpu(host.data_ptr(), size, reference.ctypes.data)
    stream = torch.cuda.current_stream()
    print(torch.cuda.get_device_name(), "unique hands", size, flush=True)
    for batch in [1, 8, 32, 64, 256, 1024]:
        if size < batch:
            continue
        chunks = [(host[i:i+batch], host_out[i:i+batch], reference[i:i+batch])
                  for i in range(0, size, batch)]
        def measure(use_gpu):
            start_cpu = time.process_time_ns()
            start = time.perf_counter_ns()
            for source, dest, ref in chunks:
                n = len(source)
                if use_gpu:
                    dev[:n].copy_(source, non_blocking=True)
                    error = gpu(dev.data_ptr(), n, tables[0].data_ptr(), tables[1].data_ptr(),
                                device_out.data_ptr(), stream.cuda_stream)
                    if error:
                        raise RuntimeError(error)
                    dest.copy_(device_out[:n], non_blocking=True)
                    stream.synchronize()
                else:
                    cpu(source.data_ptr(), n, ref.ctypes.data)
            return ((time.perf_counter_ns()-start)/1e6, (time.process_time_ns()-start_cpu)/1e6)
        measure(True)
        np.testing.assert_array_equal(host_out.numpy(), reference)
        times = []
        for use_gpu in (False, True):
            # Windows process_time has a coarse tick. Accumulate long windows
            # before dividing back into time per full set of hands.
            repeats = max(1, round(250 / max(0.01, measure(use_gpu)[0])))
            windows = []
            for _ in range(5):
                cpu_start = time.process_time_ns()
                start = time.perf_counter_ns()
                for _ in range(repeats):
                    measure(use_gpu)
                windows.append([(time.perf_counter_ns() - start) / 1e6 / repeats,
                                (time.process_time_ns() - cpu_start) / 1e6 / repeats])
            times.append(np.median(windows, axis=0).round(2).tolist())
        print(dict(batch=batch, cpu_wall_and_cpu_ms=times[0], gpu_wall_and_cpu_ms=times[1]), flush=True)


if __name__ == "__main__":
    main()
