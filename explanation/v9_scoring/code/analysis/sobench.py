"""usage: sobench.py LIBRIICHI_SO LOG_GLOB N_FILES -> decisions, seconds in _gpu_sp_staging, sha256 of all obs/masks"""
import glob, gzip, hashlib, importlib.util, sys, time
spec = importlib.util.spec_from_file_location("libriichi", sys.argv[1])
m = importlib.util.module_from_spec(spec); sys.modules["libriichi"] = m; spec.loader.exec_module(m)
PS = m.state.PlayerState
files = sorted(glob.glob(sys.argv[2]))[: int(sys.argv[3])]
h = hashlib.sha256(); t = 0.0; n = 0
for f in files:
    lines = [l for l in gzip.open(f, "rt").read().split("\n") if l.strip()]
    for seat in range(4):
        ps = PS(seat)
        for l in lines:
            c = ps.update(l)
            if not c.can_act:
                continue
            t0 = time.perf_counter(); obs, mask = ps._gpu_sp_staging(False); t += time.perf_counter() - t0; n += 1
            h.update(obs.tobytes()); h.update(mask.tobytes())
print(f"files {len(files)} decisions {n} sp_seconds {t:.2f} sha {h.hexdigest()[:16]}", flush=True)
