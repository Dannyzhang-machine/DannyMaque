"""Compare two one-iteration runs: every numeric metric except timings/memory, and the saved policy weights."""
import json, sys
import torch
a, b = sys.argv[1], sys.argv[2]
ra = json.loads(open(f"{a}/metrics.jsonl").readlines()[-1]); rb = json.loads(open(f"{b}/metrics.jsonl").readlines()[-1])
SKIP = ("sec", "seconds", "rss", "ram", "phases", "phase_rss", "plays", "workers", "cache", "start", "cpu", "reserved", "allocated", "trim")
def flat(d, p=""):
    o = {}
    for k, v in (d.items() if isinstance(d, dict) else enumerate(d)):
        key = f"{p}{k}"
        if any(s in str(k) for s in SKIP): continue
        if isinstance(v, (dict, list)): o.update(flat(v, key + "."))
        else: o[key] = v
    return o
fa, fb = flat(ra), flat(rb)
diff = [(k, fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)]
print("metrics compared:", len(fa), "differences:", diff[:20])
wa = torch.load(f"{a}/last.pt", map_location="cpu", weights_only=False)["model"]
wb = torch.load(f"{b}/last.pt", map_location="cpu", weights_only=False)["model"]
bad = [k for k in wa if not torch.equal(wa[k], wb[k])]
print("policy tensors:", len(wa), "not bitwise equal:", len(bad), bad[:5])
