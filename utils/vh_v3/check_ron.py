"""核对放铳标签：真人实际打出的牌，标签与牌谱里的荣和是否一致，点数是否一致。"""
import sys, json
from pathlib import Path
import numpy as np, zstandard
sys.path.insert(0, "value")
from mjvalue import load_ext
e = load_ext(); z = np.load("../value/data/games_valid_select.index.npz"); f = open("../value/data/games_valid_select.bin", "rb")
hit = miss = extra = pts_ok = pts_n = n = 0; bad = []
A, B = map(int, sys.argv[1:3])
for g in range(A, 600, B):
    f.seek(int(z["offsets"][g])); text = zstandard.ZstdDecompressor().decompress(f.read(int(z["lengths"][g])), max_output_size=1 << 24).decode()
    ev = [json.loads(x) for x in text.splitlines() if x.strip()]
    d = e.process_games([text], [[0, 1, 2, 3]], with_obs=False, with_oracle=True, threads=1, with_tokens=False)
    a = d["action"].copy(); a = np.where(a == 34, 4, np.where(a == 35, 13, np.where(a == 36, 22, a)))
    for i in np.flatnonzero((a < 34) & (d["deal_in"] >= 0)):
        r = d["ron_points"][i, :, a[i]]; n += 1; di = d["deal_in"][i] == 1
        if (r > 0).any() and di: hit += 1
        elif di: miss += 1; bad.append((g, int(d["event_idx"][i]), r.tolist()))
        elif (r > 0).any(): extra += 1
        if di:
            j = int(d["event_idx"][i]) + 1
            while ev[j]["type"] != "hora": j += 1
            hon = next(x for x in reversed(ev[:j]) if x["type"] == "start_kyoku")["honba"]
            while ev[j]["type"] == "hora":
                k = (ev[j]["actor"] - int(d["seat"][i])) % 4 - 1; dl = ev[j].get("deltas"); ura = ev[j].get("ura_markers") or []
                if dl and not ura:
                    pts_n += 1; pts_ok += abs(-min(dl) - int(r[k])) <= 300 * hon
                j += 1
print("弃牌", n, "放铳且标签为真", hit, "漏", miss, "标签为真但没荣和", extra, "点数核对", pts_ok, "/", pts_n, bad[:5])
