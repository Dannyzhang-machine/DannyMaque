"""Blocks done, recent games/s, live workers and a naive ETA for F1 / F2."""
import argparse
import os
import time

import numpy as np

from layout import BLOCK, RESULTS, f1_jobs, f2_jobs, part, plan


def main(minutes):
    cutoff = time.time() - minutes * 60
    rate_games, left_games = 0, 0
    for name, jobs in (("F1", f1_jobs()), ("F2", f2_jobs())):
        files = [part(j) for j in jobs]
        done = [f for f in files if f.is_file()]
        recent = 0
        for f in done:
            if f.stat().st_mtime >= cutoff:
                with np.load(f) as pack:
                    recent += int(pack["unique_games"])
        per_block = {j: (BLOCK if j[1] == j[2] else 4 * BLOCK) for j in jobs}
        left = sum(per_block[j] for j, f in zip(jobs, files) if not f.is_file())
        rate_games += recent
        left_games += left
        print(f"{name}: {len(done):4}/{len(files)} blocks, {left:6} games left, "
              f"{recent / (60 * minutes):.2f} games/s over last {minutes:g} min")
    rate = rate_games / (60 * minutes)
    print("plan", plan())
    pids = (RESULTS / "logs/pids.txt")
    if pids.is_file():
        live = [p for p in pids.read_text().split() if os.path.exists(f"/proc/{p}")]
        print(f"workers alive: {len(live)}/{len(pids.read_text().split())}")
    if rate > 0:
        eta = time.time() + left_games / rate
        print(f"total {rate:.2f} games/s = {rate * 3600:.0f}/h; ETA {time.strftime('%Y-%m-%d %H:%M %Z', time.localtime(eta))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10)
    main(ap.parse_args().minutes)
