"""Recompute the match-training monitoring series from the archived block means."""
import json
import math
from pathlib import Path
from statistics import mean, stdev


def main():
    data = json.loads(Path(__file__).with_name("monitoring.json").read_text(encoding="utf-8"))
    rows = data["block_mean_place"]
    checkpoints = list(range(50, 1001, 50))
    if sorted(map(int, rows)) != checkpoints:
        raise ValueError("Expected 20 evaluations at intervals of 50 iterations")
    games = data["seeds_per_block"] * data["rotations"]
    if games != 100 or data["wall_seed_start"] != 1_000_000:
        raise ValueError("Unexpected evaluation schedule")
    values = []
    print("iteration  mean_place  95%_half_width")
    for step in checkpoints:
        blocks = rows[str(step)]
        if len(blocks) != 40 or any(not 1 <= x <= 4 for x in blocks):
            raise ValueError(f"Invalid blocks at iteration {step}")
        values.append(mean(blocks))
        half = 1.96 * stdev(blocks) / math.sqrt(len(blocks))
        print(f"{step:9d}  {values[-1]:10.6f}  {half:14.6f}")
    first, last = mean(values[:10]), mean(values[10:])
    print(f"First ten {first:.6f}, last ten {last:.6f}")
    print(f"Last minus first {last - first:+.6f} places")


if __name__ == "__main__":
    main()
