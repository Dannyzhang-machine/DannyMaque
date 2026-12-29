"""Compare completed standard blocks to seed- and seat-aligned D1 games."""
import argparse
from pathlib import Path

import numpy as np

from e3_layout import BLOCK, D1, D1_BLOCK, RESULTS, blocks, focal, part, read_span


def main(parts, d1):
    games = exact = rank_count = compared_blocks = 0
    signed = absolute = 0.0
    for base, opp, start in blocks():
        if not part(parts, base, opp, start).is_file():
            continue
        args = (base, opp, start, start + BLOCK)
        fields = ("scores", "ranks")
        e = read_span(parts, *args, BLOCK, fields)
        d = read_span(d1, *args, D1_BLOCK, fields)
        rotations = 1 if base == opp else 4
        same = np.all(e["scores"][:, :rotations] == d["scores"][:, :rotations], axis=-1)
        delta = focal(e["ranks"]).astype(int) - focal(d["ranks"])
        # Each unique game has equal weight; a mirror game uses the four seats' mean.
        weight = rotations / 4
        games += same.size
        exact += int(same.sum())
        signed += float(delta.sum()) * weight
        absolute += float(np.abs(delta).sum()) * weight
        rank_count += same.size
        compared_blocks += 1
        print(f"{base}__{opp}/{start:04d}  {same.sum()}/{same.size} exact  "
              f"focal rank difference {delta.mean():+.5f}")
    if games:
        print(f"{compared_blocks} blocks, all four scores exact: {exact}/{games} ({exact/games:.2%}); "
              f"mean focal rank difference (standard - D1): {signed/rank_count:+.6f}, "
              f"mean absolute difference: {absolute/rank_count:.6f}")
    else:
        print("No completed standard blocks yet.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", type=Path, default=RESULTS / "standard/parts")
    parser.add_argument("--d1", type=Path, default=D1)
    args = parser.parse_args()
    main(args.parts, args.d1)
