"""Count atomic E3 blocks and recently committed unique games per wall second."""
import argparse
import time

import numpy as np

from e3_layout import RESULTS, VARIANTS, blocks, part


def main(minutes):
    if minutes <= 0:
        raise ValueError("--minutes must be positive")
    cutoff = time.time() - minutes * 60
    all_games = 0
    for variant in VARIANTS:
        files = [part(RESULTS / variant / "parts", *cell) for cell in blocks()]
        complete = [path for path in files if path.is_file()]
        games = 0
        for path in complete:
            if path.stat().st_mtime >= cutoff:
                with np.load(path) as pack:
                    games += int(pack["unique_games"])
        all_games += games
        print(f"{variant:8} {len(complete):3}/{len(files)} blocks   {games/(60*minutes):.3f} games/s")
    print(f"Total over the last {minutes:g} min: {all_games} games, {all_games/(60*minutes):.3f} games/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=10)
    main(parser.parse_args().minutes)
