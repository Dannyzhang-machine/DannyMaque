"""Compare saved GPU root masks with the Windows training build of libriichi."""
import argparse
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "selfplay/mjselfplay"))
from libriichi.state import PlayerState


def check(archive, masks):
    count = 0
    with tarfile.open(archive, "r|") as records:
        for entry in records:
            if not entry.name.endswith(".mjai.json.zst"):
                continue
            with zstandard.ZstdDecompressor().stream_reader(records.extractfile(entry)) as reader:
                for line in io.TextIOWrapper(reader, encoding="utf8"):
                    event = json.loads(line)
                    if event["type"] == "start_kyoku":
                        state = PlayerState(event["oya"])
                        state.update(line)
                    elif event["type"] == "tsumo":
                        state.update(line)
                        _, mask = state.encode_obs(4, False)
                        np.testing.assert_array_equal(mask, masks[count], err_msg=entry.name)
                        count += 1
                        break
            if count == len(masks):
                print(f"Matched all {count} x 46 Rust action mask entries")
                return
    raise ValueError("too few deals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("masks")
    args = parser.parse_args()
    check(args.archive, np.load(args.masks))
