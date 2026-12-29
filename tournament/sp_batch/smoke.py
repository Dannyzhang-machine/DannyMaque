"""Check the complete multiprocessing path against a saved four-policy bench run."""

import argparse
import json
from pathlib import Path
from fleet import Fleet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix", help="prefix passed as --save and used for .log by bench.py")
    parser.add_argument("out", help="a new directory")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    settings = json.loads(Path(args.prefix + ".log").read_text(encoding="utf-8-sig").splitlines()[0])
    expected = json.loads(Path(args.prefix + ".0.json").read_bytes())
    models, spec = settings["model"], settings["args"]
    if len(models) != 4 or len(expected) != spec["walls"] * 4:
        raise ValueError("expected a four-policy bench.py reference")
    seats = [[(i + r) % 4 for i in range(4)] for _ in range(spec["walls"]) for r in range(4)]
    seeds = [(spec["start"] + i, 0x53704231) for i in range(spec["walls"]) for _ in range(4)]
    with Fleet(models, args.out, gpus=[args.gpu], threads=4) as workers:
        workers.run([(seats, seeds)])
    actual = json.loads((Path(args.out) / "00000.json").read_bytes())
    if expected != actual["responses"]:
        raise ValueError("different game responses")
    print("Matched", len(expected), "games.")


if __name__ == "__main__":
    main()
