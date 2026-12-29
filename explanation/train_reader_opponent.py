"""Register RiskAwareReader into mjselfplay.league.League for PPO Exploiter training."""
from __future__ import annotations

import sys
from common import RL  # noqa: F401 (ensures RL is on sys.path)
from mjselfplay.league import League
from mjselfplay.train_rl import main
from reader import RiskAwareReader

_original = League._engine


def _with_reader(self, spec, device, slot):
    if spec.kind != "reader":
        return _original(self, spec, device, slot)
    cache = self.__dict__.setdefault("_readers", {})
    key = (str(device), slot, spec.path)
    if key not in cache:
        cache[key] = RiskAwareReader(spec.path, device, spec.name)
    return cache[key]


if __name__ == "__main__":
    League._engine = _with_reader
    main(sys.argv[1:])
