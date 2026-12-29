"""Optional adapter reusing a locally built libriichi observation encoder.

Set libriichi_path to the directory containing the compiled libriichi extension
(e.g. train/mjselfplay after running train/scripts/build_libriichi.sh).
The extension's Python ABI and numpy runtime must match this interpreter.
No model, training procedure, or Mortal action-index mapping is invented here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .mjai import player_event


class MortalObservationAdapter:
    def __init__(self, player: int, libriichi_path: Path, version: int = 4):
        if player not in range(4):
            raise ValueError("Four-player seat required")
        self.player = player
        self.version = version
        sys.path.insert(0, str(libriichi_path.resolve()))
        try:
            import libriichi
            from libriichi.state import PlayerState
        except ImportError as error:
            raise RuntimeError("libriichi extension could not load; build it via train/scripts/build_libriichi.sh") from error
        self.state = PlayerState(player)
        self.obs_shape = tuple(libriichi.consts.obs_shape(version))
        self.action_space = libriichi.consts.ACTION_SPACE

    def update(self, full_source_event: dict):
        """Mask source information before the existing state engine sees it."""
        return self.state.update(json.dumps(player_event(full_source_event, self.player), separators=(",", ":")))

    def encode(self, at_kan_select: bool = False):
        """Return native (obs, legal_mask); it is not observable-mjai-v1 JSON."""
        return self.state.encode_obs(self.version, at_kan_select)
