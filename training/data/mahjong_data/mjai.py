"""Strict four-player MJAI replay and leakage-safe decision samples.

Private source hands are used to check replay consistency only. Observation output
contains the acting player's concealed hand and public information, never other
hands, their draws, ura markers, names, or future events.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import io
import json
import tarfile
from collections import Counter
from pathlib import Path
from typing import Iterator

TILES34 = tuple(f"{n}{s}" for s in "mps" for n in range(1, 10)) + tuple("ESWNPFC")
TILES37 = TILES34 + ("5mr", "5pr", "5sr")
ACTIONS = {"dahai", "reach", "chi", "pon", "daiminkan", "ankan", "kakan", "hora"}
KNOWN = ACTIONS | {"start_game", "start_kyoku", "tsumo", "dora", "reach_accepted",
                   "ryukyoku", "end_kyoku", "end_game", "none"}


class InvalidGame(ValueError):
    pass


def check_tile(tile: str, allow_unknown: bool = True) -> str:
    if tile not in TILES37 and not (allow_unknown and tile == "?"):
        raise InvalidGame(f"Invalid MJAI tile: {tile!r}")
    return tile


def tile34(tile: str) -> int:
    check_tile(tile, allow_unknown=False)
    return TILES34.index(tile[:-1] if tile.endswith("r") else tile)


def counts34(tiles: list[str]) -> list[int]:
    result = [0] * 34
    for tile in tiles:
        if tile != "?":
            result[tile34(tile)] += 1
    return result


def split_for_game(game_id: str, seed: str = "dannymaque-v1") -> str:
    # All seats, hands and actions of the SAME content identity stay together.
    bucket = int(hashlib.sha256(f"{seed}:{game_id}".encode()).hexdigest()[:16], 16) % 100
    return "train" if bucket < 80 else "validation" if bucket < 90 else "test"


def canonical_game_id(events: list[dict]) -> str:
    # Excluding identifying metadata also deduplicates the same game across archives.
    clean = []
    for event in events:
        e = dict(event)
        if e.get("type") == "start_game":
            e.pop("names", None)
            e.pop("id", None)
        clean.append(e)
    packed = json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def parse_events(text: str) -> list[dict]:
    events = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise InvalidGame(f"Line {line_no}: {error}") from error
        batch = value if isinstance(value, list) else [value]
        for event in batch:
            if not isinstance(event, dict) or "type" not in event:
                raise InvalidGame(f"Line {line_no}: expected MJAI event object")
            events.append(event)
    if not events or events[0]["type"] != "start_game" or events[-1]["type"] != "end_game":
        raise InvalidGame("A complete game must begin start_game and end end_game")
    return events


def decode_game(raw: bytes, name: str) -> list[dict]:
    if raw.startswith(b"\x28\xb5\x2f\xfd"):
        try:
            import zstandard
        except ImportError as error:
            raise RuntimeError("Install zstandard to read the public .zst shard") from error
        try:
            with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)) as stream:
                raw = stream.read()
        except zstandard.ZstdError as error:
            raise InvalidGame(f"{name}: invalid zstd stream: {error}") from error
    elif raw.startswith(b"\x1f\x8b"):
        try:
            raw = gzip.decompress(raw)
        except (OSError, EOFError) as error:
            raise InvalidGame(f"{name}: invalid gzip stream: {error}") from error
    try:
        return parse_events(raw.decode("utf-8"))
    except (UnicodeError, InvalidGame) as error:
        raise InvalidGame(f"{name}: {error}") from error


def iter_games(path: Path, skipped: list[str] | None = None) -> Iterator[tuple[str, bytes]]:
    if path.is_dir():
        for child in sorted(path.iterdir()):
            if child.is_dir() or child.name.endswith((".tar", ".tar.gz", ".tar.zst", ".jsonl", ".jsonl.gz",
                                                     ".mjson", ".mjson.gz", ".mjai.json", ".mjai.json.gz", ".mjai.json.zst")):
                yield from iter_games(child, skipped)
            elif skipped is not None:
                skipped.append(str(child))
    elif tarfile.is_tarfile(path):
        # Stream without filesystem extraction: archive paths cannot escape output.
        with tarfile.open(path, "r|*") as archive:
            for member in archive:
                if member.isfile() and member.name.endswith((".zst", ".jsonl", ".mjson", ".gz", ".json")):
                    stream = archive.extractfile(member)
                    assert stream is not None
                    yield member.name, stream.read()
    elif path.name.endswith((".zst", ".jsonl", ".mjson", ".gz", ".json")):
        yield path.name, path.read_bytes()
    else:
        raise ValueError(f"Unsupported source: {path}")


def player_event(event: dict, player: int) -> dict:
    """Adapter to Akagi stdin: each returned event can be wrapped in [event]."""
    kind = event["type"]
    if kind == "start_game":
        return {"type": "start_game", "id": player, "names": [f"player{i}" for i in range(4)],
                **{k: event[k] for k in ("kyoku_first", "aka_flag") if k in event}}
    if kind == "start_kyoku":
        result = {k: copy.deepcopy(event[k]) for k in (
            "type", "bakaze", "kyoku", "honba", "kyotaku", "oya", "scores", "dora_marker", "tehais") if k in event}
        result["tehais"] = [list(hand) if seat == player else ["?"] * len(hand)
                             for seat, hand in enumerate(event["tehais"])]
        return result
    if kind == "tsumo":
        return {"type": kind, "actor": event["actor"],
                "pai": event["pai"] if event["actor"] == player else "?"}
    allowed = ("type", "actor", "target", "pai", "consumed", "tsumogiri", "dora_marker",
               "scores", "deltas", "reason")
    return {key: copy.deepcopy(event[key]) for key in allowed if key in event}


class Replay:
    def __init__(self) -> None:
        self.active = False
        self.hand_index = -1
        self.hands = [[] for _ in range(4)]
        self.scores: list[int] | None = None
        self.finished = False
        self.last_event: dict | None = None
        self.last_discard: tuple[int, str] | None = None
        self.round_meta: dict = {}
        self.round_start_scores: list[int] | None = None
        self.rivers = [[] for _ in range(4)]
        self.melds = [[] for _ in range(4)]
        self.reach = [False] * 4
        self.reach_accepted = [False] * 4
        self.draws: list[str | None] = [None] * 4
        self.doras: list[str] = []
        self.draw_count = 0
        self.outcomes: list[dict] = []
        self.terminal = False

    @staticmethod
    def seat(value: int) -> int:
        if type(value) is not int or value not in range(4):
            raise InvalidGame(f"Four-player seat required, got {value!r}")
        return value

    def remove(self, actor: int, tile: str) -> None:
        check_tile(tile)
        hand = self.hands[actor]
        if tile in hand:
            hand.remove(tile)
        elif "?" in hand:
            hand.remove("?")
        else:
            raise InvalidGame(f"Player {actor} cannot consume {tile}; hand={hand}")

    def settle_scores(self, event: dict, riichi: bool = False) -> None:
        if self.scores is None:
            return
        deltas = event.get("deltas")
        if deltas is None and "scores" not in event and not riichi:
            raise InvalidGame("Terminal settlement lacks scores/deltas; refuse fabricated zero score change")
        if deltas is None and riichi:
            deltas = [0] * 4
            deltas[event["actor"]] = -1000
        if deltas is not None:
            if len(deltas) != 4 or any(type(x) is not int for x in deltas):
                raise InvalidGame("scores/deltas must be four integer values")
            self.scores = [a + b for a, b in zip(self.scores, deltas)]
        if "scores" in event:
            if deltas is not None and list(event["scores"]) != self.scores:
                raise InvalidGame("Settlement scores disagree with deltas")
            self.scores = list(event["scores"])

    def observe(self, player: int) -> dict:
        self.seat(player)
        hand = self.hands[player]
        if "?" in hand:
            raise InvalidGame("Cannot create human-action sample with unknown acting-player tiles")
        public = []
        for river in self.rivers:
            public.extend(d["pai"] for d in river if not d["called"])
        for meld_list in self.melds:
            for meld in meld_list:
                public.extend(meld["tiles"])
        public.extend(self.doras)
        visible = counts34(public + hand)
        if max(visible, default=0) > 4:
            raise InvalidGame("Observable tile count exceeds four (called rivers must not count twice)")
        return {
            "schema": "observable-mjai-v1", "player": player,
            "hand_index": self.hand_index, **copy.deepcopy(self.round_meta),
            "scores": list(self.scores) if self.scores is not None else None,
            "hand": list(hand), "hand_counts34": counts34(hand),
            "red_counts_mps": [hand.count(f"5{s}r") for s in "mps"],
            "visible_counts34": visible,
            "rivers": copy.deepcopy(self.rivers), "melds": copy.deepcopy(self.melds),
            "reach_declared": list(self.reach), "reach_accepted": list(self.reach_accepted),
            "dora_markers": list(self.doras), "own_last_draw": self.draws[player],
            "draws_seen": self.draw_count,
            # These are possession candidates, NOT a rule-engine legality mask.
            "discard_tile_candidates": sorted(set(hand), key=TILES37.index),
            "last_event": player_event(self.last_event, player) if self.last_event else None,
        }

    def apply(self, event: dict) -> None:
        kind = event["type"]
        if kind not in KNOWN:
            raise InvalidGame(f"Unsupported event type {kind!r}; refuse silent omission")
        if self.finished:
            raise InvalidGame("Events after end_game")
        if "actor" in event:
            self.seat(event["actor"])
        if "target" in event:
            self.seat(event["target"])
        if kind == "start_game":
            if self.last_event is not None:
                raise InvalidGame("Duplicate start_game")
        elif kind == "start_kyoku":
            if self.active:
                raise InvalidGame("New hand before end_kyoku")
            if len(event["tehais"]) != 4 or any(len(h) != 13 for h in event["tehais"]):
                raise InvalidGame("Require four 13-tile initial hands")
            supplied_scores = list(event["scores"]) if "scores" in event else None
            if supplied_scores is not None and (len(supplied_scores) != 4 or any(type(v) is not int for v in supplied_scores)):
                raise InvalidGame("Initial scores must be four integer values")
            if self.scores is not None and supplied_scores is not None and supplied_scores != self.scores:
                raise InvalidGame(f"Next hand scores disagree: replay={self.scores}, source={supplied_scores}")
            self.scores = supplied_scores
            self.round_start_scores = list(self.scores) if self.scores is not None else None
            self.round_meta = {key: event[key] for key in ("bakaze", "kyoku", "honba", "kyotaku", "oya")}
            self.seat(event["oya"])
            self.hands = [[check_tile(t) for t in hand] for hand in event["tehais"]]
            self.doras = [check_tile(event["dora_marker"], False)]
            self.rivers = [[] for _ in range(4)]
            self.melds = [[] for _ in range(4)]
            self.reach = [False] * 4
            self.reach_accepted = [False] * 4
            self.draws = [None] * 4
            self.draw_count = 0
            self.outcomes = []
            self.terminal = False
            self.last_discard = None
            self.active = True
            self.hand_index += 1
        elif kind == "end_game":
            if self.active or self.hand_index < 0:
                raise InvalidGame("end_game before completed hand")
            if "scores" in event and self.scores is not None and list(event["scores"]) != self.scores:
                raise InvalidGame("end_game scores disagree")
            self.finished = True
        elif kind == "none":
            pass
        else:
            if not self.active:
                raise InvalidGame(f"{kind} outside a hand")
            actor = event.get("actor")
            if self.terminal and kind not in {"hora", "end_kyoku"}:
                raise InvalidGame(f"{kind} after hand terminal")
            if kind == "tsumo":
                self.hands[actor].append(check_tile(event["pai"]))
                self.draws[actor] = event["pai"]
                self.draw_count += 1
                self.last_discard = None
            elif kind == "dahai":
                tile = check_tile(event["pai"], False)
                if type(event.get("tsumogiri")) is not bool:
                    raise InvalidGame("dahai requires boolean tsumogiri")
                if event["tsumogiri"] and self.draws[actor] not in (tile, "?"):
                    raise InvalidGame("tsumogiri does not match own draw")
                self.remove(actor, tile)
                self.rivers[actor].append({"pai": tile, "tsumogiri": event["tsumogiri"], "called": False})
                self.last_discard = (actor, tile)
                self.draws[actor] = None
            elif kind in {"chi", "pon", "daiminkan"}:
                target, tile = event["target"], check_tile(event["pai"], False)
                if self.last_discard != (target, tile) or not self.rivers[target] or self.rivers[target][-1]["called"]:
                    raise InvalidGame("Open call does not match latest available discard")
                expected = 3 if kind == "daiminkan" else 2
                consumed = [check_tile(t, False) for t in event["consumed"]]
                if len(consumed) != expected:
                    raise InvalidGame("Wrong call consumed count")
                normalized = sorted(tile34(t) for t in [tile] + consumed)
                if kind == "chi":
                    if target != (actor + 3) % 4 or normalized[0] >= 27 or normalized != list(range(normalized[0], normalized[0] + 3)) or normalized[0] // 9 != normalized[-1] // 9:
                        raise InvalidGame("Invalid chi sequence or seat")
                elif len(set(normalized)) != 1:
                    raise InvalidGame("Invalid pon/kan tile identity")
                for t in consumed:
                    self.remove(actor, t)
                self.rivers[target][-1]["called"] = True
                self.melds[actor].append({"type": kind, "tiles": consumed + [tile], "target": target})
                self.last_discard = None
                self.draws[actor] = None
            elif kind == "ankan":
                consumed = [check_tile(t, False) for t in event["consumed"]]
                if len(consumed) != 4 or len({tile34(t) for t in consumed}) != 1:
                    raise InvalidGame("Invalid concealed kan")
                for t in consumed:
                    self.remove(actor, t)
                self.melds[actor].append({"type": kind, "tiles": consumed, "target": actor})
                self.draws[actor] = None
                self.last_discard = None
            elif kind == "kakan":
                tile = check_tile(event["pai"], False)
                pon = next((m for m in self.melds[actor] if m["type"] == "pon" and tile34(m["tiles"][0]) == tile34(tile)), None)
                if pon is None:
                    raise InvalidGame("Added kan without prior matching pon")
                self.remove(actor, tile)
                pon["type"] = "kakan"
                pon["tiles"].append(tile)
                self.draws[actor] = None
                self.last_discard = None
            elif kind == "reach":
                if self.reach[actor]:
                    raise InvalidGame("Duplicate reach")
                self.reach[actor] = True
            elif kind == "reach_accepted":
                if not self.reach[actor] or self.reach_accepted[actor]:
                    raise InvalidGame("Riichi payment without new declaration")
                self.reach_accepted[actor] = True
                self.settle_scores(event, riichi=True)
                self.round_meta["kyotaku"] += 1
            elif kind == "dora":
                self.doras.append(check_tile(event["dora_marker"], False))
            elif kind in {"hora", "ryukyoku"}:
                self.settle_scores(event)
                self.outcomes.append({k: copy.deepcopy(event[k]) for k in ("type", "actor", "target", "reason", "deltas") if k in event})
                self.terminal = True
            elif kind == "end_kyoku":
                if not self.terminal:
                    raise InvalidGame("end_kyoku without hora/ryukyoku")
                self.active = False
        self.last_event = copy.deepcopy(event)


def action_label(event: dict, replay: Replay) -> dict:
    # A hora event is both action and settlement in archives; settlement is NOT behavior target.
    allowed = ("type", "actor", "target", "pai", "consumed", "tsumogiri")
    action = {k: copy.deepcopy(event[k]) for k in allowed if k in event}
    if event["type"] == "hora" and "pai" not in action:
        if event["actor"] == event["target"]:
            tile = replay.draws[event["actor"]]
        elif replay.last_event and replay.last_event["type"] == "kakan":
            tile = replay.last_event["pai"]
        else:
            tile = replay.last_discard[1] if replay.last_discard else None
        if tile and tile != "?":
            action["pai"] = tile
    if "pai" in action:
        check_tile(action["pai"], False)
        action["tile_token37"] = TILES37.index(action["pai"])
    return action


def replay_game(events: list[dict], game_id: str, collect: bool = True) -> tuple[list[dict], dict]:
    replay = Replay()
    samples: list[dict] = []
    current_samples: list[dict] = []
    kinds = Counter()
    for event_index, event in enumerate(events):
        kind = event["type"]
        kinds[kind] += 1
        if collect and kind in ACTIONS:
            # Capture input BEFORE the action. A second ron sees the same pre-settlement
            # state as the first ron; its score delta must not enter the input.
            observation = replay.observe(event["actor"])
            if kind == "hora" and replay.terminal and current_samples:
                prior = next((s for s in reversed(current_samples) if s["action"]["type"] == "hora"), None)
                if prior:
                    observation["scores"] = prior["observation"]["scores"]
                    observation["last_event"] = prior["observation"]["last_event"]
            sample = {"schema": "decision-sample-v1", "game_id": game_id,
                      "hand_index": replay.hand_index, "event_index": event_index,
                      "observation": observation, "action": action_label(event, replay)}
            current_samples.append(sample)
        replay.apply(event)
        if kind == "end_kyoku":
            for sample in current_samples:
                player = sample["observation"]["player"]
                wins = [e for e in replay.outcomes if e["type"] == "hora"]
                sample["targets"] = {
                    "hand_win": any(e["actor"] == player for e in wins),
                    "dealt_in_hand": any(e["target"] == player and e["actor"] != player for e in wins),
                    "hand_draw": not wins,
                    "hand_score_delta": (replay.scores[player] - replay.round_start_scores[player])
                    if replay.scores is not None and replay.round_start_scores is not None else None,
                    # Non-discard actions have no selected-discard immediate-risk label.
                    "chosen_discard_dealt_in": None,
                }
                if sample["action"]["type"] == "dahai":
                    after = events[sample["event_index"] + 1:]
                    immediate_wins = []
                    for future in after:
                        if future["type"] in {"reach_accepted", "dora", "none"}:
                            continue
                        if future["type"] == "hora":
                            immediate_wins.append(future)
                            continue
                        break
                    sample["targets"]["chosen_discard_dealt_in"] = any(
                        e["target"] == player and e["actor"] != player for e in immediate_wins)
            samples.extend(current_samples)
            current_samples = []
    if not replay.finished:
        raise InvalidGame("Incomplete replay")
    final_scores = replay.scores
    ranks = None
    if final_scores is not None:
        order = sorted(range(4), key=lambda p: (-final_scores[p], p))
        ranks = [order.index(p) + 1 for p in range(4)]
    for sample in samples:
        player = sample["observation"]["player"]
        sample["targets"]["final_score"] = final_scores[player] if final_scores is not None else None
        sample["targets"]["final_rank_seat_tiebreak"] = ranks[player] if ranks else None
    return samples, {"events": sum(kinds.values()), "hands": replay.hand_index + 1,
                     "actions": sum(kinds[k] for k in ACTIONS), "samples_collected": len(samples),
                     "event_types": dict(kinds), "final_scores": final_scores}
