from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mahjong_data.mjai import (InvalidGame, Replay, canonical_game_id, counts34,
                               iter_games, parse_events, player_event, replay_game, split_for_game, tile34)


def game() -> list[dict]:
    hands = [list(h) for h in (
        ["1m", "1m", "2m", "3m", "4m", "5mr", "6m", "7m", "8m", "9m", "E", "S", "P"],
        ["1p", "1p", "2p", "3p", "4p", "5pr", "6p", "7p", "8p", "9p", "E", "S", "F"],
        ["1s", "1s", "2s", "3s", "4s", "5sr", "6s", "7s", "8s", "9s", "W", "N", "C"],
        ["2m", "2m", "3m", "3m", "4p", "4p", "5p", "5p", "6s", "6s", "7s", "7s", "N"],
    )]
    return [
        {"type": "start_game", "names": ["a", "b", "c", "d"]},
        {"type": "start_kyoku", "tehais": hands, "scores": [25000] * 4,
         "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0, "oya": 0, "dora_marker": "9s"},
        {"type": "tsumo", "actor": 0, "pai": "P"},
        {"type": "reach", "actor": 0},
        {"type": "dahai", "actor": 0, "pai": "5mr", "tsumogiri": False},
        {"type": "reach_accepted", "actor": 0},
        {"type": "tsumo", "actor": 1, "pai": "F"},
        {"type": "dahai", "actor": 1, "pai": "F", "tsumogiri": True},
        {"type": "hora", "actor": 0, "target": 1, "deltas": [9000, -8000, 0, 0], "ura_markers": ["P"]},
        {"type": "end_kyoku"}, {"type": "end_game"},
    ]


class ReplayTests(unittest.TestCase):
    def test_red_tile_identity_retained(self):
        self.assertEqual(tile34("5mr"), tile34("5m"))
        self.assertEqual(counts34(["5m", "5mr"])[4], 2)
        samples, _ = replay_game(game(), "game")
        discard = next(s for s in samples if s["action"]["type"] == "dahai")
        self.assertEqual(discard["action"]["tile_token37"], 34)

    def test_no_hidden_information_or_future_outcome_in_observation(self):
        events = game()
        a, _ = replay_game(events, "game")
        other = copy.deepcopy(events)
        other[1]["tehais"][3][0] = "C"
        other[8]["ura_markers"] = ["2p"]
        other[0]["names"] = ["private"] * 4
        b, _ = replay_game(other, "game")
        self.assertEqual(a[0]["observation"], b[0]["observation"])
        text = json.dumps(a[0]["observation"])
        self.assertNotIn("tehais", text)
        self.assertNotIn("ura", text)
        self.assertNotIn("names", text)
        self.assertNotIn("targets", text)

    def test_projection_masks_initial_hands_and_draws(self):
        events = game()
        self.assertEqual(player_event(events[0], 0)["names"], [f"player{i}" for i in range(4)])
        self.assertEqual(player_event(events[1], 0)["tehais"][1], ["?"] * 13)
        self.assertEqual(player_event(events[6], 0)["pai"], "?")
        self.assertNotIn("ura_markers", player_event(events[8], 0))

    def test_pre_action_state_and_riichi_payment(self):
        samples, stats = replay_game(game(), "game")
        discard0 = next(s for s in samples if s["action"]["type"] == "dahai")
        self.assertIn("5mr", discard0["observation"]["hand"])
        self.assertEqual(discard0["observation"]["scores"], [25000] * 4)
        self.assertEqual(stats["final_scores"], [33000, 17000, 25000, 25000])
        self.assertEqual(discard0["targets"]["hand_score_delta"], 8000)
        self.assertFalse(discard0["targets"]["chosen_discard_dealt_in"])
        discard1 = next(s for s in samples if s["action"]["type"] == "dahai" and s["action"]["actor"] == 1)
        self.assertTrue(discard1["targets"]["chosen_discard_dealt_in"])

    def test_called_tile_not_double_counted(self):
        replay = Replay()
        events = game()
        for event in events[:3]:
            replay.apply(event)
        replay.apply({"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False})
        replay.hands[1].extend(["1m", "1m"])
        replay.apply({"type": "pon", "actor": 1, "target": 0, "pai": "1m", "consumed": ["1m", "1m"]})
        obs = replay.observe(2)
        self.assertEqual(obs["visible_counts34"][0], 3)
        self.assertTrue(obs["rivers"][0][-1]["called"])

    def test_ankan_kakan_and_red_tiles(self):
        replay = Replay()
        for event in game()[:2]:
            replay.apply(event)
        replay.hands[0] = ["5mr", "5m", "5m", "5m", "E"]
        replay.apply({"type": "ankan", "actor": 0, "consumed": ["5mr", "5m", "5m", "5m"]})
        self.assertEqual(replay.hands[0], ["E"])
        self.assertEqual(replay.melds[0][0]["tiles"][0], "5mr")
        replay.hands[1] = ["5pr"]
        replay.melds[1] = [{"type": "pon", "tiles": ["5p"] * 3, "target": 2}]
        replay.apply({"type": "kakan", "actor": 1, "pai": "5pr", "consumed": ["5p"] * 3})
        self.assertEqual(replay.melds[1][0]["type"], "kakan")
        self.assertEqual(len(replay.melds[1][0]["tiles"]), 4)

    def test_unknown_self_tiles_refused(self):
        events = game()
        events[1]["tehais"][0][0] = "?"
        with self.assertRaisesRegex(InvalidGame, "unknown acting-player"):
            replay_game(events, "game")

    def test_invalid_tile_and_sanma_refused(self):
        with self.assertRaises(InvalidGame):
            tile34("0m")
        events = game()
        events[1]["tehais"].pop()
        with self.assertRaisesRegex(InvalidGame, "four 13-tile"):
            replay_game(events, "game")

    def test_truncated_unknown_or_unconsumable_event_refused(self):
        with self.assertRaises(InvalidGame):
            parse_events(json.dumps({"type": "start_game"}))
        for replacement in ({"type": "unrecognized"}, {"type": "dahai", "actor": 0, "pai": "C", "tsumogiri": False}):
            events = game()
            events[4] = replacement
            with self.assertRaises(InvalidGame):
                replay_game(events, "game")

    def test_content_identity_dedup_and_game_split(self):
        events = game()
        other = copy.deepcopy(events)
        other[0]["names"] = ["new"] * 4
        self.assertEqual(canonical_game_id(events), canonical_game_id(other))
        gid = canonical_game_id(events)
        self.assertEqual(split_for_game(gid), split_for_game(gid))

    def test_directory_skips_partial_downloads_and_metadata(self):
        test_root = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(dir=test_root) as folder:
            root = Path(folder)
            self.assertTrue(root.resolve().is_relative_to(test_root))
            (root / "manifest.json").write_text("{}")
            (root / "incomplete.tar.part").write_bytes(b"partial")
            (root / "game.jsonl").write_text("\n".join(json.dumps(e) for e in game()))
            skipped = []
            games = list(iter_games(root, skipped))
            self.assertEqual([name for name, raw in games], ["game.jsonl"])
            self.assertEqual(len(skipped), 2)

    def test_multi_ron_uses_pre_settlement_scores(self):
        events = game()
        events.insert(9, {"type": "hora", "actor": 2, "target": 1, "deltas": [0, -1000, 1000, 0]})
        samples, _ = replay_game(events, "game")
        wins = [s for s in samples if s["action"]["type"] == "hora"]
        self.assertEqual(wins[0]["observation"]["scores"], wins[1]["observation"]["scores"])
        self.assertEqual(wins[0]["observation"]["last_event"], wins[1]["observation"]["last_event"])
        self.assertTrue(wins[1]["targets"]["hand_win"])

    def test_next_hand_score_disagreement_refused(self):
        events = game()
        start = copy.deepcopy(events[1])
        events.insert(-1, start)
        with self.assertRaisesRegex(InvalidGame, "Next hand scores disagree"):
            replay_game(events, "game")

    def test_missing_settlement_never_fabricates_zero_change(self):
        events = game()
        events[8].pop("deltas")
        with self.assertRaisesRegex(InvalidGame, "refuse fabricated zero"):
            replay_game(events, "game")


if __name__ == "__main__":
    unittest.main()
