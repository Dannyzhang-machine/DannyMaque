"""评估服务（mjeval）测试。

    python -m unittest tests.test_mjeval

不依赖对局的部分（单元排队、座位安排、序贯检验）总是运行；端到端测试用很小的随机模型，在 CPU 上打 2 个评估单元
（需要补丁版 libriichi：scripts/build_libriichi.sh，以及带 luck_game 的 mjvalue_rs：training/value/scripts/build_rust.sh）。
"""

import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mjselfplay import REPO, import_deps, load_libriichi  # noqa: E402

import_deps()
from mjeval.config import load, unit_seeds, unit_sequence  # noqa: E402
from mjeval.stats import sprt  # noqa: E402
from mjeval.tables import mixed_opponents, unit_games  # noqa: E402
from mjpolicy.model import PolicyConfig, PolicyModel  # noqa: E402
from mjvalue import load_ext  # noqa: E402
from mjvalue.model import ValueConfig, ValueModel  # noqa: E402

GRP_MODEL = REPO / "models" / "grp" / "grp_v1_20261013.pt"
TINY_POLICY = dict(channels=32, blocks=2, gn_groups=8, hidden=64, dropout=0.0)
TINY_VALUE = dict(channels=32, blocks=2, gn_groups=8, hidden=64, ev_dim=32, ev_layers=1, ev_heads=4, fuse_layers=1,
                  dropout=0.0)


def have_patched() -> bool:
    try:
        return hasattr(load_libriichi().arena, "Table") and hasattr(load_ext(), "luck_game")
    except ImportError:
        return False


def _config(tmp: Path, **over) -> Path:
    cfg = {
        "reference": "a",
        "challengers": {"a": f"policy:{tmp / 'a.pt'}", "b": f"policy:{tmp / 'b.pt'}"},
        "opponents": {"o1": {"spec": f"policy:{tmp / 'o1.pt'}"}, "o2": {"spec": f"policy:{tmp / 'o2.pt'}"},
                      "o3": {"spec": f"policy:{tmp / 'o3.pt'}"}, "off": {"spec": "policy:x.pt", "enabled": False}},
        "formats": [{"name": "mixed", "kind": "mixed", "pool": ["o1", "o2", "o3", "off"], "share": 0.6, "primary": True},
                    {"name": "1v3_o1", "kind": "1v3", "opponent": "o1", "share": 0.4},
                    {"name": "1v3_off", "kind": "1v3", "opponent": "off", "share": 0.2}],
        "seeds": {"start": 100, "block": 1},
        "luck": {"value_model": str(tmp / "vg.pt"), "grp": str(GRP_MODEL), "full_max_shanten": 0, "k_other": 1,
                 "k_deal": 2, "batch": 512, "diag_value_models": {"vh": str(tmp / "vh.pt")}},
        "sprt": {"enabled": True, "min_blocks": 2},
        "resources": {"gpus": "cpu", "play_threads": 1, "encode_threads": 2, "rayon_threads": 2, "queue_gb": 1.0,
                      "max_rss_gb": 8.0, "amp": False},
    }
    for k, v in over.items():
        cfg[k] = v
    p = tmp / "eval.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


class ScheduleTest(unittest.TestCase):
    def test_units_follow_share_and_skip_disabled(self):
        with tempfile.TemporaryDirectory() as t:
            cfg = load(_config(Path(t)))
            self.assertEqual([f.name for f in cfg.formats], ["mixed", "1v3_o1"])  # 对手未启用的格式被跳过
            self.assertEqual(cfg.format("mixed").pool, ["o1", "o2", "o3"])
            units = unit_sequence(cfg, 100)
            c = Counter(u.fmt for u in units)
            self.assertEqual(c["mixed"], 60)
            self.assertEqual(c["1v3_o1"], 40)
            # 每种格式的块号连续、种子区间互不重叠
            self.assertEqual(sorted(u.index for u in units if u.fmt == "mixed"), list(range(60)))
            s1 = set(unit_seeds(cfg, units[0]))
            s2 = {s for u in units[1:] for s in unit_seeds(cfg, u)}
            self.assertFalse(s1 & s2)

    def test_seat_rotation(self):
        with tempfile.TemporaryDirectory() as t:
            cfg = load(_config(Path(t), seeds={"start": 100, "block": 3}))
            games = unit_games(cfg, unit_sequence(cfg, 1)[0], ["a", "b"])
            self.assertEqual(len(games), 2 * 3 * 4)
            for g in games:
                self.assertEqual(g.seats[g.rotation], g.challenger)
                self.assertEqual(sum(s == g.challenger for s in g.seats), 1)
            # 同一个种子：两个挑战者的对手安排相同；四局里对手的相对顺序不变
            by = {(g.challenger, g.seed, g.rotation): g for g in games}
            for (c, seed, r), g in by.items():
                other = by[("b" if c == "a" else "a", seed, r)]
                self.assertEqual([s for i, s in enumerate(g.seats) if i != r], [s for i, s in enumerate(other.seats) if i != r])
                rel = [g.seats[(r + 1 + j) % 4] for j in range(3)]
                self.assertEqual(rel, mixed_opponents(cfg.format("mixed").pool, seed))

    def test_mixed_opponents_distinct(self):
        for seed in range(50):
            o = mixed_opponents(["x", "y", "z", "w"], seed)
            self.assertEqual(len(set(o)), 3)


class SprtTest(unittest.TestCase):
    def test_decisions(self):
        rng = np.random.default_rng(0)
        good = rng.normal(0.02, 0.05, 400)
        none = rng.normal(0.0, 0.05, 400)
        self.assertTrue(sprt(good, 0.01, 0.05, 0.05, 20)["decision"].startswith("接受"))
        self.assertTrue(sprt(none, 0.01, 0.05, 0.05, 20)["decision"].startswith("拒绝"))
        self.assertTrue(sprt(good[:5], 0.01, 0.05, 0.05, 20)["decision"].startswith("继续"))


def _save_tiny(d: Path):
    torch.manual_seed(0)
    for name in ("a", "b", "o1", "o2", "o3"):
        pol = PolicyModel(PolicyConfig(**TINY_POLICY))
        torch.save({"model": pol.state_dict(), "config": pol.cfg.to_dict(), "kind": "policy_bc"}, d / f"{name}.pt")
    vg = ValueModel(ValueConfig(arch="b1", oracle_rows=51, glob_dim=10, grp_prior=True, **TINY_VALUE))
    with torch.no_grad():  # 输出头不为 0，运气项才不全为 0
        vg.v_head.weight.normal_(std=0.3)
    torch.save({"model": vg.state_dict(), "config": vg.cfg.to_dict(), "kind": "global_vg"}, d / "vg.pt")
    vh = ValueModel(ValueConfig(arch="b1", glob_dim=10, grp_prior=True, belief_head=True, **TINY_VALUE))
    torch.save({"model": vh.state_dict(), "config": vh.cfg.to_dict(), "kind": "selfview_vh"}, d / "vh.pt")


@unittest.skipIf(not (have_patched() and GRP_MODEL.exists()), "需要补丁版 libriichi、带 luck_game 的 mjvalue_rs 与冻结 GRP")
class EndToEndTest(unittest.TestCase):
    def test_two_units_resume_and_summary(self):
        from mjeval import run  # noqa: PLC0415
        from mjeval.diag import report  # noqa: PLC0415
        from mjeval.worker import scan_parts  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            _save_tiny(tmp)
            cfg_path = _config(tmp)
            out = tmp / "out"
            run.main(["--config", str(cfg_path), "--out", str(out), "--max-units", "2"])
            parts = scan_parts(out)
            self.assertEqual(set(parts), {("mixed", "a"), ("mixed", "b"), ("1v3_o1", "a"), ("1v3_o1", "b")})
            recs = [r for b in parts.values() for rs in b.values() for r in rs]
            self.assertEqual(len(recs), 4 * 4)
            for r in recs:
                self.assertAlmostEqual(r["u"], (1.0, 1.0 / 3.0, -1.0 / 3.0, -1.0)[r["rank"]], places=5)
                self.assertTrue(np.isfinite(r["u_corr"]))
                self.assertAlmostEqual(r["u_corr"], r["u"] - r["luck"], places=5)
                self.assertEqual(r["ranks"][r["seat"]], r["rank"])
            self.assertTrue(any(abs(r["luck"]) > 1e-6 for r in recs))
            # 同一种子与座位：两个挑战者的对手安排相同
            seats = {(r["fmt"], r["game_seed"], r["rotation"], r["challenger"]): r["seats"] for r in recs}
            for (f, s, rot, c), st in seats.items():
                o = seats[(f, s, rot, "b" if c == "a" else "a")]
                self.assertEqual([x for i, x in enumerate(st) if i != rot], [x for i, x in enumerate(o) if i != rot])
            self.assertTrue((out / "summary.md").exists())
            self.assertTrue(list((out / "logs").glob("*/*.json.gz")))
            self.assertIn("解释方差", report(out, None, None))
            # 续跑：已完成的单元跳过（文件不重写），接着派发后面的两个单元
            before = {p: p.stat().st_mtime_ns for p in (out / "parts").glob("*/*/*.json")}
            run.main(["--config", str(cfg_path), "--out", str(out), "--max-units", "2"])
            after = {p: p.stat().st_mtime_ns for p in (out / "parts").glob("*/*/*.json")}
            self.assertEqual({p: after[p] for p in before}, before)
            self.assertEqual(len(after), 8)


@unittest.skipIf(not have_patched(), "需要带 luck_game 的 mjvalue_rs 与补丁版 libriichi")
class LuckEncodeTest(unittest.TestCase):
    def test_weights_and_counts(self):
        """每个被修正的事件：基线权重和为 1，恰好一个实际局面；全枚举时替代局面的牌种互不相同。"""
        from mjeval.tables import GameSpec  # noqa: PLC0415, F401

        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            _save_tiny(tmp)
            from mjselfplay.evaluate import make_engine  # noqa: PLC0415

            eng = make_engine(f"policy:{tmp / 'a.pt'}", torch.device("cpu"), "a")
            lib = load_libriichi()
            table = lib.arena.Table(log_dir=str(tmp / "logs"))
            table.play([eng], [[0, 0, 0, 0]], [(7, 1)], ["g.json.gz"])
            import gzip  # noqa: PLC0415

            text = gzip.open(tmp / "logs" / "g.json.gz", "rt", encoding="utf-8").read()
            ext = load_ext()
            for mode in ({"full_max_shanten": 8, "k_other": 0, "k_deal": 3}, {"full_max_shanten": -1, "k_other": 3, "k_deal": 0}):
                d = ext.luck_game(text, seed=1, actual_all=True, **mode)
                ev, w, act = d["sample_event"], d["weight"], d["actual"]
                m = len(d["ev_kind"])
                self.assertEqual(np.bincount(ev[act], minlength=m).tolist(), [1] * m)
                wsum = np.zeros(m)
                np.add.at(wsum, ev, w)
                corr = d["ev_corrected"]
                np.testing.assert_allclose(wsum[corr], 1.0, atol=1e-5)
                self.assertTrue((wsum[~corr] == 0).all())
                self.assertEqual(int(d["n_kyoku"]), sum(1 for line in text.splitlines() if '"end_kyoku"' in line))


if __name__ == "__main__":
    unittest.main()
