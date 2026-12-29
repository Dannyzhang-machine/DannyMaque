"""不需要显卡和权重。python -m unittest tests/test_pool.py（在部署后的训练目录里运行）"""
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mjselfplay import table_pool as T  # noqa: E402
from mjselfplay.branch_service import slices  # noqa: E402
from mjselfplay.train_rl import load_config_with_sections  # noqa: E402


class PoolTest(unittest.TestCase):
    def test_triples_uniform_with_repeats(self):
        x = T.triples(5, 250, random.Random(1))
        self.assertEqual(set(Counter(x).values()), {2})
        self.assertEqual(len(set(x)), 125)
        self.assertIn((3, 3, 3), x)
        self.assertNotEqual(x, T.triples(5, 250, random.Random(2)))

    def test_seats(self):
        for s in range(4):
            t = T.table_for(s, (4, 0, 4))
            self.assertEqual(t[s], 0)
            self.assertEqual([t[(s + k) % 4] for k in (1, 2, 3)], [5, 1, 5])

    def test_paths(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); out = d / "run_A"; (out / "snapshots").mkdir(parents=True)
            for n in ("a", "b"):
                (d / n).write_text("x")
            cfg = dict(T.DEFAULT_POOL, own="A", points=["A", "B"], init={"A": "a", "B": "b"}, sync="pool", walls=8)
            T.validate(cfg)
            p = T.PoolPaths(cfg, d, out)
            self.assertEqual([x.name for x in p.at(0)], ["a", "b"])
            for i in (10, 20):
                (out / f"snapshots/it{i:05d}.pt").write_text("x")
            self.assertEqual([x.name for x in p.at(9)], ["a", "b"])
            self.assertEqual([x.name for x in p.at(19)], ["it00010.pt", "b"])  # 不看未来的快照
            with self.assertRaises(T.MissingPool):
                p.at(50)
            (d / "pool/r050").mkdir(parents=True); (d / "pool/r050/B.pt").write_text("x")
            self.assertEqual([x.parent.name for x in p.at(99)], ["snapshots", "r050"])

    def test_slices(self):
        cand = np.array([[1, 2, -1], [1, 2, 3], [1, 2, -1], [4, 5, 6]])
        parts = slices(cand, 8, 40)
        self.assertEqual([p.tolist() for p in parts], [[0, 1], [2, 3]])
        self.assertEqual([p.tolist() for p in slices(cand, 8, 1)], [[0], [1], [2], [3]])

    def test_league(self):
        from mjselfplay.train_league import games_of, seatings
        q = seatings(5, random.Random(1))
        self.assertEqual((len(q), len(set(q))), (625, 625))
        logs = [T.TableLog(Path(str(i)), [], "", i, t) for i, t in enumerate(q)]
        for m in range(5):
            mine = games_of(logs, m)
            self.assertEqual(sum(len(g.learner_seats) for g in mine), 500)
            self.assertTrue(all(g.table[s] == m for g in mine for s in g.learner_seats))

    def test_configs(self):
        pool_dir = ROOT / "configs" / "pool"
        files = sorted(pool_dir.glob("*.json"))
        self.assertEqual({p.stem for p in files}, {"S3", "J3", "AVG", "J3R", "S3R", "S3_self"})
        seen = {}
        for f in files:
            c = load_config_with_sections(f, [])
            T.validate(c["pool"])
            u = np.array(c["utility"]); seen[f.stem] = u
            self.assertAlmostEqual(u.sum(), 0, 9)
            self.assertAlmostEqual(float(u @ u), 20 / 9, 9)
            self.assertTrue((np.diff(u) < 0).all())
            self.assertIsNone(c["branch"]["max_cands"])
            self.assertEqual(c["league"]["opponents"], [])
        np.testing.assert_allclose(seen["AVG"], [1, 1 / 3, -1 / 3, -1])
        for a in ("S3", "J3"):
            np.testing.assert_allclose(seen[a + "R"], -seen[a][::-1])
        a, b = (load_config_with_sections(pool_dir / f"{n}.json", []) for n in ("S3", "S3_self"))
        a.pop("pool"); b.pop("pool")
        self.assertEqual(a, b)  # 对照线只差对手


if __name__ == "__main__":
    unittest.main()
