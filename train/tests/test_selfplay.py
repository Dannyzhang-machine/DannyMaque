"""自对弈框架测试。

    python -m unittest discover -s tests

端到端测试用很小的随机模型（出牌模型、V_g、V_h）跑一次迭代：libriichi 对战 → 编码 → 优势 → PPO → 评估。
需要 libriichi（用 scripts/build_libriichi.sh 编译补丁版）与冻结的 GRP。
"""

import json
import random
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mjselfplay import REPO, import_deps, load_libriichi, resmon  # noqa: E402
from mjselfplay.advantage import compute_advantage, gae  # noqa: E402
from mjselfplay.league import League, OpponentSpec  # noqa: E402

import_deps()
from mjpolicy.model import PolicyConfig, PolicyModel  # noqa: E402
from mjvalue.model import ValueConfig, ValueModel  # noqa: E402

GRP_MODEL = REPO / "models" / "grp" / "grp_v1_20261013.pt"
TINY_POLICY = dict(channels=32, blocks=2, gn_groups=8, hidden=64, dropout=0.0)
TINY_VALUE = dict(channels=32, blocks=2, gn_groups=8, hidden=64, ev_dim=32, ev_layers=1, ev_heads=4, fuse_layers=1,
                  dropout=0.0)


def have_libriichi() -> bool:
    try:
        load_libriichi()
        return True
    except ImportError:
        return False


class AdvantageTest(unittest.TestCase):
    def _batch(self):
        step = torch.tensor([0, 1, 2, 0, 1])
        length = torch.tensor([3, 3, 3, 2, 2])
        return {"step": step, "traj_len": length, "u_vh": torch.tensor([0.1, 0.2, -0.1, 0.0, 0.3]),
                "u_vg": torch.tensor([0.05, 0.25, -0.2, 0.1, 0.2]),
                "u_qh": torch.tensor([0.15, 0.1, -0.1, 0.05, 0.3]), "u_end": torch.tensor([0.5, 0.5, 0.5, -1.0, -1.0])}

    def test_gae_lambda_one_is_mc(self):
        b = self._batch()
        torch.testing.assert_close(gae(b["u_vh"], b["u_end"], b["step"], b["traj_len"], 1.0),
                                   compute_advantage(b, "mc", critic="vh"))

    def test_round_total_is_real_result(self):
        """λ = 0 时一局里 δ 之和 = u_end − U(V(开局))，与 critic 准不准无关（默认 critic = V_g）。"""
        b = self._batch()
        a = compute_advantage(b, "gae", 0.0)
        torch.testing.assert_close(a[:3].sum(), b["u_end"][0] - b["u_vg"][0])
        torch.testing.assert_close(a[3:].sum(), b["u_end"][3] - b["u_vg"][3])

    def test_gae_lambda_zero_is_td(self):
        b = self._batch()
        a = gae(b["u_vh"], b["u_end"], b["step"], b["traj_len"], 0.0)
        torch.testing.assert_close(a, torch.tensor([0.1, -0.3, 0.6, 0.3, -1.3]))

    def test_skill(self):
        b = self._batch()
        torch.testing.assert_close(compute_advantage(b, "skill"), b["u_qh"] - b["u_vh"])


class PPOTest(unittest.TestCase):
    def test_policy_moves_toward_positive_advantage(self):
        from mjselfplay.ppo import ppo_loss  # noqa: PLC0415

        torch.manual_seed(0)
        B = 64
        mask = torch.zeros(B, 46, dtype=torch.bool)
        mask[:, :3] = True
        shared = torch.zeros(1, 46, requires_grad=True)  # 所有样本共享同一个局面的策略
        action = torch.randint(0, 3, (B,))
        adv = (action == 0).float() - 0.5  # 动作 0 好
        b = {"mask": mask, "action": action, "logp_old": torch.full((B,), -np.log(3.0)),
             "logits_ref": torch.zeros(B, 46).masked_fill(~mask, -1e9)}
        opt = torch.optim.SGD([shared], lr=2.0)
        for _ in range(10):
            loss, stats = ppo_loss(shared.expand(B, 46).masked_fill(~mask, -1e9), b, adv, temperature=1.0, clip=0.2,
                                   kl_coef=0.0, ent_coef=0.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
        p0 = float(torch.softmax(shared.detach()[0, :3], -1)[0])
        self.assertGreater(p0, 0.38)  # 从 1/3 往好动作移动
        self.assertLess(p0, 0.6)  # 截断：一批数据不能把策略推得太远


class BranchTest(unittest.TestCase):
    """分叉推演：选局面、推演结果 → 优势、推演项的损失。"""

    def _batch(self):
        top_p = torch.tensor([[0.99, 0.01, 0.0], [0.6, 0.3, 0.1], [0.5, 0.48, 0.02], [0.7, 0.2, 0.1]])
        top_a = torch.tensor([[3, 4, 5], [7, 8, 9], [1, 2, 0], [10, 11, 12]])
        mask = torch.ones(4, 46, dtype=torch.bool)
        mask[3] = False
        mask[3, 10] = True  # 只有一个合法动作：不选
        return {"top_p": top_p, "top_a": top_a, "mask": mask, "action": torch.zeros(4, dtype=torch.long)}

    def test_select_positions(self):
        from mjselfplay.branch import DEFAULT_BRANCH, select_positions  # noqa: PLC0415

        b = self._batch()
        cfg = dict(DEFAULT_BRANCH, k=2, budget_jobs=1000)
        sel = select_positions(b, cfg, np.random.default_rng(0))
        self.assertEqual(sel["n_uncertain"], 2)
        self.assertEqual(sorted(sel["rows"].tolist()), [1, 2])
        got = {int(r): c.tolist() for r, c in zip(sel["rows"], sel["cand"])}
        self.assertEqual(got[1], [7, 8, 9])
        self.assertEqual(got[2], [1, 2, -1])  # 0.02 < p_min
        # 预算：第 1 行 3 个候选 × 2 = 6 次，第 2 行 2 × 2 = 4 次；预算 5 最多只够第 2 行
        for seed in range(5):
            sel = select_positions(b, dict(cfg, budget_jobs=5), np.random.default_rng(seed))
            self.assertLessEqual(int((sel["cand"] >= 0).sum()) * 2, 5)
            self.assertIn(sel["rows"].tolist(), ([], [2]))

    def test_targets_centered_and_scaled(self):
        from mjselfplay.branch import branch_targets  # noqa: PLC0415

        b = self._batch()
        sel = {"rows": np.array([1, 2]), "cand": np.array([[7, 8, 9], [1, 2, -1]]), "uncertain": np.ones(4, bool)}
        u = np.zeros((2, 3, 2), dtype=np.float32)
        u[0] = [[0.1, 0.3], [0.0, 0.0], [np.nan, 0.5]]  # 第 3 个候选有一次失败：丢掉
        u[1, :2] = [[0.0, 0.0], [0.2, 0.2]]
        u[1, 2] = np.nan
        st = branch_targets(b, sel, {"u": u}, scale=0.1)
        self.assertEqual(st["positions"], 2)
        self.assertEqual(b["roll_mask"].tolist(), [False, True, True, False])
        w, a = b["roll_w"], b["roll_adv"]
        torch.testing.assert_close((w * a).sum(-1), torch.zeros(4), atol=1e-6, rtol=0)  # 按 π_old 加权和为 0
        # 第 1 行：Q = (0.2, 0.0)，π̃ = (2/3, 1/3)，基线 0.1333，Â/0.1 = (0.667, −1.333)；失败的候选权重为 0
        torch.testing.assert_close(a[1], torch.tensor([2 / 3, -4 / 3, 0.0]), atol=1e-5, rtol=0)
        self.assertEqual(float(w[1, 2]), 0.0)
        torch.testing.assert_close(b["roll_logp_old"][1, :2], torch.log(torch.tensor([0.6, 0.3])))

    def test_branch_loss_moves_toward_best_candidate(self):
        from mjselfplay.ppo import ppo_loss  # noqa: PLC0415

        B = 8
        mask = torch.zeros(B, 46, dtype=torch.bool)
        mask[:, :3] = True
        shared = torch.zeros(1, 46, requires_grad=True)
        lp0 = float(np.log(1 / 3))
        b = {"mask": mask, "action": torch.zeros(B, dtype=torch.long), "logp_old": torch.full((B,), lp0),
             "logits_ref": torch.zeros(B, 46).masked_fill(~mask, -1e9),
             "pg_keep": torch.zeros(B, dtype=torch.bool),  # 只看推演项
             "roll_mask": torch.ones(B, dtype=torch.bool), "roll_cand": torch.tensor([[0, 1, 2]] * B),
             "roll_adv": torch.tensor([[-1.0, 2.0, -1.0]] * B), "roll_w": torch.full((B, 3), 1 / 3),
             "roll_logp_old": torch.full((B, 3), lp0)}
        opt = torch.optim.SGD([shared], lr=1.0)
        for _ in range(10):
            loss, stats = ppo_loss(shared.expand(B, 46).masked_fill(~mask, -1e9), b, torch.ones(B), temperature=1.0,
                                   clip=0.2, kl_coef=0.0, ent_coef=0.0)
            self.assertTrue(torch.isfinite(loss))
            opt.zero_grad()
            loss.backward()
            opt.step()
        p = torch.softmax(shared.detach()[0, :3], -1)
        self.assertGreater(float(p[1]), 0.38)  # 往推演最好的候选移动
        self.assertLess(float(p[1]), 0.6)  # 截断：推不远
        self.assertTrue(torch.isfinite(shared.grad).all())


class LeagueTest(unittest.TestCase):
    def test_eval_only_never_sampled(self):
        lg = League([OpponentSpec("a", "mortal", "x", 1.0), OpponentSpec("held", "mortal", "y", 5.0, eval_only=True)],
                    snapshot_weight=0.5, self_weight=0.2)
        lg.add_snapshot(Path("s1.pt"))
        names = {o.name for o in lg.sample(random.Random(0), 500)}
        self.assertEqual(names, {"a", "snapshot:s1", "self"})
        self.assertEqual([o.name for o in lg.eval_opponents()], ["held"])

    def test_snapshots_bounded(self):
        lg = League([OpponentSpec("a", "mortal", "x")], keep_snapshots=2)
        for i in range(5):
            lg.add_snapshot(Path(f"s{i}.pt"))
        self.assertEqual([Path(s).stem for s in lg.snapshots], ["s3", "s4"])


class NearGreedyTest(unittest.TestCase):
    def test_epsilon_mixes_argmax_with_samples(self):
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        from mjselfplay.engines import _EngineBase  # noqa: PLC0415

        class Fixed(_EngineBase):
            def _logits(self, obs, masks):
                return torch.tensor([[2.0, 1.0, 0.0] + [0.0] * 43]).repeat(len(obs), 1)

        eng = Fixed("t", torch.device("cpu"), temperature=1.0, amp=False, epsilon=0.05)
        n = 20000
        mask = np.zeros(46, dtype=bool)
        mask[:3] = True
        actions, logp, _, greedy = eng.react_batch([np.zeros((1012, 34), np.float32)] * n, [mask] * n, None)
        share = np.mean(np.asarray(actions) == 0)
        soft = np.exp([2.0, 1.0, 0.0]) / np.exp([2.0, 1.0, 0.0]).sum()
        self.assertAlmostEqual(share, 0.95 + 0.05 * soft[0], delta=0.01)
        self.assertEqual(set(actions), {0, 1, 2})
        self.assertAlmostEqual(float(np.exp(logp[0]).sum()), 1.0, places=5)
        self.assertEqual(sum(greedy), int((np.asarray(actions) == 0).sum()))

    def test_style_counts_open_hand(self):
        import gzip  # noqa: PLC0415
        import json  # noqa: PLC0415
        import tempfile  # noqa: PLC0415

        from mjselfplay.style import seat_style, summarize_style  # noqa: PLC0415

        ev = [{"type": "start_kyoku"}, {"type": "pon", "actor": 1}, {"type": "hora", "actor": 2, "target": 1,
              "deltas": [0, -3900, 3900, 0]}, {"type": "end_kyoku"},
              {"type": "start_kyoku"}, {"type": "reach_accepted", "actor": 1},
              {"type": "hora", "actor": 1, "target": 1, "deltas": [-1300, 4900, -1300, -2300]}, {"type": "end_kyoku"}]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "g.json.gz"
            with gzip.open(p, "wt", encoding="utf-8") as f:
                f.write("\n".join(json.dumps(e) for e in ev))
            st = summarize_style(seat_style(p, 1))
        self.assertEqual(st["rounds"], 2)
        self.assertEqual((st["call"], st["win"], st["deal_in"], st["riichi"]), (0.5, 0.5, 0.5, 0.5))
        self.assertEqual((st["open"]["deal_in"], st["open"]["delta"]), (1.0, -3900))
        self.assertEqual((st["closed"]["win"], st["closed"]["delta"]), (1.0, 4900))


class RolloutHelpersTest(unittest.TestCase):
    def test_split_seeds(self):
        from mjselfplay.rollout import split_seeds  # noqa: PLC0415

        self.assertEqual(split_seeds(10, 7, 3), [(10, 3), (13, 2), (15, 2)])
        self.assertEqual(split_seeds(0, 2, 5), [(0, 1), (1, 1)])  # 份数多于种子数时每份一个
        self.assertEqual(split_seeds(5, 4, 1), [(5, 4)])

    def test_run_slots_keeps_order_and_slot_ownership(self):
        import threading  # noqa: PLC0415
        import time  # noqa: PLC0415

        from mjselfplay.rollout import run_slots  # noqa: PLC0415

        owner, busy = {}, set()

        def fn(task, slot):
            self.assertNotIn(slot, busy)  # 同一个 slot 不会被两个线程同时用
            busy.add(slot)
            owner.setdefault(slot, threading.get_ident())
            self.assertEqual(owner[slot], threading.get_ident())
            time.sleep(0.01 * (task % 3))
            busy.discard(slot)
            return task * 10

        self.assertEqual(run_slots(list(range(9)), 3, fn), [t * 10 for t in range(9)])
        self.assertEqual(len(owner), 3)

    def test_run_slots_raises(self):
        from mjselfplay.rollout import run_slots  # noqa: PLC0415

        def fn(task, slot):
            if task == 2:
                raise ValueError("boom")
            return task

        with self.assertRaises(ValueError):
            run_slots(list(range(5)), 2, fn)


class KanSelectRowTest(unittest.TestCase):
    def test_flag_row_matches_label(self):
        """v4 观测第 870 行整行为 1 ⇔ 杠选牌阶段（出牌模型对局时据此得到 kan_select）。"""
        from mjselfplay.engines import KAN_SELECT_ROW  # noqa: PLC0415

        sys.path.insert(0, str(REPO / "utils" / "value" / "tests"))
        try:
            from test_value import real_games  # noqa: PLC0415
        except (ImportError, OSError):  # test_value 导入时就读预处理数据，数据不全时是 FileNotFoundError
            self.skipTest("没有 value 测试数据")
        from mjvalue import load_ext  # noqa: PLC0415

        games = real_games(40)
        if not games:
            self.skipTest("没有预处理数据")
        ext = load_ext()
        flags, labels = [], []
        for ref, text in games:
            d = ext.process_game(text, ref, 0, 0, True)
            o = d["obs_f16_bits"].view(np.float16)
            flags.append(o[:, KAN_SELECT_ROW].min(axis=1) > 0.5)
            labels.append(d["kan_select"].astype(bool))
        np.testing.assert_array_equal(np.concatenate(flags), np.concatenate(labels))


@unittest.skipUnless(torch.cuda.is_available(), "需要 GPU")
class GraphTest(unittest.TestCase):
    """CUDA Graph 前向与直接前向一致。两张卡时几个线程分在两张卡上同时第一次录制
    （rl_v5 在 3090 上录制失效的情形：录制流建在另一张卡上）。"""

    @staticmethod
    def _run(device: torch.device, seed: int):
        from mjselfplay.engines import PolicyEngine  # noqa: PLC0415

        torch.manual_seed(seed)
        eng = PolicyEngine(PolicyModel(PolicyConfig(**TINY_POLICY)), device, name=f"g{seed}", temperature=0.0,
                           amp=False)
        rng = np.random.default_rng(seed)
        for n in (5, 40, 9, 300):
            obs = list(rng.random((n, 1012, 34), dtype=np.float32))
            masks = list(rng.random((n, 46)) < 0.5)
            for m in masks:
                m[rng.integers(46)] = True
            with torch.cuda.stream(eng.stream):
                got, mask_t = eng.graphed(obs, masks)
                obs_t = torch.as_tensor(np.stack(obs), device=device)
                with torch.inference_mode():
                    ref = eng._logits(obs_t, mask_t).float()
                # 在引擎的流上拷回 CPU：ref 是这个流上异步算的，出了 with 块在默认流上读，默认流不等它算完
                # （池里的流都是非阻塞的），会读到没算完的显存。7d787a1 在 4080 上这两项测试就是这样失败的
                got, ref, keep = got.cpu(), ref.cpu(), mask_t.cpu()
            torch.testing.assert_close(got[keep], ref[keep], rtol=1e-3, atol=1e-3)
        return sorted(eng.graphed.graphs)

    @patch.dict("os.environ", {"MJ_GRAPH_FIXED_BATCH": "64"})
    def test_fixed_graph_matches_eager(self):
        self.assertEqual(self._run(torch.device("cuda:0"), 0), [64])

    @patch.dict("os.environ", {"MJ_GRAPH_FIXED_BATCH": "0"})
    def test_graph_matches_eager(self):
        for i in range(torch.cuda.device_count()):
            self.assertEqual(self._run(torch.device(f"cuda:{i}"), i), [8, 16, 64, 512])

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "需要两张卡")
    def test_threads_on_two_devices(self):
        from mjselfplay.rollout import run_slots  # noqa: PLC0415

        devices = [torch.device(f"cuda:{k % 2}") for k in range(4)]
        res = list(run_slots(list(range(8)), 4, lambda seed, slot: self._run(devices[slot], seed)))
        self.assertEqual(len(res), 8)

    def test_capture_stream_is_exclusive(self):
        """录制流是默认优先级（高优先级的图重放会抢占重训的内核，3090 整卡卡死），引擎用的 side_stream
        再取多少个（池里每张卡 32 个，轮流分）也拿不到它。"""
        from mjselfplay.engines import PolicyEngine, capture_stream, side_stream  # noqa: PLC0415

        for i in range(torch.cuda.device_count()):
            d = torch.device(f"cuda:{i}")
            cap = capture_stream(d)
            self.assertEqual(cap.priority, 0)
            self.assertIs(capture_stream(d), cap)
            self.assertNotIn(cap.cuda_stream, {side_stream(d).cuda_stream for _ in range(100)})
            eng = PolicyEngine(PolicyModel(PolicyConfig(**TINY_POLICY)), d, name="s", temperature=0.0, amp=False)
            self.assertNotEqual(eng.stream.cuda_stream, cap.cuda_stream)

    @patch.dict("os.environ", {"MJ_GRAPH_FIXED_BATCH": "0"})
    def test_replay_while_capturing(self):
        """一个线程不停重放，同时另一个线程录 40 张新图（多于流池的 32 个）：rl_v5 第 2 次迭代出错的情形。"""
        import threading  # noqa: PLC0415

        from mjselfplay.engines import PolicyEngine  # noqa: PLC0415

        d = torch.device("cuda:0")
        rng = np.random.default_rng(0)

        def engine(k):
            torch.manual_seed(k)
            return PolicyEngine(PolicyModel(PolicyConfig(**TINY_POLICY)), d, name=f"s{k}", temperature=0.0, amp=False)

        def batch(n):
            return list(rng.random((n, 1012, 34), dtype=np.float32)), list(np.ones((n, 46), dtype=bool))

        player, (obs, masks) = engine(0), batch(5)
        player.react_batch(obs, masks, None)  # 先录好，之后这个线程只重放
        stop, errors, replays = threading.Event(), [], [0]

        def replay():
            try:
                while not stop.is_set():
                    player.react_batch(obs, masks, None)
                    replays[0] += 1
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        t = threading.Thread(target=replay, daemon=True)
        t.start()
        try:
            for k in range(1, 6):
                eng = engine(k)
                for n in (5, 9, 20, 40, 100, 200, 400, 900):
                    eng.react_batch(*batch(n), None)
                self.assertEqual(len(eng.graphed.graphs), 8)
                del eng
        finally:
            stop.set()
            t.join()
        self.assertEqual(errors, [])
        self.assertGreater(replays[0], 0)


class RobustnessTest(unittest.TestCase):
    """长时间训练里的两道保险：卡死看门狗退出进程，场况模型重训显存不足时重试 / 跳过。"""

    def test_hang_exit(self):
        """hang_exit：超时后写栈并退出（退出码 1），主线程卡在哪里都一样（rl_v5 3090 卡在 CUDA 同步里 4 小时）。"""
        import subprocess  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmp:
            code = ("import sys, time; sys.path.insert(0, sys.argv[1]); from mjselfplay import trace; "
                    "t = trace.install(sys.argv[2], hang_minutes=0.02, hang_exit=True); t.heartbeat(); time.sleep(30)")
            r = subprocess.run([sys.executable, "-c", code, str(ROOT), tmp], timeout=25, capture_output=True)
            self.assertEqual(r.returncode, 1, r.stderr.decode(errors="replace")[-500:])
            log = (Path(tmp) / "trace" / "faulthandler.log").read_text(encoding="utf-8", errors="replace")
            self.assertIn("Timeout", log)
            self.assertIn("<module>", log)  # 写出了主线程卡住时的栈

    def test_critic_oom_retry_and_skip(self):
        from mjselfplay.critic import OnlineCritics  # noqa: PLC0415

        crit = OnlineCritics.__new__(OnlineCritics)
        crit.device = torch.device("cpu")
        crit.vg, crit.vh = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        crit.oom = {"retried": 0, "skipped": 0}
        calls = []

        def flaky(fail_times):
            def update(c, acc, tag):
                calls.append(tag)
                if len(calls) <= fail_times:
                    raise torch.OutOfMemoryError("CUDA out of memory (test)")
            return update

        crit._update = flaky(1)
        crit._step({}, {}, "a")
        self.assertEqual((len(calls), crit.oom), (2, {"retried": 1, "skipped": 0}))
        calls.clear()
        crit._update = flaky(5)
        crit._step({}, {}, "b")
        self.assertEqual((len(calls), crit.oom), (2, {"retried": 1, "skipped": 1}))
        calls.clear()
        crit._update = flaky(0)
        crit._step({}, {}, "c")
        self.assertEqual((len(calls), crit.oom), (1, {"retried": 1, "skipped": 1}))


def _save_tiny_models(d: Path):
    torch.manual_seed(0)
    pol = PolicyModel(PolicyConfig(**TINY_POLICY))
    torch.save({"model": pol.state_dict(), "config": pol.cfg.to_dict(), "kind": "policy_bc"}, d / "pi0.pt")
    vg = ValueModel(ValueConfig(arch="b1", oracle_rows=51, glob_dim=10, grp_prior=True, **TINY_VALUE))
    torch.save({"model": vg.state_dict(), "config": vg.cfg.to_dict(), "kind": "global_vg"}, d / "vg.pt")
    vh = ValueModel(ValueConfig(arch="b1", glob_dim=10, grp_prior=True, belief_head=True, **TINY_VALUE))
    with torch.no_grad():  # 让 Q_h 偏离 V_h，skill 优势不全为 0
        vh.q_head.weight.normal_(std=0.3)
    torch.save({"model": vh.state_dict(), "config": vh.cfg.to_dict(), "kind": "selfview_vh"}, d / "vh.pt")


@unittest.skipIf(not (have_libriichi() and GRP_MODEL.exists()), "需要 libriichi 与冻结 GRP")
class EndToEndTest(unittest.TestCase):
    def test_one_iteration(self):
        from mjselfplay import train_rl  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _save_tiny_models(tmp)
            cfg = {
                "models": {"policy_init": str(tmp / "pi0.pt"), "vg": str(tmp / "vg.pt"), "vh": str(tmp / "vh.pt"),
                           "grp": str(GRP_MODEL)},
                "league": {"opponents": [{"name": "pi0", "kind": "policy", "path": str(tmp / "pi0.pt"), "weight": 1.0,
                                          "temperature": 1.0},
                                         {"name": "held_out", "kind": "policy", "path": str(tmp / "pi0.pt"),
                                          "eval_only": True}],
                           "snapshot_weight": 0.0, "self_weight": 1.0},
                "rollout": {"seeds_per_iter": 2, "opponents_per_iter": 2},
                "ppo": {"minibatch": 256, "epochs": 1},
                "schedule": {"iterations": 2, "snapshot_every": 1, "eval_every": 2, "eval_seeds": 2, "eval_block": 1},
                "critic": {"human_fraction": 0.0},
            }
            small = REPO / "utils" / "value" / "data_small"
            if (small / "labels_v2.npz").exists():  # 人类轨迹缓存：用小样本数据建一个很小的
                from mjselfplay import human_replay  # noqa: PLC0415

                human_replay.main(["build", "--data", str(small), "--out", str(tmp / "human"), "--games", "20",
                                   "--shard-samples", "200", "--threads", "4"])
                cfg["critic"] = {"human_dir": str(tmp / "human"), "human_fraction": 0.25, "pool_shards": 2, "batch": 128}
            (tmp / "rl.json").write_text(json.dumps(cfg), encoding="utf-8")
            train_rl.main(["--config", str(tmp / "rl.json"), "--out-dir", str(tmp / "run")])
            rec = json.loads((tmp / "run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            self.assertGreater(rec["samples"], 100)
            self.assertTrue(np.isfinite(rec["kl_ref"]) and np.isfinite(rec["adv_raw_std"]))
            self.assertEqual(rec["eval"]["held_out"]["games"], 8)
            self.assertTrue((tmp / "run" / "snapshots" / "it00001.pt").exists())
            self.assertTrue((tmp / "run" / "critics" / "vg_it00001.pt").exists())
            self.assertTrue((tmp / "run" / "critics_last.pt").exists())
            self.assertIn("selfplay", rec["critic"])  # 第二次迭代同步到了第一次的重训
            self.assertTrue(np.isfinite(rec["align"]["vg"]["end_gap"]) and 0.0 <= rec["play"]["win"] <= 1.0)
            self.assertFalse((tmp / "run" / "logs").exists(), "训练牌谱用完即删")
            # 阶段时间点按先后递增，与资源采样对齐后能汇总
            ph = rec["phases"]
            marks = [ph[k] for k in resmon.PHASE_ORDER if k in ph] + [ph["end"]]
            self.assertEqual(marks, sorted(marks))
            self.assertEqual(sum(p["games"] for p in rec["plays"]), rec["games"])
            fake = [{"t": t, "cpu_pct": 50.0, "cpu_cores": [50.0] * 4, "proc_cores": 2.0, "threads_busy50": 2,
                     "proc_rss_gb": 1.0, "mem_available_gb": 10.0, "swap_used_gb": 0.0, "disk_read_mbs": 0.0,
                     "gpus": [{"utilization.gpu": 30.0, "memory.used": 2048.0}]}
                    for t in np.linspace(ph["play"], ph["end"], 50)]
            text = resmon.summarize([rec], fake)
            self.assertIn("对局", text)
            self.assertIn("PPO", text)
            self.assertEqual({p["slot"] for p in rec["plays"]}, {0, 1})  # 两个对手在两个线程里同时对局

    def test_branch_iteration(self):
        """带分叉推演的两次迭代（rl_v3 的路径）：真实 libriichi 牌谱 → KyokuSim 推演 → 推演项 → PPO，权重 EMA 与按段续训。"""
        from mjselfplay import train_rl  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _save_tiny_models(tmp)
            cfg = {
                "models": {"policy_init": str(tmp / "pi0.pt"), "vg": str(tmp / "vg.pt"), "vh": str(tmp / "vh.pt"),
                           "grp": str(GRP_MODEL)},
                "league": {"opponents": [{"name": "pi0", "kind": "policy", "path": str(tmp / "pi0.pt"), "weight": 1.0,
                                          "temperature": 1.0, "epsilon": 0.05}],
                           "snapshot_weight": 0.0, "self_weight": 1.0, "self_epsilon": 0.05},
                "rollout": {"seeds_per_iter": 2, "opponents_per_iter": 2},
                "ppo": {"minibatch": 256, "epochs": 1, "ema_decay": 0.5},
                "schedule": {"iterations": 3, "snapshot_every": 1, "eval_every": 1000},
                "branch": {"enabled": True, "k": 2, "budget_jobs": 400, "max_seconds": 120, "threads_per_device": 2,
                           "jobs_per_call": 128},
                "critic": {"refresh": False},
            }
            (tmp / "rl.json").write_text(json.dumps(cfg), encoding="utf-8")
            train_rl.main(["--config", str(tmp / "rl.json"), "--out-dir", str(tmp / "run"), "--max-iters", "1"])
            train_rl.main(["--config", str(tmp / "rl.json"), "--out-dir", str(tmp / "run"), "--resume", "--max-iters", "1"])
            recs = [json.loads(x) for x in (tmp / "run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["iteration"] for r in recs], [1, 2])
            for rec in recs:
                br = rec["branch"]
                self.assertGreater(br["positions"], 0)
                self.assertEqual(br["errors"], 0, br.get("error_examples"))
                self.assertLessEqual(br["jobs"], 400)
                self.assertTrue(np.isfinite(rec["branch_obj"]) and np.isfinite(rec["kl_ref"]))
                self.assertLess(br["pg_frac"], 1.0)
            ck = torch.load(tmp / "run" / "last.pt", map_location="cpu", weights_only=False)
            self.assertEqual(ck["iteration"], 2)
            self.assertIn("ema", ck)
            ema = torch.load(tmp / "run" / "ema_last.pt", map_location="cpu", weights_only=False)
            self.assertEqual(ema["iteration"], 2)
            self.assertTrue((tmp / "run" / "snapshots" / "it00002_ema.pt").exists())
            self.assertFalse((tmp / "run" / "DONE").exists())  # 还没到 schedule.iterations

    def test_self_play_seats(self):
        """纯自对弈每局取一个座位：第 i 局取座位 i，每副牌山四个座位各一次。"""
        from mjselfplay.engines import PolicyEngine  # noqa: PLC0415
        from mjselfplay.rollout import play  # noqa: PLC0415

        torch.manual_seed(0)
        eng = PolicyEngine(PolicyModel(PolicyConfig(**TINY_POLICY)), torch.device("cpu"), name="tiny")
        with tempfile.TemporaryDirectory() as tmp:
            logs, rank = play(eng, None, seed_start=3, seed_count=1, key=1, log_dir=Path(tmp) / "g", self_play=True,
                              self_play_seats=1)
            self.assertEqual([g.learner_seats for g in logs], [[0], [1], [2], [3]])


class AccumTest(unittest.TestCase):
    """rl_v4：梯度累积与梯度噪声尺度。"""

    def test_noise_scale_recovers_known_values(self):
        from mjselfplay.train_rl import noise_scale  # noqa: PLC0415

        rng = np.random.default_rng(0)
        d, sigma2, b_small, n_small = 2000, 4.0, 64, 16
        g = rng.normal(size=d) * 0.05  # |G|² ≈ 5
        smalls, bigs = [], []
        for _ in range(400):
            # 小批平均梯度的噪声方差 = Σ / B；有效批是 n_small 个小批的平均
            parts = g + rng.normal(size=(n_small, d)) * np.sqrt(sigma2 / b_small)
            smalls.append(float((parts ** 2).sum(1).mean()))
            bigs.append(float((parts.mean(0) ** 2).sum()))
        g2, tr = noise_scale(float(np.mean(smalls)), b_small, float(np.mean(bigs)), b_small * n_small)
        self.assertAlmostEqual(g2 / float((g ** 2).sum()), 1.0, delta=0.1)
        self.assertAlmostEqual(tr / (sigma2 * d), 1.0, delta=0.05)

    @unittest.skipIf(not (have_libriichi() and GRP_MODEL.exists()), "需要 libriichi 与冻结 GRP")
    def test_rl_v4_iteration(self):
        """rl_v4 的路径：GAE 覆盖不确定局面、推演过的局面两项各半、梯度累积 + 噪声尺度、诊断文件、截止时刻。"""
        import time  # noqa: PLC0415

        from mjselfplay import train_rl  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _save_tiny_models(tmp)
            cfg = {
                "models": {"policy_init": str(tmp / "pi0.pt"), "vg": str(tmp / "vg.pt"), "vh": str(tmp / "vh.pt"),
                           "grp": str(GRP_MODEL)},
                "league": {"opponents": [{"name": "pi0", "kind": "policy", "path": str(tmp / "pi0.pt"), "weight": 1.0,
                                          "temperature": 1.0, "epsilon": 0.05}],
                           "snapshot_weight": 0.0, "self_weight": 1.0, "self_epsilon": 0.05},
                "rollout": {"seeds_per_iter": 2, "opponents_per_iter": 2},
                "ppo": {"minibatch": 64, "accum": 4, "epochs": 1, "ema_decay": 0.99},
                "schedule": {"iterations": 5, "snapshot_every": 1, "eval_every": 1000, "memory_every": 1},
                "branch": {"enabled": True, "k": 2, "budget_jobs": 300, "max_seconds": 120, "threads_per_device": 2,
                           "jobs_per_call": 128, "gae_on_uncertain": True, "gae_weight_on_rolled": 0.5, "weight": 0.5},
                "critic": {"refresh": False},
            }
            (tmp / "rl.json").write_text(json.dumps(cfg), encoding="utf-8")
            # 截止时刻已过：跑完第一次迭代就停
            train_rl.main(["--config", str(tmp / "rl.json"), "--out-dir", str(tmp / "run"), "--deadline", str(time.time())])
            rec = json.loads((tmp / "run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            self.assertEqual(rec["iteration"], 1)
            br, gn = rec["branch"], rec["grad_noise"]
            self.assertGreater(br["positions"], 0)
            # 推演过的局面 PPO 项权重 0.5，其余 1：比例介于两者之间
            self.assertGreater(br["pg_frac"], 0.5)
            self.assertLess(br["pg_frac"], 1.0)
            self.assertGreaterEqual(gn["steps"], 1)
            self.assertTrue(np.isfinite(gn["g_small_sq"]) and gn["g_big_sq"] > 0)
            self.assertLess(gn["b_small"], gn["b_big"])
            self.assertTrue(np.isfinite(rec["kl_ref"]))
            self.assertIn("ppo", rec["phase_rss_gb"])
            for name in ("faulthandler.log", "spans_summary.json", "memory.jsonl", "stacks.json"):
                self.assertTrue((tmp / "run" / "trace" / name).exists(), name)
            spans = json.loads((tmp / "run" / "trace" / "spans_summary.json").read_text(encoding="utf-8"))
            for name in ("ppo", "encode_logs", "branch.run", "branch.sim_run", "play.py_vs_py"):
                self.assertIn(name, spans)

    def test_accum_matches_full_batch_gradient(self):
        """每个小批除以整个有效批的点数后累加 = 整批一次算的梯度（ppo_loss 的 denom 约定）。"""
        from mjselfplay.ppo import ppo_loss  # noqa: PLC0415

        torch.manual_seed(0)
        B = 32
        mask = torch.zeros(B, 46, dtype=torch.bool)
        mask[:, :4] = True
        mask[0] = False
        mask[0, 0] = True  # 只有一个合法动作：不计
        w = torch.randn(46, 46, requires_grad=True)
        x = torch.randn(B, 46)
        b = {"mask": mask, "action": torch.randint(0, 4, (B,)) * mask[:, 3].long(), "logp_old": torch.full((B,), -1.4),
             "logits_ref": torch.zeros(B, 46).masked_fill(~mask, -1e9), "pg_w": torch.rand(B)}
        adv = torch.randn(B)

        def loss_of(idx, denom):
            logits = (x[idx] @ w).masked_fill(~mask[idx], -1e9)
            sub = {k: v[idx] for k, v in b.items()}
            return ppo_loss(logits, sub, adv[idx], temperature=1.0, clip=0.2, kl_coef=0.05, ent_coef=0.0, denom=denom)[0]

        keep = (mask.sum(-1) > 1).float()
        full = torch.autograd.grad(loss_of(torch.arange(B), keep.sum()), w)[0]
        acc = torch.zeros_like(w)
        for s in range(0, B, 8):
            idx = torch.arange(s, s + 8)
            acc += torch.autograd.grad(loss_of(idx, keep.sum()), w)[0]
        torch.testing.assert_close(acc, full, atol=1e-5, rtol=1e-4)


class SplitTest(unittest.TestCase):
    """rl_v5：分项梯度诊断、GAE 与推演的按动作比较、高风险选局面、人类分片上限、rl_v5b 的一次迭代。"""

    @staticmethod
    def _toy(n=200, seed=0):
        torch.manual_seed(seed)

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(34, 46)

            def forward(self, obs, mask, ks):
                return self.lin(obs[:, 0, :]).masked_fill(~mask, -1e9)

        mask = torch.zeros(n, 46, dtype=torch.bool)
        mask[:, :5] = True
        action = torch.randint(0, 5, (n,))
        b = {"obs": torch.randn(n, 1012, 34), "mask": mask, "kan_select": torch.zeros(n, dtype=torch.bool),
             "action": action, "roll_mask": torch.ones(n, dtype=torch.bool)}
        return M(), b

    @staticmethod
    def _take(b, idx, device=None):
        return {k: v[idx] for k, v in b.items()}

    def test_split_identical_terms(self):
        """推演项构造成与 GAE 项完全相同（唯一候选 = 实际动作、权重 1、优势相同）：两项的点积、交叉项都相等，余弦为 1。"""
        from mjselfplay.ppo import split_pg_gradients, summarize_split  # noqa: PLC0415

        model, b = self._toy()
        n = len(b["action"])
        adv = torch.where(b["action"] == 0, 1.0, -0.25) + 0.1 * torch.randn(n)  # 方向一致：|G|² 远大于噪声
        b["roll_cand"] = torch.stack([b["action"], torch.zeros_like(b["action"])], 1)
        b["roll_w"] = torch.tensor([[1.0, 0.0]]).repeat(n, 1)
        b["roll_adv"] = torch.stack([adv, torch.zeros(n)], 1)
        r = split_pg_gradients(model, b, adv, torch.arange(n), temperature=1.0, minibatch=64, take=self._take,
                               generator=torch.Generator().manual_seed(0))
        self.assertEqual(r["n_half"], n // 2)
        for k in ("roll_ab", "cross"):
            self.assertAlmostEqual(r[k] / r["gae_ab"], 1.0, places=4)
        for k in ("roll_sq", "same_half_cross"):
            self.assertAlmostEqual(r[k] / r["gae_sq"], 1.0, places=4)
        s = summarize_split([r, r])
        self.assertAlmostEqual(s["cos"], 1.0, places=4)
        self.assertEqual(split_pg_gradients(model, b, adv, torch.arange(10), temperature=1.0, minibatch=64, take=self._take), {})

    def test_summarize_split(self):
        from mjselfplay.ppo import summarize_split  # noqa: PLC0415

        recs = [{"n_half": 100, "gae_ab": 4.0, "gae_sq": 5.0, "roll_ab": 1.0, "roll_sq": 3.0, "cross": 1.0, "same_half_cross": 0.0},
                {"n_half": 300, "gae_ab": 4.0, "gae_sq": 4.5, "roll_ab": 1.0, "roll_sq": 2.0, "cross": 1.0, "same_half_cross": 0.0}]
        s = summarize_split(recs + [{}])
        self.assertEqual(s["iterations"], 2)
        self.assertAlmostEqual(s["gae"]["trace_sigma"], (1.0 * 100 + 0.5 * 300) / 2)
        self.assertAlmostEqual(s["roll"]["trace_sigma"], (2.0 * 100 + 1.0 * 300) / 2)
        self.assertAlmostEqual(s["gae"]["b_simple"], 125.0 / 4.0)
        self.assertAlmostEqual(s["cos"], 0.5)

    def test_compare_gae_by_action(self):
        from mjselfplay.branch import compare_gae, summarize_compare  # noqa: PLC0415

        # 4 个推演过的局面：动作 37（立直）×2、45（跳过）×1、第 4 个的实际动作不在候选里（不计）；第 5 个没推演
        b = {"roll_mask": torch.tensor([True, True, True, True, False]),
             "action": torch.tensor([37, 37, 45, 3, 37]),
             "roll_cand": torch.tensor([[37, 5], [5, 37], [45, 38], [5, 6], [37, 5]]),
             "roll_w": torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3], [0.5, 0.5], [0.6, 0.4]]),
             "roll_adv": torch.tensor([[1.0, -1.5], [0.4, -0.4], [0.2, -0.5], [0.0, 0.0], [9.0, 9.0]])}
        raw = torch.tensor([0.3, 0.0, 0.05, 0.0, 0.0])
        sums = compare_gae(b, raw, scale=0.1)
        self.assertEqual(set(sums), {"riichi", "pass"})
        self.assertEqual(sums["riichi"]["n"], 2)
        # 立直：推演优势 (1.0, −0.4) × 0.1 = (0.1, −0.04)，GAE (0.3, 0.0)，差 (0.2, 0.04)
        self.assertAlmostEqual(sums["riichi"]["r"], 0.06, places=6)
        self.assertAlmostEqual(sums["riichi"]["d"], 0.24, places=6)
        self.assertAlmostEqual(sums["pass"]["d"], 0.05 - 0.02, places=6)
        s = summarize_compare(sums)
        self.assertAlmostEqual(s["riichi"]["diff"], 0.12, places=6)
        self.assertAlmostEqual(s["riichi"]["diff_se"], 0.08, places=6)  # 差的样本标准差 0.1131 / √2
        self.assertNotIn("pass", s)  # 只有 1 个样本：不算
        self.assertEqual(compare_gae({"action": torch.zeros(2)}, raw, 0.1), {})

    def test_stakes_selection(self):
        from mjselfplay.branch import DEFAULT_BRANCH, select_positions  # noqa: PLC0415

        n = 6
        b = {"top_p": torch.tensor([[0.6, 0.3, 0.1]] * n), "top_a": torch.tensor([[1, 2, 3]] * n),
             "mask": torch.ones(n, 46, dtype=torch.bool),
             "at_turn": torch.tensor([3, 14, 13, 15, 5, 12]), "shanten": torch.tensor([1, 0, 3, 1, 0, 2])}
        # 第 1、3 行是高风险（≥12 巡、向听 ≤ 1）；预算只够一个局面（3 候选 × k=2 = 6 次）
        cfg = dict(DEFAULT_BRANCH, k=2, budget_jobs=6, weighting="stakes", stakes_boost=1e6)
        for seed in range(10):
            sel = select_positions(b, cfg, np.random.default_rng(seed))
            self.assertEqual(sel["n_stakes"], 2)
            self.assertIn(sel["rows"].tolist(), ([1], [3]))
        with self.assertRaises(ValueError):
            select_positions(b, dict(cfg, weighting="oracle"), np.random.default_rng(0))

    def test_human_replay_max_shards(self):
        from mjselfplay.human_replay import HumanReplay  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmp:
            for i in range(3):
                torch.save({"step": torch.tensor([0, 1, 2, 0, 1])}, Path(tmp) / f"shard_{i:05d}.pt")
            hr = HumanReplay(Path(tmp), pool_shards=4, seed=0, max_shards=2)
            self.assertEqual([f.name for f in hr.files], ["shard_00000.pt", "shard_00001.pt"])
            self.assertEqual(len(HumanReplay(Path(tmp), pool_shards=1, seed=0).files), 3)
            with self.assertRaises(FileNotFoundError):
                HumanReplay(Path(tmp), pool_shards=1, seed=0, max_shards=5)

    @unittest.skipIf(not (have_libriichi() and GRP_MODEL.exists()), "需要 libriichi 与冻结 GRP")
    def test_rl_v5b_iteration(self):
        """rl_v5b 的路径：高风险加权选局面、推演时间占比上限、分项梯度诊断、GAE 与推演的按动作比较。"""
        import time  # noqa: PLC0415

        from mjselfplay import train_rl  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _save_tiny_models(tmp)
            cfg = {
                "models": {"policy_init": str(tmp / "pi0.pt"), "vg": str(tmp / "vg.pt"), "vh": str(tmp / "vh.pt"),
                           "grp": str(GRP_MODEL)},
                "league": {"opponents": [{"name": "pi0", "kind": "policy", "path": str(tmp / "pi0.pt"), "weight": 1.0,
                                          "temperature": 1.0, "epsilon": 0.05}],
                           "snapshot_weight": 0.0, "self_weight": 1.0, "self_epsilon": 0.05},
                "rollout": {"seeds_per_iter": 2, "opponents_per_iter": 2},
                "ppo": {"minibatch": 64, "accum": 4, "epochs": 1, "ema_decay": 0.98},
                "schedule": {"iterations": 5, "snapshot_every": 1, "eval_every": 1000, "memory_every": 1},
                "branch": {"enabled": True, "k": 2, "max_cands": 3, "budget_jobs": 800, "max_seconds": 300, "time_frac": 0.9,
                           "weighting": "stakes", "threads_per_device": 2, "jobs_per_call": 128, "gae_on_uncertain": True,
                           "gae_weight_on_rolled": 0.5, "weight": 0.5},
                "critic": {"refresh": False},
            }
            (tmp / "rl.json").write_text(json.dumps(cfg), encoding="utf-8")
            train_rl.main(["--config", str(tmp / "rl.json"), "--out-dir", str(tmp / "run"), "--deadline", str(time.time())])
            rec = json.loads((tmp / "run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            br, sp = rec["branch"], rec["split_grad"]
            self.assertGreater(br["positions"], 64)
            self.assertIsNotNone(br["stakes"])
            self.assertGreater(br["seconds_limit"], 0)
            self.assertGreater(sp["n_half"], 0)
            self.assertTrue(all(np.isfinite(sp[k]) for k in ("gae_ab", "roll_ab", "cross")))
            self.assertGreater(sp["gae_sq"], 0)
            self.assertTrue(br["vs_gae"])
            self.assertTrue(all(v["n"] > 0 for v in br["vs_gae"].values()))
            self.assertIn("malloc", json.loads((tmp / "run" / "trace" / "memory.jsonl").read_text(encoding="utf-8").splitlines()[-1]))
            spans = json.loads((tmp / "run" / "trace" / "spans_summary.json").read_text(encoding="utf-8"))
            self.assertIn("ppo.split_noise", spans)


class TraceTest(unittest.TestCase):
    def test_spans_stacks_memory(self):
        import threading  # noqa: PLC0415
        import time  # noqa: PLC0415

        from mjselfplay import trace  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmp:
            tr = trace.install(Path(tmp), stack_hz=50.0)
            self.assertIs(trace.current(), tr)

            def busy():
                with tr.span("worker.busy"):
                    t0 = time.time()
                    while time.time() - t0 < 0.4:
                        sum(range(1000))

            t = threading.Thread(target=busy, name="busy7")
            t.start()
            with tr.span("main.wait"):
                t.join()
            tr.heartbeat()
            rec = tr.memory(1)
            self.assertIn("python", rec)
            tr.close()
            self.assertIs(trace.current(), trace.NULL)
            d = Path(tmp) / "trace"
            spans = json.loads((d / "spans_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(spans["worker.busy"]["count"], 1)
            self.assertGreater(spans["worker.busy"]["cpu_per_wall"], 0.3)  # 在算
            self.assertLess(spans["main.wait"]["cpu_per_wall"], 0.3)  # 在等
            stacks = json.loads((d / "stacks.json").read_text(encoding="utf-8"))
            self.assertIn("busy7", stacks)
            self.assertTrue(any("busy" in x["where"] for x in stacks["busy7"]["top"]))
            self.assertTrue((d / "memory.jsonl").exists())

    def test_thread_group(self):
        self.assertEqual(resmon.thread_group("play12"), "play")
        self.assertEqual(resmon.thread_group("MainThread"), "MainThread")
        rows = {"ppo": [{"tids": {"11": 1.0, "99": 2.0}}, {"tids": {"11": 0.5}}]}
        text = "\n".join(resmon.thread_table(rows, {"play0": 11}))
        self.assertIn("play", text)
        self.assertIn("原生", text)


class ResmonTest(unittest.TestCase):
    def test_proc_parsers(self):
        cpu = resmon.parse_cpu_times("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 60 0 20 400 20 0 0 0 0 0\nintr 1\n")
        self.assertEqual(cpu["cpu"], (150, 1000))
        self.assertEqual(cpu["cpu0"], (80, 500))
        # 进程名带空格和括号
        stat = "1234 (python (x) 3) S 99 " + " ".join(["0"] * 9) + " 300 200 " + " ".join(["0"] * 8) + " 4096 0"
        self.assertEqual(resmon.parse_task_stat(stat), (99, 500, 4096))
        disk = ("   8       0 sda 10 0 100 0 5 0 40 0 0 0 0\n   8       1 sda1 10 0 100 0 5 0 40 0 0 0 0\n"
                " 259       0 nvme0n1 1 0 7 0 1 0 9 0 0 0 0\n 259       1 nvme0n1p1 1 0 7 0 1 0 9 0 0 0 0\n"
                "   7       0 loop0 1 0 1000 0 0 0 0 0 0 0 0\n")
        self.assertEqual(resmon.parse_diskstats(disk), (107, 49))
        gpus = resmon.parse_gpu_csv("0, 35, 10, 2048, 24576, 120.5, 1800, 60\n1, [N/A], 0, 10, 24576, 30, 210, 40\n")
        self.assertEqual(gpus[0]["utilization.gpu"], 35.0)
        self.assertIsNone(gpus[1]["utilization.gpu"])

    def test_phase_windows(self):
        rec = {"phases": {"play": 0.0, "encode": 10.0, "critic_sync": 12.0, "attach": 12.0, "ppo": 15.0, "end": 20.0}}
        self.assertEqual(resmon.phase_windows(rec), [("play", 0.0, 10.0), ("encode", 10.0, 12.0),
                                                    ("attach", 12.0, 15.0), ("ppo", 15.0, 20.0)])


if __name__ == "__main__":
    unittest.main()
