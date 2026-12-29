"""Reference tests for the four-GPU launch and optimizer paths."""
import copy
import importlib.util
import os
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "train"))
from mjselfplay.branch_process import partition_roots
from mjselfplay.ppo_inputs import PPOInputs, PPOReplicas
from mjselfplay.ppo import ppo_loss
from mjselfplay.train_league import deal_tasks, ppo_step, seatings
from mjselfplay.train_rl import configure_all_gpus, load_config_with_sections
from mjvalue.parallel import variant_devices


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


launch = load("scripts/run_4gpu.py")
options = load("tournament/sp_batch/worker_config.py")


class LaunchTest(unittest.TestCase):
    def test_device_mapping(self):
        parent = {"CUDA_VISIBLE_DEVICES": "7,5,3,1"}
        env = launch.environment(parent)
        self.assertEqual(parent["CUDA_VISIBLE_DEVICES"], env["CUDA_VISIBLE_DEVICES"])
        with patch.dict(os.environ, env):
            self.assertEqual(options.fleet_options()["gpus"], [0, 1, 2, 3])
        self.assertEqual(launch.environment({})["CUDA_VISIBLE_DEVICES"], "0,1,2,3")
        for mask in ("", "-1", "0,1", "0,0,1,2", "0,1,2,3,4", "0,1,2,"):
            with self.assertRaises(ValueError):
                launch.environment({"CUDA_VISIBLE_DEVICES": mask})
        with self.assertRaises(ValueError):
            launch.environment({"WORLD_SIZE": "4"})
        cuda = Mock()
        cuda.device_count.return_value = 2
        with self.assertRaisesRegex(RuntimeError, "found 2"):
            launch.check_devices(cuda)

    def test_a100_target_and_worker_counts(self):
        build = load("tournament/sp_batch/build.py")
        env = launch.environment({})
        self.assertEqual(build.detect_cuda_gencode(env["TORCH_CUDA_ARCH_LIST"]),
                         ["-gencode=arch=compute_80,code=sm_80"])
        for stage in ("grp", "vg", "sv"):
            self.assertIn("--nproc-per-node=4", launch.STAGES[stage])
        for stage in ("league", "situation", "rl", "tournament"):
            self.assertNotIn("torch.distributed.run", launch.STAGES[stage])
        self.assertIn("--all-gpus", launch.STAGES["rl"])
        self.assertIn("--parallel-ppo", launch.STAGES["league"])
        self.assertEqual(variant_devices(4, 1), [[0, 1, 2, 3]])
        self.assertEqual(variant_devices(4, 2), [[0, 2], [1, 3]])

    def test_allocation_failure_before_exec(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(torch.cuda, "device_count", return_value=1), \
                patch.object(os, "execv") as start, patch.object(os, "chdir") as change_dir:
            with self.assertRaises(SystemExit):
                launch.main(["league", "--target", "1", "--out", "runs/mini"])
            change_dir.assert_not_called()
            start.assert_not_called()

    def test_launch_plans(self):
        for stage, command in launch.STAGES.items():
            with self.subTest(stage=stage), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "4,5,6,7"}, clear=True), \
                    patch.object(launch, "check_devices"), patch.object(torch.distributed, "is_nccl_available", return_value=True), \
                    patch.object(os, "execv") as start, patch.object(os, "chdir") as change_dir:
                launch.main([stage, "--help"])
                change_dir.assert_called_once_with(ROOT / command[0])
                start.assert_called_once_with(sys.executable, [sys.executable, *command[1:], "--help"])
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "4,5,6,7")

    @torch.no_grad()
    def test_situation_root_alignment(self):
        net = load("utils/vh_v3/net.py").Net(blocks=1).eval()
        obs = torch.rand(11, 1012, 34)
        glob = torch.randn(11, 10)
        prior = torch.log_softmax(torch.randn(11, 24), -1)
        actions = torch.tensor([[1, 2], [2, -1], [3, 4]])
        ref = net(obs, glob, prior, actions, len(actions))
        parts = [net.base.encode(o, glob=g) for o, g in zip(obs.tensor_split(4), glob.tensor_split(4))]
        features = [torch.cat(values) for values in zip(*parts)]
        got = net.heads(*features, prior, actions, len(actions))
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)

    def test_tournament_routes(self):
        import types

        for folder in ("tournament/pool_elo", "tournament/round_robin", "tournament/round_robin/lines",
                       "explanation/v14_elo", "explanation/v14_elo/lines",
                       "explanation/v21_pool_elo", "explanation/v22_pool_elo150"):
            stub = Mock()
            modules = {"schedule": types.ModuleType("schedule"), "fleet": types.SimpleNamespace(Fleet=stub)}
            with self.subTest(folder=folder), patch.dict(os.environ, {"SPB_GPUS": "0,1,2,3", "SPB_THREADS": "3"}), \
                    patch.dict(sys.modules, modules), patch.object(sys, "path", list(sys.path)):
                runner = load(folder + "/run.py")
                runner.fleet(["demo"], "test")
                self.assertEqual(stub.call_args.kwargs["gpus"], [0, 1, 2, 3])
                self.assertIsNone(stub.call_args.kwargs["groups"])
                self.assertEqual(stub.call_args.kwargs["threads"], 3)

    def test_single_policy_settings(self):
        for filename in ("rl_default.json", "rl_threshold.json", "scoring/L0.json"):
            cfg = load_config_with_sections(ROOT / "train/configs" / filename, [])
            old = copy.deepcopy(cfg)
            configure_all_gpus(cfg, 4)
            self.assertEqual(cfg["rollout"]["play_devices"], [f"cuda:{i}" for i in range(4)])
            self.assertEqual(cfg["rollout"]["play_threads"], 4)
            for key in ("minibatch", "accum", "lr"):
                self.assertEqual(cfg["ppo"][key], old["ppo"][key])
            self.assertEqual(cfg["rollout"]["seeds_per_iter"], old["rollout"]["seeds_per_iter"])
            if cfg["branch"]["enabled"]:
                self.assertEqual(cfg["branch"]["process_device_weights"], [1.] * 4)
                self.assertTrue(cfg["branch"]["process_per_device"])

    def test_walls_and_branch_ids(self):
        for seats, limit in ((5, 625), (6, 1296), (5, 3), (6, 150)):
            quads = seatings(seats, random.Random(13))[:limit]
            tasks = deal_tasks(quads, 500, 4)
            self.assertEqual([i for i, _, _ in tasks], list(range(min(4, limit))))
            self.assertEqual([t for _, group, _ in tasks for t in group], quads)
            self.assertEqual([w for _, _, walls in tasks for w in walls], list(range(500, 500 + limit)))
            counts = [len(group) for _, group, _ in tasks]
            self.assertLessEqual(max(counts) - min(counts), 1)
        _, groups = partition_roots(np.ones((83, 2)), 4, 32, 4, [1.] * 4)
        self.assertTrue(all(len(ids) for ids in groups))
        np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(83))


class ToyPolicy(torch.nn.Linear):
    def forward(self, obs, mask, kan_select):
        return super().forward(obs).masked_fill(~mask, -1e9)


def minibatch(n):
    mask = torch.ones(n, 4, dtype=torch.bool)
    mask[::6, 1:] = False
    return dict(obs=torch.randn(n, 3), mask=mask, kan_select=torch.zeros(n, dtype=torch.bool),
                action=torch.zeros(n, dtype=torch.long), adv=torch.randn(n),
                logp_old=torch.randn(n), logits_ref=torch.randn(n, 4),
                roll_mask=torch.ones(n, dtype=torch.bool),
                roll_cand=torch.arange(2).expand(n, 2), roll_logp_old=torch.randn(n, 2),
                roll_adv=torch.randn(n, 2), roll_w=torch.rand(n, 2))


class ReplicationTest(unittest.TestCase):
    def compare_update(self, devices, deferred, emulate_collectives=False):
        torch.manual_seed(13)
        model = ToyPolicy(3, 4).to(devices[0])
        ref = copy.deepcopy(model)
        copies = [copy.deepcopy(model).to(d) for d in devices[1:]]
        group = PPOReplicas(model, copies)
        if emulate_collectives:
            group.coalesce = True
        batch = minibatch(15)
        inputs = PPOInputs(batch, devices)
        full = inputs.take(torch.arange(15), devices[0])
        denom = (full["mask"].sum(1) > 1).sum().float()
        opts = dict(temperature=1., clip=0.2, kl_coef=0.1, ent_coef=0.02, branch_weight=0.5)
        logits = ref(full["obs"], full["mask"], full["kan_select"])
        loss, expected = ppo_loss(logits, full, full["adv"], denom=denom, **opts)
        loss.backward()
        group.begin(denom)
        totals = {}
        # Two uneven minibatches and one tail shorter than the device count.
        for indices in torch.arange(15).split(7):
            stats = group.backward(inputs, indices, None, defer_sync=deferred, **opts)
            for name, value in stats.items():
                totals[name] = totals.get(name, 0) + value
        if deferred:
            group.reduce()
        for key in expected:
            torch.testing.assert_close(totals[key], expected[key])
        for p, q in zip(model.parameters(), ref.parameters()):
            torch.testing.assert_close(p.grad, q.grad)
        torch.optim.SGD(model.parameters(), lr=0.04).step()
        group.broadcast()
        for mirror in copies:
            for p, q in zip(model.parameters(), mirror.parameters()):
                torch.testing.assert_close(p.cpu(), q.cpu())
        inputs.close()

    def test_cpu_gradient_equivalence(self):
        for count in (1, 2, 4):
            for deferred in (False, True):
                with self.subTest(count=count, deferred=deferred):
                    self.compare_update([torch.device("cpu")] * count, deferred)

    def test_coalesced_bookkeeping_on_cpu(self):
        # Emulate only cross-device transport. Exercise coalescing, accumulation
        # and the partial-gradient fallback without needing a multi-GPU runner.
        def reduce(columns, destination):
            return tuple(sum(column) for column in zip(*columns, strict=True))

        def broadcast(parameters, devices):
            return [tuple(p.clone() for p in parameters) for _ in devices]

        with patch("torch.cuda.comm.reduce_add_coalesced", side_effect=reduce) as sums, \
                patch("torch.cuda.comm.broadcast_coalesced", side_effect=broadcast) as copies:
            for deferred in (False, True):
                self.compare_update([torch.device("cpu")] * 4, deferred, emulate_collectives=True)
            self.assertEqual(sums.call_count, 3)
            self.assertEqual(copies.call_count, 2)

    def test_league_optimizer_steps(self):
        torch.manual_seed(25)
        base = ToyPolicy(3, 4)
        batch = minibatch(23)
        cfg = dict(epochs=2, accum=2, minibatch=7, reserve_gb=1, clip=0.2, grad_clip=1.)
        def train(n):
            model = copy.deepcopy(base)
            replicas = [copy.deepcopy(model) for _ in range(n - 1)]
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
            torch.manual_seed(2)
            st = ppo_step(model, opt, dict(batch), cfg, torch.device("cpu"), None, replicas)
            self.assertTrue(all(not m.training for m in [model, *replicas]))
            return model, st
        original, ref = train(1)
        multiple, stats = train(4)
        self.assertEqual(stats["steps"], 4)
        self.assertEqual(stats["rows"], 19)
        for k in stats:
            self.assertAlmostEqual(stats[k], ref[k], places=5)
        for p, q in zip(original.parameters(), multiple.parameters()):
            torch.testing.assert_close(p, q)

    @unittest.skipUnless(torch.cuda.device_count() >= 4, "requires four physical CUDA devices")
    def test_cuda_collectives(self):
        for deferred in (False, True):
            self.compare_update([torch.device("cuda", i) for i in range(4)], deferred)
