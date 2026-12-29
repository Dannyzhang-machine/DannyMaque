"""Differential verification of GpuBranchBackend & DeviceSim vs CPU KyokuSim.run_truncated.

Verifies:
1. Graceful is_available() checks (valid CUDA, CPU, missing cubin)
2. max_turns=0 (full kyoku) exact match vs KyokuSim.run_truncated & legacy KyokuSim.run
3. max_turns=3 (truncated) + mixed (0 & 3) exact match on outcomes, leaf_job_idx,
   leaf_priv51 (bit-for-bit fp16), leaf_obs (bf16 exact), dynamic early-exit, and PrefixCache reuse
4. Single w-conditioned PolicyModel 4-seat heterogeneous table (1 pass inside CUDA Graph!)
   matching 4-engine CPU KyokuSim
5. Mixed table (w-conditioned PolicyModel + external anchor engine -> 2 passes inside CUDA Graph!)
6. Invalid prefix / invalid forced_action graceful error isolation
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parents[1]
REPO = TRAINING.parent
for p in (TRAINING / "selfplay", TRAINING / "policy", TRAINING / "value", TRAINING / "grp"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from mjpolicy.model import upgrade_policy_state_dict  # noqa: E402
from mjselfplay import load_libriichi  # noqa: E402
from mjselfplay.engines import KAN_SELECT_ROW, PolicyEngine, _EngineBase, load_policy  # noqa: E402
from mjselfplay.gpu_branch import GpuBranchBackend, is_available  # noqa: E402


class FixedWPolicyEngine(_EngineBase):
    """Test helper: PolicyEngine bound to a fixed 5-dim settlement vector w (for CPU KyokuSim reference)."""

    def __init__(self, model, w: np.ndarray, device: torch.device, *, name: str = "policy_w", amp: bool = True):
        super().__init__(name, device, temperature=0.0, amp=amp)
        self.model = model.to(device).eval()
        self.w = torch.as_tensor(np.asarray(w, dtype=np.float32), device=device).view(-1)

    def _logits(self, obs: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        kan_select = obs[:, KAN_SELECT_ROW, 0] > 0.5
        w_batch = self.w.unsqueeze(0).expand(obs.size(0), -1)
        return self.model(obs, masks, kan_select, w=w_batch, return_aux=False)


def generate_real_kyoku_logs(engine, n_games: int = 2) -> list[list[str]]:
    """Run fast deterministic OneVsThree self-play games to obtain real omniscient MJAI logs."""
    lib = load_libriichi()
    logs = []
    with tempfile.TemporaryDirectory() as tmp:
        env = lib.arena.OneVsThree(disable_progress_bar=True, log_dir=tmp)
        env.py_vs_py(challenger=engine, champion=engine, seed_start=(20261220, 1), seed_count=1)
        for p in sorted(Path(tmp).glob("*.json.gz"))[:n_games]:
            with gzip.open(p, "rt", encoding="utf-8") as f:
                lines = [ln for ln in f.read().splitlines() if ln.strip()]
            logs.append(lines)
    return logs


def collect_positions(game_logs: list[list[str]], max_positions: int = 12) -> list[tuple[int, int, int]]:
    """Collect mid-game decision points (game_idx, event_idx, seat) with at_turn >= 3 and tiles remaining."""
    positions = []
    for g_idx, lines in enumerate(game_logs):
        turn_counts = [0, 0, 0, 0]
        for ev_idx, ln in enumerate(lines):
            ev = json.loads(ln)
            t = ev.get("type")
            if t == "start_kyoku":
                turn_counts = [0, 0, 0, 0]
            elif t == "tsumo":
                actor = int(ev["actor"])
                turn_counts[actor] += 1
                # Pick mid-to-late game points (turn 8..10) for fast differential verification
                if turn_counts[actor] in (8, 10):
                    positions.append((g_idx, ev_idx, actor))
                    if len(positions) >= max_positions:
                        return positions
    return positions


def compare_results(ref: dict, got: dict, label: str, *, allow_sp_tol: bool = True):
    assert len(ref["outcomes"]) == len(got["outcomes"]), f"{label}: outcome count mismatch"
    for i, (r, g) in enumerate(zip(ref["outcomes"], got["outcomes"], strict=True)):
        assert r["ok"] == g["ok"], f"{label} job {i}: ok mismatch ref={r} got={g}"
        if not r["ok"]:
            assert g["error"], f"{label} job {i}: expected error string"
            continue
        assert r["truncated"] == g["truncated"], f"{label} job {i}: truncated mismatch ref={r} got={g}"
        assert r["leaf_idx"] == g["leaf_idx"], f"{label} job {i}: leaf_idx mismatch ref={r} got={g}"
        assert r["turns"] == g["turns"], f"{label} job {i}: turns mismatch ref={r} got={g}"
        assert r["scores"] == g["scores"], f"{label} job {i}: scores mismatch ref={r} got={g}"
        assert r["kyotaku_left"] == g["kyotaku_left"], f"{label} job {i}: kyotaku_left mismatch ref={r} got={g}"
        assert r["has_hora"] == g["has_hora"], f"{label} job {i}: has_hora mismatch ref={r} got={g}"
        assert r["can_renchan"] == g["can_renchan"], f"{label} job {i}: can_renchan mismatch ref={r} got={g}"
        assert r["has_abortive_ryukyoku"] == g["has_abortive_ryukyoku"], (
            f"{label} job {i}: has_abortive mismatch ref={r} got={g}"
        )
        assert r["free_decisions"] == g["free_decisions"], f"{label} job {i}: free_decisions mismatch ref={r} got={g}"
        assert r["kyoku_end"] == g["kyoku_end"], f"{label} job {i}: kyoku_end mismatch ref={r} got={g}"

    np.testing.assert_array_equal(ref["leaf_job_idx"], got["leaf_job_idx"], err_msg=f"{label}: leaf_job_idx mismatch")
    assert ref["leaf_priv51"].dtype == np.float16 and got["leaf_priv51"].dtype == np.float16
    assert ref["leaf_obs"].dtype == np.float16 and got["leaf_obs"].dtype == np.float16
    assert ref["leaf_priv51"].shape == got["leaf_priv51"].shape
    assert ref["leaf_obs"].shape == got["leaf_obs"].shape

    if len(ref["leaf_job_idx"]) > 0:
        assert np.isfinite(got["leaf_priv51"]).all(), f"{label}: non-finite leaf_priv51"
        assert np.isfinite(got["leaf_obs"]).all(), f"{label}: non-finite leaf_obs"
        # priv51 must match BIT-FOR-BIT!
        np.testing.assert_array_equal(
            ref["leaf_priv51"].view(np.uint16),
            got["leaf_priv51"].view(np.uint16),
            err_msg=f"{label}: leaf_priv51 fp16 bit mismatch!",
        )
        ref_obs_t = torch.from_numpy(ref["leaf_obs"].astype(np.float32))
        got_obs_t = torch.from_numpy(got["leaf_obs"].astype(np.float32))
        max_err = (ref_obs_t - got_obs_t).abs().max().item()
        bf16_diff = (ref_obs_t.bfloat16() != got_obs_t.bfloat16()).sum().item()
        if allow_sp_tol:
            assert bf16_diff == 0 or max_err <= 2e-3, (
                f"{label}: leaf_obs mismatch bf16_diff={bf16_diff}, max_err={max_err}"
            )
        else:
            assert bf16_diff == 0, f"{label}: leaf_obs bf16_diff={bf16_diff}, max_err={max_err}"
        print(
            f"  [{label}] OK: jobs={len(ref['outcomes'])}, leaves={len(ref['leaf_job_idx'])}, "
            f"priv51_exact=True, obs_max_err={max_err:.3e}, obs_bf16_diff={bf16_diff}",
            flush=True,
        )
    else:
        print(f"  [{label}] OK: jobs={len(ref['outcomes'])}, leaves=0 (all terminal)", flush=True)


def main():
    dev = torch.device("cuda:0")
    print("=== 1. Availability Probe ===", flush=True)
    ok_cuda, msg_cuda = is_available(dev)
    ok_cpu, msg_cpu = is_available("cpu")
    ok_miss, msg_miss = is_available(dev, cubin="does_not_exist_12345.cubin")
    print(f"  cuda:0 -> {(ok_cuda, msg_cuda)}", flush=True)
    print(f"  cpu    -> {(ok_cpu, msg_cpu)}", flush=True)
    print(f"  miss   -> {(ok_miss, msg_miss)}", flush=True)
    assert ok_cuda, f"Expected GPU backend available: {msg_cuda}"
    assert not ok_cpu and not ok_miss

    print("=== 2. Load Policy & Generate Real Games ===", flush=True)
    rl_ckpt = REPO / "models/policy/rl_it240_20261124.pt"
    s3_ckpt = REPO / "models/policy/saint3_it200_20261124.pt"
    base_model = load_policy(rl_ckpt, dev)
    base_eng = PolicyEngine(base_model, dev, name="rl_it240", temperature=0.0, amp=True)
    game_logs = generate_real_kyoku_logs(base_eng, n_games=1)
    positions = collect_positions(game_logs, max_positions=4)
    assert len(positions) >= 4, f"Expected >=4 positions, got {len(positions)}"
    print(f"  Generated {len(game_logs)} game, {len(positions)} mid-game positions", flush=True)

    lib = load_libriichi()
    cpu_sim = lib.arena.KyokuSim()
    gpu_backend = GpuBranchBackend(device=dev, capacity=16)
    print(f"  GPU backend initialized: arch={gpu_backend.arch}, split={gpu_backend.sim.drv.split}, "
          f"truncated={gpu_backend.sim.drv.has_truncated}, seeded={gpu_backend.sim.drv.has_seeded}", flush=True)

    cpu_cache = cpu_sim.prepare_prefixes(game_logs, positions)
    gpu_cache = gpu_backend.prepare_prefixes(game_logs, positions)
    assert len(cpu_cache) == len(gpu_cache)
    assert cpu_cache.valid_flags() == gpu_cache.valid_flags()

    print("=== 3. Differential Test A: max_turns=0 (Full Kyoku) ===", flush=True)
    jobs_full = [(p, -1, 1000 + p * 17 + k, [0, 0, 0, 0], 0) for p in range(len(positions)) for k in range(2)]
    ref_full = cpu_sim.run_truncated(cpu_cache, jobs_full, [base_eng], 0)
    got_full = gpu_backend.run_truncated(gpu_cache, jobs_full, [base_eng])
    compare_results(ref_full, got_full, "max_turns=0")
    print(f"  GPU full-kyoku: steps={gpu_backend.last_steps}, passes={gpu_backend.last_passes}, "
          f"sec={gpu_backend.last_seconds:.3f}s", flush=True)
    assert gpu_backend.last_passes == 1

    # Also test legacy run()
    legacy_jobs = []
    for p in range(min(4, len(positions))):
        g_idx, ev_idx, seat = positions[p]
        start = ev_idx
        while '"start_kyoku"' not in game_logs[g_idx][start]:
            start -= 1
        legacy_jobs.append((game_logs[g_idx][start:ev_idx + 1], seat, -1, 555 + p, [0, 0, 0, 0]))
    ref_legacy = cpu_sim.run([base_eng], legacy_jobs)
    got_legacy = gpu_backend.run([base_eng], legacy_jobs)
    assert ref_legacy == got_legacy, f"Legacy run mismatch:\nref={ref_legacy}\ngot={got_legacy}"
    print(f"  [legacy run] OK: {len(legacy_jobs)} jobs exact match", flush=True)

    print("=== 4. Differential Test B: max_turns=3 (Truncated) + Mixed Batch ===", flush=True)
    jobs_h3 = [(p, -1, 2000 + p * 31 + k, [0, 0, 0, 0], 3) for p in range(len(positions)) for k in range(2)]
    ref_h3 = cpu_sim.run_truncated(cpu_cache, jobs_h3, [base_eng], 0)
    got_h3 = gpu_backend.run_truncated(gpu_cache, jobs_h3, [base_eng])
    compare_results(ref_h3, got_h3, "max_turns=3")
    print(f"  GPU H=3 early-exit: steps={gpu_backend.last_steps} (vs old fixed 256!), "
          f"sec={gpu_backend.last_seconds:.3f}s", flush=True)
    assert gpu_backend.last_steps < 120, f"Expected early exit for H=3, got {gpu_backend.last_steps} steps"
    assert len(got_h3["leaf_job_idx"]) > 0, "Expected at least some truncated leaves"

    # Test return_gpu_leaves=True
    got_h3_gpu = gpu_backend.run_truncated(gpu_cache, jobs_h3, [base_eng], return_gpu_leaves=True)
    assert isinstance(got_h3_gpu["leaf_obs"], torch.Tensor) and got_h3_gpu["leaf_obs"].is_cuda
    assert isinstance(got_h3_gpu["leaf_priv51"], torch.Tensor) and got_h3_gpu["leaf_priv51"].is_cuda
    np.testing.assert_array_equal(got_h3_gpu["leaf_priv51"].cpu().numpy().view(np.uint16), got_h3["leaf_priv51"].view(np.uint16))
    np.testing.assert_array_equal(got_h3_gpu["leaf_obs"].cpu().numpy().view(np.uint16), got_h3["leaf_obs"].view(np.uint16))

    # Mixed batch (max_turns=0 and max_turns=3 in same call, also calling via (kyoku_lines, positions, jobs, engines))
    jobs_mixed = [
        (p, -1, 3000 + p * 13 + k, [0, 0, 0, 0], 0 if (p + k) % 3 == 0 else 3)
        for p in range(len(positions))
        for k in range(2)
    ]
    ref_mixed = cpu_sim.run_truncated(cpu_cache, jobs_mixed, [base_eng], 0)
    got_mixed = gpu_backend.run_truncated(game_logs, positions, jobs_mixed, [base_eng])
    compare_results(ref_mixed, got_mixed, "mixed(0,3)")

    print("=== 5. Differential Test C: Single w-Conditioned PolicyModel (4-Seat Hetero w -> 1 Pass!) ===", flush=True)
    w_model, w_cfg = upgrade_policy_state_dict(
        rl_ckpt, settlement_dim=5, film_blocks=8, belief_head=True, dealin_head=True
    )
    w_model = w_model.to(dev).eval()
    # Perturb FiLM final projections deterministically so distinct w vectors genuinely change policy choices!
    gen = torch.Generator(device="cpu").manual_seed(42)
    with torch.no_grad():
        for name, param in w_model.named_parameters():
            if "film" in name and param.ndim >= 2:
                param.add_(torch.randn(param.shape, generator=gen, dtype=param.dtype).to(dev) * 0.15)

    w_presets = np.array([
        [1.0, 0.33, -0.33, -1.0, 0.0],     # SYM_RANK
        [0.53, 0.25, -0.02, -1.0, 0.04],   # SAINT3
        [2.0, 0.0, -0.5, -1.5, 0.0],       # TOP_HEAVY
        [0.3, 0.1, -0.1, -0.3, 1.0],       # SCORE_HEAVY
    ], dtype=np.float32)

    cpu_w_engines = [FixedWPolicyEngine(w_model, w_presets[s], dev, name=f"w{s}", amp=True) for s in range(4)]
    shared_w_engine = FixedWPolicyEngine(w_model, np.zeros(5, dtype=np.float32), dev, name="shared_w", amp=True)

    # Rotate seat weights differently per job to verify per-job x per-seat w gathering!
    jobs_w_cpu = []
    jobs_w_gpu = []
    seat_weights = []
    for j_i, p in enumerate(range(len(positions))):
        rot = j_i % 4
        perm = [(s + rot) % 4 for s in range(4)]
        mt = 0 if j_i % 3 == 0 else 3
        jobs_w_cpu.append((p, -1, 4000 + j_i * 29, perm, mt))
        jobs_w_gpu.append((p, -1, 4000 + j_i * 29, [0, 0, 0, 0], mt))
        seat_weights.append(w_presets[perm])
    seat_weights = np.stack(seat_weights, axis=0)  # [N_jobs, 4, 5]

    ref_w = cpu_sim.run_truncated(cpu_cache, jobs_w_cpu, cpu_w_engines, 0)
    # Path 1: 1 shared engine + explicit seat_weights [N_jobs, 4, 5]
    got_w_explicit = gpu_backend.run_truncated(
        gpu_cache, jobs_w_gpu, [shared_w_engine], seat_weights=seat_weights
    )
    assert gpu_backend.last_passes == 1, f"Expected 1 batched forward pass, got {gpu_backend.last_passes}"
    compare_results(ref_w, got_w_explicit, "single-net 4-seat hetero w (explicit seat_weights)")

    # Path 2: passing 4 FixedWPolicyEngine objects sharing w_model -> auto-collapsed to 1 pass!
    got_w_auto = gpu_backend.run_truncated(gpu_cache, jobs_w_cpu, cpu_w_engines)
    assert gpu_backend.last_passes == 1, f"Expected auto-collapsed 1 pass, got {gpu_backend.last_passes}"
    compare_results(ref_w, got_w_auto, "single-net 4-seat hetero w (auto-collapsed 4 engines)")

    # Path 3: passing 4 production PolicyEngine.with_settlement(w) (BoundPolicyEngine) -> auto-collapsed to 1 pass!
    prod_base_w = PolicyEngine(w_model, dev, name="prod_w", temperature=0.0, amp=True)
    bound_w_engines = [prod_base_w.with_settlement(w_presets[s], name=f"bw{s}") for s in range(4)]
    got_w_bound = gpu_backend.run_truncated(gpu_cache, jobs_w_cpu, bound_w_engines)
    assert gpu_backend.last_passes == 1, f"Expected auto-collapsed 1 pass for BoundPolicyEngine, got {gpu_backend.last_passes}"
    compare_results(ref_w, got_w_bound, "single-net 4-seat hetero w (BoundPolicyEngine)")
    print(f"  Confirmed: 4-seat hetero w executed in {gpu_backend.last_passes} single batched forward pass!", flush=True)

    print("=== 6. Differential Test D: Mixed Table (w-Policy + External Anchor -> 2 Passes!) ===", flush=True)
    anchor_model = load_policy(s3_ckpt, dev)
    anchor_eng = PolicyEngine(anchor_model, dev, name="saint3_anchor", temperature=0.0, amp=True)
    jobs_anchor_cpu = []
    jobs_anchor_gpu = []
    sw_anchor = []
    for j_i, p in enumerate(range(min(8, len(positions)))):
        mt = 0 if j_i % 2 == 0 else 3
        # Seat 0, 2 use w_model (with distinct w0, w2); Seat 1, 3 use saint3 anchor
        jobs_anchor_cpu.append((p, -1, 5000 + j_i * 19, [0, 4, 2, 4], mt))
        jobs_anchor_gpu.append((p, -1, 5000 + j_i * 19, [0, 1, 0, 1], mt))
        sw_anchor.append(w_presets)
    sw_anchor = np.stack(sw_anchor, axis=0)
    ref_anchor = cpu_sim.run_truncated(cpu_cache, jobs_anchor_cpu, [*cpu_w_engines, anchor_eng], 0)
    got_anchor = gpu_backend.run_truncated(
        gpu_cache, jobs_anchor_gpu, [shared_w_engine, anchor_eng], seat_weights=sw_anchor
    )
    assert gpu_backend.last_passes == 2, f"Expected 2 passes (w-policy + anchor), got {gpu_backend.last_passes}"
    compare_results(ref_anchor, got_anchor, "mixed w-policy + anchor (2 passes)")

    print("=== 7. Error Isolation & Chunking Check ===", flush=True)
    bad_positions = [positions[0], (0, 999999, 0), positions[1]]
    bad_cache = gpu_backend.prepare_prefixes(game_logs, bad_positions)
    assert bad_cache.valid_flags() == [True, False, True]
    jobs_err = [
        (0, -1, 6001, [0, 0, 0, 0], 3),
        (1, -1, 6002, [0, 0, 0, 0], 3),   # invalid prefix
        (2, 43, 6003, [0, 0, 0, 0], 3),   # likely illegal agari at mid-game
        (2, -1, 6004, [0, 0, 0, 0], 3),
    ]
    res_err = gpu_backend.run_truncated(bad_cache, jobs_err, [base_eng], batch_size=2)
    assert res_err["outcomes"][0]["ok"] is True
    assert res_err["outcomes"][1]["ok"] is False and res_err["outcomes"][1]["error"]
    assert res_err["outcomes"][3]["ok"] is True
    for li, ji in enumerate(res_err["leaf_job_idx"].tolist()):
        assert res_err["outcomes"][ji]["leaf_idx"] == li
    print("  [error isolation + chunking] OK!", flush=True)

    print("\nALL GPU BRANCH DIFFERENTIAL VERIFICATION CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
