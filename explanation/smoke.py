"""End-to-end local smoke integration check across ALL 5 stages using real native games."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from common import ROOT, read, save

HERE = Path(__file__).resolve().parent


def run():
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONUTF8="1")

    def cmd(script: str, *args):
        print(f"[smoke] python explanation/{script} {' '.join(map(str, args))}")
        subprocess.run([sys.executable, str(HERE / script), *map(str, args)], cwd=ROOT, env=env, check=True)

    with TemporaryDirectory() as temp:
        d = Path(temp)
        g = d / "games"
        data = d / "data"
        models = d / "models"
        assess_out = d / "assess"

        # Exp 1: Pure efficiency (sp) + second arm (sp_win) on 6 shared seeds (ensures train/valid/test splits).
        save(d / "exp1.json", dict(
            engines={"sp": "sp", "sp_win": "sp_win"},
            tables={"pure": ["sp"] * 4, "win_first": ["sp_win", "sp", "sp", "sp"]},
        ))
        cmd("tables.py", d / "exp1.json", g, "--start", 200, "--seeds", 6)
        cmd("matches.py", g, "pure", d / "exp1_stats.json", "--discards")
        st = read(d / "exp1_stats.json")
        assert st["styles"]["pure/role0"]["call_rate"] == 0.0, "Closed-hand sp should never open-call!"

        # Exp 2: Zero-leakage v4 data extraction + SuitConv+ResBlock L0/L0_bag/L1/L2_sp + transfer matrix + real endgame
        cmd("data.py", g, data, "--stride", 4)
        splits = {r["split"] for r in read(data / "index.json")}
        assert splits == {"train", "valid", "test"}, f"Expected all splits, got {splits}"

        cmd(
            "predict.py", "fit", data, models,
            "--levels", "L0", "L0_bag", "L1",
            "--specialists", "sp",
            "--holdout",
            "--channels", "32", "--blocks", "1",
            "--epochs", "1", "--specialist-epochs", "1",
            "--batch", "64",
        )
        cmd("predict.py", "assess", data, models, assess_out, "--batch", "64")
        assert read(assess_out / "transfer_matrix.json")
        assert read(assess_out / "paired_nll_brier.json")

        cmd("endgame.py", g, d / "endgame.json", "--policy-a", "sp", "--policy-b", "sp_win", "--min-turn", "4", "--limit", "5")
        eg = read(d / "endgame.json")
        assert eg["n_states"] >= 1 and eg["max_bound_violation"] <= 1e-9

        # Exp 3: RiskAwareReader calibration + paired full-hanchan rollouts + critical band
        cmd("decisions.py", "calibrate", g, models / "L1.pt", d / "calib", "--grid", "0.5", "1.5", "--per-game", "1", "--walls", "1", "--max-roots", "4")
        cmd("decisions.py", "sample", d / "branches", "--games", g, "--models", models, "--split", "test", "--per-game", "1", "--walls", "1", "--max-roots", "4")
        cmd("decisions.py", "summarize", d / "branches", "--result", d / "decisions.json")
        assert read(d / "decisions.json")["critical_band_check"]

        # Play real full games with RiskAwareReader (mortal batched interface!)
        save(d / "reader_table.json", dict(
            engines={"p": f"reader:{d / 'calib/reader_rank.json'}", "sp": "sp"},
            tables={"pppp": ["p"] * 4, "ppqq": ["p", "p", "sp", "sp"], "pqpq": ["p", "sp", "p", "sp"], "pqqq": ["p", "sp", "sp", "sp"]},
        ))
        cmd("tables.py", d / "reader_table.json", d / "sec_games", "--start", 900, "--seeds", 2)

        # Exp 4: Causal order-swap deception check (asserts L0 & L0_bag shift == 0, measures L1/reader flip + rollout)
        save(d / "readers.json", {"L1_reader": f"reader:{d / 'calib/reader_rank.json'}", "sp": "sp"})
        cmd("deception.py", g, d / "deception.json", "--models", models, "--readers", d / "readers.json", "--walls", "1", "--limit", "5")
        dec = read(d / "deception.json")
        assert dec["n_samples"] >= 1
        assert dec["predictor_shifts"]["L0"]["mean"][2] < 1e-5
        assert dec["predictor_shifts"]["L0_bag"]["mean"][2] < 1e-5

        # Exp 5: Security hierarchy (incl. adjacent ppqq & across pqpq) + Luck curves & multi-tier compare
        cmd("security.py", d / "sec_games", d / "security.json", "--target", "p")
        sec = read(d / "security.json")
        assert {"pppp", "ppqq", "pqpq", "pqqq"}.issubset(sec["arms"].keys())

        cmd("luck.py", "tables", g, "win_first", "pure", d / "luck_exp1.json", "--trials", "100")
        cmd("luck.py", "compare", d / "luck_master.json", f"exp1={d / 'luck_exp1.json'}")
        assert read(d / "luck_master.json")["tiers"]["exp1"]

        print("PASSED ALL 5 STAGES OF END-TO-END LOCAL SMOKE VERIFICATION!")


if __name__ == "__main__":
    run()
