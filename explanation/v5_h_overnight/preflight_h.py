"""CPU-only preflight check for H-batch scripts (zero GPU usage)."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXPL = HERE.parent
ROOT = EXPL.parent
for p in (str(HERE), str(EXPL / "v3_rules/reanalysis"), str(EXPL / "v3_rules/local_perturbation"),
          str(EXPL), str(ROOT / "training/selfplay")):
    if p not in sys.path:
        sys.path.insert(0, p)

import arena_h  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", required=True, choices=["node-a", "node-b"])
    args = ap.parse_args()

    sp = arena_h.resolve_specs()
    assert len(sp) == 10, f"Expected 10 specs, got {len(sp)}"
    for k, v in sp.items():
        path = Path(v.split(":", 1)[1])
        assert path.is_file(), f"Missing {k}: {path}"
    print(f"[{args.node}] Strong-10 specs OK (10/10 files verified)")

    ls = HERE / "lineups.json"
    assert ls.is_file(), f"Missing {ls}"
    if args.node == "node-a":
        j3 = arena_h.build_jobs("h3a_g1a", "q_g1a", None)
        j4 = arena_h.build_jobs("h4_f2_it240_first", None, ls)
        print(f"[{args.node}] H3a blocks={len(j3)} (expect 168), H4 blocks={len(j4)} (expect 576)")
        assert len(j3) == 168 and len(j4) == 576
        import h2_strict_channels as h2
        gdir = EXPL / "v3_rules/results/E7/A_self/games"
        out = h2.collect_states(gdir, 5, 50, 50, 50, 20261206)
        print(f"[{args.node}] H2 collect_states OK: riichi={len(out[0])} call={len(out[2])} swap={len(out[4])}")
        assert len(out[0]) > 0 and len(out[2]) > 0 and len(out[4]) > 0
    else:
        j3 = arena_h.build_jobs("h3b_g1b", "q_g1b", None)
        j5 = arena_h.build_jobs("h4_f2_non_it240", None, ls)
        print(f"[{args.node}] H3b blocks={len(j3)} (expect 168), H5b blocks={len(j5)} (expect 288)")
        assert len(j3) == 168 and len(j5) == 288
        import e7
        cfg = e7.read_json(EXPL / "v3_rules/local_perturbation/configs/C_m298k.json")
        for nm, spec in cfg["engines"].items():
            rel = spec.split(":", 1)[1]
            p = ROOT / rel
            assert p.is_file(), f"Missing E7 engine {nm}: {p}"
        print(f"[{args.node}] E7 C_m298k config + e7.py OK")
    print(f"[{args.node}] ALL PREFLIGHT CHECKS PASSED")


if __name__ == "__main__":
    main()
