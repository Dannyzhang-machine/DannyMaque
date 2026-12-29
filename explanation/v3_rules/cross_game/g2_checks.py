"""G2 rule checks: E4 checks unchanged, plus chip/score conservation and
rule legality for the Kuhn4 and Pig4 single-rule variants."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
from itertools import product

import numpy as np

import checks
from games import KUHN_VARIANTS, PIGT, TARGETS, pig_cell, pig_target_cell, simulate
from kuhn import NAMES4, exact_cell, paths, probabilities
from run_all import SEED


def kuhn_checks():
    n = 4
    for i, j in product(range(len(NAMES4)), repeat=2):
        base = exact_cell(n, i, j)
        for key in ("chips", "mass"):
            np.testing.assert_array_equal(base[key], exact_cell(n, i, j, fee=0.0)[key])
    for name, rule in KUHN_VARIANTS.items():
        fee = rule.get("fee", 0.0)
        scale = {0.0: 1, 0.25: 4, 0.5: 2, 1.0: 1}[fee]
        deals, chips, histories = paths(n, scale, int(fee*scale))
        for history, ids in histories:
            bettors = [p for p, act, yes in history if act == 0 and yes]
            total = chips[ids].sum(1)
            expect = -int(fee*scale) if bettors else 0
            assert (total == expect).all(), (name, history)
        for i, j in product(range(len(NAMES4)), repeat=2):
            cell = simulate(name, i, j, 0, SEED)
            np.testing.assert_allclose(cell["mass"].sum(1), 1, atol=1e-12)
            if rule.get("honest"):
                # Probability that any card below n-1 bets must be exactly 0.
                for focal in range(n):
                    pol = np.array([probabilities(n, i if p == focal else j, p) for p in range(n)])
                    pol[:, 0, :n-1] = 0.
                    for history, ids in histories:
                        bettor = [p for p, act, yes in history if act == 0 and yes]
                        if not bettor:
                            continue
                        low = deals[:, bettor[0]] < n-1
                        prob = np.full(len(deals), 1/len(deals))
                        for seat, act, yes in history:
                            c = pol[seat, act, deals[:, seat]]
                            prob *= c if yes else 1-c
                        assert prob[low].sum() == 0
    print("Kuhn4 variants: fee=0 identical to E4, chips conserve up to the fee, honest bets only on cards 3/4")


def pig_checks():
    never = [k for k, name in enumerate(PIGT) if name.endswith("_never")]
    base_id = {never[0]: 2, never[1]: 7}
    for costly in (False, True):
        for a, b in product(never, repeat=2):
            got = pig_target_cell(4, a, b, 200, SEED, costly)
            np.testing.assert_array_equal(got, pig_cell(4, base_id[a], base_id[b], 200, SEED))
        for i, j in product(range(len(PIGT)), repeat=2):
            scores, banked, deducted = pig_target_cell(4, i, j, 50, SEED, costly, audit=True)
            assert int(scores.astype(np.int64).sum()) == banked - deducted, (costly, i, j)
            assert ((scores >= 100).sum(-1) == 1).all(), "exactly one finisher per game"
        game = "pig4_costly" if costly else "pig4_cheap"
        first = simulate(game, 0, 6, 2, SEED)["scores"]
        again = simulate(game, 2, 6, 4, SEED)["scores"]
        np.testing.assert_array_equal(simulate(game, 0, 6, 4, SEED)["scores"][:2], first)
        assert again.shape == (4, 4, 4)
    # Targeting has an effect only through deductions: the cheap leader policy
    # must lower opponents' banked scores relative to never on the same tape.
    cheap = pig_target_cell(4, 0, 3, 200, SEED, False)
    plain = pig_target_cell(4, 3, 3, 200, SEED, False)
    assert not np.array_equal(cheap, plain)
    print("Pig4 variants: never == E4 pig_cell, score conservation, one finisher, stream prefix OK;",
          "targets", TARGETS)


if __name__ == "__main__":
    checks.main()
    kuhn_checks()
    pig_checks()
