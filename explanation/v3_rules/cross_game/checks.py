"""Fast protocol and rules checks, with at most 200 independent reps."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
from itertools import product

import numpy as np

from connect import board
from games import pig_cell, simulate
from kuhn import exact_cell
from protocol import focal_values, joint_sign
from run_all import SEED


def main():
    values = []
    for i, j in product(range(2), repeat=2):
        data = exact_cell(2, i, j)
        values.append(data["mass"][0] @ data["chips"][:, 0])
    np.testing.assert_allclose(values, [-1/18]*4, atol=1e-14)
    print("Kuhn first-seat equilibrium net chips:", values)
    chips = exact_cell(4, 6, 6)
    assert (chips["chips"].sum(1) == 0).all()
    np.testing.assert_allclose(chips["mass"].sum(1), 1)
    score = pig_cell(2, 2, 2, 200, SEED)
    assert np.array_equal(score[:, 0], score[:, 1])
    wins = (score[:, 0, 0] >= 100).sum()
    assert 0.36 <= wins/200 <= 0.68
    print(f"Pig hold20 first-seat wins: {wins}/200 = {wins/200:.3f}")
    for width in (5, 6):
        game = board(width)
        for depth in range(5):
            assert set(game.choices(0, 0, depth)) <= set(game.bottom)
            assert game.choices(0, 0, depth)
        assert game.won(sum(game.bottom[:4])) and game.won(15)
        assert not game.won(7)
    print("Connect empty-board depths 1,2,3,4,6 OK on 5x4 and 6x5")
    trial = np.array([[[2, 2, 0, 0]]*4])
    np.testing.assert_equal(focal_values(trial)[0], [[1, 1, -1, -1]])
    a, b, p = np.array([-2, 1]), np.array([2, -1]), np.array([.4, .6])
    expected = sum(p[i]*p[j]*np.sign(a[i]+a[j])*np.sign(b[i]+b[j])
                   for i, j in product(range(2), repeat=2))
    np.testing.assert_allclose(joint_sign(a, b, p, 2), expected)
    for game in ("pig2", "pig4", "connect4", "race1"):
        first = simulate(game, 0, 1, 2, SEED)["scores"]
        again = simulate(game, 0, 1, 4, SEED)["scores"]
        np.testing.assert_array_equal(first, again[:2])
    print("Midranks, convolution, common-stream prefix and chip conservation OK")


if __name__ == "__main__":
    main()
