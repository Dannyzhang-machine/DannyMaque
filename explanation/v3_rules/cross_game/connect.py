"""Gravity Connect Four on 5x4 (optional 6x5). Two uniform legal opening
moves. First four in a row wins (+1/-1); a full board draws (0/0). Search
scores all legal root moves exactly at the budget; choose uniformly among
maximizers. Identical random uniforms per ply across cells and rotations.
"""
from functools import lru_cache
import numpy as np

NAMES = ("depth1", "depth2", "depth3", "depth4", "depth6", "random", "center")
DEPTHS = (1, 2, 3, 4, 6)
WIN = 10000


class Board:
    def __init__(self, width):
        self.w = width
        self.h = width - 1
        stride = self.h + 1
        self.bottom = [1 << (x*stride) for x in range(width)]
        self.columns = [bit * ((1 << self.h)-1) for bit in self.bottom]
        self.order = sorted(range(width), key=lambda x: abs(2*x-width+1))
        self.directions = (1, stride, stride-1, stride+1)
        self.windows = []
        for x in range(width):
            for y in range(self.h):
                for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                    if 0 <= x+3*dx < width and 0 <= y+3*dy < self.h:
                        self.windows.append(sum(1 << ((x+t*dx)*stride+y+t*dy) for t in range(4)))

    def moves(self, occupied):
        for col in self.order:
            bit = (occupied + self.bottom[col]) & self.columns[col]
            if bit:
                yield col, bit

    def won(self, stones):
        for delta in self.directions:
            pairs = stones & (stones >> delta)
            if pairs & (pairs >> (2*delta)):
                return True
        return False

    @lru_cache(65536)
    def value(self, me, other):
        weights = (0, 1, 6, 28, 0)
        score = 0
        for w in self.windows:
            a, b = me & w, other & w
            if not b:
                score += weights[a.bit_count()]
            elif not a:
                score -= weights[b.bit_count()]
        return score

    @lru_cache(100000)
    def search(self, me, other, depth, alpha, beta):
        if self.won(other):
            return -WIN - depth
        if (me | other).bit_count() == self.w * self.h:
            return 0
        if depth == 0:
            return self.value(me, other)
        best = -2 * WIN
        for _, bit in self.moves(me | other):
            value = -self.search(other, me | bit, depth-1, -beta, -alpha)
            best = max(best, value)
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best

    @lru_cache(100000)
    def choices(self, me, other, style):
        actions = tuple(self.moves(me | other))
        if style == 5:
            return tuple(bit for _, bit in actions)
        if style == 6:
            merits = [-abs(2*col-self.w+1) for col, _ in actions]
        else:
            merits = [-self.search(other, me | bit, DEPTHS[style]-1, -2*WIN, 2*WIN)
                      for _, bit in actions]
        best = max(merits)
        return tuple(bit for (_, bit), merit in zip(actions, merits) if merit == best)


@lru_cache(2)
def board(width):
    return Board(width)


def play_cell(i, j, reps, seed, width):
    game = board(width)
    tapes = np.random.default_rng([seed, 21]).random((reps, game.w * game.h)).tolist()
    scores = np.zeros((reps, 2, 2), dtype=np.int8)
    for r, tape in enumerate(tapes):
        for focal in range(2):
            stones = [0, 0]
            for ply, u in enumerate(tape):
                p = ply % 2
                style = 5 if ply < 2 else (i if p == focal else j)
                choices = game.choices(stones[p], stones[1-p], style)
                stones[p] |= choices[int(u * len(choices))]
                if game.won(stones[p]):
                    scores[r, focal, p] = 1
                    scores[r, focal, 1-p] = -1
                    break
    return scores
