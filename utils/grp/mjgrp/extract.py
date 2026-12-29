"""从完整 MJAI 牌谱抽取 GRP 所需的局边界序列与最终名次。

每个边界对应一局开始（start_kyoku）时的公开信息，存为 7 个整数：

    [round_idx, honba, kyotaku, s0, s1, s2, s3]

- round_idx = 场风序号 * 4 + (kyoku - 1)，东1=0 … 南4=7，西1=8 …
- s0..s3 为四家点数除以 100（两平台点数均为 100 的倍数，抽取时校验）
- 座位按 MJAI 绝对座位，座位 0 为起家；同点按座位小者在前（上家取り）

只读取 start_game / start_kyoku / reach_accepted / hora / ryukyoku / end_game 几类事件，
其余行只看前缀跳过，不做 JSON 解析，以保证全量扫描的速度。
一切与点数守恒、连续性、规则不符的牌谱整场拒收，并给出原因代码。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Iterable

import numpy as np

BAKAZE = {"E": 0, "S": 1, "W": 2, "N": 3}
START_POINTS = 25000
TOTAL_POINTS = 4 * START_POINTS
BOUNDARY_FIELDS = ("round_idx", "honba", "kyotaku", "s0", "s1", "s2", "s3")
_TYPE_PREFIX = '{"type":"'
_INTERESTING = {"start_game", "start_kyoku", "reach_accepted", "hora", "ryukyoku", "end_kyoku", "end_game"}


class InvalidLog(ValueError):
    """牌谱不满足 GRP 抽取条件。reason 为稳定的原因代码，便于统计。"""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass(frozen=True)
class GameRecord:
    boundaries: np.ndarray  # int16 [R, 7]
    final_scores: tuple[int, int, int, int]  # 终局点数（含剩余供托归一位）
    rank_by_player: tuple[int, int, int, int]  # 每个座位的最终名次，0 为一位
    leftover_kyotaku: int
    content_hash: bytes  # 去掉 start_game（含昵称）后的 16 字节 BLAKE2b


def ranks_from_scores(scores) -> tuple[int, int, int, int]:
    """按点数降序、同点座位小者优先，返回每个座位的名次（0 为一位）。"""
    order = sorted(range(4), key=lambda seat: (-scores[seat], seat))
    ranks = [0, 0, 0, 0]
    for rank, seat in enumerate(order):
        ranks[seat] = rank
    return tuple(ranks)


def _iter_events(lines: Iterable[str]):
    """逐行产出 (type, line)。标准前缀直接切出类型，否则回退到 JSON 解析。"""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith(_TYPE_PREFIX):
            end = line.find('"', len(_TYPE_PREFIX))
            yield line[len(_TYPE_PREFIX):end], line
        else:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as error:
                raise InvalidLog("bad_json", str(error)) from error
            yield obj.get("type", ""), line


class _Tracker:
    """维护边界序列与点数账本；hora / ryukyoku 的 deltas 已含本场与供托。"""

    def __init__(self, require_complete: bool):
        self.require_complete = require_complete
        self.boundaries: list[list[int]] = []
        self.scores: list[int] | None = None
        self.kyotaku = 0
        self.in_kyoku = False
        self.hora_in_kyoku = 0
        self.started = False
        self.ended = False

    def start_game(self, obj):
        if self.started:
            raise InvalidLog("duplicate_start_game")
        names = obj.get("names")
        if names is not None and len(names) != 4:
            raise InvalidLog("not_four_player", f"{len(names)} names")
        self.started = True

    def start_kyoku(self, obj):
        if self.in_kyoku:
            raise InvalidLog("missing_end_kyoku")
        try:
            wind = BAKAZE[obj["bakaze"]]
            kyoku, honba, kyotaku, oya = int(obj["kyoku"]), int(obj["honba"]), int(obj["kyotaku"]), int(obj["oya"])
            scores = [int(s) for s in obj["scores"]]
        except (KeyError, TypeError, ValueError) as error:
            raise InvalidLog("bad_start_kyoku", repr(error)) from error
        if len(scores) != 4:
            raise InvalidLog("not_four_player", "scores")
        if not 1 <= kyoku <= 4 or oya != kyoku - 1:
            raise InvalidLog("bad_oya", f"kyoku={kyoku} oya={oya}")
        if honba < 0 or kyotaku < 0:
            raise InvalidLog("bad_counter")
        if any(s % 100 for s in scores):
            raise InvalidLog("score_not_multiple_of_100")
        if sum(scores) + 1000 * kyotaku != TOTAL_POINTS:
            raise InvalidLog("score_sum", f"{scores} kyotaku={kyotaku}")
        round_idx = wind * 4 + kyoku - 1
        if self.boundaries:
            prev = self.boundaries[-1]
            if round_idx < prev[0]:
                raise InvalidLog("round_order")
            if self.scores != scores or self.kyotaku != kyotaku:
                raise InvalidLog("score_continuity", f"replay={self.scores},{self.kyotaku} log={scores},{kyotaku}")
        elif self.require_complete and (round_idx, honba, kyotaku, scores) != (0, 0, 0, [START_POINTS] * 4):
            raise InvalidLog("not_from_east1")
        self.boundaries.append([round_idx, honba, kyotaku] + [s // 100 for s in scores])
        self.scores, self.kyotaku = scores, kyotaku
        self.in_kyoku, self.hora_in_kyoku = True, 0

    def reach_accepted(self, obj):
        if not self.in_kyoku:
            raise InvalidLog("event_outside_kyoku", "reach_accepted")
        actor = int(obj["actor"])
        self.scores[actor] -= 1000
        self.kyotaku += 1

    def settle(self, obj, is_hora: bool):
        if not self.in_kyoku:
            raise InvalidLog("event_outside_kyoku", "hora" if is_hora else "ryukyoku")
        deltas = obj.get("deltas")
        if deltas is None or len(deltas) != 4:
            raise InvalidLog("missing_deltas")
        for seat in range(4):
            self.scores[seat] += int(deltas[seat])
        if is_hora:
            if self.hora_in_kyoku == 0:
                self.kyotaku = 0  # 供托归第一位和了者，已计入其 deltas
            self.hora_in_kyoku += 1

    def end_kyoku(self):
        if not self.in_kyoku:
            raise InvalidLog("missing_start_kyoku")
        if sum(self.scores) + 1000 * self.kyotaku != TOTAL_POINTS:
            raise InvalidLog("settle_sum", f"{self.scores} kyotaku={self.kyotaku}")
        self.in_kyoku = False


def _run(events, require_complete: bool) -> _Tracker:
    tracker = _Tracker(require_complete)
    for typ, payload in events:
        if typ not in _INTERESTING:
            continue
        if tracker.ended:
            raise InvalidLog("event_after_end_game", typ)
        obj = json.loads(payload) if isinstance(payload, str) else payload
        if typ == "start_game":
            tracker.start_game(obj)
        elif typ == "start_kyoku":
            tracker.start_kyoku(obj)
        elif typ == "reach_accepted":
            tracker.reach_accepted(obj)
        elif typ == "hora":
            tracker.settle(obj, is_hora=True)
        elif typ == "ryukyoku":
            tracker.settle(obj, is_hora=False)
        elif typ == "end_kyoku":
            tracker.end_kyoku()
        elif typ == "end_game":
            if tracker.in_kyoku:
                raise InvalidLog("missing_end_kyoku")
            tracker.ended = True
    return tracker


def content_hash(text: str) -> bytes:
    """去掉首行 start_game（含昵称、可能因编码不同而变化）后的内容哈希。"""
    body = text.lstrip()
    if body.startswith('{"type":"start_game"'):
        newline = body.find("\n")
        body = body[newline + 1:] if newline >= 0 else ""
    return hashlib.blake2b(body.strip().encode("utf-8", "surrogatepass"), digest_size=16).digest()


def extract_text(text: str) -> GameRecord:
    """从一份完整半庄的 MJAI JSONL 文本抽取 GameRecord；不合格时抛出 InvalidLog。"""
    tracker = _run(_iter_events(text.split("\n")), require_complete=True)
    if not tracker.started:
        raise InvalidLog("missing_start_game")
    if not tracker.ended:
        raise InvalidLog("missing_end_game")
    if not tracker.boundaries:
        raise InvalidLog("no_kyoku")
    final = list(tracker.scores)
    leftover = tracker.kyotaku
    ranks = ranks_from_scores(final)
    if leftover:
        final[ranks.index(0)] += 1000 * leftover  # 剩余供托归一位，不改变名次
    if sum(final) != TOTAL_POINTS:
        raise InvalidLog("final_sum", str(final))
    if len(tracker.boundaries) > 255:
        raise InvalidLog("too_many_rounds")
    return GameRecord(
        boundaries=np.asarray(tracker.boundaries, dtype=np.int16),
        final_scores=tuple(final),
        rank_by_player=ranks,
        leftover_kyotaku=leftover,
        content_hash=content_hash(text),
    )


def boundaries_from_events(events: Iterable[dict]) -> np.ndarray:
    """推理用：从已经解析的 MJAI 事件（可为进行中的半庄）取出截至目前的边界序列。

    只依赖公开事件；不要求 end_game，也不要求从东1开始（断线重连时前缀可能不完整）。
    """
    tracker = _run(((event.get("type", ""), event) for event in events), require_complete=False)
    return np.asarray(tracker.boundaries, dtype=np.int16).reshape(-1, len(BOUNDARY_FIELDS))
