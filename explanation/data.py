"""Build zero-leakage v4 observation datasets for all 3 opponents from arena or human logs.

Supports:
1. Generated arena directories (`tables.py` output).
2. Individual-tracked Tenhou human archives (`--human-tars` + `--profile human_profile.json`)
   mapping selected high-volume players to anonymized IDs (`H01..H06`) with strict temporal
   train/valid (2024-2025) vs future test (2026) separation.
3. Single human `.tar` or JSON manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from common import (
    BASE,
    TILES,
    events,
    genbutsu_from_obs,
    iter_tar_games,
    load_libriichi,
    opp_open_count_from_obs,
    opp_riichi_from_obs,
    read,
    save,
    split,
)
from tables import games


def restore(prefix: list[dict], seat: int):
    state = load_libriichi().state.PlayerState(seat)
    for e in prefix:
        state.update(json.dumps(e))
    return state


def observations(log: list[dict], *, seat_filter: int | None = None, index_filter: set[int] | None = None):
    """Yield (event_idx, prefix, states[4], actor_seat, obs(1012,34), mask(46)) right before each dahai."""
    lib = load_libriichi()
    states = [lib.state.PlayerState(i) for i in range(4)]
    prefix: list[dict] = []
    for index, e in enumerate(log):
        if e["type"] == "start_kyoku":
            prefix = []
        if e["type"] == "dahai":
            seat = e["actor"]
            if (seat_filter is None or seat == seat_filter) and (index_filter is None or index in index_filter):
                state = states[seat]
                obs, mask = state.encode_obs(4, False)
                obs_arr = np.asarray(obs, dtype=np.float32)
                mask_arr = np.asarray(mask, dtype=bool)
                tile_idx = TILES.index(e["pai"])
                if mask_arr[tile_idx]:
                    yield index, prefix, states, seat, obs_arr, mask_arr
                elif not prefix or prefix[-1]["type"] not in ("dora", "reach_accepted"):
                    raise ValueError(f"Discard {e['pai']} at event {index} inconsistent with replay mask")
        prefix.append(e)
        raw = json.dumps(e)
        for state in states:
            state.update(raw)


def all_opponent_labels(prefix: list[dict], states: list, seat: int, mask: np.ndarray):
    """Compute exact hidden labels for all 3 opponents (rel seats 1, 2, 3) AFTER public obs encoding."""
    tenpai = np.zeros(3, dtype=bool)
    waits = np.zeros((3, 34), dtype=bool)
    ron = np.zeros((3, 34), dtype=bool)
    legal = np.zeros(34, dtype=bool)
    legal_actions = np.flatnonzero(mask[:37])
    for a in legal_actions:
        legal[BASE[a]] = True

    rep_action: dict[int, int] = {}
    for a in legal_actions:
        rep_action.setdefault(int(BASE[a]), int(a))
    last_tsumo = states[seat].last_self_tsumo()

    for rel in range(3):
        target = (seat + rel + 1) % 4
        st = states[target]
        w = np.asarray(list(st.waits), dtype=bool)
        waits[rel] = w
        tenpai[rel] = bool(w.any())
        if tenpai[rel] and not st.at_furiten:
            for base_t, act in rep_action.items():
                if not w[base_t]:
                    continue
                judge = restore(prefix, target)
                pai = TILES[act]
                cans = judge.update(
                    json.dumps(dict(type="dahai", actor=seat, pai=pai, tsumogiri=(last_tsumo == pai)))
                )
                ron[rel, base_t] = bool(cans.can_ron_agari)

    any_ron = ron.any(axis=0)
    return tenpai, waits, ron, any_ron, legal


def _canonical_digest(log: list[dict]) -> str:
    canonical = [{k: v for k, v in e.items() if k not in ("meta", "names", "id")} for e in log]
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


def _extract_game(log: list[dict], seat_names: list[str], stride: int = 1):
    obs_list, tenpai_list, waits_list, ron_list, any_ron_list = [], [], [], [], []
    legal_list, genbutsu_list, opp_list, meta_list, where_list = [], [], [], [], []

    step = 0
    for index, prefix, states, seat, obs, mask in observations(log):
        if np.unique(BASE[np.flatnonzero(mask[:37])]).size < 2:
            continue
        step += 1
        if stride > 1 and (step - 1) % stride != 0:
            continue
        gb = genbutsu_from_obs(obs)
        any_riichi = int(opp_riichi_from_obs(obs).any())
        any_open = int((opp_open_count_from_obs(obs) > 0).any())
        tenpai, waits, ron, any_ron, legal = all_opponent_labels(prefix, states, seat, mask)

        obs_list.append(obs.astype(np.float16))
        tenpai_list.append(tenpai)
        waits_list.append(waits)
        ron_list.append(ron)
        any_ron_list.append(any_ron)
        legal_list.append(legal)
        genbutsu_list.append(gb)
        opp_list.append([seat_names[(seat + rel + 1) % 4] for rel in range(3)])
        meta_list.append([int(states[seat].at_turn), int(states[seat].shanten), any_riichi, any_open])
        where_list.append([index, seat])

    if not obs_list:
        return None
    return dict(
        obs=np.stack(obs_list, axis=0),
        tenpai=np.stack(tenpai_list, axis=0),
        waits=np.stack(waits_list, axis=0),
        ron=np.stack(ron_list, axis=0),
        any_ron=np.stack(any_ron_list, axis=0),
        legal=np.stack(legal_list, axis=0),
        genbutsu=np.stack(genbutsu_list, axis=0),
        opponents=np.asarray(opp_list),
        meta=np.asarray(meta_list, dtype=np.int16),
        where=np.asarray(where_list, dtype=np.int32),
    )


def _split_for_mode(digest: str, mode: str) -> str:
    if mode == "test":
        return "test"
    if mode == "human":
        return "human"
    if mode == "train_valid":
        return "valid" if int(digest[:8], 16) % 10 == 0 else "train"
    return split(digest)


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=True)
    index_path = args.out / "index.json"
    rows = read(index_path) if (args.append and index_path.exists()) else []
    seen_digests = {Path(r["file"]).stem for r in rows}

    tars = list(args.human_tars or [])
    if args.human_tar:
        tars.append(args.human_tar)

    if tars:
        selected_map = read(args.profile)["selected_map"] if args.profile else {}
        sel_counts = defaultdict(int)
        bg_count = 0
        default_label = args.human_label or ("other_human" if selected_map else tars[0].stem)

        for tar_path in tars:
            for member, file_sha, log in iter_tar_games(tar_path, limit=args.limit):
                raw_names = log[0].get("names", []) if log and log[0].get("type") == "start_game" else []
                if len(raw_names) != 4:
                    continue
                mapped = [selected_map.get(nm, default_label) for nm in raw_names]
                sel_in_game = [m for m in mapped if m != default_label]

                if selected_map:
                    if sel_in_game:
                        if args.max_selected_games and all(sel_counts[m] >= args.max_selected_games for m in sel_in_game):
                            continue
                    else:
                        if args.only_selected:
                            continue
                        if args.bg_games and bg_count >= args.bg_games:
                            continue

                digest = _canonical_digest(log)
                if digest in seen_digests:
                    continue
                try:
                    pack = _extract_game(log, mapped, stride=args.stride)
                except Exception:
                    continue
                if pack is None:
                    continue
                seen_digests.add(digest)
                if sel_in_game:
                    for m in set(sel_in_game):
                        sel_counts[m] += 1
                else:
                    bg_count += 1

                dest = args.out / f"{digest}.npz"
                np.savez_compressed(dest, **pack)
                rows.append(dict(
                    file=dest.name,
                    block=digest,
                    split=_split_for_mode(digest, args.human_split),
                    seats=mapped,
                    samples=int(len(pack["obs"])),
                    origin=args.origin or tar_path.name,
                    license=args.license or "see-training-data-readme",
                    source=f"{tar_path.resolve()}::{member}",
                    sha256=file_sha,
                ))
                if (
                    selected_map
                    and args.max_selected_games
                    and len(sel_counts) == len(set(selected_map.values()))
                    and all(v >= args.max_selected_games for v in sel_counts.values())
                    and (args.only_selected or (args.bg_games and bg_count >= args.bg_games))
                ):
                    break
    elif args.human:
        entries = read(args.source)
        source_dir = args.source.parent
        if any(not g.get("origin") or not g.get("license") for g in entries):
            raise ValueError("Human manifest entries require log, origin, and license fields")
        for g in entries[: args.limit or None]:
            path = source_dir / g["log"]
            log = events(path)
            digest = _canonical_digest(log)
            if digest in seen_digests:
                continue
            seen_digests.add(digest)
            label = g.get("label", args.human_label or "human")
            pack = _extract_game(log, [label] * 4, stride=args.stride)
            if pack is None:
                continue
            dest = args.out / f"{digest}.npz"
            np.savez_compressed(dest, **pack)
            rows.append(dict(
                file=dest.name,
                block=digest,
                split=_split_for_mode(digest, args.human_split),
                seats=[label] * 4,
                samples=int(len(pack["obs"])),
                origin=g["origin"],
                license=g["license"],
                source=str(path.resolve()),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            ))
    else:
        entries = list(games(args.source))
        for g in entries[: args.limit or None]:
            path = args.source / g["log"]
            log = events(path)
            digest = _canonical_digest(log)
            if digest in seen_digests:
                continue
            seen_digests.add(digest)
            block = str(g["seed"])
            pack = _extract_game(log, list(g["seats"]), stride=args.stride)
            if pack is None:
                continue
            dest = args.out / f"{digest}.npz"
            np.savez_compressed(dest, **pack)
            rows.append(dict(
                file=dest.name,
                block=block,
                split=split(block),
                seats=list(g["seats"]),
                samples=int(len(pack["obs"])),
                origin="frozen-arena",
                license="project-generated",
                source=str(path.resolve()),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            ))

    save(index_path, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, nargs="?", help="Arena dir or human manifest JSON (omit with --human-tar(s))")
    p.add_argument("out", type=Path)
    p.add_argument("--human", action="store_true")
    p.add_argument("--human-tar", type=Path)
    p.add_argument("--human-tars", nargs="+", type=Path)
    p.add_argument("--profile", type=Path, help="human_profile.json from human_styles.py")
    p.add_argument("--human-label", default="")
    p.add_argument("--human-split", choices=["human", "split", "train_valid", "test"], default="human")
    p.add_argument("--only-selected", action="store_true")
    p.add_argument("--max-selected-games", type=int, default=0, help="Cap extracted games per selected player")
    p.add_argument("--bg-games", type=int, default=0, help="Cap background other_human games")
    p.add_argument("--append", action="store_true", help="Append to existing index.json (e.g., add 2026 test split)")
    p.add_argument("--origin", default="")
    p.add_argument("--license", default="")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    args = p.parse_args()
    if not args.human_tar and not args.human_tars and args.source is None:
        p.error("Provide source, --human-tar, or --human-tars")
    prepare(args)
