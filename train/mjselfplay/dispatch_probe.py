"""Compare per-GPU resident opponents on identical branch jobs."""
import json
import statistics
import shutil
import numpy as np
import torch


def choose_dispatch(brancher, logs, specs, batch, selected, iteration, out):
    from .engines import CUDA_GRAPH_LOCK
    count = min(256, len(selected['rows']))
    subset = {key: selected[key][:count] for key in ('rows', 'cand')}
    # Keep a small real workload for isolated native-code correctness/throughput checks.
    fixture_rows = subset['rows']
    fixture_batch = {k: batch[k][fixture_rows].cpu() for k in ('game_ref', 'seat', 'kyoku', 'event_idx')}
    game_ids = set(fixture_batch['game_ref'].tolist())
    torch.save(dict(batch=fixture_batch, selected=dict(rows=np.arange(count), cand=subset['cand']),
                    logs={i: (logs[i].text(), logs[i].learner_seats) for i in game_ids},
                    specs=specs, iteration=iteration, branch_config=dict(brancher.cfg)), out/'perf_fixture.pt')
    shutil.copy2(out/'last.pt', out/'perf_fixture_checkpoint.pt')
    original_slots = [w['slot'] for w in brancher.workers]
    shared_slots = [-1000 - w['device'].index for w in brancher.workers]
    original_cache = brancher.league.max_cached
    modes = {'baseline': (False, original_cache, original_slots),
             'shared': (False, 6, shared_slots), 'shared_grouped': (True, 6, shared_slots)}
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all()
    rates = {key: [] for key in modes}
    valid = {key: True for key in modes}
    reference = None
    records = []
    winner = 'baseline'
    def configure(name):
        grouped, cached, slots = modes[name]
        brancher.cfg['group_by_opponent'] = grouped
        brancher.league.max_cached = cached
        with CUDA_GRAPH_LOCK:
            # No branch worker is running here. Drop inactive pools to bound VRAM.
            for key in list(brancher.league._cache):
                if key >= 1000 or key <= -1000:
                    del brancher.league._cache[key]
        for w, slot in zip(brancher.workers, slots):
            w['slot'] = slot
    try:
        names = list(modes)
        for cycle, order in enumerate((names, names[::-1], names)):
            for name in order:
                configure(name)
                result = brancher.run(logs, specs, batch, subset, iteration, max_seconds=120)
                from . import trace
                trace.current().heartbeat()
                u = result['u']
                complete = result['done'] == count and result['errors'] == 0 and np.isfinite(u[subset['cand'] >= 0]).all()
                if reference is None:
                    reference = u.copy()
                consistent = np.allclose(reference, u, rtol=1e-5, atol=1e-6, equal_nan=True)
                valid[name] &= bool(complete and consistent)
                speed = result['jobs'] / max(result['seconds'], 1e-6)
                if cycle:
                    rates[name].append(speed)
                record = dict(cycle=cycle, mode=name, jobs=result['jobs'], seconds=result['seconds'],
                              jobs_per_second=speed, complete=bool(complete), consistent=bool(consistent))
                records.append(record)
                print('dispatch_probe', json.dumps(record), flush=True)
        choices = [name for name in modes if valid[name]]
        if valid['baseline'] and choices:
            fastest = max(choices, key=lambda name: statistics.mean(rates[name]))
            if statistics.mean(rates[fastest]) > 1.05 * statistics.mean(rates['baseline']):
                winner = fastest
        grouped, cached, _ = modes[winner]
        data = dict(device_locks=0, grouped=grouped, max_cached=cached, shared_greedy=winner!='baseline',
                    winner=winner, roots=count, iteration=iteration, rates=rates, validated=valid,
                    records=records, capture_safety='unchanged_global_lock')
        path = out / 'dispatch_choice.json'
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(path)
    finally:
        configure(winner)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state_all(cuda_rng)
        (out / 'benchmark_dispatch').unlink(missing_ok=True)
