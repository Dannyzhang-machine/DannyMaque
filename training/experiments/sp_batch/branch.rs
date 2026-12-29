#[pymethods]
impl PrefixCache {
    fn _sp_roots<'py>(
        &self, start: usize, end: usize, verify: bool, py: Python<'py>,
    ) -> Result<(
        Bound<'py, numpy::PyArray2<bool>>,
        Bound<'py, PyArray1<u32>>,
        Option<Bound<'py, numpy::PyArray3<f32>>>,
    )> {
        use crate::algo::sp::SpDag;
        use ndarray::prelude::*;
        ensure!(start < end && end <= self.entries.len(), "invalid root range");
        let roots = &self.entries[start..end];
        let (mask, packet, reference) = py.allow_threads(|| -> Result<_> {
            let rows = roots.par_iter().enumerate().map(|(i, root)| {
                ensure!(root.valid, "invalid prefix {}: {:?}", start+i, root.error);
                let ctx = root.board.agent_context();
                Ok(ctx.player_states[root.decision_seat as usize].sp_sample(false, verify))
            }).collect::<Result<Vec<_>>>()?;
            let mut dags = Vec::with_capacity(rows.len());
            let mut masks = Array2::default((rows.len(), crate::consts::ACTION_SPACE));
            let mut refs = verify.then(|| Array3::zeros((rows.len(), OBS_V4_CHANNELS, OBS_TILES)));
            for (i, (sample, legal, expected)) in rows.into_iter().enumerate() {
                dags.push(sample);
                masks.row_mut(i).assign(&legal);
                if let Some(ref mut dst) = refs {
                    dst.index_axis_mut(Axis(0), i).assign(&expected.unwrap());
                }
            }
            Ok((masks, SpDag::pack(&mut dags), refs))
        })?;
        Ok((
            numpy::PyArray2::from_owned_array(py, mask),
            PyArray1::from_vec(py, packet),
            reference.map(|a| numpy::PyArray3::from_owned_array(py, a)),
        ))
    }
}

// The model is fixed for the lifetime of this wave. Each engine has its own
// lookup tables keyed by the full *observable* state (including the seat).
// No wall, opponent hand, score target or other engine enters the lookup.
type Request = (usize, usize); // job, seat

#[derive(Default)]
struct BranchQueue {
    ready: Vec<Request>,
    rows: usize,
    pending: AHashMap<PlayerState, Vec<Request>>,
    recent: AHashMap<PlayerState, Event>,
}

fn run_sp_branches(all: &mut [Job], agents: &mut [Box<dyn BatchAgent>]) -> Result<()> {
    let setting = |key, default| std::env::var(key).ok()
        .and_then(|x| x.parse::<usize>().ok()).unwrap_or(default);
    let quantum = setting("SPB_BRANCH_ROWS", 256).clamp(4, 2048);
    // BatchSP owns two upload/result buffers. Always retire in launch order.
    let depth = setting("SPB_DEPTH", 2).clamp(1, 2);
    let capacity = setting("SPB_BRANCH_CACHE", 8192).min(65536);
    let mut queues: Vec<_> = (0..agents.len()).map(|_| BranchQueue::default()).collect();
    let mut busy = VecDeque::<(usize, Vec<Request>)>::new();
    let mut todo: VecDeque<_> = (0..all.len()).collect();
    let mut waits = vec![0u8; all.len()];
    let mut finished = 0;
    let (mut hits, mut merged, mut launches, mut rows) = (0usize, 0usize, 0usize, 0usize);

    while finished < all.len() {
        // A forced move may leave no other responders. Poll that board again
        // without manufacturing a model request or consuming a draw twice.
        while queues.iter().all(|q| q.rows < quantum) {
            let Some(g) = todo.pop_front() else { break };
            debug_assert_eq!(waits[g], 0);
            let job = &mut all[g];
            job.poll::<true>(agents)?;
            if job.phase == Phase::Done {
                finished += 1;
                continue;
            }
            let ctx = job.board.agent_context();
            for (p, state) in ctx.player_states.iter().enumerate() {
                if !job.from_agent[p] {
                    continue;
                }
                let idx = job.indexes[p];
                let a = idx.agent_idx;
                let q = &mut queues[a];
                if capacity > 0 {
                    if let Some(event) = q.recent.get(state) {
                        job.last_reactions[p] = EventExt::no_meta(event.clone());
                        job.free_decisions += 1;
                        hits += 1;
                        continue;
                    }
                    if let Some(followers) = q.pending.get_mut(state) {
                        followers.push((g, p));
                        waits[g] += 1;
                        merged += 1;
                        continue;
                    }
                    q.pending.insert(state.clone(), Vec::new());
                }
                agents[a].set_scene(idx.player_id_idx, ctx.log, state, None)?;
                q.ready.push((g, p));
                waits[g] += 1;
                // Count encoded rows, not players. Forced discards use zero,
                // and a separate kan selection may use a second row.
                q.rows = agents[a].sp_rows();
            }
            if waits[g] == 0 {
                todo.push_back(g);
            }
        }

        let next = queues.iter().enumerate().filter(|(_, q)| !q.ready.is_empty())
            .max_by_key(|(_, q)| q.rows).map(|(a, q)| (a, q.rows));
        if let Some((a, n)) = next
            && busy.len() < depth && !busy.iter().any(|(b, _)| *b == a)
            && (n >= quantum || busy.is_empty())
        {
            agents[a].start_sp()?;
            busy.push_back((a, mem::take(&mut queues[a].ready)));
            queues[a].rows = 0;
            launches += 1;
            rows += n;
            continue;
        }
        if finished == all.len() {
            break;
        }
        let Some((a, requests)) = busy.pop_front() else { bail!("branch scheduler stalled") };
        agents[a].finish_sp()?;
        let q = &mut queues[a];
        for (g, p) in requests {
            let job = &all[g];
            let idx = job.indexes[p];
            let ctx = job.board.agent_context();
            let state = &ctx.player_states[p];
            let reply = agents[a].get_reaction(idx.player_id_idx, ctx.log, state, None)?;
            let followers = if capacity > 0 {
                let (key, followers) = q.pending.remove_entry(state).expect("missing SP request");
                if q.recent.len() >= capacity {
                    q.recent.clear();
                }
                q.recent.insert(key, reply.event.clone());
                followers
            } else {
                Vec::new()
            };
            for (j, seat) in followers.into_iter().chain([(g, p)]) {
                all[j].last_reactions[seat] = EventExt::no_meta(reply.event.clone());
                all[j].free_decisions += 1;
                waits[j] -= 1;
                if waits[j] == 0 {
                    todo.push_back(j);
                }
            }
        }
    }
    if std::env::var_os("SPB_STATS").is_some() {
        eprintln!("sp_branch jobs={} launches={launches} rows={rows} hits={hits} merged={merged}", all.len());
    }
    Ok(())
}
