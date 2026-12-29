    // Called only for the frozen, stateless, greedy v4 agent path. Each board
    // advances as soon as ALL reactions to its previous event have arrived.
    // One launch may overlap encoding on the other boards. Distinct games never
    // alias an agent's player_id_idx. Queue order cannot affect their wall seed.
    let mut todo: std::collections::VecDeque<usize> = (0..games.len()).collect();
    let mut waits = vec![0u8; games.len()];
    let mut queues = vec![Vec::<(usize, usize)>::new(); agents.len()];
    let mut busy = std::collections::VecDeque::<(usize, Vec<(usize, usize)>)>::new();
    let mut finished = 0usize;
    let mut largest = 0usize;
    let mut ready_count = 0usize;
    let mut launches = 0;
    let mut wait_ns = 0u128;
    let mut kick_ns = 0u128;
    let mut n_actions = 0usize;
    let quantum: usize = std::env::var("SPB_QUANTUM")
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(64)
        .clamp(4, 2048);
    let depth: usize = std::env::var("SPB_DEPTH")
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(2)
        .clamp(1, 2);
    while finished < games.len() {
        // Capping the outstanding work controls tail latency and memory. Avoid
        // issuing tiny batches unless no board can progress without a response.
        while ready_count < quantum {
            let Some(g) = todo.pop_front() else { break };
            let game = &mut games[g].1;
            debug_assert_eq!(waits[g], 0);
            game.poll(agents)?;
            if game.ended {
                game_results[g] = game.commit(agents)?.unwrap();
                finished += 1;
                continue;
            }
            let ctx = game.board.agent_context();
            for (seat, state) in ctx.player_states.iter().enumerate() {
                if !state.last_cans().can_act() {
                    continue;
                }
                let a = game.indexes[seat].agent_idx;
                queues[a].push((g, seat));
                waits[g] += 1;
                if queues[a].len() > ready_count {
                    largest = a;
                    ready_count = queues[a].len();
                }
            }
            ensure!(waits[g] != 0, "poll yielded no action");
        }
        // Enqueue a second, independent model on its own stream. A model
        // cannot launch twice until we consume its previous result.
        if !busy.is_empty()
            && (busy.len() >= depth
                || ready_count < quantum / 3
                || busy.iter().any(|(i, _)| *i == largest))
        {
            let (a, pending) = busy.pop_front().unwrap();
            let t = std::time::Instant::now();
            agents[a].finish_sp()?;
            wait_ns += t.elapsed().as_nanos();
            for (g, seat) in pending {
                let game = &mut games[g].1;
                let ctx = game.board.agent_context();
                let idx = game.indexes[seat];
                game.last_reactions[seat] = agents[a].get_reaction(
                    idx.player_id_idx,
                    ctx.log,
                    &ctx.player_states[seat],
                    game.invisible_state_cache[seat].take(),
                )?;
                waits[g] -= 1;
                if waits[g] == 0 {
                    todo.push_back(g);
                }
            }
        }
        if ready_count == 0 {
            ensure!(
                !busy.is_empty() || !todo.is_empty() || finished == games.len(),
                "scheduler stalled"
            );
            continue;
        }
        // Poll the boards we just released before committing a short packet.
        // Even a single board can contribute another row to the same model.
        // If none can progress the next iteration still submits immediately.
        if busy.iter().any(|(i, _)| *i == largest)
            || (ready_count < quantum && !todo.is_empty())
        {
            continue;
        }
        let t = std::time::Instant::now();
        agents[largest].start_sp()?;
        kick_ns += t.elapsed().as_nanos();
        launches += 1;
        n_actions += ready_count;
        busy.push_back((largest, std::mem::take(&mut queues[largest])));
        (largest, ready_count) = queues
            .iter()
            .enumerate()
            .map(|(i, q)| (i, q.len()))
            .max_by_key(|&(_, n)| n)
            .unwrap();
    }
    if std::env::var_os("SPB_STATS").is_some() {
        eprintln!(
            "sp_batch games={} launches={launches} actions={n_actions} prepare_ms={:.1} drain_ms={:.1}",
            games.len(),
            kick_ns as f64 / 1e6,
            wait_ns as f64 / 1e6
        );
    }
    return Ok(game_results);
