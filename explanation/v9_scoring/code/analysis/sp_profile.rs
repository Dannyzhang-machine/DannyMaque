use riichi::algo::sp::prof;
use riichi::mjai::Event;
use riichi::state::PlayerState;
use std::io::{BufRead, BufReader};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

fn main() {
    riichi::algo::shanten::ensure_init();
    riichi::algo::agari::ensure_init();
    let dir = std::env::args().nth(1).unwrap();
    let mut calls = 0u64;
    let mut ncalls_by = [0u64; 6];
    let t0 = Instant::now();
    let c0 = prof::t();
    for f in std::fs::read_dir(&dir).unwrap() {
        let f = f.unwrap().path();
        let rd = BufReader::new(flate2::read::GzDecoder::new(std::fs::File::open(&f).unwrap()));
        let events: Vec<Event> = rd.lines().map(|l| serde_json::from_str(&l.unwrap()).unwrap()).collect();
        for seat in 0..4u8 {
            let mut st = PlayerState::new(seat);
            for ev in &events {
                let cans = st.update(ev).unwrap();
                if !cans.can_act() { continue; }
                // production (gpu_sp): CPU SP only when shanten < 4 (or riichi / few tiles left)
                let cur = st.real_time_shanten();
                let _ = std::hint::black_box(st.single_player_tables());
                calls += 1;
                ncalls_by[(cur.max(-1) + 1).min(5) as usize] += 1;
            }
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    let cyc = (prof::t() - c0) as f64;
    let g = |i: usize| prof::C[i].load(Relaxed) as f64;
    println!("decisions {calls} wall {wall:.2}s  by shanten(-1..4+) {:?}", ncalls_by);
    let tot: f64 = (0..5).map(g).sum();
    println!("SP calc cycles {:.3e} = {:.1}% of loop", tot, 100. * tot / cyc);
    for s in 0..5 { println!("  shanten {s}: calls {:>8} cycles {:.3e} ({:.1}%) per call {:.0} us@3GHz  avg max_tsumo {:.1}", g(5+s), g(s), 100.*g(s)/tot, g(s)/g(5+s).max(1.)/3000., g(10+s)/g(5+s).max(1.)); }
    println!("get_score   calls {:.3e} cycles {:.1}%  per {:.0}", g(17), 100.*g(16)/tot, g(16)/g(17).max(1.));
    println!("tiles/neigh calls {:.3e} cycles {:.1}%  per {:.0}", g(24), 100.*g(23)/tot, g(23)/g(24).max(1.));
    println!("cache get   calls {:.3e} cycles {:.1}%  per {:.0}", g(19), 100.*g(18)/tot, g(18)/g(19).max(1.));
    println!("cache ins   cycles {:.1}%   slow nodes draw {:.3e} discard {:.3e}", 100.*g(22)/tot, g(20), g(21));
    println!("DP without_tegawari O(T^2) {:.1}%", 100.*g(25)/tot);
    println!("hand cache (hits, misses, size) {:?}", riichi::algo::sp::hand_cache_stats());
    let rest = tot - g(16) - g(23) - g(18) - g(22);
    println!("rest (DP arithmetic, clone, sort, etc) {:.1}%", 100.*rest/tot);
}
