use riichi::mjai::Event;
use riichi::state::PlayerState;
use std::io::{BufRead, BufReader, Write};
use std::time::Instant;
fn main() {
    riichi::algo::shanten::ensure_init();
    riichi::algo::agari::ensure_init();
    let a: Vec<String> = std::env::args().collect();
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[2]).unwrap());
    let mut files: Vec<_> = std::fs::read_dir(&a[1]).unwrap().map(|f| f.unwrap().path()).collect();
    files.sort();
    let mut secs = 0f64; let mut n = 0u64;
    for f in files {
        let rd = BufReader::new(flate2::read::GzDecoder::new(std::fs::File::open(&f).unwrap()));
        let events: Vec<Event> = rd.lines().map(|l| serde_json::from_str(&l.unwrap()).unwrap()).collect();
        for seat in 0..4u8 {
            let mut st = PlayerState::new(seat);
            for ev in &events {
                let cans = st.update(ev).unwrap();
                if !cans.can_act() { continue; }
                let t = Instant::now();
                let r = st.single_player_tables();
                secs += t.elapsed().as_secs_f64(); n += 1;
                match r { Ok(t) => writeln!(out, "{:?}", t.max_ev_table).unwrap(), Err(e) => writeln!(out, "ERR {e}").unwrap() }
            }
        }
    }
    eprintln!("calls {n} sp_seconds {secs:.3}");
}
