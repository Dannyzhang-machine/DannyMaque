// Included in algo::sp::calc. Only the v4 observation path (no tegawari,
// no deliberate shanten regression). Nodes are interned across ALL root
// discards of a hand. Children always lie in a strictly earlier layer.
#[derive(Default)]
pub(crate) struct SpDag {
    pub(crate) obs: Vec<f32>,
    words: Vec<u32>,
    by_layer: [Vec<(u32, u32)>; 7],
    count: u32,
}
impl SpDag {
    // Three-word index entries (graph, output row, payload) in dispatch order.
    // Each graph contains its own local edges; no pointer crosses the ABI.
    pub(crate) fn pack(graphs: &mut [Self]) -> Vec<u32> {
        let base = 9 + 2 * graphs.len();
        let count: usize = graphs.iter().map(|g| g.count as usize).sum();
        let size: usize = graphs.iter().map(|g| g.words.len() + 1 + g.obs.len()).sum();
        let mut data = Vec::with_capacity(base + 3 * count + size);
        data.resize(base + 3 * count, 0);
        data[8] = count as u32;
        let mut cursor = base;
        for level in 0..7 {
            data[level] = cursor as u32;
            let mut out = 0;
            let mut offset = base + 3 * count;
            for g in graphs.iter() {
                for &(id, at) in &g.by_layer[level] {
                    data[cursor] = offset as u32;
                    data[cursor + 1] = id + out;
                    data[cursor + 2] = at + offset as u32;
                    cursor += 3;
                }
                offset += g.words.len();
                out += g.count;
            }
        }
        data[7] = cursor as u32;
        let mut out = 0;
        for (i, g) in graphs.iter_mut().enumerate() {
            if !g.words.is_empty() {
                data[9 + i] = data.len() as u32;
                g.words[2] = out;
                data.extend_from_slice(&g.words);
                out += g.count;
            }
        }
        for (i, g) in graphs.iter().enumerate() {
            assert!(g.obs.len() >= 1012);
            data[9 + graphs.len() + i] = data.len() as u32;
            data.push(g.obs.len() as u32);
            data.extend(g.obs.iter().map(|v| v.to_bits()));
        }
        assert!(data.len() < i32::MAX as usize);
        data
    }
    fn append(&mut self, level: usize, header: u32, edges: &[u32]) -> u32 {
        let idx = self.count;
        self.count += 1;
        self.by_layer[level].push((idx, self.words.len() as u32));
        self.words.push(header);
        self.words.extend_from_slice(edges);
        idx
    }
}

// Compact memo of the exact improvement mask. Ordinary and red fives are
// merged only for shanten. Wall availability and scoring stay separate.
#[derive(Clone, Copy)]
struct MaskEntry {
    hand: [u8; 34],
    tag: u8,
    valid: bool,
    mask: u64,
}
impl Default for MaskEntry {
    fn default() -> Self {
        Self {
            hand: [0; 34],
            tag: 0,
            valid: false,
            mask: 0,
        }
    }
}
thread_local! {
    static MASK_MEMO: std::cell::RefCell<Vec<MaskEntry>> =
        std::cell::RefCell::new(vec![MaskEntry::default();16384]);
}
fn best_mask(hand: &[u8; 34], len: u8, s: i8, discard: bool) -> u64 {
    use std::hash::Hasher;
    let mut h = ahash::AHasher::default();
    h.write(hand);
    let tag = len * 16 + 2 * s as u8 + u8::from(discard);
    let k = h.finish() as usize & 16383;
    MASK_MEMO.with(|cache| {
        let mut cache = cache.borrow_mut();
        let e = &mut cache[k];
        if e.valid && e.tag == tag && e.hand == *hand {
            return e.mask;
        }
        let mask = crate::algo::shanten::sp_mask(hand, len, s, discard);
        *e = MaskEntry {
            hand: *hand,
            tag,
            valid: true,
            mask,
        };
        mask
    })
}

fn sp_priority(tile: Tile) -> u32 {
    let t = tile.as_u8() as u32;
    let p = if t >= 34 {
        1
    } else if t >= 27 {
        7
    } else {
        2 + (t % 9).abs_diff(4)
    };
    p * 64 + 37 - t
}

struct Planner<'a> {
    sup: &'a SPCalculator<'a>,
    st: State,
    dag: SpDag,
    // 4 sorted discard ids in the low 24 bits, up to 3 draw ids in
    // the upper bits. The root is fixed and red fives have distinct ids.
    seen: AHashMap<u64, u32>,
}

#[inline]
fn extend(key: u64, tile: Tile, shift: u32) -> u64 {
    let x = u64::from(tile.as_u8()) + 1;
    let a = (key >> shift) & 0xffffff;
    let mut pos = 0;
    while ((a >> pos) & 63) > x {
        pos += 6;
    }
    let keep = (1u64 << pos) - 1;
    let b = (a & keep) | (x << pos) | ((a & !keep) << 6);
    debug_assert!(b <= 0xffffff);
    key ^ ((a ^ b) << shift)
}

thread_local! {
    static EDGES:std::cell::RefCell<AHashMap<u64,u32>>=std::cell::RefCell::new(AHashMap::default());
}

impl Planner<'_> {
    fn mask(&self, s: i8, discard: bool) -> u64 {
        best_mask(&self.st.tehai, self.sup.tehai_len_div3, s, discard)
    }
    fn tile(&self, i: usize) -> Tile {
        let t = must_tile!(i);
        if i < 27 && i % 9 == 4 && self.st.tehai[i] == 1 && self.st.akas_in_hand[i / 9] {
            t.akaize()
        } else {
            t
        }
    }
    fn discard(&mut self, s: i8, key: u64) -> u32 {
        if let Some(&id) = self.seen.get(&key) {
            return id;
        }
        let mut mask = self.mask(s, true);
        let mut edges = [0; 28];
        let mut n = 0;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let t = self.tile(i);
            self.st.discard(t);
            edges[n * 2] = self.draw(s, extend(key, t, 0));
            edges[n * 2 + 1] = sp_priority(t);
            self.st.undo_discard(t);
            n += 1;
        }
        assert!(n > 0);
        let id = self
            .dag
            .append(2 * s as usize + 1, n as u32, &edges[..2 * n]);
        self.seen.insert(key, id);
        id
    }
    fn draw(&mut self, s: i8, key: u64) -> u32 {
        if let Some(&id) = self.seen.get(&key) {
            return id;
        }
        let mut mask = self.mask(s, false);
        let mut edges = [0u32; 3 * 37];
        let mut n = 0usize;
        let mut total = 0u32;
        let mut used = 0usize;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let count = self.st.tiles_in_wall[i];
            if count == 0 {
                continue;
            }
            total += count as u32;
            let red = i < 27 && i % 9 == 4 && self.st.akas_in_wall[i / 9];
            let tile = must_tile!(i);
            for aka in 0..=u8::from(red) {
                let c = if aka == 1 { 1 } else { count - u8::from(red) };
                if c == 0 {
                    continue;
                }
                let t = if aka == 1 { tile.akaize() } else { tile };
                self.st.deal(t);
                edges[used] = c as u32;
                if s > 0 {
                    edges[used + 1] = self.discard(s - 1, extend(key, t, 24));
                    used += 2;
                    n += 1;
                } else if let Some(points) = self.get_score(t) {
                    edges[used + 1] = points[0];
                    edges[used + 2] = points[1];
                    used += 3;
                    n += 1;
                }
                self.st.undo_deal(t);
            }
        }
        let id = self
            .dag
            .append(2 * s as usize, n as u32 | (total << 8), &edges[..used]);
        self.seen.insert(key, id);
        id
    }
    fn root(&mut self, s: i8, t: Option<Tile>) {
        let mut mask = self.mask(s, false);
        let mut required = 0u64;
        let mut n = 0u32;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let c = self.st.tiles_in_wall[i];
            if c > 0 {
                required |= 1u64 << i;
                n += c as u32;
            }
        }
        let id = self.draw(s, t.map_or(0, |tile| extend(0, tile, 0)));
        let pos = 3 + self.dag.words[1] as usize * 4;
        self.dag.words[1] += 1;
        self.dag.words[pos] = id;
        self.dag.words[pos + 1] = t
            .map(|v| (v.deaka().as_u8() as u32) << 20 | n << 10 | sp_priority(v))
            .unwrap_or(0);
        self.dag.words[pos + 2] = required as u32;
        self.dag.words[pos + 3] = (required >> 32) as u32;
    }
    // SCORE_METHOD
}
impl SPCalculator<'_> {
    pub(crate) fn make_dag(&self, init: InitState, discard: bool, h: u8, s: i8) -> Result<SpDag> {
        ensure!((0..=3).contains(&s) && (1..=17).contains(&h));
        ensure!(init.tehai.iter().sum::<u8>() == self.tehai_len_div3 * 3 + 1 + u8::from(discard));
        ensure!(
            init.tehai
                .iter()
                .zip(init.tiles_seen)
                .all(|(&a, b)| a <= b && b <= 4)
        );
        let st = State::from(init);
        let flags = st.sum_left_tiles() as u32
            | (h as u32) << 8
            | (s as u32) << 16
            | (discard as u32) << 20
            | ((self.is_menzen && self.prefer_riichi) as u32) << 21
            | (self.calc_double_riichi as u32) << 22
            | (self.calc_haitei as u32) << 23;
        let mut p = Planner {
            sup: self,
            st,
            dag: SpDag::default(),
            seen: EDGES.with(|c| c.take()),
        };
        p.dag.words.resize(3 + 14 * 4, 0);
        p.dag.words[0] = flags;
        if discard {
            let mut mask = p.mask(s, true);
            while mask != 0 {
                let i = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let t = p.tile(i);
                p.st.discard(t);
                p.root(s, Some(t));
                p.st.undo_discard(t);
            }
        } else {
            p.root(s, None);
        }
        ensure!(p.dag.words[1] > 0);
        p.seen.clear();
        if p.seen.capacity() < 262144 {
            EDGES.with(|c| c.replace(p.seen));
        }
        Ok(p.dag)
    }
}
