// Inside algo::shanten. For each meld allocation, keep the union of
// tiles whose +/-1 change attains the optimal distance. The four suits
// can be factored as (m,p) and (s,z). Exact key comparisons on every hit.
#[derive(Clone, Copy, Default)]
struct Frontier {
    key: u64,
    cost: [u8; 10],
    add: [u32; 10],
    remove: [u32; 10],
}
impl Frontier {
    #[inline]
    fn merge(&mut self, a: &Self, b: &Self, k: usize, i: usize, j: usize) {
        let cost = a.cost[i] + b.cost[j];
        if cost > self.cost[k] {
            return;
        }
        let plus = a.add[i] | (b.add[j] << 9);
        let minus = a.remove[i] | (b.remove[j] << 9);
        if cost < self.cost[k] {
            self.cost[k] = cost;
            self.add[k] = plus;
            self.remove[k] = minus;
        } else {
            self.add[k] |= plus;
            self.remove[k] |= minus;
        }
    }
}
struct Parts {
    groups: Vec<Frontier>,
    halves: Vec<Frontier>,
}
thread_local! {
    static PARTS:std::cell::RefCell<Parts>=std::cell::RefCell::new(Parts{
        groups:vec![Frontier::default();4096],halves:vec![Frontier::default();8192]
    });
}
impl Parts {
    #[inline]
    fn group(&mut self, id: usize, honors: bool) -> Frontier {
        let key = 1 + 2 * id as u64 + honors as u64;
        let p = &mut self.groups[(key.wrapping_mul(0x9e3779b97f4a7c15) >> 52) as usize];
        if p.key == key {
            return *p;
        }
        let table = if honors { &JIHAI_TABLE } else { &SUHAI_TABLE };
        let mut v = Frontier {
            key,
            cost: table.get(id).copied().unwrap_or_default(),
            ..Default::default()
        };
        let mut power = 1;
        for t in (0..if honors { 7 } else { 9 }).rev() {
            let c = id / power % 5;
            if c < 4 {
                let new = table.get(id + power).copied().unwrap_or_default();
                for k in 0..10 {
                    v.add[k] |= u32::from(new[k] < v.cost[k]) << t;
                }
            }
            if c > 0 {
                let new = table.get(id - power).copied().unwrap_or_default();
                for k in 0..10 {
                    v.remove[k] |= u32::from(new[k] == v.cost[k]) << t;
                }
            }
            power *= 5;
        }
        *p = v;
        v
    }
    #[inline]
    fn half(&mut self, x: usize, y: usize, honors: bool) -> &Frontier {
        let key = 1 + (x as u64) + ((y as u64) << 21) + ((honors as u64) << 42);
        let k = (key.wrapping_mul(0x9e3779b97f4a7c15) >> 51) as usize;
        if self.halves[k].key != key {
            let a = self.group(x, false);
            let b = self.group(y, honors);
            let mut v = Frontier {
                key,
                cost: [255; 10],
                ..Default::default()
            };
            for m in 0..5 {
                for j in 0..=m {
                    v.merge(&a, &b, m, j, m - j);
                    v.merge(&a, &b, m + 5, j + 5, m - j);
                    v.merge(&a, &b, m + 5, j, m - j + 5);
                }
            }
            self.halves[k] = v;
        }
        &self.halves[k]
    }
}
#[inline]
pub(crate) fn sp_mask(hand: &[u8; 34], m: u8, s: i8, discard: bool) -> u64 {
    // Special hands have a different distance law and nonstandard early
    // returns in calc_all, so use the same exact reference in their tie band.
    if m == 4 && (calc_chitoi(hand) <= s || calc_kokushi(hand) <= s) {
        let v = neighbors(hand, m, discard);
        let mut mask = 0;
        for i in 0..34 {
            if (discard && v[i] == s && hand[i] > 0) || (!discard && v[i] == s - 1 && hand[i] < 4) {
                mask |= 1u64 << i;
            }
        }
        return mask;
    }
    PARTS.with(|c| {
        let mut c = c.borrow_mut();
        let a = *c.half(sum_tiles(&hand[..9]), sum_tiles(&hand[9..18]), false);
        let b = c.half(sum_tiles(&hand[18..27]), sum_tiles(&hand[27..]), true);
        let (la, lb) = if discard {
            (&a.remove, &b.remove)
        } else {
            (&a.add, &b.add)
        };
        let mut mask = 0;
        for i in 0..=m as usize {
            let j = m as usize - i;
            if a.cost[i] + b.cost[j + 5] == (s + 1) as u8 {
                mask |= la[i] as u64 | (lb[j + 5] as u64) << 18;
            }
            if a.cost[i + 5] + b.cost[j] == (s + 1) as u8 {
                mask |= la[i + 5] as u64 | (lb[j] as u64) << 18;
            }
        }
        mask
    })
}
