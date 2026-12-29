// Standalone adapter to the production integer evaluator. The sole tile macro
// used by shanten.rs enumerates the thirteen terminal and honor tile indices.
#[macro_export]
macro_rules! tuz {
    (1m, 9m, 1p, 9p, 1s, 9s, E, S, W, N, P, F, C) => {
        [0usize, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]
    };
}
#[path = "../../libriichi/src/algo/shanten.rs"]
mod shanten;

#[cfg(suit_diff)]
fn main() {
    let mut seed = 93941u64;
    for m in 0..=4 {
        for case in 0usize..4000 {
            let mut hand = [0; 34];
            for _ in 0..3*m+1+(case%2) as u8 {
                loop {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let i = ((seed >> 32) % 34) as usize;
                    if hand[i] < 4 { hand[i] += 1; break; }
                }
            }
            for discard in [false, true] {
                let values = shanten::neighbors(&hand, m, discard);
                for (i, v) in values.iter().enumerate() {
                    if discard && hand[i] == 0 { assert_eq!(*v, 127); continue; }
                    let mut other = hand;
                    if discard { other[i] -= 1; } else { other[i] += 1; }
                    assert_eq!(*v, shanten::calc_all(&other, m), "{hand:?}, {i}, {m}");
                }
            }
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn neighbors(rows: *const u8, n: usize, output: *mut i8) {
    for (row, out) in std::slice::from_raw_parts(rows, n * 36).chunks_exact(36)
        .zip(std::slice::from_raw_parts_mut(output, n * 34).chunks_exact_mut(34)) {
        let mut hand = [0u8; 34];
        hand.copy_from_slice(&row[..34]);
        let discard = row[35] != 0;
        for tile in 0..34 {
            let count = hand[tile];
            out[tile] = if discard && count == 0 { 127 } else {
                hand[tile] = if discard { count - 1 } else { count + 1 };
                let result = shanten::calc_all(&hand, row[34]);
                hand[tile] = count;
                result
            };
        }
    }
}
