use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha12Rng;
use std::io::{self, BufRead};

fn main() {
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let (seed, n) = line.split_once(' ').unwrap();
        let mut permutation: Vec<u8> = (0..n.parse::<u8>().unwrap()).collect();
        permutation.shuffle(&mut ChaCha12Rng::seed_from_u64(seed.parse().unwrap()));
        println!("{permutation:?}");
    }
}
