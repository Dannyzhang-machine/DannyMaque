// Sparse encoder for the GPU path. The first 1012 words hold per-row
// defaults. Exceptions are unique (flat index,value) pairs. This preserves
// assignment order, including later overwrite of a whole row.
struct ObsRows {
    dense: Option<Simple2DArray<34, f32>>,
    mask: Vec<u64>,
    values: Vec<f32>,
}
impl ObsRows {
    fn new(n: usize, compact: bool) -> Self {
        if compact {
            assert_eq!(n, 1012);
            let mut v = Vec::with_capacity(2048);
            v.resize(n, 0.);
            Self {
                dense: None,
                mask: vec![0; n],
                values: v,
            }
        } else {
            Self {
                dense: Some(Simple2DArray::new(n)),
                mask: Vec::new(),
                values: Vec::new(),
            }
        }
    }
    #[inline]
    fn rows(&self) -> usize {
        self.dense.as_ref().map_or(self.mask.len(), |a| a.rows())
    }
    fn get(&self, r: usize, c: usize) -> f32 {
        if let Some(arr) = &self.dense {
            return arr.get(r, c);
        }
        if self.mask[r] & (1 << c) != 0 {
            for p in self.values[1012..].chunks_exact(2).rev() {
                if p[0] as usize == r * 34 + c {
                    return p[1];
                }
            }
        }
        self.values[r]
    }
    #[inline]
    fn fill(&mut self, r: usize, x: f32) {
        if let Some(arr) = &mut self.dense {
            arr.fill(r, x);
            return;
        }
        if self.mask[r] != 0 {
            for p in self.values[1012..].chunks_exact_mut(2) {
                if p[0] as usize / 34 == r {
                    p[1] = x;
                }
            }
        }
        self.values[r] = x;
    }
    fn fill_rows(&mut self, r: usize, n: usize, x: f32) {
        for i in r..r + n {
            self.fill(i, x);
        }
    }
    #[inline]
    fn assign(&mut self, r: usize, c: usize, x: f32) {
        if let Some(arr) = &mut self.dense {
            arr.assign(r, c, x);
            return;
        }
        assert!(c < 34);
        let i = r * 34 + c;
        if self.mask[r] & (1 << c) != 0 {
            for p in self.values[1012..].chunks_exact_mut(2).rev() {
                if p[0] as usize == i {
                    p[1] = x;
                    return;
                }
            }
            unreachable!();
        }
        if self.values[r] == x {
            return;
        }
        self.mask[r] |= 1 << c;
        self.values.push(i as f32);
        self.values.push(x);
    }
    fn assign_rows(&mut self, r: usize, c: usize, n: usize, x: f32) {
        for i in r..r + n {
            self.assign(i, c, x);
        }
    }
    fn build(self) -> Array2<f32> {
        if let Some(arr) = self.dense {
            return arr.build();
        }
        Array2::from_shape_vec((1, self.values.len()), self.values).unwrap()
    }
}

impl PlayerState {
    // Both replay roots and live seats use exactly the same feature builder.
    pub(crate) fn sp_sample(
        &self, kan: bool, verify: bool,
    ) -> (crate::algo::sp::SpDag, Array1<bool>, Option<Array2<f32>>) {
        let dag = if !cpu_sp() && (0..=3).contains(&self.real_time_shanten()) {
            self.batch_dag().ok()
        } else {
            None
        };
        let (obs, mask) = self.encode_dag(kan, dag.is_some());
        let reference = verify.then(|| {
            let (expected, legal) = self.encode_obs(4, kan);
            assert_eq!(legal, mask);
            expected
        });
        let mut sample = dag.unwrap_or_default();
        sample.obs = obs.into_raw_vec_and_offset().0;
        (sample, mask, reference)
    }
}
