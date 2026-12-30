//! Gather fixed-axis ranks in blocks of eight. Each rank contributes a
//! vector of offsets to the fixed interaction tables and mixed strips.
use super::{Axis, Cells, Limb};
use std::arch::x86_64::{
    __m256i, __m512d, __m512i, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LT_OQ, _CMP_UNORD_Q, _mm_storeu_si128,
    _mm256_add_epi32, _mm256_and_si256, _mm256_cvtepi32_epi16, _mm256_i32gather_epi32,
    _mm256_loadu_si256, _mm256_mask_add_epi32, _mm256_mask_mov_epi32, _mm256_set1_epi32,
    _mm256_srli_epi32, _mm256_storeu_si256, _mm512_add_epi64, _mm512_and_si512,
    _mm512_castpd_si512, _mm512_castsi512_pd, _mm512_cmp_pd_mask, _mm512_cvtepi64_epi32,
    _mm512_cvtpd_ps, _mm512_cvtps_pd, _mm512_cvttpd_epi32, _mm512_fmadd_pd, _mm512_i32gather_pd,
    _mm512_load_si512, _mm512_loadu_pd, _mm512_mask_mov_pd, _mm512_max_pd, _mm512_min_pd,
    _mm512_set1_epi64, _mm512_set1_pd, _mm512_setzero_pd, _mm512_setzero_si512, _mm512_store_si512,
};

#[derive(Default)]
struct Map {
    feature: [i32; 8],
    offset: [i32; 8],
    missing: [i32; 8],
    gain: [f64; 8],
    bias: [f64; 8],
    last: [f64; 8],
    categorical: u8,
}
#[repr(align(64))]
#[derive(Clone)]
pub(super) struct Key(pub(super) [u16; 128]);
pub(super) struct Plan {
    map: Vec<Map>,
    varying: Vec<(usize, usize, Map)>,
    pub(super) skip: u32,
    levels: Vec<f64>,
    ids: Vec<i32>,
    start: Vec<usize>,
    delta: Vec<Key>,
}
impl Plan {
    pub(super) const fn bytes(&self) -> usize {
        size_of::<Self>()
            + self.varying.capacity() * size_of::<(usize, usize, Map)>()
            + self.map.capacity() * size_of::<Map>()
            + self.levels.capacity() * 8
            + self.ids.capacity() * 4
            + self.start.capacity() * size_of::<usize>()
            + self.delta.capacity() * size_of::<Key>()
    }
    pub(super) fn build(c: &Cells, budget: usize, size: usize) -> Option<Box<Self>> {
        if !is_x86_feature_detected!("avx512f")
            || !is_x86_feature_detected!("avx512vl")
            || !is_x86_feature_detected!("avx2")
            || c.fixed < 2
            || c.fixed > 33
            || c.shared.len() < 24
            || !c.sparse.is_empty()
            || size > 65536
            || c.shared.len() + c.mixed.iter().map(|s| s.rows.len()).sum::<usize>() > 128
        {
            return None;
        }
        let mut plan = Self {
            map: Vec::new(),
            varying: Vec::new(),
            skip: 0,
            levels: Vec::new(),
            ids: Vec::new(),
            start: vec![0],
            delta: Vec::new(),
        };
        let mut rows = 1;
        for (i, a) in c.axes[1..c.fixed].iter().enumerate() {
            if a.cuts.len() > 256 {
                return None;
            }
            plan.start.push(rows);
            rows += a.len();
            if i % 8 == 0 {
                plan.map.push(Map::default());
            }
            let slot = i % 8;
            let map = plan.map.last_mut()?;
            map.feature[slot] = i32::try_from(a.feature).ok()?;
            map.offset[slot] = plan.ids.len() as i32;
            map.missing[slot] = a.cuts.len() as i32 + 1;
            map.add(a, slot, &mut plan.levels, &mut plan.ids)?;
        }
        for (i, a) in c.axes[c.fixed..].iter().take(32).enumerate() {
            if !a.categorical && (8..=256).contains(&a.cuts.len()) {
                let mut map = Map::default();
                map.offset[0] = plan.ids.len() as i32;
                map.missing[0] = a.cuts.len() as i32 + 1;
                if map.add(a, 0, &mut plan.levels, &mut plan.ids).is_some() {
                    plan.varying.push((c.fixed + i, a.feature, map));
                    plan.skip |= 1 << i;
                }
            }
        }
        // A binary32 threshold promoted to f64 always has 29 zero low
        // bits. The same packing works for binary64 cuts if bits 1..9
        // are unused. Preserve bit 0 even when it is set. Categorical
        // slots carry their label rank in the placeholder threshold.
        if plan.levels.iter().all(|v| v.to_bits() & 0x3fe == 0) {
            for (v, &rank) in plan.levels.iter_mut().zip(&plan.ids) {
                debug_assert!((0..=256).contains(&rank));
                *v = f64::from_bits(v.to_bits() | ((rank as u64) << 1));
            }
            plan.ids = Vec::new();
        }
        if plan.bytes() + rows * size_of::<Key>() > budget.min(2 << 20) {
            return None;
        }
        plan.delta = vec![Key([0; 128]); rows];
        // Each slot sums exactly two non-negative rank offsets, or just
        // one row offset for a mixed strip. With <=65536 weights the last
        // reachable index fits u16. No carry can reach another 16-bit lane.
        for (slot, p) in c
            .shared
            .iter()
            .chain(c.mixed.iter().flat_map(|s| &s.rows))
            .enumerate()
        {
            let count = if p.a == 0 { 1 } else { c.axes[p.a].len() };
            for r in 0..count {
                plan.delta[plan.start[p.a] + r].0[slot] = c.offsets[p.base + r] as u16;
            }
            if p.b < c.fixed {
                for r in 0..c.axes[p.b].len() {
                    plan.delta[plan.start[p.b] + r].0[slot] = c.offsets[p.stride + r] as u16;
                }
            }
        }
        Some(Box::new(plan))
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx2")]
    unsafe fn lookup(&self, index: __m256i) -> (__m512d, __m256i) {
        // SAFETY: callers clamp the bin in each lane to the map's
        // allocated interval before adding its base. An empty id array
        // means the rank was embedded in the threshold, never gathered.
        unsafe {
            let v = _mm512_i32gather_pd::<8>(index, self.levels.as_ptr());
            if self.ids.is_empty() {
                let bits = _mm512_castpd_si512(v);
                let t = _mm512_castsi512_pd(_mm512_and_si512(bits, _mm512_set1_epi64(!0x3fe)));
                let id = _mm256_and_si256(
                    _mm256_srli_epi32::<1>(_mm512_cvtepi64_epi32(bits)),
                    _mm256_set1_epi32(511),
                );
                (t, id)
            } else {
                (v, _mm256_i32gather_epi32::<4>(self.ids.as_ptr(), index))
            }
        }
    }
    #[target_feature(enable = "avx512f,avx512vl,avx2")]
    pub(super) unsafe fn varying<const F32: bool>(
        &self,
        values: &[f64],
        nf: usize,
        codes: &mut [[u16; 16]],
    ) {
        // SAFETY: our caller checked the entire block and target ISA.
        unsafe {
            self.selected::<F32>(values, nf, codes, 0);
        }
    }
    #[target_feature(enable = "avx512f,avx512vl,avx2")]
    pub(super) unsafe fn selected<const F32: bool>(
        &self,
        values: &[f64],
        nf: usize,
        codes: &mut [[u16; 16]],
        wanted: usize,
    ) {
        // SAFETY: the caller passes sixteen full rows. Use ordinary checked
        // indexing to form the input, and bounded bins as in fixed ranks.
        unsafe {
            for &(axis, feature, ref map) in &self.varying {
                if wanted != 0 && axis != wanted {
                    continue;
                }
                let mut input = [0.; 16];
                for (i, v) in input.iter_mut().enumerate() {
                    *v = values[i * nf + feature];
                }
                for i in [0, 8] {
                    let mut x = _mm512_loadu_pd(input.as_ptr().add(i));
                    if F32 {
                        x = _mm512_cvtps_pd(_mm512_cvtpd_ps(x));
                    }
                    let z = _mm512_fmadd_pd(
                        x,
                        _mm512_set1_pd(map.gain[0]),
                        _mm512_set1_pd(map.bias[0]),
                    );
                    let bin = _mm512_cvttpd_epi32(_mm512_min_pd(
                        _mm512_max_pd(z, _mm512_setzero_pd()),
                        _mm512_set1_pd(map.last[0]),
                    ));
                    let index = _mm256_add_epi32(bin, _mm256_set1_epi32(map.offset[0]));
                    let (t, id) = self.lookup(index);
                    let crossed = if F32 {
                        _mm512_cmp_pd_mask::<_CMP_GE_OQ>(x, t)
                    } else {
                        _mm512_cmp_pd_mask::<_CMP_GT_OQ>(x, t)
                    };
                    let rank = _mm256_mask_add_epi32(id, crossed, id, _mm256_set1_epi32(1));
                    let rank = _mm256_mask_mov_epi32(
                        rank,
                        _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(x, x),
                        _mm256_set1_epi32(map.missing[0]),
                    );
                    _mm_storeu_si128(
                        codes[axis].as_mut_ptr().add(i).cast(),
                        _mm256_cvtepi32_epi16(rank),
                    );
                }
            }
        }
    }
    #[target_feature(enable = "avx512f,avx512vl,avx2")]
    pub(super) unsafe fn sum<const F32: bool, T: Limb>(
        &self,
        row: &[f64],
        ranks: &mut [usize],
        weights: &[T],
        n: usize,
    ) -> (T, Key) {
        // SAFETY: the caller passes the original validated input with at
        // least one row. Each lane uses a model feature, or feature 0 for
        // padding. Clamp to [0,last] before truncation, including NaN -> 0;
        // offset..=offset+last fits each present array by construction. All maps
        // are full eight-lane arrays and key rows are 256 bytes, aligned.
        unsafe {
            for (m, r) in self.map.iter().zip(ranks[1..].chunks_mut(8)) {
                let mut x = _mm512_i32gather_pd::<8>(
                    _mm256_loadu_si256(m.feature.as_ptr().cast()),
                    row.as_ptr(),
                );
                if F32 {
                    x = _mm512_cvtps_pd(_mm512_cvtpd_ps(x));
                }
                let zero = _mm512_setzero_pd();
                let last = _mm512_loadu_pd(m.last.as_ptr());
                let z = _mm512_fmadd_pd(
                    x,
                    _mm512_loadu_pd(m.gain.as_ptr()),
                    _mm512_loadu_pd(m.bias.as_ptr()),
                );
                let z = _mm512_mask_mov_pd(
                    z,
                    m.categorical & _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x, zero),
                    last,
                );
                let bin = _mm512_cvttpd_epi32(_mm512_min_pd(_mm512_max_pd(z, zero), last));
                let index = _mm256_add_epi32(bin, _mm256_loadu_si256(m.offset.as_ptr().cast()));
                let (t, id) = self.lookup(index);
                let crossed = if F32 {
                    _mm512_cmp_pd_mask::<_CMP_GE_OQ>(x, t)
                } else {
                    _mm512_cmp_pd_mask::<_CMP_GT_OQ>(x, t)
                };
                let rank =
                    _mm256_mask_add_epi32(id, !m.categorical & crossed, id, _mm256_set1_epi32(1));
                let rank = _mm256_mask_mov_epi32(
                    rank,
                    _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(x, x),
                    _mm256_loadu_si256(m.missing.as_ptr().cast()),
                );
                let mut tmp = [0i32; 8];
                _mm256_storeu_si256(tmp.as_mut_ptr().cast(), rank);
                for (j, &bin) in r.iter_mut().zip(&tmp) {
                    *j = bin as usize;
                }
            }
            let mut acc = [_mm512_setzero_si512(); 4];
            for (&start, &rank) in self.start.iter().zip(ranks.iter()) {
                let v = std::ptr::from_ref(&self.delta[start + rank]).cast::<__m512i>();
                for (i, a) in acc.iter_mut().enumerate() {
                    *a = _mm512_add_epi64(*a, _mm512_load_si512(v.add(i)));
                }
            }
            let mut key = Key([0; 128]);
            for (i, a) in acc.into_iter().enumerate() {
                _mm512_store_si512(std::ptr::from_mut(&mut key).cast::<__m512i>().add(i), a);
            }
            let mut sum = T::wrap(0);
            let mut chunks = key.0[..n].chunks_exact(16);
            for block in chunks.by_ref() {
                for &offset in block {
                    sum = sum.add(weights[usize::from(offset)]);
                }
            }
            for &offset in chunks.remainder() {
                sum = sum.add(weights[usize::from(offset)]);
            }
            (sum, key)
        }
    }
}
impl Map {
    fn add(&mut self, a: &Axis, i: usize, levels: &mut Vec<f64>, ids: &mut Vec<i32>) -> Option<()> {
        let n = a.cuts.len();
        if a.categorical {
            if *a.cuts.last()? >= a.direct.len() as f64 {
                return None;
            }
            self.categorical |= 1 << i;
            self.gain[i] = 1.;
            self.last[i] = a.direct.len() as f64;
            ids.extend(a.direct.iter().map(|&v| i32::from(v)));
            ids.push(n as i32);
            levels.resize(ids.len(), f64::INFINITY);
            return Some(());
        }
        if n == 1 {
            self.gain[i] = 1.;
            levels.push(a.cuts[0]);
            ids.push(0);
            return Some(());
        }
        if n == 0 {
            return None;
        }
        // Increasing fused affine maps followed by clamped truncation
        // preserve order. If all cut buckets are distinct, each bucket
        // needs at most one exact comparison against its next threshold.
        let mut count = n;
        while count <= 4096 {
            let gain = (count - 1) as f64 / (a.cuts[n - 1] - a.cuts[0]);
            let bias = (-gain).mul_add(a.cuts[0], 0.375);
            if !(gain.is_finite() && gain > 0. && bias.is_finite()) {
                return None;
            }
            let bin = |x: f64| (x.mul_add(gain, bias) as usize).min(count - 1);
            if a.cuts.windows(2).all(|w| bin(w[0]) < bin(w[1])) {
                self.gain[i] = gain;
                self.bias[i] = bias;
                self.last[i] = (count - 1) as f64;
                let mut r = 0;
                for j in 0..count {
                    if r + 1 < n && bin(a.cuts[r]) < j {
                        r += 1;
                    }
                    levels.push(a.cuts[r]);
                    ids.push(r as i32);
                }
                return Some(());
            }
            count += 1 + count / 3;
        }
        None
    }
}
