//! A verified linear sweep: one coordinate is a constant feature times
//! a uniform ramp. Learn the other lanes at the first compatible input.
// The kernel uses up to eight ordinal fields per vector and enumerates
// rectangular domains by index, including adjacent cells from the same array.
#![expect(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    reason = "indexed algebra on rank-pair and lane grids"
)]
use super::{Axis, Cells, Weights};
use crate::model::{Model, Postprocessor, ThresholdType};
use std::arch::x86_64::{
    _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LE_OQ, _CMP_LT_OQ, _CMP_UNORD_Q, _MM_HINT_T0, _mm_add_epi64,
    _mm_cvtsi64_si128, _mm_extract_epi32, _mm_loadu_si128, _mm_prefetch, _mm_storel_epi64,
    _mm256_add_epi32, _mm256_loadu_si256, _mm256_storeu_si256, _mm512_add_epi16, _mm512_add_epi32,
    _mm512_add_epi64, _mm512_add_pd, _mm512_and_si512, _mm512_andnot_si512,
    _mm512_broadcastq_epi64, _mm512_castpd_si512, _mm512_castsi256_si512, _mm512_castsi512_pd,
    _mm512_castsi512_si256, _mm512_cmp_pd_mask, _mm512_cmpeq_epi64_mask, _mm512_cvtepi64_epi32,
    _mm512_cvtepi64_pd, _mm512_cvtepu32_epi64, _mm512_cvtpd_ps, _mm512_cvtps_pd,
    _mm512_cvttpd_epi32, _mm512_dpbusd_epi32, _mm512_extracti32x4_epi32, _mm512_extracti64x2_epi64,
    _mm512_extracti64x4_epi64, _mm512_fmadd_pd, _mm512_i32gather_epi64, _mm512_loadu_pd,
    _mm512_loadu_si512, _mm512_mask_add_epi64, _mm512_mask_blend_epi64, _mm512_mask_mov_epi32,
    _mm512_mask_mov_epi64, _mm512_mask_mov_pd, _mm512_maskz_loadu_epi64, _mm512_maskz_mov_epi32,
    _mm512_max_pd, _mm512_min_pd, _mm512_mul_pd, _mm512_or_si512, _mm512_permutex2var_epi8,
    _mm512_permutexvar_epi8, _mm512_set1_epi32, _mm512_set1_epi64, _mm512_set1_pd,
    _mm512_setzero_pd, _mm512_setzero_si512, _mm512_slli_epi64, _mm512_srai_epi64,
    _mm512_srli_epi64, _mm512_storeu_pd, _mm512_storeu_si512, _mm512_ternarylogic_epi64,
};
use std::collections::BTreeMap;

const G: usize = 10;
const B: usize = 24;
const TAG: u64 = 0x1ff_fffe;
const R: u32 = 23;
const MASK: i128 = (1 << R) - 1;
#[derive(Default, Clone, Copy)]
#[repr(C, align(64))]
struct Key([u64; 8]);
#[repr(C, align(64))]
struct Short([[i64; 8]; 2]);
#[derive(Default, Clone, Copy)]
#[repr(C, align(64))]
struct Value {
    hi: [i64; 16],
    lo: [i32; 16],
}
impl Value {
    const fn set(&mut self, j: usize, v: i128, short: bool) {
        self.hi[j] = if short { v as i64 } else { (v >> R) as i64 };
        self.lo[j] = (v & MASK) as i32;
    }
}
#[derive(Default, Clone)]
#[repr(C, align(64))]
struct Ground {
    key: Key,
    v: Value,
}
#[repr(C, align(64))]
#[derive(Default)]
struct Ranks {
    gain: [f64; 8],
    shift: [f64; 8],
    lo: [f64; 8],
    hi: [f64; 8],
    miss: [i64; 8],
    plain: [f64; 8],
    nan: [i32; 16],
    lut: Vec<u64>,
    cats: [[u8; 32]; 4],
    numeric: u8,
    category: u16,
    offset: [i32; 8],
    origin: [i32; 16],
    sel: [[u8; 32]; 2],
    wt: [[u8; 32]; 2],
}
// A rank tuple selects one address digit per group. When fusing two
// terms, collapse equal address pairs *within each group*, then store the
// Cartesian product of those digit classes. Each sum is paid once at load.
struct Term {
    addr: Vec<usize>,
    v: Vec<i128>,
}
struct Shape {
    first: [usize; G + 1],
    step: [usize; 14],
    group: [usize; 14],
    size: [usize; 14],
}
impl Shape {
    const fn code(&self, f: usize, i: usize) -> usize {
        i / self.step[f] % self.size[f]
    }
    const fn rows(&self, g: usize) -> std::ops::Range<usize> {
        self.first[g]..self.first[g + 1]
    }
}
impl Term {
    fn merge(&self, b: &Self, s: &Shape) -> Option<Self> {
        let mut addr = vec![0; s.first[G]];
        let mut ids = vec![(0, 0)];
        for g in 0..G {
            let mut keys = BTreeMap::new();
            let mut pairs = Vec::new();
            for i in s.rows(g) {
                let k = (self.addr[i], b.addr[i]);
                let n = keys.len();
                let x = *keys.entry(k).or_insert(n);
                if x == n {
                    pairs.push(k);
                }
                addr[i] = x * ids.len();
            }
            let n = ids.len();
            if n * pairs.len() > 32767 {
                return None;
            }

            for &(a, d) in &pairs[1..] {
                for i in 0..n {
                    ids.push((ids[i].0 + a, ids[i].1 + d));
                }
            }
            for i in &mut ids[..n] {
                i.0 += pairs[0].0;
                i.1 += pairs[0].1;
            }
        }
        Some(Self {
            addr,
            v: ids.into_iter().map(|(i, j)| self.v[i] + b.v[j]).collect(),
        })
    }
    fn cost(&self, b: &Self, s: &Shape) -> usize {
        let mut count = 1;
        for g in 0..G {
            let row = s.rows(g);
            let mut seen = [0u64; 256];
            let n = row.len();
            for (v, i) in seen.iter_mut().zip(row) {
                *v = ((self.addr[i] as u64) << 32) + b.addr[i] as u64;
            }
            seen[..n].sort_unstable();
            count *= 1 + seen[..n].windows(2).filter(|v| v[0] != v[1]).count();
            if count > 32767 {
                return 32768;
            }
        }
        count
    }
}
fn static_terms(
    c: &Cells,
    s: &Shape,
    w: &dyn Fn(usize) -> i128,
    base: &mut [i128],
) -> Option<Vec<Term>> {
    let mut cross: BTreeMap<(usize, usize), Vec<i128>> = BTreeMap::new();
    for p in &c.shared {
        let (a, b) = (c.axes[p.a].feature, c.axes[p.b].feature);
        let (g, h) = (s.group[a], s.group[b]);
        let get = |i, j| w((c.offsets[p.base + i] + c.offsets[p.stride + j]) as usize);
        if p.a == 0 || g == h {
            for (i, r) in s.rows(h).enumerate() {
                base[r] += get(if p.a == 0 { 0 } else { s.code(a, i) }, s.code(b, i));
            }
            continue;
        }
        let (u, v) = (g.min(h), g.max(h));
        let n = s.rows(v).len();
        let data = cross
            .entry((u, v))
            .or_insert_with(|| vec![0; s.rows(u).len() * n]);
        for (i, r) in s.rows(g).enumerate() {
            let x = s.code(a, i);
            base[r] += get(x, 0);
            for (j, t) in s.rows(h).enumerate() {
                let y = s.code(b, j);
                if i == 0 {
                    base[t] += get(0, y) - get(0, 0);
                }
                data[if g < h { i * n + j } else { j * n + i }] +=
                    get(x, y) - get(x, 0) - get(0, y) + get(0, 0);
            }
        }
    }
    let mut all = Vec::new();
    for ((g, h), data) in cross {
        let mut addr = vec![0; s.first[G]];
        let n = s.rows(h).len();
        let mut x = BTreeMap::new();
        let mut y = BTreeMap::new();
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        for (i, r) in s.rows(g).enumerate() {
            let k = &data[i * n..(i + 1) * n];
            let id = *x.entry(k).or_insert(rows.len());
            if id == rows.len() {
                rows.push(i);
            }
            addr[r] = id;
        }
        for (j, r) in s.rows(h).enumerate() {
            let k = rows.iter().map(|&i| data[i * n + j]).collect::<Vec<_>>();
            let id = *y.entry(k).or_insert(cols.len());
            if id == cols.len() {
                cols.push(j);
            }
            addr[r] = id;
        }
        if rows.len() == 1 || cols.len() == 1 {
            continue;
        }
        for r in s.rows(g) {
            addr[r] *= cols.len();
        }
        let mut v = Vec::new();
        for i in rows {
            for &j in &cols {
                v.push(data[i * n + j]);
            }
        }
        all.push(Term { addr, v });
    }
    all.sort_by_key(|t| t.v.len());
    let mut cost = [[usize::MAX; 45]; 45];
    if all.len() > B {
        for i in 0..all.len() {
            for j in i + 1..all.len() {
                cost[i][j] = all[i].cost(&all[j], s);
            }
        }
    }
    while all.iter().filter(|t| !t.v.is_empty()).count() > B {
        let mut best = (32768, 0, 0);
        for i in 0..all.len() {
            for j in i + 1..all.len() {
                best = best.min((cost[i][j], i, j));
            }
        }
        let (_, i, j) = best;
        if i == j {
            return None;
        }
        all[i] = all[i].merge(&all[j], s)?;
        all[j].v.clear();
        for k in 0..all.len() {
            cost[j.min(k)][j.max(k)] = usize::MAX;
            if i != k && !all[k].v.is_empty() {
                cost[i.min(k)][i.max(k)] = all[i].cost(&all[k], s);
            }
        }
    }
    all.retain(|t| !t.v.is_empty());
    Some(all)
}
// The SIMD front end covers a numeric driver and seven other continuous
// coordinates plus six one-cut or small category coordinates. Missing or
// unused inputs have explicit digits. Other shapes use the ordinary cells.
fn axes(c: &Cells) -> Option<(Shape, Ranks)> {
    let mut s = Shape {
        group: [0; 14],
        size: [1; 14],
        step: [0; 14],
        first: [0; G + 1],
    };
    let mut rank = Ranks::default();
    let mut ax = [None; 14];
    for a in &c.axes[1..c.fixed] {
        if a.feature >= 14 || ax[a.feature].replace(a).is_some() {
            return None;
        }
        s.size[a.feature] = a.len();
    }
    let mut small = 0;
    let mut large = 0;
    for (i, &a) in ax.iter().enumerate() {
        if (1..=6).contains(&i) {
            let cat = a.is_some_and(|q| q.categorical);
            s.group[i] = if cat && s.size[i] > 5 { 9 } else { 8 };
            let Some(q) = a else { continue };
            rank.nan[i] = q.cuts.len() as i32 + 1;
            if cat {
                if small == 4 {
                    return None;
                }
                rank.category |= 1 << i;
                rank.cats[small].fill(q.cuts.len() as u8);
                for (r, &v) in q.cuts.iter().enumerate() {
                    if !(0.0..31.0).contains(&v) {
                        return None;
                    }
                    rank.cats[small][v as usize] = r as u8;
                }
                rank.offset[i] = (small * 32) as i32;
                small += 1;
            } else {
                if q.cuts.len() != 1 {
                    return None;
                }
                rank.numeric |= 1 << i;
                rank.plain[i] = q.cuts[0];
            }
        } else {
            let q = a?;
            if q.categorical || q.len() > 128 || q.cuts.is_empty() {
                return None;
            }
            let t = &q.cuts;
            s.group[i] = large;
            let m = large;
            large += 1;
            if t.iter().any(|v| !v.is_finite() || v.to_bits() & TAG != 0) {
                return None;
            }
            let mut n = t.len().max(2);
            loop {
                if n > 4096 {
                    return None;
                }
                let lo = rank.lut.len();
                let hi = lo + n - 1;
                let gain = if t.len() == 1 {
                    1.
                } else {
                    (n - 1) as f64 / (t[t.len() - 1] - t[0])
                };
                let shift = (-t[0]).mul_add(gain, lo as f64 + 0.25);
                if gain <= 0. || !gain.is_finite() || !shift.is_finite() {
                    return None;
                }
                let bin = |v: f64| v.mul_add(gain, shift).clamp(lo as f64, hi as f64) as usize;
                if t.windows(2).any(|x| bin(x[0]) >= bin(x[1])) {
                    n = n * 5 / 4 + 1;
                    continue;
                }
                rank.gain[m] = gain;
                rank.shift[m] = shift;
                rank.lo[m] = lo as f64;
                rank.hi[m] = hi as f64;
                let mut k = 0;
                for j in lo..=hi {
                    while k + 1 < t.len() && bin(t[k]) < j {
                        k += 1;
                    }
                    rank.lut.push(t[k].to_bits() | ((k as u64) << 1));
                }
                break;
            }
        }
    }
    let mut sizes = [1; G];
    let mut n = [0; 2];
    for f in 0..14 {
        let g = s.group[f];
        s.step[f] = sizes[g];
        sizes[g] *= s.size[f];
        if sizes[g] > 256 {
            return None;
        }
        if g >= 8 && s.size[f] > 1 {
            let k = g - 8;
            if n[k] >= 4 || s.step[f] > 255 {
                return None;
            }
            rank.sel[1][4 * k + n[k]] = (4 * f) as u8;
            rank.wt[1][4 * k + n[k]] = s.step[f] as u8;
            n[k] += 1;
        }
    }
    for g in 0..G {
        s.first[g + 1] = s.first[g] + sizes[g];
    }
    Some((s, rank))
}
// Find the first nonnegative binary64 driver crossing each cut after
// multiply and any binary32 cast. Division by the ramp factor would miss
// some ties. Adjacent driver intervals have identical ordinal vectors.
fn starts<const F: bool>(driver: &Axis, free: &Axis) -> Vec<f64> {
    let mut z = vec![0.];
    for (axis, m) in [(driver, 1), (free, 15)] {
        for j in 1..=m {
            let ratio = f64::from(j) / f64::from(m);
            for &cut in &axis.cuts {
                let lower = |u: u64| {
                    let x = f64::from_bits(u) * ratio;
                    if F {
                        f64::from(x as f32) < cut
                    } else {
                        x <= cut
                    }
                };
                if !lower(0) {
                    continue;
                }
                let (mut l, mut r) = (0, f64::INFINITY.to_bits());
                while r > l + 1 {
                    let x = u64::midpoint(l, r);
                    if lower(x) {
                        l = x;
                    } else {
                        r = x;
                    }
                }
                if r < f64::INFINITY.to_bits() {
                    z.push(f64::from_bits(r));
                }
            }
        }
    }
    z.sort_unstable_by(f64::total_cmp);
    z.dedup();
    z
}
struct Learning {
    joint: Vec<[i128; 128]>,
    stationary: Vec<[i128; 16]>,
    last: Vec<Value>,
}
struct Init {
    free: usize,
    origin: [usize; 24],
    width: usize,
    coeff: Vec<i128>,
    base: Vec<i128>,
    reps: Vec<usize>,
    common: Vec<i128>,
    lanes: Vec<[u8; 16]>,
    driver: Vec<usize>,
}
#[repr(C, align(64))]
pub(crate) struct Plan {
    short: bool,
    ready: bool,
    failed: u8,
    scale: f64,
    bias: f64,
    gate: i32,
    ranks: Ranks,
    guard: [[f64; 8]; 16],
    keys: Vec<Key>,
    classes: Vec<u16>,
    count: usize,
    base: [u16; 32],
    first: u64,
    shift: u32,
    index: Vec<u16>,
    starts: Vec<f64>,
    ground: Vec<Ground>,
    map: Vec<u16>,
    narrow: Vec<i64>,
    wide: Vec<[i64; 2]>,
    values: Vec<Value>,
    small: Vec<Short>,
    init: Init,
    scratch: Learning,
}
impl Plan {
    pub(crate) fn reserve(m: &Model) -> Option<Box<Self>> {
        if !m.feature_bounds.is_empty()
            || m.config.n_features() != 20
            || m.config.max_group_width() < 16
            || m.output.divisor.to_bits() != 1.0f64.to_bits()
            || m.output.postprocessor != Postprocessor::Sigmoid(1.)
            || !m.output.base_score.is_finite()
        {
            return None;
        }
        #[cfg(dispatch)]
        if crate::predict::level() != crate::predict::Level::V4 {
            return None;
        }
        if !is_x86_feature_detected!("avx512f")
            || !is_x86_feature_detected!("avx512dq")
            || !is_x86_feature_detected!("avx512vl")
            || !is_x86_feature_detected!("avx512bw")
            || !is_x86_feature_detected!("avx512vbmi")
            || !is_x86_feature_detected!("avx512vnni")
            || !is_x86_feature_detected!("avx2")
            || !is_x86_feature_detected!("fma")
        {
            return None;
        }
        let c = m.cells.as_deref()?;
        let short = m.threshold_type == ThresholdType::F32;
        if c.keys.is_none()
            || !c.lower.is_empty()
            || !c.sparse.is_empty()
            || !c.limbs
            || c.exponent < -900
            || c.ramp_bound >= 1 << if short { 62 } else { 85 }
            || c.axes.len() > 21
            || c.axes[c.fixed..]
                .iter()
                .any(|a| a.feature < 14 || a.categorical || a.len() > 128)
            || c.varying.iter().any(|p| p.a < c.fixed)
        {
            return None;
        }
        let scale = 2f64.powi(-c.exponent);
        if (c.ramp_bound as f64).mul_add(scale, m.output.base_score.abs()) >= 700. {
            return None;
        }
        let (s, mut ranks) = axes(c)?;
        let tot = s.first[G];
        let free = (c.fixed..c.axes.len()).max_by_key(|&i| c.axes[i].len())?;
        let q = &c.axes[free];
        if q.len() < 10 {
            return None;
        }
        let weight = |i: usize| match &c.weights {
            Weights::Small(v) => i128::from(v[i]),
            Weights::Medium(v) => i128::from(v[i]),
            Weights::Full(v) => v[i],
        };
        let mut constants = vec![0; tot];
        let terms = static_terms(c, &s, &weight, &mut constants)?;
        let mut narrow = vec![0];
        let mut wide = vec![[0; 2]];
        let mut base = [0; 32];
        let mut keys = vec![Key::default(); tot];
        for (k, t) in terms.iter().enumerate() {
            let n = if short { narrow.len() } else { wide.len() };
            if n + t.v.len() > if short { 65535 } else { 32767 } {
                return None;
            }
            base[k] = n as u16;
            for (r, &addr) in t.addr.iter().enumerate() {
                keys[r].0[k / 4] |= (addr as u64) << (16 * (k % 4));
            }
            for &v in &t.v {
                if short {
                    narrow.push(v as i64);
                } else {
                    wide.push([(v >> R) as i64, (v & MASK) as i64]);
                }
            }
        }
        let mut origin = [0; 24];
        let mut width = q.len();
        for i in c.fixed..c.axes.len() {
            if i != free {
                origin[i] = width;
                width += c.axes[i].len();
            }
        }
        if tot * width > 250_000 {
            return None;
        }
        let mut coeff = vec![0; tot * width];
        let mut common = vec![0; width];
        for strip in &c.mixed {
            for p in &strip.rows {
                let f = c.axes[p.a].feature;
                let g = s.group[f];
                let k = origin[p.b];
                for j in 0..strip.width {
                    if p.a == 0 {
                        common[k + j] += weight(c.offsets[p.base] as usize + j);
                        continue;
                    }
                    for (i, r) in s.rows(g).enumerate() {
                        coeff[r * width + k + j] +=
                            weight(c.offsets[p.base + s.code(f, i)] as usize + j);
                    }
                }
            }
        }
        for r in 0..tot {
            let row = &mut coeff[r * width..][..width];
            for i in c.fixed..c.axes.len() {
                let x = origin[i];
                let v = row[x];
                constants[r] += v;
                for a in &mut row[x..x + c.axes[i].len()] {
                    *a -= v;
                }
            }
        }
        for g in 1..G {
            for j in (1..q.len() - 1).rev() {
                for r in s.rows(g) {
                    let i = r * width + j;
                    coeff[i] -= coeff[i - 1];
                }
            }
            let mut sum = 0;
            for j in 1..q.len() - 1 {
                let mut freq = BTreeMap::new();
                let mut peak = 0;
                let mut mode = 0;
                for r in s.rows(g) {
                    let v = coeff[r * width + j];
                    let n = freq.entry(v).or_insert(0);
                    *n += 1;
                    if *n > peak {
                        mode = v;
                        peak = *n;
                    }
                }
                sum += mode;
                common[j] += sum;
                for r in s.rows(g) {
                    let i = r * width + j;
                    coeff[i] += coeff[i - 1] - mode;
                }
            }
            for r in s.rows(g) {
                coeff[r * width + q.len() - 1] = 0;
            }
        }
        // Two rows share a dynamic lane vector when their entire collections
        // of centered varying strips coincide. Factoring the modal difference
        // at each moving cut minimizes updates of those vectors along the sweep.
        let mut reps = Vec::new();
        let mut ids = BTreeMap::new();
        let mut classes = vec![0; tot];
        for r in s.first[1]..tot {
            let id = *ids
                .entry(&coeff[r * width..][..width])
                .or_insert(reps.len());
            if id == reps.len() {
                reps.push(r);
            }
            classes[r] = id as u16;
            keys[r].0[6] = if short {
                constants[r] as u64
            } else {
                (constants[r] >> R) as u64
            };
            keys[r].0[7] = (constants[r] & MASK) as u64;
        }
        let count = reps.len();
        if count > 256 {
            return None;
        }
        for i in 0..G {
            ranks.origin[i] = s.first[i] as i32;
        }
        for i in 1..8 {
            let r = s.first[i];
            let n = s.rows(i).len() - 1;
            ranks.miss[i] = (i64::from(classes[r + n]) << 16) + n as i64;
            for b in ranks.lo[i] as usize..=ranks.hi[i] as usize {
                let z = &mut ranks.lut[b];
                let j = (((*z >> 1) & 127) as usize) + r;
                *z |= (u64::from(classes[j]) << 9) | (u64::from(classes[j + 1]) << 17);
            }
        }
        let mut starts = if short {
            starts::<true>(&c.axes[1], q)
        } else {
            starts::<false>(&c.axes[1], q)
        };
        let len = starts.len();
        if len < 2 {
            return None;
        }
        let first = starts[1].to_bits();
        let mut shift =
            (64 - (starts[len - 1].to_bits() - first).leading_zeros()).saturating_sub(12);
        let mut index = Vec::new();
        loop {
            let n = 1 + ((starts[len - 1].to_bits() - first) >> shift) as usize;
            if n > 65536 {
                return None;
            }
            let mut k = 1;
            for i in 0..n {
                let b = k;
                index.push((b - 1) as u16);
                while k < len && ((starts[k].to_bits() - first) >> shift) as usize == i {
                    k += 1;
                }
                if k > b + 8 {
                    break;
                }
            }
            if index.len() == n && k == len && len - 1 - index[n - 1] as usize <= 8 {
                break;
            }
            index.clear();
            shift = shift.checked_sub(1)?;
        }
        let mut lanes = Vec::new();
        let mut driver = Vec::new();
        let rank = |a: &Axis, x| {
            if short {
                a.rank::<true>(x)
            } else {
                a.rank::<false>(x)
            }
        };
        for &x in &starts {
            lanes.push(std::array::from_fn(|j| rank(q, x * (j as f64 / 15.)) as u8));
            driver.push(rank(&c.axes[1], x));
        }
        starts.resize(len + 8, f64::INFINITY);
        let capacity: usize = reps
            .iter()
            .map(|&r| {
                1 + 15
                    * coeff[r * width..][..q.len() - 1]
                        .windows(2)
                        .filter(|v| v[0] != v[1])
                        .count()
            })
            .sum();

        if capacity > 32768 {
            return None;
        }
        let init = Init {
            free,
            origin,
            width,
            coeff,
            base: constants,
            reps,
            common,
            lanes,
            driver,
        };
        Some(Box::new(Self {
            short,
            ready: false,
            failed: 0,
            scale,
            bias: m.output.base_score,
            gate: 1 << (q.feature - 14),
            ranks,
            guard: [[0.; 8]; 16],
            keys,
            classes,
            count,
            base,
            first,
            shift,
            index,
            starts,
            ground: vec![Ground::default(); len],
            map: vec![0; len * count + 128],
            narrow,
            wide,
            values: Vec::with_capacity(if short { 0 } else { capacity }),
            small: Vec::with_capacity(if short { capacity } else { 0 }),
            scratch: Learning {
                joint: vec![[0; 128]; 16],
                stationary: vec![[0; 16]; count],
                last: vec![Value::default(); count],
            },
            init,
        }))
    }
    #[inline(never)]
    #[cold]
    fn learn(&mut self, c: &Cells, x: &[f64]) -> bool {
        let init = &self.init;
        let f = init.free;
        let q = &c.axes[f];
        let mut codes = [[0; 16]; 24];
        for j in 0..16 {
            let z = j as f64 / 15.;
            if x[20 * j + q.feature].to_bits() != (x[0] * z).to_bits() {
                return false;
            }
            for k in 0..6 {
                self.guard[j][k] = if k + 14 == q.feature {
                    z
                } else {
                    x[20 * j + 14 + k]
                };
            }
            for i in c.fixed..c.axes.len() {
                if i != f {
                    let a = &c.axes[i];
                    let v = x[20 * j + a.feature];
                    if v.is_nan() {
                        return false;
                    }
                    codes[i][j] = if self.short {
                        a.rank::<true>(v)
                    } else {
                        a.rank::<false>(v)
                    };
                }
            }
        }
        let joint = &mut self.scratch.joint;
        for j in 0..16 {
            for k in 0..q.len() {
                codes[f][j] = k;
                let mut sum = c.constant;
                for i in c.fixed..c.axes.len() {
                    sum += init.common[init.origin[i] + codes[i][j]];
                }
                for p in &c.varying {
                    let ix = (c.offsets[p.base + codes[p.a][j]]
                        + c.offsets[p.stride + codes[p.b][j]])
                        as usize;
                    sum += match &c.weights {
                        Weights::Small(v) => i128::from(v[ix]),
                        Weights::Medium(v) => i128::from(v[ix]),
                        Weights::Full(v) => v[ix],
                    };
                }
                joint[j][k] = sum;
            }
        }
        let held = |r: usize, j: usize| {
            let mut v = 0;
            for i in c.fixed..c.axes.len() {
                if i != f {
                    v += init.coeff[r * init.width + init.origin[i] + codes[i][j]];
                }
            }
            v
        };
        let stationary = &mut self.scratch.stationary;
        let last = &mut self.scratch.last;
        let mut current = [0u16; 256];
        for (i, &r) in init.reps.iter().enumerate() {
            for j in 0..16 {
                stationary[i][j] = held(r, j);
            }
        }
        let mut prev = [u8::MAX; 16];
        for (u, row) in init.lanes.iter().enumerate() {
            let r = init.driver[u];
            let g = &mut self.ground[u];
            g.key = self.keys[r];
            let mut changes = [0; 16];
            let mut n = 0;
            for j in 0..16 {
                let k = row[j] as usize;
                g.v.set(
                    j,
                    joint[j][k] + init.base[r] + held(r, j) + init.coeff[r * init.width + k],
                    self.short,
                );
                if row[j] != prev[j] {
                    changes[n] = j;
                    n += 1;
                }
            }
            for (i, &r) in init.reps.iter().enumerate() {
                let v = &mut last[i];
                let mut changed = u == 0;
                for &j in &changes[..n] {
                    let a = init.coeff[r * init.width + row[j] as usize];
                    let old = prev[j];
                    if old == u8::MAX || init.coeff[r * init.width + old as usize] != a {
                        changed = true;
                        v.set(j, a + stationary[i][j], self.short);
                    }
                }
                if changed {
                    if self.short {
                        current[i] = self.small.len() as u16;
                        self.small.push(Short([
                            v.hi[..8].try_into().unwrap(),
                            v.hi[8..].try_into().unwrap(),
                        ]));
                    } else {
                        current[i] = self.values.len() as u16;
                        self.values.push(*v);
                    }
                }
                self.map[u * self.count + i] = current[i];
            }
            prev = *row;
        }
        true
    }
    #[inline]
    pub(crate) fn score(&mut self, m: &Model, rows: &[f64], out: &mut [f64]) -> bool {
        if rows.len() != 320
            || out.len() != 16
            || !(rows[0] >= 0. && rows[0] < f64::INFINITY)
            || self.failed >= 3
        {
            return false;
        }
        if !self.ready {
            if !self.learn(m.cells.as_deref().unwrap(), rows) {
                self.failed += 1;
                return false;
            }
            self.ready = true;
        }
        // SAFETY: reserve checked all ISA and shape requirements; counters,
        // classes and offsets are compiled from the same model and predictor.
        let ok = unsafe {
            if self.short {
                self.run::<true>(rows.as_ptr(), out.as_mut_ptr())
            } else {
                self.run::<false>(rows.as_ptr(), out.as_mut_ptr())
            }
        };
        if !ok {
            self.failed += 1;
        }
        ok
    }
    #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw,avx512vbmi,avx512vnni,avx2,fma")]
    #[inline]
    unsafe fn run<const F: bool>(&self, x: *const f64, y: *mut f64) -> bool {
        // SAFETY: `score` verifies the complete 16×20 input and 16 outputs.
        // All rank maps have one slot for each possible ordinal, including
        // missing. Padded comparisons read eight values even in the last bin.
        // A tuple contributes disjoint nonnegative portions of each u16;
        // their sum is a valid in-table address and cannot carry to a neighbor.
        // The compound keys address assigned groups, map entries select
        // initialized vectors, and the final guard load is masked to six lanes.
        unsafe {
            macro_rules! load {
                ($a:expr) => {
                    _mm512_loadu_si512($a.as_ptr().cast())
                };
            }
            macro_rules! dbl {
                ($a:expr) => {
                    _mm512_loadu_pd($a.as_ptr())
                };
            }
            _mm_prefetch::<_MM_HINT_T0>(x.add(13).cast());
            _mm_prefetch::<_MM_HINT_T0>(y.cast());
            _mm_prefetch::<_MM_HINT_T0>(y.add(8).cast());
            let src = *x;
            let bits = src.to_bits() & 0x7fff_ffff_ffff_ffff;
            let i = {
                let t = (bits.wrapping_sub(self.first) >> self.shift) as usize;
                if t >= self.index.len() {
                    if bits < self.first {
                        0
                    } else {
                        self.index.len() - 1
                    }
                } else {
                    t
                }
            };
            let b = *self.index.get_unchecked(i) as usize;
            let u = b + _mm512_cmp_pd_mask::<_CMP_LE_OQ>(
                _mm512_loadu_pd(self.starts.as_ptr().add(b + 1)),
                _mm512_set1_pd(src),
            )
            .count_ones() as usize;
            let map = self.map.as_ptr().add(u * self.count);
            let ground = self.ground.get_unchecked(u);
            for k in [0, 32, 64, 96] {
                _mm_prefetch::<_MM_HINT_T0>(map.add(k).cast());
            }
            for j in [0, 2, 4, 6, 8, 10, 12, 14] {
                _mm_prefetch::<_MM_HINT_T0>(x.add(20 * j + 18).cast());
            }
            let r = &self.ranks;
            let mut a = _mm512_loadu_pd(x);
            let mut v = _mm512_loadu_pd(x.add(6));
            if F {
                a = _mm512_cvtps_pd(_mm512_cvtpd_ps(a));
                v = _mm512_cvtps_pd(_mm512_cvtpd_ps(v));
            }
            let z = _mm512_fmadd_pd(v, dbl!(r.gain), dbl!(r.shift));
            let z = _mm512_max_pd(_mm512_min_pd(z, dbl!(r.hi)), dbl!(r.lo));
            let enc = _mm512_i32gather_epi64::<8>(_mm512_cvttpd_epi32(z), r.lut.as_ptr().cast());
            let t = _mm512_castsi512_pd(_mm512_andnot_si512(_mm512_set1_epi64(TAG as i64), enc));
            macro_rules! cmp {
                ($v:expr,$t:expr) => {
                    if F {
                        _mm512_cmp_pd_mask::<_CMP_GE_OQ>($v, $t)
                    } else {
                        _mm512_cmp_pd_mask::<_CMP_GT_OQ>($v, $t)
                    }
                };
            }
            let plus = cmp!(v, t);
            let raw = _mm512_and_si512(_mm512_srli_epi64::<1>(enc), _mm512_set1_epi64(127));
            let rank = _mm512_mask_add_epi64(raw, plus, raw, _mm512_set1_epi64(1));
            let cls = _mm512_mask_blend_epi64(
                plus,
                _mm512_slli_epi64::<7>(enc),
                _mm512_srli_epi64::<1>(enc),
            );
            let key = _mm512_or_si512(rank, _mm512_and_si512(cls, _mm512_set1_epi64(0x00ff_0000)));
            let key =
                _mm512_mask_mov_epi64(key, _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(v, v), load!(r.miss));
            let mut ri = [0u32; 10];
            _mm256_storeu_si256(
                ri.as_mut_ptr().cast(),
                _mm256_add_epi32(
                    _mm512_cvtepi64_epi32(key),
                    _mm256_loadu_si256(r.origin.as_ptr().cast()),
                ),
            );
            let flag = r.numeric & cmp!(a, dbl!(r.plain));
            let valid = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(a, _mm512_setzero_pd())
                & _mm512_cmp_pd_mask::<_CMP_LT_OQ>(a, _mm512_set1_pd(31.));
            let cat = _mm512_cvttpd_epi32(_mm512_mask_mov_pd(_mm512_set1_pd(31.), valid, a));
            let pos = _mm256_add_epi32(cat, _mm256_loadu_si256(r.offset.as_ptr().cast()));
            let codes = _mm512_permutex2var_epi8(
                load!(r.cats[0]),
                _mm512_castsi256_si512(pos),
                load!(r.cats[2]),
            );
            let codes =
                _mm512_maskz_mov_epi32(r.category, _mm512_and_si512(codes, _mm512_set1_epi32(255)));
            let codes = _mm512_mask_mov_epi32(codes, u16::from(flag), _mm512_set1_epi32(1));
            let codes = _mm512_mask_mov_epi32(
                codes,
                u16::from(_mm512_cmp_pd_mask::<_CMP_UNORD_Q>(a, a)),
                load!(r.nan),
            );
            let pack = _mm512_permutexvar_epi8(load!(r.sel), codes);
            let ids = _mm512_dpbusd_epi32(load!(r.origin), load!(r.wt), pack);
            _mm_storel_epi64(
                ri.as_mut_ptr().add(8).cast(),
                _mm512_extracti32x4_epi32::<2>(ids),
            );

            let mut q = [_mm512_setzero_si512(); 3];
            for i in 1..10 {
                q[i % 3] = _mm512_add_epi64(
                    q[i % 3],
                    load!(self.keys.get_unchecked(ri[i] as usize & 65535).0),
                );
            }
            let key = _mm512_add_epi64(
                _mm512_add_epi64(q[0], q[1]),
                _mm512_add_epi64(q[2], load!(ground.key.0)),
            );
            let scale =
                _mm512_mask_mov_pd(_mm512_set1_pd(1.), self.gate as u8, _mm512_set1_pd(src));
            let mut acc = [_mm512_setzero_si512(); 4];
            for j in 0..16 {
                let w = if j == 15 {
                    _mm512_maskz_loadu_epi64(63, x.add(20 * j + 14).cast())
                } else {
                    _mm512_loadu_si512(x.add(20 * j + 14).cast())
                };
                let v = _mm512_castpd_si512(_mm512_mul_pd(dbl!(self.guard[j]), scale));
                acc[j % 4] = _mm512_ternarylogic_epi64::<0xf6>(acc[j % 4], w, v);
            }
            let z = _mm512_ternarylogic_epi64::<0xfe>(acc[0], acc[1], acc[2]);
            let e = _mm512_or_si512(z, acc[3]);
            let ok = _mm512_cmpeq_epi64_mask(e, _mm512_setzero_si512());
            let mut indices = _mm512_add_epi16(key, load!(self.base));
            if !F {
                indices = _mm512_add_epi16(indices, indices);
            }
            let mut edge = [0u16; 32];
            _mm512_storeu_si512(edge.as_mut_ptr().cast(), indices);
            std::hint::black_box(&mut edge);
            let mut h0 = load!(ground.v.hi);
            let mut h1 = _mm512_loadu_si512(ground.v.hi.as_ptr().add(8).cast());
            let mut l = load!(ground.v.lo);
            for i in 1..10 {
                let id = if i < 8 {
                    (ri[i] >> 16) as usize
                } else {
                    *self.classes.get_unchecked(ri[i] as usize) as usize
                };
                let k = *map.add(id) as usize;
                if F {
                    let v = &self.small.get_unchecked(k).0;
                    h0 = _mm512_add_epi64(h0, load!(v[0]));
                    h1 = _mm512_add_epi64(h1, load!(v[1]));
                } else {
                    let v = self.values.get_unchecked(k);
                    h0 = _mm512_add_epi64(h0, load!(v.hi));
                    h1 = _mm512_add_epi64(h1, _mm512_loadu_si512(v.hi.as_ptr().add(8).cast()));
                    l = _mm512_add_epi32(l, load!(v.lo));
                }
            }
            let mut total = _mm512_extracti64x2_epi64::<3>(key);
            if F {
                let mut sum = 0i64;
                for i in 0..B {
                    sum = sum.wrapping_add(*self.narrow.get_unchecked(edge[i] as usize));
                }
                total = _mm_add_epi64(total, _mm_cvtsi64_si128(sum));
            } else {
                for i in 0..B {
                    total = _mm_add_epi64(
                        total,
                        _mm_loadu_si128(
                            self.wide
                                .as_ptr()
                                .cast::<i64>()
                                .add(edge[i] as usize)
                                .cast(),
                        ),
                    );
                }
            }
            let u = _mm512_broadcastq_epi64(total);
            h0 = _mm512_add_epi64(h0, u);
            h1 = _mm512_add_epi64(h1, u);
            if !F {
                l = _mm512_add_epi32(l, _mm512_set1_epi32(_mm_extract_epi32::<2>(total)));
            }
            // Wide weights are low 23-bit residues plus a signed high limb.
            // Fewer than 64 residues fit an i32 total. Split the high limb again
            // at 52-23 bits; the original bound below 2^85 guarantees no signed
            // wrap after summation. Each piece now fits 53 bits, so the FMA with
            // an exact power of two rounds just once before adding the margin.
            macro_rules! send {
                ($h:expr,$b:expr,$y:expr) => {{
                    let z = if F {
                        _mm512_cvtepi64_pd($h)
                    } else {
                        let top = _mm512_cvtepi64_pd(_mm512_srai_epi64::<29>($h));
                        let bot = _mm512_cvtepi64_pd(_mm512_add_epi64(
                            _mm512_cvtepu32_epi64($b),
                            _mm512_and_si512(
                                _mm512_slli_epi64::<23>($h),
                                _mm512_set1_epi64((1i64 << 52) - 1),
                            ),
                        ));
                        _mm512_fmadd_pd(
                            top,
                            _mm512_set1_pd((1i64 << 52) as f64 * self.scale),
                            _mm512_mul_pd(bot, _mm512_set1_pd(self.scale)),
                        )
                    };
                    let margin = if F {
                        _mm512_fmadd_pd(z, _mm512_set1_pd(self.scale), _mm512_set1_pd(self.bias))
                    } else {
                        _mm512_add_pd(z, _mm512_set1_pd(self.bias))
                    };
                    _mm512_storeu_pd($y, crate::predict::sigmoid::bounded(margin));
                }};
            }
            send!(h1, _mm512_extracti64x4_epi64::<1>(l), y.add(8));
            send!(h0, _mm512_castsi512_si256(l), y);
            ok & 63 == 63
        }
    }
}
