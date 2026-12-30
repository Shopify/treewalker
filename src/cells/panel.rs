//! Locally specialize the repeated ordinal columns of a panel. The probe
//! observes split ranks, not feature values or predictions. Every use
//! checks the entire current ordinal signature, including missing values.
use super::{BLOCK, Cells, Limb, Weights};
use std::arch::x86_64::{
    _mm_loadu_si128, _mm256_add_epi32, _mm256_cvtepu16_epi32, _mm256_set1_epi32, _mm256_setr_epi32,
    _mm256_setzero_si256, _mm256_slli_epi32, _mm512_add_epi64, _mm512_and_si512,
    _mm512_cvtepi64_pd, _mm512_fmadd_pd, _mm512_i32gather_epi64, _mm512_loadu_si512,
    _mm512_mask_storeu_pd, _mm512_mul_pd, _mm512_or_si512, _mm512_set1_epi64, _mm512_set1_pd,
    _mm512_slli_epi64, _mm512_srli_epi64,
};
const MAX: usize = 32;
const PROBES: usize = 4;

const MASK: i64 = (1i64 << 52) - 1;
#[repr(C)]
#[derive(Clone, Default)]
struct Column {
    lo: [i64; BLOCK],
    hi: [i64; BLOCK],
}
impl Column {
    const fn add(&mut self, lane: usize, value: i128, wide: bool) {
        self.lo[lane] = self.lo[lane].wrapping_add(if wide {
            (value as i64) & MASK
        } else {
            value as i64
        });
        if wide {
            self.hi[lane] = self.hi[lane].wrapping_add((value >> 52) as i64);
        }
    }
}
struct Band {
    feature: usize,
    lo: [f64; BLOCK],
    hi: [f64; BLOCK],
}
pub(crate) struct Panel {
    guard: Vec<Band>,
    width: usize,
    seen: usize,
    misses: usize,
    free: usize,
    first: [[u16; BLOCK]; MAX],
    start: [usize; MAX],
    vectors: Vec<Column>,
    cross: Vec<Column>,
}
impl Panel {
    pub(crate) fn reserve(c: &Cells) -> Option<Box<Self>> {
        c.keys.as_ref()?;
        if !is_x86_feature_detected!("avx512dq")
            || matches!(c.weights, Weights::Small(_))
            || !c.limbs
            || !c.lower.is_empty()
            || c.axes.len() > MAX
            || !(2..=8).contains(&(c.axes.len() - c.fixed))
            || c.mixed.len() < 2
            || c.axes[c.fixed..].iter().any(|a| a.len() > 128)
        {
            return None;
        }
        let mut start = [0usize; MAX];
        let mut rows = 1;
        for (i, a) in c.axes[1..c.fixed].iter().enumerate() {
            start[1 + i] = rows;
            rows += a.len();
        }
        if rows > 1024 {
            return None;
        }
        let width = c.axes[c.fixed..].iter().map(super::Axis::len).max()?;
        Some(Box::new(Self {
            guard: Vec::with_capacity(c.axes.len() - c.fixed),
            width: 0,
            seen: 0,
            misses: 0,
            free: 0,
            first: [[0; BLOCK]; MAX],
            start,
            vectors: vec![Column::default(); rows],
            cross: vec![Column::default(); width],
        }))
    }
    /// Try the inferred panel, leaving `out` untouched on a rejection.
    ///
    /// # Safety
    /// `c` must be the plan passed to `reserve`, and `rows` must hold one
    /// complete, checked group for that model and threshold precision.
    pub(crate) unsafe fn score<const F32: bool>(
        &mut self,
        c: &Cells,
        rows: &[f64],
        nf: usize,
        out: &mut [f64],
    ) -> bool {
        let n = out.len();
        if self.misses >= 3 || !(8..=BLOCK).contains(&n) || self.seen > 0 && n != self.width {
            return false;
        }
        if self.seen >= PROBES {
            return self.ready::<F32>(c, rows, nf, out);
        }
        let keys = c.keys.as_ref().unwrap();
        let mut codes = [[0u16; BLOCK]; MAX];
        let skip = if n == BLOCK {
            // SAFETY: key plan construction and the caller checked the ISA;
            // the validated group holds exactly BLOCK complete rows.
            unsafe {
                keys.varying::<F32>(rows, nf, &mut codes);
            }
            keys.skip
        } else {
            0u32
        };
        for (i, a) in c.axes[c.fixed..].iter().enumerate() {
            let axis = c.fixed + i;
            if skip & (1 << i) == 0 {
                a.rank_block::<F32>(rows, nf, &mut codes[axis], n);
            }
            if self.seen != 0 && axis != self.free && codes[axis] != self.first[axis] {
                if self.free != 0 {
                    self.misses = 3;
                    return false;
                }
                self.free = axis;
            }
        }
        if self.seen == 0 {
            self.width = n;
            self.first = codes;
        }
        self.seen += 1;
        if self.seen == PROBES {
            if self.bands::<F32>(c) {
                self.prepare(c);
            } else {
                self.misses = 3;
            }
        }
        false
    }
    fn ready<const F32: bool>(
        &mut self,
        c: &Cells,
        rows: &[f64],
        nf: usize,
        out: &mut [f64],
    ) -> bool {
        if !self.accept::<F32>(rows, nf) {
            self.misses += 1;
            return false;
        }
        let mut codes = [[0u16; BLOCK]; MAX];
        if self.free != 0 {
            let axis = &c.axes[self.free];
            let keys = c.keys.as_ref().unwrap();
            if self.width == BLOCK && (keys.skip >> (self.free - c.fixed)) & 1 != 0 {
                // SAFETY: vector dispatch and the key compiler checked the
                // ISA. The validated group contains exactly BLOCK rows.
                unsafe {
                    keys.selected::<F32>(rows, nf, &mut codes, self.free);
                }
            } else {
                axis.rank_block::<F32>(rows, nf, &mut codes[self.free], self.width);
            }
        }
        // SAFETY: the key and panel compilers checked the ISA and
        // operand widths. All ordinals belong to the current group.
        unsafe {
            match &c.weights {
                Weights::Small(_) => return false,
                Weights::Medium(w) => self.run::<F32, _>(c, rows, &codes[self.free], w, out),
                Weights::Full(w) => self.run::<F32, _>(c, rows, &codes[self.free], w, out),
            }
        }
        true
    }
    fn accept<const F32: bool>(&self, rows: &[f64], nf: usize) -> bool {
        for band in &self.guard {
            let mut ok = true;
            for j in 0..self.width {
                let v = rows[j * nf + band.feature];
                let x = if F32 { f64::from(v as f32) } else { v };
                ok &= x >= band.lo[j] && x <= band.hi[j];
            }
            if !ok {
                return false;
            }
        }
        true
    }
    fn bands<const F32: bool>(&mut self, c: &Cells) -> bool {
        for (i, a) in c.axes.iter().enumerate().skip(c.fixed) {
            if i == self.free {
                continue;
            }
            if a.categorical {
                return false;
            }
            let mut band = Band {
                feature: a.feature,
                lo: [f64::NEG_INFINITY; BLOCK],
                hi: [f64::INFINITY; BLOCK],
            };
            for (j, &v) in self.first[i][..self.width].iter().enumerate() {
                let r = usize::from(v);
                if r > a.cuts.len() {
                    return false;
                }
                if r > 0 {
                    let x = a.cuts[r - 1];
                    band.lo[j] = if F32 { x } else { x.next_up() };
                }
                if r < a.cuts.len() {
                    let x = a.cuts[r];
                    band.hi[j] = if F32 { x.next_down() } else { x };
                }
            }
            self.guard.push(band);
        }
        true
    }
    fn prepare(&mut self, c: &Cells) {
        let wide = matches!(c.weights, Weights::Full(_));
        let weight = |i: usize| match &c.weights {
            Weights::Small(w) => i128::from(w[i]),
            Weights::Medium(w) => i128::from(w[i]),
            Weights::Full(w) => w[i],
        };
        for strip in &c.mixed {
            if strip.b == self.free {
                continue;
            }
            for p in &strip.rows {
                let len = if p.a == 0 { 1 } else { c.axes[p.a].len() };
                for r in 0..len {
                    let off = c.offsets[p.base + r] as usize;
                    for (j, &col) in self.first[p.b].iter().enumerate() {
                        self.vectors[self.start[p.a] + r].add(
                            j,
                            weight(off + usize::from(col)),
                            wide,
                        );
                    }
                }
            }
        }
        // All mixed interactions have direct strips on this path. The
        // rest are either fixed by the signature or vary on one axis.
        for p in &c.varying {
            let free = p.a == self.free || p.b == self.free;
            let target = if free {
                &mut self.cross[..c.axes[self.free].len()]
            } else {
                &mut self.vectors[..1]
            };
            for (r, row) in target.iter_mut().enumerate() {
                for j in 0..BLOCK {
                    let rank = |axis: usize| {
                        if axis == self.free {
                            r
                        } else {
                            usize::from(self.first[axis][j])
                        }
                    };
                    let pos = c.offsets[p.base + rank(p.a)] + c.offsets[p.stride + rank(p.b)];
                    row.add(j, weight(pos as usize), wide);
                }
            }
        }
    }
    // A signed upper limb and a nonnegative low 52-bit limb keep the
    // additions independent across lanes. The compiler limits the final
    // magnitude to <2^104. Carrying once after the reductions yields a
    // signed high limb and an unsigned residue both exactly representable
    // in binary64, so the final fused conversion rounds exactly once.
    #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx2")]
    unsafe fn run<const F32: bool, T: Limb>(
        &self,
        c: &Cells,
        rows: &[f64],
        code: &[u16; BLOCK],
        w: &[T],
        out: &mut [f64],
    ) {
        let mut ranks = [0usize; MAX];
        // SAFETY: group shape and availability of AVX-512F/VL/DQ and AVX2
        // were checked before dispatch. The key compiler covers each rank.
        // Each full input code is an initialized ordinal of the free axis,
        // or zero in unused lanes. Strips are direct and cross is at least
        // that axis's width. Column is repr(C), two adjacent 16-i64 arrays.
        // The selected limb type is i64 or i128, little endian on x86-64.
        unsafe {
            let (common, _) =
                c.keys
                    .as_ref()
                    .unwrap()
                    .sum::<F32, T>(rows, &mut ranks, w, c.shared.len());
            let wide = size_of::<T>() == 16;
            let base = common.add(T::wrap(c.constant)).into();
            let mut lo = [_mm512_set1_epi64(if wide {
                (base as i64) & MASK
            } else {
                base as i64
            }); 2];
            let mut hi = [_mm512_set1_epi64((base >> 52) as i64); 2];
            for (&start, &r) in self.start.iter().zip(&ranks[..c.fixed]) {
                let v = &self.vectors[start + r];
                for h in 0..2 {
                    lo[h] = _mm512_add_epi64(
                        lo[h],
                        _mm512_loadu_si512(v.lo.as_ptr().add(8 * h).cast()),
                    );
                    if wide {
                        hi[h] = _mm512_add_epi64(
                            hi[h],
                            _mm512_loadu_si512(v.hi.as_ptr().add(8 * h).cast()),
                        );
                    }
                }
            }
            let mut index = [_mm256_setzero_si256(); 2];
            for h in 0..2 {
                let col = _mm256_cvtepu16_epi32(_mm_loadu_si128(code.as_ptr().add(8 * h).cast()));
                index[h] = if wide {
                    _mm256_add_epi32(col, col)
                } else {
                    col
                };
                let ix = _mm256_add_epi32(
                    _mm256_slli_epi32::<5>(col),
                    _mm256_add_epi32(
                        _mm256_set1_epi32((h * 8) as i32),
                        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                    ),
                );
                let ptr = self.cross.as_ptr().cast::<i64>();
                lo[h] = _mm512_add_epi64(lo[h], _mm512_i32gather_epi64::<8>(ix, ptr));
                if wide {
                    hi[h] = _mm512_add_epi64(hi[h], _mm512_i32gather_epi64::<8>(ix, ptr.add(16)));
                }
            }
            for strip in &c.mixed {
                if strip.b != self.free {
                    continue;
                }
                for p in &strip.rows {
                    let off = c.offsets[p.base + ranks[p.a]] as usize;
                    let ptr = w[off..off + strip.width].as_ptr().cast::<i64>();
                    for h in 0..2 {
                        let x = _mm512_i32gather_epi64::<8>(index[h], ptr);
                        if wide {
                            let y = _mm512_i32gather_epi64::<8>(index[h], ptr.add(1));
                            let upper = _mm512_or_si512(
                                _mm512_slli_epi64::<12>(y),
                                _mm512_srli_epi64::<52>(x),
                            );
                            hi[h] = _mm512_add_epi64(hi[h], upper);
                            lo[h] = _mm512_add_epi64(
                                lo[h],
                                _mm512_and_si512(x, _mm512_set1_epi64(MASK)),
                            );
                        } else {
                            lo[h] = _mm512_add_epi64(lo[h], x);
                        }
                    }
                }
            }
            let scale = _mm512_set1_pd(f64::from_bits(((1023 - c.exponent) as u64) << 52));
            for h in 0..2 {
                let v = if wide {
                    let upper = _mm512_add_epi64(hi[h], _mm512_srli_epi64::<52>(lo[h]));
                    let bottom = _mm512_and_si512(lo[h], _mm512_set1_epi64(MASK));
                    _mm512_fmadd_pd(
                        _mm512_cvtepi64_pd(upper),
                        _mm512_set1_pd((1u64 << 52) as f64),
                        _mm512_cvtepi64_pd(bottom),
                    )
                } else {
                    _mm512_cvtepi64_pd(lo[h])
                };
                let n = out.len().saturating_sub(8 * h).min(8);
                if n != 0 {
                    _mm512_mask_storeu_pd(
                        out.as_mut_ptr().add(8 * h),
                        ((1u16 << n) - 1) as u8,
                        _mm512_mul_pd(v, scale),
                    );
                }
            }
        }
    }
}
