//! Kani proofs for NEON wide-mask intrinsics, `unsafe` run difference-array writers
//! (`add_word_runs`, `Mask::add_runs`, `rows::add_runs`), and `unsafe fn rows::split`.

use super::rows::{self, Span, Unit};
use super::{Mask, Wide, scalar};
use crate::predict::isa::Native;

fn eq_words<const W: usize>(x: &[u64; W], y: &[u64; W]) {
    let mut i = 0;
    while i < W {
        assert_eq!(x[i], y[i]);
        i += 1;
    }
}

/// Prove the target vector load/store/bitwise/select intrinsics (NEON on AArch64,
/// SSE2/AVX2 on x86-64) match `scalar` bit-for-bit across all 1,024-bit `Wide<16>` masks.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[kani::proof]
#[kani::unwind(18)]
fn simd_wide16_bitwise_and_select_match_scalar() {
    #[cfg(target_arch = "aarch64")]
    use super::neon as vec_isa;
    #[cfg(target_arch = "x86_64")]
    use super::x86 as vec_isa;

    let a: [u64; 16] = kani::any();
    let b: [u64; 16] = kani::any();
    let c: bool = kani::any();

    eq_words(
        &vec_isa::and::<Native, 16>(&a, &b),
        &scalar::and::<Native, 16>(&a, &b),
    );
    eq_words(
        &vec_isa::and_not::<Native, 16>(&a, &b),
        &scalar::and_not::<Native, 16>(&a, &b),
    );
    eq_words(
        &vec_isa::or::<Native, 16>(&a, &b),
        &scalar::or::<Native, 16>(&a, &b),
    );
    eq_words(
        &vec_isa::xor::<Native, 16>(&a, &b),
        &scalar::xor::<Native, 16>(&a, &b),
    );
    eq_words(
        &vec_isa::select::<Native, 16>(c, &a, &b),
        &scalar::select::<Native, 16>(c, &a, &b),
    );
}

/// Exhaustively verify `u64::add_runs` over all `2^8` unrestricted bit patterns on an
/// 8-row group (covering 0 runs up to 4 alternating single-row runs), proving zero
/// OOB writes into `[i128; 9]` and exact prefix-sum reconstruction at every row.
#[kani::proof]
#[kani::solver(kissat)]
#[kani::unwind(10)]
fn word_mask_u64_add_runs_exhaustive_window() {
    let bits: u8 = kani::any();
    let mask = u64::from(bits);
    let v = i128::from(kani::any::<i32>());
    let mut diff = [0i128; 9];

    mask.add_runs(v, diff.as_mut_slice());

    let mut acc = 0i128;
    let mut r = 0;
    while r < 8 {
        acc += diff[r];
        let want = if (mask >> r) & 1 != 0 { v } else { 0 };
        assert_eq!(acc, want);
        r += 1;
    }
    acc += diff[8];
    assert_eq!(acc, 0);
}

/// Exhaustively verify `Wide<2>::add_runs` and `rows::add_runs` across ALL `2^6`
/// unrestricted bit patterns straddling the 64-bit word boundary (rows `61..67`,
/// covering single-run fast paths, multi-run `add_word_runs`, `below`/`above` carry
/// bits across bit 63 -> 64, all-zero, and single-word spans).
#[kani::proof]
#[kani::unwind(8)]
fn wide2_and_rows_add_runs_cross_word_boundary_exhaustive() {
    let raw: u8 = kani::any();
    let active = raw & 0x3f;
    let w0 = u64::from(active & 0x07) << 61;
    let w1 = u64::from(active >> 3);

    let mask: Wide<2> = Wide::new([w0, w1]);
    let v = i128::from(kani::any::<i8>());
    let mut diff_wide = [0i128; 68];
    mask.add_runs(v, diff_wide.as_mut_slice());

    let words = [w0, w1];
    let mut diff_rows = [0i128; 68];
    match (w0 != 0, w1 != 0) {
        (false, false) => rows::add_runs(&[], 0, v, diff_rows.as_mut_slice()),
        (true, false) => rows::add_runs(&words[..1], 0, v, diff_rows.as_mut_slice()),
        (false, true) => rows::add_runs(&words[1..], 1, v, diff_rows.as_mut_slice()),
        (true, true) => rows::add_runs(&words[..], 0, v, diff_rows.as_mut_slice()),
    }

    let mut acc_w = 0i128;
    let mut acc_r = 0i128;
    assert_eq!(diff_wide[0], 0);
    assert_eq!(diff_rows[0], 0);
    let mut k = 0usize;
    while k < 6 {
        let r = 61 + k;
        acc_w += diff_wide[r];
        acc_r += diff_rows[r];
        let want = if (active >> k) & 1 != 0 { v } else { 0 };
        assert_eq!(acc_w, want);
        assert_eq!(acc_r, want);
        k += 1;
    }
    acc_w += diff_wide[67];
    acc_r += diff_rows[67];
    assert_eq!(acc_w, 0);
    assert_eq!(acc_r, 0);
}

/// `unsafe fn rows::split` works both out-of-place and aliased in-place (`heavy == rows`),
/// and `Spans` returns the exact minimal nonzero word spans across 256-row runtime masks.
#[kani::proof]
#[kani::unwind(6)]
fn rows_split_inplace_and_spans_exact() {
    let r0: [u64; 2] = kani::any();
    let r1: [u64; 2] = kani::any();
    let s0: [u64; 2] = kani::any();
    let s1: [u64; 2] = kani::any();

    let rows_orig: [Unit; 2] = [Wide::new(r0), Wide::new(r1)];
    let side: [Unit; 2] = [Wide::new(s0), Wide::new(s1)];

    let lo: usize = kani::any();
    let hi: usize = kani::any();
    kani::assume(lo <= hi && hi <= 4);
    kani::assume((lo == hi) == (lo == 0 && hi == 0));
    let span = Span { lo, hi };
    let words = rows::words(&rows_orig);
    if !span.is_empty() {
        let mut idx = 2 * span.units().start;
        while idx < 2 * span.units().end {
            if idx < lo || idx >= hi {
                kani::assume(words[idx] == 0);
            }
            idx += 1;
        }
    }

    let mut heavy_out = [Wide::new([0; 2]); 2];
    let mut light_out = [Wide::new([0; 2]); 2];
    // SAFETY: all four buffers hold 2 units covering `span.units()`, and do not overlap.
    let (h_span, l_span) = unsafe {
        rows::split::<Native>(
            rows_orig.as_ptr(),
            side.as_ptr(),
            heavy_out.as_mut_ptr(),
            light_out.as_mut_ptr(),
            span,
        )
    };

    let mut inplace = rows_orig;
    let mut light_inplace = [Wide::new([0; 2]); 2];
    // SAFETY: `rows::split` explicitly allows `heavy == rows`.
    let (h_span_in, l_span_in) = unsafe {
        rows::split::<Native>(
            inplace.as_ptr(),
            side.as_ptr(),
            inplace.as_mut_ptr(),
            light_inplace.as_mut_ptr(),
            span,
        )
    };

    assert!(h_span.lo == h_span_in.lo && h_span.hi == h_span_in.hi);
    assert!(l_span.lo == l_span_in.lo && l_span.hi == l_span_in.hi);
    let mut u = span.units().start;
    while u < span.units().end {
        assert_eq!(inplace[u].0[0], heavy_out[u].0[0]);
        assert_eq!(inplace[u].0[1], heavy_out[u].0[1]);
        assert_eq!(light_inplace[u].0[0], light_out[u].0[0]);
        assert_eq!(light_inplace[u].0[1], light_out[u].0[1]);
        u += 1;
    }

    let hw = rows::words(&heavy_out);
    let lw = rows::words(&light_out);
    let sw = rows::words(&side);
    let mut idx = 2 * span.units().start;
    while idx < 2 * span.units().end {
        assert_eq!(hw[idx], words[idx] & sw[idx]);
        assert_eq!(lw[idx], words[idx] & !sw[idx]);
        idx += 1;
    }
    for (sub_span, buf) in [(h_span, hw), (l_span, lw)] {
        if sub_span.is_empty() {
            assert!(sub_span.lo == 0 && sub_span.hi == 0);
            let mut j = 2 * span.units().start;
            while j < 2 * span.units().end {
                assert_eq!(buf[j], 0);
                j += 1;
            }
        } else {
            assert!(sub_span.lo >= span.lo && sub_span.hi <= span.hi);
            assert!(buf[sub_span.lo] != 0 && buf[sub_span.hi - 1] != 0);
            let mut j = 2 * span.units().start;
            while j < sub_span.lo {
                assert_eq!(buf[j], 0);
                j += 1;
            }
            let mut k = sub_span.hi;
            while k < 2 * span.units().end {
                assert_eq!(buf[k], 0);
                k += 1;
            }
        }
    }
}
