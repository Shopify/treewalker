//! Kani model-checking proofs for exact accumulators and layout-file validation
//! invariants (`cargo kani --lib --features layout-file --output-format=terse -j 4`).

use crate::exact::{FixedLeaf, RunSink, WIDE_SUMS, Wide, WideRuns, top_bits};
use crate::load::layout::{FLAG_LEAF, LayoutNode};

/// Any raw `i64` accepted by `FixedLeaf::validate_layout` decodes to the exact same
/// `i128` without shift UB, round-trips through `LayoutNode::fixed`, and stays below
/// the 125-bit per-leaf bound.
#[cfg(feature = "layout-file")]
#[kani::proof]
fn fixed_leaf_validate_and_layout_node_roundtrip() {
    let raw: i64 = kani::any();
    let leaf = FixedLeaf(raw);
    let node = LayoutNode::fixed(leaf);

    if raw >> 63 == (raw >> 62) & 1 {
        assert_eq!(node.w1 & FLAG_LEAF, FLAG_LEAF);
        assert_eq!(LayoutNode::fixed_value(node.w1), leaf);
    }

    if let Ok(validated) = leaf.validate_layout() {
        let decoded = i128::from(leaf);
        assert_eq!(decoded, validated);
        assert!(decoded.unsigned_abs() < (1u128 << 125));
        assert_eq!(LayoutNode::fixed_value(node.w1), leaf);
        assert_eq!(node.w1 & 0x80, 0);
        assert_eq!(node.w1 >> 63, (node.w1 >> 62) & 1);
    }
}

/// `top_bits(magnitude, s)` never triggers shift UB for any `s` in `1..=64` and any
/// `magnitude < 2^(64 + s)`, and equals `(magnitude >> s) | sticky`.
#[kani::proof]
fn top_bits_sticky_shift_exact() {
    let magnitude: u128 = kani::any();
    let s: u32 = kani::any();
    kani::assume((1..=64).contains(&s));
    if s < 64 {
        kani::assume(magnitude < (1u128 << (64 + s)));
    }

    let got = top_bits(magnitude, s);
    let high = (magnitude >> s) as u64;
    let mask = (1u128 << s) - 1;
    let sticky = u64::from((magnitude & mask) != 0);
    assert_eq!(got, high | sticky);
}

fn wide3_value(acc: &[i64; 3]) -> i128 {
    i128::from(acc[0]) + (i128::from(acc[1]) << 29) + (i128::from(acc[2]) << 58)
}

/// `Wide::normalize` and `Wide::add_clear_and_carry` preserve the exact weighted
/// 29-bit limb sum without overflow and leave lower limbs in `0..2^29` (including
/// multi-bit positive and negative carries past `2^29`).
#[kani::proof]
#[kani::solver(cadical)]
#[kani::unwind(4)]
fn wide_normalize_and_add_clear_carry_preserve_sum() {
    let w = Wide::spanning(0, 87, 8);
    assert_eq!(w.limbs(), 3);

    let lo: i64 = 1i64 << 31;
    let hi: i64 = 2;
    let mut acc: [i64; 3] = kani::any();
    let mut a: [i64; 3] = kani::any();
    let mut b: [i64; 3] = kani::any();
    kani::assume(
        acc[0] > -lo && acc[0] < lo && acc[1] > -lo && acc[1] < lo && acc[2] > -hi && acc[2] < hi,
    );
    kani::assume(a[0] > -lo && a[0] < lo && a[1] > -lo && a[1] < lo && a[2] > -hi && a[2] < hi);
    kani::assume(b[0] > -lo && b[0] < lo && b[1] > -lo && b[1] < lo && b[2] > -hi && b[2] < hi);

    let val64 = |x: &[i64; 3]| x[0] + (x[1] << 29) + (x[2] << 58);
    let want_norm = val64(&acc);
    let mut norm = acc;
    w.normalize(&mut norm);
    assert!(norm[0] >= 0 && norm[0] < (1 << 29));
    assert!(norm[1] >= 0 && norm[1] < (1 << 29));
    assert_eq!(val64(&norm), want_norm);

    let want_combined = val64(&acc) + val64(&a) + val64(&b);
    w.add_clear_and_carry(&mut acc, &mut a, &mut b);
    assert!(a[0] == 0 && a[1] == 0 && a[2] == 0);
    assert!(b[0] == 0 && b[1] == 0 && b[2] == 0);
    assert!(acc[0] >= 0 && acc[0] < (1 << 29));
    assert!(acc[1] >= 0 && acc[1] < (1 << 29));
    assert_eq!(val64(&acc), want_combined);
}

/// `Wide::leaf` places all 3 digits inside `0..limbs` so `WideLeaf::add_to` never
/// indexes past the accumulator, and reconstructs the exact scaled integer value.
#[kani::proof]
fn wide_leaf_in_bounds_and_exact() {
    let w = Wide::spanning(-20, 67, 4);
    assert_eq!(w.limbs(), 3);

    let raw_m: i32 = kani::any();
    let shift: i32 = kani::any();
    kani::assume(raw_m != i32::MIN);
    kani::assume((-20..=35).contains(&shift));
    let v = (raw_m as f64) * f64::from_bits(((1023 + shift) as u64) << 52);

    let leaf = w.leaf(v);
    let mut acc = [0i64; 3];
    // SAFETY: `acc` has `w.limbs() == 3` slots, matching `w`.
    unsafe { leaf.add_to(acc.as_mut_ptr()) };

    let want = i128::from(raw_m) << (shift + 20);
    assert_eq!(wide3_value(&acc), want);
}

/// `layout_file::validate::{span, partition}` reject every overflow, gap, or overlap,
/// and accept iff non-empty ranges partition `0..total` exactly once per index.
#[cfg(feature = "layout-file")]
#[kani::proof]
#[kani::solver(kissat)]
#[kani::unwind(10)]
fn validate_span_and_partition_soundness() {
    use crate::layout_file::validate::{partition, span};

    let start: usize = kani::any();
    let len: usize = kani::any();
    let total: usize = kani::any();
    let ok = span(start, len, total, "span").is_ok();
    let exact_ok = (start as u128) + (len as u128) <= (total as u128);
    assert_eq!(ok, exact_ok);

    let cap: usize = kani::any();
    kani::assume(cap <= 5);
    let (s0, e0): (usize, usize) = kani::any();
    let (s1, e1): (usize, usize) = kani::any();
    let (s2, e2): (usize, usize) = kani::any();
    kani::assume(s0 <= 6 && e0 <= 6 && s1 <= 6 && e1 <= 6 && s2 <= 6 && e2 <= 6);

    let orig = [s0..e0, s1..e1, s2..e2];
    let mut ranges = orig.clone();
    let accepted = partition(&mut ranges, cap, "partition").is_ok();

    let mut exact = orig.iter().all(|r| r.is_empty() || r.end <= cap);
    for cell in 0..6 {
        let owners = usize::from(orig[0].contains(&cell))
            + usize::from(orig[1].contains(&cell))
            + usize::from(orig[2].contains(&cell));
        if owners != usize::from(cell < cap) {
            exact = false;
        }
    }
    assert_eq!(accepted, exact);
}

/// `Decoder::align` and `Decoder::length` enforce zero-padded 16-byte section
/// alignment and reject truncated or `> 2^28` array lengths before allocation.
#[cfg(feature = "layout-file")]
#[kani::proof]
#[kani::unwind(18)]
fn layout_decoder_padding_and_allocation_guard() {
    use crate::layout_file::codec::{Checksum, Codec, Decoder};

    let wire: [u8; 24] = kani::any();
    let at: usize = kani::any();
    let total: usize = kani::any();
    kani::assume(at <= total && total <= wire.len());

    let mut dec = Decoder {
        inner: &wire[at..total],
        at,
        total,
        checksum: Checksum::default(),
        #[cfg(all(unix, target_pointer_width = "64"))]
        mapping: None,
    };

    let pad = (16 - at % 16) % 16;
    let align_res = dec.align();
    if pad > total - at {
        assert!(align_res.is_err());
    } else {
        let mut all_zero = true;
        let mut i = 0;
        while i < pad {
            if wire[at + i] != 0 {
                all_zero = false;
            }
            i += 1;
        }
        assert_eq!(align_res.is_ok(), all_zero);
        if all_zero {
            assert_eq!((dec.at) % 16, 0);
        }
    }

    // Fresh aligned decoder at offset 0 testing `Decoder::length::<LayoutNode>` (16B POD).
    let mut dec0 = Decoder {
        inner: &wire[..total],
        at: 0,
        total,
        checksum: Checksum::default(),
        #[cfg(all(unix, target_pointer_width = "64"))]
        mapping: None,
    };
    if let Ok(len) = dec0.length::<LayoutNode>() {
        assert!(total >= 16);
        assert!(len <= (1 << 28));
        assert!(len * LayoutNode::MIN_BYTES <= total - 16);
    }
}

/// `CategoryCodes::new` and `CategoryCodes::code` (both the 65-entry `< 64` lookup
/// table and the branchless `get_unchecked` binary search for categories `>= 64`)
/// never read out of bounds and match a linear reference scan across all `f64` inputs.
#[kani::proof]
#[kani::unwind(70)]
fn category_codebook_small_table_and_binary_search() {
    use crate::load::layout::CategoryCodes;
    use crate::model::category;

    let c0: u32 = kani::any();
    let c1: u32 = kani::any();
    let c2: u32 = kani::any();
    let c3: u32 = kani::any();
    kani::assume(c0 < c1 && c1 < c2 && c2 < c3);

    let mut books = Vec::new();
    let book = [c0, c1, c2, c3];
    let codes = CategoryCodes::new(&mut books, &book).unwrap();

    let x: f64 = kani::any();
    let got64 = codes.code::<false>(&books, x);
    let want64 = if x.is_nan() {
        1
    } else if let Some(cat) = category(x, false) {
        if cat == c0 {
            2
        } else if cat == c1 {
            3
        } else if cat == c2 {
            4
        } else if cat == c3 {
            5
        } else {
            0
        }
    } else {
        0
    };
    assert_eq!(got64, want64);
}

/// `WideRuns` and `unsafe fn add_in_turns` ring-buffer accumulation (`(turn + k) % 4`)
/// stay in bounds for any starting `turn` and leaf count `0..=6`, and `flush` folds all
/// four accumulators into entry 0 with the exact sum.
#[kani::proof]
#[kani::unwind(10)]
fn wide_runs_add_in_turns_and_flush_exact() {
    let w = Wide::spanning(0, 87, 8);
    let mut limbs = [0i64; 2 * 3];
    let mut sums = [0i64; WIDE_SUMS * 3];

    let count: usize = kani::any();
    kani::assume(count <= 6);
    let mut turn: usize = kani::any();
    kani::assume(turn < 1024);

    let v0 = w.leaf(1.0);
    let v1 = w.leaf(-2.0);
    let seq = [v0, v1, v0, v0, v1, v1];

    let mut sink = WideRuns::new(w, &mut limbs, &mut sums);
    sink.add_all_of(&mut turn, seq[..count].iter().copied());
    sink.flush(turn);

    let mut want = 0i64;
    let mut i = 0;
    while i < count {
        want += if i == 1 || i == 4 || i == 5 { -2 } else { 1 };
        i += 1;
    }
    let entry0 = limbs[0] + (limbs[1] << 29) + (limbs[2] << 58);
    assert_eq!(entry0, want);
    assert!(limbs[3] == 0 && limbs[4] == 0 && limbs[5] == 0);
}

/// `layout_file::storage::Storage<T>` raw-pointer `Vec::from_raw_parts` / `ManuallyDrop`
/// ownership transfer preserves elements and frees heap memory cleanly across empty
/// and non-empty vectors, `resize`, `DerefMut`, `Clone`, and `Drop`.
#[cfg(all(feature = "layout-file", unix, target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(8)]
fn storage_owned_vec_lifecycle_no_ub() {
    use crate::layout_file::storage::Storage;

    let init_len: usize = kani::any();
    kani::assume(init_len <= 3);
    let v0: u32 = kani::any();
    let fill: u32 = kani::any();

    let mut vec = Vec::new();
    let mut i = 0;
    while i < init_len {
        vec.push(v0.wrapping_add(i as u32));
        i += 1;
    }
    let mut storage = Storage::from(vec);
    assert_eq!(storage.len(), init_len);

    storage.resize(4, fill);
    assert_eq!(storage.len(), 4);
    storage[0] ^= 1;

    let cloned = storage.clone();
    assert_eq!(cloned.len(), 4);
    assert_eq!(cloned[0], storage[0]);
    assert_eq!(cloned[3], storage[3]);
}
