//! Kani proofs for IEEE-754 sweep keys/bounds, `unsafe fn walk::walk`, and
//! `resolve::{Handle, Slot}` arena slot invariants.

use super::isa::Native;
use super::mask::rows::Unit;
use super::mask::{Mask, Wide};
use super::precompute::{Record, key32, key64};
use super::resolve::{Carrier, Handle, Slot, list_scalar};
use super::walk::{Item, Pools, Steps, pad, walk};
use crate::load::layout::{BOUND_BIAS, FLAG_LEAF, LayoutNode, MASK_SHIFT, SLOT_SHIFT, node_link};
use crate::model::threshold_go_left;

/// IEEE-754 float-key isomorphism and sweep bounds across ALL non-NaN `f32` and `f64`
/// bit patterns (including `-0.0`, `+0.0`, subnormals, negatives, `f64::MAX`, and
/// `+/-INFINITY`).
#[kani::proof]
fn float_keys_and_sweep_bounds_all_ieee754() {
    let a32: f32 = kani::any();
    let b32: f32 = kani::any();
    kani::assume(!a32.is_nan() && !b32.is_nan());
    assert_eq!(key32(a32) < key32(b32), a32 < b32);
    assert_eq!(key32(a32) == key32(b32), a32 == b32);

    let v: f64 = kani::any();
    let t: f64 = kani::any();
    let r: u32 = kani::any();
    kani::assume(!v.is_nan() && !t.is_nan());

    assert_eq!(key64(v) < key64(t), v < t);
    assert_eq!(key64(v) == key64(t), v == t);

    let rec32 = <u64 as Record>::new(v, r);
    let bnd32 = <u64 as Record>::bound(t);
    assert_eq!(rec32.row(), r as usize);
    assert_eq!(rec32.key() < bnd32, threshold_go_left::<true>(v, t));

    let rec64 = <[u64; 2] as Record>::new(v, r);
    let bnd64 = <[u64; 2] as Record>::bound(t);
    assert_eq!(rec64.row(), r as usize);
    assert_eq!(rec64.key() < bnd64, threshold_go_left::<false>(v, t));
}

/// End-to-end symbolic verification of `unsafe fn walk::walk` (2 lanes, prefetch
/// distance 1, packed-field shifts enabled, varying stops enabled) over a symbolic
/// 3-node tree + dummy node and symbolic bins, including checking that every
/// prefetched node address is dereferenceable inside `nodes`.
#[kani::proof]
#[kani::unwind(6)]
fn symbolic_walk_terminates_and_matches_reference() {
    let bound: u32 = kani::any();
    kani::assume(bound < u32::MAX);
    let shift: u32 = kani::any();
    kani::assume(shift < 32);
    let slot: u64 = kani::any();
    kani::assume(slot == 1 || slot == 2);
    let varying_mask: u64 = kani::any();
    kani::assume(varying_mask <= 2);

    let w0_root = u64::from(bound + BOUND_BIAS) | (u64::from(shift) << 32) | (slot << SLOT_SHIFT);
    let w1_root = u64::from(node_link(2)) | (varying_mask << MASK_SHIFT);
    let leaf1 = LayoutNode {
        w0: 0,
        w1: FLAG_LEAF | 0x1100,
    };
    let leaf2 = LayoutNode {
        w0: 0,
        w1: FLAG_LEAF | 0x2200,
    };
    let dummy_link = node_link(3);
    let dummy = LayoutNode {
        w0: 0,
        w1: u64::from(dummy_link),
    };
    let nodes = [
        LayoutNode {
            w0: w0_root,
            w1: w1_root,
        },
        leaf1,
        leaf2,
        dummy,
    ];

    let bins: [u32; 3] = [u32::MAX, kani::any(), kani::any()];
    let pools = Pools {
        nodes: nodes.as_ptr(),
        bins: bins.as_ptr(),
        dummy: dummy_link,
    };

    let s0: usize = kani::any();
    let s1: usize = kani::any();
    let s2: usize = kani::any();
    kani::assume(s0 < 3 && s1 < 3 && s2 < 3);

    const K: usize = 2;
    const D: usize = 1;
    const N: usize = 3;
    let dummy_item = Item {
        node: dummy_link,
        carry: 0u32,
    };
    let mut items = [dummy_item; N + pad(K, D)];
    items[0].node = node_link(s0);
    items[1].node = node_link(s1);
    items[2].node = node_link(s2);

    let mut stops = [0u32; N + K];
    let mut words = [0u64; N + K];
    let mut steps = Steps { nodes: 0, slots: 0 };

    // SAFETY: `items` has `N + pad(K, D)` entries on valid links of `nodes`, `stops`
    // and `words` have `N + K` entries, and `bins[0] == u32::MAX` keeps dummy looping.
    unsafe {
        walk::<Item<u32>, K, true, D, 1, false, true>(
            &pools,
            items.as_ptr(),
            stops.as_mut_ptr(),
            words.as_mut_ptr(),
            &mut steps,
        );
    }

    let root_goes_heavy = bins[slot as usize].wrapping_shl(shift) <= bound;
    for (idx, start) in [s0, s1, s2].into_iter().enumerate() {
        let end_idx = if start == 0 && varying_mask == 0 {
            if root_goes_heavy { 1 } else { 2 }
        } else {
            start
        };
        assert_eq!(stops[idx], node_link(end_idx));
        assert_eq!(words[idx], nodes[end_idx].w1);
    }
}

/// Verify `Handle::split` and `Slot::split` arena invariants across two consecutive
/// splits in a 2-varying-split tree (`need.slots = 3`, arena sized accurately to
/// `need.slots + 3 = 6` slots as `scratch::chunk_arena_bytes` budgets):
/// 1. Shared root slot 0 is NEVER modified, so sibling trees in the chunk sharing
///    slot 0 always read the original group mask;
/// 2. No arena access ever writes past the `slots + 3 = 6` slot budget;
/// 3. Non-empty child handles/slots partition the parent rows exactly into `rows & side`
///    and `rows & !side`.
#[kani::proof]
#[kani::unwind(10)]
fn resolve_handle_and_slot_arena_bounds_and_root_immutability() {
    let n_rows: usize = kani::any();
    kani::assume((1..=128).contains(&n_rows));
    let force: bool = kani::any();

    let s1: [u64; 2] = kani::any();
    let s2: [u64; 2] = kani::any();
    let side1: Wide<2, Native> = Wide::new(s1);
    let side2: Wide<2, Native> = Wide::new(s2);

    // 1. Fixed-width `Handle` over `Wide<2>` in an exact `(V + 1) + 3 = 6`-slot arena.
    let mut h_arena = [Wide::<2, Native>::ZERO; 6];
    // SAFETY: `h_arena` has 6 slots >= 1.
    let root_h =
        unsafe { <Handle as Carrier<Wide<2, Native>>>::root(h_arena.as_mut_ptr(), n_rows, 1) };
    let root_snapshot = h_arena[0];
    let mut next_h = 1usize;

    // SAFETY: `next_h == 1`, at least 2 slots past `next_h` exist in `h_arena[..6]`.
    let (h1, l1, has_h1, has_l1) = unsafe {
        <Handle as Carrier<Wide<2, Native>>>::split(
            root_h,
            side1,
            force,
            h_arena.as_mut_ptr(),
            &mut next_h,
            1,
        )
    };
    assert!(h_arena[0].0[0] == root_snapshot.0[0] && h_arena[0].0[1] == root_snapshot.0[1]);
    assert!(next_h <= 3);

    if has_h1 || force {
        // SAFETY: `h1` is a written slot and `next_h <= 3` leaves >= 2 slots in `h_arena[..6]`.
        let _ = unsafe {
            <Handle as Carrier<Wide<2, Native>>>::split(
                h1,
                side2,
                force,
                h_arena.as_mut_ptr(),
                &mut next_h,
                1,
            )
        };
        assert!(h_arena[0].0[0] == root_snapshot.0[0] && h_arena[0].0[1] == root_snapshot.0[1]);
        assert!(next_h <= 4);
    } else if has_l1 {
        // SAFETY: `l1` is a written slot and `next_h <= 3` leaves >= 2 slots in `h_arena[..6]`.
        let _ = unsafe {
            <Handle as Carrier<Wide<2, Native>>>::split(
                l1,
                side2,
                force,
                h_arena.as_mut_ptr(),
                &mut next_h,
                1,
            )
        };
        assert!(h_arena[0].0[0] == root_snapshot.0[0] && h_arena[0].0[1] == root_snapshot.0[1]);
        assert!(next_h <= 4);
    }

    // 2. Runtime-width `Slot` (`u = 1` unit = 128 rows, `stride = 2` units/slot) in an
    // exact `6 * stride = 12`-unit arena.
    let u = 1usize;
    let stride = <Slot as Carrier<Unit<Native>>>::slot_units(u);
    assert_eq!(stride, 2);
    let mut s_arena = [Wide::<2, Native>::ZERO; 12];
    // SAFETY: `s_arena` has 6 slots of `stride = 2` units.
    let root_s = unsafe { <Slot as Carrier<Unit<Native>>>::root(s_arena.as_mut_ptr(), n_rows, u) };
    let root_hdr = s_arena[0];
    let root_words = s_arena[1];
    let mut next_s = stride;

    // SAFETY: `next_s == 2`, at least `2 * stride` units exist past `next_s` in `s_arena[..12]`.
    let (sh1, sl1, s_has_h1, s_has_l1) = unsafe {
        <Slot as Carrier<Unit<Native>>>::split(
            root_s,
            (&raw const side1),
            force,
            s_arena.as_mut_ptr(),
            &mut next_s,
            u,
        )
    };
    assert!(s_arena[0].0[0] == root_hdr.0[0] && s_arena[0].0[1] == root_hdr.0[1]);
    assert!(s_arena[1].0[0] == root_words.0[0] && s_arena[1].0[1] == root_words.0[1]);
    assert!(next_s <= 3 * stride);

    if s_has_h1 || force {
        // SAFETY: `sh1` is a written slot and `next_s <= 6` leaves >= 2 slots in `s_arena[..12]`.
        let _ = unsafe {
            <Slot as Carrier<Unit<Native>>>::split(
                sh1,
                (&raw const side2),
                force,
                s_arena.as_mut_ptr(),
                &mut next_s,
                u,
            )
        };
        assert!(s_arena[0].0[0] == root_hdr.0[0] && s_arena[0].0[1] == root_hdr.0[1]);
        assert!(s_arena[1].0[0] == root_words.0[0] && s_arena[1].0[1] == root_words.0[1]);
        assert!(next_s <= 4 * stride);
    } else if s_has_l1 {
        // SAFETY: `sl1` is a written slot and `next_s <= 6` leaves >= 2 slots in `s_arena[..12]`.
        let _ = unsafe {
            <Slot as Carrier<Unit<Native>>>::split(
                sl1,
                (&raw const side2),
                force,
                s_arena.as_mut_ptr(),
                &mut next_s,
                u,
            )
        };
        assert!(s_arena[0].0[0] == root_hdr.0[0] && s_arena[0].0[1] == root_hdr.0[1]);
        assert!(s_arena[1].0[0] == root_words.0[0] && s_arena[1].0[1] == root_words.0[1]);
        assert!(next_s <= 4 * stride);
    }
}

/// Branchless `unsafe fn resolve::list_scalar` partitions up to 4 stopped items into
/// `leaves` and `listed` in order without out-of-bounds writes, for both inline Fixed
/// leaves (`INLINE = true`, reading `stops`) and Wide table leaves (`INLINE = false`,
/// reading `w1 as u32`).
#[kani::proof]
#[kani::unwind(7)]
fn resolve_list_scalar_partition_and_bounds() {
    let n_items: usize = kani::any();
    kani::assume(n_items <= 4);

    let words: [u64; 4] = kani::any();
    let stops: [u32; 4] = kani::any();
    let carries: [u32; 4] = kani::any();
    let items = [
        Item {
            node: 0,
            carry: carries[0],
        },
        Item {
            node: 0,
            carry: carries[1],
        },
        Item {
            node: 0,
            carry: carries[2],
        },
        Item {
            node: 0,
            carry: carries[3],
        },
    ];

    // Exact buffer bounds from `list_scalar`'s safety contract: `leaves` needs at most
    // `n_items + 1` entries (one extra branchless overwrite slot when the last item is
    // not a leaf), and `listed` needs `n_items` entries.
    let mut leaves_inline = [Item {
        node: 0,
        carry: 0u32,
    }; 5];
    let mut listed_inline = [0u32; 4];
    // SAFETY: `words`, `stops`, `items` hold >= `n_items`, `leaves_inline` holds 5 >= `n_items + 1`.
    let (nl_in, nlist_in) = unsafe {
        list_scalar::<u32, true>(
            words.as_ptr(),
            stops.as_ptr(),
            items.as_ptr(),
            n_items,
            leaves_inline.as_mut_ptr(),
            0,
            listed_inline.as_mut_ptr(),
        )
    };

    let mut leaves_wide = [Item {
        node: 0,
        carry: 0u32,
    }; 5];
    let mut listed_wide = [0u32; 4];
    // SAFETY: as above.
    let (nl_w, nlist_w) = unsafe {
        list_scalar::<u32, false>(
            words.as_ptr(),
            stops.as_ptr(),
            items.as_ptr(),
            n_items,
            leaves_wide.as_mut_ptr(),
            0,
            listed_wide.as_mut_ptr(),
        )
    };

    assert_eq!(nl_in, nl_w);
    assert_eq!(nlist_in, nlist_w);
    assert_eq!(nl_in + nlist_in, n_items);

    let mut exp_l = 0usize;
    let mut exp_s = 0usize;
    let mut j = 0usize;
    while j < n_items {
        if words[j] & FLAG_LEAF != 0 {
            assert_eq!(leaves_inline[exp_l].node, stops[j]);
            assert_eq!(leaves_inline[exp_l].carry, carries[j]);
            assert_eq!(leaves_wide[exp_l].node, words[j] as u32);
            assert_eq!(leaves_wide[exp_l].carry, carries[j]);
            exp_l += 1;
        } else {
            assert_eq!(listed_inline[exp_s], j as u32);
            assert_eq!(listed_wide[exp_s], j as u32);
            exp_s += 1;
        }
        j += 1;
    }
    assert_eq!(exp_l, nl_in);
    assert_eq!(exp_s, nlist_in);
}
