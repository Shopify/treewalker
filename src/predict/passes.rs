//! One chunk's walk and resolve passes ([`Pass`]), and how a group's passes run their
//! walks ([`Walks`]): the lanes and prefetch distance each walk is compiled for.

use super::counters::{Clock, Stats};
use super::isa::Isa;
use super::kernel::Options;
use super::mask::Mask;
use super::resolve::{Carrier, LISTED_SLACK, Resolve, Splits, compress};
use super::scan::Scan;
use super::scratch::Queues;
use super::walk::{self, Item, MAX_PAD, Pools, Steps, lanes_of, pad};
use crate::rules::{Distance, pass_distance};

/// How a group's passes run their walks: with the rule's lanes for each walk, or a
/// research ablation's, a prefetch distance from `rules::DISTANCES` and, for the walk
/// without varying stops, a rate from `rules::RATES`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Walks {
    pub(super) lanes: Option<usize>,
    pub(super) distance: usize,
    pub(super) rate: usize,
}

impl Walks {
    /// The walks of `options` with the rule's `distance` and `rate`. With `ABLATE`,
    /// explicit `options` fields override the rule's; forced lanes keep the rule's
    /// distance and rate unless those are overridden too.
    pub(super) fn of<const ABLATE: bool>(options: Options, rule: Distance) -> Self {
        if ABLATE {
            Self {
                lanes: options.lanes,
                distance: options.distance.unwrap_or(rule.items),
                rate: options.rate.unwrap_or_else(|| usize::from(rule.rate)),
            }
        } else {
            Self {
                lanes: None,
                distance: rule.items,
                rate: usize::from(rule.rate),
            }
        }
    }

    /// The walks of a pass of `n` items, with the distance of
    /// [`crate::rules::pass_distance`], and the padding such a walk reads past the
    /// items; `varying` and `SHIFT` as for [`walk::walk`].
    pub(super) fn for_pass<const ABLATE: bool, const SHIFT: bool>(
        self,
        n: usize,
        varying: bool,
    ) -> (Self, usize) {
        let forced = if ABLATE { self.lanes } else { None };
        // The rule's lanes, evaluated at compile time. Called at run time, the const fn
        // is left to LLVM, which did not fold it at x86-64's dispatched base level:
        // there the rule's loop ran every pass, and `pass_distance` divided by a lane
        // count it could not see.
        let lanes = match forced.unwrap_or(0) {
            0 if varying => const { lanes_of(0, true, SHIFT) },
            0 => const { lanes_of(0, false, SHIFT) },
            k => k,
        };
        let distance = pass_distance(self.distance, n, lanes);
        (
            Self {
                lanes: self.lanes,
                distance,
                rate: self.rate,
            },
            pad(lanes, distance),
        )
    }
}

/// Run `$call` with `K` and `D` (and `R`, for a rated walk) as consts: the walk's
/// lanes (0 for the rule's), its prefetch distance, rounded up to a compiled one,
/// and its rate (1 without prefetch, or for the two-const unrated form). Production,
/// without `$ablate`, never instantiates forced lanes.
macro_rules! walk_with {
    (@dist_unrated $d:expr, $kk:literal) => {
        match $d {
            0 => go!($kk, 0),
            1 => go!($kk, 1),
            2 => go!($kk, 2),
            3..=4 => go!($kk, 4),
            5..=8 => go!($kk, 8),
            _ => go!($kk, 16),
        }
    };
    (@forced_unrated $lanes:ident, $d:ident, $($l:literal)+) => {
        match $lanes {
            $($l => walk_with!(@dist_unrated $d, $l),)+
            _ => unreachable!("lanes are checked at creation"),
        }
    };
    (@rate $r:expr, $kk:literal, $dd:literal) => {
        match $r {
            1 => go!($kk, $dd, 1),
            2 => go!($kk, $dd, 2),
            _ => go!($kk, $dd, 4),
        }
    };
    (@dist_rated $w:ident, $kk:literal) => {
        match $w.distance {
            0 => go!($kk, 0, 1),
            1 => walk_with!(@rate $w.rate, $kk, 1),
            2 => walk_with!(@rate $w.rate, $kk, 2),
            3..=4 => walk_with!(@rate $w.rate, $kk, 4),
            5..=8 => walk_with!(@rate $w.rate, $kk, 8),
            _ => walk_with!(@rate $w.rate, $kk, 16),
        }
    };
    (@forced_rated $lanes:ident, $w:ident, $($l:literal)+) => {
        match $lanes {
            $($l => walk_with!(@dist_rated $w, $l),)+
            _ => unreachable!("lanes are checked at creation"),
        }
    };
    ($ablate:expr, $walks:expr, |$k:ident, $d:ident| $call:expr) => {{
        macro_rules! go {
            ($kk:literal, $dd:literal) => {{
                const $k: usize = $kk;
                const $d: usize = $dd;
                $call
            }};
        }
        let w: Walks = $walks;
        let d = w.distance;
        match if $ablate { w.lanes } else { None } {
            None => walk_with!(@dist_unrated d, 0),
            // Forced lanes, research only: 1 to MAX_LANES, across the compiled
            // distances.
            Some(lanes) => walk_with!(@forced_unrated lanes, d, 1 2 3 4 5 6 7 8 9 10 11 12),
        }
    }};
    ($ablate:expr, $walks:expr, |$k:ident, $d:ident, $rr:ident| $call:expr) => {{
        macro_rules! go {
            ($kk:literal, $dd:literal, $r:literal) => {{
                const $k: usize = $kk;
                const $d: usize = $dd;
                const $rr: usize = $r;
                $call
            }};
        }
        let w: Walks = $walks;
        match if $ablate { w.lanes } else { None } {
            None => walk_with!(@dist_rated w, 0),
            // Forced lanes, research only: 1 to MAX_LANES, across the compiled
            // distances and rates.
            Some(lanes) => walk_with!(@forced_rated lanes, w, 1 2 3 4 5 6 7 8 9 10 11 12),
        }
    }};
}

pub(super) use walk_with;

/// One chunk's walk and resolve passes.
pub(super) struct Pass<'a, M> {
    pub(super) p: &'a Pools,
    /// Fixed leaf entries carry node links rather than Wide table indices.
    pub(super) inline_leaves: bool,
    pub(super) roots: &'a [u32],
    /// The group's rows.
    pub(super) n: usize,
    /// Units of `M` per mask ([`Carrier`]).
    pub(super) units: usize,
    pub(super) masks: &'a [M],
    /// A mask's room for scanned sides.
    pub(super) scratch: *mut M,
    pub(super) stats: &'a mut Stats,
    /// The chunk's bound on a pass's items and its leaf entries
    /// ([`Chunk::leaves`](super::scratch::Chunk::leaves)), which debug builds check
    /// after each resolve.
    #[cfg(debug_assertions)]
    pub(super) leaves: usize,
}

impl<M: Mask> Pass<'_, M> {
    /// [`Self::run`] at level `X` ([`Isa`]): where the build dispatches, out of line,
    /// with the body compiled inside the level's trampoline; elsewhere inlined.
    ///
    /// # Safety
    ///
    /// As for [`Self::run`].
    #[cfg_attr(not(dispatch), inline(always))]
    #[cfg_attr(dispatch, inline(never))]
    pub(super) unsafe fn run_at<
        X: Isa,
        C: Carrier<M>,
        const STATS: bool,
        const ABLATE: bool,
        const SCAN: bool,
        const EMPTY: bool,
        const SHIFT: bool,
    >(
        &mut self,
        walks: Walks,
        arena: &mut [M],
        queues: &mut Queues<C>,
        stops: &mut [u32],
        words: &mut [u64],
        scan: &mut impl Scan<M>,
    ) -> (usize, usize) {
        if X::NATIVE {
            // SAFETY: the caller's, which `run` shares.
            return unsafe {
                self.run::<X, C, STATS, ABLATE, SCAN, EMPTY, SHIFT>(
                    walks, arena, queues, stops, words, scan,
                )
            };
        }
        X::with7(
            #[inline(always)]
            |pass: &mut Self, walks, arena, queues, stops, words, scan| {
                // SAFETY: as above.
                unsafe {
                    pass.run::<X, C, STATS, ABLATE, SCAN, EMPTY, SHIFT>(
                        walks, arena, queues, stops, words, scan,
                    )
                }
            },
            self,
            walks,
            arena,
            queues,
            stops,
            words,
            scan,
        )
    }

    /// Every walk and resolve pass of the chunk; returns the number of leaf entries in
    /// `q.leaves` and how many of them, first, the first pass wrote. With `SCAN`,
    /// varying events scan their rows with `scan` instead of reading the precomputed
    /// masks; with `EMPTY`, they pass on sides without rows; with `SHIFT`, which a model with
    /// packed fields needs, the walks shift ([`walk::walk`]).
    ///
    /// # Safety
    ///
    /// The scratch holds the chunk as [`Model::masked_group`](crate::model::Model::masked_group) asserts, `masks` the all-rows
    /// mask and every predicate's left and right masks, `scratch` a mask, and `p` is
    /// valid for [`walk::walk`].
    #[cfg_attr(dispatch, inline(always))]
    #[cfg_attr(not(dispatch), inline(never))]
    pub(super) unsafe fn run<
        X: Isa,
        C: Carrier<M>,
        const STATS: bool,
        const ABLATE: bool,
        const SCAN: bool,
        const EMPTY: bool,
        const SHIFT: bool,
    >(
        &mut self,
        walks: Walks,
        arena: &mut [M],
        queues: &mut Queues<C>,
        stops: &mut [u32],
        words: &mut [u64],
        scan: &mut impl Scan<M>,
    ) -> (usize, usize) {
        let (p, u) = (self.p, self.units);
        // Listing fixed-width handles' varying stops may write LISTED_SLACK entries
        // past the last leaf entry and position: the scratch gives both that many more
        // than the chunk's leaves plus one, which the items' length bounds with the most
        // padding (`Model::masked_group` asserts it).
        if C::ARENA && !C::RUNTIME && compress::<X>() {
            let room = queues.items.len() - MAX_PAD + LISTED_SLACK;
            assert!(
                queues.leaves.len() >= room && queues.listed.len() >= room,
                "listing slack"
            );
        }
        // SAFETY: the caller sizes the arena for the chunk's slots, slot 0 included.
        let root = unsafe { C::root(arena.as_mut_ptr(), self.n, u) };
        for (item, &node) in queues.items.iter_mut().zip(self.roots) {
            // SAFETY: `item` is a live item.
            unsafe { put(item, node, root) };
        }
        let (mut items, mut next) = (queues.items.as_mut_ptr(), queues.next.as_mut_ptr());
        let (stops, words) = (stops.as_mut_ptr(), words.as_mut_ptr());
        let mut res = Resolve {
            stops: stops.cast_const(),
            words: words.cast_const(),
            masks: self.masks.as_ptr(),
            arena: arena.as_mut_ptr(),
            scratch: self.scratch,
            units: u,
            next_slot: C::slot_units(u),
            items,
            out: next,
            leaves: queues.leaves.as_mut_ptr(),
            n_leaves: 0,
            listed: queues.listed.as_mut_ptr(),
        };
        // Leaf entries of the first pass carry all rows.
        let mut first_pass = None;
        let mut n = self.roots.len();
        let dummy = Item {
            node: p.dummy,
            carry: C::NONE,
        };
        let (mut steps, mut seen) = (Steps::default(), Splits::default());
        let mut clock = Clock::<STATS>::start();
        while n > 0 {
            let (walks, pad) = walks.for_pass::<ABLATE, SHIFT>(n, true);
            // SAFETY: the caller sizes both queues for a pass's items plus the most
            // padding, the stops likewise, and the arena for the chunk's splits.
            unsafe {
                for k in 0..pad {
                    put(items.add(n + k), dummy.node, dummy.carry);
                }
                // The walk with varying stops prefetches every round
                // (`rules::RATES`): the unrated form leaves one walk per distance.
                walk_with!(ABLATE, walks, |K, D| walk::walk_at::<
                    X,
                    Item<C>,
                    K,
                    true,
                    D,
                    1,
                    STATS,
                    SHIFT,
                >(
                    p, items, stops, words, &mut steps
                ));
                clock = clock.lap(&mut self.stats.phases.walk);
                res.items = items;
                res.out = next;
                let leaves_before = res.n_leaves;
                let items_in_pass = n;
                n = if self.inline_leaves {
                    super::resolve::resolve::<X, M, C, SCAN, EMPTY, STATS, true>(
                        &mut res,
                        items_in_pass,
                        scan,
                        &mut seen,
                    )
                } else {
                    super::resolve::resolve::<X, M, C, SCAN, EMPTY, STATS, false>(
                        &mut res,
                        items_in_pass,
                        scan,
                        &mut seen,
                    )
                };
                clock = clock.lap(&mut self.stats.phases.resolve);
                // `resolve`'s contract: the items left for the next pass and the leaf
                // entries so far fit the chunk's count, so a pass that breaks it fails
                // here, before the next one walks and writes.
                #[cfg(debug_assertions)]
                assert!(
                    n + res.n_leaves <= self.leaves,
                    "a pass's items and leaf entries pass the chunk's bound: {n} items, {} \
                     leaf entries, bound {}",
                    res.n_leaves,
                    self.leaves
                );
                first_pass.get_or_insert(res.n_leaves);
                if STATS {
                    let c = &mut self.stats.counters;
                    let leaf_events = (res.n_leaves - leaves_before) as u64;
                    c.passes += 1;
                    c.leaf_events += leaf_events;
                    c.varying_events += items_in_pass as u64 - leaf_events;
                }
            }
            std::mem::swap(&mut items, &mut next);
        }
        if STATS {
            let c = &mut self.stats.counters;
            c.walk_steps += steps.nodes;
            c.lane_slots += steps.slots;
            c.splits += seen.splits;
            c.empty_sides += seen.empty_sides;
            if C::ARENA {
                c.arena_slots += (res.next_slot / C::slot_units(u) - 1) as u64;
            }
        }
        (res.n_leaves, first_pass.unwrap_or(0))
    }
}

/// `*to = Item { node, carry }`, on x86-64 as one 8-byte store for a 4-byte carrier:
/// LLVM otherwise writes the node and the (constant) carry with two 4-byte stores
/// there. AArch64 already pairs them (`stp`, or vector zips), which the 8-byte value
/// would undo.
///
/// # Safety
///
/// `to` is valid for writes, and a 4-byte `C` has no padding (every carrier).
#[inline(always)]
unsafe fn put<C: Copy>(to: *mut Item<C>, node: u32, carry: C) {
    if cfg!(target_arch = "x86_64") && size_of::<C>() == 4 {
        // SAFETY: the caller guarantees `to` and that `C` has no padding (the 4-byte
        // carriers are `u32` and its newtypes `Handle` and `Slot`), so `Item<C>`
        // (`repr(C)`) is the node's 4 bytes then the carry's.
        unsafe {
            let carry = u64::from(std::mem::transmute_copy::<C, u32>(&carry));
            let node = u64::from(node);
            // x86-64 is little-endian: the node is the low half.
            to.cast::<u64>().write_unaligned(node | carry << 32);
        }
    } else {
        // SAFETY: the caller guarantees `to`.
        unsafe { to.write(Item { node, carry }) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule(items: usize, rate: u8) -> Distance {
        Distance {
            items,
            rate,
            level: 2,
            latency: 8.0,
        }
    }

    #[test]
    fn forced_lanes_inherit_rule_distance_and_rate() {
        for (items, rate) in [(0, 1), (4, 1), (8, 2), (16, 4)] {
            let r = rule(items, rate);
            let o = Options {
                lanes: Some(4),
                ..Options::default()
            };
            let w = Walks::of::<true>(o, r);
            assert_eq!(w.lanes, Some(4));
            assert_eq!(w.distance, items);
            assert_eq!(w.rate, usize::from(rate));

            // Production (ABLATE = false) ignores options.lanes and keeps rule values.
            let prod = Walks::of::<false>(o, r);
            assert_eq!(prod.lanes, None);
            assert_eq!(prod.distance, items);
            assert_eq!(prod.rate, usize::from(rate));
        }

        // Explicit overrides (including disable_restart_prefetch -> distance = Some(0)).
        let r = rule(16, 4);
        let disabled = Walks::of::<true>(
            Options {
                lanes: Some(6),
                distance: Some(0),
                ..Options::default()
            },
            r,
        );
        assert_eq!(
            (disabled.lanes, disabled.distance, disabled.rate),
            (Some(6), 0, 4)
        );

        let overridden = Walks::of::<true>(
            Options {
                lanes: Some(6),
                distance: Some(8),
                rate: Some(2),
                ..Options::default()
            },
            r,
        );
        assert_eq!(
            (overridden.lanes, overridden.distance, overridden.rate),
            (Some(6), 8, 2)
        );
    }

    #[test]
    fn forced_lanes_for_pass_preserves_distance_above_one() {
        for (lanes, items, rate) in [(1, 4, 1), (4, 8, 2), (8, 16, 4), (12, 16, 4)] {
            let w = Walks::of::<true>(
                Options {
                    lanes: Some(lanes),
                    ..Options::default()
                },
                rule(items, rate),
            );
            // Enough items that pass_distance does not shrink `items`: n / lanes / 2 >= items.
            let n = 2 * lanes * items;
            for varying in [false, true] {
                let (pw, p) = w.for_pass::<true, false>(n, varying);
                assert_eq!(pw.lanes, Some(lanes));
                assert_eq!(pw.distance, items);
                assert_eq!(pw.rate, usize::from(rate));
                assert_eq!(p, pad(lanes, items));

                let (pw_shift, p_shift) = w.for_pass::<true, true>(n, varying);
                assert_eq!(pw_shift.distance, items);
                assert_eq!(p_shift, pad(lanes, items));
            }
        }

        // disable_restart_prefetch (distance = 0) stays 0 with forced lanes.
        let zero = Walks::of::<true>(
            Options {
                lanes: Some(4),
                distance: Some(0),
                ..Options::default()
            },
            rule(16, 4),
        );
        let (pw, p) = zero.for_pass::<true, false>(1024, true);
        assert_eq!(pw.distance, 0);
        assert_eq!(p, pad(4, 0));

        // Short passes still clamp to pass_distance(self.distance, n, lanes).
        let w = Walks::of::<true>(
            Options {
                lanes: Some(4),
                ..Options::default()
            },
            rule(16, 2),
        );
        let (short, p) = w.for_pass::<true, false>(16, false);
        assert_eq!(short.distance, 2);
        assert_eq!(p, pad(4, 2));
    }
}
