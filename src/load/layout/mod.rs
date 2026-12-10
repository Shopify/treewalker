//! The prediction layout, built at load from the decoded forest: integer bins per
//! slot, 16-byte pre-oriented nodes and, for Wide plans, a leaf-value table.
//!
//! Every split is one test, `bin[slot] <= k`: heavy when it holds. A slot is a chain
//! of nested sets over its feature's values, and a row's bin in it is its rank, the
//! first set of the chain that holds the row's value; a split names a slot and the
//! position k of its heavy set in the chain. A model of many categorical chains packs
//! their ranks as fields, several to a slot, and a split shifts its field to the top
//! first ("Packed fields").
//!
//! # Nodes
//!
//! The trees follow each other in input order, where they were decoded, each tree's
//! nodes in heavy-first preorder, as the research API's parsed nodes are numbered
//! too, so tree starts and prefix groups index both; one dummy node follows the last
//! tree. Tree order is the order of the tree starts, so a chunk's trees need not be
//! adjacent: a group reaches each node at most once, through one path per tree. The
//! Wide leaf values are in tree order. Splits and Wide leaves use two words:
//!
//! ```text
//! Word 0:
//!   0-31   a split's bound, its k or k + 1 (Links), pre-oriented; a leaf's
//!          leaf-value index
//!   32-36  a packed field's shift; 0 for other nodes
//!   37-63  bin slot
//! Word 1:
//!   0-31   the light child's link; for a leaf, its leaf-value index
//!   32     leaf
//!   33-62  mask field: 0 for the all-rows mask, which leaves read, and for
//!          constant splits; a split on varying predicate i reads its heavy side's
//!          mask, 2i + 1 when that is the left side and 2i + 2 when it is the right
//!   63     unused
//! ```
//!
//! Fixed leaves have word 0 = 0 and carry their packed value entirely in word 1:
//!
//! ```text
//! Word 0: 0 (bound 0, shift 0, bin slot 0)
//! Word 1:
//!   0-6    shift, 0..=124
//!   7      0
//!   8-31   signed odd significand's low 24 bits
//!   32     leaf flag, 1
//!   33-62  signed odd significand's remaining 30 bits (sign at 62)
//!   63     sign extension
//! ```
//!
//! That is [`FixedLeaf`]'s packed integer, significand << 8 | shift, with a gap
//! opened at the leaf flag; removing the gap restores it exactly. Every leaf's slot
//! is 0, as the lanes evaluate a leaf's test before its flag, and no walk follows a
//! leaf's low word as a link. A Fixed leaf's bits 33-62 are not a mask field, so
//! resolve selects the all-rows mask for it, and its leaf entry carries the stop's
//! link, through which the leaf pass reads word 1. Constant walks decode word 1
//! directly. Wide leaves keep their table indices.
//!
//! What bounds each field: links and leaf indices are 32-bit, and a model has at
//! most [`MAX_NODES`], 2^28 - 1, nodes with the dummy, a pool below 4 GiB, on every
//! target (Links); a bound is at most the node count or a chain's length, or a bit
//! split's 2^31 - 1; a shift is below 32; slots below 2^27 allow 2^25 features with
//! numeric splits; mask fields below 2^30 allow 2^29 - 1 varying predicates, each
//! with a mask per side. Each field is extracted with one shift, mask or 32-bit
//! compare, as narrower fields were: a 32-bit compare on word 0 ignores the shift and
//! the slot, and a 32-bit shift by word 0's high half reads only the shift.
//!
//! The heavy child is the next node. A varying node carries the same constant
//! encoding, for single rows and prefixes. The precompute writes both sides' masks
//! of every varying predicate, so resolve splits a stop's rows with the mask of its
//! heavy side and never flips it. A leaf reads the all-rows mask as its heavy side,
//! so splitting its rows changes nothing. A walk that stops at varying splits stops
//! where word 1 has a set bit in 32-62: the leaf flag or a mask field. That mask,
//! like the leaf flag alone, is one AArch64 logical immediate; a mask of word 1's top
//! bits would become a shift and a compare.
//!
//! # Links
//!
//! A link names a node: light children are links, and so are the walks' items and
//! stops and the trees' roots, and a lane steps from node to node by link. Its unit
//! and the form of a split's test follow the instruction set, chosen in one place,
//! [`BYTE_LINKS`] ([`crate::rules::lanes`] gives the reasons and the measurements):
//!
//! - x86-64: a node's byte offset, its index times [`NODE_BYTES`], so that its
//!   address is the pool's plus the link, with no shift: x86-64 scales an index
//!   register by at most 8. A split's bound is k + 1 and its test `bin < k + 1`, so
//!   that the walk selects its child on the carry flag alone (`cmovae`, one uop on
//!   Intel, where `cmova` for `bin <= k` reads two flags and takes two).
//! - Every other target: a node's index, which AArch64 scales by the node's 16 bytes
//!   in the add of its address (`add x, nodes, w, uxtw #4`), and a split's bound is
//!   k, its test `bin <= k`: `csinc` then selects the heavy child, the index plus 1,
//!   in one instruction.
//!
//! The heavy child's link is the node's plus [`LINK_STRIDE`]. Byte offsets are
//! 32-bit, and so is the dummy's heavy child's, one node past it, which the walk
//! computes: a model has at most [`MAX_NODES`] nodes with the dummy. Indices would
//! allow 2^32 - 1, but every target takes the same bound, so that a model loads, or
//! fails to, alike everywhere.
//!
//! # Numeric slots
//!
//! Slot 0 is the dummy's and holds `u32::MAX`. The dummy's word 0 is 0, a split on
//! slot 0 whose bound is 0: with indices k = 0, which `u32::MAX` is above, and with
//! byte offsets k + 1 = 0, which no bin is below. Either way it takes its light
//! child, itself. The other slots belong to the features that splits use, in feature
//! order. A feature with numeric splits takes four: its bin with missing values sent
//! left, sent right, and both inverted (`u32::MAX - bin`). A value's bin is the
//! number of the feature's sorted distinct thresholds below it (at or below it after
//! rounding for float32 models), so `x <= t_k` (`x < t_k` for float32) holds exactly
//! when `bin <= k`: the thresholds' sublevel sets are a chain. A split whose heavy
//! child is on the right reads an inverted slot with `u32::MAX - 1 - k` for its k:
//! `bin > k` holds exactly when `u32::MAX - bin <= u32::MAX - 1 - k`.
//!
//! # Categorical slots
//!
//! Each categorical feature has a codebook: the sorted distinct categories its
//! splits name. Its domain is their codes and two more: code 0 is no category, for
//! values in no list (negative, fractional past a listed category, out of range or
//! unlisted), code 1 is missing, and codebook entry j is code j + 2. Codes depend
//! only on the codebook's size, so any `u32` category works. A value's code is its
//! category's rank in the codebook, read from a table of 65 codes when every
//! category is below 64, and otherwise found by a binary search.
//!
//! A split sends left its listed codes and, when its default is left, missing: its
//! list. Its heavy set is the list or, by its heavy side, the complement. The
//! feature's distinct heavy sets are covered by chains ([`chains`]), each a slot
//! after the feature's numeric ones or a field of one ("Packed fields"), and a split
//! tests the position of its heavy set in its chain. Missing and unknown values are
//! ordinary codes, so no slot depends on a default direction.
//!
//! No category is in no list, so a chain's listed sets precede its complements,
//! and no category's rank in it, the chain's default, is the number of listed sets.
//! Another code's rank differs from the default only in chains with a set that
//! lists the code, so the rank tables hold, per feature, the defaults and per code
//! its exceptions, `(slot, rank)` where its rank differs: at most one per listed
//! code of each heavy set, so the tables grow with the model's lists, not with its
//! codes times its chains. A bins buffer holds the defaults and, after the slots,
//! each categorical feature's held code, whose exceptions its chain slots hold; a
//! fill restores the held code's exceptions and writes the new code's. Slots are
//! feature-relative, separate from the words, 16 bits each unless a feature needs
//! more than 65,536 slots, when every slot is 32 bits. Restores read only the slots.
//! The tables take at most [`crate::LoadOptions::max_rank_table_bytes`] in all.
//!
//! # Packed fields
//!
//! A chain of m sets has ranks 0 to m, a field of b = ⌈log2(m + 1)⌉ bits. A model
//! that packs ([`crate::rules::pack`]) packs each feature's fields into the fewest
//! 32-bit words, first-fit decreasing, each at the lowest free bit p of the first word
//! with room; a word left with one field takes it whole, as do all of a model that
//! doesn't pack, whose walks then don't shift. A split on a field shifts its
//! word left by s = 32 - b - p, which brings the field to the top, and its k is
//! ((k + 1) << (32 - b)) - 1: the shifted word is at most that exactly when the
//! field is at most k, whatever the fields below it hold. A whole word's field has
//! b = 32 and s = 0, today's chain, and a 1-bit field's k is 2^31 - 1.
//!
//! A word's default packs its fields' defaults, and a code's exceptions are its
//! words where they differ, so the tables take at most what unpacked chains' would,
//! and at most twice 4 × C bytes per word. The fill restores and writes words as it
//! did ranks. The cover ([`chains`]) takes the fewest chains unless it would need
//! more steps than a bound the model's features share; a model whose covers stop
//! short packs, so that an extra chain costs a field, not a slot.
//!
//! Packing costs the walks a shift at every lane step and, on Apple's AArch64, a lane
//! of the walk with varying stops; it saves the fills' exceptions, and once the
//! unpacked bins would leave L1, the bin's load from L2 on every step. The packing rule
//! weighs the two.

mod build;
mod chains;
mod exceptions;
#[cfg(feature = "layout-file")]
mod layout_file;
mod masks;
#[cfg(test)]
mod tests;

use std::hint::select_unpredictable;
use std::ops::Range;

use crate::LoadError;
use crate::exact::{FixedLeaf, WideLeaf};
use crate::model::category;

#[cfg(all(feature = "layout-file", unix, target_pointer_width = "64"))]
use crate::layout_file::storage::Storage as Array;
use exceptions::ExceptionSlots;
#[cfg(not(all(feature = "layout-file", unix, target_pointer_width = "64")))]
type Array<T> = Vec<T>;

#[cfg(all(feature = "layout-file", unix, target_pointer_width = "64"))]
fn array<T: crate::layout_file::codec::Pod>(values: Vec<T>) -> Array<T> {
    values.into()
}
#[cfg(not(all(feature = "layout-file", unix, target_pointer_width = "64")))]
const fn array<T>(values: Vec<T>) -> Array<T> {
    values
}

pub(crate) use build::{Built, Input};
pub(crate) use masks::{ChainPoint, MaskChain, MaskFeature, MaskPlan};

// ---------------------------------------------------------------------------
// Nodes
// ---------------------------------------------------------------------------

/// A 16-byte node; see the module documentation for its fields.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LayoutNode {
    pub(crate) w0: u64,
    pub(crate) w1: u64,
}

const _: () = assert!(size_of::<LayoutNode>() == 16 && align_of::<LayoutNode>() == 16);

/// A node's bytes.
pub(crate) const NODE_BYTES: u32 = 16;

/// Whether links are byte offsets, with a split's bound k + 1 for the test `bin < k +
/// 1`, as on x86-64; else node indices, with the bound k for `bin <= k`. The one
/// choice of the links' unit and the test's form, which the encoder and the walks
/// read through the items below (the module documentation, "Links").
const BYTE_LINKS: bool = cfg!(target_arch = "x86_64");

/// The heavy child's link less its node's: a node's bytes or 1.
pub(crate) const LINK_STRIDE: u32 = if BYTE_LINKS { NODE_BYTES } else { 1 };
/// A split's bound less its k: 1 with byte offsets, for the test `bin < k + 1`.
pub(crate) const BOUND_BIAS: u32 = BYTE_LINKS as u32;
/// Nodes a model may have, the dummy included, on every target: the dummy's byte
/// offset and its heavy child's, one node past it, are 32-bit.
pub(crate) const MAX_NODES: usize = (u32::MAX / NODE_BYTES) as usize;

const _: () = assert!(size_of::<LayoutNode>() == NODE_BYTES as usize);
const _: () = assert!(MAX_NODES == (1 << 28) - 1);

/// The link of the node at `index`, below [`MAX_NODES`].
#[inline]
pub(crate) const fn node_link(index: usize) -> u32 {
    index as u32 * LINK_STRIDE
}

/// The index of the node at `link`.
#[inline]
pub(crate) const fn node_index(link: u32) -> usize {
    (link / LINK_STRIDE) as usize
}

/// The node at `link` in the pool `nodes`.
///
/// # Safety
///
/// `link` is a node's of the pool.
#[inline]
pub(crate) const unsafe fn node_at(nodes: *const LayoutNode, link: u32) -> *const LayoutNode {
    // SAFETY: the caller's.
    unsafe {
        if BYTE_LINKS {
            nodes.byte_add(link as usize)
        } else {
            nodes.add(link as usize)
        }
    }
}

/// Whether a row whose bin is `bin` takes the heavy child of a split whose bound is
/// `bound`: `bin <= k`.
#[inline]
pub(crate) const fn takes_heavy(bin: u32, bound: u32) -> bool {
    if BYTE_LINKS {
        bin < bound
    } else {
        bin <= bound
    }
}

/// The bin a split of word 0 `w0` tests: `bin` shifted left by its shift, which a
/// 32-bit shift by word 0's high half reads alone, as it takes the amount modulo 32.
#[inline]
pub(crate) const fn shifted(bin: u32, w0: u64) -> u32 {
    bin.wrapping_shl((w0 >> SHIFT_AT) as u32)
}

/// Word 0: the payload, a packed field's shift and the slot.
pub(crate) const PAYLOAD_MASK: u64 = 0xFFFF_FFFF;
const SHIFT_AT: u32 = 32;
pub(crate) const SLOT_SHIFT: u32 = 37;
const SLOT_BITS: u32 = 27;
/// Word 1: the light child, the leaf flag and the mask field.
pub(crate) const CHILD_MASK: u64 = 0xFFFF_FFFF;
pub(crate) const FLAG_LEAF: u64 = 1 << 32;
pub(crate) const MASK_SHIFT: u32 = 33;
pub(crate) const MASK_BITS: u32 = 30;
pub(crate) const MASK_FIELD: u64 = (1 << MASK_BITS) - 1;
/// The bits of word 1 that stop a walk at varying splits: the leaf flag and the
/// mask field. Splits keep bit 63 clear: a test of word 1's top 32 bits would compile to
/// a shift and a compare rather than one AArch64 logical immediate.
pub(crate) const STOPS_VARYING: u64 = FLAG_LEAF | MASK_FIELD << MASK_SHIFT;
/// Varying predicates a model may have: predicate i takes the fields 2i + 1 and
/// 2i + 2, both below 2^30.
pub(crate) const MAX_PREDICATES: usize = ((1 << MASK_BITS) - 1) / 2;
/// Bin slots a model may have.
const MAX_SLOTS: usize = 1 << SLOT_BITS;

const _: () = assert!(SLOT_SHIFT + SLOT_BITS == u64::BITS);
const _: () = assert!(SHIFT_AT == u32::BITS && SLOT_SHIFT == SHIFT_AT + u32::BITS.ilog2());
const _: () = assert!(FLAG_LEAF == 1 << 32 && MASK_SHIFT == 33);
const _: () = assert!(MASK_SHIFT + MASK_BITS == 63);
const _: () = assert!(2 * MAX_PREDICATES as u64 <= MASK_FIELD);

impl LayoutNode {
    /// A fixed leaf: slot and shift zero, with its value around word 1's leaf flag.
    pub(crate) const fn fixed(value: FixedLeaf) -> Self {
        let bits = value.0 as u64;
        Self {
            w0: 0,
            w1: (bits & CHILD_MASK) | ((bits & !CHILD_MASK) << 1) | FLAG_LEAF,
        }
    }

    /// Decode a fixed leaf's word 1, also returned directly by constant walks.
    #[expect(
        clippy::inline_always,
        reason = "the leaf pass must decode without a call"
    )]
    #[inline(always)]
    pub(crate) const fn fixed_value(word: u64) -> FixedLeaf {
        FixedLeaf(((word as i64 >> 1) & !(CHILD_MASK as i64)) | (word & CHILD_MASK) as i64)
    }

    /// The dummy at `link`: a numeric split on slot 0 whose bound is 0, so that it
    /// always takes its light child, itself (the module documentation).
    const fn dummy(link: u32) -> Self {
        Self {
            w0: 0,
            w1: link as u64,
        }
    }

    /// The light child's link; a Wide leaf's table index (not meaningful for Fixed leaves).
    #[inline]
    pub(crate) const fn child(self) -> u32 {
        (self.w1 & CHILD_MASK) as u32
    }

    /// The mask field: 0 for Wide leaves and constant splits, else the index of the
    /// heavy side's mask, `2i + 1` (left) or `2i + 2` (right) for predicate `i`.
    /// Fixed leaves carry value bits here, and resolve selects mask 0 for them.
    #[cfg(test)]
    #[inline]
    pub(crate) const fn mask_field(self) -> usize {
        ((self.w1 >> MASK_SHIFT) & MASK_FIELD) as usize
    }

    #[inline]
    pub(crate) const fn slot(self) -> usize {
        (self.w0 >> SLOT_SHIFT) as usize
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn is_leaf(self) -> bool {
        self.w1 & FLAG_LEAF != 0
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn is_varying(self) -> bool {
        !self.is_leaf() && self.mask_field() != 0
    }

    /// Word 0's low 32 bits: a split's bound, Wide leaf's table index, or Fixed leaf's 0.
    #[inline]
    pub(crate) const fn payload(self) -> u32 {
        (self.w0 & PAYLOAD_MASK) as u32
    }

    /// A split's shift, which brings its packed field to the top; 0 for other nodes.
    #[cfg(test)]
    #[inline]
    pub(crate) const fn shift(self) -> u32 {
        (self.w0 >> SHIFT_AT) as u32 & (u32::BITS - 1)
    }

    /// Whether a split goes to its heavy child, reading `bins`: `bin <= k`, with
    /// `SHIFT` the bin shifted by the split's shift, as a model with packed fields
    /// needs.
    /// Varying nodes answer through their constant encoding.
    #[inline]
    pub(crate) fn goes_heavy<const SHIFT: bool>(self, bins: &[u32]) -> bool {
        let bin = bins[self.slot()];
        takes_heavy(
            if SHIFT { shifted(bin, self.w0) } else { bin },
            self.payload(),
        )
    }
}

// ---------------------------------------------------------------------------
// Bins
// ---------------------------------------------------------------------------

/// Categorical codes: no category, missing, then the codebook's entries.
pub(crate) const NO_CATEGORY: u32 = 0;
pub(crate) const MISSING: u32 = 1;
pub(crate) const FIRST_CATEGORY: u32 = 2;
/// Categories below this take their codes from a table, as a 64-bit set of them
/// would fit one machine word; the table costs 260 bytes per feature.
const SMALL_CATEGORIES: u32 = u64::BITS;

/// How a feature's input value becomes a categorical code: its codebook, at
/// `start..start + len` in [`BinMap::books`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CategoryCodes {
    start: u32,
    len: u32,
    /// When every category is below 64, the offset in the books of a table of 65
    /// codes: category c's at c, and no category's at 64 for the others. A lookup
    /// then takes a compare and a load instead of a search of the codebook.
    small: Option<u32>,
}

impl CategoryCodes {
    /// The feature's codebook in `books`.
    #[inline]
    fn book(self, books: &[u32]) -> &[u32] {
        &books[self.start as usize..(self.start + self.len) as usize]
    }

    /// The feature's codes: its categories', no category and missing.
    pub(crate) const fn domain(self) -> usize {
        self.len as usize + FIRST_CATEGORY as usize
    }

    /// The codes of the codebook `book`, which is appended to `books` with its
    /// table if it has one.
    pub(crate) fn new(books: &mut Vec<u32>, book: &[u32]) -> Result<Self, LoadError> {
        let start = crate::load::u32_extent(books.len(), book.len(), "codebooks")?;
        books.extend_from_slice(book);
        let small = if book.iter().all(|&c| c < SMALL_CATEGORIES) {
            let table =
                crate::load::u32_extent(books.len(), SMALL_CATEGORIES as usize + 1, "codebooks")?;
            let mut codes = [NO_CATEGORY; SMALL_CATEGORIES as usize + 1];
            for (j, &c) in book.iter().enumerate() {
                codes[c as usize] = j as u32 + FIRST_CATEGORY;
            }
            books.extend_from_slice(&codes);
            Some(table)
        } else {
            None
        };
        Ok(Self {
            start,
            len: book.len() as u32,
            small,
        })
    }

    /// The code of category `c`: its codebook entry's, or no category.
    #[inline]
    fn of(self, books: &[u32], c: u32) -> u32 {
        if let Some(table) = self.small {
            return books[table as usize + c.min(SMALL_CATEGORIES) as usize];
        }
        let book = self.book(books);
        let (mut lo, mut len) = (0, book.len());
        while len > 0 {
            let half = len / 2;
            // SAFETY: the search keeps lo + len <= book.len(), and half < len.
            let below = unsafe { *book.get_unchecked(lo + half) } < c;
            lo = select_unpredictable(below, lo + half + 1, lo);
            len = select_unpredictable(below, len - half - 1, half);
        }
        let found = lo < book.len() && book[lo] == c;
        select_unpredictable(found, lo as u32 + FIRST_CATEGORY, NO_CATEGORY)
    }

    /// The code of `x`: missing, or its category's. Float32 models round first;
    /// fractional categories truncate.
    #[inline]
    pub(crate) fn code<const F32: bool>(self, books: &[u32], x: f64) -> u32 {
        if x.is_nan() {
            return MISSING;
        }
        category(x, F32).map_or(NO_CATEGORY, |c| self.of(books, c))
    }
}

/// A categorical feature's slots: how its values become codes, and where each code's
/// words of rank fields differ from no category's, its exceptions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CategoryBins {
    pub(crate) codes: CategoryCodes,
    /// Its first slot, and its slots ([`Self::slots`]), each a word of rank fields.
    pub(crate) slot: usize,
    slots: usize,
    /// Its codes' exception bounds, `domain + 1` entries from here in
    /// [`BinMap::offsets`].
    pub(crate) offsets: usize,
    /// Its index among the categorical features: a bins buffer holds, at
    /// `n_slots + held`, the code whose exceptions its slots hold.
    pub(crate) held: usize,
}

impl CategoryBins {
    /// Its slots.
    pub(crate) const fn slots(&self) -> usize {
        self.slots
    }
}

/// The bins one feature fills.
#[derive(Clone, Debug)]
struct FeatureBins {
    feature: usize,
    /// Its thresholds in [`BinMap::thresholds`] and their first slot; empty without
    /// numeric splits.
    thresholds: Range<usize>,
    slot: usize,
    /// Its categorical slots, if it has categorical splits.
    categories: Option<CategoryBins>,
}

/// What a row's features become: which slots each feature fills, and how.
#[derive(Clone, Debug)]
pub(crate) struct BinMap {
    f32: bool,
    n_features: usize,
    n_slots: usize,
    thresholds: Vec<f64>,
    /// Every categorical feature's codebook.
    pub(crate) books: Vec<u32>,
    /// Every slot's default bin: no category's word of ranks in the categorical
    /// slots, `u32::MAX` in the dummy's and 0 in the numeric slots.
    pub(crate) defaults: Vec<u32>,
    /// Every categorical feature's codes' exceptions, `(slot, word)` in increasing
    /// slot order, code `e`'s at `offsets[e]..offsets[e + 1]` from its feature's
    /// offsets.
    pub(crate) offsets: Vec<u32>,
    /// Feature-relative slots, separate so a restore need not read the words.
    exception_slots: ExceptionSlots,
    /// The word paired with each exception slot.
    exception_words: Array<u32>,
    /// Whether some split shifts its word: a word holds two rank fields or more.
    shifts: bool,
    /// The categorical features.
    n_categorical: usize,
    /// The constant and the varying features with splits, each in feature order.
    constant: Vec<FeatureBins>,
    varying: Vec<FeatureBins>,
}

/// The dummy's slot.
const DUMMY_SLOT: usize = 0;

/// Restore a feature's slots in one copy from the defaults, rather than one
/// exception at a time, when its held code has more exceptions than its slots / this.
const RESTORE_DENSITY: usize = 8;

impl BinMap {
    /// Slots in a bins buffer.
    #[inline]
    pub(crate) const fn n_slots(&self) -> usize {
        self.n_slots
    }

    /// A bins buffer: the defaults, and after the slots each categorical feature's
    /// held code, no category, which has no exceptions.
    pub(crate) fn new_bins(&self) -> Vec<u32> {
        let mut bins = self.defaults.clone();
        bins.resize(self.n_slots + self.n_categorical, NO_CATEGORY);
        bins
    }

    #[inline]
    fn exception_range(&self, c: CategoryBins, code: u32) -> Range<usize> {
        let at = c.offsets + code as usize;
        self.offsets[at] as usize..self.offsets[at + 1] as usize
    }

    /// Code `code`'s feature-relative slots and words.
    #[inline]
    pub(crate) fn exceptions(
        &self,
        c: CategoryBins,
        code: u32,
    ) -> impl ExactSizeIterator<Item = (usize, u32)> + '_ {
        self.exception_range(c, code)
            .map(move |i| (self.exception_slots.at(i), self.exception_words[i]))
    }

    /// Whether some split shifts its word, so that the walks shift.
    #[inline]
    pub(crate) const fn has_shifts(&self) -> bool {
        self.shifts
    }

    /// Bytes of the rank tables: the categorical slots' defaults, the codes'
    /// exception bounds and the exceptions.
    pub(crate) fn rank_table_bytes(&self) -> usize {
        size_of::<u32>() * (self.chain_slots() + self.offsets.len())
            + self.exception_slots.bytes()
            + size_of_val(self.exception_words.as_slice())
    }

    /// Code `code`'s words in the slots of `c`.
    #[cfg(test)]
    pub(crate) fn ranks_of(&self, c: CategoryBins, code: u32) -> Vec<u32> {
        let mut words = self.defaults[c.slot..c.slot + c.slots()].to_vec();
        for (s, w) in self.exceptions(c, code) {
            words[s] = w;
        }
        words
    }

    /// The categorical features' slots, words of rank fields.
    pub(crate) fn chain_slots(&self) -> usize {
        self.constant
            .iter()
            .chain(&self.varying)
            .filter_map(|b| b.categories)
            .map(|c| c.slots())
            .sum()
    }

    /// A feature's bins, if it has splits.
    #[cfg(test)]
    fn feature(&self, feature: usize) -> Option<&FeatureBins> {
        [&self.constant, &self.varying]
            .into_iter()
            .find_map(|list| {
                list.binary_search_by_key(&feature, |b| b.feature)
                    .ok()
                    .map(|i| &list[i])
            })
    }

    /// The constant features that splits read, whose bins come from a group's first
    /// row.
    #[cfg(debug_assertions)]
    pub(crate) fn constant_features(&self) -> impl Iterator<Item = usize> + '_ {
        self.constant.iter().map(|b| b.feature)
    }

    /// A varying feature's categorical slots, if it has categorical splits.
    pub(crate) fn varying_categories(&self, feature: usize) -> Option<CategoryBins> {
        let i = self
            .varying
            .binary_search_by_key(&feature, |b| b.feature)
            .ok()?;
        self.varying[i].categories
    }

    /// A feature's sorted distinct thresholds.
    #[cfg(test)]
    pub(crate) fn feature_thresholds(&self, feature: usize) -> &[f64] {
        self.feature(feature)
            .map_or(&[], |b| &self.thresholds[b.thresholds.clone()])
    }

    /// A feature's categorical slots.
    #[cfg(test)]
    pub(crate) fn feature_categories(&self, feature: usize) -> Option<CategoryBins> {
        self.feature(feature).and_then(|b| b.categories)
    }

    /// A feature's codebook; empty without categorical splits.
    #[cfg(test)]
    pub(crate) fn feature_book(&self, feature: usize) -> &[u32] {
        self.feature_categories(feature)
            .map_or(&[], |c| c.codes.book(&self.books))
    }

    /// A feature's first numeric slot, if it has numeric splits.
    #[cfg(test)]
    pub(crate) fn numeric_slot(&self, feature: usize) -> Option<usize> {
        self.feature(feature)
            .filter(|b| !b.thresholds.is_empty())
            .map(|b| b.slot)
    }

    /// [`Self::fill_with`] at the model's precision.
    #[cfg(test)]
    pub(crate) fn fill(&self, row: &[f64], bins: &mut [u32], all: bool) {
        if self.f32 {
            self.fill_with::<true>(row, bins, all);
        } else {
            self.fill_with::<false>(row, bins, all);
        }
    }

    /// Fill `bins`, a buffer of [`Self::new_bins`], from `row`, for a float32 model
    /// with `F32`, else a float64 model: the constant features' slots, and with `all`
    /// the varying features' too, as a single row needs. Slots of features without
    /// splits are left as they are. A categorical feature's chain slots hold the
    /// defaults but for its held code's exceptions.
    #[inline]
    pub(crate) fn fill_with<const F32: bool>(&self, row: &[f64], bins: &mut [u32], all: bool) {
        debug_assert_eq!(F32, self.f32);
        assert!(row.len() >= self.n_features && bins.len() >= self.n_slots + self.n_categorical);
        let varying: &[FeatureBins] = if all { &self.varying } else { &[] };
        for b in self.constant.iter().chain(varying) {
            let x = row[b.feature];
            let thresholds = &self.thresholds[b.thresholds.clone()];
            if !thresholds.is_empty() {
                let (left, right) = if x.is_nan() {
                    (0, thresholds.len() as u32)
                } else {
                    let bin = count_below::<F32>(thresholds, x) as u32;
                    (bin, bin)
                };
                let s = b.slot;
                bins[s] = left;
                bins[s + 1] = right;
                bins[s + 2] = u32::MAX - left;
                bins[s + 3] = u32::MAX - right;
            }
            if let Some(c) = b.categories {
                let code = c.codes.code::<F32>(&self.books, x);
                let held = self.n_slots + c.held;
                if code == bins[held] {
                    continue;
                }
                match &self.exception_slots {
                    ExceptionSlots::Narrow(slots) => self.fill_category(slots, c, code, bins),
                    ExceptionSlots::Wide(slots) => self.fill_category(slots, c, code, bins),
                }
                bins[held] = code;
            }
        }
        bins[DUMMY_SLOT] = u32::MAX;
    }

    /// Fill only the varying features' slots in `bins` from `row`, for a single-row
    /// range of a group whose constant features are already in `bins`.
    ///
    /// Kept separate from [`Self::fill_with`] rather than sharing a slice helper:
    /// factoring [`Self::fill_with`]'s loop perturbed post-LTO basic-block layout in
    /// the existing `predict_group` kernels (`asm_identity.py`).
    #[inline]
    pub(crate) fn fill_varying<const F32: bool>(&self, row: &[f64], bins: &mut [u32]) {
        debug_assert_eq!(F32, self.f32);
        assert!(row.len() >= self.n_features && bins.len() >= self.n_slots + self.n_categorical);
        for b in &self.varying {
            let x = row[b.feature];
            let thresholds = &self.thresholds[b.thresholds.clone()];
            if !thresholds.is_empty() {
                let (left, right) = if x.is_nan() {
                    (0, thresholds.len() as u32)
                } else {
                    let bin = count_below::<F32>(thresholds, x) as u32;
                    (bin, bin)
                };
                let s = b.slot;
                bins[s] = left;
                bins[s + 1] = right;
                bins[s + 2] = u32::MAX - left;
                bins[s + 3] = u32::MAX - right;
            }
            if let Some(c) = b.categories {
                let code = c.codes.code::<F32>(&self.books, x);
                let held = self.n_slots + c.held;
                if code == bins[held] {
                    continue;
                }
                match &self.exception_slots {
                    ExceptionSlots::Narrow(slots) => self.fill_category(slots, c, code, bins),
                    ExceptionSlots::Wide(slots) => self.fill_category(slots, c, code, bins),
                }
                bins[held] = code;
            }
        }
        bins[DUMMY_SLOT] = u32::MAX;
    }

    /// Restore and apply with the model's slot width chosen outside both loops.
    #[inline]
    fn fill_category<S: Copy + Into<u32>>(
        &self,
        slots: &[S],
        c: CategoryBins,
        code: u32,
        bins: &mut [u32],
    ) {
        let previous = self.exception_range(c, bins[self.n_slots + c.held]);
        if previous.len() > c.slots() / RESTORE_DENSITY {
            let range = c.slot..c.slot + c.slots();
            bins[range.clone()].copy_from_slice(&self.defaults[range]);
        } else {
            for &s in &slots[previous] {
                let slot = c.slot + s.into() as usize;
                bins[slot] = self.defaults[slot];
            }
        }
        let range = self.exception_range(c, code);
        for (&s, &word) in slots[range.clone()]
            .iter()
            .zip(&self.exception_words[range])
        {
            bins[c.slot + s.into() as usize] = word;
        }
    }
}

/// The number of `thresholds` below `x` (at or below `x` rounded to float32).
#[inline]
fn count_below<const F32: bool>(thresholds: &[f64], x: f64) -> usize {
    let (mut lo, mut len) = (0, thresholds.len());
    let x = if F32 { f64::from(x as f32) } else { x };
    while len > 0 {
        let half = len / 2;
        let t = thresholds[lo + half];
        let below = if F32 { t <= x } else { t < x };
        lo = select_unpredictable(below, lo + half + 1, lo);
        len = select_unpredictable(below, len - half - 1, half);
    }
    lo
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

/// The kernel's view of a model: its nodes, the bins their splits read and the leaf
/// values.
#[derive(Clone, Debug)]
pub(crate) struct Layout {
    /// Every tree's nodes, in input order, then the dummy.
    pub(crate) nodes: Array<LayoutNode>,
    pub(crate) bins: BinMap,
    /// A Wide plan's leaf values, in tree order; empty for a Fixed plan, whose
    /// values are in its leaf nodes.
    pub(crate) leaves: Vec<WideLeaf>,
    /// Share of internal nodes that split on varying features.
    #[cfg_attr(
        not(any(test, feature = "research", feature = "layout-file")),
        expect(dead_code, reason = "for the research module's model statistics")
    )]
    pub(crate) varying_share: f64,
    /// The categorical features' distinct heavy sets, and the chains that cover them.
    #[cfg_attr(
        not(any(test, feature = "research", feature = "layout-file")),
        expect(dead_code, reason = "for the research module's model statistics")
    )]
    pub(crate) chain_sets: u32,
    #[cfg_attr(
        not(any(test, feature = "research", feature = "layout-file")),
        expect(dead_code, reason = "for the research module's model statistics")
    )]
    pub(crate) chains: u32,
}

/// What a tree's passes need: an item per leaf and its arena slots, at most one
/// split per varying node and one fewer than its leaves. A walk that drops sides
/// without rows holds at most an item per row of the group, which chunks count
/// instead when fewer.
///
/// A chunk's nodes and leaf values are not part of its working set: each node is
/// reached by at most one item of a group, since a tree has one path to it, and each
/// leaf value is read once, so they stream through once per group, whereas every
/// pass rewrites and rereads the scratch and rereads the masks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Need {
    pub(crate) leaves: usize,
    pub(crate) slots: usize,
}

impl Layout {
    /// The dummy node's link.
    #[inline]
    pub(crate) const fn dummy(&self) -> u32 {
        node_link(self.nodes.len() - 1)
    }

    /// The link of the node after the node at `link` for a row with `bins`.
    #[cfg(test)]
    pub(crate) fn next(&self, link: u32, bins: &[u32]) -> u32 {
        let node = self.nodes[node_index(link)];
        if node.goes_heavy::<true>(bins) {
            link + LINK_STRIDE
        } else {
            node.child()
        }
    }

    /// A layout without trees or features, for tests that build a model by hand.
    #[cfg(test)]
    pub(crate) fn empty() -> Self {
        Self {
            nodes: array(vec![LayoutNode::dummy(0)]),
            bins: BinMap {
                f32: false,
                n_features: 0,
                n_slots: 1,
                thresholds: Vec::new(),
                books: Vec::new(),
                defaults: vec![u32::MAX],
                offsets: Vec::new(),
                exception_slots: ExceptionSlots::default(),
                exception_words: array(Vec::new()),
                shifts: false,
                n_categorical: 0,
                constant: Vec::new(),
                varying: Vec::new(),
            },
            leaves: Vec::new(),
            varying_share: 0.0,
            chain_sets: 0,
            chains: 0,
        }
    }
}
