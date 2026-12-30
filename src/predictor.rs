//! The public [`Predictor`]: its calls, their input checks, and how a call's rows divide
//! into groups.

#![expect(
    clippy::inline_always,
    reason = "keeps the production call path independent of the research builds"
)]

use std::ops::{Bound, RangeBounds};
use std::sync::Arc;

use crate::forest::Forest;
use crate::model::Model;
use crate::predict::{Level, Options, Workspace, level};

/// How the rows of one call divide into groups.
#[derive(Clone, Copy)]
pub(crate) enum Groups<'a> {
    /// All rows form one group.
    One,
    /// Consecutive groups of this many rows; the last may be shorter.
    Fixed(usize),
    /// Group `g` is rows `offsets[g]..offsets[g + 1]`.
    Offsets(&'a [usize]),
}

impl Groups<'_> {
    pub(crate) const fn count(self, n_rows: usize) -> usize {
        match self {
            Self::One => (n_rows > 0) as usize,
            Self::Fixed(width) => n_rows.div_ceil(width),
            Self::Offsets(offsets) => offsets.len() - 1,
        }
    }

    /// Rows of group `g < count`. Never overflows: every bound is at most `n_rows`.
    #[inline]
    pub(crate) fn bounds(self, g: usize, n_rows: usize) -> (usize, usize) {
        match self {
            Self::One => (0, n_rows),
            Self::Fixed(width) => {
                let start = g * width;
                (start, start + width.min(n_rows - start))
            }
            Self::Offsets(offsets) => (offsets[g], offsets[g + 1]),
        }
    }
}

/// Predicts groups of rows with a [`Forest`]'s model and its own scratch space.
///
/// Create one with [`Forest::predictor`] and reuse it, one per worker thread: creating
/// a predictor allocates the scratch space for the widest group, which grows with
/// `max_group_width`, and calls never allocate. A predictor is `Send`, so it can move to the thread that uses it, and it
/// keeps its model alive.
///
/// Every call takes row-major `f64` input, `n_features` values per row in the trained
/// column order, and writes one output per row. Within a group, constant features
/// must be equal in every row; debug builds check this contract on the features that
/// constant splits read, and release builds do not check it. Outputs do not depend
/// on whether monotonic features follow their declared direction. Empty input is a
/// no-op.
///
/// # Panics
///
/// Each call panics, before writing any output, if the input length is not a multiple
/// of `n_features`, if `out` does not hold one value per row, or if the grouping is
/// invalid as documented on the call. Groups may have any width up to the configured
/// `max_group_width`.
///
/// On x86-64, unless the build enables AVX2 and FMA, a predictor runs the kernel compiled
/// for the highest of x86-64-v3 and x86-64-v4 (with VPOPCNTDQ, BITALG and BF16: Sapphire
/// Rapids and Zen 4 on) that the CPU has, chosen when it is created; the environment
/// variable `TREEWALKER_ISA` set to `base`, `v3` or `v4` asks for a lower one. Other
/// builds run the kernel compiled for their own features and do not read it. Outputs are
/// the same at every level.
pub struct Predictor {
    pub(crate) model: Arc<Model>,
    pub(crate) workspace: Workspace,
    /// The instruction-set level the kernel runs at, chosen when the predictor is made.
    pub(crate) level: Level,
}

impl std::fmt::Debug for Predictor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Predictor")
            .field("max_group_width", &self.model.config.max_group_width())
            .finish_non_exhaustive()
    }
}

impl Forest {
    /// Create a [`Predictor`] with scratch space for this model's widest group.
    ///
    /// Predictors are meant to be reused: create one per worker, not one per call.
    /// The scratch grows linearly with `max_group_width` and the number of varying
    /// predicates P: about `max_group_width × (52 + (2P + 1) / 8)` bytes beyond a
    /// chunk of trees (`16 × limbs` instead of 32 of the 52 for models past the
    /// 126-bit rule), so 1.2 MiB for groups of 4,096 rows and 1,000 varying
    /// predicates.
    ///
    /// # Panics
    ///
    /// If the scratch for `max_group_width` exceeds what memory can address, or the
    /// allocator cannot provide it; the message names `max_group_width` and the bytes.
    /// Also if `max_group_width` passes 2^38 − 128 rows, whose 2^32 mask words a 32-bit
    /// index no longer counts, or if a chunk of trees needs more arena for its splits'
    /// masks than 32-bit offsets reach, 2^32 units of 16 bytes: only a
    /// `max_group_width` past 2,048 can, with a tree of over half a million leaves at
    /// 2^20 rows.
    #[must_use]
    pub fn predictor(&self) -> Predictor {
        Predictor {
            workspace: Workspace::new(&self.model),
            model: Arc::clone(&self.model),
            level: level(),
        }
    }
}

/// One group bound to a [`Predictor`], for predicting row ranges incrementally while
/// computing constant feature bins and shared prefix starts at most once.
///
/// Create one with [`Predictor::group`] and call [`Self::predict_range`] on the row
/// ranges needed, such as `0..1` first and `1..len` only when row `0`'s output leaves a
/// stopping condition unmet. Every range writes the exact values
/// [`Predictor::predict_group`] would write for those rows.
pub struct Group<'p, 'd> {
    pub(crate) predictor: &'p mut Predictor,
    pub(crate) rows: &'d [f64],
    pub(crate) n_rows: usize,
    pub(crate) constants_ready: bool,
}

impl std::fmt::Debug for Group<'_, '_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Group")
            .field("len", &self.n_rows)
            .field("constants_ready", &self.constants_ready)
            .finish_non_exhaustive()
    }
}

impl Group<'_, '_> {
    /// Rows in the bound group.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n_rows
    }

    /// Whether the bound group has 0 rows.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n_rows == 0
    }

    /// Predict rows `range` of the bound group into `out`.
    ///
    /// Constant feature bins and shared prefix starts are computed on the first
    /// non-empty range and reused across later calls on this [`Group`]. Single-row
    /// ranges walk varying splits as constants; wider ranges run at the narrowest mask
    /// width that holds `range`'s rows. Empty ranges are a no-op.
    ///
    /// # Panics
    ///
    /// Panics, before writing any output, if `range`'s start exceeds its end, if its
    /// end exceeds [`Self::len`], or if `out.len()` differs from the range's row count.
    #[inline]
    pub fn predict_range(&mut self, range: impl RangeBounds<usize>, out: &mut [f64]) {
        let (start, end) = check_range(range, self.n_rows, out.len());
        if start == end {
            return;
        }
        let nf = self.predictor.model.config.n_features();
        let first_row =
            (!std::mem::replace(&mut self.constants_ready, true)).then(|| &self.rows[..nf]);
        let sub_rows = &self.rows[start * nf..end * nf];
        self.predictor.kernel_range::<false, false>(
            first_row,
            sub_rows,
            out,
            Options::default(),
            None,
        );
    }
}

/// Resolve `range` against `n_rows` and check that `out_len` matches its length.
#[inline(always)]
pub(crate) fn check_range(
    range: impl RangeBounds<usize>,
    n_rows: usize,
    out_len: usize,
) -> (usize, usize) {
    let start = match range.start_bound() {
        Bound::Included(&s) => s,
        Bound::Excluded(&s) => s
            .checked_add(1)
            .unwrap_or_else(|| panic!("range start past {s} overflows usize")),
        Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        Bound::Included(&e) => e
            .checked_add(1)
            .unwrap_or_else(|| panic!("range end past {e} exceeds group length {n_rows}")),
        Bound::Excluded(&e) => e,
        Bound::Unbounded => n_rows,
    };
    assert!(start <= end, "range start {start} exceeds end {end}");
    assert!(
        end <= n_rows,
        "range end {end} exceeds group length {n_rows}"
    );
    let len = end - start;
    assert!(
        out_len == len,
        "output length {out_len} differs from range length {len}"
    );
    (start, end)
}

impl Predictor {
    /// Bind one group's rows for incremental range prediction with [`Group::predict_range`].
    ///
    /// Checks the group's shape up front without binning or walking until the first
    /// non-empty [`Group::predict_range`] call.
    ///
    /// # Panics
    ///
    /// If `rows.len()` is not a multiple of `n_features`, or if the group has more than
    /// `max_group_width` rows. In debug builds, also panics if a constant feature a
    /// split reads differs across the group's rows.
    #[inline]
    #[must_use]
    pub fn group<'p, 'd>(&'p mut self, rows: &'d [f64]) -> Group<'p, 'd> {
        let n_rows = self.check_group(rows);
        Group {
            predictor: self,
            rows,
            n_rows,
            constants_ready: false,
        }
    }

    /// Predict one group: every row of `rows` belongs to the same entity.
    ///
    /// # Panics
    ///
    /// If `rows.len()` is not a multiple of `n_features`, if `out.len()` is not the row
    /// count, or if the group has more than `max_group_width` rows.
    #[inline]
    pub fn predict_group(&mut self, rows: &[f64], out: &mut [f64]) {
        // A ramp plan proves the exact shape and absence of feature bounds.
        // Debug builds still enforce the full constant-column contract.
        #[cfg(any(debug_assertions, not(target_arch = "x86_64")))]
        self.check(rows, out.len(), Groups::One);
        #[cfg(target_arch = "x86_64")]
        if out.len() == 16
            && rows.len() == 320
            && let Some(plan) = self.workspace.ramp.as_mut()
        {
            if plan.score(&self.model, rows, out) {
                return;
            }
        } else {
            #[cfg(not(debug_assertions))]
            self.check(rows, out.len(), Groups::One);
        }
        self.production(rows, out, Groups::One);
    }

    /// Predict consecutive groups of varying width: group `g` is rows
    /// `offsets[g]..offsets[g + 1]` of `data`.
    ///
    /// `offsets` starts at 0, ends at the row count and strictly increases, so it holds
    /// one more entry than there are groups: `[0]` for no rows.
    ///
    /// # Panics
    ///
    /// If `data.len()` is not a multiple of `n_features`, if `out.len()` is not the row
    /// count, if `offsets` is empty, does not start at 0, does not end at the row count
    /// or does not strictly increase, or if a group has more than `max_group_width`
    /// rows.
    #[inline]
    pub fn predict_groups(&mut self, data: &[f64], offsets: &[usize], out: &mut [f64]) {
        let groups = Groups::Offsets(offsets);
        self.check(data, out.len(), groups);
        self.production(data, out, groups);
    }

    /// Predict consecutive groups of `width` rows. The last group is shorter when the
    /// row count is not a multiple of `width`.
    ///
    /// # Panics
    ///
    /// If `data.len()` is not a multiple of `n_features`, if `out.len()` is not the row
    /// count, or if `width` is 0 or more than `max_group_width`.
    #[inline]
    pub fn predict_fixed(&mut self, data: &[f64], width: usize, out: &mut [f64]) {
        let groups = Groups::Fixed(width);
        self.check(data, out.len(), groups);
        self.production(data, out, groups);
    }

    /// Run a call's checked groups through the production kernel.
    #[inline(always)]
    fn production(&mut self, data: &[f64], out: &mut [f64], groups: Groups<'_>) {
        self.kernel::<false, false>(data, out, groups, Options::default(), None, true);
    }

    /// Panic unless `rows` is a valid single group, returning its row count.
    #[inline(always)]
    pub(crate) fn check_group(&self, rows: &[f64]) -> usize {
        let config = &self.model.config;
        let (nf, max_width) = (config.n_features(), config.max_group_width());
        assert!(
            rows.len().is_multiple_of(nf),
            "input length {} is not a multiple of n_features {nf}",
            rows.len()
        );
        let n_rows = rows.len() / nf;
        assert!(
            n_rows <= max_width,
            "group of {n_rows} rows exceeds max_group_width {max_width}"
        );
        #[cfg(debug_assertions)]
        self.check_constant(rows, nf, Groups::One);
        if !self.model.feature_bounds.is_empty() {
            self.check_bounds(rows, nf);
        }
        n_rows
    }

    /// Panic unless the call's input and output lengths match the model and the
    /// grouping is valid.
    #[inline(always)]
    pub(crate) fn check(&self, data: &[f64], out_len: usize, groups: Groups<'_>) {
        let config = &self.model.config;
        let (nf, max_width) = (config.n_features(), config.max_group_width());
        assert!(
            data.len().is_multiple_of(nf),
            "input length {} is not a multiple of n_features {nf}",
            data.len()
        );
        let n_rows = data.len() / nf;
        assert!(
            out_len == n_rows,
            "output length {out_len} differs from the row count {n_rows}"
        );
        match groups {
            Groups::One => assert!(
                n_rows <= max_width,
                "group of {n_rows} rows exceeds max_group_width {max_width}"
            ),
            Groups::Fixed(width) => {
                assert!(width > 0, "group width must be positive");
                assert!(
                    width <= max_width,
                    "group width {width} exceeds max_group_width {max_width}"
                );
            }
            Groups::Offsets(offsets) => {
                assert!(offsets.first() == Some(&0), "offsets must start at 0");
                assert!(
                    offsets.last() == Some(&n_rows),
                    "offsets must end at the row count {n_rows}"
                );
                for pair in offsets.windows(2) {
                    assert!(pair[0] < pair[1], "offsets must strictly increase");
                    assert!(
                        pair[1] - pair[0] <= max_width,
                        "group of {} rows exceeds max_group_width {max_width}",
                        pair[1] - pair[0]
                    );
                }
            }
        }
        #[cfg(debug_assertions)]
        self.check_constant(data, nf, groups);
        if !self.model.feature_bounds.is_empty() {
            self.check_bounds(data, nf);
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn check_bounds(&self, data: &[f64], nf: usize) {
        for (r, row) in data.chunks_exact(nf).enumerate() {
            for b in &self.model.feature_bounds {
                let v = row[b.feature()];
                assert!(
                    b.accepts(v),
                    "feature {} value {v} in row {r} violates declared bound [{}, {}] (allow_nan = {})",
                    b.feature(),
                    b.min(),
                    b.max(),
                    b.allow_nan()
                );
            }
        }
    }

    /// Panic unless every constant feature a split reads is equal in every row of each
    /// group, a missing value (NaN) to a missing one: the bins of those features come
    /// from the group's first row.
    #[cfg(debug_assertions)]
    #[expect(clippy::float_cmp, reason = "the contract is equality")]
    fn check_constant(&self, data: &[f64], nf: usize, groups: Groups<'_>) {
        let n_rows = data.len() / nf;
        for g in 0..groups.count(n_rows) {
            let (start, end) = groups.bounds(g, n_rows);
            let rows = &data[start * nf..end * nf];
            for f in self.model.layout.bins.constant_features() {
                let first = rows[f];
                for (r, row) in rows.chunks_exact(nf).enumerate().skip(1) {
                    let v = row[f];
                    assert!(
                        v == first || (v.is_nan() && first.is_nan()),
                        "constant feature {f} differs within a group: {first} in its first \
                         row, {v} in row {}",
                        start + r
                    );
                }
            }
        }
    }
}
