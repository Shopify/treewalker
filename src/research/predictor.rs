//! The research predictor: production's kernel with runtime ablations, timed, counted, or
//! keeping each stage of a prediction.

use super::ablation::valid_lanes;
use super::{Ablation, Phases, WorkCounters};
use crate::forest::Forest;
use crate::model::Model;
use std::ops::RangeBounds;

use crate::predict::{Groups, Predictor, Stats};
use crate::predictor::check_range;
use crate::rules::MAX_LANES;

/// The three stages of a prediction, one value per row.
///
/// Production prediction returns `output`. Keeping the stages apart shows where a
/// value was rounded: adding the base score inside the sum would round differently.
/// For example `fsum([1, 2^-53]) + 2^-53` is 1.0, while `fsum([1, 2^-53, 2^-53])` is
/// 1.0000000000000002.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stages {
    /// The sum of the row's leaf values, correctly rounded.
    pub tree_sum: Vec<f64>,
    /// Production's staged finalization, rounded at each step:
    /// `tree_sum / divisor + base_score`. Averaging models divide by the tree count;
    /// others by 1.
    pub raw_margin: Vec<f64>,
    /// The link function applied to `raw_margin`: identity, or a sigmoid with the
    /// model's alpha.
    pub output: Vec<f64>,
}

/// A predictor that runs one variant of the predict path: production with the
/// runtime ablations of an [`Ablation`].
///
/// The ablation is fixed when the predictor is created, and every call runs with it.
/// [`Self::predict_group`] and [`Self::predict_groups`] are the timed build, without
/// counters; [`Self::predict_group_counted`] is the counted build, which also adds
/// its phase times to [`Self::take_phases`]. With the default ablation, the research
/// builds compute what production does, but are separate code.
#[derive(Debug)]
pub struct ResearchPredictor {
    inner: Predictor,
    variant: Ablation,
    phases: Phases,
}

impl Forest {
    /// Create a [`ResearchPredictor`] that runs with `ablation`.
    ///
    /// # Panics
    ///
    /// If `ablation.lanes` is not 1 to 12.
    #[must_use]
    pub fn research_predictor(&self, ablation: Ablation) -> ResearchPredictor {
        assert!(
            ablation.lanes.is_none_or(valid_lanes),
            "lanes must be 1 to {MAX_LANES}, got {:?}",
            ablation.lanes
        );
        ResearchPredictor {
            inner: self.predictor(),
            variant: ablation,
            phases: Phases::default(),
        }
    }
}

impl ResearchPredictor {
    /// The instruction-set level the kernel runs at: on x86-64 builds without AVX2 and
    /// FMA, `base`, `v3` or `v4`, the highest the CPU has unless `TREEWALKER_ISA` asks for
    /// a lower one; in other builds `native`, the build's own and only level.
    #[must_use]
    pub const fn isa(&self) -> &'static str {
        self.inner.level.name()
    }

    /// The runtime ablation every call runs with.
    #[must_use]
    pub const fn ablation(&self) -> Ablation {
        self.variant
    }

    /// Run checked groups with the ablation, counted with `STATS`.
    fn run<const STATS: bool>(
        &mut self,
        data: &[f64],
        out: &mut [f64],
        groups: Groups<'_>,
        stats: Option<&mut Stats>,
        finalize: bool,
    ) {
        let options = self.variant.options();
        self.inner
            .kernel::<STATS, true>(data, out, groups, options, stats, finalize);
    }

    /// Predict one group with the ablation: the research timed build, without
    /// counters. Same contract as [`Predictor::predict_group`].
    ///
    /// # Panics
    ///
    /// As [`Predictor::predict_group`].
    pub fn predict_group(&mut self, rows: &[f64], out: &mut [f64]) {
        self.inner.check(rows, out.len(), Groups::One);
        self.run::<false>(rows, out, Groups::One, None, true);
    }

    /// Predict consecutive groups of varying width with the ablation: the research
    /// timed build. Same contract as [`Predictor::predict_groups`].
    ///
    /// # Panics
    ///
    /// As [`Predictor::predict_groups`].
    pub fn predict_groups(&mut self, data: &[f64], offsets: &[usize], out: &mut [f64]) {
        let groups = Groups::Offsets(offsets);
        self.inner.check(data, out.len(), groups);
        self.run::<false>(data, out, groups, None, true);
    }

    /// Predict one group with the ablation and count its work: the research counted
    /// build. The outputs equal [`Self::predict_group`]'s, and its phase times are
    /// added to [`Self::take_phases`].
    ///
    /// # Panics
    ///
    /// As [`Predictor::predict_group`].
    pub fn predict_group_counted(&mut self, rows: &[f64], out: &mut [f64]) -> WorkCounters {
        self.inner.check(rows, out.len(), Groups::One);
        let mut stats = Stats::default();
        self.run::<true>(rows, out, Groups::One, Some(&mut stats), true);
        self.phases += stats.phases;
        stats.counters
    }

    /// The phase times of the counted calls since the last call, which it resets.
    pub fn take_phases(&mut self) -> Phases {
        std::mem::take(&mut self.phases)
    }

    /// Bind one group's rows for incremental range prediction with the ablation.
    /// Same contract as [`Predictor::group`].
    ///
    /// # Panics
    ///
    /// As [`Predictor::group`].
    #[must_use]
    pub fn group<'p, 'd>(&'p mut self, rows: &'d [f64]) -> ResearchGroup<'p, 'd> {
        let n_rows = self.inner.check_group(rows);
        ResearchGroup {
            predictor: self,
            rows,
            n_rows,
            constants_ready: false,
        }
    }

    /// Predict one group with the ablation, keeping every stage. Each of `stages`'
    /// vectors is resized to the row count; `stages.output` equals what
    /// [`Self::predict_group`] writes.
    ///
    /// # Panics
    ///
    /// As [`Predictor::predict_group`].
    pub fn predict_group_stages(&mut self, rows: &[f64], stages: &mut Stages) {
        let n = rows.len() / self.inner.model.config.n_features();
        self.inner.check(rows, n, Groups::One);
        stages.tree_sum.resize(n, 0.0);
        self.run::<false>(rows, &mut stages.tree_sum, Groups::One, None, false);
        let model: &Model = &self.inner.model;
        stages.raw_margin.clone_from(&stages.tree_sum);
        model.apply_margin(&mut stages.raw_margin);
        stages.output.clone_from(&stages.raw_margin);
        model.apply_link(&mut stages.output);
    }
}

/// One group bound to a [`ResearchPredictor`], for incremental range prediction under
/// its ablation, timed or counted.
pub struct ResearchGroup<'p, 'd> {
    predictor: &'p mut ResearchPredictor,
    rows: &'d [f64],
    n_rows: usize,
    constants_ready: bool,
}

impl std::fmt::Debug for ResearchGroup<'_, '_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResearchGroup")
            .field("len", &self.n_rows)
            .field("constants_ready", &self.constants_ready)
            .finish_non_exhaustive()
    }
}

impl ResearchGroup<'_, '_> {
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

    fn run_range<const STATS: bool>(
        &mut self,
        range: impl RangeBounds<usize>,
        out: &mut [f64],
        stats: Option<&mut Stats>,
    ) {
        let (start, end) = check_range(range, self.n_rows, out.len());
        if start == end {
            return;
        }
        let nf = self.predictor.inner.model.config.n_features();
        let first_row =
            (!std::mem::replace(&mut self.constants_ready, true)).then(|| &self.rows[..nf]);
        let sub_rows = &self.rows[start * nf..end * nf];
        let options = self.predictor.variant.options();
        self.predictor
            .inner
            .kernel_range::<STATS, true>(first_row, sub_rows, out, options, stats);
    }

    /// Predict rows `range` of the bound group with the ablation, without counters.
    /// Same contract as [`crate::Group::predict_range`].
    pub fn predict_range(&mut self, range: impl RangeBounds<usize>, out: &mut [f64]) {
        self.run_range::<false>(range, out, None);
    }

    /// Predict rows `range` of the bound group with the ablation and count its work,
    /// adding phase times to [`ResearchPredictor::take_phases`].
    ///
    /// Constant bins and shared prefix starts are counted on the first non-empty range
    /// (`groups == 1`, `bins_computed == 1`) and reused (`0`) on subsequent ranges.
    pub fn predict_range_counted(
        &mut self,
        range: impl RangeBounds<usize>,
        out: &mut [f64],
    ) -> WorkCounters {
        let mut stats = Stats::default();
        self.run_range::<true>(range, out, Some(&mut stats));
        self.predictor.phases += stats.phases;
        stats.counters
    }
}
