//! Exact partial evaluation of shallow trees.
//!
//! A path of length at most two is a rectangle in at most two split axes.
//! Accumulate each leaf at its rectangle's corners, then prefix-sum once at
//! load. This yields a constant, unary tables and interaction tables. In a
//! group, evaluate constant/constant terms once and select one row of each
//! constant/varying table. No assumption on ranges, ordering or group width.
//!
//! All differences and partial sums are in Z/(2^128). Only the final sum is
//! interpreted as signed: the existing fixed-point plan guarantees it fits.

use crate::exact::{self, Plan};
use crate::load::parse::decoded::{Decoded, TreeNodes};
use crate::model::{ThresholdType, VaryingPredicate as Predicate, category, category_list};
use std::collections::BTreeMap;

// These are limits on the alternative representation, never on the model.
const AXES: usize = 256;
const BLOCK: usize = 16;
const WORK: usize = 64 << 20;

struct Axis {
    feature: usize,
    categorical: bool,
    cuts: Vec<f64>,
    direct: Vec<u16>,
}
impl Axis {
    const fn len(&self) -> usize {
        self.cuts.len() + 2
    }
    /// The last two categorical cells are other and missing. Numeric ranks
    /// count crossed cuts: strictly smaller for <=, smaller or equal for <.
    #[inline]
    fn rank<const F32: bool>(&self, value: f64) -> usize {
        let n = self.cuts.len();
        if value.is_nan() {
            return n + 1;
        }
        if self.categorical {
            let Some(c) = category(value, F32) else {
                return n;
            };
            if let Some(&id) = self.direct.get(c as usize) {
                return usize::from(id);
            }

            let x = f64::from(c);
            return self.cuts.binary_search_by(|v| v.total_cmp(&x)).unwrap_or(n);
        }
        if F32 {
            let x = f64::from(value as f32);
            self.cuts.partition_point(|&v| v <= x)
        } else {
            self.cuts.partition_point(|&v| v < value)
        }
    }
    fn representative(&self, r: usize, f32: bool) -> f64 {
        if r == self.cuts.len() + 1 {
            f64::NAN
        } else if self.categorical {
            *self.cuts.get(r).unwrap_or(&-1.)
        } else if f32 {
            if r == 0 {
                f64::NEG_INFINITY
            } else {
                self.cuts[r - 1]
            }
        } else {
            *self.cuts.get(r).unwrap_or(&f64::INFINITY)
        }
    }
}
#[derive(Clone, Copy)]
struct Pair {
    a: usize,
    b: usize,
    base: usize,
    stride: usize,
}
struct Strip {
    b: usize,
    width: usize,
    rows: Vec<Pair>,
}

// Narrowing is legal when the sum of per-tree absolute maxima fits. The
// same proof permits wrapping intermediates in the smaller ring.
enum Weights {
    Small(Vec<i32>),
    Medium(Vec<i64>),
    Full(Vec<i128>),
}
trait Limb: Copy + Into<i128> {
    fn wrap(value: i128) -> Self;
    fn add(self, rhs: Self) -> Self;
}
macro_rules! limb {
    ($ty:ty) => {
        impl Limb for $ty {
            #[inline]
            fn wrap(value: i128) -> Self {
                value as Self
            }
            #[inline]
            fn add(self, rhs: Self) -> Self {
                self.wrapping_add(rhs)
            }
        }
    };
}
limb!(i32);
limb!(i64);
limb!(i128);

pub(crate) struct Cells {
    exponent: i32,
    constant: i128,
    axes: Vec<Axis>,
    fixed: usize,
    weights: Weights,
    offsets: Vec<u32>,
    shared: Vec<Pair>,
    mixed: Vec<Strip>,
    varying: Vec<Pair>,
}

struct Test {
    axis: usize,
    left: Vec<bool>,
}
struct Leaf {
    first: usize,
    second: usize,
    left: bool,
    right: bool,
    value: i128,
}
struct Build {
    terms: BTreeMap<(usize, usize), Vec<Leaf>>,
    tests: Vec<Test>,
    exponent: i32,
    constant: i128,
}

impl Build {
    // Heavy-first preorder. A split in the third position on a path declines
    // the whole optimization, including unbalanced deeper trees of <=7 nodes.
    fn visit(
        &mut self,
        nodes: TreeNodes<'_>,
        at: &mut usize,
        path: &mut [(usize, bool); 2],
        depth: usize,
    ) -> Option<()> {
        let node = nodes.get(*at)?;
        *at += 1;
        if !node.is_leaf() {
            if depth == 2 {
                return None;
            }
            for side in [node.heavy_left(), !node.heavy_left()] {
                path[depth] = (node.id() as usize, side);
                self.visit(nodes, at, path, depth + 1)?;
            }
            return Some(());
        }
        let value = exact::to_fixed(node.value(), self.exponent);
        if value == 0 {
            return Some(());
        }
        if depth == 0 {
            self.constant = self.constant.wrapping_add(value);
            return Some(());
        }
        let (mut first_id, mut first_left) = path[0];
        let (mut second_id, mut second_left) = path[depth - 1];
        if self.tests[first_id].axis > self.tests[second_id].axis {
            std::mem::swap(&mut first_id, &mut second_id);
            std::mem::swap(&mut first_left, &mut second_left);
        }
        let (first_test, second_test) = (&self.tests[first_id], &self.tests[second_id]);
        let unary = first_test.axis == second_test.axis;
        // Dummy axis zero has rank zero. On the same axis intersect the tests.
        let key = (if unary { 0 } else { first_test.axis }, second_test.axis);
        self.terms.entry(key).or_default().push(Leaf {
            first: first_id,
            second: second_id,
            left: first_left,
            right: second_left,
            value,
        });
        Some(())
    }
}

// Local coordinates for one end of one interaction. Refine classes by
// the outcomes of exactly the predicates this table can observe. A small
// varying coordinate can instead keep global ranks, removing a dependent load.
struct Classes {
    ids: Vec<u32>,
    representatives: Vec<usize>,
}
impl Classes {
    fn direct(count: usize) -> Self {
        Self {
            ids: (0..count as u32).collect(),
            representatives: (0..count).collect(),
        }
    }
    fn refine(
        count: usize,
        tests: &[Test],
        mut keys: Vec<usize>,
        work: &mut usize,
    ) -> Option<Self> {
        keys.sort_unstable();
        keys.dedup();
        *work = work.checked_sub(count.checked_mul(keys.len())?)?;
        let mut ids = vec![0u32; count];
        let mut bins = vec![u32::MAX; 2 * count];
        let mut classes = 1;
        for key in keys {
            bins[..classes * 2].fill(u32::MAX);
            classes = 0;
            for (id, &left) in ids.iter_mut().zip(&tests[key].left) {
                let slot = &mut bins[2 * (*id as usize) + usize::from(left)];
                if *slot == u32::MAX {
                    *slot = classes as u32;
                    classes += 1;
                }
                *id = *slot;
            }
            if classes == count {
                break;
            }
        }
        let mut representatives = vec![0; classes];
        for (rank, &id) in ids.iter().enumerate() {
            representatives[id as usize] = rank;
        }
        Some(Self {
            ids,
            representatives,
        })
    }
}

fn materialize(
    leaves: &[Leaf],
    tests: &[Test],
    horizontal: &[usize],
    vertical: &[usize],
    table: &mut [i128],
    work: &mut usize,
) -> Option<()> {
    let width = vertical.len();
    for leaf in leaves {
        let first = &tests[leaf.first];
        let second = &tests[leaf.second];
        let unary = first.axis == second.axis;
        *work = work.checked_sub(horizontal.len())?;
        let mut prev_x = false;
        for (row, &rx) in horizontal.iter().enumerate() {
            let active_x = unary || first.left[rx] == leaf.left;
            if active_x == prev_x {
                continue;
            }
            prev_x = active_x;
            *work = work.checked_sub(width)?;
            let mut prev_y = false;
            for (column, &ry) in vertical.iter().enumerate() {
                let active_y =
                    second.left[ry] == leaf.right && (!unary || first.left[ry] == leaf.left);
                if active_y == prev_y {
                    continue;
                }
                prev_y = active_y;
                let dst = &mut table[row * width + column];
                *dst = if active_x == active_y {
                    dst.wrapping_add(leaf.value)
                } else {
                    dst.wrapping_sub(leaf.value)
                };
            }
        }
    }
    for row in table.chunks_exact_mut(width) {
        for j in 1..width {
            row[j] = row[j].wrapping_add(row[j - 1]);
        }
    }
    for j in width..table.len() {
        table[j] = table[j].wrapping_add(table[j - width]);
    }
    Some(())
}

impl Cells {
    pub(crate) fn compile(
        d: &Decoded,
        categories: &[u32],
        kind: ThresholdType,
        plan: Plan,
        budget: u64,
    ) -> Option<Box<Self>> {
        let Plan::Fixed(exponent) = plan else {
            return None;
        };
        if d.trees.len() < 16 || d.trees.len() > 100_000 || d.trees.iter().any(|t| t.count > 7) {
            return None;
        }
        let f32 = matches!(kind, ThresholdType::F32);
        let mut work = WORK;
        let mut keys = BTreeMap::<(bool, u32), Axis>::new();
        for p in &d.splits.all {
            let key = (p.is_varying(), p.feature);
            let axis = keys.entry(key).or_insert_with(|| Axis {
                feature: p.feature as usize,
                categorical: p.is_categorical(),
                cuts: Vec::new(),
                direct: Vec::new(),
            });
            if axis.categorical != p.is_categorical() {
                return None;
            }
            let cuts = &mut axis.cuts;
            let before = cuts.len();
            match Predicate::new(p.feature, p.flags, p.value) {
                Predicate::Num { .. } => {
                    let v = if f32 {
                        f64::from(p.value as f32)
                    } else {
                        p.value
                    };
                    if !v.is_finite() {
                        return None;
                    }
                    cuts.push(v);
                }
                Predicate::CatInline { word, .. } => {
                    for k in 0..32 {
                        if word & (1 << k) != 0 {
                            cuts.push(f64::from(k));
                        }
                    }
                }
                Predicate::CatPool { offset, .. } => {
                    let list = category_list(categories, offset);
                    if list.len() > 4094 {
                        return None;
                    }
                    cuts.extend(list.iter().copied().map(f64::from));
                }
            }
            work = work.checked_sub(cuts.len() - before)?;
            if keys.len() >= AXES {
                return None;
            }
        }
        let mut axes = vec![Axis {
            feature: 0,
            categorical: false,
            cuts: Vec::new(),
            direct: Vec::new(),
        }];
        let mut ids = BTreeMap::new();
        let mut fixed = 1;
        for (key, mut axis) in keys {
            axis.cuts.sort_unstable_by(f64::total_cmp);
            axis.cuts.dedup();
            if axis.len() > 4096 {
                return None;
            }
            if axis.categorical {
                let n = axis.cuts.len();
                let size = (n * 8 + 64).min(4096);
                axis.direct = vec![n as u16; size];
                for (i, &cut) in axis.cuts.iter().enumerate() {
                    if let Some(slot) = axis.direct.get_mut(cut as usize) {
                        *slot = i as u16;
                    }
                }
            }
            ids.insert(key, axes.len());
            fixed += usize::from(!key.0);
            axes.push(axis);
        }
        let mut tests = Vec::with_capacity(d.splits.all.len());
        for p in &d.splits.all {
            let axis = ids[&(p.is_varying(), p.feature)];
            let a = &axes[axis];
            work = work.checked_sub(a.len())?;
            let pred = Predicate::new(p.feature, p.flags, p.value);
            let left = (0..a.len())
                .map(|r| {
                    let x = a.representative(r, f32);
                    if f32 {
                        pred.goes_left::<true>(x, categories)
                    } else {
                        pred.goes_left::<false>(x, categories)
                    }
                })
                .collect();
            tests.push(Test { axis, left });
        }
        let limit = (budget.min(16 << 20) / 16) as usize;
        let mut build = Build {
            terms: BTreeMap::new(),
            tests,
            exponent,
            constant: 0,
        };
        let mut bound = 0u128;
        for t in 0..d.trees.len() {
            let nodes = d.nodes(t);
            let mut at = 0;
            let peak = nodes
                .iter()
                .filter(|v| v.is_leaf())
                .map(|v| exact::to_fixed(v.value(), exponent).unsigned_abs())
                .max()?;
            bound = bound.checked_add(peak)?;
            build.visit(nodes, &mut at, &mut [(0, false); 2], 0)?;
            if at != nodes.len() {
                return None;
            }
        }
        let Build {
            terms,
            tests,
            constant,
            ..
        } = build;
        let mut weights = Vec::<i128>::new();
        let mut offsets = Vec::<u32>::new();
        let mut shared = Vec::new();
        let mut varying = Vec::new();
        let mut mixed = BTreeMap::<usize, Strip>::new();
        for ((a, b), leaves) in terms {
            let horizontal = if a == 0 {
                Classes::direct(1)
            } else {
                Classes::refine(
                    axes[a].len(),
                    &tests,
                    leaves.iter().map(|l| l.first).collect(),
                    &mut work,
                )?
            };
            let direct = b >= fixed && (a == 0 || axes[b].len() <= 128);
            let vertical = if direct || a == 0 {
                Classes::direct(axes[b].len())
            } else {
                Classes::refine(
                    axes[b].len(),
                    &tests,
                    leaves.iter().map(|l| l.second).collect(),
                    &mut work,
                )?
            };
            let width = vertical.representatives.len();
            let start = weights.len();
            let end = start.checked_add(horizontal.representatives.len().checked_mul(width)?)?;
            if end > limit || offsets.len() + horizontal.ids.len() + vertical.ids.len() > limit * 4
            {
                return None;
            }
            weights.resize(end, 0i128);
            materialize(
                &leaves,
                &tests,
                &horizontal.representatives,
                &vertical.representatives,
                &mut weights[start..],
                &mut work,
            )?;
            let base = offsets.len();
            offsets.extend(
                horizontal
                    .ids
                    .iter()
                    .map(|&x| start as u32 + x * width as u32),
            );
            let stride = offsets.len();
            if b < fixed || a >= fixed || !direct {
                offsets.extend(vertical.ids);
            }
            let p = Pair { a, b, base, stride };
            if b < fixed {
                shared.push(p);
            } else if a < fixed && direct {
                mixed
                    .entry(b)
                    .or_insert_with(|| Strip {
                        b,
                        width,
                        rows: Vec::new(),
                    })
                    .rows
                    .push(p);
            } else {
                varying.push(p);
            }
        }
        weights.shrink_to_fit();
        offsets.shrink_to_fit();
        let weights = if i32::try_from(bound).is_ok() {
            Weights::Small(weights.into_iter().map(|v| v as i32).collect())
        } else if i64::try_from(bound).is_ok() {
            Weights::Medium(weights.into_iter().map(|v| v as i64).collect())
        } else {
            Weights::Full(weights)
        };
        Some(Box::new(Self {
            exponent,
            constant,
            axes,
            fixed,
            weights,
            offsets,
            shared,
            mixed: mixed.into_values().collect(),
            varying,
        }))
    }

    pub(crate) fn score<const F32: bool>(&self, rows: &[f64], nf: usize, out: &mut [f64]) {
        match &self.weights {
            Weights::Small(v) => self.evaluate::<F32, _>(rows, nf, out, v),
            Weights::Medium(v) => self.evaluate::<F32, _>(rows, nf, out, v),
            Weights::Full(v) => self.evaluate::<F32, _>(rows, nf, out, v),
        }
    }

    fn evaluate<const F32: bool, T: Limb>(
        &self,
        rows: &[f64],
        nf: usize,
        out: &mut [f64],
        weights: &[T],
    ) {
        let mut ranks = [0; AXES];
        for (i, a) in self.axes[1..self.fixed].iter().enumerate() {
            ranks[i + 1] = a.rank::<F32>(rows[a.feature]);
        }
        let mut common = T::wrap(self.constant);
        for p in &self.shared {
            common = common.add(
                weights[(self.offsets[p.base + ranks[p.a]] + self.offsets[p.stride + ranks[p.b]])
                    as usize],
            );
        }
        let mut codes = [[0u16; BLOCK]; AXES];
        for (values, result) in rows
            .chunks(nf.saturating_mul(BLOCK))
            .zip(out.chunks_mut(BLOCK))
        {
            let n = result.len();
            let mut sum = [common; BLOCK];
            for (a, row) in self.axes[self.fixed..].iter().zip(&mut codes[self.fixed..]) {
                for j in 0..n {
                    row[j] = a.rank::<F32>(values[j * nf + a.feature]) as u16;
                }
            }
            for strip in &self.mixed {
                let code = &codes[strip.b];
                if strip.width <= 32 && strip.width <= n * 2 && strip.rows.len() > 1 {
                    let mut scratch = [T::wrap(0); 32];
                    for p in &strip.rows {
                        let offset = self.offsets[p.base + ranks[p.a]] as usize;
                        let row = &weights[offset..offset + strip.width];
                        for (to, &value) in scratch.iter_mut().zip(row) {
                            *to = to.add(value);
                        }
                    }
                    for j in 0..n {
                        sum[j] = sum[j].add(scratch[usize::from(code[j])]);
                    }
                    continue;
                }
                for p in &strip.rows {
                    let offset = self.offsets[p.base + ranks[p.a]] as usize;
                    for j in 0..n {
                        sum[j] = sum[j].add(weights[offset + usize::from(code[j])]);
                    }
                }
            }
            for p in &self.varying {
                let (x, y) = (&codes[p.a], &codes[p.b]);
                for j in 0..n {
                    sum[j] = sum[j].add(
                        weights[(self.offsets[p.base
                            + if p.a < self.fixed {
                                ranks[p.a]
                            } else {
                                usize::from(x[j])
                            }]
                            + self.offsets[p.stride + usize::from(y[j])])
                            as usize],
                    );
                }
            }
            for (v, s) in result.iter_mut().zip(sum) {
                *v = exact::to_f64(s.into(), self.exponent);
            }
        }
    }
}
