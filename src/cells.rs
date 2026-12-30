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
#[cfg(target_arch = "x86_64")]
mod keys;
#[cfg(target_arch = "x86_64")]
pub(crate) mod panel;
#[cfg(target_arch = "x86_64")]
pub(crate) mod ramp;

const AXES: usize = 256;
const BLOCK: usize = 16;
const WORK: usize = 64 << 20;

struct Axis {
    feature: usize,
    categorical: bool,
    cuts: Vec<f64>,
    direct: Vec<u16>,
    buckets: Option<Buckets>,
}
// A positive affine predictor localizes binary search. The same monotone
// mapping and saturating conversion are used for cuts and inputs, so even
// a badly skewed axis or a value exactly on a bucket edge remains exact.
struct Buckets {
    gain: f64,
    shift: f64,
    start: Vec<u16>,
}
impl Buckets {
    fn build(cuts: &[f64]) -> Option<Self> {
        if cuts.len() < 128 {
            return None;
        }
        let n = cuts.len() / 2;
        let gain = n as f64 / (cuts[cuts.len() - 1] - cuts[0]);
        let shift = -cuts[0] * gain;
        if !(gain.is_finite() && gain > 0. && shift.is_finite()) {
            return None;
        }
        let mut result = Self {
            gain,
            shift,
            start: vec![0; n + 2],
        };
        for &cut in cuts {
            let bucket = result.index(cut);
            result.start[bucket + 1] += 1;
        }
        for i in 1..result.start.len() {
            result.start[i] += result.start[i - 1];
        }
        Some(result)
    }
    #[inline]
    fn index(&self, x: f64) -> usize {
        (x.mul_add(self.gain, self.shift) as usize).min(self.start.len() - 2)
    }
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
        let x = if F32 { f64::from(value as f32) } else { value };
        let (start, end) = self.buckets.as_ref().map_or((0, n), |bins| {
            let index = bins.index(x);
            (
                usize::from(bins.start[index]),
                usize::from(bins.start[index + 1]),
            )
        });
        start + self.cuts[start..end].partition_point(|&v| if F32 { v <= x } else { v < x })
    }

    #[inline]
    fn rank_block<const F32: bool>(
        &self,
        values: &[f64],
        nf: usize,
        row: &mut [u16; BLOCK],
        count: usize,
    ) {
        if count == BLOCK && !self.categorical && self.cuts.len() <= 40 {
            let mut sample = [0.; BLOCK];
            for i in 0..BLOCK {
                let v = values[i * nf + self.feature];
                sample[i] = if F32 { f64::from(v as f32) } else { v };
            }
            let mut bins = [0u16; BLOCK];
            for &cut in &self.cuts {
                for i in 0..BLOCK {
                    bins[i] += u16::from(if F32 {
                        sample[i] >= cut
                    } else {
                        sample[i] > cut
                    });
                }
            }
            for i in 0..BLOCK {
                row[i] = if sample[i].is_nan() {
                    self.cuts.len() as u16 + 1
                } else {
                    bins[i]
                };
            }
        } else {
            for j in 0..count {
                row[j] = self.rank::<F32>(values[j * nf + self.feature]) as u16;
            }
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
    #[cfg(target_arch = "x86_64")]
    fn vector<const KEYED: bool>(
        _: &Cells,
        _: &[Self],
        _: &[usize],
        _: &[u16],
        _: &[[u16; BLOCK]],
        _: &mut [Self; BLOCK],
    ) -> bool {
        false
    }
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
impl Limb for i32 {
    #[inline]
    fn wrap(value: i128) -> Self {
        value as Self
    }
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.wrapping_add(rhs)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn vector<const KEYED: bool>(
        plan: &Cells,
        weights: &[Self],
        ranks: &[usize],
        mixed: &[u16],
        codes: &[[u16; BLOCK]],
        sum: &mut [Self; BLOCK],
    ) -> bool {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl") {
            // SAFETY: checked the two target features above. Both slices come
            // from the same compiled plan and its rank function.
            unsafe {
                sum32::<KEYED>(plan, weights, ranks, mixed, codes, sum);
            }
            true
        } else {
            false
        }
    }
}
limb!(i64);
limb!(i128);

pub(crate) struct Cells {
    #[cfg(target_arch = "x86_64")]
    ramp_bound: u128,
    #[cfg(target_arch = "x86_64")]
    limbs: bool,
    #[cfg(target_arch = "x86_64")]
    keys: Option<Box<keys::Plan>>,
    exponent: i32,
    constant: i128,
    axes: Vec<Axis>,
    fixed: usize,
    weights: Weights,
    offsets: Vec<u32>,
    shared: Vec<Pair>,
    mixed: Vec<Strip>,
    varying: Vec<Pair>,
    sparse: Vec<Sparse>,
    lower: Vec<Self>,
}

// Sum the signed corners dominated by (x,y). Sweep x and keep a root for
// each x rank. Inserting one y copies just its root-to-leaf path. Each node
// stores the complete left-subtree weight, so a one-bit of y+1 consumes the
// entire left branch before entering the right one. No dense H*W grid.
struct Sparse {
    a: usize,
    b: usize,
    levels: u32,
    roots: Vec<u32>,
    links: Vec<[u32; 2]>,
    left: Vec<i128>,
}
impl Sparse {
    const fn bytes(&self) -> usize {
        self.roots.capacity() * 4 + self.links.capacity() * 8 + self.left.capacity() * 16
    }
    fn compile(
        a: usize,
        b: usize,
        leaves: &[Leaf],
        tests: &[Test],
        work: &mut usize,
        bytes: usize,
    ) -> Option<Self> {
        // Each numeric predicate is monotone up to the final missing cell;
        // its support toggles at most three times, including the origin.
        fn changes(test: &Test, side: bool) -> [(usize, i8); 3] {
            let sign = if side { 1 } else { -1 };
            [
                (0, i8::from(side)),
                (test.end, -sign),
                (test.len - 1, if test.missing { sign } else { 0 }),
            ]
        }
        let mut events = Vec::<(u32, i128)>::new();
        let max = leaves.len().checked_mul(9)?;
        *work = work.checked_sub(max)?;
        if max.checked_mul(size_of::<(u32, i128)>())? > bytes {
            return None;
        }
        events.try_reserve_exact(max).ok()?;
        for v in leaves {
            let xs = changes(&tests[v.first], v.left);
            let ys = changes(&tests[v.second], v.right);
            for (x, dx) in xs {
                if dx == 0 {
                    continue;
                }
                for (y, dy) in ys {
                    if dy != 0 {
                        let key = ((x as u32) << 16) | (y as u32);
                        let delta = if dx == dy {
                            v.value
                        } else {
                            v.value.wrapping_neg()
                        };
                        events.push((key, delta));
                    }
                }
            }
        }
        events.sort_unstable_by_key(|&(k, _)| k);
        events.dedup_by(|later, earlier| {
            if earlier.0 != later.0 {
                return false;
            }
            earlier.1 = earlier.1.wrapping_add(later.1);
            true
        });
        events.retain(|&(_, v)| v != 0);
        let h = tests[leaves.first()?.first].len;
        let width = tests[leaves.first()?.second].len;
        let levels = width.ilog2() + 1;
        let count = events.len().checked_mul(levels as usize)?.checked_add(1)?;
        *work = work.checked_sub(count)?;
        if count.checked_mul(24)?.checked_add(h * 4)? > bytes {
            return None;
        }
        let mut links = Vec::<[u32; 2]>::with_capacity(count);
        let mut left = Vec::<i128>::with_capacity(count);
        let mut roots = vec![0; h];
        links.push([0; 2]);
        left.push(0);
        let mut root = 0;
        let mut it = events.into_iter().peekable();
        for (x, slot) in roots.iter_mut().enumerate() {
            while let Some((key, v)) = it.next_if(|&(k, _)| (k >> 16) as usize == x) {
                let mut p = root;
                root = links.len() as u32;
                for bit in (0..levels).rev() {
                    let side = ((key >> bit) & 1) as usize;
                    let mut edge = links[p as usize];
                    left.push(if side == 0 {
                        left[p as usize].wrapping_add(v)
                    } else {
                        left[p as usize]
                    });
                    p = edge[side];
                    edge[side] = if bit == 0 { 0 } else { links.len() as u32 + 1 };
                    links.push(edge);
                }
            }
            *slot = root;
        }
        Some(Self {
            a,
            b,
            levels,
            roots,
            links,
            left,
        })
    }
    #[inline]
    fn at(&self, x: usize, y: usize) -> i128 {
        let mut p = self.roots[x] as usize;
        let mut sum = 0i128;
        for bit in (0..self.levels).rev() {
            let side = ((y + 1) >> bit) & 1;
            if side == 1 {
                sum = sum.wrapping_add(self.left[p]);
            }
            p = self.links[p][side] as usize;
        }
        sum
    }
}

struct Test {
    axis: usize,
    len: usize,
    // Numeric tests go left below `end`, plus their missing default.
    // Categorical tests have one materialized bit for each global rank.
    end: usize,
    missing: bool,
    left: Vec<bool>,
}
impl Test {
    #[inline]
    fn goes_left(&self, rank: usize) -> bool {
        if self.left.is_empty() {
            if rank + 1 == self.len {
                self.missing
            } else {
                rank < self.end
            }
        } else {
            self.left[rank]
        }
    }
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
        if tests[*keys.first()?].left.is_empty() {
            // Only a cut or the final missing cell can start a new numeric class.
            for key in keys {
                ids[tests[key].end] = 1;
            }
            ids[count - 1] = 1;
            let mut representatives = vec![0];
            for (index, id) in ids.iter_mut().enumerate().skip(1) {
                if *id != 0 {
                    representatives.push(index);
                }
                *id = representatives.len() as u32 - 1;
            }
            return Some(Self {
                ids,
                representatives,
            });
        }
        let mut bins = vec![u32::MAX; 2 * count];
        let mut classes = 1;
        for key in keys {
            bins[..classes * 2].fill(u32::MAX);
            classes = 0;
            for (rank, id) in ids.iter_mut().enumerate() {
                let left = tests[key].goes_left(rank);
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
            let active_x = unary || first.goes_left(rx) == leaf.left;
            if active_x == prev_x {
                continue;
            }
            prev_x = active_x;
            *work = work.checked_sub(width)?;
            let mut prev_y = false;
            for (column, &ry) in vertical.iter().enumerate() {
                let active_y = second.goes_left(ry) == leaf.right
                    && (!unary || first.goes_left(ry) == leaf.left);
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

// An independent power-of-two lattice for every block of trees. Each block
// sum has at most 53 significant bits. If it is nonzero, the sum has
// magnitude >= 2^low; even the shorter half-ulp at a power of two is at
// least 2^(low-54). Require the absolute sum of ALL remaining trees to be
// strictly smaller. Thus the highest nonzero block determines the rounded
// answer, including exact cancellation, overflow and subnormals.
fn bands(d: &Decoded) -> Option<Vec<(i32, Vec<usize>)>> {
    let mut ranges = Vec::new();
    for i in 0..d.trees.len() {
        let (mut low, mut top) = (i32::MAX, i32::MIN);
        for node in d.nodes(i).iter().filter(|v| v.is_leaf()) {
            let (m, e) = exact::decompose(node.value());
            if m != 0 {
                low = low.min(e + m.trailing_zeros() as i32);
                top = top.max(e + 64 - m.leading_zeros() as i32);
            }
        }
        if top != i32::MIN {
            ranges.push((top, low, i));
        }
    }
    ranges.sort_unstable_by_key(|entry| std::cmp::Reverse(entry.0));
    let mut groups = Vec::new();
    let mut index = 0;
    while index < ranges.len() {
        let top = ranges[index].0;
        let mut low = ranges[index].1;
        let mut trees = Vec::new();
        loop {
            let (_, lo, t) = ranges[index];
            low = low.min(lo);
            trees.push(t);
            index += 1;
            if top - low + trees.len().next_power_of_two().ilog2() as i32 > 53 {
                return None;
            }
            let remaining = ranges.len() - index;
            if remaining == 0
                || ranges[index].0 + remaining.next_power_of_two().ilog2() as i32 <= low - 54
            {
                break;
            }
        }
        if groups.len() >= 12 {
            return None;
        }
        groups.push((-low, trees));
    }
    Some(groups)
}

impl Cells {
    pub(crate) fn compile(
        d: &Decoded,
        categories: &[u32],
        kind: ThresholdType,
        plan: Plan,
        budget: u64,
    ) -> Option<Box<Self>> {
        if d.trees.is_empty() || d.trees.len() > 100_000 || d.trees.iter().any(|t| t.count > 7) {
            return None;
        }
        if let Plan::Fixed(exponent) = plan {
            return Self::part(d, categories, kind, exponent, budget, None).map(Box::new);
        }
        let groups = bands(d)?;
        let budget = budget.min(16 << 20) / groups.len().max(1) as u64;
        let mut parts = groups.iter().map(|(exponent, trees)| {
            Self::part(d, categories, kind, *exponent, budget, Some(trees))
        });
        let mut result = parts.next()??;
        for part in parts {
            result.lower.push(part?);
        }
        Some(Box::new(result))
    }

    fn part(
        d: &Decoded,
        categories: &[u32],
        kind: ThresholdType,
        exponent: i32,
        budget: u64,
        selected: Option<&[usize]>,
    ) -> Option<Self> {
        let f32 = matches!(kind, ThresholdType::F32);
        let mut work = WORK;
        let mut keys = BTreeMap::<(bool, u32, bool), Axis>::new();
        for p in &d.splits.all {
            let key = (p.is_varying(), p.feature, p.is_categorical());
            let axis = keys.entry(key).or_insert_with(|| Axis {
                feature: p.feature as usize,
                categorical: p.is_categorical(),
                cuts: Vec::new(),
                direct: Vec::new(),
                buckets: None,
            });
            let cuts = &mut axis.cuts;
            let before = cuts.len();
            match Predicate::new(p.feature, p.flags, p.value) {
                Predicate::Num { .. } => {
                    let v = if f32 {
                        f64::from(p.value as f32)
                    } else {
                        p.value
                    };
                    if v.is_nan() {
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
            buckets: None,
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
            if !axis.categorical {
                axis.buckets = Buckets::build(&axis.cuts);
            }
            ids.insert(key, axes.len());
            fixed += usize::from(!key.0);
            axes.push(axis);
        }
        let mut tests = Vec::with_capacity(d.splits.all.len());
        for p in &d.splits.all {
            let axis = ids[&(p.is_varying(), p.feature, p.is_categorical())];
            let a = &axes[axis];
            work = work.checked_sub(a.len())?;
            let pred = Predicate::new(p.feature, p.flags, p.value);
            if let Predicate::Num { default_left, .. } = pred {
                let cut = if f32 {
                    f64::from(p.value as f32)
                } else {
                    p.value
                };
                let end = a.cuts.partition_point(|&v| v <= cut);
                tests.push(Test {
                    axis,
                    len: a.len(),
                    end,
                    missing: default_left,
                    left: Vec::new(),
                });
                continue;
            }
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
            tests.push(Test {
                axis,
                len: a.len(),
                end: 0,
                missing: false,
                left,
            });
        }
        let mut limit = (budget.min(16 << 20) / 16) as usize;
        let mut build = Build {
            terms: BTreeMap::new(),
            tests,
            exponent,
            constant: 0,
        };
        let mut bound = 0u128;
        for local in 0..selected.map_or(d.trees.len(), <[usize]>::len) {
            let nodes = d.nodes(selected.map_or(local, |ids| ids[local]));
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
        let mut sparse = Vec::new();
        for ((a, b), leaves) in terms {
            let area = axes[a].len().checked_mul(axes[b].len())?;
            if a != 0
                && !axes[a].categorical
                && !axes[b].categorical
                && leaves.len() >= 256
                && area > 65_536
                && area > leaves.len().checked_mul(48)?
            {
                let left = limit
                    .checked_sub(weights.len())?
                    .checked_mul(16)?
                    .checked_sub(offsets.len() * 4)?;
                let table = Sparse::compile(a, b, &leaves, &tests, &mut work, left)?;
                limit = limit.checked_sub(table.bytes().div_ceil(16))?;
                sparse.push(table);
                continue;
            }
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
        #[cfg(target_arch = "x86_64")]
        let size = match &weights {
            Weights::Small(q) => q.len(),
            Weights::Medium(q) => q.len(),
            Weights::Full(q) => q.len(),
        };
        #[cfg(target_arch = "x86_64")]
        let plan_bytes = (limit - size) * 16;
        let plan = Self {
            #[cfg(target_arch = "x86_64")]
            ramp_bound: bound,
            #[cfg(target_arch = "x86_64")]
            limbs: bound < 1 << 104 && (-1023..=1022).contains(&exponent),
            #[cfg(target_arch = "x86_64")]
            keys: None,
            exponent,
            constant,
            axes,
            fixed,
            weights,
            offsets,
            shared,
            mixed: mixed.into_values().collect(),
            varying,
            sparse,
            lower: Vec::new(),
        };
        #[cfg(target_arch = "x86_64")]
        let plan = {
            let mut plan = plan;
            plan.keys = keys::Plan::build(&plan, plan_bytes, size);
            plan
        };
        Some(plan)
    }

    pub(crate) fn score<const F32: bool>(
        &self,
        rows: &[f64],
        nf: usize,
        out: &mut [f64],
        allow_vector: bool,
    ) {
        self.score_part::<F32>(rows, nf, out, allow_vector);
        if self.lower.is_empty() {
            return;
        }
        let mut partial = [0.; BLOCK];
        for (data, result) in rows
            .chunks(nf.saturating_mul(BLOCK))
            .zip(out.chunks_mut(BLOCK))
        {
            for part in &self.lower {
                if !result.contains(&0.) {
                    break;
                }
                part.score_part::<F32>(data, nf, &mut partial[..result.len()], allow_vector);
                for (value, &next) in result.iter_mut().zip(&partial) {
                    if *value == 0. {
                        *value = next;
                    }
                }
            }
        }
    }

    fn score_part<const F32: bool>(
        &self,
        rows: &[f64],
        nf: usize,
        out: &mut [f64],
        allow_vector: bool,
    ) {
        match &self.weights {
            Weights::Small(v) => self.evaluate::<F32, _>(rows, nf, out, v, allow_vector),
            Weights::Medium(v) => self.evaluate::<F32, _>(rows, nf, out, v, allow_vector),
            Weights::Full(v) => self.evaluate::<F32, _>(rows, nf, out, v, allow_vector),
        }
    }

    fn evaluate<const F32: bool, T: Limb>(
        &self,
        rows: &[f64],
        nf: usize,
        out: &mut [f64],
        weights: &[T],
        allow_vector: bool,
    ) {
        // Split outside the axis and strip loops: the ordinary scalar
        // path does not have to consult a rank mask or mixed keys.
        #[cfg(target_arch = "x86_64")]
        if allow_vector && self.keys.is_some() {
            return self.evaluate_inner::<F32, T, true>(rows, nf, out, weights, allow_vector);
        }
        self.evaluate_inner::<F32, T, false>(rows, nf, out, weights, allow_vector);
    }

    fn evaluate_inner<const F32: bool, T: Limb, const KEYED: bool>(
        &self,
        rows: &[f64],
        nf: usize,
        out: &mut [f64],
        weights: &[T],
        allow_vector: bool,
    ) {
        // Most models use a small subset of the axis limit. Avoid clearing
        // the uncommon large buffers on the latency-sensitive path.
        let (mut short, mut long);
        let ranks: &mut [usize] = if self.fixed <= 32 {
            short = [0; 32];
            &mut short
        } else {
            long = [0; AXES];
            &mut long
        };
        let mut common = T::wrap(self.constant);
        #[cfg(target_arch = "x86_64")]
        let key = self.keys.as_ref().filter(|_| KEYED).map(|k| {
            // SAFETY: the compiler checked all target features. Runtime
            // dispatch also selected the vector kernel. All slices belong
            // to this plan and the checked group has at least one row.
            let (sum, key) = unsafe { k.sum::<F32, T>(rows, ranks, weights, self.shared.len()) };
            common = common.add(sum);
            key
        });
        #[cfg(target_arch = "x86_64")]
        let mixed = key.as_ref().map(|k| &k.0[self.shared.len()..]);
        #[cfg(not(target_arch = "x86_64"))]
        let mixed: Option<&[u16]> = None;
        if mixed.is_none() {
            for (i, a) in self.axes[1..self.fixed].iter().enumerate() {
                ranks[i + 1] = a.rank::<F32>(rows[a.feature]);
            }

            for p in &self.shared {
                common = common.add(
                    weights[(self.offsets[p.base + ranks[p.a]]
                        + self.offsets[p.stride + ranks[p.b]])
                        as usize],
                );
            }
        }
        for p in &self.sparse {
            if p.b < self.fixed {
                common = common.add(T::wrap(p.at(ranks[p.a], ranks[p.b])));
            }
        }
        if self.fixed == self.axes.len() {
            out.fill(exact::to_f64(common.into(), self.exponent));
            return;
        }
        let (mut local, mut fallback);
        let codes: &mut [[u16; BLOCK]] = if self.axes.len() <= 32 {
            local = [[0; BLOCK]; 32];
            &mut local
        } else {
            fallback = [[0; BLOCK]; AXES];
            &mut fallback
        };
        for (values, result) in rows
            .chunks(nf.saturating_mul(BLOCK))
            .zip(out.chunks_mut(BLOCK))
        {
            let n = result.len();
            let mut sum = [common; BLOCK];
            #[cfg(target_arch = "x86_64")]
            let skip = self
                .keys
                .as_ref()
                .filter(|_| KEYED && n == BLOCK)
                .map_or(0, |k| {
                    // SAFETY: feature detection guarded plan creation, and
                    // this branch is restricted to full 16-row tiles.
                    unsafe {
                        k.varying::<F32>(values, nf, codes);
                    }
                    k.skip
                });
            #[cfg(not(target_arch = "x86_64"))]
            let skip = 0u32;
            for (i, (a, row)) in self.axes[self.fixed..]
                .iter()
                .zip(&mut codes[self.fixed..])
                .enumerate()
            {
                if !KEYED || i >= 32 || skip & (1 << i) == 0 {
                    a.rank_block::<F32>(values, nf, row, n);
                }
            }
            #[cfg(target_arch = "x86_64")]
            let done = allow_vector
                && n >= 8
                && !self.mixed.is_empty()
                && self.axes.len() - self.fixed < self.fixed
                && T::vector::<KEYED>(
                    self,
                    weights,
                    ranks,
                    mixed.unwrap_or_default(),
                    codes,
                    &mut sum,
                );
            #[cfg(not(target_arch = "x86_64"))]
            let done = {
                let _ = allow_vector;
                false
            };
            if !done {
                let mut keys = mixed.unwrap_or_default().iter();
                for strip in &self.mixed {
                    let code = &codes[strip.b];
                    if strip.width <= 32 && strip.width <= n * 2 && strip.rows.len() > 1 {
                        let mut scratch = [T::wrap(0); 32];
                        for p in &strip.rows {
                            let offset = keys.next().map_or_else(
                                || self.offsets[p.base + ranks[p.a]] as usize,
                                |&id| usize::from(id),
                            );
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
                        let offset = keys.next().map_or_else(
                            || self.offsets[p.base + ranks[p.a]] as usize,
                            |&id| usize::from(id),
                        );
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
            }
            for p in &self.sparse {
                if p.b >= self.fixed {
                    for j in 0..n {
                        let x = if p.a < self.fixed {
                            ranks[p.a]
                        } else {
                            usize::from(codes[p.a][j])
                        };
                        let y = usize::from(codes[p.b][j]);
                        sum[j] = sum[j].add(T::wrap(p.at(x, y)));
                    }
                }
            }
            // For a normal power-of-two scale, converting a signed narrow
            // integer rounds exactly once. Scaling cannot lose precision:
            // every nonzero scaled integer is at least the smallest normal.
            if size_of::<T>() <= 8 && (-1023..=1022).contains(&self.exponent) {
                let scale = f64::from_bits(((1023 - self.exponent) as u64) << 52);
                for (v, s) in result.iter_mut().zip(sum) {
                    *v = (s.into() as i64) as f64 * scale;
                }
            } else {
                for (v, s) in result.iter_mut().zip(sum) {
                    *v = exact::to_f64(s.into(), self.exponent);
                }
            }
        }
    }
}

// Full masks are intentionally unnecessary for a final partial block: all
// rank slots are initialized, and unused slots hold zero or an earlier rank
// from the same axis. Only active output rows are finalized.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn sum32<const KEYED: bool>(
    plan: &Cells,
    weights: &[i32],
    ranks: &[usize],
    mixed: &[u16],
    codes: &[[u16; BLOCK]],
    total: &mut [i32; BLOCK],
) {
    use std::arch::x86_64::{
        _mm256_loadu_si256, _mm512_add_epi32, _mm512_cvtepu16_epi32, _mm512_i32gather_epi32,
        _mm512_loadu_si512, _mm512_maskz_loadu_epi32, _mm512_permutex2var_epi32, _mm512_set1_epi32,
        _mm512_setzero_si512, _mm512_storeu_si512,
    };
    // SAFETY: each codes row is exactly 32 bytes, and total is 64 bytes.
    // Compilation caps all offsets below 2^23. For each term the rank maps
    // have one entry per possible global rank. Row maps include the weight
    // base and compact row stride, column maps range from 0 to width-1.
    // Their sum is always inside the term's allocated rectangle. Strip rows
    // have one entry per global column; masked loads read only that row.
    unsafe {
        let get = |i: usize| _mm512_cvtepu16_epi32(_mm256_loadu_si256(codes[i].as_ptr().cast()));
        let mut sum = _mm512_loadu_si512(total.as_ptr().cast());
        let mut keys = if KEYED { mixed } else { &[] }.iter();
        for strip in &plan.mixed {
            let col = get(strip.b);
            if strip.width <= 32 {
                let mask = u32::MAX >> (32 - strip.width);
                let mut lo = _mm512_setzero_si512();
                let mut hi = lo;
                for pair in &strip.rows {
                    let offset = keys.next().map_or_else(
                        || plan.offsets[pair.base + ranks[pair.a]] as usize,
                        |&id| usize::from(id),
                    );
                    let p = weights[offset..offset + strip.width].as_ptr();
                    lo = _mm512_add_epi32(lo, _mm512_maskz_loadu_epi32(mask as u16, p));
                    if strip.width > 16 {
                        hi = _mm512_add_epi32(
                            hi,
                            _mm512_maskz_loadu_epi32((mask >> 16) as u16, p.add(16)),
                        );
                    }
                }
                sum = _mm512_add_epi32(sum, _mm512_permutex2var_epi32(lo, col, hi));
            } else {
                for pair in &strip.rows {
                    let offset = keys.next().map_or_else(
                        || plan.offsets[pair.base + ranks[pair.a]] as usize,
                        |&id| usize::from(id),
                    );
                    let p = weights[offset..offset + strip.width].as_ptr();
                    sum = _mm512_add_epi32(sum, _mm512_i32gather_epi32::<4>(col, p));
                }
            }
        }
        for pair in &plan.varying {
            let map = |index: usize, axis: usize| {
                _mm512_i32gather_epi32::<4>(get(axis), plan.offsets[index..].as_ptr().cast())
            };
            let row = if pair.a < plan.fixed {
                _mm512_set1_epi32(plan.offsets[pair.base + ranks[pair.a]] as i32)
            } else {
                map(pair.base, pair.a)
            };
            let pos = _mm512_add_epi32(row, map(pair.stride, pair.b));
            sum = _mm512_add_epi32(sum, _mm512_i32gather_epi32::<4>(pos, weights.as_ptr()));
        }
        _mm512_storeu_si512(total.as_mut_ptr().cast(), sum);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
impl Cells {
    pub(crate) const fn has_fixed_keys(&self) -> bool {
        self.keys.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_prefix_matches_dense_at_every_cell() {
        // Both sides of the power-of-two boundary, opposite missing defaults,
        // and deltas that overflow a signed intermediate.
        for width in [7, 8, 9, 16, 17] {
            let tests: Vec<_> = (1..width - 1)
                .map(|end| Test {
                    axis: if end % 2 == 0 { 1 } else { 2 },
                    len: width,
                    end,
                    missing: end % 3 == 1,
                    left: Vec::new(),
                })
                .collect();
            let leaves: Vec<_> = (0..17)
                .map(|i| Leaf {
                    first: 1 + 2 * (i % 2),
                    second: 2 * ((i / 2) % 3),
                    left: i % 2 == 0,
                    right: i % 4 < 2,
                    value: if i % 3 == 1 {
                        i128::MAX
                    } else {
                        (i + 1) as i128
                    },
                })
                .collect();
            let mut work = WORK;
            let table = Sparse::compile(1, 2, &leaves, &tests, &mut work, 1 << 20).unwrap();
            for x in 0..width {
                for y in 0..width {
                    let expected = leaves
                        .iter()
                        .filter(|l| {
                            tests[l.first].goes_left(x) == l.left
                                && tests[l.second].goes_left(y) == l.right
                        })
                        .fold(0_i128, |s, l| s.wrapping_add(l.value));
                    assert_eq!(table.at(x, y), expected);
                }
            }
        }
    }
}
