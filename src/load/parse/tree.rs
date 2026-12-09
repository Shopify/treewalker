//! A tree as the decoders read it, and its validation and heavy-first order.
//!
//! The parsers convert framework-specific tree representations
//! into `TempNode` arrays, then call [`order_tree`], which validates each tree and
//! adds it to the decoded forest in heavy-first preorder.

use std::collections::HashMap;
use std::hash::BuildHasher;
use std::hint::select_unpredictable;

use super::decoded::{Decoded, Packed};
use crate::LoadError;
use crate::config::{Calibration, FeatureBound, WalkerConfig};
use crate::load::layout::MAX_NODES;
use crate::model::{
    FLAG_CATEGORICAL, FLAG_DEFAULT_LEFT, FLAG_INLINE_CAT, FLAG_VARYING, NONE, ThresholdType,
    VaryingPredicate, threshold_go_left,
};

// ---------------------------------------------------------------------------
// Shared types
// ---------------------------------------------------------------------------

/// Intermediate node representation before heavy-path reordering.
///
/// The parsers build a `Vec<TempNode>` per tree (preserving original tree
/// structure with left/right child indices), then [`order_tree`] adds it to the
/// decoded forest in heavy-first preorder.
#[derive(Clone, Copy)]
pub struct TempNode {
    pub value: f64,
    /// Children's indices in the tree; [`NONE`] for a leaf.
    pub left: u32,
    pub right: u32,
    pub feature: u32,
    pub flags: u8,
    pub weight: f64,
}

impl TempNode {
    /// A leaf with `value` and training `weight`.
    pub const fn leaf(value: f64, weight: f64) -> Self {
        Self {
            value,
            left: NONE,
            right: NONE,
            feature: 0,
            flags: 0,
            weight,
        }
    }
}

/// Mutable context threaded through tree parsing.
///
/// Holds the decoded forest, which the parsers fill one tree at a time, and
/// model-level configuration.
pub struct ParseContext<'a> {
    pub decoded: &'a mut Decoded,
    pub list_intern: Option<&'a mut ListIntern>,
    pub config: &'a WalkerConfig,
    pub threshold_type: ThresholdType,
    pub calibration: Option<Calibration<'a>>,
    /// Sorted feature bounds for dead-branch pruning.
    pub bounds: Vec<FeatureBound>,
    /// A split's categories, sorted and distinct.
    pub list: Vec<u32>,
}

/// Reusable scratch buffers for [`order_tree`]. Allocated once, cleared per tree.
#[derive(Default)]
pub struct OrderScratch {
    /// Each node's position in heavy-first preorder, and whether its heavy child is
    /// its left one; one more entry, which leaves write.
    position: Vec<u32>,
    /// The tree's packed nodes, by position.
    packed: Vec<Packed>,
    heavy_left: Vec<bool>,
    /// Subtree sizes and parents, with an entry for leaves' missing children.
    size: Vec<u32>,
    parent: Vec<u32>,
    /// The splits' and the leaves' indices.
    splits: Vec<u32>,
    leaves: Vec<u32>,
    visit_order: Vec<usize>,
    stack: Vec<usize>,
    validation_seen: Vec<bool>,
    validation_stack: Vec<usize>,
    hits: Vec<u64>,
    pruned: Vec<TempNode>,
    compact: Vec<TempNode>,
    remap: Vec<u32>,
}

// ---------------------------------------------------------------------------
// Feature classification
// ---------------------------------------------------------------------------

/// Build node flags from split properties.
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "one parameter per flag bit"
)]
pub const fn build_flags(default_left: bool, is_cat: bool, inline: bool, varying: bool) -> u8 {
    (default_left as u8 * FLAG_DEFAULT_LEFT)
        | (is_cat as u8 * FLAG_CATEGORICAL)
        | (inline as u8 * FLAG_INLINE_CAT)
        | (varying as u8 * FLAG_VARYING)
}

// ---------------------------------------------------------------------------
// Categorical encoding
// ---------------------------------------------------------------------------

/// A category list's per-load hash to its pool offset; a hit must match the pool's list.
pub type ListIntern = HashMap<u64, u32>;

/// Encode a split's categories: inline as a u32 word when every category is below
/// 32, otherwise as a list in `ctx.categories`, its length then its categories,
/// sorted and distinct. Lists are interned unless `disable_bitset_intern`.
///
/// Returns `(value, is_inline)`: the word, or the list's offset, as f64. The list
/// pool grows with the input's entries only, up to `u32::MAX` entries, which its
/// 32-bit offsets address; past them, a [`LoadError::Limit`].
pub fn encode_categories(
    categories: impl IntoIterator<Item = u32>,
    ctx: &mut ParseContext<'_>,
) -> Result<(f64, bool), LoadError> {
    let list = &mut ctx.list;
    list.clear();
    list.extend(categories);
    list.sort_unstable();
    list.dedup();
    if list.last().is_none_or(|&c| c < 32) {
        let word = list.iter().fold(0u32, |w, &c| w | 1 << c);
        return Ok((f64::from(word), true));
    }
    let hash = ctx
        .list_intern
        .as_ref()
        .map_or(0, |intern| intern.hasher().hash_one(list.as_slice()));
    if let Some(&offset) = ctx
        .list_intern
        .as_ref()
        .and_then(|intern| intern.get(&hash))
        && crate::model::category_list(&ctx.decoded.categories, offset) == list
    {
        return Ok((f64::from(offset), false));
    }
    let categories = &mut ctx.decoded.categories;
    let offset = crate::load::u32_extent(categories.len(), list.len() + 1, "category lists")?;
    LoadError::reserve(categories.try_reserve(list.len() + 1))?;
    categories.push(list.len() as u32);
    categories.extend_from_slice(list);
    if let Some(intern) = ctx.list_intern.as_mut() {
        intern.insert(hash, offset);
    }
    Ok((f64::from(offset), false))
}

// ---------------------------------------------------------------------------
// Heavy-first order
// ---------------------------------------------------------------------------

/// Validate a tree, put its nodes in heavy-first preorder and add it to the decoded
/// forest.
///
/// In heavy-first preorder the heavier child (by training `weight`, the left one on
/// ties) follows its parent, so walks that go heavy read the next node; the light
/// child follows the heavy child's subtree.
pub fn order_tree(
    temp: &[TempNode],
    root_idx: usize,
    category_start: u32,
    ctx: &mut ParseContext<'_>,
    scratch: &mut OrderScratch,
) -> Result<(), LoadError> {
    let mut pruned_buf = std::mem::take(&mut scratch.pruned);
    let result = order_tree_inner(
        temp,
        root_idx,
        category_start,
        ctx,
        scratch,
        &mut pruned_buf,
    );
    scratch.pruned = pruned_buf;
    result
}

fn order_tree_inner(
    raw_temp: &[TempNode],
    raw_root: usize,
    category_start: u32,
    ctx: &mut ParseContext<'_>,
    scratch: &mut OrderScratch,
    pruned_buf: &mut Vec<TempNode>,
) -> Result<(), LoadError> {
    let (temp, root_idx): (&[TempNode], usize) = if !ctx.bounds.is_empty() {
        validate_tree(raw_temp, raw_root, scratch)?;
        if prune_into(
            raw_temp,
            raw_root,
            &ctx.bounds,
            ctx.threshold_type,
            pruned_buf,
            scratch,
        )? {
            (pruned_buf.as_slice(), 0)
        } else {
            (raw_temp, raw_root)
        }
    } else {
        (raw_temp, raw_root)
    };

    let calibrated = if let Some(cal) = ctx.calibration.filter(|c| !c.rows().is_empty()) {
        validate_tree(temp, root_idx, scratch)?;
        check_node_total(ctx.decoded.node_count(), temp.len())?;
        calibrate_hits(temp, root_idx, cal, ctx, scratch)?;
        search_positions(temp, root_idx, true, scratch);
        true
    } else {
        if !(root_idx == 0 && forward_positions(temp, scratch)) {
            validate_tree(temp, root_idx, scratch)?;
            search_positions(temp, root_idx, false, scratch);
        }
        check_node_total(ctx.decoded.node_count(), temp.len())?;
        false
    };
    let decoded = &mut *ctx.decoded;
    let (splits, extent) = decoded.parts();
    // Packed here by position, where the scattered writes stay in cache, then
    // appended in order.
    let nodes = &mut scratch.packed;
    nodes.clear();
    nodes.resize(temp.len(), Packed::leaf(0.0));
    let position = &scratch.position;
    // Leaves and splits apart, so that neither loop branches on the kind.
    for &i in &scratch.leaves {
        let value = temp[i as usize].value;
        nodes[position[i as usize] as usize] = Packed::leaf(value);
        extent.add(value);
    }
    let mut varying = 0;
    for &i in &scratch.splits {
        let tn = &temp[i as usize];
        let hil = scratch.heavy_left[i as usize];
        let (wl, wr) = child_weights(
            temp,
            &scratch.hits,
            calibrated,
            tn.left as usize,
            tn.right as usize,
        );
        let (wh, wlt) = if hil { (wl, wr) } else { (wr, wl) };
        let share = heavy_share(wh, wlt);
        let id = splits.intern(tn.value, tn.feature, tn.flags);
        if tn.flags & FLAG_CATEGORICAL != 0 {
            splits.heavy_side(id, hil);
        }
        varying += u32::from(tn.flags & FLAG_VARYING != 0);
        nodes[position[i as usize] as usize] = Packed::split(id, share, hil);
    }
    decoded.push_tree(
        &scratch.packed,
        category_start,
        scratch.leaves.len() as u32,
        varying,
    )
}

/// Fold numeric splits in `temp` whose outcomes are determined by `bounds` (and
/// collapse split nodes whose surviving children are bit-identical leaves). When at
/// least one node changes, writes the compacted preorder tree rooted at `0` into `out`
/// and returns `Ok(true)`.
fn prune_into(
    temp: &[TempNode],
    root_idx: usize,
    bounds: &[FeatureBound],
    threshold_type: ThresholdType,
    out: &mut Vec<TempNode>,
    scratch: &mut OrderScratch,
) -> Result<bool, LoadError> {
    let n = temp.len();
    out.clear();
    LoadError::reserve(out.try_reserve(n))?;
    out.extend_from_slice(temp);
    scratch.remap.clear();
    LoadError::reserve(scratch.remap.try_reserve(n))?;
    scratch.remap.extend(0..n as u32);

    let f32_cmp = matches!(threshold_type, ThresholdType::F32);
    let mut changed = false;
    for &u in scratch.visit_order.iter().rev() {
        let tn = out[u];
        if tn.left == NONE {
            continue;
        }
        let l = scratch.remap[tn.left as usize] as usize;
        let r = scratch.remap[tn.right as usize] as usize;
        if tn.flags & FLAG_CATEGORICAL == 0
            && let Ok(bi) =
                bounds.binary_search_by_key(&(tn.feature as usize), FeatureBound::feature)
        {
            let b = &bounds[bi];
            let default_left = tn.flags & FLAG_DEFAULT_LEFT != 0;
            let (max_left, min_right) = if f32_cmp {
                (
                    threshold_go_left::<true>(b.max(), tn.value),
                    !threshold_go_left::<true>(b.min(), tn.value),
                )
            } else {
                (
                    threshold_go_left::<false>(b.max(), tn.value),
                    !threshold_go_left::<false>(b.min(), tn.value),
                )
            };
            if max_left && (!b.allow_nan() || default_left) {
                scratch.remap[u] = l as u32;
                changed = true;
                continue;
            }
            if min_right && (!b.allow_nan() || !default_left) {
                scratch.remap[u] = r as u32;
                changed = true;
                continue;
            }
        }
        let (nl, nr) = (out[l], out[r]);
        if nl.left == NONE && nr.left == NONE && nl.value.to_bits() == nr.value.to_bits() {
            out[u] = TempNode::leaf(nl.value, (nl.weight + nr.weight).min(f64::MAX));
            changed = true;
            continue;
        }
        out[u].left = l as u32;
        out[u].right = r as u32;
    }
    if !changed {
        return Ok(false);
    }
    let new_root = scratch.remap[root_idx] as usize;
    scratch.compact.clear();
    LoadError::reserve(scratch.compact.try_reserve(n))?;
    scratch.stack.clear();
    scratch.remap.fill(NONE);
    scratch.remap[new_root] = 0;
    scratch.compact.push(out[new_root]);
    scratch.stack.push(new_root);
    while let Some(old_u) = scratch.stack.pop() {
        let new_u = scratch.remap[old_u] as usize;
        let tn = out[old_u];
        if tn.left == NONE {
            continue;
        }
        let (old_l, old_r) = (tn.left as usize, tn.right as usize);
        let new_l = scratch.compact.len() as u32;
        scratch.remap[old_l] = new_l;
        scratch.compact.push(out[old_l]);
        let new_r = scratch.compact.len() as u32;
        scratch.remap[old_r] = new_r;
        scratch.compact.push(out[old_r]);
        scratch.compact[new_u].left = new_l;
        scratch.compact[new_u].right = new_r;
        scratch.stack.push(old_r);
        scratch.stack.push(old_l);
    }
    std::mem::swap(out, &mut scratch.compact);
    Ok(true)
}

/// Route `cal`'s rows through a topology-validated tree and accumulate subtree visit
/// counts in `scratch.hits`.
fn calibrate_hits(
    temp: &[TempNode],
    root_idx: usize,
    cal: Calibration<'_>,
    ctx: &ParseContext<'_>,
    scratch: &mut OrderScratch,
) -> Result<(), LoadError> {
    scratch.hits.clear();
    LoadError::reserve(scratch.hits.try_reserve(temp.len()))?;
    scratch.hits.resize(temp.len(), 0);
    let nf = ctx.config.n_features();
    let categories = &ctx.decoded.categories;
    match ctx.threshold_type {
        ThresholdType::F64 => {
            count_leaf_hits::<false>(
                temp,
                root_idx,
                nf,
                cal.rows(),
                categories,
                &mut scratch.hits,
            );
        }
        ThresholdType::F32 => {
            count_leaf_hits::<true>(
                temp,
                root_idx,
                nf,
                cal.rows(),
                categories,
                &mut scratch.hits,
            );
        }
    }
    for &i in scratch.visit_order.iter().rev() {
        let tn = &temp[i];
        if tn.left != NONE {
            scratch.hits[i] = scratch.hits[tn.left as usize] + scratch.hits[tn.right as usize];
        }
    }
    Ok(())
}

fn count_leaf_hits<const F32: bool>(
    temp: &[TempNode],
    root_idx: usize,
    nf: usize,
    rows: &[f64],
    categories: &[u32],
    hits: &mut [u64],
) {
    for row in rows.chunks_exact(nf) {
        let mut idx = root_idx;
        loop {
            let tn = &temp[idx];
            if tn.left == NONE {
                hits[idx] += 1;
                break;
            }
            let val = row[tn.feature as usize];
            let left = VaryingPredicate::new(tn.feature, tn.flags, tn.value)
                .goes_left::<F32>(val, categories);
            idx = select_unpredictable(left, tn.left, tn.right) as usize;
        }
    }
}

/// Whether the left child goes first (`idx + 1`): by empirical visit count when
/// calibrated, breaking equal visit counts (including `0 == 0` unvisited splits) by
/// the model's training weights.
#[inline]
fn calibrated_heavy_left(
    temp: &[TempNode],
    hits: &[u64],
    calibrated: bool,
    l: usize,
    r: usize,
) -> bool {
    if calibrated {
        let (hl, hr) = (hits[l], hits[r]);
        if hl != hr {
            return hl > hr;
        }
    }
    temp[l].weight >= temp[r].weight
}

/// Left and right child weights for [`heavy_share`]: empirical visit counts when at
/// least one calibration row reached the split, else the model's training weights.
#[inline]
fn child_weights(
    temp: &[TempNode],
    hits: &[u64],
    calibrated: bool,
    l: usize,
    r: usize,
) -> (f64, f64) {
    if calibrated {
        let (hl, hr) = (hits[l], hits[r]);
        if hl != 0 || hr != 0 {
            return (hl as f64, hr as f64);
        }
    }
    (temp[l].weight, temp[r].weight)
}

/// Positions when every child's index exceeds its parent's and the root is node 0,
/// as in Treelite's own trees: subtree sizes from the last node back, then
/// positions from the root forward, without a stack or data-dependent branches,
/// and the splits and leaves listed apart. Returns false, for [`validate_tree`] and
/// [`search_positions`], unless the nodes form one binary tree that way.
///
/// Such nodes form a tree exactly when every node has zero or two distinct
/// children, there are `n − 1` child links, and each child has one parent: links
/// only go forward, so the links reach every node but the root, and following
/// parents from any node ends at the root. A child claimed by two splits keeps the
/// first one as its parent, which the second then fails to find. Until then, sizes
/// and positions wrap: shared children double them at each level.
///
/// Where a node's child is the next node, as in a depth-first numbering, the loops
/// carry the child's size or position in a register rather than through memory.
#[expect(
    clippy::needless_bitwise_bool,
    reason = "every node takes the same path: no branch on its kind"
)]
fn forward_positions(temp: &[TempNode], s: &mut OrderScratch) -> bool {
    let n = temp.len();
    s.size.clear();
    s.size.resize(n + 1, 0);
    s.parent.clear();
    s.parent.resize(n + 1, NONE);
    // Slices of known length, so that indices clamped to `n` need no bounds checks.
    let (size, parent) = (&mut s.size[..=n], &mut s.parent[..=n]);
    let (mut ok, mut next) = (true, 0u32);
    for (i, t) in temp.iter().enumerate().rev() {
        let (l, r) = (t.left as usize, t.right as usize);
        let leaf = t.left == NONE && t.right == NONE;
        ok &= leaf | ((i < l) & (l < n) & (i < r) & (r < n) & (l != r));
        let (l, r) = (l.min(n), r.min(n));
        let size_l = select_unpredictable(l == i + 1, next, size[l]);
        let size_r = select_unpredictable(r == i + 1, next, size[r]);
        next = 1u32.wrapping_add(size_l).wrapping_add(size_r);
        size[i] = next;
        parent[l] = i as u32;
        parent[r] = i as u32;
    }
    if !ok {
        return false;
    }
    s.position.clear();
    s.position.resize(n + 1, 0);
    s.heavy_left.clear();
    s.heavy_left.resize(n, false);
    s.splits.clear();
    s.splits.resize(n, 0);
    s.leaves.clear();
    s.leaves.resize(n, 0);
    let (position, heavy_left) = (&mut s.position[..=n], &mut s.heavy_left[..n]);
    let (splits, leaves) = (&mut s.splits[..n], &mut s.leaves[..n]);
    let (mut at, mut n_splits, mut n_leaves) = (0u32, 0usize, 0usize);
    for (i, t) in temp.iter().enumerate() {
        let split = t.left != NONE;
        let (l, r) = if split {
            ((t.left as usize).min(n), (t.right as usize).min(n))
        } else {
            (n, n)
        };
        ok &= !split | ((parent[l] == i as u32) & (parent[r] == i as u32));
        splits[n_splits.min(n - 1)] = i as u32;
        leaves[n_leaves.min(n - 1)] = i as u32;
        n_splits += usize::from(split);
        n_leaves += usize::from(!split);
        let hil = split & (temp[l.min(n - 1)].weight >= temp[r.min(n - 1)].weight);
        let heavy = select_unpredictable(hil, l, r);
        let light = select_unpredictable(hil, r, l);
        let at_heavy = at.wrapping_add(1);
        let at_light = at_heavy.wrapping_add(size[heavy]);
        position[i] = at;
        position[heavy] = at_heavy;
        position[light] = at_light;
        heavy_left[i] = hil;
        let stored = position[(i + 1).min(n)];
        at = select_unpredictable(
            heavy == i + 1,
            at_heavy,
            select_unpredictable(light == i + 1, at_light, stored),
        );
    }
    s.splits.truncate(n_splits);
    s.leaves.truncate(n_leaves);
    ok && 2 * n_splits + 1 == n
}

/// Positions by a depth-first search from `root_idx`, heavy child first, for trees
/// [`validate_tree`] accepted.
fn search_positions(temp: &[TempNode], root_idx: usize, calibrated: bool, s: &mut OrderScratch) {
    let total = temp.len();
    s.visit_order.clear();
    s.heavy_left.clear();
    s.heavy_left.resize(total, false);
    s.position.clear();
    s.position.resize(total, 0);
    s.stack.clear();
    s.stack.push(root_idx);

    while let Some(old_idx) = s.stack.pop() {
        s.visit_order.push(old_idx);
        let tn = &temp[old_idx];
        if tn.left == NONE {
            continue;
        }
        let (l, r) = (tn.left as usize, tn.right as usize);
        if calibrated_heavy_left(temp, &s.hits, calibrated, l, r) {
            s.heavy_left[old_idx] = true;
            s.stack.push(r);
            s.stack.push(l);
        } else {
            s.stack.push(l);
            s.stack.push(r);
        }
    }
    s.splits.clear();
    s.leaves.clear();
    for (new_idx, &old_idx) in s.visit_order.iter().enumerate() {
        s.position[old_idx] = new_idx as u32;
        if temp[old_idx].left == NONE {
            s.leaves.push(old_idx as u32);
        } else {
            s.splits.push(old_idx as u32);
        }
    }
}

/// The heavy child's share of its parent's training weight, `heavy / (heavy +
/// light)`, in 1/65535ths; one half when neither child has weight.
///
/// The weights are finite and not negative, but their sum can overflow, when each is
/// at least 2^970, half the last unit of `f64::MAX`; then both are halved, exactly at
/// that size, so that the share stays near what it is rather than 0. A finite sum is
/// divided as it is.
fn heavy_share(heavy: f64, light: f64) -> u16 {
    let (mut heavy, mut total) = (heavy, heavy + light);
    if total.is_infinite() {
        let (half, light) = (heavy * 0.5, light * 0.5);
        (heavy, total) = (half, half + light);
    }
    let share = if total > 0.0 { heavy / total } else { 0.5 };
    (share.clamp(0.0, 1.0) * f64::from(u16::MAX)).round() as u16
}

/// The layout appends a dummy node, and with byte-offset links the dummy's heavy
/// child's offset, one node past it, is 32-bit too ([`MAX_NODES`]): `existing` nodes
/// and `new` ones stay below [`MAX_NODES`], 2^28 - 1, a node pool below 4 GiB, on
/// every target.
pub(crate) fn check_node_total(existing: usize, new: usize) -> Result<(), LoadError> {
    if existing.checked_add(new).is_none_or(|n| n >= MAX_NODES) {
        return Err(LoadError::Limit(format!(
            "more than {} nodes: the node pool stays below 4 GiB",
            MAX_NODES - 1
        )));
    }
    Ok(())
}

/// Validate topology iteratively before the layout or the full walk sees it.
fn validate_tree(
    nodes: &[TempNode],
    root: usize,
    scratch: &mut OrderScratch,
) -> Result<(), LoadError> {
    // Children are u32 indices with NONE for a leaf; the node pool's bound in
    // order_tree keeps every tree below it.
    if nodes.is_empty() {
        return Err(LoadError::MalformedModel("a tree has no nodes".into()));
    }
    let visited = &mut scratch.validation_seen;
    visited.clear();
    visited.resize(nodes.len(), false);
    let order = &mut scratch.visit_order;
    order.clear();
    let stack = &mut scratch.validation_stack;
    stack.clear();
    stack.push(root);
    let mut count = 0;
    while let Some(i) = stack.pop() {
        if i >= nodes.len() {
            return Err(LoadError::MalformedModel(format!(
                "child/root index {i} out of range"
            )));
        }
        if visited[i] {
            return Err(LoadError::MalformedModel(format!(
                "node {i}: cycle or shared child"
            )));
        }
        visited[i] = true;
        order.push(i);
        count += 1;
        let n = &nodes[i];
        if n.left == NONE && n.right == NONE {
            continue;
        }
        if n.left == NONE || n.right == NONE {
            return Err(LoadError::MalformedModel(format!(
                "node {i}: invalid children {}, {}",
                n.left, n.right
            )));
        }
        stack.push(n.right as usize);
        stack.push(n.left as usize);
    }
    if count != nodes.len() {
        return Err(LoadError::MalformedModel(format!(
            "{} unreachable nodes",
            nodes.len() - count
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_fingerprints_are_keyed_per_load() {
        let (a, b) = (ListIntern::default(), ListIntern::default());
        let list = [40, 41, 42];
        assert_ne!(a.hasher().hash_one(list), b.hasher().hash_one(list));
    }

    /// Weights whose sum overflows keep their share; finite sums round as before.
    #[test]
    fn heavy_shares_of_weights_near_f64_max() {
        assert_eq!(heavy_share(f64::MAX, f64::MAX), 32_768);
        assert_eq!(heavy_share(f64::MAX, f64::MAX / 2.0), 43_690);
        assert_eq!(heavy_share(f64::MAX, 2f64.powi(970)), u16::MAX);
        assert_eq!(heavy_share(f64::MAX, 0.0), u16::MAX);
        assert_eq!(heavy_share(3.0, 1.0), 49_151);
        assert_eq!(heavy_share(0.0, 0.0), 32_768);
    }

    /// A hash match alone never shares a different list's offset.
    #[test]
    fn a_hash_match_checks_the_pool_list() {
        let list = [40, 41, 42];
        let mut decoded = Decoded::default();
        decoded.categories.extend([2, 40, 41]);
        let mut intern = ListIntern::default();
        intern.insert(intern.hasher().hash_one(list.as_slice()), 0);
        let config = WalkerConfig::builder(1)
            .max_group_width(1)
            .varying([])
            .build()
            .unwrap();
        let mut ctx = ParseContext {
            decoded: &mut decoded,
            list_intern: Some(&mut intern),
            config: &config,
            threshold_type: ThresholdType::F64,
            calibration: None,
            bounds: Vec::new(),
            list: Vec::new(),
        };
        let (offset, inline) = encode_categories(list, &mut ctx).unwrap();
        assert!(!inline);
        assert_ne!(offset as u32, 0);
        assert_eq!(
            crate::model::category_list(&ctx.decoded.categories, offset as u32),
            list
        );
    }

    /// The node total's bound, without building 268 million nodes: 2^28 - 2, and the
    /// dummy.
    #[test]
    fn node_totals_stop_below_2_pow_28() {
        let max = (1 << 28) - 2;
        assert!(check_node_total(max - 10, 10).is_ok());
        assert!(check_node_total(32_000_001, 1).is_ok());
        assert!(matches!(check_node_total(max, 1), Err(LoadError::Limit(_))));
        assert!(matches!(
            check_node_total(u32::MAX as usize - 1, 0),
            Err(LoadError::Limit(_))
        ));
        assert!(matches!(
            check_node_total(usize::MAX, 1),
            Err(LoadError::Limit(_))
        ));
    }
}
