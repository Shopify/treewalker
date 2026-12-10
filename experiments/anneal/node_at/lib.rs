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
