//! Row masks: bit `r` is set when row `r` of the group is active.
//!
//! `u32` and `u64` masks are carried by value, [`Wide`] masks of 128, 256, 512 and
//! 1,024 bits by reference into an arena, and [`rows`] masks of a runtime number of
//! 128-bit units likewise. Wide operations use NEON on AArch64,
//! SSE2 on x86-64 (AVX2 when the build enables it) and plain words on other targets.
//! The plain-word version is the reference the tests check the others against.

#[cfg(target_arch = "aarch64")]
#[cfg_attr(kani, allow(dead_code))]
mod neon;
mod ops;
#[cfg(kani)]
mod proofs;
pub mod rows;
#[cfg(any(test, kani, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
mod scalar;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
#[cfg_attr(kani, allow(dead_code))]
mod x86;

#[cfg(all(target_arch = "aarch64", not(kani)))]
use neon as simd;
#[cfg(any(kani, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
use scalar as simd;
#[cfg(all(target_arch = "x86_64", not(kani)))]
use x86 as simd;

pub use ops::{Mask, Wide};
