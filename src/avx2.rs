//! Ordinary code, compiled a second time for processors with AVX2.
//!
//! A program for any 64-bit PC may use registers of 16 bytes only. Nearly all
//! PCs since 2013 have AVX2, with registers of 32 bytes, but a program that
//! uses it without asking stops on the others. So the busiest loops are
//! compiled twice, and [`run`] picks one when the program runs.
//!
//! This is the only file with `unsafe` in it, and calling the second version is
//! the only thing it is used for. `Cargo.toml` rejects it everywhere else, and
//! `tests/unsafe_rule.rs` makes sure that nobody switches that off. The loops
//! themselves are checked Rust in both versions.
//!
//! # Using it
//!
//! Put the arguments of a function into a struct and its body into
//! [`Kernel::run`]:
//!
//! ```
//! use lite_encoder::avx2::{self, Kernel};
//!
//! struct Mean<'a> {
//!     out: &'a mut [u8],
//!     a: &'a [u8],
//!     b: &'a [u8],
//! }
//!
//! impl Kernel for Mean<'_> {
//!     type Output = ();
//!
//!     #[inline(always)]
//!     fn run(self) {
//!         for ((out, &a), &b) in self.out.iter_mut().zip(self.a).zip(self.b) {
//!             *out = ((u16::from(a) + u16::from(b) + 1) >> 1) as u8;
//!         }
//!     }
//! }
//!
//! let mut out = [0; 3];
//! avx2::run(Mean { out: &mut out, a: &[1, 2, 3], b: &[3, 5, 7] });
//! assert_eq!(out, [2, 4, 5]);
//! ```
//!
//! - `run`, and every function it calls in a loop, need `#[inline(always)]`.
//!   What is not inlined is compiled once, for 16 bytes, however it is called.
//! - A call of [`run`] is never inlined and costs some nanoseconds. Put whole
//!   blocks or rows behind it, not single small steps.
//! - One kernel for one job. In a function with several ways through it the
//!   compiler gave up on vector instructions for some of them (H.265, combining
//!   two predictions). A constant parameter gives each way its own function.
//! - If a loop is not turned into vector instructions, copy its *inputs* for some
//!   16 values into local arrays first. Do not collect the results in one: written
//!   in parts and read back whole, they make the processor wait.
//! - Measure time, with the second version on and off. A count of instructions
//!   shows neither of these.
//! - Both versions give the same results, floating point included: the compiler
//!   never fuses or reorders operations by itself. A test can compare them:
//!   `kernel.run()` is the version for 16 bytes, `avx2::run(kernel)` the other.
//! - `LITE_ENCODER_AVX2=off` in the environment switches the second version off,
//!   to compare whole programs.

#![allow(unsafe_code)]

/// Something to compute that is worth compiling twice.
pub trait Kernel {
    type Output;

    /// Has to be `#[inline(always)]`, see [the module](self).
    fn run(self) -> Self::Output;
}

/// Runs `kernel` with registers of 32 bytes if this processor has them.
#[inline]
pub fn run<K: Kernel>(kernel: K) -> K::Output {
    #[cfg(target_arch = "x86_64")]
    if available() {
        // SAFETY: `with_avx2` is ordinary code that needs a processor with
        // AVX2. `available` has just said that this is one.
        return unsafe { with_avx2(kernel) };
    }
    plain(kernel)
}

/// A function of its own, as the other version has to be. So what the compiler
/// makes of a loop never depends on the code around the call.
#[inline(never)]
fn plain<K: Kernel>(kernel: K) -> K::Output {
    kernel.run()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn with_avx2<K: Kernel>(kernel: K) -> K::Output {
    kernel.run()
}

/// Whether [`run`] uses AVX2. The answer never changes while a program runs.
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn available() -> bool {
    use std::sync::LazyLock;

    static AVAILABLE: LazyLock<bool> = LazyLock::new(|| {
        let off = std::env::var_os("LITE_ENCODER_AVX2").is_some_and(|value| value == "off");
        std::arch::is_x86_feature_detected!("avx2") && !off
    });
    *AVAILABLE
}

/// Whether [`run`] uses AVX2, which only 64-bit PCs have.
#[cfg(not(target_arch = "x86_64"))]
pub fn available() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Weigh<'a> {
        out: &'a mut [u8],
        samples: &'a [u8],
        weight: i16,
    }

    impl Kernel for Weigh<'_> {
        type Output = usize;

        #[inline(always)]
        fn run(self) -> usize {
            for (out, &sample) in self.out.iter_mut().zip(self.samples) {
                *out = ((i16::from(sample) * self.weight + 32) >> 6).clamp(0, 255) as u8;
            }
            self.out.len()
        }
    }

    /// Lengths around the size of both kinds of registers.
    #[test]
    fn both_versions_give_the_same() {
        let samples: Vec<u8> = (0..200u32).map(|i| (i * 37 % 256) as u8).collect();
        for length in [0, 1, 15, 16, 17, 31, 32, 33, 64, 200] {
            for weight in [-64, 0, 1, 63, 64, 100, 127] {
                let samples = &samples[..length];
                let (mut plain, mut wide) = (vec![0; length], vec![0; length]);
                assert_eq!(Weigh { out: &mut plain, samples, weight }.run(), length);
                assert_eq!(run(Weigh { out: &mut wide, samples, weight }), length);
                assert_eq!(plain, wide, "{length} samples, weight {weight}");
            }
        }
    }

    struct Fail;

    impl Kernel for Fail {
        type Output = ();

        #[inline(always)]
        fn run(self) {
            panic!("as in any other code");
        }
    }

    #[test]
    fn a_panic_passes_through() {
        assert!(std::panic::catch_unwind(|| run(Fail)).is_err());
    }
}
