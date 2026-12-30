//! What errors and bits are worth.

use super::bins::BIT;
use super::quant::{chroma_qp, Quantizer};

/// The arithmetic for blocks with one quantizer.
///
/// An encoder wants the least error for a number of bits. With a price for each
/// bit in units of squared error, `lambda`, that becomes the least sum of the
/// two (Sullivan and Wiegand, "Rate-distortion optimization for video
/// compression", 1998). Costs here are in parts of a bit, so that they are
/// whole numbers.
#[derive(Debug, Clone, Copy)]
pub(super) struct Price {
    pub(super) luma: Quantizer,
    pub(super) chroma: Quantizer,
    /// Squared error that is worth a bit, in luma and in chroma.
    pub(super) lambda: f32,
    pub(super) chroma_lambda: f32,
    /// Parts of a bit for a squared error of 1, times 2^16.
    weight: u64,
    chroma_weight: u64,
    /// Absolute error that is worth a bit, times 2^8.
    root: u64,
}

impl Price {
    /// `scale` is how many times as much a bit is worth as `2^(qp / 3)` errors
    /// at quantizer 12, where a step of the quantizer is 2.5.
    pub(super) fn new(qp: u8, scale: f64) -> Self {
        let lambda = scale * ((f64::from(qp) - 12.0) / 3.0).exp2();
        // The quantizer of chroma grows slower than that of luma. Its errors
        // count as much more, so that both have the same balance.
        let finer = ((f64::from(qp) - f64::from(chroma_qp(qp))) / 3.0).exp2();
        let weight = f64::from(BIT) * 65536.0 / lambda;
        Price {
            luma: Quantizer::new(qp),
            chroma: Quantizer::new(chroma_qp(qp)),
            lambda: lambda as f32,
            chroma_lambda: (lambda / finer) as f32,
            weight: weight as u64,
            chroma_weight: (weight * finer) as u64,
            root: (lambda.sqrt() * 256.0) as u64,
        }
    }

    pub(super) fn quantizer(&self, component: usize) -> Quantizer {
        if component == 0 { self.luma } else { self.chroma }
    }

    pub(super) fn lambda_of(&self, component: usize) -> f32 {
        if component == 0 { self.lambda } else { self.chroma_lambda }
    }

    /// The cost of squared errors in a component, in parts of a bit.
    #[inline(always)]
    pub(super) fn errors(&self, component: usize, squares: u32) -> u64 {
        let weight = if component == 0 { self.weight } else { self.chroma_weight };
        (u64::from(squares) * weight) >> 16
    }

    /// Transformed differences and bits together, in units of the differences.
    #[inline(always)]
    pub(super) fn rough(&self, differences: u32, bits: u32) -> u32 {
        differences + ((u64::from(bits) * self.root) >> 16) as u32
    }
}
