//! The forward MDCT, the transpose of the decoder's (RFC 6716, section 4.3.7):
//! it uses the same window and cosine transform.

use crate::avx2::{self, Kernel};
use crate::codec::opus::celt::mdct::{cosine_transform, HALF, MAX_BLOCK, OVERLAP, WINDOW};

/// The spectrum of one frame, in one block or in as many as there can be, whose
/// coefficients take turns. `samples` are the frame's new samples after the 120
/// that overlap the one before.
pub(super) fn forward(samples: &[f32], out: &mut [f32], blocks: usize) {
    avx2::run(Fold { samples, window: &WINDOW, blocks, out });
    let block = out.len() / blocks;
    cosine_transform(out, blocks, 2.0 / block as f32);
}

/// Folds the 2M windowed samples of each block to M.
struct Fold<'a> {
    samples: &'a [f32],
    window: &'a [f32; OVERLAP],
    blocks: usize,
    out: &'a mut [f32],
}

impl Kernel for Fold<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Fold { samples, window, blocks, out } = self;
        let block = out.len() / blocks;
        if blocks == 1 {
            fold(samples, window, out);
            return;
        }
        let mut folded = [0.0f32; MAX_BLOCK];
        let folded = &mut folded[..out.len()];
        for (samples, folded) in samples.windows(block + OVERLAP).step_by(block).zip(folded.chunks_exact_mut(block)) {
            fold(samples, window, folded);
        }
        for (k, out) in out.chunks_exact_mut(blocks).enumerate() {
            for (out, folded) in out.iter_mut().zip(folded.chunks_exact(block)) {
                *out = folded[k];
            }
        }
    }
}

/// The block's flat parts of the window leave its first 60 and last 60 folded
/// values as the only sums.
#[inline(always)]
fn fold(samples: &[f32], window: &[f32; OVERLAP], folded: &mut [f32]) {
    let block = folded.len();
    let (rising, falling) = window.split_at(HALF);
    let (first, rest) = samples.split_at(HALF);
    let (second, rest) = rest.split_at(HALF);
    let (middle, rest) = rest.split_at(block - OVERLAP);
    let (third, fourth) = rest.split_at(HALF);
    let (start, folded) = folded.split_at_mut(HALF);
    let (flat, end) = folded.split_at_mut(block - OVERLAP);
    let near = third.iter().rev().zip(falling);
    let far = fourth.iter().zip(rising.iter().rev());
    for ((value, (near, more)), (far, less)) in start.iter_mut().zip(near).zip(far) {
        *value = -more * near - less * far;
    }
    for (value, &sample) in flat.iter_mut().rev().zip(middle) {
        *value = -sample;
    }
    let far = first.iter().zip(rising);
    let near = second.iter().rev().zip(falling.iter().rev());
    for ((value, (far, less)), (near, more)) in end.iter_mut().zip(far).zip(near) {
        *value = less * far - more * near;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::opus::celt::mdct::inverse;

    #[test]
    fn the_decoder_undoes_it() {
        let mut seed = 1u32;
        let samples: Vec<f32> = (0..5 * 960 + OVERLAP)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed as i32 >> 16) as f32 / 32768.0
            })
            .collect();
        // Frames of changing sizes, some in short blocks.
        let mut at = 0;
        let mut tail = [0.0; OVERLAP];
        for (size, blocks) in [(960, 1), (960, 8), (480, 1), (240, 1), (120, 1), (240, 2), (480, 4), (960, 1)] {
            let mut spectrum = vec![0.0; size];
            let mut out = vec![0.0; size];
            forward(&samples[at..at + size + OVERLAP], &mut spectrum, blocks);
            inverse(&spectrum, blocks, &mut out, &mut tail);
            let skip = if at == 0 { OVERLAP } else { 0 };
            for (i, value) in out.iter().enumerate().skip(skip) {
                let error = (value - samples[at + i]).abs();
                assert!(error < 1e-5, "{size} {blocks} {i}: {value}");
            }
            at += size;
        }
    }
}
