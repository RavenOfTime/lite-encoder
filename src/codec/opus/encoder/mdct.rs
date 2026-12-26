//! The forward MDCT, the transpose of the decoder's (RFC 6716, section 4.3.7):
//! it uses the same window, FFT and turns.

use crate::codec::opus::celt::mdct::{Complex, Workspace, MAX_BLOCK, OVERLAP, TRANSFORMS, WINDOW};

/// The spectrum of one block. `samples` are its M new samples after the 120 that
/// overlap the block before. The coefficients go to every `step`th place of `out`.
pub(super) fn forward(work: &mut Workspace, samples: &[f32], out: &mut [f32], step: usize) {
    const HALF: usize = OVERLAP / 2;
    let block = samples.len() - OVERLAP;
    let window = &*WINDOW;

    // Fold the 2M windowed samples to M. The block's flat parts of the window
    // leave its first 60 and last 60 folded values as the only sums.
    let mut buffer = [0.0f32; MAX_BLOCK];
    let folded = &mut buffer[..block];
    for i in 0..HALF {
        let mirror = OVERLAP - 1 - i;
        folded[block - HALF + i] = window[i] * samples[i] - window[mirror] * samples[mirror];
        let (inner, outer) = (samples[block + HALF - 1 - i], samples[block + HALF + i]);
        folded[i] = -window[HALF + i] * inner - window[HALF - 1 - i] * outer;
    }
    let middle = folded[HALF..block - HALF].iter_mut().rev();
    for (value, &sample) in middle.zip(&samples[OVERLAP..block]) {
        *value = -sample;
    }

    // A type IV cosine transform is its own inverse, up to its scale.
    let points = block / 2;
    let transform = &TRANSFORMS[(block / OVERLAP).trailing_zeros() as usize];
    let [first, second] = &mut work.0;
    let (first, second) = (&mut first[..points], &mut second[..points]);
    for (n, (value, &turn)) in first.iter_mut().zip(&transform.turns).enumerate() {
        *value = Complex {
            re: folded[2 * n],
            im: folded[block - 1 - 2 * n],
        }
        .mul(turn);
    }
    let spectrum = transform.fft(first, second);
    let scale = 2.0 / block as f32;
    for (n, (&value, &turn)) in spectrum.iter().zip(&transform.turns).enumerate() {
        let value = value.mul(turn);
        out[2 * n * step] = scale * value.re;
        out[(block - 1 - 2 * n) * step] = -scale * value.im;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::opus::celt::mdct::inverse;

    #[test]
    fn the_decoder_undoes_it() {
        let mut work = Workspace::new();
        let mut seed = 1u32;
        let samples: Vec<f32> = (0..4 * 960 + OVERLAP)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed as i32 >> 16) as f32 / 32768.0
            })
            .collect();
        // Blocks of changing sizes, short ones interleaved.
        let mut at = 0;
        let mut tail = [0.0; OVERLAP];
        for (block, step) in [(960, 1), (120, 8), (480, 1), (240, 1), (120, 2), (960, 1)] {
            let mut spectrum = vec![0.0; block * step];
            let mut out = vec![0.0; block * step];
            for i in 0..step {
                let from = at + i * block;
                let samples = &samples[from..from + block + OVERLAP];
                forward(&mut work, samples, &mut spectrum[i..], step);
            }
            for (i, out) in out.chunks_exact_mut(block).enumerate() {
                inverse(&mut work, &spectrum[i..], step, out, &mut tail);
            }
            let skip = if at == 0 { OVERLAP } else { 0 };
            for (i, value) in out.iter().enumerate().skip(skip) {
                let error = (value - samples[at + i]).abs();
                assert!(error < 1e-5, "{block} {i}: {value}");
            }
            at += block * step;
        }
    }
}
