//! The forward filter bank: the modified discrete cosine transform (MDCT)
//! behind the four window sequences and the two window shapes, the mirror
//! image of the decoder's `filterbank`, and the plain spectrum the ear model
//! works from.
//!
//! The MDCT is folded into a type IV discrete cosine transform of half its
//! length, and that is computed through a complex FFT of a quarter of its
//! length.

use std::f64::consts::PI;
use std::sync::OnceLock;

use crate::codec::aac::decoder::filterbank::{kbd_half, sine_half, WindowSequence};
use crate::codec::sound_coding::fft::Fft;

/// Samples one frame moves on by, and spectral lines in it.
pub(crate) const FRAME: usize = 1024;
/// Lines of one short window.
pub(crate) const SHORT: usize = 128;
/// Full scale of the spectral values, against samples of ±1.0.
const FULL_SCALE: f32 = 32768.0;

/// The forward MDCT of one window length.
struct Mdct {
    /// Spectral lines: 1024 or 128. It takes twice as many samples.
    lines: usize,
    /// `cos` and `sin` of `-pi (8m + 1) / (8 lines)`, a rotation applied
    /// before and after the FFT.
    rotation: [Vec<f32>; 2],
    fft: Fft,
}

impl Mdct {
    fn new(lines: usize) -> Mdct {
        let angle = |m: usize| -PI * (8 * m + 1) as f64 / (8 * lines) as f64;
        Mdct {
            lines,
            rotation: [
                (0..lines / 2).map(|m| angle(m).cos() as f32).collect(),
                (0..lines / 2).map(|m| angle(m).sin() as f32).collect(),
            ],
            fft: Fft::new(lines / 2),
        }
    }

    /// `X[k] = 2 sum_n z[n] cos(2 pi / N (n + n0) (k + 1/2))` with
    /// `n0 = (N/2 + 1) / 2`, for the windowed samples `z`.
    fn transform(&self, z: &[f32], out: &mut [f32], work: &mut Work) {
        let lines = self.lines;
        let half = lines / 2;
        let (first, second) = z[..2 * lines].split_at(lines);
        let (a, b) = first.split_at(half);
        let (c, d) = second.split_at(half);
        let (low, high) = work.folded[..lines].split_at_mut(half);
        for ((out, c), d) in low.iter_mut().zip(c.iter().rev()).zip(d) {
            *out = -c - d;
        }
        for ((out, a), b) in high.iter_mut().zip(a).zip(b.iter().rev()) {
            *out = a - b;
        }
        let (re, im) = (&mut work.re[..half], &mut work.im[..half]);
        let [cos, sin] = &self.rotation;
        // Every other value from the front, and the rest from the back.
        let pairs = work.folded[..lines].as_chunks::<2>().0;
        let ends = pairs.iter().zip(pairs.iter().rev());
        for ((re, im), ((front, back), (c, s))) in re.iter_mut().zip(im.iter_mut()).zip(ends.zip(cos.iter().zip(sin))) {
            *re = front[0] * c - back[1] * s;
            *im = front[0] * s + back[1] * c;
        }
        self.fft.forward(re, im);
        let turned = re.iter().zip(im.iter()).zip(cos.iter().zip(sin));
        for ((out, ((re, im), (c, s))), ((re_back, im_back), (c_back, s_back))) in
            out[..lines].as_chunks_mut::<2>().0.iter_mut().zip(turned.clone()).zip(turned.rev())
        {
            *out = [2.0 * (re * c - im * s), -2.0 * (re_back * s_back + im_back * c_back)];
        }
    }
}

/// Buffers the transforms write into, kept so that no frame allocates.
pub(crate) struct Work {
    windowed: Vec<f32>,
    folded: Vec<f32>,
    pub re: Vec<f32>,
    pub im: Vec<f32>,
}

impl Work {
    pub(crate) fn new() -> Work {
        Work {
            windowed: vec![0.0; 2 * FRAME],
            folded: vec![0.0; FRAME],
            re: vec![0.0; 2 * FRAME],
            im: vec![0.0; 2 * FRAME],
        }
    }
}

struct Shared {
    long: Mdct,
    short: Mdct,
    /// Rising halves, indexed by `window_shape`: 0 sine, 1 KBD.
    long_windows: [Vec<f32>; 2],
    short_windows: [Vec<f32>; 2],
}

fn shared() -> &'static Shared {
    static SHARED: OnceLock<Shared> = OnceLock::new();
    SHARED.get_or_init(|| Shared {
        long: Mdct::new(FRAME),
        short: Mdct::new(SHORT),
        long_windows: [sine_half(2 * FRAME), kbd_half(2 * FRAME, 4.0)],
        short_windows: [sine_half(2 * SHORT), kbd_half(2 * SHORT, 6.0)],
    })
}

/// The first sample of short window `w` within its frame's 2048.
pub(crate) fn short_window_start(w: usize) -> usize {
    448 + w * SHORT
}

/// The 1024 spectral values of one frame from its 2048 samples, the first
/// half of which the frame before also covered. `before` and `now` say
/// whether the last frame and this one have the KBD shape. Eight short
/// windows give their 128 values each one after the other.
pub(crate) fn analyse(
    samples: &[f32],
    sequence: WindowSequence,
    before: bool,
    now: bool,
    out: &mut [f32],
    work: &mut Work,
) {
    let tables = shared();
    let samples = &samples[..2 * FRAME];
    let long_before = &tables.long_windows[usize::from(before)];
    let long_now = &tables.long_windows[usize::from(now)];
    let short_before = &tables.short_windows[usize::from(before)];
    let short_now = &tables.short_windows[usize::from(now)];
    let mut windowed = std::mem::take(&mut work.windowed);
    if sequence == WindowSequence::EightShort {
        for w in 0..8 {
            let start = short_window_start(w);
            let input = &samples[start..start + 2 * SHORT];
            let rising = if w == 0 { short_before } else { short_now };
            for n in 0..SHORT {
                windowed[n] = input[n] * rising[n] * FULL_SCALE;
                windowed[SHORT + n] = input[SHORT + n] * short_now[SHORT - 1 - n] * FULL_SCALE;
            }
            tables.short.transform(&windowed, &mut out[w * SHORT..(w + 1) * SHORT], work);
        }
    } else {
        let (left, right) = windowed.split_at_mut(FRAME);
        let (left_in, right_in) = samples.split_at(FRAME);
        if sequence == WindowSequence::LongStop {
            left[..448].fill(0.0);
            for n in 0..SHORT {
                left[448 + n] = left_in[448 + n] * short_before[n] * FULL_SCALE;
            }
            for n in 576..FRAME {
                left[n] = left_in[n] * FULL_SCALE;
            }
        } else {
            for ((out, &x), &w) in left.iter_mut().zip(left_in).zip(long_before) {
                *out = x * w * FULL_SCALE;
            }
        }
        if sequence == WindowSequence::LongStart {
            for n in 0..448 {
                right[n] = right_in[n] * FULL_SCALE;
            }
            for n in 0..SHORT {
                right[448 + n] = right_in[448 + n] * short_now[SHORT - 1 - n] * FULL_SCALE;
            }
            right[576..].fill(0.0);
        } else {
            for ((out, &x), &w) in right.iter_mut().zip(right_in).zip(long_now.iter().rev()) {
                *out = x * w * FULL_SCALE;
            }
        }
        tables.long.transform(&windowed, out, work);
    }
    work.windowed = windowed;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::aac::decoder::filterbank::ChannelFilter;

    fn noise(count: usize) -> Vec<f32> {
        let mut state = 7u32;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                state as i32 as f32 / 2f32.powi(31)
            })
            .collect()
    }

    #[test]
    fn mdct_matches_the_definition() {
        for lines in [SHORT, FRAME] {
            let z = noise(2 * lines);
            let mut out = vec![0f32; lines];
            Mdct::new(lines).transform(&z, &mut out, &mut Work::new());
            let n0 = (lines + 1) as f64 / 2.0;
            for k in [0, 1, 17, lines / 2, lines - 1] {
                let want: f64 = z
                    .iter()
                    .enumerate()
                    .map(|(n, &v)| {
                        let phase = PI / lines as f64 * (n as f64 + n0) * (k as f64 + 0.5);
                        2.0 * f64::from(v) * phase.cos()
                    })
                    .sum();
                assert!((want - f64::from(out[k])).abs() < 2e-4, "{k}: {want} {}", out[k]);
            }
        }
    }

    /// Every pair of window sequences the format allows after each other,
    /// with every pair of shapes: our analysis and the decoder's synthesis
    /// give the input back.
    #[test]
    fn the_decoder_undoes_the_analysis() {
        use WindowSequence::*;
        let pairs = [
            (OnlyLong, OnlyLong),
            (OnlyLong, LongStart),
            (LongStart, EightShort),
            (EightShort, EightShort),
            (EightShort, LongStop),
            (LongStop, OnlyLong),
            (LongStop, LongStart),
        ];
        let input = noise(3 * FRAME);
        let mut work = Work::new();
        for (first, second) in pairs {
            for shapes in 0..8 {
                let [before, one, two] = [shapes & 4 != 0, shapes & 2 != 0, shapes & 1 != 0];
                let mut filter = ChannelFilter::new();
                let mut out = vec![0f32; FRAME];
                let mut spectrum = vec![0f32; FRAME];
                // Sets the shape the first frame's left half follows.
                filter.synthesise(OnlyLong, before, &spectrum, &mut out);
                analyse(&input, first, before, one, &mut spectrum, &mut work);
                filter.synthesise(first, one, &spectrum, &mut out);
                analyse(&input[FRAME..], second, one, two, &mut spectrum, &mut work);
                filter.synthesise(second, two, &spectrum, &mut out);
                for (n, (got, want)) in out.iter().zip(&input[FRAME..]).enumerate() {
                    assert!(
                        (got - want).abs() < 2e-6,
                        "{first:?} {second:?} {shapes} sample {n}: {got} {want}"
                    );
                }
            }
        }
    }
}
