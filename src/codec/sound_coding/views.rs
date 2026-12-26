//! What the ear gets to hear of one or two channels: power spectra through a
//! Hann window.

use super::fft::Fft;
use crate::avx2::{self, Kernel};

/// Most lines of a spectrum.
const MOST_LINES: usize = 1024;
/// Lines worked on at a time; every spectrum has a multiple of it.
const EIGHT: usize = 8;

/// A Hann window of `length` samples. It scales them so that the spectrum of a
/// full-scale sine is as large as in 16-bit samples.
pub(crate) fn hann(length: usize) -> Vec<f32> {
    let step = 2.0 * std::f64::consts::PI / length as f64;
    (0..length).map(|n| ((0.5 - 0.5 * (step * (n as f64 + 0.5)).cos()) * 32768.0) as f32).collect()
}

/// The views the ear has of a pair: left, right, their mean and half their
/// difference. A single channel is only the first.
pub(crate) type Views = [[f32; MOST_LINES]; 4];

/// The power spectra of one or two channels through one complex transform:
/// the second channel rides as the imaginary part. `work` has room for the
/// real and the imaginary parts.
pub(crate) fn spectra(fft: &Fft, window: &[f32], first: &[f32], second: Option<&[f32]>, out: &mut Views, work: (&mut [f32], &mut [f32])) {
    let length = window.len();
    let (re, im) = (&mut work.0[..length], &mut work.1[..length]);
    for ((r, x), w) in re.iter_mut().zip(first).zip(window) {
        *r = x * w;
    }
    match second {
        Some(second) => {
            for ((i, x), w) in im.iter_mut().zip(second).zip(window) {
                *i = x * w;
            }
        }
        None => im.fill(0.0),
    }
    fft.forward(re, im);
    avx2::run(Split { re, im, out, single: second.is_none() });
}

/// Takes the spectrum of `first + i second` apart into the views' power.
struct Split<'a> {
    re: &'a [f32],
    im: &'a [f32],
    out: &'a mut Views,
    single: bool,
}

impl Kernel for Split<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Split { re, im, out: [l, r, m, s], single } = self;
        let lines = re.len() / 2;
        if single {
            for (out, (re, im)) in l[..lines].iter_mut().zip(re.iter().zip(im.iter())) {
                *out = re * re + im * im;
            }
            return;
        }
        // The value at the negative frequency tells the two apart. That of line
        // 0 is itself, the others count down from the end.
        let below = |x: &[f32], at: usize| -> [f32; EIGHT] {
            if at == 0 {
                return std::array::from_fn(|i| x[(2 * lines - i) % (2 * lines)]);
            }
            let last = &x[2 * lines - at + 1 - EIGHT..][..EIGHT];
            std::array::from_fn(|i| last[EIGHT - 1 - i])
        };
        let [l, r, m, s] = [l, r, m, s].map(|view| view[..lines].as_chunks_mut::<EIGHT>().0);
        for (at, (((l, r), m), s)) in l.iter_mut().zip(r).zip(m).zip(s).enumerate() {
            let at = at * EIGHT;
            let (a, b) = (&re[at..at + EIGHT], &im[at..at + EIGHT]);
            let (c, d) = (below(re, at), below(im, at));
            let mut power = [[0.0; EIGHT]; 4];
            for i in 0..EIGHT {
                let (lr, li) = ((a[i] + c[i]) * 0.5, (b[i] - d[i]) * 0.5);
                let (rr, ri) = ((b[i] + d[i]) * 0.5, (c[i] - a[i]) * 0.5);
                power[0][i] = lr * lr + li * li;
                power[1][i] = rr * rr + ri * ri;
                let (mr, mi) = ((lr + rr) * 0.5, (li + ri) * 0.5);
                let (sr, si) = ((lr - rr) * 0.5, (li - ri) * 0.5);
                power[2][i] = mr * mr + mi * mi;
                power[3][i] = sr * sr + si * si;
            }
            [*l, *r, *m, *s] = power;
        }
    }
}
