//! The filter bank that puts the bands of a channel together (clause C.3.6),
//! in floating point: 32 bands, or 64 for twice the sampling rate.
//!
//! Eight sample times are worked on at once, each step on all eight of them,
//! so that the compiler can use vector instructions for it.

use std::f64::consts::PI;
use std::sync::LazyLock;

use super::filter_64::SMOOTH_64;
use super::filters::{EXACT_32, SMOOTH_32};

/// One number for each of eight sample times.
type Lanes = [f32; 8];

/// Half of the smaller number of bands, which is the size of the largest Fourier
/// transform that is written out.
const HALF: usize = 16;

/// How many older times the filter reaches back to.
const REACH: usize = 15;

#[inline]
fn each(f: impl Fn(usize) -> f32) -> Lanes {
    std::array::from_fn(f)
}

/// The filter that a frame asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Filter {
    /// With what the bands of a perfect encoder give the sound exactly.
    Exact,
    Smooth,
}

/// Filter coefficients as the sums need them: by where in the output, then by
/// how many times back.
struct Window<const N: usize> {
    /// For the differences of the transform's output, at even distances.
    even: [[f32; 8]; N],
    /// For its sums, at odd ones.
    odd: [[f32; 8]; N],
}

/// From the first half of a filter. The second is the first one backwards, with
/// its sign changed.
fn window<const N: usize>(half: &[f64], scale: f64) -> Window<N> {
    let last = 2 * half.len() - 1;
    let at = |i: usize| if i < half.len() { half[i] } else { -half[last - i] };
    let part = |start: usize| {
        std::array::from_fn(|i| {
            std::array::from_fn(|m| (at(start + i + 2 * N * m) * scale) as f32)
        })
    };
    Window { even: part(0), odd: part(N) }
}

/// Samples have 24 bits and are to be brought to the range up to 1. The
/// standard leaves the other factor open; this one is where ffmpeg's output
/// and that for low frequencies have the same level.
const SCALE: f64 = std::f64::consts::SQRT_2 / 65536.0;

/// What a filter bank for `N` bands needs.
pub(super) struct Tables<const N: usize> {
    /// For the exact filter, and the smooth one.
    windows: [Window<N>; 2],
    /// Cosine and sine of the angles of the rotations in the transform.
    turns: [[f32; 2]; N],
}

impl<const N: usize> Tables<N> {
    fn new(exact: &[f64], smooth: &[f64]) -> Self {
        let turns = std::array::from_fn(|n| {
            let angle = PI * (8 * n + 1) as f64 / (8 * N) as f64;
            [angle.cos() as f32, angle.sin() as f32]
        });
        // The larger bank needs more, for the same level.
        let scale = SCALE * (N / 32) as f64;
        Tables { windows: [window(exact, scale), window(smooth, scale)], turns }
    }

    fn window(&self, filter: Filter) -> &Window<N> {
        &self.windows[usize::from(filter == Filter::Smooth)]
    }
}

pub(super) static FOR_32: LazyLock<Tables<32>> =
    LazyLock::new(|| Tables::new(&EXACT_32, &SMOOTH_32));
/// There is only one filter for 64 bands.
pub(super) static FOR_64: LazyLock<Tables<64>> =
    LazyLock::new(|| Tables::new(&SMOOTH_64, &SMOOTH_64));

/// The filter bank of one channel.
pub(super) struct Synthesis<const N: usize> {
    /// What the transform gave for each time. The first half has differences
    /// of two of its numbers, and the second one sums. The last eight times are
    /// the newest.
    rows: [[f32; REACH + 8]; N],
    /// The filter of the last call.
    before: Filter,
}

impl<const N: usize> Synthesis<N> {
    pub(super) fn new() -> Self {
        Synthesis { rows: [[0.0; REACH + 8]; N], before: Filter::Smooth }
    }

    /// Goes on as if all had been silent.
    pub(super) fn forget(&mut self) {
        self.rows = [[0.0; REACH + 8]; N];
    }

    /// Turns eight samples of each band into eight times `N` samples of sound.
    pub(super) fn run(
        &mut self,
        tables: &Tables<N>,
        bands: &[Lanes; N],
        filter: Filter,
        out: &mut [f32],
    ) {
        let numbers = transform(bands, &tables.turns);
        let (differences, sums) = self.rows.split_at_mut(N / 2);
        for i in 0..N / 2 {
            let (low, high) = (&numbers[i], &numbers[N - 1 - i]);
            let difference = &mut differences[i];
            difference.copy_within(8.., 0);
            for t in 0..8 {
                difference[REACH + t] = low[t] - high[t];
            }
            let sum = &mut sums[i];
            sum.copy_within(8.., 0);
            for t in 0..8 {
                sum[REACH + t] = -(low[t] + high[t]);
            }
        }
        let window = tables.window(filter);
        for i in 0..N {
            // The differences change their sign from one half to the other.
            let (row, sign) = if i < N / 2 { (i, 1.0) } else { (N - 1 - i, -1.0) };
            let (differences, sums) = (&differences[row], &sums[row]);
            let mut total = [0.0f32; 8];
            for m in 0..8 {
                let even = window.even[i][m] * sign;
                let odd = window.odd[i][m];
                let a: &[f32; 8] = differences[REACH - 2 * m..][..8].try_into().unwrap();
                let b: &[f32; 8] = sums[REACH - 1 - 2 * m..][..8].try_into().unwrap();
                for t in 0..8 {
                    total[t] += even * a[t] + odd * b[t];
                }
            }
            for t in 0..8 {
                out[N * t + i] = total[t];
            }
        }
        if self.before != filter {
            // The sums belong to the time before, and to its filter.
            let before = tables.window(self.before);
            for (i, out) in out.iter_mut().enumerate().take(N) {
                let sums = &sums[i.min(N - 1 - i)];
                let change = |m: usize| (before.odd[i][m] - window.odd[i][m]) * sums[REACH - 1 - 2 * m];
                *out += (0..8).map(change).sum::<f32>();
            }
            self.before = filter;
        }
    }
}

/// The cosine transform between `N` bands and `N` numbers, which is
/// `0.25 * sum(bands[n] * cos((2n + 1)(2k + 1)pi / 4N))` for each `k`. It takes
/// a Fourier transform of half the size, with a rotation before and after it.
fn transform<const N: usize>(bands: &[Lanes; N], turns: &[[f32; 2]; N]) -> [Lanes; N] {
    let mut re = [[0.0f32; 8]; N];
    let mut im = [[0.0f32; 8]; N];
    for n in 0..N / 2 {
        let (a, b, [c, s]) = (&bands[2 * n], &bands[N - 1 - 2 * n], turns[n]);
        re[n] = each(|t| a[t] * c + b[t] * s);
        im[n] = each(|t| b[t] * c - a[t] * s);
    }
    if N == 32 {
        fourier(re.first_chunk_mut().unwrap(), im.first_chunk_mut().unwrap());
    } else {
        fourier_32(&mut re, &mut im);
    }
    let mut out = [[0.0f32; 8]; N];
    for k in 0..N / 2 {
        let (a, b, [c, s]) = (&re[k], &im[k], turns[k]);
        out[2 * k] = each(|t| 0.25 * (a[t] * c + b[t] * s));
        out[N - 1 - 2 * k] = each(|t| 0.25 * (a[t] * s - b[t] * c));
    }
    out
}

/// The Fourier transform of the first 32 complex numbers, by two of half the
/// size over the even and the odd ones.
fn fourier_32(re: &mut [Lanes], im: &mut [Lanes]) {
    static TWIDDLES: LazyLock<[[f32; 2]; HALF]> = LazyLock::new(|| {
        std::array::from_fn(|k| {
            let angle = PI * k as f64 / 16.0;
            [angle.cos() as f32, -angle.sin() as f32]
        })
    });
    let mut parts: [[[Lanes; HALF]; 2]; 2] = std::array::from_fn(|odd| {
        [std::array::from_fn(|i| re[2 * i + odd]), std::array::from_fn(|i| im[2 * i + odd])]
    });
    for [re, im] in &mut parts {
        fourier(re, im);
    }
    let [[even_re, even_im], [odd_re, odd_im]] = &parts;
    for (k, &[c, s]) in TWIDDLES.iter().enumerate() {
        let turned_re = each(|t| odd_re[k][t] * c - odd_im[k][t] * s);
        let turned_im = each(|t| odd_re[k][t] * s + odd_im[k][t] * c);
        re[k] = each(|t| even_re[k][t] + turned_re[t]);
        im[k] = each(|t| even_im[k][t] + turned_im[t]);
        re[k + HALF] = each(|t| even_re[k][t] - turned_re[t]);
        im[k + HALF] = each(|t| even_im[k][t] - turned_im[t]);
    }
}

/// The Fourier transform of 16 complex numbers, in two rounds of four times
/// four.
fn fourier(re: &mut [Lanes; HALF], im: &mut [Lanes; HALF]) {
    const C1: f32 = 0.923_879_5;
    const S1: f32 = 0.382_683_43;
    const H: f32 = std::f32::consts::FRAC_1_SQRT_2;
    /// Cosine and minus sine of 2 pi m / 16.
    const TWIDDLES: [[f32; 2]; 10] = [
        [1.0, 0.0],
        [C1, -S1],
        [H, -H],
        [S1, -C1],
        [0.0, -1.0],
        [0.0, 0.0],
        [-H, -H],
        [0.0, 0.0],
        [0.0, 0.0],
        [-C1, S1],
    ];
    let mut a = [[0.0f32; 8]; HALF];
    let mut b = [[0.0f32; 8]; HALF];
    for i in 0..4 {
        let (r, j) = four([re[i], re[i + 4], re[i + 8], re[i + 12]], [im[i], im[i + 4], im[i + 8], im[i + 12]]);
        for k in 0..4 {
            let [c, s] = TWIDDLES[i * k];
            a[4 * k + i] = each(|t| r[k][t] * c - j[k][t] * s);
            b[4 * k + i] = each(|t| r[k][t] * s + j[k][t] * c);
        }
    }
    for k in 0..4 {
        let (r, j) = four([a[4 * k], a[4 * k + 1], a[4 * k + 2], a[4 * k + 3]], [b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]]);
        for i in 0..4 {
            re[k + 4 * i] = r[i];
            im[k + 4 * i] = j[i];
        }
    }
}

/// The Fourier transform of four complex numbers.
#[inline]
fn four(re: [Lanes; 4], im: [Lanes; 4]) -> ([Lanes; 4], [Lanes; 4]) {
    let sum = |a: &Lanes, b: &Lanes| each(|t| a[t] + b[t]);
    let less = |a: &Lanes, b: &Lanes| each(|t| a[t] - b[t]);
    let (r0, r1) = (sum(&re[0], &re[2]), less(&re[0], &re[2]));
    let (r2, r3) = (sum(&re[1], &re[3]), less(&re[1], &re[3]));
    let (i0, i1) = (sum(&im[0], &im[2]), less(&im[0], &im[2]));
    let (i2, i3) = (sum(&im[1], &im[3]), less(&im[1], &im[3]));
    (
        [sum(&r0, &r2), sum(&r1, &i3), less(&r0, &r2), less(&r1, &i3)],
        [sum(&i0, &i2), less(&i1, &r3), less(&i0, &i2), sum(&i1, &r3)],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether the fast way gives what the sum of all products does.
    fn check<const N: usize>(tables: &Tables<N>) {
        let bands: [Lanes; N] =
            std::array::from_fn(|n| std::array::from_fn(|t| ((n * 37 + t * 11) % 23) as f32 - 11.0));
        let out = transform(&bands, &tables.turns);
        for (k, lanes) in out.iter().enumerate() {
            for (t, &got) in lanes.iter().enumerate() {
                let part = |n: usize| {
                    let angle = ((2 * n + 1) * (2 * k + 1)) as f64 * PI / (4 * N) as f64;
                    f64::from(bands[n][t]) * angle.cos()
                };
                let sum: f64 = 0.25 * (0..N).map(part).sum::<f64>();
                assert!((f64::from(got) - sum).abs() < 1e-4, "{k} {t} {got} {sum}");
            }
        }
    }

    #[test]
    fn transform_is_what_the_standard_says() {
        check(&FOR_32);
        check(&FOR_64);
    }
}
