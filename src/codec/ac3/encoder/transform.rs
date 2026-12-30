//! From samples to coefficients, clause 7.2.3: the window and the transform of
//! 512 samples, or two of 256, the mirror image of the decoder's.
//!
//! Each is folded into a type IV cosine transform of half its length. That one
//! is its own inverse, so the one of our Vorbis decoder does for the short
//! ones. The long ones, of which there are at least six in a frame, are done
//! eight at a time, which needs no shuffling of numbers within a register.

use super::BLOCKS;
use crate::avx2::{self, Kernel};
use crate::codec::ac3::header::BLOCK;
use crate::codec::ac3::transform::window;
use crate::codec::vorbis::mdct::{Transform, Work};

/// Samples a block's window covers.
pub(super) const WINDOW: usize = 2 * BLOCK;

/// The coefficients of a block.
pub(super) type Spectrum = [f32; BLOCK];
/// Those of a frame.
pub(super) type Spectra = [Spectrum; BLOCKS];

/// Turns blocks of samples into coefficients.
pub(super) struct Analysis {
    /// The rising half of the window, with the scale of the transform in it.
    window: [f32; BLOCK],
    long: Box<Together<MANY>>,
    rest: Box<Together<FEW>>,
    short: Transform,
    work: Work,
}

/// Puts the window on, and folds what the transform would only add up.
struct Fold<'a> {
    window: &'a [f32; BLOCK],
    samples: &'a [f32; WINDOW],
    short: bool,
    out: &'a mut [f32; BLOCK],
}

impl Kernel for Fold<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        const HALF: usize = BLOCK / 2;
        let Fold { window, samples, short, out } = self;
        let (rising, falling) = samples.split_at(BLOCK);
        let mut first = [0.0f32; BLOCK];
        let mut second = [0.0f32; BLOCK];
        for ((out, x), w) in first.iter_mut().zip(rising).zip(window) {
            *out = x * w;
        }
        for ((out, x), w) in second.iter_mut().zip(falling).zip(window.iter().rev()) {
            *out = x * w;
        }
        let (a, b) = first.split_at(HALF);
        let (c, d) = second.split_at(HALF);
        let (low, high) = out.split_at_mut(HALF);
        if short {
            // Each half of the block by itself: the first ends in its own
            // mirror image, and the second starts with it. Half as many lines
            // are twice as loud.
            for ((out, a), b) in low.iter_mut().zip(a).zip(b.iter().rev()) {
                *out = 2.0 * (a - b);
            }
            for ((out, c), d) in high.iter_mut().zip(c.iter().rev()).zip(d) {
                *out = -2.0 * (c + d);
            }
        } else {
            for ((out, c), d) in low.iter_mut().zip(c.iter().rev()).zip(d) {
                *out = -c - d;
            }
            for ((out, a), b) in high.iter_mut().zip(a).zip(b.iter().rev()) {
                *out = a - b;
            }
        }
    }
}

/// Transforms done at once, and the number for what is left over.
const MANY: usize = 8;
const FEW: usize = 4;
/// Points of the complex transform that a cosine transform becomes.
const POINTS: usize = BLOCK / 2;
/// The real or imaginary part of each point, for `N` transforms.
type Points<const N: usize> = [[f32; N]; POINTS];
/// Processors take memory for the same whose addresses differ by a multiple of
/// 4096, and wait. That is just the size of these arrays, so they keep a little
/// apart.
type Apart = [f32; 144];

/// `N` cosine transforms of type IV at once.
struct Together<const N: usize> {
    /// `exp(-i pi (8 n + 1) / (8 * 256))`: what the input and the output are
    /// turned by.
    turns: [[f32; POINTS]; 2],
    /// `exp(-2 i pi n / 128)`.
    roots: [[f32; POINTS]; 2],
    first: (Points<N>, Apart, Points<N>, Apart),
    second: (Points<N>, Apart, Points<N>),
}

impl<const N: usize> Together<N> {
    fn new() -> Self {
        let circle = |angle: &dyn Fn(f64) -> f64| {
            let part = |f: fn(f64) -> f64| std::array::from_fn(|n| f(-std::f64::consts::PI * angle(n as f64)) as f32);
            [part(f64::cos), part(f64::sin)]
        };
        let (points, apart) = ([[0.0; N]; POINTS], [0.0; 144]);
        Together {
            turns: circle(&|n| (8.0 * n + 1.0) / (8 * BLOCK) as f64),
            roots: circle(&|n| 2.0 * n / POINTS as f64),
            first: (points, apart, points, apart),
            second: (points, apart, points),
        }
    }
}

struct RunTogether<'a, 'b, const N: usize> {
    tables: &'a mut Together<N>,
    folded: &'a [Spectrum],
    out: &'a mut [&'b mut Spectrum],
}

impl<const N: usize> Kernel for RunTogether<'_, '_, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let RunTogether { tables: Together { turns, roots, first: (a_re, _, a_im, _), second: (b_re, _, b_im) }, folded, out } = self;
        spread(folded, a_re, a_im);
        turn(a_re, a_im, turns);
        // 128 is 4 * 4 * 4 * 2.
        by_four::<N, 1>(a_re, a_im, b_re, b_im, roots);
        by_four::<N, 4>(b_re, b_im, a_re, a_im, roots);
        by_four::<N, 16>(a_re, a_im, b_re, b_im, roots);
        by_two(b_re, a_re);
        by_two(b_im, a_im);
        turn(a_re, a_im, turns);
        collect(a_re, a_im, out);
    }
}

/// Every other number is a real part from the front, and an imaginary one from
/// the back.
#[inline(always)]
fn spread<const N: usize>(from: &[Spectrum], re: &mut Points<N>, im: &mut Points<N>) {
    for (lane, from) in from.iter().enumerate().take(N) {
        for n in 0..POINTS {
            re[n][lane] = from[2 * n];
            im[n][lane] = from[BLOCK - 1 - 2 * n];
        }
    }
}

/// The same back.
#[inline(always)]
fn collect<const N: usize>(re: &Points<N>, im: &Points<N>, to: &mut [&mut Spectrum]) {
    for (lane, to) in to.iter_mut().enumerate().take(N) {
        for n in 0..POINTS {
            to[2 * n] = re[n][lane];
            to[BLOCK - 1 - 2 * n] = -im[n][lane];
        }
    }
}

/// Multiplies every point with a number on the unit circle.
#[inline(always)]
fn turn<const N: usize>(re: &mut Points<N>, im: &mut Points<N>, by: &[[f32; POINTS]; 2]) {
    for ((re, im), (c, s)) in re.iter_mut().zip(im).zip(by[0].iter().zip(&by[1])) {
        for (re, im) in re.iter_mut().zip(im) {
            (*re, *im) = (*re * c - *im * s, *re * s + *im * c);
        }
    }
}

/// The last step of the transform, for the real or the imaginary part.
#[inline(always)]
fn by_two<const N: usize>(from: &Points<N>, to: &mut Points<N>) {
    let (a, b) = from.split_at(POINTS / 2);
    let (sums, differences) = to.split_at_mut(POINTS / 2);
    let results = sums.as_flattened_mut().iter_mut().zip(differences.as_flattened_mut());
    for ((sum, difference), (a, b)) in results.zip(a.as_flattened().iter().zip(b.as_flattened())) {
        *sum = a + b;
        *difference = a - b;
    }
}

/// A step of Stockham's transform that splits by four. `ROW` points get the
/// same factors.
#[inline(always)]
fn by_four<const N: usize, const ROW: usize>(
    from_re: &Points<N>,
    from_im: &Points<N>,
    to_re: &mut Points<N>,
    to_im: &mut Points<N>,
    roots: &[[f32; POINTS]; 2],
) {
    for p in 0..POINTS / (4 * ROW) {
        let root = |times: usize| [roots[0][p * ROW * times], roots[1][p * ROW * times]];
        let ([c1, s1], [c2, s2], [c3, s3]) = (root(1), root(2), root(3));
        let [a, b, c, d] = std::array::from_fn(|k| ROW * p + POINTS / 4 * k);
        let (a_re, a_im) = (from_re[a..a + ROW].as_flattened(), from_im[a..a + ROW].as_flattened());
        let (b_re, b_im) = (from_re[b..b + ROW].as_flattened(), from_im[b..b + ROW].as_flattened());
        let (c_re, c_im) = (from_re[c..c + ROW].as_flattened(), from_im[c..c + ROW].as_flattened());
        let (d_re, d_im) = (from_re[d..d + ROW].as_flattened(), from_im[d..d + ROW].as_flattened());
        let to = 4 * ROW * p..4 * ROW * (p + 1);
        let (to_re, to_im) = (to_re[to.clone()].as_flattened_mut(), to_im[to].as_flattened_mut());
        let row = N * ROW;
        for i in 0..row {
            let (sum_re, sum_im) = (a_re[i] + c_re[i], a_im[i] + c_im[i]);
            let (rest_re, rest_im) = (a_re[i] - c_re[i], a_im[i] - c_im[i]);
            let (other_re, other_im) = (b_re[i] + d_re[i], b_im[i] + d_im[i]);
            // The difference of the other two, turned by a quarter.
            let (turn_re, turn_im) = (d_im[i] - b_im[i], b_re[i] - d_re[i]);
            to_re[i] = sum_re + other_re;
            to_im[i] = sum_im + other_im;
            let (re, im) = (rest_re - turn_re, rest_im - turn_im);
            to_re[row + i] = re * c1 - im * s1;
            to_im[row + i] = re * s1 + im * c1;
            let (re, im) = (sum_re - other_re, sum_im - other_im);
            to_re[2 * row + i] = re * c2 - im * s2;
            to_im[2 * row + i] = re * s2 + im * c2;
            let (re, im) = (rest_re + turn_re, rest_im + turn_im);
            to_re[3 * row + i] = re * c3 - im * s3;
            to_im[3 * row + i] = re * s3 + im * c3;
        }
    }
}

impl Analysis {
    pub(super) fn new() -> Analysis {
        let scale = -2.0 / WINDOW as f64;
        Analysis {
            window: window().map(|w| (scale * w) as f32),
            long: Box::new(Together::new()),
            rest: Box::new(Together::new()),
            short: Transform::new(BLOCK),
            work: Work::default(),
        }
    }

    /// The coefficients of blocks, whose new samples are the second half of
    /// what is given.
    pub(super) fn run<'a>(&mut self, blocks: impl Iterator<Item = (&'a [f32; WINDOW], &'a mut Spectrum)>) {
        let mut blocks = blocks.peekable();
        let mut folded = [[0.0f32; BLOCK]; MANY];
        while blocks.peek().is_some() {
            let mut out = Vec::with_capacity(MANY);
            for (folded, (samples, spectrum)) in folded.iter_mut().zip(&mut blocks) {
                avx2::run(Fold { window: &self.window, samples, short: false, out: folded });
                out.push(spectrum);
            }
            if out.len() <= FEW {
                avx2::run(RunTogether { tables: &mut *self.rest, folded: &folded, out: &mut out });
            } else {
                avx2::run(RunTogether { tables: &mut *self.long, folded: &folded, out: &mut out });
            }
        }
    }

    /// Those of a block with two short transforms, which take turns.
    pub(super) fn run_short(&mut self, samples: &[f32; WINDOW], out: &mut Spectrum) {
        let mut folded = [0.0f32; BLOCK];
        avx2::run(Fold { window: &self.window, samples, short: true, out: &mut folded });
        let (first, second) = folded.split_at(BLOCK / 2);
        let mut halves = [[0.0f32; BLOCK / 2]; 2];
        self.short.run(first, &mut halves[0], &mut self.work);
        self.short.run(second, &mut halves[1], &mut self.work);
        for (out, (a, b)) in out.as_chunks_mut::<2>().0.iter_mut().zip(halves[0].iter().zip(&halves[1])) {
            *out = [*a, *b];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::ac3::transform::synthesize;

    fn transform(analysis: &mut Analysis, samples: &[f32; WINDOW], short: bool, out: &mut Spectrum) {
        if short {
            analysis.run_short(samples, out);
            return;
        }
        // All places do the same, and what is left over is no matter.
        let mut all = [[0.0; BLOCK]; MANY + 1];
        analysis.run(all.iter_mut().map(|out| (samples, out)));
        assert!(all.iter().all(|other| *other == all[0]));
        *out = all[0];
    }

    /// The decoder gives the samples back, whatever the blocks are.
    #[test]
    fn the_decoder_undoes_it() {
        let blocks = [false, true, true, false, false, true, false];
        let mut state = 7u32;
        let samples: Vec<f32> = (0..BLOCK * (blocks.len() + 1))
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                state as i32 as f32 / 2f32.powi(31)
            })
            .collect();
        let mut analysis = Analysis::new();
        let (mut overlap, mut out, mut spectrum) = ([0.0; BLOCK], [0.0; BLOCK], [0.0; BLOCK]);
        for (n, &short) in blocks.iter().enumerate() {
            let input = samples[n * BLOCK..].first_chunk().unwrap();
            transform(&mut analysis, input, short, &mut spectrum);
            assert!(spectrum.iter().all(|x| x.abs() < 1.0));
            synthesize(&spectrum, 1.0, short, &mut overlap, &mut out);
            for (i, x) in out.iter().enumerate().filter(|_| n > 0) {
                let want = samples[n * BLOCK + i];
                assert!((x - want).abs() < 2e-6, "block {n}, sample {i}: {x} {want}");
            }
        }
    }

    /// Clause 7.2.3.2 word for word.
    #[test]
    fn it_matches_the_definition() {
        use std::f64::consts::PI;
        let samples: [f32; WINDOW] = std::array::from_fn(|n| ((n * n) as f32 * 0.37).sin());
        let half = window();
        let windowed: Vec<f64> =
            (0..WINDOW).map(|n| f64::from(samples[n]) * half[n.min(WINDOW - 1 - n)]).collect();
        let direct = |x: &[f64], k: usize, alpha: f64| {
            let length = x.len() as f64;
            let k = (2 * k + 1) as f64;
            let term = |n: usize| (2.0 * PI / (4.0 * length) * (2 * n + 1) as f64 * k + PI / 4.0 * k * (1.0 + alpha)).cos();
            -2.0 / length * x.iter().enumerate().map(|(n, x)| x * term(n)).sum::<f64>()
        };
        let mut analysis = Analysis::new();
        let mut out = [0.0; BLOCK];
        for short in [false, true] {
            transform(&mut analysis, &samples, short, &mut out);
            for (k, &x) in out.iter().enumerate() {
                let want = match (short, k % 2) {
                    (false, _) => direct(&windowed, k, 0.0),
                    (true, 0) => direct(&windowed[..BLOCK], k / 2, -1.0),
                    (true, _) => direct(&windowed[BLOCK..], k / 2, 1.0),
                };
                assert!((f64::from(x) - want).abs() < 2e-7, "{short} {k}: {x} {want}");
            }
        }
    }
}
