//! From spectra back to sound (sections 4.3.1, 4.3.7 and 4.3.8 of the
//! specification): the inverse MDCT, the window, and adding up what two blocks
//! say about the same samples.
//!
//! An inverse MDCT gives twice as many samples as it gets lines, but each half
//! of them is its own mirror image. So the transform here is the type IV
//! discrete cosine transform behind it, which gives every value once, and
//! [`join`] unfolds it. It is computed as a complex FFT of half its length.

use std::f64::consts::PI;

use crate::avx2::{self, Kernel};

/// The transform for one block size.
pub(crate) struct Transform {
    /// Spectral lines: half the block size.
    lines: usize,
    /// `cos` and `sin` of `pi (8k + 1) / (8 lines)`.
    rotation: [Vec<f32>; 2],
    stages: Vec<Stage>,
}

/// One step of the FFT, for parts of four times as many values as `twiddles`
/// has of each kind: `cos` and `-sin` of the angle, twice and three times it.
struct Stage {
    twiddles: [Vec<f32>; 6],
}

/// Complex values: their real and their imaginary parts.
type Values = [Vec<f32>; 2];

/// Buffers for the FFT, which goes from one to the other in each step.
#[derive(Default)]
pub(crate) struct Work {
    from: Values,
    to: Values,
}

impl Transform {
    /// For blocks of `size` samples, a power of two from 64 on.
    pub(crate) fn new(size: usize) -> Self {
        let lines = size / 2;
        let length = lines / 2;
        let angle = |k: usize| PI * (8 * k + 1) as f64 / (8 * lines) as f64;
        let list = |count: usize, value: &dyn Fn(usize) -> f64| -> Vec<f32> {
            (0..count).map(|k| value(k) as f32).collect()
        };
        let mut stages = Vec::new();
        let mut part = length;
        while part > 4 {
            let turn = |k: usize| 2.0 * PI * k as f64 / part as f64;
            let count = part / 4;
            stages.push(Stage {
                twiddles: [
                    list(count, &|k| turn(k).cos()),
                    list(count, &|k| -turn(k).sin()),
                    list(count, &|k| turn(2 * k).cos()),
                    list(count, &|k| -turn(2 * k).sin()),
                    list(count, &|k| turn(3 * k).cos()),
                    list(count, &|k| -turn(3 * k).sin()),
                ],
            });
            part /= 4;
        }
        Transform {
            lines,
            rotation: [list(length, &|k| angle(k).cos()), list(length, &|k| angle(k).sin())],
            stages,
        }
    }

    /// `out[n] = sum over k of spectrum[k] cos(pi / lines (n + 1/2) (k + 1/2))`.
    pub(crate) fn run(&self, spectrum: &[f32], out: &mut [f32], work: &mut Work) {
        for buffer in work.from.iter_mut().chain(&mut work.to) {
            buffer.resize(self.lines / 2, 0.0);
        }
        avx2::run(Dct { transform: self, spectrum, out, work });
    }
}

struct Dct<'a> {
    transform: &'a Transform,
    spectrum: &'a [f32],
    out: &'a mut [f32],
    work: &'a mut Work,
}

impl Kernel for Dct<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Dct { transform, spectrum, out, work } = self;
        let Transform { lines, rotation, stages } = transform;
        let length = lines / 2;
        let (spectrum, out) = (&spectrum[..2 * length], &mut out[..2 * length]);
        let (cos, sin) = (&rotation[0][..length], &rotation[1][..length]);
        let (mut from, mut to) = (&mut work.from, &mut work.to);

        // Every other line from the front is a real part, the rest from the
        // back an imaginary one.
        let [re, im] = &mut *from;
        let (re, im) = (&mut re[..length], &mut im[..length]);
        let pairs = spectrum.as_chunks::<2>().0;
        let pairs = pairs.iter().zip(pairs.iter().rev()).zip(cos.iter().zip(sin));
        for ((re, im), ((front, back), (cos, sin))) in re.iter_mut().zip(im.iter_mut()).zip(pairs) {
            *re = front[0] * cos + back[1] * sin;
            *im = back[1] * cos - front[0] * sin;
        }

        // Each step leaves the values in an order that needs no sorting at the
        // end.
        let mut stride = 1;
        for stage in stages {
            match stride {
                1 => first_step(stage, from, to, length),
                4 => step::<4>(stage, from, to, length),
                16 => step::<16>(stage, from, to, length),
                _ => wide_step(stage, from, to, length, stride),
            }
            std::mem::swap(&mut from, &mut to);
            stride *= 4;
        }
        if 4 * stride == length {
            last_four(from, to, stride);
        } else {
            last_two(from, to, stride);
        }

        let (re, im) = (&to[0][..length], &to[1][..length]);
        let turned = re.iter().zip(im).zip(cos.iter().zip(sin));
        let pairs = out.as_chunks_mut::<2>().0.iter_mut();
        for ((out, ((re, im), (cos, sin))), ((re_back, im_back), (cos_back, sin_back))) in
            pairs.zip(turned.clone()).zip(turned.rev())
        {
            *out = [re * cos + im * sin, re_back * sin_back - im_back * cos_back];
        }
    }
}

/// Four values made from four, each first turned back by its twiddle factor.
/// `[re, im]` of each.
#[inline(always)]
fn butterfly([a, b, c, d]: [[f32; 2]; 4], w: [f32; 6]) -> [[f32; 2]; 4] {
    let turned = |[re, im]: [f32; 2], cos: f32, sin: f32| [re * cos - im * sin, re * sin + im * cos];
    let sum = |[a, b]: [f32; 2], [c, d]: [f32; 2]| [a + c, b + d];
    let difference = |[a, b]: [f32; 2], [c, d]: [f32; 2]| [a - c, b - d];
    let (even, odd) = (sum(a, c), sum(b, d));
    let (left, [re, im]) = (difference(a, c), difference(b, d));
    let right = [im, -re];
    [
        sum(even, odd),
        turned(sum(left, right), w[0], w[1]),
        turned(difference(even, odd), w[2], w[3]),
        turned(difference(left, right), w[4], w[5]),
    ]
}

/// A quarter of the values, by the number of the quarter.
#[inline(always)]
fn quarters(values: &Values, length: usize) -> [[&[f32]; 4]; 2] {
    let quarter = length / 4;
    [0, 1].map(|part| [0, 1, 2, 3].map(|n| &values[part][n * quarter..][..quarter]))
}

/// The step at the start, where neighbours have nothing to do with each other.
#[inline(always)]
fn first_step(stage: &Stage, from: &Values, to: &mut Values, length: usize) {
    let count = length / 4;
    let [[ar, br, cr, dr], [ai, bi, ci, di]] = quarters(from, length);
    let [c1, s1, c2, s2, c3, s3] = [0, 1, 2, 3, 4, 5].map(|n| &stage.twiddles[n][..count]);
    let [re, im] = to;
    let (re, im) = (re[..length].as_chunks_mut::<4>().0, im[..length].as_chunks_mut::<4>().0);
    let (re, im) = (&mut re[..count], &mut im[..count]);
    for k in 0..count {
        let values = [[ar[k], ai[k]], [br[k], bi[k]], [cr[k], ci[k]], [dr[k], di[k]]];
        let w = [c1[k], s1[k], c2[k], s2[k], c3[k], s3[k]];
        let made = butterfly(values, w);
        re[k] = made.map(|value| value[0]);
        im[k] = made.map(|value| value[1]);
    }
}

/// A step where runs of `N` values have the same twiddle factors.
#[inline(always)]
fn step<const N: usize>(stage: &Stage, from: &Values, to: &mut Values, length: usize) {
    let count = length / (4 * N);
    let [re, im] = quarters(from, length).map(|part| part.map(|q| &q.as_chunks::<N>().0[..count]));
    let twiddles = [0, 1, 2, 3, 4, 5].map(|n| &stage.twiddles[n][..count]);
    let [to_re, to_im] = to;
    let to_re = to_re[..length].as_chunks_mut::<N>().0.as_chunks_mut::<4>().0;
    let to_im = to_im[..length].as_chunks_mut::<N>().0.as_chunks_mut::<4>().0;
    for (k, (to_re, to_im)) in to_re.iter_mut().zip(to_im).enumerate().take(count) {
        let w = twiddles.map(|list| list[k]);
        let (re, im) = (re.map(|part| &part[k]), im.map(|part| &part[k]));
        for i in 0..N {
            let made = butterfly([0, 1, 2, 3].map(|n| [re[n][i], im[n][i]]), w);
            for n in 0..4 {
                to_re[n][i] = made[n][0];
                to_im[n][i] = made[n][1];
            }
        }
    }
}

/// The same for longer runs.
#[inline(always)]
fn wide_step(stage: &Stage, from: &Values, to: &mut Values, length: usize, run: usize) {
    let count = length / (4 * run);
    let [re, im] = quarters(from, length);
    let twiddles = [0, 1, 2, 3, 4, 5].map(|n| &stage.twiddles[n][..count]);
    let [to_re, to_im] = to;
    let to = to_re[..length].chunks_exact_mut(4 * run).zip(to_im.chunks_exact_mut(4 * run));
    for (k, (to_re, to_im)) in to.enumerate() {
        let w = twiddles.map(|list| list[k]);
        let [ar, br, cr, dr] = re.map(|part| &part[k * run..][..run]);
        let [ai, bi, ci, di] = im.map(|part| &part[k * run..][..run]);
        write_four(to_re, to_im, run, w, |i| {
            [[ar[i], ai[i]], [br[i], bi[i]], [cr[i], ci[i]], [dr[i], di[i]]]
        });
    }
}

/// The step at the end for a power of 4, which needs no twiddle factors.
#[inline(always)]
fn last_four(from: &Values, to: &mut Values, run: usize) {
    let [[ar, br, cr, dr], [ai, bi, ci, di]] = quarters(from, 4 * run);
    let [re, im] = to;
    let none = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    write_four(re, im, run, none, |i| {
        [[ar[i], ai[i]], [br[i], bi[i]], [cr[i], ci[i]], [dr[i], di[i]]]
    });
}

#[inline(always)]
fn write_four(
    re: &mut [f32],
    im: &mut [f32],
    run: usize,
    w: [f32; 6],
    values: impl Fn(usize) -> [[f32; 2]; 4],
) {
    let (r0, rest) = re[..4 * run].split_at_mut(run);
    let (r1, rest) = rest.split_at_mut(run);
    let (r2, r3) = rest.split_at_mut(run);
    let (i0, rest) = im[..4 * run].split_at_mut(run);
    let (i1, rest) = rest.split_at_mut(run);
    let (i2, i3) = rest.split_at_mut(run);
    for i in 0..run {
        let made = butterfly(values(i), w);
        [r0[i], r1[i], r2[i], r3[i]] = made.map(|value| value[0]);
        [i0[i], i1[i], i2[i], i3[i]] = made.map(|value| value[1]);
    }
}

/// The step at the end for twice a power of 4.
#[inline(always)]
fn last_two(from: &Values, to: &mut Values, run: usize) {
    for (from, to) in from.iter().zip(to) {
        let (a, b) = from[..2 * run].split_at(run);
        let (sums, differences) = to[..2 * run].split_at_mut(run);
        for i in 0..run {
            sums[i] = a[i] + b[i];
            differences[i] = a[i] - b[i];
        }
    }
}

/// The rising side of the window for blocks of `size` samples.
pub(crate) fn slope(size: usize) -> Vec<f32> {
    let half = size / 2;
    let value = |n: usize| {
        let sine = (PI * (n as f64 + 0.5) / size as f64).sin();
        (PI / 2.0 * sine * sine).sin() as f32
    };
    (0..half).map(value).collect()
}

/// The finished samples from the middle of one block to the middle of the next:
/// a quarter of both sizes. `before` and `after` are what [`Transform::run`] gave
/// for them, and `slope` is that of the smaller block.
pub(crate) fn join(before: &[f32], after: &[f32], slope: &[f32], out: &mut Vec<f32>) {
    out.clear();
    out.resize((before.len() + after.len()) / 2, 0.0);
    avx2::run(Join { before, after, slope, out });
}

struct Join<'a> {
    before: &'a [f32],
    after: &'a [f32],
    slope: &'a [f32],
    out: &'a mut [f32],
}

impl Kernel for Join<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Join { before, after, slope, out } = self;
        let half = slope.len() / 2;
        // A long block next to a short one is not touched by the window in the
        // part that the short one doesn't reach.
        let (before, alone) = before[..before.len() / 2].split_at(half);
        let (first, rest) = out.split_at_mut(alone.len());
        for (out, value) in first.iter_mut().zip(alone.iter().rev()) {
            *out = -value;
        }
        let (alone, after) = after[after.len() / 2..].split_at(after.len() / 2 - half);
        let (shared, last) = rest.split_at_mut(2 * half);
        for (out, value) in last.iter_mut().zip(alone.iter().rev()) {
            *out = -value;
        }
        let (low, high) = shared.split_at_mut(half);
        let (rising, falling) = slope.split_at(half);
        let values = before.iter().rev().zip(after);
        let slopes = rising.iter().zip(falling.iter().rev());
        let outs = low.iter_mut().zip(high.iter_mut().rev());
        for (((low, high), (before, after)), (small, large)) in outs.zip(values).zip(slopes) {
            *low = after * small - before * large;
            *high = -(after * large + before * small);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(count: usize) -> Vec<f32> {
        let mut state = 12345u32;
        let mut next = || {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (state >> 16) as f32 / 32768.0 - 1.0
        };
        (0..count).map(|_| next()).collect()
    }

    #[test]
    fn the_transform_matches_its_definition() {
        for size in [64, 128, 256, 512, 1024, 2048, 4096, 8192] {
            let lines = size / 2;
            let spectrum = noise(lines);
            let transform = Transform::new(size);
            let mut out = vec![0.0; lines];
            transform.run(&spectrum, &mut out, &mut Work::default());
            for n in (0..lines).step_by(lines / 32 + 1).chain([lines - 1]) {
                let angle = PI / lines as f64 * (n as f64 + 0.5);
                let expected: f64 = (0..lines)
                    .map(|k| f64::from(spectrum[k]) * (angle * (k as f64 + 0.5)).cos())
                    .sum();
                let difference = (f64::from(out[n]) - expected).abs();
                assert!(difference < 1e-6 * size as f64, "{size}, sample {n}: {difference}");
            }
        }
    }

    #[test]
    fn both_versions_give_the_same_bits() {
        let transform = Transform::new(2048);
        let spectrum = noise(1024);
        let (mut plain, mut wide) = (vec![0.0; 1024], vec![0.0; 1024]);
        transform.run(&spectrum, &mut wide, &mut Work::default());
        let mut work = Work::default();
        for buffer in work.from.iter_mut().chain(&mut work.to) {
            buffer.resize(512, 0.0);
        }
        Dct { transform: &transform, spectrum: &spectrum, out: &mut plain, work: &mut work }.run();
        assert_eq!(plain, wide);
    }

    /// The samples of the whole block, windowed on both sides, as sections 4.3.1
    /// and 4.3.7 have them.
    fn windowed(spectrum: &[f32], left: usize, right: usize) -> Vec<f64> {
        let size = 2 * spectrum.len();
        let sample = |n: usize| -> f64 {
            let angle = 2.0 * PI / size as f64 * (n as f64 + 0.5 + size as f64 / 4.0);
            let terms = spectrum.iter().enumerate();
            terms.map(|(k, &line)| f64::from(line) * (angle * (k as f64 + 0.5)).cos()).sum()
        };
        // Up at a quarter of the block, down at three quarters.
        let rising = |n: f64, middle: f64, slope: usize| {
            let along = (n + 0.5 - middle) / (slope / 2) as f64 + 0.5;
            let sine = (PI / 2.0 * along.clamp(0.0, 1.0)).sin();
            (PI / 2.0 * sine * sine).sin()
        };
        (0..size)
            .map(|n| {
                let quarter = size as f64 / 4.0;
                let up = rising(n as f64, quarter, left);
                let down = rising((size - 1 - n) as f64, quarter, right);
                sample(n) * up * down
            })
            .collect()
    }

    #[test]
    fn neighbouring_blocks_are_joined_as_the_specification_draws_it() {
        for (one, two) in [(256, 256), (64, 256), (256, 64), (128, 2048), (4096, 256)] {
            let spectra = [noise(one / 2), noise(two / 2)];
            let shared = one.min(two);
            let left = windowed(&spectra[0], one, shared);
            let right = windowed(&spectra[1], shared, two);
            // From the middle of the first to the middle of the second: three
            // quarters of the first lie on one quarter of the second.
            let expected: Vec<f64> = (one / 2..one * 3 / 4 + two / 4)
                .map(|n| {
                    let other = (n + two / 4).checked_sub(one * 3 / 4);
                    left.get(n).copied().unwrap_or(0.0) + other.map_or(0.0, |other| right[other])
                })
                .collect();
            let [first, second] = [(one, &spectra[0]), (two, &spectra[1])].map(|(size, lines)| {
                let mut out = vec![0.0; size / 2];
                Transform::new(size).run(lines, &mut out, &mut Work::default());
                out
            });
            let mut out = Vec::new();
            join(&first, &second, &slope(shared), &mut out);
            assert_eq!(out.len(), one / 4 + two / 4);
            for (n, (a, b)) in out.iter().zip(&expected).enumerate() {
                assert!((f64::from(*a) - b).abs() < 1e-2, "{one} to {two}, sample {n}: {a} {b}");
            }
        }
    }
}
