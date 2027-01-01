//! The filter banks of spectral band replication (ISO/IEC 14496-3, subpart 4,
//! section 4.6.18.4): 32 samples of the core become one complex value in each of
//! 32 bands, and 64 bands become 64 samples again, or 32 bands 32 samples.
//!
//! The sums are worked out through complex FFTs of half as many values as there
//! are samples in a period, 64 bands with one of 64 and 32 bands with one of 32.
//! Two of the short ones make one long one without its last step, so they come in
//! pairs.

use std::f64::consts::PI;
use std::sync::OnceLock;

use super::super::filterbank::{Fft, Row, LANES};
use super::tables::WINDOW;
use crate::avx2::{self, Kernel};

/// The values of all 64 bands in one slot: real parts, then imaginary ones.
pub(crate) type Slot = [[f32; 64]; 2];
/// The same for the 32 bands of the core.
pub(crate) type LowSlot = [[f32; 32]; 2];

/// Samples of earlier slots that the window of the analysis covers.
const PAST: usize = 320 - 32;
/// Earlier slots that the window of the synthesis covers.
const PAST_SLOTS: usize = 9;

/// The standard counts in samples of 16 bits.
const FULL_SCALE: f64 = 32768.0;

/// Real parts, then imaginary ones, of numbers of length `scale`.
type Turns<const N: usize> = [[Row; N]; 2];

fn turns<const N: usize>(scale: f64, angle: impl Fn(usize) -> f64) -> Turns<N> {
    let row = |i: usize, part: fn(f64) -> f64| {
        std::array::from_fn(|lane| (scale * part(angle(i * LANES + lane))) as f32)
    };
    [std::array::from_fn(|i| row(i, f64::cos)), std::array::from_fn(|i| row(i, f64::sin))]
}

/// Factors before and after the FFT of a synthesis, for `N * 8` bands.
struct Around<const N: usize> {
    before: Turns<N>,
    after: Turns<N>,
}

struct Shared {
    fft: Fft<8>,
    /// Five pieces of 64 values, for samples in their own order.
    analysis_window: [[f32; 64]; 5],
    analysis: Around<4>,
    /// Ten pieces, for the slot at hand and the nine before it.
    window: [[f32; 64]; 10],
    half_window: [[f32; 32]; 10],
    whole: Around<8>,
    half: Around<4>,
}

/// The window, `c[n]` for n from 0 to 639.
fn window(n: usize) -> f64 {
    if n <= 320 {
        return WINDOW[n].into();
    }
    // The second half mirrors the first, apart from signs that come from the
    // cosine having been taken out: they change where the pieces of 128 begin.
    let value = f64::from(WINDOW[640 - n]);
    if n.is_multiple_of(128) {
        -value
    } else {
        value
    }
}

fn shared() -> &'static Shared {
    static SHARED: OnceLock<Shared> = OnceLock::new();
    SHARED.get_or_init(|| {
        // Bands come in the order 0, 2, 4 and so on, then 63 down to 1.
        let band = |m: usize, bands: usize| {
            let k = if 2 * m < bands { 2 * m } else { 2 * bands - 1 - 2 * m };
            (k as f64 + 0.5, 2 * m < bands)
        };
        let before = |m: usize, bands: usize, delay: f64| {
            let (k, even) = band(m, bands);
            let angle = delay * PI * k / (2 * bands) as f64;
            if even {
                angle
            } else {
                -angle
            }
        };
        Shared {
            fft: Fft::new(),
            analysis_window: std::array::from_fn(|piece| {
                std::array::from_fn(|n| (window(2 * (63 - n + 64 * piece)) * FULL_SCALE) as f32)
            }),
            analysis: Around {
                before: turns(1.0, |n| PI * (31 - n) as f64 / 64.0),
                after: turns(2.0, |m| {
                    let (k, even) = band(m, 32);
                    let turn = -PI * k / 128.0;
                    (if even { turn } else { -turn }) - 2.0 * PI * m as f64 / 32.0
                }),
            },
            window: std::array::from_fn(|piece| {
                std::array::from_fn(|n| (window(64 * piece + n) / 64.0 / FULL_SCALE) as f32)
            }),
            half_window: std::array::from_fn(|piece| {
                std::array::from_fn(|n| (window(2 * (32 * piece + n)) / 64.0 / FULL_SCALE) as f32)
            }),
            whole: Around {
                before: turns(1.0, |m| before(m, 64, 255.0)),
                after: turns(1.0, |n| -PI * n as f64 / 128.0),
            },
            half: Around {
                before: turns(1.0, |m| before(m, 32, 127.5)),
                after: turns(1.0, |n| -PI * n as f64 / 64.0),
            },
        }
    })
}

/// `a * b` of complex numbers.
#[inline(always)]
fn times(a: [Row; 2], b: [Row; 2]) -> [Row; 2] {
    [
        std::array::from_fn(|i| a[0][i] * b[0][i] - a[1][i] * b[1][i]),
        std::array::from_fn(|i| a[0][i] * b[1][i] + a[1][i] * b[0][i]),
    ]
}

/// The values of `a` and `b` in turns.
#[inline(always)]
fn in_turns(a: Row, b: Row) -> [Row; 2] {
    [
        [a[0], b[0], a[1], b[1], a[2], b[2], a[3], b[3]],
        [a[4], b[4], a[5], b[5], a[6], b[6], a[7], b[7]],
    ]
}

/// The opposite: every other value of both, and the rest.
#[inline(always)]
fn apart(a: Row, b: Row) -> [Row; 2] {
    [
        [a[0], a[2], a[4], a[6], b[0], b[2], b[4], b[6]],
        [a[1], a[3], a[5], a[7], b[1], b[3], b[5], b[7]],
    ]
}

#[inline(always)]
fn backwards(a: Row) -> Row {
    [a[7], a[6], a[5], a[4], a[3], a[2], a[1], a[0]]
}

#[inline(always)]
fn rows<const N: usize, const R: usize>(values: &[f32; N]) -> &[Row; R] {
    const { assert!(N == R * LANES) };
    let Ok(rows) = values.as_chunks().0.try_into() else {
        unreachable!("checked when compiled");
    };
    rows
}

#[inline(always)]
fn rows_mut<const N: usize, const R: usize>(values: &mut [f32; N]) -> &mut [Row; R] {
    const { assert!(N == R * LANES) };
    let Ok(rows) = values.as_chunks_mut().0.try_into() else {
        unreachable!("checked when compiled");
    };
    rows
}

/// The filter bank for one channel of the core, with what it keeps between
/// frames.
#[derive(Clone)]
pub(crate) struct Analysis {
    past: [f32; PAST],
}

impl Analysis {
    pub(crate) fn new() -> Analysis {
        Analysis { past: [0.0; PAST] }
    }

    /// 32 samples to each slot. The number of slots is even.
    pub(crate) fn run(&mut self, samples: &[f32], out: &mut [LowSlot]) {
        let mut line = [0.0; PAST + 1024];
        let line = &mut line[..PAST + samples.len()];
        line[..PAST].copy_from_slice(&self.past);
        line[PAST..].copy_from_slice(samples);
        self.past.copy_from_slice(&line[samples.len()..]);
        avx2::run(Analyse { shared: shared(), line, out });
    }
}

struct Analyse<'a> {
    shared: &'a Shared,
    line: &'a [f32],
    out: &'a mut [LowSlot],
}

impl Kernel for Analyse<'_> {
    type Output = ();

    /// With u the samples under the window, folded to 64 values and backwards in
    /// time, a band k is `2 e^(-i pi (k+1/2) / 128) sum u[n] e^(i pi (k+1/2) n / 32)`.
    /// The second half of the sum is the first one times i or -i. So for even k
    /// both together are an FFT of the 32 numbers `u[n] + i u[n+32]`, and an odd
    /// band is the conjugate of the even one 63 - k. Counting n down instead of up
    /// takes u in the order of time, and turns the FFT the usual way.
    #[inline(always)]
    fn run(self) {
        let Analyse { shared, line, out } = self;
        let [before, after] = [&shared.analysis.before, &shared.analysis.after];
        for (pair, out) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let mut folded = [[[0.0; LANES]; 8]; 2];
            for (slot, folded) in folded.iter_mut().enumerate() {
                let Some(line) = line[64 * pair + 32 * slot..].first_chunk::<320>() else {
                    unreachable!("there are 32 samples to each slot");
                };
                let line: &[Row; 40] = rows(line);
                for (i, sum) in folded.iter_mut().enumerate() {
                    *sum = std::array::from_fn(|lane| {
                        let mut sum = 0.0;
                        for piece in 0..5 {
                            let window = &shared.analysis_window[piece];
                            sum += line[8 * (4 - piece) + i][lane] * window[LANES * i + lane];
                        }
                        sum
                    });
                }
            }
            let mut values = [[[0.0; LANES]; 8]; 2];
            let mut other = [[[0.0; LANES]; 8]; 2];
            for i in 0..4 {
                let w = [before[0][i], before[1][i]];
                let [re, im] = times([folded[0][4 + i], folded[0][i]], w);
                let [re2, im2] = times([folded[1][4 + i], folded[1][i]], w);
                [values[0][2 * i], values[0][2 * i + 1]] = in_turns(re, re2);
                [values[1][2 * i], values[1][2 * i + 1]] = in_turns(im, im2);
            }
            let [re, im] = shared.fft.forward::<false>(&mut values, &mut other);
            for (slot, out) in out.iter_mut().enumerate() {
                let bands: [[Row; 2]; 4] = std::array::from_fn(|i| {
                    times([re[4 * slot + i], im[4 * slot + i]], [after[0][i], after[1][i]])
                });
                let [to_re, to_im] = out;
                let (to_re, to_im) = (rows_mut::<32, 4>(to_re), rows_mut::<32, 4>(to_im));
                for i in 0..2 {
                    let (even, odd) = (bands[i], bands[3 - i]);
                    let minus: Row = std::array::from_fn(|lane| -odd[1][lane]);
                    [to_re[2 * i], to_re[2 * i + 1]] = in_turns(even[0], backwards(odd[0]));
                    [to_im[2 * i], to_im[2 * i + 1]] = in_turns(even[1], backwards(minus));
                }
            }
        }
    }
}

/// The filter bank for one channel of the output, with what it keeps between
/// frames.
#[derive(Clone)]
pub(crate) struct Synthesis {
    /// The transforms of the slots before this frame and in it. With 32 bands only
    /// the first 32 values of both halves are used.
    transforms: Vec<[[f32; 64]; 2]>,
}

impl Synthesis {
    /// For frames of `slots` slots.
    pub(crate) fn new(slots: usize) -> Synthesis {
        Synthesis { transforms: vec![[[0.0; 64]; 2]; PAST_SLOTS + slots] }
    }

    fn next_frame(&mut self) -> &mut [[[f32; 64]; 2]] {
        let slots = self.transforms.len() - PAST_SLOTS;
        self.transforms.copy_within(slots.., 0);
        &mut self.transforms
    }

    /// 64 samples from each slot.
    /// With `half`, only the lower 32 bands count, and there are 32 samples for a
    /// slot.
    pub(crate) fn run(&mut self, half: bool, slots: &[Slot], out: &mut [f32]) {
        if half {
            self.run_half(slots, out);
        } else {
            self.run_whole(slots, out);
        }
    }

    fn run_whole(&mut self, slots: &[Slot], out: &mut [f32]) {
        let transforms = self.next_frame();
        avx2::run(Transform { shared: shared(), slots, out: &mut transforms[PAST_SLOTS..] });
        avx2::run(Overlap::<64, 8> { window: &shared().window, transforms, out });
    }

    /// 32 samples from the lower 32 bands of each slot. The number of slots is even.
    fn run_half(&mut self, slots: &[Slot], out: &mut [f32]) {
        let transforms = self.next_frame();
        avx2::run(HalfTransform { shared: shared(), slots, out: &mut transforms[PAST_SLOTS..] });
        avx2::run(Overlap::<32, 4> { window: &shared().half_window, transforms, out });
    }
}

/// `v[n] = sum_k Re X[k] e^(i pi (k + 1/2) (2n - 255) / 128)` for 128 values.
///
/// `v[n] + i v[n + 64]` is a sum over the even bands and the conjugates of the odd
/// ones, which is an FFT of 64 numbers between two rounds of factors.
struct Transform<'a> {
    shared: &'a Shared,
    slots: &'a [Slot],
    out: &'a mut [[[f32; 64]; 2]],
}

/// The even bands' conjugates, and the odd bands from the last one down.
#[inline(always)]
fn sort_bands<const N: usize, const HALF: usize>(re: &[Row; N], im: &[Row; N]) -> Turns<N> {
    let mut values = [[[0.0; LANES]; N]; 2];
    for i in 0..HALF {
        let [even, odd] = apart(re[2 * i], re[2 * i + 1]);
        values[0][i] = even;
        values[0][N - 1 - i] = backwards(odd);
        let [even, odd] = apart(im[2 * i], im[2 * i + 1]);
        values[1][i] = std::array::from_fn(|lane| -even[lane]);
        values[1][N - 1 - i] = backwards(odd);
    }
    values
}

impl Kernel for Transform<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Transform { shared, slots, out } = self;
        let Around { before, after } = &shared.whole;
        for (slot, out) in slots.iter().zip(out) {
            let mut values = sort_bands::<8, 4>(rows(&slot[0]), rows(&slot[1]));
            let mut other = [[[0.0; LANES]; 8]; 2];
            for i in 0..8 {
                [values[0][i], values[1][i]] =
                    times([values[0][i], values[1][i]], [before[0][i], before[1][i]]);
            }
            let [re, im] = shared.fft.forward::<true>(&mut values, &mut other);
            let [first, second] = out;
            let (first, second) = (rows_mut::<64, 8>(first), rows_mut::<64, 8>(second));
            for i in 0..8 {
                [first[i], second[i]] = times([re[i], im[i]], [after[0][i], after[1][i]]);
            }
        }
    }
}

/// The same with half as many bands and values, two slots at a time.
struct HalfTransform<'a> {
    shared: &'a Shared,
    slots: &'a [Slot],
    out: &'a mut [[[f32; 64]; 2]],
}

impl Kernel for HalfTransform<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let HalfTransform { shared, slots, out } = self;
        let Around { before, after } = &shared.half;
        for (slots, out) in slots.as_chunks::<2>().0.iter().zip(out.as_chunks_mut::<2>().0) {
            let sorted = slots.each_ref().map(|slot| {
                let [re, im] = slot;
                let (re, im) = (rows::<64, 8>(re), rows::<64, 8>(im));
                sort_bands::<4, 2>(&[re[0], re[1], re[2], re[3]], &[im[0], im[1], im[2], im[3]])
            });
            let mut values = [[[0.0; LANES]; 8]; 2];
            let mut other = [[[0.0; LANES]; 8]; 2];
            for i in 0..4 {
                let w = [before[0][i], before[1][i]];
                let [re, im] = times([sorted[0][0][i], sorted[0][1][i]], w);
                let [re2, im2] = times([sorted[1][0][i], sorted[1][1][i]], w);
                [values[0][2 * i], values[0][2 * i + 1]] = in_turns(re, re2);
                [values[1][2 * i], values[1][2 * i + 1]] = in_turns(im, im2);
            }
            let [re, im] = shared.fft.forward::<false>(&mut values, &mut other);
            for (slot, out) in out.iter_mut().enumerate() {
                let [first, second] = out;
                let (first, second) = (rows_mut::<64, 8>(first), rows_mut::<64, 8>(second));
                for i in 0..4 {
                    [first[i], second[i]] = times(
                        [re[4 * slot + i], im[4 * slot + i]],
                        [after[0][i], after[1][i]],
                    );
                }
            }
        }
    }
}

/// Puts ten windowed pieces together to `SIZE` samples, `ROWS` rows of them.
struct Overlap<'a, const SIZE: usize, const ROWS: usize> {
    window: &'a [[f32; SIZE]; 10],
    transforms: &'a [[[f32; 64]; 2]],
    out: &'a mut [f32],
}

impl<const SIZE: usize, const ROWS: usize> Kernel for Overlap<'_, SIZE, ROWS> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Overlap { window, transforms, out } = self;
        for (slots, out) in transforms.windows(PAST_SLOTS + 1).zip(out.as_chunks_mut::<SIZE>().0) {
            let Ok(slots) = <&[[[f32; 64]; 2]; PAST_SLOTS + 1]>::try_from(slots) else {
                unreachable!("windows have this size");
            };
            let out: &mut [Row; ROWS] = rows_mut(out);
            for (i, out) in out.iter_mut().enumerate() {
                *out = std::array::from_fn(|lane| {
                    let mut sum = 0.0;
                    // The first half of the newest slot, the second one of the slot
                    // before it, and so on.
                    for piece in 0..10 {
                        let n = LANES * i + lane;
                        sum += slots[PAST_SLOTS - piece][piece % 2][n] * window[piece][n];
                    }
                    sum
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers from -1 to 1 that no structure is in.
    fn noise(count: usize) -> Vec<f32> {
        let mut state = 7u32;
        let next = |_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state as i32 as f32 / 2f32.powi(31)
        };
        (0..count).map(next).collect()
    }

    /// `e^(i pi angle)`
    fn turn(angle: f64) -> [f64; 2] {
        [(PI * angle).cos(), (PI * angle).sin()]
    }

    #[test]
    fn the_analysis_is_the_sum_in_the_standard() {
        let samples = noise(4 * 32 + 320);
        let mut out = [[[0.0; 32]; 2]; 14];
        Analysis::new().run(&samples, &mut out);
        // From the slot on that has all samples it wants.
        for (slot, bands) in out.iter().enumerate().skip(9) {
            let bands = bands[0].iter().zip(&bands[1]).enumerate();
            for (k, (&real, &imaginary)) in bands {
                let mut sum = [0f64; 2];
                for n in 0..320 {
                    let sample = f64::from(samples[32 * slot + 31 - n]) * 32768.0;
                    // The five parts of the window are added up before they are turned.
                    let turn = turn((k as f64 + 0.5) * (2.0 * (n % 64) as f64 - 0.5) / 64.0);
                    for (sum, turn) in sum.iter_mut().zip(turn) {
                        *sum += 2.0 * sample * window(2 * n) * turn;
                    }
                }
                for (got, sum) in [real, imaginary].into_iter().zip(sum) {
                    let got = f64::from(got);
                    assert!((got - sum).abs() < 0.2, "slot {slot}, band {k}: {got} and not {sum}");
                }
            }
        }
    }

    #[test]
    fn the_synthesis_is_the_sum_in_the_standard() {
        let values = noise(12 * 128);
        let parts: Vec<[f32; 64]> = values.as_chunks::<64>().0.to_vec();
        let slots: Vec<Slot> = parts.as_chunks::<2>().0.to_vec();
        for bands in [64, 32] {
            let mut out = vec![0.0; 12 * bands];
            Synthesis::new(12).run(bands == 32, &slots, &mut out);
            for (at, &got) in out.iter().enumerate() {
                let (slot, i) = (at / bands, at % bands);
                let mut sum = 0.0;
                for piece in 0..=slot.min(9) {
                    // Of the 2 * bands values that a slot makes, the first half or the
                    // second.
                    let n = i + if piece % 2 == 1 { bands } else { 0 };
                    let weight = window(64 / bands * (bands * piece + i));
                    let [re, im] = &slots[slot - piece];
                    for k in 0..bands {
                        // Half as many samples are every other one of those of 64 bands.
                        let angle = (2 * n * 64 / bands) as f64 - 255.0;
                        let turn = turn((k as f64 + 0.5) * angle / 128.0);
                        let value = f64::from(re[k]) * turn[0] - f64::from(im[k]) * turn[1];
                        sum += weight * value / 64.0;
                    }
                }
                sum /= 32768.0;
                assert!((f64::from(got) - sum).abs() < 1e-10, "{at} of {bands} bands: {got}, {sum}");
            }
        }
    }
}
