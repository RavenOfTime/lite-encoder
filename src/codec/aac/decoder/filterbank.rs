//! The filter bank of ISO/IEC 14496-3, subpart 4, section 4.6.11: the
//! inverse modified discrete cosine transform (IMDCT), the sine and
//! Kaiser-Bessel-derived (KBD) window shapes, the four window sequences and
//! overlap-add with the previous frame.
//!
//! The IMDCT is computed through a type IV discrete cosine transform of half
//! its length, and that through a complex FFT of a quarter of its length, so
//! it costs O(N log N).

use std::f64::consts::PI;
use std::sync::OnceLock;

use crate::avx2::{self, Kernel};

/// `window_sequence` (table 4.70).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WindowSequence {
    OnlyLong,
    LongStart,
    EightShort,
    LongStop,
}

impl WindowSequence {
    pub(crate) fn from_bits(bits: u32) -> WindowSequence {
        match bits & 3 {
            0 => WindowSequence::OnlyLong,
            1 => WindowSequence::LongStart,
            2 => WindowSequence::EightShort,
            _ => WindowSequence::LongStop,
        }
    }
}

/// Full scale of the spectral values: the decoded samples are divided by it
/// so that full scale comes out as ±1.0.
const FULL_SCALE: f64 = 32768.0;

/// How many values the steps of the transform work on together.
pub(crate) const LANES: usize = 8;

pub(crate) type Row = [f32; LANES];

/// A complex FFT of `8 * N` values, N being a power of two of at least 8.
pub(crate) struct Fft<const N: usize> {
    /// `e^(-pi i k / half)` for k below `half` at `half + k`, with half the
    /// length of the transforms that are put together: 1, 2, 4 and so on.
    /// Real parts, then imaginary ones.
    twiddles: [[Row; N]; 2],
}

/// `a + w b` and `a - w b` of complex numbers.
#[inline(always)]
fn butterflies(a: [Row; 2], b: [Row; 2], w: [Row; 2]) -> [[Row; 2]; 2] {
    let re: Row = std::array::from_fn(|i| b[0][i] * w[0][i] - b[1][i] * w[1][i]);
    let im: Row = std::array::from_fn(|i| b[0][i] * w[1][i] + b[1][i] * w[0][i]);
    [
        [std::array::from_fn(|i| a[0][i] + re[i]), std::array::from_fn(|i| a[1][i] + im[i])],
        [std::array::from_fn(|i| a[0][i] - re[i]), std::array::from_fn(|i| a[1][i] - im[i])],
    ]
}

/// The first value of each pair, then the second ones.
#[inline(always)]
fn part_pairs<const N: usize>(from: &[Row; N], to: &mut [Row; N]) {
    let (first, second) = to.split_at_mut(N / 2);
    for (([a, b], first), second) in from.as_chunks().0.iter().zip(first).zip(second) {
        let (a, b) = (*a, *b);
        *first = [a[0], a[2], a[4], a[6], b[0], b[2], b[4], b[6]];
        *second = [a[1], a[3], a[5], a[7], b[1], b[3], b[5], b[7]];
    }
}

impl<const N: usize> Fft<N> {
    pub(crate) fn new() -> Self {
        let length = N * LANES;
        let mut twiddles = [[[0.0; LANES]; N]; 2];
        let mut half = 1;
        while half < length {
            for k in 0..half {
                let angle = -2.0 * PI * (k * (length / (2 * half))) as f64 / length as f64;
                let (row, lane) = ((half + k) / LANES, (half + k) % LANES);
                twiddles[0][row][lane] = angle.cos() as f32;
                twiddles[1][row][lane] = angle.sin() as f32;
            }
            half *= 2;
        }
        Fft { twiddles }
    }

    /// Forward transform of `values`: `X[k] = sum x[n] e^(-2 pi i n k / L)`,
    /// real parts, then imaginary ones. It is worked out in the two arguments,
    /// and ends up in one of them.
    ///
    /// This puts together transforms of 1 value to transforms of 2, those to
    /// transforms of 4 and so on. A transform of `half` values takes every
    /// `L / half`th one of the input, from number g on.
    ///
    /// Without `LAST` the last step is left out. Then the result is two transforms
    /// of half the length, first the one of the even places, then of the odd ones.
    #[inline(always)]
    pub(crate) fn forward<'a, const LAST: bool>(&self, values: &'a mut [[Row; N]; 2], other: &'a mut [[Row; N]; 2]) -> &'a [[Row; N]; 2] {
        let twiddles = &self.twiddles;
        let (mut from, mut to) = (values, other);
        // Up to N values: g runs along the rows, and all of a row takes the
        // same factor.
        let mut half = 1;
        while half < N {
            let rows = N / (2 * half);
            for k in 0..half {
                let (row, lane) = ((half + k) / LANES, (half + k) % LANES);
                let w = [[twiddles[0][row][lane]; LANES], [twiddles[1][row][lane]; LANES]];
                for i in 0..rows {
                    let (a, b) = (2 * k * rows + i, (2 * k + 1) * rows + i);
                    let [sum, difference] = butterflies([from[0][a], from[1][a]], [from[0][b], from[1][b]], w);
                    let (a, b) = (k * rows + i, (k + half) * rows + i);
                    [to[0][a], to[1][a]] = sum;
                    [to[0][b], to[1][b]] = difference;
                }
            }
            (from, to) = (to, from);
            half *= 2;
        }
        // From here on k runs along the rows. In binary, the place of a value
        // is k followed by the 3 digits of g, and each step moves the last
        // digit to the front.
        for _ in 0..LANES.trailing_zeros() {
            for (from, to) in from.iter().zip(to.iter_mut()) {
                part_pairs(from, to);
            }
            (from, to) = (to, from);
        }
        for groups in [4, 2, 1] {
            if groups == 1 && !LAST {
                break;
            }
            let rows = N / (2 * groups);
            for g in 0..groups {
                for i in 0..rows {
                    let w = [twiddles[0][rows + i], twiddles[1][rows + i]];
                    let (a, b) = (g * rows + i, (g + groups) * rows + i);
                    let [sum, difference] = butterflies([from[0][a], from[1][a]], [from[0][b], from[1][b]], w);
                    let (a, b) = (2 * g * rows + i, (2 * g + 1) * rows + i);
                    [to[0][a], to[1][a]] = sum;
                    [to[0][b], to[1][b]] = difference;
                }
            }
            (from, to) = (to, from);
        }
        from
    }
}

/// The type IV discrete cosine transform of `16 * N` values:
/// `y[j] = sum_k x[k] cos(pi / (16 N) (j + 1/2) (k + 1/2))`, times `scale`.
struct Dct<const N: usize> {
    /// `e^(-i pi (8m + 1) / (64 N))`, applied before and after the FFT.
    rotation: [[Row; N]; 2],
    fft: Fft<N>,
    scale: f32,
}

impl<const N: usize> Dct<N> {
    fn new(scale: f64) -> Self {
        let mut rotation = [[[0.0; LANES]; N]; 2];
        for m in 0..N * LANES {
            let angle = -PI * (8 * m + 1) as f64 / (8 * 2 * N * LANES) as f64;
            rotation[0][m / LANES][m % LANES] = angle.cos() as f32;
            rotation[1][m / LANES][m % LANES] = angle.sin() as f32;
        }
        Dct {
            rotation,
            fft: Fft::new(),
            scale: scale as f32,
        }
    }
}

/// [`Dct`] of `input` to `output`, both in pairs of rows.
struct Transform<'a, const N: usize> {
    dct: &'a Dct<N>,
    input: &'a [[Row; 2]; N],
    output: &'a mut [[Row; 2]; N],
}

impl<const N: usize> Kernel for Transform<'_, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Transform { dct, input, output } = self;
        let input = input.as_flattened().as_flattened().as_chunks::<2>().0;
        let output = output.as_flattened_mut().as_flattened_mut().as_chunks_mut::<2>().0;
        let cos = dct.rotation[0].as_flattened();
        let sin = dct.rotation[1].as_flattened();
        // Even inputs, and odd ones from the end, form one complex sequence.
        let mut values = [[[0.0; LANES]; N]; 2];
        let mut other = [[[0.0; LANES]; N]; 2];
        let [re, im] = &mut values;
        let to = re.as_flattened_mut().iter_mut().zip(im.as_flattened_mut());
        for (((even, odd), (c, s)), (re, im)) in input.iter().zip(input.iter().rev()).zip(cos.iter().zip(sin)).zip(to) {
            let (a, b) = (even[0], odd[1]);
            *re = a * c - b * s;
            *im = a * s + b * c;
        }
        let [re, im] = dct.fft.forward::<true>(&mut values, &mut other);
        // Even outputs, and odd ones from the end.
        let mut even = [[0.0; LANES]; N];
        let mut odd = [[0.0; LANES]; N];
        let (even, odd) = (even.as_flattened_mut(), odd.as_flattened_mut());
        let from = re.as_flattened().iter().zip(im.as_flattened()).zip(cos.iter().zip(sin));
        for (((re, im), (c, s)), (even, odd)) in from.zip(even.iter_mut().zip(odd.iter_mut())) {
            *even = (re * c - im * s) * dct.scale;
            *odd = -(re * s + im * c) * dct.scale;
        }
        for ((pair, even), odd) in output.iter_mut().zip(even).zip(odd.iter().rev()) {
            *pair = [*even, *odd];
        }
    }
}

/// The IMDCT of one window length: 2048 for N = 64, or 256 for N = 8.
///
/// `x[n] = 2/N sum_k spec[k] cos(2 pi / N (n + n0) (k + 1/2))` with
/// `n0 = (N/2 + 1) / 2`, divided by the full scale.
pub(crate) struct Imdct<const N: usize> {
    dct: Dct<N>,
}

impl<const N: usize> Imdct<N> {
    fn new() -> Self {
        Imdct {
            dct: Dct::new(1.0 / ((2 * N * LANES) as f64 * FULL_SCALE)),
        }
    }

    /// `spec` holds half as many values as `out`.
    pub(crate) fn transform(&self, spec: &[f32], out: &mut [f32]) {
        let mut y = [[[0.0; LANES]; 2]; N];
        let Ok(input) = spec.as_chunks().0.as_chunks().0.try_into() else {
            unreachable!("a spectrum has half the length of its window");
        };
        avx2::run(Transform { dct: &self.dct, input, output: &mut y });

        avx2::run(Extend { y: y.as_flattened().as_flattened(), out });
    }
}

/// The IMDCT output is the DCT-IV output shifted by N/4, extended by its
/// symmetries: even about -1/2 and odd about N/2 - 1/2.
struct Extend<'a> {
    y: &'a [f32],
    out: &'a mut [f32],
}

impl Kernel for Extend<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let (low, high) = self.y.split_at(self.y.len() / 2);
        let (start, rest) = self.out.split_at_mut(high.len());
        let (middle, end) = rest.split_at_mut(self.y.len());
        start.copy_from_slice(high);
        for (out, y) in middle.iter_mut().zip(self.y.iter().rev()) {
            *out = -y;
        }
        for (out, y) in end.iter_mut().zip(low) {
            *out = -y;
        }
    }
}

/// Multiplies `values` by a rising half of a window, or by a falling one,
/// which is the same from its end.
struct Weigh<'a, const FALLING: bool> {
    values: &'a mut [f32],
    window: &'a [f32],
}

impl<const FALLING: bool> Kernel for Weigh<'_, FALLING> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        if FALLING {
            for (value, weight) in self.values.iter_mut().zip(self.window.iter().rev()) {
                *value *= weight;
            }
        } else {
            for (value, weight) in self.values.iter_mut().zip(self.window) {
                *value *= weight;
            }
        }
    }
}

/// `out = a + b`
struct Add<'a> {
    out: &'a mut [f32],
    a: &'a [f32],
    b: &'a [f32],
}

impl Kernel for Add<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for ((out, a), b) in self.out.iter_mut().zip(self.a).zip(self.b) {
            *out = a + b;
        }
    }
}

/// The modified Bessel function of the first kind, order 0, by its series.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let quarter_square = x * x / 4.0;
    for k in 1..60 {
        term *= quarter_square / (k * k) as f64;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// The rising half of a KBD window of length `length` with parameter
/// `alpha` (section 4.6.11.3.2).
pub(crate) fn kbd_half(length: usize, alpha: f64) -> Vec<f32> {
    let half = length / 2;
    let quarter = (length / 4) as f64;
    let kernel: Vec<f64> = (0..=half)
        .map(|n| {
            let r = (n as f64 - quarter) / quarter;
            bessel_i0(PI * alpha * (1.0 - r * r).max(0.0).sqrt())
        })
        .collect();
    let total: f64 = kernel.iter().sum();
    let mut running = 0.0;
    (0..half)
        .map(|n| {
            running += kernel[n];
            (running / total).sqrt() as f32
        })
        .collect()
}

/// The rising half of a sine window of length `length` (section
/// 4.6.11.3.1): `sin(pi / N (n + 1/2))`.
pub(crate) fn sine_half(length: usize) -> Vec<f32> {
    (0..length / 2)
        .map(|n| (PI / length as f64 * (n as f64 + 0.5)).sin() as f32)
        .collect()
}

struct Shared {
    long: Imdct<64>,
    short: Imdct<8>,
    /// Rising halves, indexed by `window_shape`: 0 sine, 1 KBD.
    long_windows: [Vec<f32>; 2],
    short_windows: [Vec<f32>; 2],
}

fn shared() -> &'static Shared {
    static SHARED: OnceLock<Shared> = OnceLock::new();
    SHARED.get_or_init(|| Shared {
        long: Imdct::new(),
        short: Imdct::new(),
        long_windows: [sine_half(2048), kbd_half(2048, 4.0)],
        short_windows: [sine_half(256), kbd_half(256, 6.0)],
    })
}

/// One channel's filter bank state between frames.
#[derive(Clone)]
pub(crate) struct ChannelFilter {
    /// The second half of the previous frame's windowed output.
    overlap: Vec<f32>,
    /// The previous frame's `window_shape`, which sets this frame's left half.
    previous_shape: usize,
}

impl ChannelFilter {
    pub(crate) fn new() -> ChannelFilter {
        ChannelFilter {
            overlap: vec![0.0; 1024],
            previous_shape: 0,
        }
    }

    /// Forget the previous frame, as if it had been silent.
    pub(crate) fn reset(&mut self) {
        self.overlap.iter_mut().for_each(|v| *v = 0.0);
        self.previous_shape = 0;
    }

    /// Turn one frame's 1024 spectral values into 1024 samples. Eight short
    /// windows hold their 128 values each one after the other.
    pub(crate) fn synthesise(
        &mut self,
        sequence: WindowSequence,
        kbd: bool,
        spectrum: &[f32],
        out: &mut [f32],
    ) {
        let tables = shared();
        let shape = usize::from(kbd);
        let long_now = &tables.long_windows[shape];
        let long_before = &tables.long_windows[self.previous_shape];
        let short_now = &tables.short_windows[shape];
        let short_before = &tables.short_windows[self.previous_shape];

        let mut frame = [0f32; 2048];
        if sequence == WindowSequence::EightShort {
            let mut window = [0f32; 256];
            for w in 0..8 {
                tables.short.transform(&spectrum[w * 128..(w + 1) * 128], &mut window);
                let (left, right) = window.split_at_mut(128);
                let rising = if w == 0 { short_before } else { short_now };
                avx2::run(Weigh::<false> { values: left, window: rising });
                avx2::run(Weigh::<true> { values: right, window: short_now });
                for (value, &more) in frame[448 + w * 128..].iter_mut().zip(&window) {
                    *value += more;
                }
            }
        } else {
            tables.long.transform(spectrum, &mut frame);
            let (left, right) = frame.split_at_mut(1024);
            if sequence == WindowSequence::LongStop {
                left[..448].fill(0.0);
                avx2::run(Weigh::<false> { values: &mut left[448..576], window: short_before });
            } else {
                avx2::run(Weigh::<false> { values: left, window: long_before });
            }
            if sequence == WindowSequence::LongStart {
                avx2::run(Weigh::<true> { values: &mut right[448..576], window: short_now });
                right[576..].fill(0.0);
            } else {
                avx2::run(Weigh::<true> { values: right, window: long_now });
            }
        }

        let (left, right) = frame.split_at(1024);
        avx2::run(Add { out, a: &self.overlap, b: left });
        self.overlap.copy_from_slice(right);
        self.previous_shape = shape;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The IMDCT straight from its definition, in double precision.
    fn direct_imdct(spec: &[f32]) -> Vec<f64> {
        let n_total = spec.len() * 2;
        let n0 = (n_total as f64 / 2.0 + 1.0) / 2.0;
        (0..n_total)
            .map(|n| {
                let sum: f64 = spec
                    .iter()
                    .enumerate()
                    .map(|(k, &x)| {
                        f64::from(x)
                            * (2.0 * PI / n_total as f64 * (n as f64 + n0) * (k as f64 + 0.5))
                                .cos()
                    })
                    .sum();
                2.0 / n_total as f64 * sum / FULL_SCALE
            })
            .collect()
    }

    #[test]
    fn imdct_of_an_impulse_matches_the_definition() {
        for &(length, k) in &[(2048usize, 0usize), (2048, 37), (2048, 1023), (256, 0), (256, 77)] {
            let mut spec = vec![0f32; length / 2];
            spec[k] = 32768.0;
            let mut out = vec![0f32; length];
            if length == 2048 {
                shared().long.transform(&spec, &mut out);
            } else {
                shared().short.transform(&spec, &mut out);
            }
            let expected = direct_imdct(&spec);
            for (n, (&got, &want)) in out.iter().zip(&expected).enumerate() {
                assert!(
                    (f64::from(got) - want).abs() < 1e-6,
                    "N {length} k {k} n {n}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn imdct_of_mixed_values_matches_the_definition() {
        let mut state = 1u32;
        let spec: Vec<f32> = (0..1024)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state as i32 >> 16) as f32
            })
            .collect();
        let mut out = vec![0f32; 2048];
        shared().long.transform(&spec, &mut out);
        let expected = direct_imdct(&spec);
        let worst = out
            .iter()
            .zip(&expected)
            .map(|(&g, &w)| (f64::from(g) - w).abs())
            .fold(0.0, f64::max);
        assert!(worst < 1e-5, "largest difference {worst}");
    }

    /// The IMDCT by the textbook, one value at a time, in single precision.
    fn plain_imdct(spec: &[f32]) -> Vec<f32> {
        let half = spec.len();
        let quarter = half / 2;
        let turn = |k: usize, of: usize| {
            let angle = -2.0 * PI * k as f64 / of as f64;
            (angle.cos() as f32, angle.sin() as f32)
        };
        let rotation = |m: usize| {
            let angle = -PI * (8 * m + 1) as f64 / (8 * half) as f64;
            (angle.cos() as f32, angle.sin() as f32)
        };
        let mut z = vec![(0.0, 0.0); quarter];
        for m in 0..quarter {
            let (a, b) = (spec[2 * m], spec[half - 1 - 2 * m]);
            let (c, s) = rotation(m);
            z[m.reverse_bits() >> (quarter.leading_zeros() + 1)] = (a * c - b * s, a * s + b * c);
        }
        let mut part = 1;
        while part < quarter {
            for start in (0..quarter).step_by(2 * part) {
                for k in 0..part {
                    let (c, s) = turn(k * (quarter / (2 * part)), quarter);
                    let ((ar, ai), (br, bi)) = (z[start + k], z[start + k + part]);
                    let (tr, ti) = (br * c - bi * s, br * s + bi * c);
                    z[start + k] = (ar + tr, ai + ti);
                    z[start + k + part] = (ar - tr, ai - ti);
                }
            }
            part *= 2;
        }
        let scale = (1.0 / (half as f64 * FULL_SCALE)) as f32;
        let mut y = vec![0f32; half];
        for (p, &(re, im)) in z.iter().enumerate() {
            let (c, s) = rotation(p);
            y[2 * p] = (re * c - im * s) * scale;
            y[half - 1 - 2 * p] = -(re * s + im * c) * scale;
        }
        let middle = y.iter().rev().map(|y| -y);
        y[quarter..].iter().copied().chain(middle).chain(y[..quarter].iter().map(|y| -y)).collect()
    }

    #[test]
    fn transforms_round_like_the_plain_one() {
        let mut state = 3u32;
        for length in [1024, 128] {
            for loudness in [1.0, 1e-20, 1e30] {
                let spec: Vec<f32> = (0..length)
                    .map(|_| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        state as i32 as f32 * if state >> 28 == 3 { 0.0 } else { loudness }
                    })
                    .collect();
                let mut out = vec![0f32; 2 * length];
                if length == 1024 {
                    shared().long.transform(&spec, &mut out);
                } else {
                    shared().short.transform(&spec, &mut out);
                }
                let bits = |samples: &[f32]| samples.iter().map(|s| s.to_bits()).collect::<Vec<_>>();
                assert!(bits(&out) == bits(&plain_imdct(&spec)), "{length} lines, {loudness}");
            }
        }
    }

    #[test]
    fn windows_do_the_same_without_avx2() {
        let values: Vec<f32> = (0..133).map(|n| (n * 37 % 100) as f32 - 50.0).collect();
        let window = sine_half(266);
        for falling in [false, true] {
            let (mut a, mut b) = (values.clone(), values.clone());
            if falling {
                avx2::run(Weigh::<true> { values: &mut a, window: &window });
                Weigh::<true> { values: &mut b, window: &window }.run();
            } else {
                avx2::run(Weigh::<false> { values: &mut a, window: &window });
                Weigh::<false> { values: &mut b, window: &window }.run();
            }
            assert_eq!(a, b);
            let weight = |n: usize| if falling { window[132 - n] } else { window[n] };
            assert!((0..133).all(|n| a[n] == values[n] * weight(n)));
        }
    }

    #[test]
    fn kbd_window_first_and_middle_values() {
        // The KBD halves the filter bank uses: alpha 4 long, alpha 6 short.
        let long = &shared().long_windows[1];
        let short = &shared().short_windows[1];
        // The window rises from nearly 0 to nearly 1, and the two halves of
        // the overlap keep the power: w[n]^2 + w[N/2 - 1 - n]^2 = 1.
        // Reference values from the definition in double precision.
        assert!((f64::from(long[0]) - 2.925615348e-4).abs() < 1e-9, "{}", long[0]);
        assert!((f64::from(long[512]) - 0.708092846).abs() < 1e-6, "{}", long[512]);
        assert!((f64::from(short[0]) - 4.379570409e-5).abs() < 1e-10, "{}", short[0]);
        assert!((f64::from(short[64]) - 0.716675813).abs() < 1e-6, "{}", short[64]);
        for half in [long, short] {
            let n = half.len();
            for i in 0..n {
                let power = half[i] * half[i] + half[n - 1 - i] * half[n - 1 - i];
                assert!((power - 1.0).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn sine_window_values() {
        let long = sine_half(2048);
        assert!((long[0] - (PI / 4096.0).sin() as f32).abs() < 1e-9);
        assert!((long[1023] - (PI * 1023.5 / 2048.0).sin() as f32).abs() < 1e-7);
    }

    #[test]
    fn long_start_takes_its_right_half_from_its_own_shape() {
        // A sine frame, then LONG_START with KBD, then a silent LONG_STOP that
        // shows what LONG_START left to overlap.
        let mut filter = ChannelFilter::new();
        let silent = vec![0f32; 1024];
        let mut out = vec![0f32; 1024];
        filter.synthesise(WindowSequence::OnlyLong, false, &silent, &mut out);
        let mut spec = vec![0f32; 1024];
        spec[5] = 30000.0;
        spec[200] = -12000.0;
        filter.synthesise(WindowSequence::LongStart, true, &spec, &mut out);
        filter.synthesise(WindowSequence::LongStop, true, &silent, &mut out);

        let mut x = vec![0f32; 2048];
        shared().long.transform(&spec, &mut x);
        let kbd_short = &shared().short_windows[1];
        for n in 0..448 {
            assert_eq!(out[n], x[1024 + n]);
        }
        for n in 0..128 {
            assert_eq!(out[448 + n], x[1472 + n] * kbd_short[127 - n], "line {n}");
        }
        assert!(out[576..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn eight_short_windows_overlap_each_other() {
        // One short window's spectrum in window 3 only: its output sits at
        // 448 + 3 * 128 and spans 256 samples, rising with the sine shape.
        let mut filter = ChannelFilter::new();
        let mut spec = vec![0f32; 1024];
        spec[3 * 128 + 10] = 20000.0;
        let mut out = vec![0f32; 1024];
        filter.synthesise(WindowSequence::EightShort, false, &spec, &mut out);
        let mut x = vec![0f32; 256];
        shared().short.transform(&spec[384..512], &mut x);
        let sine = &shared().short_windows[0];
        let start = 448 + 3 * 128;
        assert!(out[..start].iter().all(|&v| v == 0.0));
        for n in 0..128 {
            assert_eq!(out[start + n], x[n] * sine[n]);
        }
        for n in 0..(1024 - start - 128) {
            assert_eq!(out[start + 128 + n], x[128 + n] * sine[127 - n]);
        }
    }

    #[test]
    fn overlap_add_rebuilds_a_constant_from_two_long_frames() {
        // A frame's spectrum, run through the filter bank twice in a row,
        // gives the first frame's tail plus the second frame's head.
        let mut filter = ChannelFilter::new();
        let mut spec = vec![0f32; 1024];
        spec[3] = 10000.0;
        let mut first = vec![0f32; 1024];
        let mut second = vec![0f32; 1024];
        filter.synthesise(WindowSequence::OnlyLong, false, &spec, &mut first);
        filter.synthesise(WindowSequence::OnlyLong, false, &spec, &mut second);
        let mut alone = ChannelFilter::new();
        let mut head = vec![0f32; 1024];
        alone.synthesise(WindowSequence::OnlyLong, false, &spec, &mut head);
        assert_eq!(first, head);
        // The second frame differs from the first by the overlap it carries.
        assert!(second.iter().zip(&first).any(|(a, b)| (a - b).abs() > 1e-4));
        filter.reset();
        let mut after_reset = vec![0f32; 1024];
        filter.synthesise(WindowSequence::OnlyLong, false, &spec, &mut after_reset);
        assert_eq!(after_reset, head);
    }
}
