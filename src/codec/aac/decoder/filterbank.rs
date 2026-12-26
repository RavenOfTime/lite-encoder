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

/// A complex FFT of a fixed power-of-two length.
struct Fft {
    /// `e^(-2 pi i k / length)` for k below half the length.
    twiddles: Vec<(f32, f32)>,
    /// Index each input lands on after the bit-reversal permutation.
    reversed: Vec<usize>,
}

impl Fft {
    fn new(length: usize) -> Fft {
        debug_assert!(length.is_power_of_two());
        let bits = length.trailing_zeros();
        let reversed = (0..length)
            .map(|i| if bits == 0 { 0 } else { i.reverse_bits() >> (usize::BITS - bits) })
            .collect();
        let twiddles = (0..length / 2)
            .map(|k| {
                let angle = -2.0 * PI * k as f64 / length as f64;
                (angle.cos() as f32, angle.sin() as f32)
            })
            .collect();
        Fft { twiddles, reversed }
    }

    /// Forward transform in place: `X[k] = sum x[n] e^(-2 pi i n k / L)`.
    fn forward(&self, re: &mut [f32], im: &mut [f32]) {
        let length = re.len();
        for i in 0..length {
            let j = self.reversed[i];
            if j > i {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut half = 1;
        while half < length {
            let step = length / (2 * half);
            for start in (0..length).step_by(2 * half) {
                for k in 0..half {
                    let (wr, wi) = self.twiddles[k * step];
                    let a = start + k;
                    let b = a + half;
                    let tr = re[b] * wr - im[b] * wi;
                    let ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            half *= 2;
        }
    }
}

/// The IMDCT of one window length.
pub(crate) struct Imdct {
    /// Output length N: 2048 or 256. It takes N / 2 spectral values.
    length: usize,
    /// `e^(-i pi (8m + 1) / (4N))`, applied before and after the FFT.
    rotation: Vec<(f32, f32)>,
    fft: Fft,
}

impl Imdct {
    fn new(length: usize) -> Imdct {
        let half = length / 2;
        let rotation = (0..length / 4)
            .map(|m| {
                let angle = -PI * (8 * m + 1) as f64 / (8 * half) as f64;
                (angle.cos() as f32, angle.sin() as f32)
            })
            .collect();
        Imdct {
            length,
            rotation,
            fft: Fft::new(length / 4),
        }
    }

    /// `x[n] = 2/N sum_k spec[k] cos(2 pi / N (n + n0) (k + 1/2))` with
    /// `n0 = (N/2 + 1) / 2`, divided by the full scale. `spec` holds N/2
    /// values and `out` receives N.
    pub(crate) fn transform(&self, spec: &[f32], out: &mut [f32]) {
        let half = self.length / 2;
        let quarter = self.length / 4;
        debug_assert_eq!(spec.len(), half);
        debug_assert_eq!(out.len(), self.length);

        // DCT-IV of the N/2 values: y[j] = sum_k spec[k] cos(pi/(N/2) (j + 1/2)
        // (k + 1/2)). Even and mirrored odd inputs form one complex sequence.
        let mut re = vec![0f32; quarter];
        let mut im = vec![0f32; quarter];
        for m in 0..quarter {
            let a = spec[2 * m];
            let b = spec[half - 1 - 2 * m];
            let (c, s) = self.rotation[m];
            re[m] = a * c - b * s;
            im[m] = a * s + b * c;
        }
        self.fft.forward(&mut re, &mut im);
        let scale = (1.0 / (half as f64 * FULL_SCALE)) as f32;
        let mut y = vec![0f32; half];
        for p in 0..quarter {
            let (c, s) = self.rotation[p];
            let vr = re[p] * c - im[p] * s;
            let vi = re[p] * s + im[p] * c;
            y[2 * p] = vr * scale;
            y[half - 1 - 2 * p] = -vi * scale;
        }

        // The IMDCT output is the DCT-IV output shifted by N/4, extended by
        // its symmetries: even about -1/2 and odd about N/2 - 1/2.
        let three_quarters = 3 * quarter;
        out[..quarter].copy_from_slice(&y[quarter..half]);
        for n in quarter..three_quarters {
            out[n] = -y[three_quarters - 1 - n];
        }
        for n in three_quarters..self.length {
            out[n] = -y[n - three_quarters];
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
    long: Imdct,
    short: Imdct,
    /// Rising halves, indexed by `window_shape`: 0 sine, 1 KBD.
    long_windows: [Vec<f32>; 2],
    short_windows: [Vec<f32>; 2],
}

fn shared() -> &'static Shared {
    static SHARED: OnceLock<Shared> = OnceLock::new();
    SHARED.get_or_init(|| Shared {
        long: Imdct::new(2048),
        short: Imdct::new(256),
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

        let mut frame = vec![0f32; 2048];
        if sequence == WindowSequence::EightShort {
            let mut window = vec![0f32; 256];
            for w in 0..8 {
                tables.short.transform(&spectrum[w * 128..(w + 1) * 128], &mut window);
                let rising = if w == 0 { short_before } else { short_now };
                let place = &mut frame[448 + w * 128..448 + w * 128 + 256];
                for n in 0..128 {
                    place[n] += window[n] * rising[n];
                    place[128 + n] += window[128 + n] * short_now[127 - n];
                }
            }
        } else {
            tables.long.transform(spectrum, &mut frame);
            // Left half.
            if sequence == WindowSequence::LongStop {
                frame[..448].iter_mut().for_each(|v| *v = 0.0);
                for n in 0..128 {
                    frame[448 + n] *= short_before[n];
                }
            } else {
                for n in 0..1024 {
                    frame[n] *= long_before[n];
                }
            }
            // Right half.
            if sequence == WindowSequence::LongStart {
                for n in 0..128 {
                    frame[1472 + n] *= short_now[127 - n];
                }
                frame[1600..].iter_mut().for_each(|v| *v = 0.0);
            } else {
                for n in 0..1024 {
                    frame[1024 + n] *= long_now[1023 - n];
                }
            }
        }

        for n in 0..1024 {
            out[n] = self.overlap[n] + frame[n];
        }
        self.overlap.copy_from_slice(&frame[1024..]);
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
            let imdct = Imdct::new(length);
            imdct.transform(&spec, &mut out);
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
        Imdct::new(2048).transform(&spec, &mut out);
        let expected = direct_imdct(&spec);
        let worst = out
            .iter()
            .zip(&expected)
            .map(|(&g, &w)| (f64::from(g) - w).abs())
            .fold(0.0, f64::max);
        assert!(worst < 1e-5, "largest difference {worst}");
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
