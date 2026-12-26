//! The inverse MDCT with its overlapping window (RFC 6716, section 4.3.7).
//!
//! A block of M coefficients goes through a type IV cosine transform, done with
//! a complex FFT of M/2 points. Its output is one half of the block, the other
//! half being a mirror image; the window overlaps it with its neighbours over
//! only 120 samples, whatever M is.

use std::f64::consts::PI;
use std::sync::LazyLock;

/// Samples over which two blocks overlap, and the size of the smallest block.
pub(crate) const OVERLAP: usize = 120;
/// Coefficients in the largest block, 20 ms.
pub(crate) const MAX_BLOCK: usize = 960;

/// The rising half of the window. Its square and its mirror image's add up to 1.
pub(crate) static WINDOW: LazyLock<[f32; OVERLAP]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        let inner = (PI / 2.0 * (i as f64 + 0.5) / OVERLAP as f64).sin();
        (PI / 2.0 * inner * inner).sin() as f32
    })
});

/// Transforms for blocks of `120 << i` samples.
pub(crate) static TRANSFORMS: LazyLock<[Transform; 4]> =
    LazyLock::new(|| std::array::from_fn(|i| Transform::new(OVERLAP << i)));

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Complex {
    pub(crate) re: f32,
    pub(crate) im: f32,
}

impl Complex {
    /// `e^(i * angle)`.
    fn unit(angle: f64) -> Self {
        Complex {
            re: angle.cos() as f32,
            im: angle.sin() as f32,
        }
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Complex {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        Complex {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }

    #[inline(always)]
    pub(crate) fn mul(self, other: Self) -> Self {
        Complex {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }

    #[inline(always)]
    fn scale(self, by: f32) -> Self {
        Complex {
            re: self.re * by,
            im: self.im * by,
        }
    }

    /// Times -i.
    #[inline(always)]
    fn turn(self) -> Self {
        Complex {
            re: self.im,
            im: -self.re,
        }
    }
}

/// One pass of the FFT: `radix` points at a time.
struct Pass {
    radix: usize,
    /// For each group, the factors of outputs 1 to `radix - 1`.
    twiddles: Vec<Complex>,
}

pub(crate) struct Transform {
    /// `e^(-i * pi * (8n + 1) / 8M)`: applied before and after the FFT.
    pub(crate) turns: Vec<Complex>,
    passes: Vec<Pass>,
}

impl Transform {
    fn new(block: usize) -> Self {
        let points = block / 2;
        let turns = (0..points)
            .map(|n| Complex::unit(-PI * (8 * n + 1) as f64 / (8 * block) as f64))
            .collect();
        let mut passes = Vec::new();
        let mut size = points;
        while size > 1 {
            // 5 and 3 first, so that the long inner loops of the last passes are
            // the cheap ones.
            let radix = [5, 3, 4, 2]
                .into_iter()
                .find(|&radix| size.is_multiple_of(radix))
                .expect("block sizes are 120 times a power of two");
            let twiddles = (0..size / radix)
                .flat_map(|group| (1..radix).map(move |output| group * output))
                .map(|turn| Complex::unit(-2.0 * PI * turn as f64 / size as f64))
                .collect();
            passes.push(Pass { radix, twiddles });
            size /= radix;
        }
        Transform { turns, passes }
    }

    /// The FFT, without scaling. Each pass goes from one buffer to the other
    /// (Stockham's way), which leaves the output in order; returns the one that
    /// ends up with it.
    pub(crate) fn fft<'a>(&self, mut from: &'a mut [Complex], mut to: &'a mut [Complex]) -> &'a [Complex] {
        let mut stride = 1;
        for pass in &self.passes {
            match pass.radix {
                2 => pass2(from, to, stride, &pass.twiddles),
                3 => pass3(from, to, stride, &pass.twiddles),
                4 => pass4(from, to, stride, &pass.twiddles),
                _ => pass5(from, to, stride, &pass.twiddles),
            }
            stride *= pass.radix;
            std::mem::swap(&mut from, &mut to);
        }
        from
    }
}

/// Splits `data` into `N` parts of the same size.
#[inline(always)]
fn parts<const N: usize>(data: &[Complex]) -> [&[Complex]; N] {
    let size = data.len() / N;
    std::array::from_fn(|i| &data[i * size..(i + 1) * size])
}

#[inline(always)]
fn parts_mut<const N: usize>(data: &mut [Complex]) -> [&mut [Complex]; N] {
    let mut chunks = data.chunks_exact_mut(data.len() / N);
    std::array::from_fn(|_| chunks.next().expect("N parts"))
}

fn pass2(from: &[Complex], to: &mut [Complex], stride: usize, twiddles: &[Complex]) {
    let [a, b] = parts::<2>(from);
    let groups = a.chunks_exact(stride).zip(b.chunks_exact(stride));
    for ((out, (a, b)), &w) in to.chunks_exact_mut(2 * stride).zip(groups).zip(twiddles) {
        let [out0, out1] = parts_mut::<2>(out);
        for i in 0..stride {
            out0[i] = a[i].add(b[i]);
            out1[i] = a[i].sub(b[i]).mul(w);
        }
    }
}

fn pass3(from: &[Complex], to: &mut [Complex], stride: usize, twiddles: &[Complex]) {
    const SIN: f32 = 0.866_025_4;
    let input = parts::<3>(from);
    let twiddles = twiddles.as_chunks::<2>().0;
    for (group, (out, w)) in to.chunks_exact_mut(3 * stride).zip(twiddles).enumerate() {
        let [a, b, c] = input.map(|part| &part[group * stride..][..stride]);
        let [out0, out1, out2] = parts_mut::<3>(out);
        for i in 0..stride {
            let sum = b[i].add(c[i]);
            let across = b[i].sub(c[i]).scale(SIN).turn();
            let centre = a[i].sub(sum.scale(0.5));
            out0[i] = a[i].add(sum);
            out1[i] = centre.add(across).mul(w[0]);
            out2[i] = centre.sub(across).mul(w[1]);
        }
    }
}

fn pass4(from: &[Complex], to: &mut [Complex], stride: usize, twiddles: &[Complex]) {
    let input = parts::<4>(from);
    let twiddles = twiddles.as_chunks::<3>().0;
    for (group, (out, w)) in to.chunks_exact_mut(4 * stride).zip(twiddles).enumerate() {
        let [a, b, c, d] = input.map(|part| &part[group * stride..][..stride]);
        let [out0, out1, out2, out3] = parts_mut::<4>(out);
        for i in 0..stride {
            let (even, even_across) = (a[i].add(c[i]), a[i].sub(c[i]));
            let (odd, odd_across) = (b[i].add(d[i]), b[i].sub(d[i]).turn());
            out0[i] = even.add(odd);
            out1[i] = even_across.add(odd_across).mul(w[0]);
            out2[i] = even.sub(odd).mul(w[1]);
            out3[i] = even_across.sub(odd_across).mul(w[2]);
        }
    }
}

fn pass5(from: &[Complex], to: &mut [Complex], stride: usize, twiddles: &[Complex]) {
    // Cosines and sines of 72 and 144 degrees.
    const COS1: f32 = 0.309_017;
    const COS2: f32 = -0.809_017;
    const SIN1: f32 = 0.951_056_5;
    const SIN2: f32 = 0.587_785_25;
    let input = parts::<5>(from);
    let twiddles = twiddles.as_chunks::<4>().0;
    for (group, (out, w)) in to.chunks_exact_mut(5 * stride).zip(twiddles).enumerate() {
        let [a, b, c, d, e] = input.map(|part| &part[group * stride..][..stride]);
        let [out0, out1, out2, out3, out4] = parts_mut::<5>(out);
        for i in 0..stride {
            let (outer, outer_across) = (b[i].add(e[i]), b[i].sub(e[i]));
            let (inner, inner_across) = (c[i].add(d[i]), c[i].sub(d[i]));
            let centre1 = a[i].add(outer.scale(COS1)).add(inner.scale(COS2));
            let centre2 = a[i].add(outer.scale(COS2)).add(inner.scale(COS1));
            let across1 = outer_across.scale(SIN1).add(inner_across.scale(SIN2)).turn();
            let across2 = outer_across.scale(SIN2).sub(inner_across.scale(SIN1)).turn();
            out0[i] = a[i].add(outer).add(inner);
            out1[i] = centre1.add(across1).mul(w[0]);
            out2[i] = centre2.add(across2).mul(w[1]);
            out3[i] = centre2.sub(across2).mul(w[2]);
            out4[i] = centre1.sub(across1).mul(w[3]);
        }
    }
}

/// Working memory for the transform.
#[derive(Clone)]
pub(crate) struct Workspace(pub(crate) [[Complex; MAX_BLOCK / 2]; 2]);

impl Workspace {
    pub(crate) fn new() -> Self {
        Workspace([[Complex::default(); MAX_BLOCK / 2]; 2])
    }
}

/// Turns one block back into samples. The block has as many coefficients as
/// `out` has samples, and they are `step` apart in `coefficients`: short blocks
/// are interleaved.
///
/// `tail` is the windowed end of the block before, which overlaps the first 120
/// samples of `out`; it takes the end of this one.
pub(crate) fn inverse(
    work: &mut Workspace,
    coefficients: &[f32],
    step: usize,
    out: &mut [f32],
    tail: &mut [f32; OVERLAP],
) {
    let block = out.len();
    let points = block / 2;
    let transform = &TRANSFORMS[(block / OVERLAP).trailing_zeros() as usize];
    let [first, second] = &mut work.0;
    let (first, second) = (&mut first[..points], &mut second[..points]);

    // Even coefficients from the bottom are the real parts, odd ones from the top
    // the imaginary parts.
    for (n, (value, &turn)) in first.iter_mut().zip(&transform.turns).enumerate() {
        *value = Complex {
            re: coefficients[2 * n * step],
            im: coefficients[(block - 1 - 2 * n) * step],
        }
        .mul(turn);
    }
    let spectrum = transform.fft(first, second);

    // One more turn gives the cosine transform c[]: even outputs from the bottom,
    // odd ones (negated) from the top.
    let mut cosines = [0.0f32; MAX_BLOCK];
    let cosines = &mut cosines[..block];
    for (n, (&value, &turn)) in spectrum.iter().zip(&transform.turns).enumerate() {
        let value = value.mul(turn);
        cosines[2 * n] = value.re;
        cosines[block - 1 - 2 * n] = -value.im;
    }

    // The block is twice as long as c[], and starts with the upper half of it,
    // then all of it backwards and negated, then the lower half negated. The
    // window is zero up to 60 samples before the first turning point, and from 60
    // samples after the second.
    const HALF: usize = OVERLAP / 2;
    let window = &*WINDOW;
    let first = &cosines[block - HALF..];
    for i in 0..HALF {
        let mirror = OVERLAP - 1 - i;
        out[i] = tail[i] + window[i] * first[i];
        out[mirror] = tail[mirror] - window[mirror] * first[i];
    }
    let middle = cosines[HALF..block - HALF].iter().rev();
    for (value, &source) in out[OVERLAP..].iter_mut().zip(middle) {
        *value = -source;
    }
    for i in 0..HALF {
        tail[HALF - 1 - i] = -window[HALF + i] * cosines[i];
        tail[HALF + i] = -window[HALF - 1 - i] * cosines[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_keeps_the_power() {
        for i in 0..OVERLAP {
            let (rising, falling) = (WINDOW[i], WINDOW[OVERLAP - 1 - i]);
            assert!((rising * rising + falling * falling - 1.0).abs() < 1e-6);
            assert!(i == 0 || rising > WINDOW[i - 1]);
        }
        // Section 4.3.7's formula, at its middle.
        let middle = (WINDOW[59] + WINDOW[60]) / 2.0;
        assert!((middle - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3);
    }

    /// The definition: 2M samples of one block of M coefficients, windowed. Only
    /// the 120 samples around each quarter are faded.
    fn slow_inverse(coefficients: &[f32]) -> Vec<f64> {
        let block = coefficients.len();
        let flat = (block - OVERLAP) / 2;
        let window = |n: usize| match n.checked_sub(flat) {
            None => 0.0,
            Some(n) if n < OVERLAP => f64::from(WINDOW[n]),
            Some(_) => 1.0,
        };
        (0..2 * block)
            .map(|n| {
                let sum: f64 = coefficients
                    .iter()
                    .enumerate()
                    .map(|(k, &value)| {
                        let phase = (2 * n + 1 + block) as f64 * (2 * k + 1) as f64;
                        // Whole turns off first, to keep the angle exact.
                        let turn = (phase % (8 * block) as f64) / (4 * block) as f64;
                        f64::from(value) * (PI * turn).cos()
                    })
                    .sum();
                sum * window(n) * window(2 * block - 1 - n)
            })
            .collect()
    }

    #[test]
    fn matches_the_direct_sum() {
        let mut work = Workspace::new();
        for (block, step) in [(120, 1), (240, 1), (480, 1), (960, 1), (120, 8), (120, 2)] {
            // Numbers without a pattern, `step` apart with others between them.
            let mut seed = 1u32;
            let spectrum: Vec<f32> = (0..block * step)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed as i32 >> 16) as f32 / 32768.0
                })
                .collect();
            let coefficients: Vec<f32> = spectrum.iter().copied().step_by(step).collect();
            let expected = slow_inverse(&coefficients);

            let mut out = vec![0.0; block];
            let before: [f32; OVERLAP] = std::array::from_fn(|i| i as f32);
            let mut tail = before;
            inverse(&mut work, &spectrum, step, &mut out, &mut tail);
            let start = (block - OVERLAP) / 2;
            for (i, &value) in out.iter().chain(&tail).enumerate() {
                let old = if i < OVERLAP { before[i] } else { 0.0 };
                let want = expected[start + i] + f64::from(old);
                let error = (f64::from(value) - want).abs();
                assert!(error < 3e-5, "{block} {step} {i}: {value} not {want}");
            }
        }
    }
}
