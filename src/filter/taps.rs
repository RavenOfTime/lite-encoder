//! Filter kernels, and the table of weights ("taps") that says how much each
//! input sample along one axis adds to each output sample.

use crate::{Error, Result};

/// The most lobes a Lanczos kernel may have.
pub const MAX_LANCZOS_TAPS: u32 = 64;

/// The curve that weighs input samples by their distance from the output
/// sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kernel {
    /// The nearest input sample, unchanged.
    Point,
    /// A straight line between neighbours.
    Bilinear,
    /// The Mitchell-Netravali family of cubics. `b = c = 1/3` is their own
    /// recommendation, and `b = 0, c = 0.5` is Catmull-Rom.
    Bicubic { b: f64, c: f64 },
    /// A sinc windowed by a wider sinc, `taps` lobes to each side.
    Lanczos { taps: u32 },
    /// A cubic spline through six points.
    Spline36,
}

impl Kernel {
    /// Refuse parameters no useful table can come from.
    pub(crate) fn check(self) -> Result<()> {
        match self {
            Kernel::Lanczos { taps } if !(1..=MAX_LANCZOS_TAPS).contains(&taps) => {
                Err(Error::Spec(format!(
                    "lanczos has {taps} taps, and must have 1 to {MAX_LANCZOS_TAPS}"
                )))
            }
            // Past this the weights lose all precision long before they
            // overflow.
            Kernel::Bicubic { b, c } if !(b.abs() <= 100.0 && c.abs() <= 100.0) => Err(
                Error::Spec(format!("bicubic b {b} and c {c} must be within 100 of 0")),
            ),
            _ => Ok(()),
        }
    }

    /// The distance from which every weight is 0, in input samples.
    fn support(self) -> f64 {
        match self {
            Kernel::Point => 0.5,
            Kernel::Bilinear => 1.0,
            Kernel::Bicubic { .. } => 2.0,
            Kernel::Lanczos { taps } => f64::from(taps),
            Kernel::Spline36 => 3.0,
        }
    }

    /// The weight at `distance`, before the table is normalised.
    fn weight(self, distance: f64) -> f64 {
        let x = distance.abs();
        if x >= self.support() {
            return 0.0;
        }
        match self {
            Kernel::Point => 1.0,
            Kernel::Bilinear => 1.0 - x,
            Kernel::Bicubic { b, c } => {
                let sixths = if x < 1.0 {
                    ((12.0 - 9.0 * b - 6.0 * c) * x + (-18.0 + 12.0 * b + 6.0 * c)) * x * x
                        + (6.0 - 2.0 * b)
                } else {
                    (((-b - 6.0 * c) * x + (6.0 * b + 30.0 * c)) * x + (-12.0 * b - 48.0 * c)) * x
                        + (8.0 * b + 24.0 * c)
                };
                sixths / 6.0
            }
            Kernel::Lanczos { taps } => sinc(x) * sinc(x / f64::from(taps)),
            Kernel::Spline36 => {
                let t = x.fract();
                if x < 1.0 {
                    ((13.0 / 11.0 * t - 453.0 / 209.0) * t - 3.0 / 209.0) * t + 1.0
                } else if x < 2.0 {
                    ((-6.0 / 11.0 * t + 270.0 / 209.0) * t - 156.0 / 209.0) * t
                } else {
                    ((1.0 / 11.0 * t - 45.0 / 209.0) * t + 26.0 / 209.0) * t
                }
            }
        }
    }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let angle = std::f64::consts::PI * x;
    angle.sin() / angle
}

/// Where a plane's samples sit within the luma samples they span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Siting {
    /// On the first luma sample. Horizontal chroma, the "left" of MPEG-2.
    First,
    /// In the middle of the luma samples. Vertical chroma.
    Middle,
}

/// One axis of one plane's resize. Sizes are the picture's, in luma samples,
/// so that a chroma plane of an odd-sized picture still lines up with its
/// luma.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Axis {
    pub input: u32,
    pub output: u32,
    /// Luma samples per sample of the plane, 1 or 2.
    pub in_step: u32,
    pub out_step: u32,
    pub siting: Siting,
}

impl Axis {
    /// Samples along this axis of the input plane.
    pub fn input_len(&self) -> usize {
        self.input.div_ceil(self.in_step) as usize
    }

    pub fn output_len(&self) -> usize {
        self.output.div_ceil(self.out_step) as usize
    }

    /// Whether every output sample sits exactly on the input sample with the
    /// same number.
    pub fn is_identity(&self) -> bool {
        self.scale() == 1.0 && self.shift() == 0.0
    }

    /// Output samples to one input sample.
    fn scale(&self) -> f64 {
        let (input, output) = (f64::from(self.input), f64::from(self.output));
        (output / f64::from(self.out_step)) / (input / f64::from(self.in_step))
    }

    /// How far the siting moves every output sample, in input samples.
    fn shift(&self) -> f64 {
        // How far a sample sits before the middle of the luma samples it
        // spans, in samples of its own plane.
        let lead = |step: u32| match self.siting {
            Siting::First => f64::from(step - 1) * 0.25,
            Siting::Middle => 0.0,
        };
        lead(self.in_step) - lead(self.out_step) / self.scale()
    }

    /// Where output sample `i` sits in the input plane, counted from the
    /// plane's edge: the middle of input sample `k` is at `k + 0.5`.
    ///
    /// The order of the operations here and in `shift` decides which way
    /// rounding pushes an output sample right between two input samples, and
    /// with it which one the point kernel takes. This order takes the same one
    /// as zimg.
    fn position(&self, i: usize) -> f64 {
        (i as f64 + 0.5) / self.scale() + self.shift()
    }
}

/// The weights of one output sample: input samples `start..start + len`.
#[derive(Debug, Clone, PartialEq)]
struct Window {
    start: usize,
    weights: Vec<f64>,
}

/// The input sample to read for position `k`, which may lie outside the
/// `len` samples there are. The picture is mirrored at its edges with the edge
/// sample repeated, as zimg does. A position too far out for one mirror image
/// reads the far edge.
fn mirrored(k: i64, len: usize) -> usize {
    let len = len as i64;
    let inside = if k < 0 {
        -1 - k
    } else if k >= len {
        2 * len - 1 - k
    } else {
        k
    };
    inside.clamp(0, len - 1) as usize
}

fn window(axis: &Axis, kernel: Kernel, i: usize, inputs: usize) -> Result<Window> {
    let position = axis.position(i);
    if kernel == Kernel::Point {
        return Ok(Window {
            start: (position.max(0.0) as usize).min(inputs - 1),
            weights: vec![1.0],
        });
    }
    let centre = position - 0.5;
    // Shrinking stretches the kernel, so that every input sample counts.
    let stretch = axis.scale().recip().max(1.0);
    let reach = kernel.support() * stretch;
    let (first, last) = ((centre - reach).ceil() as i64, (centre + reach).floor() as i64);
    let places = (first..=last).map(|k| mirrored(k, inputs));
    let start = places.clone().min().unwrap_or(0);
    let end = places.clone().max().unwrap_or(0);
    let mut weights = vec![0.0; end + 1 - start];
    let mut total = 0.0;
    for (k, place) in (first..=last).zip(places) {
        let weight = kernel.weight((k as f64 - centre) / stretch);
        weights[place - start] += weight;
        total += weight;
    }
    for weight in &mut weights {
        *weight /= total;
    }
    if !weights.iter().all(|w| w.abs() < 1e6) {
        return Err(Error::Spec(format!(
            "the weights of {kernel:?} cancel out from {inputs} to {} samples",
            axis.output_len()
        )));
    }
    Ok(Window { start, weights })
}

/// The weights along one axis for every output sample, as the passes read
/// them: `f32`, all windows of one length, and all inside the input.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Taps {
    /// How many weights each output sample has.
    pub count: usize,
    /// The first input sample of each output sample's window.
    pub starts: Vec<usize>,
    /// `count` weights for each output sample.
    pub weights: Vec<f32>,
}

impl Taps {
    pub fn new(axis: &Axis, kernel: Kernel) -> Result<Taps> {
        let inputs = axis.input_len();
        let windows = (0..axis.output_len())
            .map(|i| window(axis, kernel, i, inputs))
            .collect::<Result<Vec<_>>>()?;
        let longest = windows.iter().map(|w| w.weights.len()).max().unwrap_or(1);
        // Whole groups of four are the fastest to add up.
        let count = match longest {
            1 => 1,
            _ => longest.next_multiple_of(4).min(inputs),
        };
        let mut taps = Taps {
            count,
            starts: Vec::with_capacity(windows.len()),
            weights: vec![0.0; count * windows.len()],
        };
        for (window, padded) in windows.iter().zip(taps.weights.chunks_exact_mut(count)) {
            let start = window.start.min(inputs - count);
            taps.starts.push(start);
            for (to, &from) in padded[window.start - start..].iter_mut().zip(&window.weights) {
                *to = from as f32;
            }
        }
        Ok(taps)
    }

    /// The input samples output sample `i` is made of, with their weights.
    pub fn window(&self, i: usize) -> impl Iterator<Item = (usize, f32)> + '_ {
        let weights = &self.weights[i * self.count..(i + 1) * self.count];
        let samples = (self.starts[i]..).zip(weights.iter().copied());
        samples.filter(|&(_, weight)| weight != 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KERNELS: [Kernel; 6] = [
        Kernel::Point,
        Kernel::Bilinear,
        Kernel::Bicubic {
            b: 1.0 / 3.0,
            c: 1.0 / 3.0,
        },
        Kernel::Bicubic { b: 0.0, c: 0.5 },
        Kernel::Lanczos { taps: 3 },
        Kernel::Spline36,
    ];

    fn axis(input: u32, output: u32) -> Axis {
        Axis {
            input,
            output,
            in_step: 1,
            out_step: 1,
            siting: Siting::First,
        }
    }

    /// All weights of output sample `i`, with zeros for the rest of the input.
    fn weights(axis: &Axis, kernel: Kernel, i: usize) -> Vec<f64> {
        let taps = Taps::new(axis, kernel).unwrap();
        let mut all = vec![0.0; axis.input_len()];
        for (k, weight) in taps.window(i) {
            all[k] += f64::from(weight);
        }
        all
    }

    fn assert_close(got: &[f64], want: &[f64]) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-5, "got {got:?}, want {want:?}");
        }
    }

    #[test]
    fn taps_sum_to_one_and_stay_inside_the_input() {
        for kernel in KERNELS {
            for (input, output) in [(64, 64), (64, 90), (64, 640), (64, 40), (64, 7), (64, 1), (1, 9)] {
                for (in_step, out_step) in [(1, 1), (2, 1), (1, 2), (2, 2)] {
                    let axis = Axis {
                        in_step,
                        out_step,
                        ..axis(input, output)
                    };
                    let taps = Taps::new(&axis, kernel).unwrap();
                    assert_eq!(taps.starts.len(), axis.output_len());
                    for (start, weights) in
                        taps.starts.iter().zip(taps.weights.chunks_exact(taps.count))
                    {
                        let sum: f64 = weights.iter().map(|&w| f64::from(w)).sum();
                        assert!((sum - 1.0).abs() < 1e-5, "{kernel:?} {axis:?}: {sum}");
                        assert!(start + taps.count <= axis.input_len());
                    }
                }
            }
        }
    }

    /// From 12 to 24 samples, output 11 sits at (11 + 0.5) / 2 - 0.5 = 5.25:
    /// 0.25 past sample 5. The weights are the kernel at 2.25, 1.25, 0.25,
    /// 0.75, 1.75 and 2.75, divided by their sum.
    #[test]
    fn lanczos_3_at_a_quarter() {
        // sinc(x) * sinc(x / 3), which add up to 0.996972:
        let raw = [0.030021, -0.132871, 0.890067, 0.270190, -0.067791, 0.007356];
        let mut want = [0.0; 12];
        for (want, raw) in want[3..9].iter_mut().zip(raw) {
            *want = raw / 0.996972;
        }
        assert_close(&weights(&axis(12, 24), Kernel::Lanczos { taps: 3 }, 11), &want);
    }

    /// The same place as above. With b = c = 1/3 the cubic is
    /// (7x^3 - 12x^2 + 16/3) / 6 up to 1, and
    /// (-7/3 x^3 + 12x^2 - 20x + 32/3) / 6 from 1 to 2.
    #[test]
    fn bicubic_at_a_quarter() {
        let third = 1.0 / 3.0;
        let mut want = [0.0; 12];
        want[4] = -0.0234375; // at 1.25
        want[5] = 0.7821181; // at 0.25
        want[6] = 0.2560764; // at 0.75
        want[7] = -0.0147569; // at 1.75
        let kernel = Kernel::Bicubic { b: third, c: third };
        assert_close(&weights(&axis(12, 24), kernel, 11), &want);
    }

    /// Halfway between samples, worked out from the three cubics.
    #[test]
    fn spline36_halfway() {
        let at = |x: f64| Kernel::Spline36.weight(x);
        // ((13/11 / 2 - 453/209) / 2 - 3/209) / 2 + 1
        assert!((at(0.5) - 0.5986842).abs() < 1e-6);
        // ((-6/11 / 2 + 270/209) / 2 - 156/209) / 2
        assert!((at(-1.5) - -0.1184211).abs() < 1e-6);
        // ((1/11 / 2 - 45/209) / 2 + 26/209) / 2
        assert!((at(2.5) - 0.0197368).abs() < 1e-6);
        assert_eq!((at(0.0), at(1.0), at(2.0), at(3.0)), (1.0, 0.0, 0.0, 0.0));
    }

    /// Shrinking by 4 makes the triangle 4 samples wide on each side.
    #[test]
    fn shrinking_stretches_the_kernel() {
        // Output 1 of 3 is at 1.5 * 4 - 0.5 = 5.5. The weights are
        // 1 - d / 4 for d = 0.5, 1.5, 2.5 and 3.5, on both sides, and add up
        // to 4.
        let half = [0.125, 0.375, 0.625, 0.875];
        let mut want = [0.0; 12];
        for (d, weight) in half.iter().enumerate() {
            want[2 + d] = weight / 4.0;
            want[9 - d] = weight / 4.0;
        }
        assert_close(&weights(&axis(12, 3), Kernel::Bilinear, 1), &want);
    }

    #[test]
    fn positions_past_the_edge_mirror_once() {
        let read: Vec<usize> = (-5..8).map(|k| mirrored(k, 3)).collect();
        // The edge sample is repeated: -1 is 0 again. A second mirror image
        // would turn back inwards, but these stay on the edge.
        assert_eq!(read, [2, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 0]);
    }

    /// 4:2:0 chroma sits on the even luma columns and between the luma rows.
    #[test]
    fn chroma_positions() {
        let to_luma = |siting| Axis {
            in_step: 2,
            siting,
            ..axis(8, 8)
        };
        let places = |axis: Axis| -> Vec<f64> { (0..4).map(|i| axis.position(i) - 0.5).collect() };
        assert_eq!(places(to_luma(Siting::First)), [0.0, 0.5, 1.0, 1.5]);
        assert_eq!(places(to_luma(Siting::Middle)), [-0.25, 0.25, 0.75, 1.25]);
        let from_luma = |siting| Axis {
            out_step: 2,
            siting,
            ..axis(8, 8)
        };
        assert_eq!(places(from_luma(Siting::First)), [0.0, 2.0, 4.0, 6.0]);
        assert_eq!(places(from_luma(Siting::Middle)), [0.5, 2.5, 4.5, 6.5]);
        // Halved chroma of a picture that shrinks by 2: output sample 1 is on
        // output column 2, in the middle of input columns 4 and 5, which is
        // chroma sample 2.25.
        let both = Axis {
            in_step: 2,
            out_step: 2,
            ..axis(16, 8)
        };
        assert_eq!(both.position(1) - 0.5, 2.25);
    }

    #[test]
    fn same_places_are_no_resize() {
        assert!(axis(7, 7).is_identity());
        assert!(!axis(7, 8).is_identity());
        // Two rows of 4:4:4 are where the two chroma rows of a four-row 4:2:0
        // picture go, but two columns are not.
        let halved = |siting| Axis {
            out_step: 2,
            siting,
            ..axis(2, 4)
        };
        assert!(halved(Siting::Middle).is_identity());
        assert!(!halved(Siting::First).is_identity());
    }

    #[test]
    fn useless_kernels_are_refused() {
        for kernel in [
            Kernel::Lanczos { taps: 0 },
            Kernel::Lanczos { taps: 65 },
            Kernel::Bicubic { b: f64::NAN, c: 0.0 },
            Kernel::Bicubic { b: 0.0, c: 1e300 },
        ] {
            assert!(matches!(kernel.check(), Err(Error::Spec(_))), "{kernel:?}");
        }
    }
}
