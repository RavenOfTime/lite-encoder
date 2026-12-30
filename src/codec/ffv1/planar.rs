//! Pictures as studio codecs have them, with any kind of chroma and up to 16
//! bits, and the way from there to the 4:2:0 pictures that everything else here
//! takes. FFV1 and ProRes share this.

use std::time::Duration;

use crate::avx2::{self, Kernel};
use crate::codec::jpeg::YuvKind;
use crate::filter::{Matrix, Range};
use crate::media::{DeepFrame, Frame};

/// What the planes of a picture are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Colours {
    Grey,
    /// Y, Cb and Cr. A sample of chroma stands for `1 << across` columns and
    /// `1 << down` rows: 1 and 1 for 4:2:0, 1 and 0 for 4:2:2.
    Yuv { across: u32, down: u32 },
    /// Green, blue and red, in this order.
    Rgb,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub colours: Colours,
    /// Whether the last plane says how opaque the picture is.
    pub alpha: bool,
}

impl Layout {
    pub const YUV420: Layout = Layout { colours: Colours::Yuv { across: 1, down: 1 }, alpha: false };

    pub fn planes(self) -> usize {
        usize::from(self.alpha) + if self.colours == Colours::Grey { 1 } else { 3 }
    }

    /// How often a plane halves the width and the height.
    pub fn shifts(self, plane: usize) -> (u32, u32) {
        match self.colours {
            Colours::Yuv { across, down } if plane == 1 || plane == 2 => (across, down),
            _ => (0, 0),
        }
    }

    /// Width and height of a plane of a picture, or part of one, of this size.
    pub fn plane_size(self, plane: usize, (width, height): (usize, usize)) -> (usize, usize) {
        let (across, down) = self.shifts(plane);
        (width.div_ceil(1 << across), height.div_ceil(1 << down))
    }
}

/// A picture with all that was coded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Planar {
    pub pts: Duration,
    pub width: u32,
    pub height: u32,
    pub layout: Layout,
    /// Bits of a sample, which are the low ones.
    pub bits: u32,
    /// The rows of each plane, one after the other without anything between them.
    pub planes: Vec<Vec<u16>>,
    /// As in [`Frame`].
    pub concealed_macroblocks: u32,
}

/// What a decoder makes of the pictures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Form {
    /// [`Frame`]: 8 bits, 4:2:0.
    #[default]
    Eight,
    /// [`DeepFrame`], 4:2:0 too, for pictures with more than 8 bits, and
    /// [`Frame`] for others.
    Deep,
    /// [`Planar`]: nothing is lost.
    Whole,
}

/// A picture in the [`Form`] that was asked for.
#[derive(Debug, Clone)]
pub enum AnyPicture {
    Eight(Frame),
    Deep(DeepFrame),
    Whole(Planar),
}

/// The order in which the samples of a 4x4 square are rounded up, as for the
/// deep pictures of H.265.
const ORDER: [[u16; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];

/// How sums of samples become samples of fewer bits.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Narrow {
    /// What to add to every fourth sample, beginning with the first four.
    up: [u16; 4],
    shift: u32,
    most: u16,
}

impl Narrow {
    /// For row `y` with sums of `1 << count` samples of `bits` each, down to
    /// `wanted` bits.
    ///
    /// Sums of deep samples are dithered on the way to 8 bits: the part that is
    /// lost decides how many of a small square of samples are rounded up. A sky
    /// then keeps its smooth gradient and gets no steps. All others are rounded;
    /// 10 bits are enough not to show steps.
    pub(crate) fn new(bits: u32, count: u32, wanted: u32, y: usize) -> Narrow {
        let shift = bits + count - wanted;
        let up = if wanted == 8 && bits > 8 {
            ORDER[y % 4].map(|place| ((u32::from(place) << shift) >> 4) as u16)
        } else {
            [((1u32 << shift) >> 1) as u16; 4]
        };
        Narrow { up, shift, most: ((1u32 << wanted) - 1) as u16 }
    }

    #[inline(always)]
    fn sample(self, x: usize, sum: u32) -> u16 {
        ((sum + u32::from(self.up[x % 4])) >> self.shift).min(self.most.into()) as u16
    }
}

/// A sample of a finished picture.
pub(crate) trait Sample: Copy + Default + Send + 'static {
    fn from_u16(value: u16) -> Self;
}

impl Sample for u8 {
    #[inline(always)]
    fn from_u16(value: u16) -> u8 {
        value as u8
    }
}

impl Sample for u16 {
    #[inline(always)]
    fn from_u16(value: u16) -> u16 {
        value
    }
}

/// A row out of one row of as many samples.
struct Straight<'a, S> {
    out: &'a mut [S],
    row: &'a [u16],
    narrow: Narrow,
}

impl<S: Sample> Kernel for Straight<'_, S> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Straight { out, row, narrow } = self;
        for (out, row) in out.chunks_mut(16).zip(row.chunks(16)) {
            for (x, (out, &sample)) in out.iter_mut().zip(row).enumerate() {
                *out = S::from_u16(narrow.sample(x, sample.into()));
            }
        }
    }
}

/// A row out of the sums of two rows of as many samples: 4:2:2 to 4:2:0.
struct Stacked<'a, S> {
    out: &'a mut [S],
    rows: [&'a [u16]; 2],
    narrow: Narrow,
}

impl<S: Sample> Kernel for Stacked<'_, S> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Stacked { out, rows: [above, below], narrow } = self;
        for ((out, above), below) in out.chunks_mut(16).zip(above.chunks(16)).zip(below.chunks(16)) {
            for (x, ((out, &a), &b)) in out.iter_mut().zip(above).zip(below).enumerate() {
                *out = S::from_u16(narrow.sample(x, u32::from(a) + u32::from(b)));
            }
        }
    }
}

/// A row out of the sums of squares of four samples: 4:4:4 to 4:2:0. The rows
/// have an even number of samples.
struct Squares<'a, S> {
    out: &'a mut [S],
    rows: [&'a [u16]; 2],
    narrow: Narrow,
}

impl<S: Sample> Kernel for Squares<'_, S> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Squares { out, rows: [above, below], narrow } = self;
        for ((out, above), below) in out.chunks_mut(16).zip(above.chunks(32)).zip(below.chunks(32)) {
            let pairs = above.as_chunks::<2>().0.iter().zip(below.as_chunks::<2>().0);
            for (x, (out, (a, b))) in out.iter_mut().zip(pairs).enumerate() {
                let sum = u32::from(a[0]) + u32::from(a[1]) + u32::from(b[0]) + u32::from(b[1]);
                *out = S::from_u16(narrow.sample(x, sum));
            }
        }
    }
}

/// A row of luma, or of chroma that is 4:2:0 already, from `bits` to `wanted`.
pub(crate) fn straight<S: Sample>(out: &mut [S], row: &[u16], bits: u32, wanted: u32, y: usize) {
    avx2::run(Straight { out, row, narrow: Narrow::new(bits, 0, wanted, y) });
}

/// Row `y` of 4:2:0 chroma out of two rows, which are the same one where the
/// picture ends between them. `halve` is for 4:4:4.
pub(crate) fn merged<S: Sample>(
    out: &mut [S],
    rows: [&[u16]; 2],
    halve: bool,
    (bits, wanted): (u32, u32),
    y: usize,
) {
    if !halve {
        return avx2::run(Stacked { out, rows, narrow: Narrow::new(bits, 1, wanted, y) });
    }
    let narrow = Narrow::new(bits, 2, wanted, y);
    let whole = rows[0].len() / 2;
    let (pairs, last) = out.split_at_mut(whole);
    avx2::run(Squares { out: pairs, rows: rows.map(|row| &row[..2 * whole]), narrow });
    // The last column of an odd width stands for itself.
    if let (Some(out), [Some(&a), Some(&b)]) = (last.first_mut(), rows.map(|row| row.last())) {
        *out = S::from_u16(narrow.sample(whole, 2 * (u32::from(a) + u32::from(b))));
    }
}

/// How RGB becomes YUV, with 1 as the largest value of every sample.
#[derive(Debug, Clone, Copy)]
struct Mix {
    /// What green, blue and red give to Y, Cb and Cr.
    parts: [[f32; 3]; 3],
    /// Where black and grey are, in the 8-bit samples of the standards.
    offsets: [f32; 3],
}

impl Mix {
    fn new(kind: YuvKind) -> Mix {
        let (red, blue) = match kind.matrix {
            Matrix::Bt601 => (0.299, 0.114),
            Matrix::Bt709 => (0.2126, 0.0722),
            Matrix::Bt2020Ncl => (0.2627, 0.0593),
        };
        let (luma, chroma, black) = match kind.range {
            Range::Limited => (219.0, 224.0, 16.0),
            Range::Full => (255.0, 255.0, 0.0),
        };
        let y = [1.0 - red - blue, blue, red];
        let difference = |own: usize, most: f64| {
            std::array::from_fn(|i| {
                let part = if i == own { 1.0 - y[i] } else { -y[i] };
                (chroma * part / most / 2.0) as f32
            })
        };
        Mix {
            parts: [y.map(|part| (luma * part) as f32), difference(1, 1.0 - blue), difference(2, 1.0 - red)],
            offsets: [black, 128.0, 128.0],
        }
    }
}

impl Planar {
    fn plane_width(&self, plane: usize) -> usize {
        self.layout.plane_size(plane, (self.width as usize, self.height as usize)).0
    }

    /// A row of a plane; behind the last one it is the last one again.
    fn row(&self, plane: usize, y: usize) -> &[u16] {
        let (width, height) = self.layout.plane_size(plane, (self.width as usize, self.height as usize));
        let start = y.min(height - 1) * width;
        &self.planes[plane][start..start + width]
    }

    /// The picture in the form that is asked for. `rgb` is what YUV to make of
    /// RGB and, as to its range, of grey.
    pub(crate) fn into_form(self, form: Form, rgb: YuvKind) -> AnyPicture {
        match form {
            Form::Whole => AnyPicture::Whole(self),
            Form::Deep if self.bits > 8 => AnyPicture::Deep(self.to_deep(rgb)),
            Form::Eight | Form::Deep => AnyPicture::Eight(self.to_frame(rgb)),
        }
    }

    /// The picture with 8 bits a sample and 4:2:0 chroma.
    ///
    /// What is lost: alpha; the bits below the highest 8, of which a fine
    /// pattern keeps the mean ([`Narrow::new`]); and the finer places of
    /// chroma, of which each 2x2 square of pixels gets the mean, rounded once.
    /// RGB becomes the YUV that `rgb` says, and grey gets its range. In interlaced pictures the two rows
    /// of a square are of both fields.
    pub fn to_frame(&self, rgb: YuvKind) -> Frame {
        let strides = self.strides();
        Frame {
            pts: self.pts,
            width: self.width,
            height: self.height,
            planes: self.reduced(8, rgb),
            strides,
            concealed_macroblocks: self.concealed_macroblocks,
        }
    }

    /// The picture with 4:2:0 chroma and all its bits, but at least 8. See
    /// [`Planar::to_frame`] for what is lost.
    pub fn to_deep(&self, rgb: YuvKind) -> DeepFrame {
        let bits = self.bits.max(8);
        DeepFrame {
            pts: self.pts,
            width: self.width,
            height: self.height,
            bit_depths: [bits as u8; 2],
            planes: self.reduced(bits, rgb),
            strides: self.strides(),
        }
    }

    fn strides(&self) -> [usize; 3] {
        let width = self.width as usize;
        [width, width.div_ceil(2), width.div_ceil(2)]
    }

    fn reduced<S: Sample>(&self, wanted: u32, rgb: YuvKind) -> [Vec<S>; 3] {
        if self.bits < 8 {
            // Coarser ones take the upper bits of 8, as in a video.
            let planes = self.planes.iter().map(|plane| {
                plane.iter().map(|&sample| sample << (8 - self.bits)).collect()
            });
            return Planar { planes: planes.collect(), bits: 8, ..*self }.reduced(wanted, rgb);
        }
        let (width, height) = (self.width as usize, self.height as usize);
        let small = Layout::YUV420.plane_size(1, (width, height));
        let filled = |width: usize, height: usize, fill: &mut dyn FnMut(usize, &mut [S])| {
            let mut out = vec![S::default(); width * height];
            out.chunks_exact_mut(width).enumerate().for_each(|(y, out)| fill(y, out));
            out
        };
        let luma = |y: usize, out: &mut [S]| straight(out, self.row(0, y), self.bits, wanted, y);
        match self.layout.colours {
            Colours::Rgb => self.mixed(wanted, rgb),
            Colours::Grey => {
                let grey = || vec![S::from_u16(1 << (wanted - 1)); small.0 * small.1];
                let luma = match rgb.range {
                    Range::Full => filled(width, height, &mut { luma }),
                    Range::Limited => self.darker(wanted),
                };
                [luma, grey(), grey()]
            }
            Colours::Yuv { across, down } => {
                let chroma = |plane: usize| {
                    let mut wide = Vec::new();
                    filled(small.0, small.1, &mut |y, out| match (across, down) {
                        (1, 1) => straight(out, self.row(plane, y), self.bits, wanted, y),
                        (0 | 1, 0) => {
                            let rows = [self.row(plane, 2 * y), self.row(plane, 2 * y + 1)];
                            merged(out, rows, across == 0, (self.bits, wanted), y);
                        }
                        _ => {
                            let rows = [0, 1].map(|i| self.row(plane, (2 * y + i) >> down));
                            let last = width - 1;
                            wide.clear();
                            wide.extend((0..2 * out.len()).map(|x| {
                                let x = x.min(last) >> across;
                                (rows[0][x], rows[1][x])
                            }));
                            let narrow = Narrow::new(self.bits, 2, wanted, y);
                            for (x, (out, pair)) in out.iter_mut().zip(wide.as_chunks::<2>().0).enumerate() {
                                let sum = pair.iter().map(|&(a, b)| u32::from(a) + u32::from(b)).sum();
                                *out = S::from_u16(narrow.sample(x, sum));
                            }
                        }
                    })
                };
                [filled(width, height, &mut { luma }), chroma(1), chroma(2)]
            }
        }
    }

    /// Grey samples, which go from 0 to the largest value, as limited range has
    /// them.
    fn darker<S: Sample>(&self, wanted: u32) -> Vec<S> {
        let unit = (1u32 << (wanted - 8)) as f32;
        let factor = 219.0 * unit / ((1u32 << self.bits) - 1) as f32;
        let rows = (0..self.height as usize).flat_map(|y| self.row(0, y).iter().enumerate().map(move |at| (y, at)));
        let sample = |(y, (x, &sample)): (usize, (usize, &u16))| {
            let up = if wanted < self.bits { (f32::from(ORDER[y % 4][x % 4]) + 0.5) / 16.0 } else { 0.5 };
            S::from_u16((f32::from(sample) * factor + 16.0 * unit + up) as u16)
        };
        rows.map(sample).collect()
    }

    fn mixed<S: Sample>(&self, wanted: u32, kind: YuvKind) -> [Vec<S>; 3] {
        let mix = Mix::new(kind);
        let (width, height) = (self.width as usize, self.height as usize);
        let small = Layout::YUV420.plane_size(1, (width, height));
        let unit = (1u32 << (wanted - 8)) as f32;
        let most = ((1u32 << self.bits) - 1) as f32;
        let limit = ((1u32 << wanted) - 1) as f32;
        let dithers = wanted < self.bits;
        let plane = |plane: usize| {
            let halve = plane > 0;
            let (out_width, out_height) = if halve { small } else { (width, height) };
            let parts = mix.parts[plane].map(|part| part * unit / most / if halve { 4.0 } else { 1.0 });
            let mut out = Vec::with_capacity(out_width * out_height);
            let mut sums = vec![[0f32; 3]; out_width];
            for y in 0..out_height {
                sums.fill([0.0; 3]);
                for colour in 0..3 {
                    if halve {
                        for row in [self.row(colour, 2 * y), self.row(colour, 2 * y + 1)] {
                            for (sum, pair) in sums.iter_mut().zip(row.chunks(2)) {
                                sum[colour] += f32::from(pair[0]) + f32::from(pair[pair.len() - 1]);
                            }
                        }
                    } else {
                        for (sum, &sample) in sums.iter_mut().zip(self.row(colour, y)) {
                            sum[colour] = f32::from(sample);
                        }
                    }
                }
                out.extend(sums.iter().enumerate().map(|(x, sum)| {
                    let up = if dithers { (f32::from(ORDER[y % 4][x % 4]) + 0.5) / 16.0 } else { 0.5 };
                    let value = sum[0] * parts[0] + sum[1] * parts[1] + sum[2] * parts[2];
                    S::from_u16((value + mix.offsets[plane] * unit + up).min(limit) as u16)
                }));
            }
            debug_assert!(self.plane_width(0) == width);
            out
        };
        [plane(0), plane(1), plane(2)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind(matrix: Matrix, range: Range) -> YuvKind {
        YuvKind { matrix, range, ..YuvKind::JPEG }
    }

    fn picture(colours: Colours, bits: u32, (width, height): (u32, u32), planes: Vec<Vec<u16>>) -> Planar {
        let layout = Layout { colours, alpha: false };
        for (i, plane) in planes.iter().enumerate() {
            let (w, h) = layout.plane_size(i, (width as usize, height as usize));
            assert_eq!(plane.len(), w * h, "plane {i}");
        }
        Planar { pts: Duration::ZERO, width, height, layout, bits, planes, concealed_macroblocks: 0 }
    }

    const ANY: YuvKind = YuvKind::JPEG;

    #[test]
    fn chroma_becomes_the_mean_of_what_it_stands_for() {
        let luma = vec![7; 15];
        // 4:4:4, 5x3: squares, then a column and a row that stand alone.
        let cb = vec![10, 11, 20, 20, 30, 12, 14, 20, 21, 31, 40, 43, 50, 50, 60];
        let full = picture(Colours::Yuv { across: 0, down: 0 }, 8, (5, 3), vec![luma.clone(), cb.clone(), cb]);
        let frame = full.to_frame(ANY);
        assert_eq!(frame.planes[0], [7; 15]);
        assert_eq!((frame.strides, &frame.planes[1][..]), ([5, 3, 3], &[12, 20, 31, 42, 50, 60][..]));
        // 4:2:2.
        let cb = vec![10, 20, 30, 13, 20, 31, 40, 50, 60];
        let half = picture(Colours::Yuv { across: 1, down: 0 }, 8, (5, 3), vec![luma.clone(), cb.clone(), cb]);
        assert_eq!(half.to_frame(ANY).planes[2], [12, 20, 31, 40, 50, 60]);
        // 4:4:0, 4:1:1 and 4:1:0.
        let cb = vec![10, 12, 20, 20, 30, 40, 43, 50, 50, 60];
        let upright = picture(Colours::Yuv { across: 0, down: 1 }, 8, (5, 3), vec![luma.clone(), cb.clone(), cb]);
        assert_eq!(upright.to_frame(ANY).planes[1], [11, 20, 30, 42, 50, 60]);
        let cb = vec![10, 20, 13, 21, 40, 50];
        let quarter = picture(Colours::Yuv { across: 2, down: 0 }, 8, (5, 3), vec![luma.clone(), cb.clone(), cb]);
        assert_eq!(quarter.to_frame(ANY).planes[1], [12, 12, 21, 40, 40, 50]);
        let cb = vec![10, 20];
        let coarse = picture(Colours::Yuv { across: 2, down: 2 }, 8, (5, 3), vec![luma, cb.clone(), cb]);
        assert_eq!(coarse.to_frame(ANY).planes[1], [10, 10, 20, 10, 10, 20]);
    }

    #[test]
    fn deep_samples_keep_their_mean() {
        let (luma, cb) = (vec![401; 64], vec![1023; 32]);
        let deep = picture(Colours::Yuv { across: 1, down: 0 }, 10, (8, 8), vec![luma, cb, vec![242; 32]]);
        let frame = deep.to_frame(ANY);
        // A quarter above 100: every fourth sample is rounded up.
        assert_eq!(frame.planes[0].iter().filter(|&&s| s == 101).count(), 16);
        assert_eq!(frame.planes[0].iter().filter(|&&s| s == 100).count(), 48);
        assert_eq!(frame.planes[1], [255; 16]);
        assert_eq!(frame.planes[2].iter().filter(|&&s| s == 61).count(), 8);
        let whole = deep.to_deep(ANY);
        assert_eq!((whole.bit_depths, whole.planes[0][5], whole.planes[2][3]), ([10; 2], 401, 242));
        // 4:4:4 with the last bit of the mean rounded.
        let cb = vec![1, 1, 1, 0];
        let square = picture(Colours::Yuv { across: 0, down: 0 }, 12, (2, 2), vec![vec![9; 4], cb.clone(), cb]);
        assert_eq!(square.to_deep(ANY).planes[1], [1]);
    }

    #[test]
    fn grey_and_coarse_samples() {
        let grey = picture(Colours::Grey, 4, (3, 1), vec![vec![0, 1, 15]]);
        let frame = grey.to_frame(ANY);
        assert_eq!(frame.planes, [vec![0, 16, 240], vec![128; 2], vec![128; 2]]);
        let grey = picture(Colours::Grey, 12, (2, 2), vec![vec![4095; 4]]);
        assert_eq!(grey.to_deep(ANY).planes, [vec![4095; 4], vec![2048], vec![2048]]);
        // Videos have less than the full range.
        let video = kind(Matrix::Bt709, Range::Limited);
        assert_eq!(grey.to_deep(video).planes[0], [235 << 4; 4]);
        let grey = picture(Colours::Grey, 8, (4, 1), vec![vec![0, 1, 128, 255]]);
        assert_eq!(grey.to_frame(video).planes[0], [16, 17, 126, 235]);
    }

    #[test]
    fn rgb_becomes_the_yuv_that_is_asked_for() {
        let of = |bits: u32, [r, g, b]: [u16; 3], kind| {
            let planes = [g, b, r].map(|sample| vec![sample; 4]).to_vec();
            let picture = picture(Colours::Rgb, bits, (2, 2), planes);
            let frame = picture.to_frame(kind);
            [0, 1, 2].map(|plane| frame.planes[plane][0])
        };
        let hd = kind(Matrix::Bt709, Range::Limited);
        assert_eq!(of(8, [255; 3], hd), [235, 128, 128]);
        assert_eq!(of(16, [65535; 3], hd), [235, 128, 128]);
        assert_eq!(of(8, [0; 3], hd), [16, 128, 128]);
        assert_eq!(of(8, [255, 0, 0], hd), [63, 102, 240]);
        assert_eq!(of(8, [0, 0, 255], hd), [32, 240, 118]);
        assert_eq!(of(8, [0, 255, 0], kind(Matrix::Bt601, Range::Full)), [150, 44, 21]);
        let planes = vec![vec![1023; 4], vec![0; 4], vec![0; 4]];
        let deep = picture(Colours::Rgb, 10, (2, 2), planes).to_deep(hd);
        assert_eq!([0, 1, 2].map(|plane| deep.planes[plane][0]), [691, 167, 105]);
    }
}
