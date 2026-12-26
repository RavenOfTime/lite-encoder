//! Between the YUV of video and that of JPEG files.
//!
//! They differ in the matrix, in the range, and in where the chroma samples
//! lie: MPEG video has them at the left of the two luma samples they belong
//! to, and JPEG in the middle (T.871, clause 9). Down, both have them in the
//! middle.

use crate::filter::{Matrix, Picture, PixelFormat, Range};
use crate::media::Colour;

/// Where a chroma sample lies among the luma samples in a row that it belongs
/// to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChromaPlace {
    /// On the first one, as in video.
    Left,
    /// In the middle, as in JPEG.
    Middle,
}

/// What the samples of a YUV picture mean.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct YuvKind {
    pub matrix: Matrix,
    pub range: Range,
    pub place: ChromaPlace,
}

impl YuvKind {
    /// That of every JPEG file.
    pub const JPEG: YuvKind =
        YuvKind { matrix: Matrix::Bt601, range: Range::Full, place: ChromaPlace::Middle };

    /// That of a video with these properties. A matrix that is not given is
    /// taken as players do: BT.709 from 720 lines on, and BT.601 below. The
    /// range is limited unless the video says otherwise.
    pub fn of_video(colour: Colour, height: u32) -> YuvKind {
        let matrix = match colour.matrix {
            1 => Matrix::Bt709,
            5 | 6 => Matrix::Bt601,
            9 | 10 => Matrix::Bt2020Ncl,
            _ if height >= 720 => Matrix::Bt709,
            _ => Matrix::Bt601,
        };
        let range = if colour.full_range == Some(true) { Range::Full } else { Range::Limited };
        YuvKind { matrix, range, place: ChromaPlace::Left }
    }
}

/// The part of Y that comes from red, and the one from blue (ITU-T H.273,
/// table 4).
fn red_and_blue(matrix: Matrix) -> (f64, f64) {
    match matrix {
        Matrix::Bt601 => (0.299, 0.114),
        Matrix::Bt709 => (0.2126, 0.0722),
        Matrix::Bt2020Ncl => (0.2627, 0.0593),
    }
}

/// Steps from black to white, and between the ends of the chroma range.
fn spans(range: Range) -> (f64, f64) {
    match range {
        Range::Limited => (219.0, 224.0),
        Range::Full => (255.0, 255.0),
    }
}

/// How to get the samples of one kind from those of another. Chroma counts
/// from 128.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Mix {
    /// Y is `luma * y + from_cb * cb + from_cr * cr + offset`.
    luma: f32,
    from_cb: f32,
    from_cr: f32,
    offset: f32,
    /// What the old Cb and Cr give of the new Cb and of the new Cr. Y gives
    /// nothing: grey stays grey.
    chroma: [[f32; 2]; 2],
}

impl Mix {
    fn new(from: YuvKind, to: YuvKind) -> Mix {
        let (red, blue) = red_and_blue(from.matrix);
        // The new Y, Cb and Cr for Y = 0 and this Cb and Cr, from -0.5 to 0.5.
        let mixed = |cb: f64, cr: f64| {
            let (b, r) = (2.0 * (1.0 - blue) * cb, 2.0 * (1.0 - red) * cr);
            let g = -(red * r + blue * b) / (1.0 - red - blue);
            let (red, blue) = red_and_blue(to.matrix);
            let y = red * r + (1.0 - red - blue) * g + blue * b;
            [y, (b - y) / (2.0 * (1.0 - blue)), (r - y) / (2.0 * (1.0 - red))]
        };
        let ((old_luma, old_chroma), (luma, chroma)) = (spans(from.range), spans(to.range));
        let zero = |range| if range == Range::Limited { 16.0 } else { 0.0 };
        let (cb, cr) = (mixed(1.0, 0.0), mixed(0.0, 1.0));
        let to_luma = |level: f64| (level * luma / old_chroma) as f32;
        let to_chroma = |level: f64| (level * chroma / old_chroma) as f32;
        let has_mix = from.matrix != to.matrix;
        Mix {
            luma: (luma / old_luma) as f32,
            from_cb: if has_mix { to_luma(cb[0]) } else { 0.0 },
            from_cr: if has_mix { to_luma(cr[0]) } else { 0.0 },
            offset: (zero(to.range) - zero(from.range) * luma / old_luma) as f32,
            chroma: [[to_chroma(cb[1]), to_chroma(cr[1])], [to_chroma(cb[2]), to_chroma(cr[2])]],
        }
    }
}

/// Four samples in a row and their weights. The first sample is the one at
/// `start`, where 0 is two before the first there is.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Taps {
    start: usize,
    weights: [f32; 4],
}

/// The samples of one plane along one axis: how many luma samples each spans,
/// and where it lies among them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Grid {
    span: usize,
    place: ChromaPlace,
}

impl Grid {
    /// Twice the place of a sample, counted in luma samples.
    fn position(self, i: usize) -> usize {
        let middle = if self.place == ChromaPlace::Middle { self.span - 1 } else { 0 };
        2 * i * self.span + middle
    }
}

/// How to get `count` samples of one grid from those of another. Between two
/// samples goes a cubic curve, or a line.
fn taps(from: Grid, to: Grid, count: usize, is_line: bool) -> Vec<Taps> {
    (0..count)
        .map(|i| {
            if to.span > from.span {
                // Two samples for one. What the others hold goes into it too.
                let weights = match to.place {
                    ChromaPlace::Middle => [0.0, 0.5, 0.5, 0.0],
                    ChromaPlace::Left => [0.25, 0.5, 0.25, 0.0],
                };
                return Taps { start: 2 * i + 1, weights };
            }
            // One sample more, so that nothing is below 0.
            let unit = 2 * from.span;
            let place = to.position(i) + unit - from.position(0);
            let (start, t) = (place / unit, (place % unit) as f32 / unit as f32);
            let weights = if is_line {
                [0.0, 1.0 - t, t, 0.0]
            } else {
                // Catmull and Rom, "A class of local interpolating splines".
                [
                    ((2.0 - t) * t - 1.0) * t / 2.0,
                    ((3.0 * t - 5.0) * t * t + 2.0) / 2.0,
                    ((4.0 - 3.0 * t) * t + 1.0) * t / 2.0,
                    (t - 1.0) * t * t / 2.0,
                ]
            };
            Taps { start, weights }
        })
        .collect()
}

/// The rows of the two chroma planes, resampled across.
struct ChromaRows<'a> {
    picture: &'a Picture,
    rows: usize,
    across: Vec<Taps>,
    /// Whether each sample is made as the one before it, from the four that
    /// are one further.
    is_shift: bool,
    /// The last few rows, each at its number modulo their count.
    held: [(Option<usize>, [Vec<f32>; 2]); 4],
    padded: Vec<f32>,
}

impl<'a> ChromaRows<'a> {
    fn new(picture: &'a Picture, across: Vec<Taps>) -> Self {
        let (_, down) = picture.format.subsampling(1);
        let is_shift = across.array_windows().all(|&[one, next]| {
            next == Taps { start: one.start + 1, weights: one.weights }
        });
        ChromaRows {
            picture,
            rows: (picture.height as usize).div_ceil(down as usize),
            across,
            is_shift,
            held: Default::default(),
            padded: Vec::new(),
        }
    }

    /// Make sure that a row is held. `y` counts from two rows before the
    /// first; rows outside are the same as the last inside.
    fn load(&mut self, y: usize) -> usize {
        let y = y.saturating_sub(2).min(self.rows - 1);
        let (held, planes) = &mut self.held[y % 4];
        if *held == Some(y) {
            return y % 4;
        }
        *held = Some(y);
        for (channel, out) in planes.iter_mut().enumerate() {
            self.padded.clear();
            self.padded.extend([0.0; 2]);
            load_row(self.picture, channel + 1, y, 128.0, &mut self.padded);
            let first = self.padded[2];
            self.padded[..2].fill(first);
            let last = self.padded[self.padded.len() - 1];
            self.padded.extend([last; 3]);
            out.clear();
            let sum = |samples: &[f32; 4], weights: &[f32; 4]| {
                samples[0] * weights[0]
                    + samples[1] * weights[1]
                    + samples[2] * weights[2]
                    + samples[3] * weights[3]
            };
            if self.is_shift {
                let Taps { start, weights } = self.across[0];
                let windows = self.padded[start..].array_windows().take(self.across.len());
                out.extend(windows.map(|samples| sum(samples, &weights)));
            } else {
                out.extend(self.across.iter().map(|taps| {
                    let samples = self.padded[taps.start..].first_chunk::<4>();
                    samples.map_or(0.0, |samples| sum(samples, &taps.weights))
                }));
            }
        }
        y % 4
    }

    /// Both planes at a place between rows.
    fn row(&mut self, taps: &Taps, out: &mut [Vec<f32>; 2]) {
        let places: [usize; 4] = std::array::from_fn(|i| self.load(taps.start + i));
        for (channel, out) in out.iter_mut().enumerate() {
            out.clear();
            let [a, b, c, d] = places.map(|place| &self.held[place].1[channel][..]);
            let weights = taps.weights;
            if weights[1] == 1.0 {
                out.extend_from_slice(b);
                continue;
            }
            let rows = a.iter().zip(b).zip(c).zip(d);
            out.extend(rows.map(|(((a, b), c), d)| {
                a * weights[0] + b * weights[1] + c * weights[2] + d * weights[3]
            }));
        }
    }
}

/// Append the samples of a channel in one row, less `zero`. 10-bit samples
/// are divided by 4.
fn load_row(picture: &Picture, channel: usize, y: usize, zero: f32, out: &mut Vec<f32>) {
    let place = picture.format.place(channel);
    let row = &picture.row(place.plane, y)[place.offset..];
    if picture.format.bits() > 8 {
        let pairs = row.as_chunks::<2>().0.iter();
        out.extend(pairs.map(|&pair| f32::from(u16::from_le_bytes(pair)) / 4.0 - zero));
        return;
    }
    match place.step {
        1 => out.extend(row.iter().map(|&value| f32::from(value) - zero)),
        step => out.extend(row.iter().step_by(step).map(|&value| f32::from(value) - zero)),
    }
}

/// Append the nearest samples.
fn store_row(values: impl Iterator<Item = f32>, out: &mut Vec<u8>) {
    // A cast from f32 to an integer keeps to its range, which takes longer.
    out.extend(values.map(|value| {
        let whole = (value + 12_582_912.0).to_bits() as i16;
        whole.clamp(0, 255) as u8
    }));
}

/// A YUV or grey picture as planes of another kind without padding, with
/// chroma for every `span` luma samples across and down. Grey stays grey.
///
/// The picture must have passed [`Picture::check`].
pub(super) fn yuv(
    picture: &Picture,
    from: YuvKind,
    to: YuvKind,
    span: (usize, usize),
) -> Vec<Vec<u8>> {
    let (width, height) = (picture.width as usize, picture.height as usize);
    let mix = Mix::new(from, to);
    let mut planes = vec![Vec::with_capacity(width * height)];
    let has_chroma = picture.format != PixelFormat::Gray;
    let own = if has_chroma { picture.format.subsampling(1) } else { (1, 1) };
    let across = |kind: YuvKind, span: usize| Grid { span, place: kind.place };
    let down = |span: usize| Grid { span, place: ChromaPlace::Middle };
    let own = (across(from, own.0 as usize), down(own.1 as usize));
    let luma = (across(to, 1), down(1));

    let mut row = Vec::with_capacity(width);
    if has_chroma && (mix.from_cb, mix.from_cr) != (0.0, 0.0) {
        // What chroma does to luma is little, and a line is good enough.
        let mut chroma = ChromaRows::new(picture, taps(own.0, luma.0, width, true));
        let mut pair = [Vec::new(), Vec::new()];
        for (y, taps) in taps(own.1, luma.1, height, true).iter().enumerate() {
            chroma.row(taps, &mut pair);
            row.clear();
            load_row(picture, 0, y, 0.0, &mut row);
            let all = row.iter().zip(&pair[0]).zip(&pair[1]);
            let mixed = all.map(|((y, cb), cr)| {
                y * mix.luma + mix.offset + cb * mix.from_cb + cr * mix.from_cr
            });
            store_row(mixed, &mut planes[0]);
        }
    } else {
        for y in 0..height {
            if (mix.luma, picture.format.bits()) == (1.0, 8) {
                planes[0].extend_from_slice(picture.row(0, y));
                continue;
            }
            row.clear();
            load_row(picture, 0, y, 0.0, &mut row);
            store_row(row.iter().map(|y| y * mix.luma + mix.offset), &mut planes[0]);
        }
    }
    if !has_chroma {
        return planes;
    }

    let (columns, rows) = (width.div_ceil(span.0), height.div_ceil(span.1));
    let mut chroma =
        ChromaRows::new(picture, taps(own.0, across(to, span.0), columns, false));
    let mut pair = [Vec::new(), Vec::new()];
    let mut out = [Vec::with_capacity(columns * rows), Vec::with_capacity(columns * rows)];
    for taps in taps(own.1, down(span.1), rows, false) {
        chroma.row(&taps, &mut pair);
        for (out, [from_cb, from_cr]) in out.iter_mut().zip(mix.chroma) {
            let pairs = pair[0].iter().zip(&pair[1]);
            store_row(pairs.map(|(cb, cr)| cb * from_cb + cr * from_cr + 128.0), out);
        }
    }
    planes.extend(out);
    planes
}

/// An RGB picture, with or without alpha, as the planes of a JPEG file, with
/// chroma for every `span` pixels across and down (T.871, clause 7).
pub(super) fn from_rgb(picture: &Picture, span: (usize, usize)) -> Vec<Vec<u8>> {
    let (width, height) = (picture.width as usize, picture.height as usize);
    let (columns, rows) = (width.div_ceil(span.0), height.div_ceil(span.1));
    let mut luma = Vec::with_capacity(width * height);
    let mut chroma = [Vec::with_capacity(columns * rows), Vec::with_capacity(columns * rows)];
    let mut channels = [Vec::new(), Vec::new(), Vec::new()];
    let mut sums = [vec![0.0; columns], vec![0.0; columns]];
    for y in 0..height {
        for (channel, row) in channels.iter_mut().enumerate() {
            row.clear();
            load_row(picture, channel, y, 0.0, row);
        }
        let [r, g, b] = &mut channels;
        for ((r, g), b) in r.iter_mut().zip(g).zip(b) {
            let y = 0.299 * *r + 0.587 * *g + 0.114 * *b;
            (*b, *r, *g) = ((*b - y) / 1.772, (*r - y) / 1.402, y);
        }
        store_row(channels[1].iter().copied(), &mut luma);
        // Each chroma sample is the mean of its pixels.
        for (sums, row) in sums.iter_mut().zip([&channels[2], &channels[0]]) {
            if span.0 == 1 {
                sums.iter_mut().zip(row).for_each(|(sum, value)| *sum += value);
            } else {
                for (sum, pair) in sums.iter_mut().zip(row.chunks(span.0)) {
                    let last = pair[pair.len() - 1];
                    *sum += (pair[0] + last) / 2.0;
                }
            }
        }
        let is_last = y + 1 == height;
        if (y + 1) % span.1 == 0 || is_last {
            let count = (y % span.1 + 1) as f32;
            for (sums, out) in sums.iter_mut().zip(&mut chroma) {
                store_row(sums.iter().map(|sum| sum / count + 128.0), out);
                sums.fill(0.0);
            }
        }
    }
    let [cb, cr] = chroma;
    vec![luma, cb, cr]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chroma_moves_from_the_left_to_the_middle() {
        let grid = |span, place| Grid { span, place };
        let (video, jpeg) = (grid(2, ChromaPlace::Left), grid(2, ChromaPlace::Middle));
        let full = grid(1, ChromaPlace::Middle);
        let one = |from, to| taps(from, to, 6, false)[5];
        // A quarter of a sample to the right, and back.
        let curve = [-0.070_312_5, 0.867_187_5, 0.226_562_5, -0.023_437_5];
        assert_eq!(one(video, jpeg), Taps { start: 6, weights: curve });
        let [a, b, c, d] = curve;
        assert_eq!(one(jpeg, video), Taps { start: 5, weights: [d, c, b, a] });
        // Nothing to do, and two samples for one.
        assert_eq!(one(jpeg, jpeg), Taps { start: 6, weights: [0.0, 1.0, 0.0, 0.0] });
        assert_eq!(one(full, jpeg), Taps { start: 11, weights: [0.0, 0.5, 0.5, 0.0] });
        assert_eq!(one(full, video), Taps { start: 11, weights: [0.25, 0.5, 0.25, 0.0] });
        // One sample for two.
        let lines = taps(jpeg, full, 4, true);
        let lines: Vec<_> = lines.iter().map(|taps| (taps.start, taps.weights[2])).collect();
        assert_eq!(lines, [(0, 0.75), (1, 0.25), (1, 0.75), (2, 0.25)]);
    }

    /// Every colour of a coarse cube as BT.709 video and as JPEG has it,
    /// against the equations in double precision.
    #[test]
    fn colours_stay_the_same() {
        let video =
            YuvKind { matrix: Matrix::Bt709, range: Range::Limited, place: ChromaPlace::Left };
        for i in 0..125 {
            let [r, g, b] = [i % 5, i / 5 % 5, i / 25].map(|v| f64::from(v) / 4.0);
            let stored = |red: f64, blue: f64, luma: f64, zero: f64, chroma: f64| {
                let y = red * r + (1.0 - red - blue) * g + blue * b;
                let cb = (b - y) / (2.0 * (1.0 - blue)) * chroma + 128.0;
                let cr = (r - y) / (2.0 * (1.0 - red)) * chroma + 128.0;
                [y * luma + zero, cb, cr].map(|value| value.round().clamp(0.0, 255.0) as u8)
            };
            let picture = |samples: [u8; 3]| Picture {
                format: PixelFormat::Yuv420p,
                width: 2,
                height: 2,
                planes: vec![vec![samples[0]; 4], vec![samples[1]], vec![samples[2]]],
                strides: vec![2, 1, 1],
            };
            let from_video = stored(0.2126, 0.0722, 219.0, 16.0, 224.0);
            let from_file = stored(0.299, 0.114, 255.0, 0.0, 255.0);
            let near = |got: Vec<Vec<u8>>, wanted: [u8; 3]| {
                for (plane, wanted) in got.iter().zip(wanted) {
                    let most = plane.iter().map(|value| value.abs_diff(wanted)).max();
                    assert!(most <= Some(1), "{i}: {got:?} {wanted:?}");
                }
            };
            near(yuv(&picture(from_video), video, YuvKind::JPEG, (2, 2)), from_file);
            near(yuv(&picture(from_file), YuvKind::JPEG, video, (2, 2)), from_video);
            let rgb = Picture {
                format: PixelFormat::Bgra,
                width: 1,
                height: 1,
                planes: vec![[b, g, r, 0.0].map(|v| (v * 255.0).round() as u8).to_vec()],
                strides: vec![4],
            };
            near(from_rgb(&rgb, (1, 1)), from_file);
        }
    }
}
