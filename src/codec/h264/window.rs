//! The samples of a picture while it is being decoded, and where they go.
//!
//! A picture is decoded from top to bottom in a small private buffer, the
//! [`Window`]: one macroblock row, and the lines above it that the row still
//! reads or changes. When a row is done it is deblocked right there, and what
//! is final leaves through [`Finished`]. The buffer fits in the processor's
//! cache, where a whole picture does not.
//!
//! # What is final, and when
//!
//! Spec 8.7 runs the deblocking filter over the whole reconstructed picture,
//! macroblock by macroblock in raster order. Doing it row by row gives the
//! same samples, because filtering a macroblock reads and changes only its own
//! samples and those just left of it and above it. What has to hold:
//!
//! - **Filter a row only when it and the row above are reconstructed.** Rows
//!   finish from the top down, so this holds by itself, except when a later
//!   slice can still write to a row. The headers of all slices are known
//!   before the first one is decoded, so that is known too: a row is finished
//!   only once the current slice is past it and no slice still to come starts
//!   in it or above it. A slice cannot reach a macroblock before its first
//!   one. In the Main and High profiles slices come in order (7.4.3,
//!   `first_mb_in_slice`), and this never holds a row back. Baseline allows
//!   any order, and in a damaged stream slices can overlap: the window then
//!   grows to the rest of the picture, which is filtered at the end.
//! - **Intra prediction reads unfiltered samples** (8.3): the last line of the
//!   row above, from before its filtering. The window keeps both versions of
//!   that line, and holds the unfiltered one in place while a row is decoded
//!   and the filtered one while it is filtered.
//! - **Filtering a row still changes the row above it**: up to three luma
//!   lines and one chroma line (8.7.2.3 and 8.7.2.4). Those lines leave one
//!   row later than the rest. Whether that filtering happens depends on the
//!   slice of the *lower* macroblock: `disable_deblocking_filter_idc` 1 or 2
//!   in the upper one's slice does not make its last lines final. So they
//!   always wait, whatever the slices say.
//! - **Holes.** Macroblocks no slice claimed are painted grey when their row
//!   is finished, and a row is finished even if nothing was decoded in it.
//!
//! # Interlaced video
//!
//! A frame of macroblock pairs is decoded and filtered two rows at a time, and
//! what is said above about rows goes for the rows of pairs. Its field
//! macroblocks have every other line, so they reach twice as far up: intra
//! prediction reads the last two lines above, and filtering loads eight and
//! changes six. For simplicity that is what all interlaced pictures get.

use std::time::Duration;

use super::format::{Common, Format};
use super::neighbour::Neighbourhood;
use super::picture::{ColocatedMb, Cropping, PictureWriter};
use crate::media::Frame;

/// Macroblock rows of a picture in the making, plane by plane.
#[derive(Debug, Clone)]
pub struct Window<const INTERLACED: bool = false, F: Format = Common> {
    pub format: F,
    width_mbs: usize,
    height_mbs: usize,
    /// The lines above the first row, then the rows held.
    pub planes: [Vec<F::Sample>; 3],
    pub strides: [usize; 3],
    /// The first macroblock row held.
    first_row: usize,
    /// How many rows are held.
    rows: usize,
    /// How many rows are decoded before moving on: 2 for macroblock pairs.
    step: usize,
    /// The filtered version of the lines above the first row that intra
    /// prediction reads, while the unfiltered ones are in their place.
    filtered: [Vec<F::Sample>; 3],
    /// The unfiltered last lines of the first row, while that row is filtered.
    unfiltered: [Vec<F::Sample>; 3],
}

#[cfg(test)]
impl Window {
    /// A window with room for the whole picture.
    pub fn whole(width_mbs: usize, height_mbs: usize) -> Self {
        let mut window = Self::sliding(width_mbs, height_mbs);
        window.grow();
        window
    }
}

impl<const INTERLACED: bool> Window<INTERLACED> {
    /// A window on the first macroblock row.
    pub fn sliding(width_mbs: usize, height_mbs: usize) -> Self {
        Self::with_step(Common, width_mbs, height_mbs, 1)
    }

    /// The same for a frame of macroblock pairs, on the first row of those.
    pub fn sliding_in_pairs(width_mbs: usize, height_mbs: usize) -> Self {
        Self::with_step(Common, width_mbs, height_mbs, 2)
    }
}

impl<const INTERLACED: bool, F: Format> Window<INTERLACED, F> {
    /// Lines kept above the first row: as many as the filter loads across a
    /// macroblock edge. (For chroma it loads more than it needs.)
    const ABOVE: usize = if INTERLACED { 8 } else { 4 };

    /// How many of those intra prediction reads.
    const PREDICTED_FROM: usize = if INTERLACED { 2 } else { 1 };

    /// The last lines of a row that filtering the next row can still change.
    #[inline(always)]
    fn unsettled(format: F) -> [usize; 3] {
        format.unsettled().map(|lines| if INTERLACED { 2 * lines } else { lines })
    }

    /// A window that holds the first `step` rows: 1, or 2 for a frame of
    /// macroblock pairs.
    pub fn with_step(format: F, width_mbs: usize, height_mbs: usize, step: usize) -> Self {
        let sizes = format.mb_sizes();
        let strides = sizes.map(|(columns, _)| width_mbs * columns);
        let planes = |lines: [usize; 3]| {
            std::array::from_fn(|plane| vec![format.grey(plane); lines[plane] * strides[plane]])
        };
        Self {
            format,
            width_mbs,
            height_mbs,
            planes: planes(sizes.map(|(_, lines)| Self::ABOVE + step * lines)),
            strides,
            first_row: 0,
            rows: step.min(height_mbs),
            step,
            filtered: planes([Self::PREDICTED_FROM; 3]),
            unfiltered: planes([Self::PREDICTED_FROM; 3]),
        }
    }

    /// How many rows [`Self::slide`] moves on by. Constant for progressive
    /// video.
    #[inline(always)]
    pub fn step(&self) -> usize {
        if INTERLACED { self.step } else { 1 }
    }

    /// Goes back to the first row, for a new picture. Whatever samples the
    /// last one left stay: every macroblock is written or painted grey before
    /// anything reads it.
    pub fn begin_picture(&mut self) {
        self.first_row = 0;
        self.rows = self.step().min(self.height_mbs);
    }

    pub fn first_row(&self) -> usize {
        self.first_row
    }

    pub fn holds(&self, row: usize) -> bool {
        (self.first_row..self.first_row + self.rows).contains(&row)
    }

    /// Makes room for every row from the first one held to the last one of the
    /// picture.
    pub fn grow(&mut self) {
        self.rows = self.height_mbs - self.first_row;
        let sizes = self.format.mb_sizes();
        for (plane, samples) in self.planes.iter_mut().enumerate() {
            let lines = Self::ABOVE + self.rows * sizes[plane].1;
            if samples.len() < lines * self.strides[plane] {
                samples.resize(lines * self.strides[plane], self.format.grey(plane));
            }
        }
    }

    /// The line of the window that holds line `y` of the picture.
    #[inline(always)]
    pub fn line(&self, plane: usize, y: usize) -> usize {
        y + Self::ABOVE - self.first_row * self.format.mb_sizes()[plane].1
    }

    /// The index of sample `(x, y)` of the picture in its plane.
    #[inline(always)]
    pub fn at(&self, plane: usize, x: usize, y: usize) -> usize {
        self.line(plane, y) * self.strides[plane] + x
    }

    /// Keeps the unfiltered last lines of the first row, which the next row
    /// predicts from. Call before that row is filtered.
    pub fn keep_unfiltered(&mut self) {
        for (plane, (_, lines)) in self.format.mb_sizes().into_iter().enumerate() {
            if lines == 0 {
                continue;
            }
            let end = (self.first_row + self.step()) * lines;
            let at = self.at(plane, 0, end - Self::PREDICTED_FROM);
            let kept = &mut self.unfiltered[plane];
            let len = kept.len();
            kept.copy_from_slice(&self.planes[plane][at..][..len]);
        }
    }

    /// Puts the filtered lines above the first row in place. Call before that
    /// row is filtered.
    pub fn restore_filtered(&mut self) {
        for (plane, filtered) in self.filtered.iter().enumerate() {
            let at = (Self::ABOVE - Self::PREDICTED_FROM) * self.strides[plane];
            self.planes[plane][at..][..filtered.len()].copy_from_slice(filtered);
        }
    }

    /// Moves on by one row, after the first one was filtered and handed on.
    /// Its last lines move above the new first row, the unfiltered version of
    /// the very last ones in their place.
    pub fn slide(&mut self) {
        let step = self.step();
        let sizes = self.format.mb_sizes();
        for (plane, samples) in self.planes.iter_mut().enumerate() {
            let stride = self.strides[plane];
            let first = step * sizes[plane].1;
            samples.copy_within(first * stride..(first + Self::ABOVE) * stride, 0);
            let (filtered, unfiltered) = (&mut self.filtered[plane], &self.unfiltered[plane]);
            let last = &mut samples[(Self::ABOVE - Self::PREDICTED_FROM) * stride..];
            let last = &mut last[..filtered.len()];
            filtered.copy_from_slice(last);
            last.copy_from_slice(unfiltered);
        }
        self.first_row += step;
    }

    /// Paints mid-grey into every macroblock of `row` that no slice claimed,
    /// so a hole never shows samples of an earlier picture. Returns how many
    /// there were.
    pub fn grey_unclaimed(&mut self, row: usize, neighbourhood: &Neighbourhood<INTERLACED>) -> u32 {
        let mut concealed = 0;
        for x in 0..self.width_mbs {
            if neighbourhood.slice_of(row * self.width_mbs + x).is_some() {
                continue;
            }
            concealed += 1;
            for (plane, (columns, lines)) in self.format.mb_sizes().into_iter().enumerate() {
                for line in 0..lines {
                    let at = self.at(plane, x * columns, row * lines + line);
                    self.planes[plane][at..][..columns].fill(self.format.grey(plane));
                }
            }
        }
        concealed
    }

    /// Whole lines `lines` of the picture.
    fn lines(&self, plane: usize, lines: std::ops::Range<usize>) -> &[F::Sample] {
        &self.planes[plane][self.at(plane, 0, lines.start)..self.at(plane, 0, lines.end)]
    }
}

/// Where the final samples of a picture go: into the frame that is shown, and
/// for a reference picture into the bands that others predict from.
pub struct Finished<F: Format = Common> {
    format: F,
    reference: Option<PictureWriter>,
    frame: FrameWriter<F::Sample>,
    height_mbs: usize,
}

impl Finished {
    pub fn new(
        width_mbs: usize,
        height_mbs: usize,
        crop: Cropping,
        reference: Option<PictureWriter>,
    ) -> Self {
        Self::of(Common, (width_mbs, height_mbs), crop, reference)
    }

    pub fn into_frame(self, pts: Duration, concealed_macroblocks: u32) -> Frame {
        let ([width, ..], [height, ..], planes) = (self.frame.width, self.frame.height, self.frame.planes);
        Frame {
            pts,
            width: width as u32,
            height: height as u32,
            planes,
            strides: self.frame.width,
            concealed_macroblocks,
        }
    }
}

impl<F: Format> Finished<F> {
    /// For a picture of a format that has `size` macroblocks.
    pub fn of(
        format: F,
        (width_mbs, height_mbs): (usize, usize),
        crop: Cropping,
        reference: Option<PictureWriter>,
    ) -> Self {
        Self {
            format,
            reference,
            frame: FrameWriter::new(format, width_mbs, height_mbs, crop),
            height_mbs,
        }
    }

    /// Hands on what is final once `row` is filtered: the last lines of the
    /// row above it, and all but the last lines of `row` itself. `motion` is
    /// that of `row`. `field_pairs` says for the pairs that start in it whether
    /// they are field macroblocks, if there are any pairs.
    pub fn take_row<const INTERLACED: bool>(
        &mut self,
        window: &Window<INTERLACED, F>,
        row: usize,
        motion: impl Iterator<Item = ColocatedMb>,
        field_pairs: impl Iterator<Item = bool>,
    ) {
        let unsettled = Window::<INTERLACED, F>::unsettled(self.format);
        let sizes = self.format.mb_sizes();
        if row > 0 {
            self.lines(window, |plane| {
                let end = row * sizes[plane].1;
                end - unsettled[plane]..end
            });
            self.end_row();
        }
        if let Some(reference) = &mut self.reference {
            reference.motion(motion);
            if INTERLACED {
                reference.field_pairs(field_pairs);
            }
        }
        self.lines(window, |plane| {
            let start = row * sizes[plane].1;
            start..start + sizes[plane].1 - unsettled[plane]
        });
        // Nothing comes below the last row to change it any more.
        if row + 1 == self.height_mbs {
            self.lines(window, |plane| {
                let end = (row + 1) * sizes[plane].1;
                end - unsettled[plane]..end
            });
            self.end_row();
        }
    }

    fn lines<const INTERLACED: bool>(
        &mut self,
        window: &Window<INTERLACED, F>,
        range: impl Fn(usize) -> std::ops::Range<usize>,
    ) {
        for (plane, (columns, _)) in self.format.mb_sizes().into_iter().enumerate() {
            if columns == 0 {
                continue;
            }
            let range = range(plane);
            let lines = window.lines(plane, range.clone());
            if let Some(reference) = &mut self.reference {
                self.format.publish(reference, plane, lines);
            }
            self.frame.lines(plane, range.start, lines);
        }
    }

    fn end_row(&mut self) {
        if let Some(reference) = &mut self.reference {
            reference.end_row();
        }
    }

    /// The display rectangle: its width, its height, and the samples of each
    /// plane without anything between the lines.
    pub fn into_planes(self) -> (usize, usize, [Vec<F::Sample>; 3]) {
        (self.frame.width[0], self.frame.height[0], self.frame.planes)
    }
}

/// Collects the display rectangle of a picture, line by line.
struct FrameWriter<S> {
    /// First column and line of the rectangle, and its size, per plane.
    left: [usize; 3],
    top: [usize; 3],
    width: [usize; 3],
    height: [usize; 3],
    /// Samples per line of the coded picture.
    coded_width: [usize; 3],
    planes: [Vec<S>; 3],
}

impl<S: Copy> FrameWriter<S> {
    fn new(
        format: impl Format<Sample = S>,
        width_mbs: usize,
        height_mbs: usize,
        crop: Cropping,
    ) -> Self {
        let sizes = format.mb_sizes();
        let (width, height) = crop.display_size(width_mbs * 16, height_mbs * 16);
        let width = sizes.map(|(columns, _)| (width * columns).div_ceil(16));
        let height = sizes.map(|(_, lines)| (height * lines).div_ceil(16));
        Self {
            left: sizes.map(|(columns, _)| crop.left * columns / 16),
            top: sizes.map(|(_, lines)| crop.top * lines / 16),
            width,
            height,
            coded_width: sizes.map(|(columns, _)| width_mbs * columns),
            planes: std::array::from_fn(|plane| Vec::with_capacity(width[plane] * height[plane])),
        }
    }

    /// Takes the whole coded lines `samples` of a plane, the first of which is
    /// line `first` of the picture.
    fn lines(&mut self, plane: usize, first: usize, samples: &[S]) {
        let (left, width, coded) = (self.left[plane], self.width[plane], self.coded_width[plane]);
        let (top, end) = (self.top[plane], first + samples.len() / coded);
        let shown = first.max(top)..end.min(top + self.height[plane]);
        if shown.is_empty() {
            return;
        }
        let shown = &samples[(shown.start - first) * coded..(shown.end - first) * coded];
        let out = &mut self.planes[plane];
        if width == coded {
            out.extend_from_slice(shown);
            return;
        }
        for line in shown.chunks_exact(coded) {
            out.extend_from_slice(&line[left..left + width]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::format::SampleFormat;
    use super::super::picture::MB_LINES;
    use super::*;
    use crate::codec::h264::picture::{Picture, RefPicture, Structure};

    fn raw(plane: usize, x: usize, y: usize) -> u8 {
        (y * 7 + x * 3 + plane * 40) as u8 | 1
    }

    /// Stands in for reconstruction: every sample of the row gets its raw
    /// value.
    fn reconstruct<const INTERLACED: bool>(window: &mut Window<INTERLACED>, row: usize) {
        for (plane, size) in MB_LINES.into_iter().enumerate() {
            for y in row * size..(row + 1) * size {
                for x in 0..window.strides[plane] {
                    let at = window.at(plane, x, y);
                    window.planes[plane][at] = raw(plane, x, y);
                }
            }
        }
    }

    /// Stands in for the filter, order included: every line it may touch is
    /// doubled and then gets the number of the row that is being filtered.
    /// `row` is the first of a row of macroblock pairs.
    fn touch(sample: u8, row: usize) -> u8 {
        sample.wrapping_mul(2).wrapping_add(row as u8)
    }

    fn filter<const INTERLACED: bool>(window: &mut Window<INTERLACED>, row: usize) {
        for (plane, size) in MB_LINES.into_iter().enumerate() {
            let reach = Window::<INTERLACED, Common>::unsettled(Common)[plane];
            let top = if row == 0 { 0 } else { row * size - reach };
            for y in top..(row + window.step()) * size {
                for x in 0..window.strides[plane] {
                    let at = window.at(plane, x, y);
                    window.planes[plane][at] = touch(window.planes[plane][at], row);
                }
            }
        }
    }

    /// What reconstructing the whole picture and then filtering it gives.
    fn expected<const INTERLACED: bool>(
        window: &Window<INTERLACED>,
        plane: usize,
        x: usize,
        y: usize,
    ) -> u8 {
        let (size, step) = (MB_LINES[plane], window.step());
        let row = y / size / step * step;
        let next = row + step;
        let own = touch(raw(plane, x, y), row);
        let reach = Window::<INTERLACED, Common>::unsettled(Common)[plane];
        if next < window.height_mbs && y >= next * size - reach {
            touch(own, next)
        } else {
            own
        }
    }

    fn motion(row: usize) -> impl Iterator<Item = ColocatedMb> {
        (0..2).map(move |x| ColocatedMb {
            ref_id: [(row * 2 + x) as u32; 4],
            ..ColocatedMb::EMPTY
        })
    }

    /// Which macroblock pairs are said to be field macroblocks.
    fn field_pairs(row: usize, step: usize) -> impl Iterator<Item = bool> {
        let row_of_pairs = step == 2 && row.is_multiple_of(2);
        (0..2).filter(move |_| row_of_pairs).map(move |x| (row / 2 + x) % 2 == 1)
    }

    fn check<const INTERLACED: bool>(picture: &Picture, window: &Window<INTERLACED>) {
        let frame = RefPicture { picture, part: Structure::Frame };
        for (plane, size) in MB_LINES.into_iter().enumerate() {
            for y in 0..window.height_mbs * size {
                for x in 0..window.strides[plane] {
                    let sample = frame.sample(plane, x, y);
                    assert_eq!(sample, expected(window, plane, x, y), "{plane}: {x}, {y}");
                }
            }
        }
        for y in 0..window.height_mbs {
            for x in 0..2 {
                assert_eq!(picture.motion(x, y).ref_id, [(y * 2 + x) as u32; 4]);
                let is_field = window.step() == 2 && (y / 2 + x) % 2 == 1;
                assert_eq!(picture.is_field_pair(x, y / 2), is_field, "{x}, {y}");
            }
        }
    }

    /// Row by row through the small window comes out as the whole picture
    /// would, intra prediction sees unfiltered samples, and a row is only
    /// given away once the one below it is filtered.
    #[test]
    fn a_sliding_window_gives_the_same_picture_as_a_whole_one() {
        slides_like_a_whole_one::<false, 5>(Window::sliding(2, 5));
        slides_like_a_whole_one::<true, 5>(Window::sliding(2, 5));
        slides_like_a_whole_one::<true, 6>(Window::sliding_in_pairs(2, 6));
    }

    fn slides_like_a_whole_one<const INTERLACED: bool, const HEIGHT: usize>(
        mut window: Window<INTERLACED>,
    ) {
        let step = window.step();
        let (picture, writer) = Picture::new(2, HEIGHT, &Default::default());
        let mut finished = Finished::new(2, HEIGHT, Cropping::default(), Some(writer));
        // What an earlier picture left behind must not matter.
        window.planes.iter_mut().for_each(|plane| plane.fill(99));
        window.begin_picture();
        for first in (0..HEIGHT).step_by(step) {
            let next = first + step;
            assert!(window.holds(first) && window.holds(next - 1) && !window.holds(next));
            (first..next).for_each(|row| reconstruct(&mut window, row));
            // The macroblocks of a field have the last line but one above them.
            for up in 1..=if first == 0 { 0 } else { step } {
                for (plane, size) in MB_LINES.into_iter().enumerate() {
                    let above = window.at(plane, 3, first * size - up);
                    let want = raw(plane, 3, first * size - up);
                    assert_eq!(window.planes[plane][above], want, "row {first}, plane {plane}");
                }
            }
            window.keep_unfiltered();
            window.restore_filtered();
            filter(&mut window, first);
            for row in first..next {
                finished.take_row(&window, row, motion(row), field_pairs(row, step));
            }
            let there = if next == HEIGHT { HEIGHT } else { next - 1 };
            assert_eq!(picture.rows_there(), there, "after row {first}");
            if next < HEIGHT {
                window.slide();
            }
        }
        check(&picture, &window);
        let frame = finished.into_frame(Duration::ZERO, 0);
        for plane in 0..3 {
            for (at, &sample) in frame.planes[plane].iter().enumerate() {
                let (x, y) = (at % frame.strides[plane], at / frame.strides[plane]);
                assert_eq!(sample, expected(&window, plane, x, y));
            }
        }
    }

    /// Slices out of order: from row 2 on the window holds everything, is
    /// filled from below, and filtered at the end.
    #[test]
    fn a_window_that_grows_gives_the_same_picture() {
        const HEIGHT: usize = 6;
        let (picture, writer) = Picture::new(2, HEIGHT, &Default::default());
        let mut finished = Finished::new(2, HEIGHT, Cropping::default(), Some(writer));
        let mut window = Window::<false>::sliding(2, HEIGHT);
        for row in 0..2 {
            reconstruct(&mut window, row);
            window.keep_unfiltered();
            window.restore_filtered();
            filter(&mut window, row);
            finished.take_row(&window, row, motion(row), field_pairs(row, 1));
            window.slide();
        }
        window.grow();
        assert!(window.holds(2) && window.holds(HEIGHT - 1));
        for row in (2..HEIGHT).rev() {
            reconstruct(&mut window, row);
        }
        window.restore_filtered();
        for row in 2..HEIGHT {
            filter(&mut window, row);
            finished.take_row(&window, row, motion(row), field_pairs(row, 1));
        }
        check(&picture, &window);
        // The next picture starts small again.
        window.begin_picture();
        assert!(window.holds(0) && !window.holds(1));
    }

    /// Only macroblocks nobody decoded are painted.
    #[test]
    fn grey_unclaimed_paints_only_unclaimed_macroblocks() {
        let mut window = Window::whole(2, 2);
        window.planes.iter_mut().for_each(|plane| plane.fill(40));
        let mut neighbourhood = Neighbourhood::new(2, 2);
        neighbourhood.begin_macroblock(0, 0);
        neighbourhood.begin_macroblock(3, 0);
        assert_eq!(window.grey_unclaimed(0, &neighbourhood), 1);
        assert_eq!(window.grey_unclaimed(1, &neighbourhood), 1);
        for (plane, size) in MB_LINES.into_iter().enumerate() {
            for (x, y, want) in [(0, 0, 40), (1, 0, 128), (0, 1, 128), (1, 1, 40)] {
                for (dx, dy) in [(0, 0), (size - 1, size - 1)] {
                    let at = window.at(plane, x * size + dx, y * size + dy);
                    assert_eq!(window.planes[plane][at], want, "plane {plane}, ({x}, {y})");
                }
            }
        }
    }

    #[test]
    fn cropping_copies_the_right_rectangle() {
        let mut window = Window::whole(2, 2);
        window.planes.iter_mut().for_each(|plane| plane.fill(50));
        // Mark one sample per plane so the crop offset can be checked rather
        // than just the resulting size.
        for (plane, x, y) in [(0, 4, 6), (2, 2, 3)] {
            let at = window.at(plane, x, y);
            window.planes[plane][at] = 200;
        }
        let crop = Cropping::from_sps_offsets(SampleFormat::COMMON, 2, 0, 3, 0, false);
        let mut finished = Finished::new(2, 2, crop, None);
        for row in 0..2 {
            finished.take_row(&window, row, motion(row), field_pairs(row, 1));
        }
        let frame = finished.into_frame(Duration::from_millis(40), 3);
        assert_eq!((frame.width, frame.height), (28, 26));
        assert_eq!(frame.strides, [28, 14, 14]);
        assert_eq!(frame.planes[0].len(), 28 * 26);
        assert_eq!(frame.planes[1].len(), 14 * 13);
        // The marked samples moved left by 4 and up by 6, chroma by half that.
        assert_eq!((frame.planes[0][0], frame.planes[0][1]), (200, 50));
        assert_eq!((frame.planes[2][0], frame.planes[2][1]), (200, 50));
        assert_eq!(frame.pts, Duration::from_millis(40));
        assert_eq!(frame.concealed_macroblocks, 3);
    }

    /// Lines cut off at the top and the bottom, more than a row of macroblocks
    /// of them, with whole lines and with narrower ones.
    #[test]
    fn cropping_keeps_the_right_lines() {
        let mut window = Window::whole(1, 3);
        for row in 0..3 {
            reconstruct(&mut window, row);
        }
        for left in [0, 1] {
            let crop = Cropping::from_sps_offsets(SampleFormat::COMMON, left, 0, 9, 1, false);
            let mut finished = Finished::new(1, 3, crop, None);
            for row in 0..3 {
                finished.take_row(&window, row, motion(row), field_pairs(row, 1));
            }
            let frame = finished.into_frame(Duration::ZERO, 0);
            for (plane, scale) in [2, 1, 1].into_iter().enumerate() {
                let columns = left as usize * scale..8 * scale;
                let expected: Vec<u8> = (9 * scale..23 * scale)
                    .flat_map(|y| columns.clone().map(move |x| raw(plane, x, y)))
                    .collect();
                assert!(frame.planes[plane] == expected, "left {left} plane {plane}");
            }
        }
    }
}
