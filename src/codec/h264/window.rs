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

use std::time::Duration;

use super::neighbour::Neighbourhood;
use super::picture::{ColocatedMb, Cropping, PictureWriter, MB_LINES};
use crate::media::Frame;

/// Lines kept above the first row: as many as the filter loads across a
/// macroblock edge. (For chroma it loads more than it needs.)
const ABOVE: usize = 4;

/// The last lines of a row that filtering the next row can still change.
const UNSETTLED: [usize; 3] = [3, 1, 1];

/// Macroblock rows of a picture in the making, in 4:2:0 planar 8-bit.
#[derive(Debug, Clone)]
pub struct Window<const INTERLACED: bool = false> {
    width_mbs: usize,
    height_mbs: usize,
    /// The lines above the first row, then the rows held.
    pub planes: [Vec<u8>; 3],
    pub strides: [usize; 3],
    /// The first macroblock row held.
    first_row: usize,
    /// How many rows are held.
    rows: usize,
    /// The filtered version of the line above the first row, while the
    /// unfiltered one is in its place.
    filtered: [Vec<u8>; 3],
    /// The unfiltered last line of the first row, while that row is filtered.
    unfiltered: [Vec<u8>; 3],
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
        let strides = MB_LINES.map(|lines| width_mbs * lines);
        let planes = |lines: [usize; 3]| {
            std::array::from_fn(|plane| vec![128; lines[plane] * strides[plane]])
        };
        Self {
            width_mbs,
            height_mbs,
            planes: planes(std::array::from_fn(|plane| ABOVE + MB_LINES[plane])),
            strides,
            first_row: 0,
            rows: 1.min(height_mbs),
            filtered: planes([1; 3]),
            unfiltered: planes([1; 3]),
        }
    }

    /// Goes back to the first row, for a new picture. Whatever samples the
    /// last one left stay: every macroblock is written or painted grey before
    /// anything reads it.
    pub fn begin_picture(&mut self) {
        self.first_row = 0;
        self.rows = 1.min(self.height_mbs);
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
        for (plane, samples) in self.planes.iter_mut().enumerate() {
            let lines = ABOVE + self.rows * MB_LINES[plane];
            if samples.len() < lines * self.strides[plane] {
                samples.resize(lines * self.strides[plane], 128);
            }
        }
    }

    /// The line of the window that holds line `y` of the picture.
    #[inline(always)]
    pub fn line(&self, plane: usize, y: usize) -> usize {
        y + ABOVE - self.first_row * MB_LINES[plane]
    }

    /// The index of sample `(x, y)` of the picture in its plane.
    #[inline(always)]
    pub fn at(&self, plane: usize, x: usize, y: usize) -> usize {
        self.line(plane, y) * self.strides[plane] + x
    }

    /// Keeps the unfiltered last line of the first row, which the next row
    /// predicts from. Call before that row is filtered.
    pub fn keep_unfiltered(&mut self) {
        for (plane, size) in MB_LINES.into_iter().enumerate() {
            let at = self.at(plane, 0, (self.first_row + 1) * size - 1);
            self.unfiltered[plane].copy_from_slice(&self.planes[plane][at..][..self.strides[plane]]);
        }
    }

    /// Puts the filtered line above the first row in place. Call before that
    /// row is filtered.
    pub fn restore_filtered(&mut self) {
        for plane in 0..3 {
            let at = (ABOVE - 1) * self.strides[plane];
            self.planes[plane][at..][..self.strides[plane]].copy_from_slice(&self.filtered[plane]);
        }
    }

    /// Moves on by one row, after the first one was filtered and handed on.
    /// Its last lines move above the new first row, the unfiltered version of
    /// the very last one in its place.
    pub fn slide(&mut self) {
        for (plane, samples) in self.planes.iter_mut().enumerate() {
            let stride = self.strides[plane];
            let lines = MB_LINES[plane] * stride..(MB_LINES[plane] + ABOVE) * stride;
            samples.copy_within(lines, 0);
            let last = &mut samples[(ABOVE - 1) * stride..][..stride];
            self.filtered[plane].copy_from_slice(last);
            last.copy_from_slice(&self.unfiltered[plane]);
        }
        self.first_row += 1;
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
            for (plane, size) in MB_LINES.into_iter().enumerate() {
                for line in 0..size {
                    let at = self.at(plane, x * size, row * size + line);
                    self.planes[plane][at..][..size].fill(128);
                }
            }
        }
        concealed
    }

    /// Whole lines `lines` of the picture.
    fn lines(&self, plane: usize, lines: std::ops::Range<usize>) -> &[u8] {
        &self.planes[plane][self.at(plane, 0, lines.start)..self.at(plane, 0, lines.end)]
    }
}

/// Where the final samples of a picture go: into the frame that is shown, and
/// for a reference picture into the bands that others predict from.
pub struct Finished {
    reference: Option<PictureWriter>,
    frame: FrameWriter,
    height_mbs: usize,
}

impl Finished {
    pub fn new(
        width_mbs: usize,
        height_mbs: usize,
        crop: Cropping,
        reference: Option<PictureWriter>,
    ) -> Self {
        Self {
            reference,
            frame: FrameWriter::new(width_mbs, height_mbs, crop),
            height_mbs,
        }
    }

    /// Hands on what is final once `row` is filtered: the last lines of the
    /// row above it, and all but the last lines of `row` itself. `motion` is
    /// that of `row`.
    pub fn take_row<const INTERLACED: bool>(
        &mut self,
        window: &Window<INTERLACED>,
        row: usize,
        motion: impl Iterator<Item = ColocatedMb>,
    ) {
        if row > 0 {
            self.lines(window, |plane| {
                let end = row * MB_LINES[plane];
                end - UNSETTLED[plane]..end
            });
            self.end_row();
        }
        if let Some(reference) = &mut self.reference {
            reference.motion(motion);
        }
        self.lines(window, |plane| {
            let start = row * MB_LINES[plane];
            start..start + MB_LINES[plane] - UNSETTLED[plane]
        });
        // Nothing comes below the last row to change it any more.
        if row + 1 == self.height_mbs {
            self.lines(window, |plane| {
                let end = (row + 1) * MB_LINES[plane];
                end - UNSETTLED[plane]..end
            });
            self.end_row();
        }
    }

    fn lines<const INTERLACED: bool>(
        &mut self,
        window: &Window<INTERLACED>,
        range: impl Fn(usize) -> std::ops::Range<usize>,
    ) {
        for plane in 0..3 {
            let range = range(plane);
            let lines = window.lines(plane, range.clone());
            if let Some(reference) = &mut self.reference {
                reference.lines(plane, lines);
            }
            self.frame.lines(plane, range.start, lines);
        }
    }

    fn end_row(&mut self) {
        if let Some(reference) = &mut self.reference {
            reference.end_row();
        }
    }

    pub fn into_frame(self, pts: Duration, concealed_macroblocks: u32) -> Frame {
        self.frame.into_frame(pts, concealed_macroblocks)
    }
}

/// Collects the display rectangle of a picture, line by line.
struct FrameWriter {
    /// First column and line of the rectangle, and its size, per plane.
    left: [usize; 3],
    top: [usize; 3],
    width: [usize; 3],
    height: [usize; 3],
    /// Samples per line of the coded picture.
    coded_width: [usize; 3],
    planes: [Vec<u8>; 3],
}

impl FrameWriter {
    fn new(width_mbs: usize, height_mbs: usize, crop: Cropping) -> Self {
        let (width, height) = crop.display_size(width_mbs * 16, height_mbs * 16);
        let chroma = |luma: usize| [luma, luma.div_ceil(2), luma.div_ceil(2)];
        let (width, height) = (chroma(width), chroma(height));
        Self {
            left: [crop.left, crop.left / 2, crop.left / 2],
            top: [crop.top, crop.top / 2, crop.top / 2],
            width,
            height,
            coded_width: MB_LINES.map(|lines| width_mbs * lines),
            planes: std::array::from_fn(|plane| Vec::with_capacity(width[plane] * height[plane])),
        }
    }

    /// Takes the whole coded lines `samples` of a plane, the first of which is
    /// line `first` of the picture.
    fn lines(&mut self, plane: usize, first: usize, samples: &[u8]) {
        let (left, width) = (self.left[plane], self.width[plane]);
        let shown = self.top[plane]..self.top[plane] + self.height[plane];
        let out = &mut self.planes[plane];
        for (y, line) in (first..).zip(samples.chunks_exact(self.coded_width[plane])) {
            if shown.contains(&y) {
                out.extend_from_slice(&line[left..left + width]);
            }
        }
    }

    fn into_frame(self, pts: Duration, concealed_macroblocks: u32) -> Frame {
        Frame {
            pts,
            width: self.width[0] as u32,
            height: self.height[0] as u32,
            planes: self.planes,
            strides: self.width,
            concealed_macroblocks,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h264::inter::Lines;
    use crate::codec::h264::picture::Picture;

    /// How many lines the pretend filter below changes above and below an
    /// edge: as many as the real one can.
    const REACH: [usize; 3] = UNSETTLED;

    fn raw(plane: usize, x: usize, y: usize) -> u8 {
        (y * 7 + x * 3 + plane * 40) as u8 | 1
    }

    /// Stands in for reconstruction: every sample of the row gets its raw
    /// value.
    fn reconstruct(window: &mut Window, row: usize) {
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
    fn touch(sample: u8, row: usize) -> u8 {
        sample.wrapping_mul(2).wrapping_add(row as u8)
    }

    fn filter(window: &mut Window, row: usize) {
        for (plane, size) in MB_LINES.into_iter().enumerate() {
            let top = if row == 0 { 0 } else { row * size - REACH[plane] };
            for y in top..(row + 1) * size {
                for x in 0..window.strides[plane] {
                    let at = window.at(plane, x, y);
                    window.planes[plane][at] = touch(window.planes[plane][at], row);
                }
            }
        }
    }

    /// What reconstructing the whole picture and then filtering it gives.
    fn expected(height_mbs: usize, plane: usize, x: usize, y: usize) -> u8 {
        let size = MB_LINES[plane];
        let row = y / size;
        let own = touch(raw(plane, x, y), row);
        if row + 1 < height_mbs && y >= (row + 1) * size - REACH[plane] {
            touch(own, row + 1)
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

    fn check(picture: &Picture, height_mbs: usize) {
        for plane in 0..3 {
            let lines = match plane {
                0 => picture.luma(),
                _ => picture.chroma(plane - 1),
            };
            let per_piece = 1 << lines.piece_shift();
            for y in 0..lines.height() {
                for x in 0..lines.width() {
                    let sample = lines.piece(y / per_piece)[y % per_piece * lines.stride() + x];
                    assert_eq!(sample, expected(height_mbs, plane, x, y), "{plane}: {x}, {y}");
                }
            }
        }
        for y in 0..height_mbs {
            for x in 0..2 {
                assert_eq!(picture.motion(x, y).ref_id, [(y * 2 + x) as u32; 4]);
            }
        }
    }

    /// Row by row through the small window comes out as the whole picture
    /// would, intra prediction sees unfiltered samples, and a row is only
    /// given away once the one below it is filtered.
    #[test]
    fn a_sliding_window_gives_the_same_picture_as_a_whole_one() {
        const HEIGHT: usize = 5;
        let (picture, writer) = Picture::new(2, HEIGHT, &Default::default());
        let mut finished = Finished::new(2, HEIGHT, Cropping::default(), Some(writer));
        let mut window = Window::sliding(2, HEIGHT);
        // What an earlier picture left behind must not matter.
        window.planes.iter_mut().for_each(|plane| plane.fill(99));
        window.begin_picture();
        for row in 0..HEIGHT {
            assert!(window.holds(row) && !window.holds(row + 1));
            reconstruct(&mut window, row);
            if row > 0 {
                for (plane, size) in MB_LINES.into_iter().enumerate() {
                    let above = window.at(plane, 3, row * size - 1);
                    let want = raw(plane, 3, row * size - 1);
                    assert_eq!(window.planes[plane][above], want, "row {row}, plane {plane}");
                }
            }
            window.keep_unfiltered();
            window.restore_filtered();
            filter(&mut window, row);
            finished.take_row(&window, row, motion(row));
            let there = if row + 1 == HEIGHT { HEIGHT } else { row };
            assert_eq!(picture.rows_there(), there, "after row {row}");
            if row + 1 < HEIGHT {
                window.slide();
            }
        }
        check(&picture, HEIGHT);
        let frame = finished.into_frame(Duration::ZERO, 0);
        for plane in 0..3 {
            for (at, &sample) in frame.planes[plane].iter().enumerate() {
                let (x, y) = (at % frame.strides[plane], at / frame.strides[plane]);
                assert_eq!(sample, expected(HEIGHT, plane, x, y));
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
        let mut window = Window::sliding(2, HEIGHT);
        for row in 0..2 {
            reconstruct(&mut window, row);
            window.keep_unfiltered();
            window.restore_filtered();
            filter(&mut window, row);
            finished.take_row(&window, row, motion(row));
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
            finished.take_row(&window, row, motion(row));
        }
        check(&picture, HEIGHT);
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
        let crop = Cropping::from_sps_offsets(2, 0, 3, 0, false);
        let mut finished = Finished::new(2, 2, crop, None);
        for row in 0..2 {
            finished.take_row(&window, row, motion(row));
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
}
