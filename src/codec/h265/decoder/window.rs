//! The samples of a picture while it is being decoded, and where they go.
//!
//! A picture is decoded from top to bottom in a small private buffer, the
//! [`Window`]: one row of coding tree blocks, and the lines above it that the
//! row still reads or changes. When a row is done both loop filters run over
//! it right there, while it is still in the processor's cache. Then the buffer
//! itself becomes a [`Band`] of the picture that later ones predict from, the
//! shown part of it is copied into the frame, and the next row gets another
//! buffer. H.264 works row by row too, in `h264/window.rs`; what differs is
//! below.
//!
//! # What is final, and when
//!
//! The standard filters the whole reconstructed picture, one step after the
//! other (8.7.1): vertical edges, horizontal edges, sample adaptive offset.
//! Doing it row by row gives the same samples if each step finds what the step
//! before it left. With the rows up to luma line `b` reconstructed:
//!
//! - **Vertical edges** change samples left and right only, so all lines above
//!   `b` can have theirs done.
//! - **Horizontal edges** lie on multiples of 8 luma lines, and of 8 chroma
//!   lines (8.7.2.3, 8.7.2.5). Filtering one reads four luma lines on either
//!   side and changes three; for chroma it reads two and changes one
//!   (8.7.2.5.7, 8.7.2.5.8). The edge at `b` needs the row below, so three
//!   luma lines and one chroma line above `b` are not deblocked yet. Whether
//!   that edge is filtered at all depends on the slice and tile of the *lower*
//!   block (8.7.2.4), which is not known yet, so they always wait.
//! - **Sample adaptive offset** compares a sample with its neighbours one line
//!   above and below, deblocked (8.7.3.2). So it has to stop one line earlier:
//!   four luma lines and two chroma lines above `b`.
//!
//! That is [`ABOVE`], and it does not depend on the size of the coding tree
//! blocks. In 4:2:2 and 4:4:4 the chroma planes are as high as the luma plane.
//! Two of their lines would do there too, but four go with the same rows. It always applies, whether a picture uses these tools or not: the
//! samples would be there a few lines earlier, for a second set of rules.
//!
//! - **Intra prediction reads samples from before the filters** (8.4.4.2.2):
//!   of the row above only its last line. The window keeps both versions of
//!   that line, and holds the unfiltered one in place while a row is decoded
//!   and the filtered one while it is filtered.
//! - **Blocks that stay as they are**, `pcm_loop_filter_disabled_flag` and
//!   `cu_transquant_bypass_flag`, and the flags for edges between slices and
//!   tiles are all worked out per block while decoding, in the
//!   [`FilterMap`](super::filter_map::FilterMap). Of two slices or tiles the
//!   flag of the later one counts, so everything about a line above `b - 4` is
//!   known once the rows up to `b` are decoded.
//! - **Tiles** next to each other are decoded one after the other (6.5.1), so
//!   no row is complete before the last tile beside it has begun. The window
//!   then holds the whole row of tiles, and its rows are filtered together at
//!   the end. Tiles that are only stacked keep the rows in order and need
//!   nothing.

use std::ops::Range;
use std::time::Duration;

use super::reference::{Band, BandLayout, Chroma, Format};
use super::sample::{Depth, Sample};
use crate::media::{DeepFrame, Frame};

/// The last luma lines of a row that are not final before the row below is
/// filtered, and that filtering it reads. In a plane of half the height they
/// are half as many, see [`Chroma::above`].
pub const ABOVE: usize = 4;

/// Some rows of coding tree blocks of a picture in the making.
#[derive(Default)]
pub struct Window<S> {
    /// The lines above the first one held, then those held.
    band: Band<S>,
    pub strides: [usize; 3],
    pub depths: [Depth<S>; 3],
    pub chroma: Chroma,
    /// The luma lines held.
    start: usize,
    end: usize,
    /// The filtered version of the line above the first one, while the
    /// unfiltered one is in its place.
    filtered: [Vec<S>; 3],
    /// The unfiltered last line, while the lines held are filtered.
    unfiltered: [Vec<S>; 3],
}

impl<S: Sample> Window<S> {
    /// Starts a picture with its first band, in a used buffer if there is one.
    ///
    /// Whatever samples that has stay: a picture is only output when every
    /// coding tree block of it has been decoded.
    pub fn begin_picture(&mut self, layout: &BandLayout, spare: Option<Band<S>>) {
        self.strides = layout.strides::<S>();
        self.chroma = layout.format.chroma;
        self.depths = std::array::from_fn(|component| layout.format.depth(component));
        (self.start, self.end) = (0, layout.bands[0].end);
        self.band = spare.unwrap_or_default();
        layout.size(&mut self.band, 0);
        for (plane, stride) in self.strides.into_iter().enumerate() {
            self.filtered[plane].resize(stride, S::default());
            self.unfiltered[plane].resize(stride, S::default());
        }
    }

    /// The luma line after the last one held.
    pub fn end(&self) -> usize {
        self.end
    }

    /// The place of sample `(x, y)` of the picture in [`Self::plane`].
    #[inline(always)]
    pub fn at(&self, plane: usize, x: usize, y: usize) -> usize {
        self.line(plane, y) * self.strides[plane] + x
    }

    /// The line of the window that holds line `y` of the picture.
    #[inline(always)]
    pub fn line(&self, plane: usize, y: usize) -> usize {
        y + self.chroma.above::<S>(plane) - (self.start >> self.chroma.shifts::<S>(plane).1)
    }

    #[inline(always)]
    pub fn plane(&mut self, plane: usize) -> &mut [S] {
        &mut self.band.planes[plane]
    }

    /// Each plane from the start of luma line `y` on, or of the chroma line that
    /// goes with it.
    #[inline(always)]
    pub fn starting_at(&mut self, y: usize) -> [&mut [S]; 3] {
        let at: [usize; 3] = std::array::from_fn(|plane| self.at(plane, 0, y >> self.chroma.shifts::<S>(plane).1));
        let [y, cb, cr] = &mut self.band.planes;
        [&mut y[at[0]..], &mut cb[at[1]..], &mut cr[at[2]..]]
    }

    /// Whether these luma lines are among those held.
    pub fn holds(&self, lines: Range<usize>) -> bool {
        self.start <= lines.start && lines.end <= self.end
    }

    /// Whole lines of a plane, by their numbers in the picture.
    pub fn lines(&self, plane: usize, lines: Range<usize>) -> &[S] {
        &self.band.planes[plane][self.at(plane, 0, lines.start)..self.at(plane, 0, lines.end)]
    }

    /// Keeps the unfiltered last line, which the rows below predict from. Call
    /// before the lines held are filtered.
    pub fn keep_unfiltered(&mut self) {
        for plane in 0..self.chroma.count::<S>() {
            let at = self.at(plane, 0, (self.end >> self.chroma.shifts::<S>(plane).1) - 1);
            let stride = self.strides[plane];
            self.unfiltered[plane].copy_from_slice(&self.band.planes[plane][at..][..stride]);
        }
    }

    /// Puts the filtered line above the first one in place. Call before the
    /// lines held are filtered.
    pub fn restore_filtered(&mut self) {
        for plane in 0..self.chroma.count::<S>() {
            let (above, stride) = (self.chroma.above::<S>(plane), self.strides[plane]);
            let at = (above - 1) * stride;
            self.band.planes[plane][at..][..stride].copy_from_slice(&self.filtered[plane]);
        }
    }

    /// Moves on to the band at `index`, the next one, once the rows held are
    /// filtered. Returns the buffer they are in.
    ///
    /// Their last lines are copied above the first one of the next band, the
    /// unfiltered version of the very last in its place.
    pub fn slide(&mut self, layout: &BandLayout, index: usize, spare: Option<Band<S>>) -> Band<S> {
        let mut next = spare.unwrap_or_default();
        layout.size(&mut next, index);
        for plane in 0..self.chroma.count::<S>() {
            let (above, stride) = (self.chroma.above::<S>(plane), self.strides[plane]);
            let end = self.end >> self.chroma.shifts::<S>(plane).1;
            let to = &mut next.planes[plane][..above * stride];
            to.copy_from_slice(self.lines(plane, end - above..end));
            let line = &mut to[(above - 1) * stride..];
            self.filtered[plane].copy_from_slice(line);
            line.copy_from_slice(&self.unfiltered[plane]);
        }
        (self.start, self.end) = (self.end, layout.bands[index].end);
        std::mem::replace(&mut self.band, next)
    }

    /// Takes the buffer out, once the last rows of the picture are filtered.
    pub fn take(&mut self) -> Band<S> {
        std::mem::take(&mut self.band)
    }
}

/// The part of the picture that is shown, in luma samples (7.4.3.2.1). It is
/// made of whole chroma samples: in 4:2:0 all of it is even.
#[derive(Clone, Copy, Debug)]
pub struct Crop {
    pub left: usize,
    pub top: usize,
    pub width: usize,
    pub height: usize,
}

/// Collects the shown part of a picture, line by line, with no padding between
/// the lines.
pub struct FrameWriter<S> {
    crop: Crop,
    chroma: Chroma,
    /// An empty one where there is no chroma.
    planes: [Vec<S>; 3],
}

impl<S: Sample> FrameWriter<S> {
    pub fn new(crop: Crop, chroma: Chroma) -> FrameWriter<S> {
        let mut planes = [const { Vec::new() }; 3];
        for (plane, samples) in planes.iter_mut().enumerate().take(chroma.count::<S>()) {
            let (across, down) = chroma.shifts::<S>(plane);
            samples.reserve_exact((crop.width >> across) * (crop.height >> down));
        }
        FrameWriter { crop, chroma, planes }
    }

    /// Copies what is shown of the lines `luma`, and of the chroma lines that
    /// go with them.
    pub fn copy(&mut self, window: &Window<S>, luma: Range<usize>) {
        for plane in 0..self.chroma.count::<S>() {
            let (across, down) = self.chroma.shifts::<S>(plane);
            let [left, width] = [self.crop.left, self.crop.width].map(|size| size >> across);
            let [top, height] = [self.crop.top, self.crop.height].map(|size| size >> down);
            let (start, end) = (luma.start >> down, luma.end >> down);
            let shown = window.lines(plane, top.clamp(start, end)..(top + height).clamp(start, end));
            let stride = window.strides[plane];
            if width == stride {
                self.planes[plane].extend_from_slice(shown);
            } else {
                for line in shown.chunks_exact(stride) {
                    self.planes[plane].extend_from_slice(&line[left..left + width]);
                }
            }
        }
    }

    /// The planes, those without padding, with the picture's width and height.
    pub fn into_planes(self) -> ((usize, usize), [Vec<S>; 3]) {
        ((self.crop.width, self.crop.height), self.planes)
    }

    /// How far apart the lines of a 4:2:0 picture are.
    fn strides(&self) -> [usize; 3] {
        [self.crop.width, self.crop.width / 2, self.crop.width / 2]
    }

    /// A 4:2:0 picture of 8 bits. `u8` has its samples as they are wanted.
    pub fn into_frame(self, planes: impl FnOnce([Vec<S>; 3]) -> [Vec<u8>; 3]) -> Frame {
        Frame {
            pts: Duration::ZERO,
            width: self.crop.width as u32,
            height: self.crop.height as u32,
            strides: self.strides(),
            planes: planes(self.planes),
            concealed_macroblocks: 0,
        }
    }

    /// A 4:2:0 picture of more bits, the same way.
    pub fn into_deep_frame(self, format: &Format, planes: impl FnOnce([Vec<S>; 3]) -> [Vec<u16>; 3]) -> DeepFrame {
        DeepFrame {
            pts: Duration::ZERO,
            width: self.crop.width as u32,
            height: self.crop.height as u32,
            bit_depths: format.bit_depths.map(|bits| bits as u8),
            strides: self.strides(),
            planes: planes(self.planes),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::crop_of;
    use super::super::reference::tests::eight;
    use super::super::sample::Wide;
    use super::*;
    use crate::codec::h265::params::Sps;

    /// The conformance window is in chroma samples, two luma ones each way,
    /// and may leave something out on all four sides.
    #[test]
    fn frames_are_cut_out_of_the_picture() {
        let sps = Sps {
            chroma_format_idc: 1,
            pic_width_in_luma_samples: 32,
            pic_height_in_luma_samples: 24,
            conf_win_left_offset: 3,
            conf_win_right_offset: 1,
            conf_win_top_offset: 2,
            conf_win_bottom_offset: 5,
            ..Sps::default()
        };
        let writer = shown::<u8>(&sps);
        let frame = writer.into_frame(|planes| planes);
        assert_eq!((frame.width, frame.height, frame.strides), (24, 10, [24, 12, 12]));
        assert_eq!(frame.planes, [part(6, 4, 24, 10), part(3, 2, 12, 5), part(3, 2, 12, 5)]);

        // In 4:2:2 a step is two columns but one line, in 4:4:4 one of each.
        let sps = |chroma_format_idc| Sps { chroma_format_idc, ..sps.clone() };
        let (size, planes) = shown::<Wide>(&sps(2)).into_planes();
        assert_eq!(size, (24, 17));
        assert_eq!(planes.map(narrow), [part(6, 2, 24, 17), part(3, 2, 12, 17), part(3, 2, 12, 17)]);
        let (size, planes) = shown::<Wide>(&sps(3)).into_planes();
        assert_eq!(size, (28, 17));
        assert_eq!(planes.map(narrow), [0; 3].map(|_| part(3, 2, 28, 17)));
        let (size, planes) = shown::<Wide>(&sps(0)).into_planes();
        assert_eq!(size, (28, 17));
        assert_eq!(planes.map(narrow), [part(3, 2, 28, 17), Vec::new(), Vec::new()]);
    }

    fn narrow(samples: Vec<Wide>) -> Vec<u8> {
        samples.into_iter().map(|sample| sample.to_u16() as u8).collect()
    }

    /// The samples of a part of a plane whose samples say where they are.
    fn part(left: usize, top: usize, width: usize, height: usize) -> Vec<u8> {
        let at = |i: usize| (i / width + top) * 8 + i % width + left;
        (0..width * height).map(|i| at(i) as u8).collect()
    }

    /// What is shown of a picture of 32 by 24 whose samples say where they are.
    fn shown<S: Sample>(sps: &Sps) -> FrameWriter<S> {
        let chroma = Chroma::of_type(sps.chroma_format_idc);
        let layout = BandLayout::new(Format { chroma, ..eight(32, 24) }, 4, &[1, 2]);
        let mut window = Window::<S>::default();
        window.begin_picture(&layout, None);
        let mut writer = FrameWriter::new(crop_of(sps), chroma);
        for (start, end) in [(0, 16), (16, 24)] {
            for plane in 0..chroma.count::<S>() {
                let (across, down) = chroma.shifts::<S>(plane);
                for y in start >> down..end >> down {
                    for x in 0..32 >> across {
                        let at = window.at(plane, x, y);
                        window.plane(plane)[at] = S::from_u16((y * 8 + x) as u16 & 255);
                    }
                }
            }
            if start == 0 {
                window.keep_unfiltered();
                writer.copy(&window, 0..12);
                window.slide(&layout, 1, None);
            } else {
                window.restore_filtered();
                writer.copy(&window, 12..24);
            }
        }
        writer
    }
}
