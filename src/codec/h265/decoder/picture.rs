//! The picture being decoded: its samples, the motion of its prediction
//! blocks, and what the loop filters will want to know about it.
//!
//! The clauses that read or fill these are named at each part; the
//! structure itself is this decoder's own. One [`Picture`] serves for all
//! pictures of a stream, so that its memory is allocated once.

use super::filter_map::{CtbFilter, FilterMap};
use super::loop_filter::LoopFilter;
use super::motion_data::StoredMotion;
#[cfg(test)]
use super::reference::{Chroma, Format, RefPicture};
use super::reference::{Band, BandLayout};
use super::sample::Sample;
#[cfg(test)]
use super::window::Crop;
use super::window::{FrameWriter, Window, ABOVE};
use crate::codec::h265::params::{Pps, Sps};
use crate::codec::frame_threads::{BandWriter, Stop};
use crate::Error;
use std::ops::Range;
use std::sync::Arc;

/// `MaxLumaPs` of levels 6 to 6.2 (table A.8): no larger picture is
/// decoded.
pub const MAX_LUMA_SAMPLES: u64 = 35_651_584;
/// The longest side at those levels: the square root of eight times
/// `MaxLumaPs` (A.4.1).
pub const MAX_SIDE: u32 = 16_888;

/// `SliceAddrRs` of a coding tree block that is not decoded yet.
pub const NOT_DECODED: u32 = u32::MAX;

/// The prediction blocks of a picture and where they lie (`MvLX`,
/// `RefIdxLX` and `PredFlagLX` of 8.5.3.2).
#[derive(Default)]
pub struct MotionField {
    /// One entry for each prediction block in decoding order, after one
    /// that stands for "none".
    blocks: Vec<StoredMotion>,
    /// The entry of `blocks` for each 4x4 luma block of the picture. 0
    /// where nothing is decoded yet or the coding unit is an intra one.
    index: Vec<u32>,
    /// 4x4 blocks per row.
    stride: usize,
}

impl MotionField {
    fn reset(&mut self, width: usize, height: usize) {
        self.blocks.clear();
        self.blocks.push(StoredMotion::default());
        self.stride = width.div_ceil(4);
        self.index.clear();
        self.index.resize(self.stride * height.div_ceil(4), 0);
    }

    /// Records the motion of the prediction block of `w` by `h` luma
    /// samples at `(x, y)`.
    pub fn store(&mut self, x: usize, y: usize, w: usize, h: usize, motion: StoredMotion) {
        let entry = self.blocks.len() as u32;
        self.blocks.push(motion);
        let first = (y / 4) * self.stride + x / 4;
        for row in self.index[first..].chunks_mut(self.stride).take(h / 4) {
            row[..w / 4].fill(entry);
        }
    }

    /// Which prediction block covers luma `(x, y)`: the same number for the
    /// same block, and 0 for none.
    #[inline(always)]
    pub fn block_at(&self, x: usize, y: usize) -> u32 {
        self.index[(y / 4) * self.stride + x / 4]
    }

    /// The motion of a prediction block by its number.
    #[inline(always)]
    pub fn block(&self, number: u32) -> &StoredMotion {
        &self.blocks[number as usize]
    }

    /// The motion that temporal prediction in later pictures reads, of the
    /// luma lines `lines`: that of the top left sample of each 16x16 block
    /// (8.5.3.2.8, where `xColBr` and the others are rounded down to a
    /// multiple of 16). The first line is such a multiple.
    pub fn on_16x16_grid(&self, lines: Range<usize>, out: &mut Vec<StoredMotion>) {
        out.clear();
        let index = &self.index[lines.start / 4 * self.stride..lines.end.div_ceil(4) * self.stride];
        for row in index.chunks(self.stride).step_by(4) {
            out.extend(row.iter().step_by(4).map(|&number| self.blocks[number as usize]));
        }
    }
}

/// The picture being decoded.
#[derive(Default)]
pub struct Picture<S> {
    /// `PicOrderCntVal`.
    pub poc: i32,
    /// `pic_width_in_luma_samples` and `pic_height_in_luma_samples`.
    pub width: usize,
    pub height: usize,
    /// The samples of the band being decoded, before cropping.
    pub window: Window<S>,
    pub motion: MotionField,
    pub filter: FilterMap,
    /// `SliceAddrRs` of each coding tree block in raster order, or
    /// [`NOT_DECODED`].
    pub slice_addr: Vec<u32>,
    /// Whether to run the loop filters.
    filtered: bool,
    loop_filter: LoopFilter<S>,
    output: Option<Output<S>>,
    /// Set when nobody wants the picture any more.
    stop: Stop,
}

/// Where the rows of a picture go that are done.
pub struct Output<S> {
    pub layout: Arc<BandLayout>,
    /// Publishes them for the pictures that predict from this one. Every
    /// picture may be a reference picture (8.3.2).
    pub writer: BandWriter<Band<S>>,
    pub frame: FrameWriter<S>,
    /// The band in the window.
    pub index: usize,
}

impl<S: Sample> Picture<S> {
    /// Makes room for a new picture whose rows go to `output`. Follow it with
    /// [`Self::finish`] or [`Self::abandon`]: until then others may wait for
    /// the rows that are missing.
    pub fn begin(&mut self, sps: &Sps, pps: &Pps, poc: i32, filtered: bool, output: Output<S>, stop: Stop) {
        let width = usize::from(sps.pic_width_in_luma_samples);
        let height = usize::from(sps.pic_height_in_luma_samples);
        self.poc = poc;
        (self.width, self.height) = (width, height);
        self.filtered = filtered;
        let output_chroma = output.layout.format.chroma;
        self.window.begin_picture(&output.layout, output.writer.spare());
        self.output = Some(output);
        self.stop = stop;
        self.motion.reset(width, height);

        let ctbs = sps.pic_width_in_ctbs_y() as usize * sps.pic_height_in_ctbs_y() as usize;
        self.slice_addr.clear();
        self.slice_addr.resize(ctbs, NOT_DECODED);
        let filter = &mut self.filter;
        (filter.width, filter.height) = (width, height);
        filter.log2_ctb = sps.ctb_log2_size_y();
        filter.chroma = output_chroma;
        filter.log2_sao_scale = [pps.log2_sao_offset_scale_luma, pps.log2_sao_offset_scale_chroma].map(u32::from);
        filter.vertical_stride = width.div_ceil(8);
        clear(&mut filter.vertical, filter.vertical_stride * height.div_ceil(4));
        filter.horizontal_stride = width.div_ceil(4);
        clear(&mut filter.horizontal, filter.horizontal_stride * height.div_ceil(8));
        filter.block_stride = width.div_ceil(8);
        let blocks = filter.block_stride * height.div_ceil(8);
        clear(&mut filter.qp_y, blocks);
        clear(&mut filter.keep, blocks);
        filter.ctbs.clear();
        filter.ctbs.resize(ctbs, CtbFilter::default());
        filter.chroma_qp_offset = [pps.pps_cb_qp_offset, pps.pps_cr_qp_offset];
    }

    /// The same with the whole picture in one band, which nobody takes.
    #[cfg(test)]
    pub fn begin_whole(&mut self, sps: &Sps, pps: &Pps, poc: i32) {
        let rows = sps.pic_height_in_ctbs_y() as usize;
        let (width, height) = (sps.pic_width_in_luma_samples, sps.pic_height_in_luma_samples);
        let chroma = Chroma::of_type(sps.chroma_array_type());
        let format = Format { width: width.into(), height: height.into(), bit_depths: sps.bit_depths(), chroma };
        let layout = Arc::new(BandLayout::new(format, sps.ctb_log2_size_y(), &vec![rows; rows]));
        let (_, writer) = RefPicture::new(poc, Arc::clone(&layout), &Arc::default());
        let frame = FrameWriter::new(Crop { left: 0, top: 0, width: 0, height: 0 }, chroma);
        self.begin(sps, pps, poc, false, Output { layout, writer, frame, index: 0 }, Stop::default());
    }

    /// Gets ready to decode a coding tree block in row `row`: finishes the
    /// rows above it that nothing can change any more, and makes room. An
    /// error if the picture is not wanted any more.
    pub fn enter_row(&mut self, row: usize) -> Result<(), Error> {
        self.stop.check()?;
        while self.window.end() <= row << self.filter.log2_ctb && self.output.is_some() {
            self.finish_band();
        }
        Ok(())
    }

    /// Finishes what is left, once every coding tree block is decoded. Returns
    /// the shown part of the picture.
    pub fn finish(&mut self) -> Result<FrameWriter<S>, Error> {
        while self.output.as_ref().is_some_and(|output| output.index < output.layout.bands.len()) {
            self.finish_band();
        }
        let output = self.output.take();
        output.map(|output| output.frame).ok_or_else(|| Error::Decode("H.265 picture was not begun".into()))
    }

    /// Gives the picture up. The rows that are missing are published blank, so
    /// that nobody waits for them.
    pub fn abandon(&mut self) {
        self.output = None;
    }

    /// Filters the rows in the window, hands them on, and moves the window on
    /// to the next ones.
    fn finish_band(&mut self) {
        let Some(output) = &mut self.output else { return };
        let own = output.layout.bands[output.index].clone();
        let is_last = own.end == self.height;
        if !is_last {
            self.window.keep_unfiltered();
        }
        self.window.restore_filtered();
        if self.filtered {
            for y in own.clone().step_by(1 << self.filter.log2_ctb) {
                self.loop_filter.filter_row(&mut self.window, &self.filter, y >> self.filter.log2_ctb);
            }
        }
        // Nothing comes below the last row to change it any more.
        let end = if is_last { own.end } else { own.end - ABOVE };
        output.frame.copy(&self.window, own.start.saturating_sub(ABOVE)..end);
        output.index += 1;
        let mut band = if is_last {
            self.window.take()
        } else {
            self.window.slide(&output.layout, output.index, output.writer.spare())
        };
        self.motion.on_16x16_grid(own, &mut band.motion);
        output.writer.publish(band);
    }
}

fn clear<T: Copy + Default>(values: &mut Vec<T>, len: usize) {
    values.clear();
    values.resize(len, T::default());
}

/// Sets a block of 8x8 units in a map with one entry for each: `size` luma
/// samples each way at `(x, y)`.
pub fn fill_8x8<T: Copy>(map: &mut [T], stride: usize, x: usize, y: usize, size: usize, value: T) {
    for row in map[(y / 8) * stride + x / 8..].chunks_mut(stride).take(size / 8) {
        row[..size / 8].fill(value);
    }
}

#[cfg(test)]
mod tests {
    use super::super::motion_data::{Motion, PRED_L0};
    use super::*;

    fn moved(by: i16) -> StoredMotion {
        let motion = Motion { pred: PRED_L0, ref_idx: [0, -1], mv: [[by, 0], [0, 0]] };
        StoredMotion { motion, ..StoredMotion::default() }
    }

    #[test]
    fn motion_is_kept_per_block_and_thinned_out_to_16x16() {
        let mut field = MotionField::default();
        field.reset(40, 24);
        field.store(16, 0, 16, 12, moved(1));
        field.store(16, 12, 16, 4, moved(2));
        field.store(32, 16, 8, 8, moved(3));
        assert_eq!(field.block_at(15, 0), 0);
        assert_eq!(field.block_at(16, 0), field.block_at(31, 11));
        assert_ne!(field.block_at(16, 11), field.block_at(16, 12));
        assert_eq!(field.block(field.block_at(20, 15)).motion.mv[0], [2, 0]);
        let vectors = |lines| -> Vec<i16> {
            let mut grid = vec![moved(9)];
            field.on_16x16_grid(lines, &mut grid);
            grid.iter().map(|m| m.motion.mv[0][0]).collect()
        };
        assert_eq!(vectors(0..24), [0, 1, 0, 0, 0, 3]);
        assert_eq!(vectors(0..16), [0, 1, 0]);
        assert_eq!(vectors(16..24), [0, 0, 3]);
        field.reset(40, 24);
        assert_eq!(field.block_at(16, 0), 0);
    }
}
