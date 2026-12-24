//! The picture being decoded: its samples, the motion of its prediction
//! blocks, and what the loop filters will want to know about it.
//!
//! The clauses that read or fill these are named at each part; the
//! structure itself is this decoder's own. One [`Picture`] serves for all
//! pictures of a stream, so that its memory is allocated once.

use super::dpb::RefPicture;
use super::filter_map::{CtbFilter, FilterMap};
use super::motion_data::StoredMotion;
use crate::codec::h265::params::{Pps, Sps};

/// `BitDepthY` and `BitDepthC`. Pictures of other depths are refused.
pub const BIT_DEPTH: u32 = 8;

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

    /// The motion that temporal prediction in later pictures reads: that of
    /// the top left sample of each 16x16 block (8.5.3.2.8, where `xColBr`
    /// and the others are rounded down to a multiple of 16).
    pub fn on_16x16_grid(&self, out: &mut Vec<StoredMotion>) {
        out.clear();
        for row in self.index.chunks(self.stride).step_by(4) {
            out.extend(row.iter().step_by(4).map(|&number| self.blocks[number as usize]));
        }
    }
}

/// The picture being decoded.
#[derive(Default)]
pub struct Picture {
    /// `PicOrderCntVal`.
    pub poc: i32,
    /// `pic_width_in_luma_samples` and `pic_height_in_luma_samples`.
    pub width: usize,
    pub height: usize,
    /// Y, Cb and Cr samples, before cropping.
    pub planes: [Vec<u8>; 3],
    pub strides: [usize; 3],
    pub motion: MotionField,
    /// Memory for the motion that later pictures read.
    col_motion: Vec<StoredMotion>,
    pub filter: FilterMap,
    /// `SliceAddrRs` of each coding tree block in raster order, or
    /// [`NOT_DECODED`].
    pub slice_addr: Vec<u32>,
}

impl Picture {
    /// Makes room for a new picture. The samples keep whatever was in the
    /// memory before: a picture is only output when every coding tree
    /// block of it has been decoded.
    pub fn begin(&mut self, sps: &Sps, pps: &Pps, poc: i32, memory: Option<RefPicture>) {
        let width = usize::from(sps.pic_width_in_luma_samples);
        let height = usize::from(sps.pic_height_in_luma_samples);
        self.poc = poc;
        (self.width, self.height) = (width, height);
        if let Some(old) = memory {
            self.planes = old.planes;
            self.col_motion = old.col_motion;
        }
        self.strides = [width, width / 2, width / 2];
        for (plane, size) in
            self.planes.iter_mut().zip([width * height, width * height / 4, width * height / 4])
        {
            plane.resize(size, 0);
        }
        self.motion.reset(width, height);

        let ctbs = sps.pic_width_in_ctbs_y() as usize * sps.pic_height_in_ctbs_y() as usize;
        self.slice_addr.clear();
        self.slice_addr.resize(ctbs, NOT_DECODED);
        let filter = &mut self.filter;
        (filter.width, filter.height) = (width, height);
        filter.log2_ctb = sps.ctb_log2_size_y();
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

    /// Turns the finished picture into a reference picture for later ones,
    /// and leaves this one without samples.
    pub fn finish(&mut self) -> RefPicture {
        self.motion.on_16x16_grid(&mut self.col_motion);
        RefPicture {
            poc: self.poc,
            width: self.width,
            height: self.height,
            planes: std::mem::take(&mut self.planes),
            strides: self.strides,
            col_motion: std::mem::take(&mut self.col_motion),
            col_stride: self.width.div_ceil(16),
        }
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
        let mut grid = Vec::new();
        field.on_16x16_grid(&mut grid);
        let vectors: Vec<i16> = grid.iter().map(|m| m.motion.mv[0][0]).collect();
        assert_eq!(vectors, [0, 1, 0, 0, 0, 3]);
        field.reset(40, 24);
        assert_eq!(field.block_at(16, 0), 0);
    }
}
