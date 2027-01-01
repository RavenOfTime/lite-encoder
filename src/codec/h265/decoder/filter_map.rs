//! What the loop filters need to know about a decoded picture.
//!
//! The slice data decoder fills a [`FilterMap`] while it decodes, and the
//! filters (8.7) read it once every sample of the picture is reconstructed.
//! It holds results only: which edges to filter and how strongly, and which
//! blocks and neighbours are off limits. The rules that need slices, tiles,
//! coding units and motion are applied when it is filled.

use super::reference::Chroma;

/// Everything the loop filters read besides the samples.
#[derive(Clone, Default)]
pub struct FilterMap {
    /// The picture's size in luma samples, before cropping.
    pub width: usize,
    pub height: usize,
    pub log2_ctb: u32,
    /// `bS` of the vertical edges. The edge at luma column `8 * i`, over the
    /// rows `4 * j` to `4 * j + 3`, is at `j * vertical_stride + i`. 0 where
    /// there is no edge, or none to filter.
    pub vertical: Vec<u8>,
    pub vertical_stride: usize,
    /// `bS` of the horizontal edges. The edge at luma row `8 * j`, over the
    /// columns `4 * i` to `4 * i + 3`, is at `j * horizontal_stride + i`.
    pub horizontal: Vec<u8>,
    pub horizontal_stride: usize,
    /// `QpY` of the coding unit over each 8x8 luma block, in rows of
    /// `block_stride`. No coding unit is smaller.
    pub qp_y: Vec<i8>,
    /// Whether each 8x8 luma block must come out of both filters as it went
    /// in: `cu_transquant_bypass_flag`, or `pcm_flag` with
    /// `pcm_loop_filter_disabled_flag`.
    pub keep: Vec<bool>,
    pub block_stride: usize,
    /// One entry per coding tree block, in raster order.
    pub ctbs: Vec<CtbFilter>,
    /// `pps_cb_qp_offset` and `pps_cr_qp_offset`.
    pub chroma_qp_offset: [i8; 2],
    pub chroma: Chroma,
    /// `log2_sao_offset_scale_luma` and `log2_sao_offset_scale_chroma`, which
    /// are 0 for up to 10 bits.
    pub log2_sao_scale: [u32; 2],
}

/// The filter settings of one coding tree block.
#[derive(Clone, Copy, Default)]
pub struct CtbFilter {
    /// `slice_beta_offset_div2 * 2` and `slice_tc_offset_div2 * 2` of the
    /// slice it is in.
    pub beta_offset: i8,
    pub tc_offset: i8,
    /// Sample adaptive offset of Y, Cb and Cr.
    pub sao: [Sao; 3],
    /// Which neighbouring coding tree blocks edge offset may read samples
    /// from, one bit each: see [`NEIGHBOURS`]. Clear where the neighbour is
    /// outside the picture, or in another slice or tile that must not be
    /// read across.
    pub readable: u8,
}

/// The neighbour, as `(x, y)` steps in coding tree blocks, that each bit of
/// [`CtbFilter::readable`] stands for, lowest bit first.
pub const NEIGHBOURS: [(i8, i8); 8] =
    [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)];

/// Sample adaptive offset of one coding tree block and colour component,
/// with `SaoOffsetVal` already signed, but not scaled (7.4.9.3): see
/// [`FilterMap::log2_sao_scale`].
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum Sao {
    #[default]
    Off,
    /// `sao_band_position`, and the offsets of the four bands from it on.
    Band { first: u8, offsets: [i8; 4] },
    /// `SaoEoClass`, and `SaoOffsetVal[1..=4]`.
    Edge { class: u8, offsets: [i8; 4] },
}
