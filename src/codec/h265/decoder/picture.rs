//! Per-picture decoding state: reconstructed samples, the per-block tables
//! the syntax and loop filters consult, and the derived SPS/PPS values.

use std::time::Duration;

use crate::Error;
use crate::codec::h265::params::{Pps, Sps};
use crate::codec::h265::slice::SliceHeader;
use crate::media::Frame;

use super::tables::{ScalingFactors, TileLayout};

pub const INTRA_PLANAR: u8 = 0;
pub const INTRA_DC: u8 = 1;
pub const INTRA_ANGULAR_26: u8 = 26;

pub const SAO_NOT_APPLIED: u8 = 0;
pub const SAO_BAND: u8 = 1;
pub const SAO_EDGE: u8 = 2;
pub const SAO_APPLIED: u8 = 3;

pub const SAO_EO_HORIZ: u8 = 0;
pub const SAO_EO_VERT: u8 = 1;
pub const SAO_EO_135D: u8 = 2;
pub const SAO_EO_45D: u8 = 3;

pub const SCAN_DIAG: u8 = 0;
pub const SCAN_HORIZ: u8 = 1;
pub const SCAN_VERT: u8 = 2;

/// Boundary reasons a neighbouring CTB may not be used or may not be
/// filtered across (spec 6.4.1 and the loop filter boundary rules).
pub const BOUNDARY_LEFT_SLICE: u8 = 1 << 0;
pub const BOUNDARY_LEFT_TILE: u8 = 1 << 1;
pub const BOUNDARY_UPPER_SLICE: u8 = 1 << 2;
pub const BOUNDARY_UPPER_TILE: u8 = 1 << 3;

/// Maximum luma samples and side length this decoder will allocate (level
/// 6.2, decision 9).
pub const MAX_LUMA_SAMPLES: u64 = 35_651_584;
pub const MAX_SIDE: u32 = 16_888;

#[derive(Clone, Copy, Default, Debug)]
pub struct SaoParams {
    pub type_idx: [u8; 3],
    pub offset_val: [[i16; 5]; 3],
    pub band_position: [u8; 3],
    pub eo_class: [u8; 3],
}

#[derive(Clone, Copy, Default, Debug)]
pub struct NeighbourAvailable {
    pub cand_up: bool,
    pub cand_left: bool,
    pub cand_up_left: bool,
    pub cand_up_right: bool,
    pub cand_bottom_left: bool,
}

/// State of the coding unit currently being parsed.
#[derive(Clone, Debug, Default)]
pub struct CuState {
    pub x: usize,
    pub y: usize,
    pub log2_cb_size: u32,
    pub intra_split_flag: bool,
    pub cu_transquant_bypass_flag: bool,
    pub max_trafo_depth: u8,
}

impl CuState {
    /// All decoded blocks in a picture this decoder accepts are intra.
    pub fn pred_mode_intra(&self) -> bool {
        true
    }
}

/// Transform-unit values shared across a transform tree.
#[derive(Clone, Debug)]
pub struct TuState {
    pub intra_pred_mode: u8,
    pub intra_pred_mode_c: u8,
    pub chroma_mode_c: u8,
    pub cu_qp_delta: i32,
    pub is_cu_qp_delta_coded: bool,
    pub cu_qp_offset_cb: i32,
    pub cu_qp_offset_cr: i32,
    pub is_cu_chroma_qp_offset_coded: bool,
}

impl Default for TuState {
    fn default() -> Self {
        TuState {
            intra_pred_mode: INTRA_DC,
            intra_pred_mode_c: INTRA_DC,
            chroma_mode_c: 4,
            cu_qp_delta: 0,
            is_cu_qp_delta_coded: false,
            cu_qp_offset_cb: 0,
            cu_qp_offset_cr: 0,
            is_cu_chroma_qp_offset_coded: false,
        }
    }
}

/// Intra prediction modes parsed for the current coding unit.
#[derive(Clone, Debug)]
pub struct PuState {
    pub mpm_idx: u8,
    pub rem_intra_luma_pred_mode: u8,
    pub intra_pred_mode: [u8; 4],
    pub intra_pred_mode_c: [u8; 4],
    pub chroma_mode_c: [u8; 4],
}

impl Default for PuState {
    fn default() -> Self {
        PuState {
            mpm_idx: 0,
            rem_intra_luma_pred_mode: 0,
            intra_pred_mode: [INTRA_DC; 4],
            intra_pred_mode_c: [INTRA_DC; 4],
            chroma_mode_c: [4; 4],
        }
    }
}

pub struct PictureState {
    pub sps: Sps,
    pub pps: Pps,
    pub tiles: TileLayout,
    pub scaling: ScalingFactors,
    pub sh: SliceHeader,
    pub slice_qp: i32,

    pub width: usize,
    pub height: usize,
    pub planes: [Vec<u8>; 3],
    pub strides: [usize; 3],

    pub log2_min_cb: u32,
    pub log2_ctb: u32,
    pub ctb_size: usize,
    pub log2_min_tb: u32,
    pub log2_max_tb: u32,
    pub log2_min_pu: u32,
    pub ctb_width: usize,
    pub ctb_height: usize,
    pub ctb_count: usize,
    pub min_cb_width: usize,
    pub min_cb_height: usize,
    pub min_tb_width: usize,
    pub min_tb_height: usize,
    pub min_pu_width: usize,
    pub min_pu_height: usize,
    pub tb_mask: usize,

    pub qp_y_tab: Vec<i8>,
    pub tab_ct_depth: Vec<u8>,
    pub tab_ipm: Vec<u8>,
    pub cbf_luma: Vec<u8>,
    pub is_pcm: Vec<u8>,
    pub horizontal_bs: Vec<u8>,
    pub vertical_bs: Vec<u8>,
    pub bs_width: usize,
    pub bs_height: usize,
    pub tab_slice_address: Vec<i32>,
    pub filter_slice_edges: Vec<u8>,
    pub deblock_tc: Vec<i8>,
    pub deblock_beta: Vec<i8>,
    pub sao: Vec<SaoParams>,

    pub cu: CuState,
    pub tu: TuState,
    pub pu: PuState,
    pub na: NeighbourAvailable,
    pub qp_y: i32,
    pub q_py_pred: i32,
    pub first_qp_group: bool,
    pub ct_depth: u8,
    pub end_of_tiles_x: usize,
    pub end_of_tiles_y: usize,
    pub boundary_flags: u8,
    pub ctb_left_flag: bool,
    pub ctb_up_flag: bool,
    pub ctb_up_right_flag: bool,
    pub ctb_up_left_flag: bool,
    pub ctb_x: usize,
    pub ctb_y: usize,
    pub ctb_rs: usize,
    pub ctb_ts: usize,
}

impl PictureState {
    pub fn new(sps: Sps, pps: Pps) -> Result<Self, Error> {
        let width_u32 = u32::from(sps.pic_width_in_luma_samples);
        let height_u32 = u32::from(sps.pic_height_in_luma_samples);
        if width_u32 > MAX_SIDE
            || height_u32 > MAX_SIDE
            || u64::from(width_u32) * u64::from(height_u32) > MAX_LUMA_SAMPLES
        {
            return Err(Error::Decode(format!(
                "H.265 picture {}x{} is larger than this decoder allows",
                width_u32, height_u32
            )));
        }
        let tiles = TileLayout::new(&sps, &pps)?;
        let scaling = ScalingFactors::build(&sps, &pps);

        let log2_min_cb = sps.min_cb_log2_size_y();
        let log2_ctb = sps.ctb_log2_size_y();
        let log2_min_tb =
            u32::from(sps.log2_min_luma_transform_block_size_minus2) + 2;
        let log2_max_tb =
            log2_min_tb + u32::from(sps.log2_diff_max_min_luma_transform_block_size);
        let log2_min_pu = log2_min_cb.saturating_sub(1);
        let ctb_size = 1usize << log2_ctb;
        let width = width_u32 as usize;
        let height = height_u32 as usize;
        let ctb_width = tiles.ctb_width;
        let ctb_height = tiles.ctb_height;
        let ctb_count = tiles.ctb_count;
        let min_cb_width = width >> log2_min_cb;
        let min_cb_height = height >> log2_min_cb;
        let min_tb_width = width >> log2_min_tb;
        let min_tb_height = height >> log2_min_tb;
        let min_pu_width = width >> log2_min_pu;
        let min_pu_height = height >> log2_min_pu;
        let tb_mask = (1usize << (log2_ctb - log2_min_tb)) - 1;

        let chroma_w = width / 2;
        let chroma_h = height / 2;
        let y_size = width
            .checked_mul(height)
            .ok_or_else(|| Error::Decode("H.265 picture luma is too large".into()))?;
        let c_size = chroma_w
            .checked_mul(chroma_h)
            .ok_or_else(|| Error::Decode("H.265 picture chroma is too large".into()))?;

        let bs_width = (width >> 2) + 1;
        let bs_height = (height >> 2) + 1;
        let end_of_tiles_x = if pps.tiles_enabled_flag != 0 {
            tiles.column_width[0] << log2_ctb
        } else {
            width
        };

        let sh = SliceHeader::default();

        Ok(PictureState {
            planes: [vec![0u8; y_size], vec![0u8; c_size], vec![0u8; c_size]],
            strides: [width, chroma_w, chroma_w],
            sps,
            pps,
            tiles,
            scaling,
            sh,
            slice_qp: 0,
            width,
            height,
            log2_min_cb,
            log2_ctb,
            ctb_size,
            log2_min_tb,
            log2_max_tb,
            log2_min_pu,
            ctb_width,
            ctb_height,
            ctb_count,
            min_cb_width,
            min_cb_height,
            min_tb_width,
            min_tb_height,
            min_pu_width,
            min_pu_height,
            tb_mask,
            qp_y_tab: vec![0i8; min_cb_width * min_cb_height],
            tab_ct_depth: vec![0u8; min_cb_width * min_cb_height],
            tab_ipm: vec![0u8; min_pu_width * min_pu_height],
            cbf_luma: vec![0u8; min_tb_width * min_tb_height],
            is_pcm: vec![0u8; min_pu_width * min_pu_height],
            horizontal_bs: vec![0u8; bs_width * bs_height],
            vertical_bs: vec![0u8; bs_width * bs_height],
            bs_width,
            bs_height,
            tab_slice_address: vec![-1i32; ctb_count],
            filter_slice_edges: vec![0u8; ctb_count],
            deblock_tc: vec![0i8; ctb_count],
            deblock_beta: vec![0i8; ctb_count],
            sao: vec![SaoParams::default(); ctb_count],
            cu: CuState::default(),
            tu: TuState::default(),
            pu: PuState::default(),
            na: NeighbourAvailable::default(),
            qp_y: 0,
            q_py_pred: 0,
            first_qp_group: true,
            ct_depth: 0,
            end_of_tiles_x,
            end_of_tiles_y: 0,
            boundary_flags: 0,
            ctb_left_flag: false,
            ctb_up_flag: false,
            ctb_up_right_flag: false,
            ctb_up_left_flag: false,
            ctb_x: 0,
            ctb_y: 0,
            ctb_rs: 0,
            ctb_ts: 0,
        })
    }

    pub fn sub_width_c(&self) -> usize {
        self.sps.sub_width_c() as usize
    }

    pub fn sub_height_c(&self) -> usize {
        self.sps.sub_height_c() as usize
    }

    pub fn hshift(&self, c_idx: usize) -> u32 {
        if c_idx == 0 {
            0
        } else {
            1
        }
    }

    pub fn vshift(&self, c_idx: usize) -> u32 {
        if c_idx == 0 {
            0
        } else {
            1
        }
    }

    pub fn qp_bd_offset(&self) -> i32 {
        6 * i32::from(self.sps.bit_depth_luma_minus8)
    }

    pub fn pcm_log2_min(&self) -> u32 {
        u32::from(self.sps.log2_min_pcm_luma_coding_block_size_minus3) + 3
    }

    pub fn pcm_log2_max(&self) -> u32 {
        self.pcm_log2_min()
            + u32::from(self.sps.log2_diff_max_min_pcm_luma_coding_block_size)
    }

    pub fn transform_skip_max_log2(&self) -> u32 {
        if self.pps.pps_extension_present_flag != 0
            && self.pps.pps_range_extension_flag != 0
            && self.pps.transform_skip_enabled_flag != 0
        {
            u32::from(self.pps.log2_max_transform_skip_block_size_minus2) + 2
        } else {
            2
        }
    }

    /// Parse variables for this slice segment. `slice_qp` is `SliceQpY`.
    pub fn begin_slice_segment(&mut self, sh: SliceHeader, slice_qp: i32) {
        self.first_qp_group = sh.dependent_slice_segment_flag == 0;
        self.sh = sh;
        self.slice_qp = slice_qp;
        if self.pps.cu_qp_delta_enabled_flag == 0 {
            self.qp_y = slice_qp;
        }
        self.tu.cu_qp_offset_cb = 0;
        self.tu.cu_qp_offset_cr = 0;
        self.tu.is_cu_qp_delta_coded = false;
        self.tu.cu_qp_delta = 0;
        self.tu.is_cu_chroma_qp_offset_coded = false;
    }

    /// Set up the neighbouring-CTB flags and tile ends for the CTB at
    /// `(x_ctb, y_ctb)` in luma samples (spec 6.4.1, ffmpeg's
    /// `hls_decode_neighbour`).
    pub fn decode_neighbour(&mut self, x_ctb: usize, y_ctb: usize) {
        let ctb_size = self.ctb_size;
        let ctb_width = self.ctb_width;
        let ctb_addr_rs = self.ctb_rs;
        let ctb_addr_ts = self.ctb_ts;
        let ctb_addr_in_slice = ctb_addr_rs as isize - self.sh.slice_addr as isize;
        let slice_addr = self.sh.slice_addr;

        self.tab_slice_address[ctb_addr_rs] = slice_addr as i32;

        if self.pps.entropy_coding_sync_enabled_flag != 0 {
            if x_ctb == 0 {
                self.first_qp_group = true;
            }
            self.end_of_tiles_x = self.width;
        } else if self.pps.tiles_enabled_flag != 0 {
            if ctb_addr_ts > 0
                && self.tiles.tile_id[ctb_addr_ts]
                    != self.tiles.tile_id[ctb_addr_ts - 1]
            {
                let x_ctb_ctb = x_ctb >> self.log2_ctb;
                let idx_x = self.tiles.col_idx_x[x_ctb_ctb];
                self.end_of_tiles_x = x_ctb
                    + (self.tiles.column_width[idx_x] << self.log2_ctb);
                self.first_qp_group = true;
            }
        } else {
            self.end_of_tiles_x = self.width;
        }

        self.end_of_tiles_y = (y_ctb + ctb_size).min(self.height);

        let mut flags = 0u8;
        if self.pps.tiles_enabled_flag != 0 {
            if x_ctb > 0 {
                let left_rs = ctb_addr_rs - 1;
                let left_ts = self.tiles.rs_to_ts(left_rs).unwrap_or(0);
                if self.tiles.tile_id[ctb_addr_ts] != self.tiles.tile_id[left_ts] {
                    flags |= BOUNDARY_LEFT_TILE;
                }
                if self.tab_slice_address[ctb_addr_rs] != self.tab_slice_address[left_rs] {
                    flags |= BOUNDARY_LEFT_SLICE;
                }
            }
            if y_ctb > 0 {
                let up_rs = ctb_addr_rs - ctb_width;
                let up_ts = self.tiles.rs_to_ts(up_rs).unwrap_or(0);
                if self.tiles.tile_id[ctb_addr_ts] != self.tiles.tile_id[up_ts] {
                    flags |= BOUNDARY_UPPER_TILE;
                }
                if self.tab_slice_address[ctb_addr_rs] != self.tab_slice_address[up_rs] {
                    flags |= BOUNDARY_UPPER_SLICE;
                }
            }
        } else {
            if ctb_addr_in_slice <= 0 {
                flags |= BOUNDARY_LEFT_SLICE;
            }
            if ctb_addr_in_slice < ctb_width as isize {
                flags |= BOUNDARY_UPPER_SLICE;
            }
        }
        self.boundary_flags = flags;

        let ctb_width_i = ctb_width as isize;
        let tile_id = |ts: usize| self.tiles.tile_id.get(ts).copied().unwrap_or(0);

        self.ctb_left_flag = x_ctb > 0
            && ctb_addr_in_slice > 0
            && flags & BOUNDARY_LEFT_TILE == 0;
        self.ctb_up_flag = y_ctb > 0
            && ctb_addr_in_slice >= ctb_width_i
            && flags & BOUNDARY_UPPER_TILE == 0;
        let up_right_rs = (ctb_addr_rs as isize + 1 - ctb_width_i) as usize;
        self.ctb_up_right_flag = y_ctb > 0
            && ctb_addr_in_slice + 1 >= ctb_width_i
            && tile_id(ctb_addr_ts)
                == tile_id(
                    self.tiles
                        .rs_to_ts(up_right_rs)
                        .unwrap_or(0),
                );
        let up_left_rs = (ctb_addr_rs as isize - 1 - ctb_width_i) as usize;
        self.ctb_up_left_flag = x_ctb > 0
            && y_ctb > 0
            && ctb_addr_in_slice > ctb_width_i
            && tile_id(ctb_addr_ts)
                == tile_id(
                    self.tiles
                        .rs_to_ts(up_left_rs)
                        .unwrap_or(0),
                );
    }

    /// Set the reference-sample availability flags for a block at `(x0, y0)`
    /// with luma size `(nPbW, nPbH)`.
    pub fn set_neighbour_available(
        &mut self,
        x0: usize,
        y0: usize,
        n_pb_w: usize,
        n_pb_h: usize,
    ) {
        let ctb_size = self.ctb_size;
        let x0b = x0 & (ctb_size - 1);
        let y0b = y0 & (ctb_size - 1);
        let cand_up = self.ctb_up_flag || y0b != 0;
        let cand_left = self.ctb_left_flag || x0b != 0;
        let cand_up_left = if x0b != 0 || y0b != 0 {
            cand_left && cand_up
        } else {
            self.ctb_up_left_flag
        };
        let cand_up_right_sap = if x0b + n_pb_w == ctb_size {
            self.ctb_up_right_flag && y0b == 0
        } else {
            cand_up
        };
        let cand_up_right = cand_up_right_sap && (x0 + n_pb_w) < self.end_of_tiles_x;
        let cand_bottom_left = if y0 + n_pb_h >= self.end_of_tiles_y {
            false
        } else {
            cand_left
        };
        self.na = NeighbourAvailable {
            cand_up,
            cand_left,
            cand_up_left,
            cand_up_right,
            cand_bottom_left,
        };
    }

    /// Mark a CU's samples as bypassing both loop filters.
    pub fn mark_filter_bypass(&mut self, x0: usize, y0: usize, log2_cb_size: u32) {
        if log2_cb_size < self.log2_min_pu {
            return;
        }
        let x_pu = x0 >> self.log2_min_pu;
        let y_pu = y0 >> self.log2_min_pu;
        let size = 1usize << (log2_cb_size - self.log2_min_pu);
        for y in y_pu..(y_pu + size).min(self.min_pu_height) {
            for x in x_pu..(x_pu + size).min(self.min_pu_width) {
                self.is_pcm[y * self.min_pu_width + x] = 1;
            }
        }
    }

    /// Whether the samples of the min-PU cell at luma (x, y) bypass the loop
    /// filters. Out-of-picture positions report a bypass so callers never
    /// touch them.
    pub fn filter_bypass_at(&self, x: isize, y: isize) -> bool {
        if x < 0 || y < 0 {
            return true;
        }
        let x_pu = (x as usize) >> self.log2_min_pu;
        let y_pu = (y as usize) >> self.log2_min_pu;
        if x_pu >= self.min_pu_width || y_pu >= self.min_pu_height {
            return true;
        }
        self.is_pcm[y_pu * self.min_pu_width + x_pu] != 0
    }

    /// `ff_hevc_set_ct_depth`: record the quadtree depth per min-CB cell.
    pub fn set_ct_depth(&mut self, x0: usize, y0: usize, log2_cb_size: u32, depth: u8) {
        let x_cb = x0 >> self.log2_min_cb;
        let y_cb = y0 >> self.log2_min_cb;
        let length = 1usize << (log2_cb_size - self.log2_min_cb);
        for y in 0..length {
            if y_cb + y >= self.min_cb_height {
                break;
            }
            for x in 0..length {
                if x_cb + x >= self.min_cb_width {
                    break;
                }
                self.tab_ct_depth[(y_cb + y) * self.min_cb_width + x_cb + x] = depth;
            }
        }
    }

    pub fn set_cbf_luma(&mut self, x0: usize, y0: usize, log2_trafo_size: u32) {
        let min_tu_size = 1usize << self.log2_min_tb;
        let size = 1usize << log2_trafo_size;
        let mut i = 0;
        while i < size {
            let mut j = 0;
            while j < size {
                let x_tu = (x0 + j) >> self.log2_min_tb;
                let y_tu = (y0 + i) >> self.log2_min_tb;
                if y_tu < self.min_tb_height && x_tu < self.min_tb_width {
                    self.cbf_luma[y_tu * self.min_tb_width + x_tu] = 1;
                }
                j += min_tu_size;
            }
            i += min_tu_size;
        }
    }

    pub fn bs_index(&self, x: usize, y: usize) -> usize {
        (x >> 2) + (y >> 2) * self.bs_width
    }

    /// `ff_hevc_deblocking_boundary_strengths` for an I picture, where every
    /// boundary strength is 2.
    pub fn deblocking_boundary_strengths(
        &mut self,
        x0: usize,
        y0: usize,
        log2_trafo_size: u32,
    ) {
        let ctb_size = self.ctb_size;
        let size = 1usize << log2_trafo_size;
        let loop_across_slices = self.sh.slice_loop_filter_across_slices_enabled_flag != 0;
        let across_tiles = self.pps.loop_filter_across_tiles_enabled_flag != 0;

        let mut boundary_upper = y0 > 0 && y0.is_multiple_of(8);
        if boundary_upper
            && ((!loop_across_slices
                && self.boundary_flags & BOUNDARY_UPPER_SLICE != 0
                && y0.is_multiple_of(ctb_size))
                || (!across_tiles
                    && self.boundary_flags & BOUNDARY_UPPER_TILE != 0
                    && y0.is_multiple_of(ctb_size)))
        {
            boundary_upper = false;
        }
        if boundary_upper {
            let mut i = 0;
            while i < size {
                if x0 + i < self.width {
                    let idx = self.bs_index(x0 + i, y0);
                    self.horizontal_bs[idx] = 2;
                }
                i += 4;
            }
        }

        let mut boundary_left = x0 > 0 && x0.is_multiple_of(8);
        if boundary_left
            && ((!loop_across_slices
                && self.boundary_flags & BOUNDARY_LEFT_SLICE != 0
                && x0.is_multiple_of(ctb_size))
                || (!across_tiles
                    && self.boundary_flags & BOUNDARY_LEFT_TILE != 0
                    && x0.is_multiple_of(ctb_size)))
        {
            boundary_left = false;
        }
        if boundary_left {
            let mut i = 0;
            while i < size {
                if y0 + i < self.height {
                    let idx = self.bs_index(x0, y0 + i);
                    self.vertical_bs[idx] = 2;
                }
                i += 4;
            }
        }
    }

    /// Build the cropped output frame (decision 3, step 4 output rules).
    pub fn cropped_frame(&self) -> Frame {
        let sub_w = self.sub_width_c();
        let sub_h = self.sub_height_c();
        let left = usize::from(self.sps.conf_win_left_offset);
        let right = usize::from(self.sps.conf_win_right_offset);
        let top = usize::from(self.sps.conf_win_top_offset);
        let bottom = usize::from(self.sps.conf_win_bottom_offset);
        let crop_left = (left * sub_w).min(self.width);
        let crop_right = (right * sub_w).min(self.width);
        let crop_top = (top * sub_h).min(self.height);
        let crop_bottom = (bottom * sub_h).min(self.height);
        let crop_w = self.width.saturating_sub(crop_left + crop_right);
        let crop_h = self.height.saturating_sub(crop_top + crop_bottom);

        let mut out_planes: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut out_strides = [0usize; 3];
        // Luma.
        let mut y = vec![0u8; crop_w * crop_h];
        for row in 0..crop_h {
            let src_start = (crop_top + row) * self.strides[0] + crop_left;
            if src_start + crop_w <= self.planes[0].len() {
                y[row * crop_w..(row + 1) * crop_w]
                    .copy_from_slice(&self.planes[0][src_start..src_start + crop_w]);
            }
        }
        out_planes[0] = y;
        out_strides[0] = crop_w;
        // Chroma.
        let chroma_left = crop_left / sub_w.max(1);
        let chroma_top = crop_top / sub_h.max(1);
        let chroma_w = crop_w / sub_w.max(1);
        let chroma_h = crop_h / sub_h.max(1);
        for c in 1..3 {
            let mut plane = vec![0u8; chroma_w * chroma_h];
            for row in 0..chroma_h {
                let src_start = (chroma_top + row) * self.strides[c] + chroma_left;
                if src_start + chroma_w <= self.planes[c].len() {
                    plane[row * chroma_w..(row + 1) * chroma_w]
                        .copy_from_slice(&self.planes[c][src_start..src_start + chroma_w]);
                }
            }
            out_planes[c] = plane;
            out_strides[c] = chroma_w;
        }

        Frame {
            pts: Duration::ZERO,
            width: crop_w as u32,
            height: crop_h as u32,
            planes: out_planes,
            strides: out_strides,
            concealed_macroblocks: 0,
        }
    }
}
