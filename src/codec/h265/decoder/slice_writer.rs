//! Writes slice data for the tests of the parser, and notes what the
//! parser has to find in it.
//!
//! Written from ITU-T H.265 (09/2023), clauses 9.3.5 (the arithmetic
//! encoder), 9.3.3 (binarizations), 7.3.8 (the syntax), 9.3.4.2 (context
//! increments), 9.3.1 (storing and restoring contexts), 8.6.1, 8.4.2 and 8.4.3.
//! Everything follows the text of the clauses one coefficient and one
//! sample at a time, unlike the decoder, so that the two have little in
//! common but the standard.

use super::contexts::{init_type, Contexts, Extended};
use super::intra_mode::{in_half_columns, luma_mode, CodedMode, INTRA_DC};
use super::noise::Noise;
use super::scan::{DIAGONAL, HORIZONTAL, SCAN_1X1, SCAN_2X2, SCAN_4X4, SCAN_8X8, VERTICAL};
use super::slice_data::Settings;
use super::filter_map::Sao;
use crate::codec::h264::cabac::Context;
use crate::codec::h264::cabac_tables::{RANGE_TAB_LPS, TRANS_IDX_LPS, TRANS_IDX_MPS};
use crate::codec::h265::slice::{SliceHeader, SLICE_I};

/// The arithmetic encoder of 9.3.5, and the bits it has written.
pub struct CabacWriter {
    ivl_low: u32,
    ivl_curr_range: u32,
    first_bit_flag: bool,
    bits_outstanding: u32,
    bits: Vec<bool>,
}

impl CabacWriter {
    pub fn new() -> CabacWriter {
        CabacWriter {
            ivl_low: 0,
            ivl_curr_range: 510,
            first_bit_flag: true,
            bits_outstanding: 0,
            bits: Vec::new(),
        }
    }

    /// 9.3.5.2, with what is written so far kept.
    pub fn restart(&mut self) {
        assert_eq!(self.bits.len() % 8, 0);
        let bits = std::mem::take(&mut self.bits);
        *self = CabacWriter { bits, ..CabacWriter::new() };
    }

    /// Figure 9-12.
    fn put_bit(&mut self, bit: bool) {
        if self.first_bit_flag {
            self.first_bit_flag = false;
        } else {
            self.bits.push(bit);
        }
        while self.bits_outstanding > 0 {
            self.bits.push(!bit);
            self.bits_outstanding -= 1;
        }
    }

    /// Figure 9-11.
    fn renormalize(&mut self) {
        while self.ivl_curr_range < 256 {
            if self.ivl_low < 256 {
                self.put_bit(false);
            } else if self.ivl_low >= 512 {
                self.ivl_low -= 512;
                self.put_bit(true);
            } else {
                self.ivl_low -= 256;
                self.bits_outstanding += 1;
            }
            self.ivl_curr_range <<= 1;
            self.ivl_low <<= 1;
        }
    }

    /// Figure 9-10.
    pub fn decision(&mut self, context: &mut Context, bin: bool) {
        let state = usize::from(context.state);
        let lps_range = u32::from(RANGE_TAB_LPS[state][(self.ivl_curr_range >> 6 & 3) as usize]);
        self.ivl_curr_range -= lps_range;
        if bin != (context.mps != 0) {
            self.ivl_low += self.ivl_curr_range;
            self.ivl_curr_range = lps_range;
            if state == 0 {
                context.mps = 1 - context.mps;
            }
            context.state = TRANS_IDX_LPS[state];
        } else {
            context.state = TRANS_IDX_MPS[state];
        }
        self.renormalize();
    }

    /// Figure 9-13.
    pub fn bypass(&mut self, bin: bool) {
        self.ivl_low <<= 1;
        if bin {
            self.ivl_low += self.ivl_curr_range;
        }
        if self.ivl_low >= 1024 {
            self.put_bit(true);
            self.ivl_low -= 1024;
        } else if self.ivl_low < 512 {
            self.put_bit(false);
        } else {
            self.ivl_low -= 512;
            self.bits_outstanding += 1;
        }
    }

    /// Figures 9-14 and 9-15.
    pub fn terminate(&mut self, bin: bool) {
        self.ivl_curr_range -= 2;
        if bin {
            self.ivl_low += self.ivl_curr_range;
            self.ivl_curr_range = 2;
            self.renormalize();
            self.put_bit(self.ivl_low >> 9 & 1 != 0);
            self.raw(self.ivl_low >> 7 & 3 | 1, 2);
        } else {
            self.renormalize();
        }
    }

    /// Bits outside of the arithmetic code.
    pub fn raw(&mut self, value: u32, count: u32) {
        self.bits.extend((0..count).rev().map(|bit| value >> bit & 1 != 0));
    }

    /// Zero bits up to the next byte.
    pub fn align(&mut self) {
        self.bits.resize(self.bits.len().next_multiple_of(8), false);
    }

    /// 9.3.3.5, all bins bypassed.
    pub fn fixed_length(&mut self, value: u32, count: u32) {
        (0..count).rev().for_each(|bit| self.bypass(value >> bit & 1 != 0));
    }

    /// 9.3.3.3.
    fn exp_golomb(&mut self, mut value: u32, mut k: u32) {
        while value >= 1 << k {
            self.bypass(true);
            value -= 1 << k;
            k += 1;
        }
        self.bypass(false);
        self.fixed_length(value, k);
    }

    /// 9.3.3.4 for a known `log2TransformRange`.
    fn limited_exp_golomb(&mut self, value: u32, rice_param: u32, log2_transform_range: u32) {
        let code_value = value >> rice_param;
        let max_prefix_extension_length = 28 - log2_transform_range;
        let mut length = 0;
        while length < max_prefix_extension_length && code_value > (2 << length) - 2 {
            length += 1;
            self.bypass(true);
        }
        let escape_length = if length == max_prefix_extension_length {
            log2_transform_range
        } else {
            self.bypass(false);
            length + rice_param
        };
        self.fixed_length(value - (((1 << length) - 1) << rice_param), escape_length);
    }

    /// 9.3.3.11 for a known `cRiceParam`, and `log2TransformRange` with
    /// `extended_precision_processing_flag`.
    fn level_remaining(&mut self, value: u32, rice: u32, range: Option<u32>) {
        let c_max = 4 << rice;
        for _ in 0..value.min(c_max) >> rice {
            self.bypass(true);
        }
        if value < c_max {
            self.bypass(false);
            self.fixed_length(value & ((1 << rice) - 1), rice);
        } else if let Some(range) = range {
            self.limited_exp_golomb(value - c_max, rice + 1, range);
        } else {
            self.exp_golomb(value - c_max, rice + 1);
        }
    }

    /// 9.3.4.3.6, which leaves the encoder in the same state as the decoder.
    fn align_bypass(&mut self) {
        self.ivl_curr_range = 256;
    }

    pub fn bytes(mut self) -> Vec<u8> {
        self.align();
        let byte = |bits: &[bool]| bits.iter().fold(0, |byte, &bit| byte << 1 | u8::from(bit));
        self.bits.chunks(8).map(byte).collect()
    }
}

/// How the levels of a block are coded.
#[derive(Clone, Copy, Default, Debug)]
pub struct Coding {
    pub log2_size: usize,
    pub c_idx: usize,
    pub scan_idx: usize,
    /// `sign_data_hiding_enabled_flag`, where nothing speaks against it.
    pub hide_signs: bool,
    /// `transform_skip_context_enabled_flag`, in a block without a transform.
    pub one_context: bool,
    /// `sbType`, with `persistent_rice_adaptation_enabled_flag`.
    pub sb_type: Option<usize>,
    /// `cabac_bypass_alignment_enabled_flag`.
    pub align: bool,
    /// `log2TransformRange`, with `extended_precision_processing_flag`.
    pub range: Option<u32>,
}

/// `residual_coding()` of a block of `1 << log2_size` levels each way, from
/// `last_sig_coeff_x_prefix` on. Not all levels may be 0. With
/// `hide_signs` the levels get the signs that their sums say.
pub fn write_residual(
    w: &mut CabacWriter,
    contexts: &mut Contexts,
    extended: &mut Extended,
    levels: &mut [i32],
    coding: &Coding,
) {
    let Coding { log2_size, c_idx, scan_idx, hide_signs, .. } = *coding;
    let sub_block_scan: &[[u8; 2]] = match log2_size {
        2 => &SCAN_1X1.at,
        3 => &SCAN_2X2[scan_idx].at,
        4 => &SCAN_4X4[scan_idx].at,
        _ => &SCAN_8X8.at,
    };
    let place = |i: usize, n: usize| {
        let ([x_s, y_s], [x_p, y_p]) = (sub_block_scan[i], SCAN_4X4[scan_idx].at[n]);
        (usize::from(x_s) * 4 + usize::from(x_p), usize::from(y_s) * 4 + usize::from(y_p))
    };
    let at = |i: usize, n: usize| {
        let (x, y) = place(i, n);
        (y << log2_size) + x
    };
    let scan_positions = 1usize << (2 * log2_size);
    let last = (0..scan_positions).rfind(|&k| levels[at(k / 16, k % 16)] != 0).unwrap();
    let (last_sub_block, last_scan_pos) = (last / 16, last % 16);

    let (mut x, mut y) = place(last_sub_block, last_scan_pos);
    if scan_idx == VERTICAL {
        std::mem::swap(&mut x, &mut y);
    }
    // Table of (7-74) to (7-77) from the other end: where each prefix
    // starts.
    let start = |prefix: usize| {
        if prefix > 3 { (1 << ((prefix >> 1) - 1)) * (2 + (prefix & 1)) } else { prefix }
    };
    let prefix_of = |value: usize| (0..2 * log2_size).rfind(|&prefix| start(prefix) <= value).unwrap();
    let prefixes = [prefix_of(x), prefix_of(y)];
    for (axis, prefix) in prefixes.into_iter().enumerate() {
        let (ctx_offset, ctx_shift) = if c_idx == 0 {
            (3 * (log2_size - 2) + ((log2_size - 1) >> 2), (log2_size + 1) >> 2)
        } else {
            (15, log2_size - 2)
        };
        let table = if axis == 0 {
            &mut contexts.last_sig_coeff_x_prefix
        } else {
            &mut contexts.last_sig_coeff_y_prefix
        };
        for bin_idx in 0..prefix {
            w.decision(&mut table[(bin_idx >> ctx_shift) + ctx_offset], true);
        }
        if prefix < 2 * log2_size - 1 {
            w.decision(&mut table[(prefix >> ctx_shift) + ctx_offset], false);
        }
    }
    for (prefix, value) in prefixes.into_iter().zip([x, y]) {
        if prefix > 3 {
            w.fixed_length((value - start(prefix)) as u32, (prefix >> 1) as u32 - 1);
        }
    }

    let sub_blocks = 1usize << (log2_size - 2);
    let mut coded_sub_block_flag = [[false; 9]; 9];
    // `greater1Ctx` and the flag of the last invocation of 9.3.4.2.6.
    let mut last_invocation: Option<(usize, bool)> = None;
    for i in (0..=last_sub_block).rev() {
        let [x_s, y_s] = sub_block_scan[i].map(usize::from);
        let right = x_s + 1 < sub_blocks && coded_sub_block_flag[x_s + 1][y_s];
        let below = y_s + 1 < sub_blocks && coded_sub_block_flag[x_s][y_s + 1];
        let mut infer_sb_dc_sig_coeff_flag = false;
        let mut coded = true;
        if i < last_sub_block && i > 0 {
            coded = (0..16).any(|n| levels[at(i, n)] != 0);
            let csbf_ctx = usize::from(right) + usize::from(below);
            let ctx_inc = if c_idx == 0 { csbf_ctx.min(1) } else { 2 + csbf_ctx.min(1) };
            w.decision(&mut contexts.coded_sub_block_flag[ctx_inc], coded);
            infer_sb_dc_sig_coeff_flag = true;
        }
        coded_sub_block_flag[x_s][y_s] = coded;
        let first = if i == last_sub_block { last_scan_pos } else { 16 };
        for n in (0..first).rev() {
            let (x_c, y_c) = place(i, n);
            if coded && (n > 0 || !infer_sb_dc_sig_coeff_flag) {
                let sig_ctx = if log2_size == 2 {
                    [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8][(y_c << 2) + x_c]
                } else if x_c + y_c == 0 {
                    0
                } else {
                    let (x_p, y_p) = (x_c & 3, y_c & 3);
                    let by_place = |p: usize| [2, 1, 0, 0][p];
                    let sig_ctx = match (right, below) {
                        (false, false) => [2, 1, 1, 0, 0, 0, 0][x_p + y_p],
                        (true, false) => by_place(y_p),
                        (false, true) => by_place(x_p),
                        (true, true) => 2,
                    };
                    sig_ctx
                        + match (c_idx, log2_size) {
                            (0, 3) => if scan_idx == DIAGONAL { 9 } else { 15 },
                            (0, _) => 21,
                            (_, 3) => 9,
                            _ => 12,
                        }
                        + if c_idx == 0 && x_s + y_s > 0 { 3 } else { 0 }
                };
                let ctx_inc = if c_idx == 0 { sig_ctx } else { 27 + sig_ctx };
                let sig_coeff_flag = levels[at(i, n)] != 0;
                let context = if coding.one_context {
                    &mut extended.contexts.sig_coeff_flag[c_idx.min(1)]
                } else {
                    &mut contexts.sig_coeff_flag[ctx_inc]
                };
                w.decision(context, sig_coeff_flag);
                if sig_coeff_flag {
                    infer_sb_dc_sig_coeff_flag = false;
                }
            }
        }
        let significant: Vec<usize> = (0..16).rev().filter(|&n| levels[at(i, n)] != 0).collect();
        let (Some(&last_sig), Some(&first_sig)) = (significant.first(), significant.last()) else {
            continue;
        };
        let abs = |levels: &[i32], n: usize| levels[at(i, n)].unsigned_abs();

        let mut ctx_set = if i == 0 || c_idx > 0 { 0 } else { 2 };
        // What 9.3.4.2.6 makes of `greater1Ctx` for the next flag.
        let next = |(greater1_ctx, flag): (usize, bool)| match (greater1_ctx, flag) {
            (0, _) | (_, true) => 0,
            (ctx, false) => ctx + 1,
        };
        if last_invocation.is_some_and(|last| next(last) == 0) {
            ctx_set += 1;
        }
        let mut greater1_ctx = 1;
        let mut last_greater1_scan_pos = None;
        let mut escape_data_present = significant.len() > 8;
        for &n in significant.iter().take(8) {
            let flag = abs(levels, n) > 1;
            let ctx_inc = ctx_set * 4 + greater1_ctx.min(3) + if c_idx > 0 { 16 } else { 0 };
            w.decision(&mut contexts.coeff_abs_level_greater1_flag[ctx_inc], flag);
            last_invocation = Some((greater1_ctx, flag));
            greater1_ctx = next((greater1_ctx, flag));
            if flag && last_greater1_scan_pos.is_none() {
                last_greater1_scan_pos = Some(n);
            } else if flag {
                escape_data_present = true;
            }
        }
        let sign_hidden = hide_signs && last_sig - first_sig > 3;
        if sign_hidden {
            let sum: u32 = significant.iter().map(|&n| abs(levels, n)).sum();
            let level = &mut levels[at(i, first_sig)];
            *level = level.abs() * if sum % 2 == 1 { -1 } else { 1 };
        }
        if let Some(n) = last_greater1_scan_pos {
            let ctx_inc = if c_idx > 0 { ctx_set + 4 } else { ctx_set };
            let flag = abs(levels, n) > 2;
            w.decision(&mut contexts.coeff_abs_level_greater2_flag[ctx_inc], flag);
            escape_data_present |= flag;
        }
        if coding.align && escape_data_present {
            w.align_bypass();
        }
        for &n in &significant {
            if !sign_hidden || n != first_sig {
                w.bypass(levels[at(i, n)] < 0);
            }
        }
        // `cLastAbsLevel` and `cLastRiceParam`.
        let mut last_abs_level = 0;
        let mut rice = coding.sb_type.map_or(0, |sb_type| u32::from(extended.stat_coeff[sb_type]) / 4);
        let mut first_invocation = true;
        for (num_sig_coeff, &n) in significant.iter().enumerate() {
            let most = match (num_sig_coeff, last_greater1_scan_pos) {
                (8.., _) => 1,
                (_, Some(first)) if first == n => 3,
                _ => 2,
            };
            let level = abs(levels, n);
            if level >= most {
                let remaining = level - most;
                rice += u32::from(last_abs_level > 3 * (1 << rice));
                if let Some(sb_type) = coding.sb_type {
                    let stat_coeff = &mut extended.stat_coeff[sb_type];
                    if !first_invocation {
                    } else if remaining >= 3 << (*stat_coeff / 4) {
                        *stat_coeff += 1;
                    } else if 2 * remaining < 1 << (*stat_coeff / 4) && *stat_coeff > 0 {
                        *stat_coeff -= 1;
                    }
                } else {
                    rice = rice.min(4);
                }
                first_invocation = false;
                w.level_remaining(remaining, rice, coding.range);
                last_abs_level = level;
            }
        }
    }
}

/// Levels for a block: a few or many, small or up to `most`, and not all 0.
pub fn some_levels(noise: &mut Noise, log2_size: usize, most: i32) -> Vec<i32> {
    let mut levels = vec![0; 1 << (2 * log2_size)];
    let one_in = [1, 2, 5, 20, 200][noise.between(0, 4) as usize];
    let largest = [1, 2, 4, 40, most][noise.between(0, 4) as usize].min(most);
    for level in &mut levels {
        if noise.between(1, one_in) == 1 {
            *level = noise.between(-largest, largest);
        }
    }
    if levels.iter().all(|&level| level == 0) {
        let at = noise.between(0, levels.len() as i32 - 1) as usize;
        levels[at] = largest;
    }
    levels
}

/// A 4x4 luma block that has been written, as later blocks see it.
#[derive(Clone, Copy)]
struct Cell {
    slice_addr: u32,
    tile_id: u32,
    ct_depth: u8,
    qp_y: i32,
    /// `candIntraPredModeX`.
    mode: u8,
    skipped: bool,
}

/// What the parser has to find.
pub struct Expected {
    /// `QpY` and whether the loop filters keep off, per 8x8 block.
    pub qp_y: Vec<i8>,
    pub keep: Vec<bool>,
    /// Per coding tree block.
    pub sao: Vec<[Sao; 3]>,
    pub slice_addr: Vec<u32>,
    /// Luma locations and sizes of transform blocks and of coding units
    /// without any, and the number of the slice segment they are in.
    pub blocks: Vec<(usize, usize, usize, usize)>,
    /// PCM samples: component, x, y, value.
    pub pcm: Vec<(usize, usize, usize, u16)>,
}

/// A slice segment that has been written.
pub struct Written {
    pub header: SliceHeader,
    /// `CtbAddrInTs` of its first coding tree block, and after its last.
    pub start: usize,
    pub end: usize,
    pub data: Vec<u8>,
    /// Where in the data its substreams start, but for the first.
    pub substreams: Vec<usize>,
}

/// Writes pictures full of anything. Only I slices have [`Expected`] things in
/// them.
pub struct PictureWriter<'a> {
    pub noise: &'a mut Noise,
    pub set: &'a Settings,
    w: CabacWriter,
    contexts: Contexts,
    extended: Extended,
    wpp: Option<(Contexts, Extended)>,
    ds: Option<(Contexts, Extended)>,
    cells: Vec<Option<Cell>>,
    stride: usize,
    header: SliceHeader,
    segment: usize,
    slice_qp_y: i32,
    ctb: (usize, usize),
    tile_id: u32,
    /// `QpY` of the last coding unit written, and of the last one of the
    /// quantization group before: `qPY_PREV`.
    last_qp_y: i32,
    qp_y_pred: i32,
    qp_y: i32,
    is_cu_qp_delta_coded: bool,
    is_cu_chroma_qp_offset_coded: bool,
    /// Has no residual samples of more than 16 bits, even where they are added
    /// up, in blocks without a transform.
    pub moderate: bool,
    pub expected: Expected,
}

impl<'a> PictureWriter<'a> {
    pub fn new(noise: &'a mut Noise, set: &'a Settings) -> PictureWriter<'a> {
        let stride = set.format.width / 4;
        let blocks = set.format.width / 8 * (set.format.height / 8);
        PictureWriter {
            noise,
            w: CabacWriter::new(),
            contexts: Contexts::new(0, 0),
            extended: Extended::new(0, 0),
            wpp: None,
            ds: None,
            cells: vec![None; stride * set.format.height / 4],
            stride,
            header: SliceHeader::default(),
            segment: 0,
            slice_qp_y: 0,
            ctb: (0, 0),
            tile_id: 0,
            last_qp_y: 0,
            qp_y_pred: 0,
            qp_y: 0,
            is_cu_qp_delta_coded: false,
            is_cu_chroma_qp_offset_coded: false,
            moderate: false,
            expected: Expected {
                qp_y: vec![0; blocks],
                keep: vec![false; blocks],
                sao: vec![[Sao::Off; 3]; set.tiles.ctb_count()],
                slice_addr: vec![0; set.tiles.ctb_count()],
                blocks: Vec::new(),
                pcm: Vec::new(),
            },
            set,
        }
    }

    fn one_in(&mut self, count: i32) -> bool {
        self.noise.between(1, count) == 1
    }

    /// The availability process of 6.4.1. Blocks are written in z-scan
    /// order, so what is there comes earlier in it.
    fn available(&self, x: isize, y: isize) -> Option<Cell> {
        if x < 0 || y < 0 || x as usize >= self.set.format.width || y as usize >= self.set.format.height {
            return None;
        }
        self.cells[y as usize / 4 * self.stride + x as usize / 4]
            .filter(|cell| cell.slice_addr == self.header.slice_addr && cell.tile_id == self.tile_id)
    }

    /// Writes the slice segment from `start` on with the coding tree blocks
    /// before `end`.
    pub fn slice_segment(&mut self, header: SliceHeader, start: usize, end: usize) -> Written {
        let set = self.set;
        let tiles = &set.tiles;
        self.w = CabacWriter::new();
        self.slice_qp_y = set.init_qp + i32::from(header.slice_qp_delta);
        self.header = header;
        let mut substreams = Vec::new();
        for ts in start..end {
            let rs = tiles.ts_to_rs[ts] as usize;
            self.tile_id = tiles.tile_id[rs];
            let tile_of = |rs: usize| tiles.tile_id[rs];
            let first_in_tile = ts == 0 || tile_of(tiles.ts_to_rs[ts - 1] as usize) != tile_of(rs);
            let first_in_row = rs.is_multiple_of(tiles.width) || tile_of(rs) != tile_of(rs - 1);
            let (x, y) = ((rs % tiles.width) << set.log2_ctb, (rs / tiles.width) << set.log2_ctb);
            self.ctb = (x, y);
            let wpp_row = set.entropy_coding_sync && first_in_row;
            if ts > start && (first_in_tile || wpp_row) {
                // end_of_subset_one_bit and byte_alignment().
                self.w.terminate(true);
                self.w.align();
                self.w.restart();
                substreams.push(self.w.bits.len() / 8);
            }

            // 9.3.2.1.
            let size = 1isize << set.log2_ctb;
            let init_type = init_type(self.header.slice_type, self.header.cabac_init_flag);
            let fresh = (Contexts::new(init_type, self.slice_qp_y), Extended::new(init_type, self.slice_qp_y));
            let dependent = self.header.dependent_slice_segment_flag != 0;
            if first_in_tile {
                (self.contexts, self.extended) = fresh;
            } else if wpp_row {
                (self.contexts, self.extended) = match self.available(x as isize + size, y as isize - size) {
                    Some(_) => self.wpp.clone().unwrap(),
                    None => fresh,
                };
            } else if ts == start {
                (self.contexts, self.extended) = if dependent { self.ds.clone().unwrap() } else { fresh };
            }
            // The first quantization group in a slice, tile or row (8.6.1).
            if first_in_tile || wpp_row || (ts == start && !dependent) {
                self.last_qp_y = self.slice_qp_y;
            }

            self.expected.slice_addr[rs] = self.header.slice_addr;
            if self.header.slice_sao_luma_flag != 0 || self.header.slice_sao_chroma_flag != 0 {
                self.sao(rs);
            }
            self.coding_quadtree(x, y, set.log2_ctb, 0);
            if rs % tiles.width == 1 || (rs > 1 && tile_of(rs) != tile_of(rs - 2)) {
                self.wpp = Some((self.contexts.clone(), self.extended.clone()));
            }
            self.w.terminate(ts + 1 == end);
        }
        self.ds = Some((self.contexts.clone(), self.extended.clone()));
        self.segment += 1;
        let data = std::mem::replace(&mut self.w, CabacWriter::new()).bytes();
        Written { header: self.header.clone(), start, end, data, substreams }
    }

    /// 7.3.8.3.
    fn sao(&mut self, rs: usize) {
        let width = self.set.tiles.width;
        let slice_addr = self.header.slice_addr as usize;
        let tile_of = |rs: usize| self.set.tiles.tile_id[rs];
        let mut from = [None; 2];
        if !rs.is_multiple_of(width) && rs > slice_addr && tile_of(rs) == tile_of(rs - 1) {
            from[0] = Some(rs - 1);
        }
        if rs >= width && rs - width >= slice_addr && tile_of(rs) == tile_of(rs - width) {
            from[1] = Some(rs - width);
        }
        for from in from.into_iter().flatten() {
            let merge = self.one_in(4);
            self.w.decision(&mut self.contexts.sao_merge_flag[0], merge);
            if merge {
                self.expected.sao[rs] = self.expected.sao[from];
                return;
            }
        }
        let mut sao = [Sao::Off; 3];
        let (mut type_idx, mut eo_class) = (0, 0);
        for (c_idx, sao) in sao.iter_mut().enumerate() {
            let on = if c_idx == 0 {
                self.header.slice_sao_luma_flag
            } else {
                self.header.slice_sao_chroma_flag
            };
            if on == 0 {
                continue;
            }
            if c_idx < 2 {
                type_idx = self.noise.between(0, 2);
                self.w.decision(&mut self.contexts.sao_type_idx[0], type_idx != 0);
                if type_idx != 0 {
                    self.w.bypass(type_idx == 2);
                }
            }
            if type_idx == 0 {
                continue;
            }
            // 9.3.3.2, with a prefix only.
            let c_max = (1 << (self.set.format.bit_depths[c_idx.min(1)].min(10) - 5)) - 1;
            let mut offsets = [0; 4].map(|_: i8| self.noise.between(0, c_max) as i8);
            for abs in offsets {
                (0..abs).for_each(|_| self.w.bypass(true));
                if i32::from(abs) < c_max {
                    self.w.bypass(false);
                }
            }
            *sao = if type_idx == 1 {
                for offset in &mut offsets {
                    if *offset != 0 {
                        let negative = self.noise.between(0, 1) == 1;
                        self.w.bypass(negative);
                        *offset *= if negative { -1 } else { 1 };
                    }
                }
                let first = self.noise.between(0, 31) as u8;
                self.w.fixed_length(u32::from(first), 5);
                Sao::Band { first, offsets }
            } else {
                if c_idx < 2 {
                    eo_class = self.noise.between(0, 3) as u8;
                    self.w.fixed_length(u32::from(eo_class), 2);
                }
                let [a, b, c, d] = offsets;
                Sao::Edge { class: eo_class, offsets: [a, b, -c, -d] }
            };
        }
        self.expected.sao[rs] = sao;
    }

    /// 7.3.8.4.
    fn coding_quadtree(&mut self, x0: usize, y0: usize, log2_size: u32, depth: u8) {
        let set = self.set;
        let size = 1 << log2_size;
        let mut split = log2_size > set.log2_min_cb;
        if split && x0 + size <= set.format.width && y0 + size <= set.format.height {
            split = !self.one_in(3);
            let deeper = |cell: Option<Cell>| usize::from(cell.is_some_and(|c| c.ct_depth > depth));
            let ctx_inc = deeper(self.available(x0 as isize - 1, y0 as isize))
                + deeper(self.available(x0 as isize, y0 as isize - 1));
            self.w.decision(&mut self.contexts.split_cu_flag[ctx_inc], split);
        }
        if set.cu_qp_delta && log2_size >= set.log2_min_cu_qp_delta_size {
            self.is_cu_qp_delta_coded = false;
        }
        if self.header.cu_chroma_qp_offset_enabled_flag != 0
            && log2_size >= set.tools.log2_min_cu_chroma_qp_offset_size
        {
            self.is_cu_chroma_qp_offset_coded = false;
        }
        if log2_size >= set.log2_min_cu_qp_delta_size {
            // qPY_A and qPY_B (8.6.1): available, and in this coding tree
            // block.
            let log2_ctb = set.log2_ctb;
            let of = |x: isize, y: isize| {
                let ctb = (x >> log2_ctb << log2_ctb, y >> log2_ctb << log2_ctb);
                match self.available(x, y) {
                    Some(cell) if ctb == (self.ctb.0 as isize, self.ctb.1 as isize) => cell.qp_y,
                    _ => self.last_qp_y,
                }
            };
            let (x, y) = (x0 as isize, y0 as isize);
            self.qp_y_pred = (of(x - 1, y) + of(x, y - 1) + 1) >> 1;
            self.qp_y = self.qp_y_pred;
        }
        if !split {
            return self.coding_unit(x0, y0, log2_size, depth);
        }
        let half = size / 2;
        for (x, y) in [(x0, y0), (x0 + half, y0), (x0, y0 + half), (x0 + half, y0 + half)] {
            if x < set.format.width && y < set.format.height {
                self.coding_quadtree(x, y, log2_size - 1, depth + 1);
            }
        }
    }

    /// 7.3.8.5.
    fn coding_unit(&mut self, x0: usize, y0: usize, log2_size: u32, depth: u8) {
        let set = self.set;
        let mut cu = WrittenUnit {
            bypass: false,
            intra: true,
            split: false,
            split_at_root: false,
            max_trafo_depth: set.max_transform_hierarchy_depth_intra,
            modes: [INTRA_DC; 4],
            chroma: [INTRA_DC; 4],
            chroma_is_derived: [false; 4],
            x: x0,
            y: y0,
            size: 1usize << log2_size,
        };
        let size = cu.size;
        if set.transquant_bypass {
            cu.bypass = self.one_in(3);
            self.w.decision(&mut self.contexts.cu_transquant_bypass_flag[0], cu.bypass);
        }
        let mut skipped = false;
        if self.header.slice_type != SLICE_I {
            let of = |cell: Option<Cell>| usize::from(cell.is_some_and(|cell| cell.skipped));
            let (x, y) = (x0 as isize, y0 as isize);
            let ctx_inc = of(self.available(x - 1, y)) + of(self.available(x, y - 1));
            skipped = self.one_in(4);
            self.w.decision(&mut self.contexts.cu_skip_flag[ctx_inc], skipped);
            cu.intra = !skipped && self.one_in(3);
            if !skipped {
                self.w.decision(&mut self.contexts.pred_mode_flag[0], cu.intra);
            }
        }
        let mut pcm = false;
        if !cu.intra {
            self.inter_unit(&mut cu, log2_size, skipped);
        } else {
            if log2_size == set.log2_min_cb {
                cu.split = log2_size > set.log2_min_tb && self.one_in(2);
                self.w.decision(&mut self.contexts.part_mode[0], !cu.split);
            }
            if let Some(settings) = &set.pcm {
                if !cu.split && (settings.log2_min..=settings.log2_max).contains(&log2_size) {
                    pcm = self.one_in(4);
                    self.w.terminate(pcm);
                }
            }
            if pcm {
                self.pcm_sample(x0, y0, size);
            } else {
                cu.split_at_root = cu.split;
                cu.max_trafo_depth += u32::from(cu.split);
                self.intra_modes(&mut cu, depth);
                self.transform_tree(&cu, (x0, y0), log2_size, 0, 0, [[true, false]; 2]);
            }
        }
        // QpY is that of the whole coding unit.
        for (index, mode) in cu.modes.into_iter().enumerate() {
            let half = size / 2;
            let at = (x0 + index % 2 * half, y0 + index / 2 * half);
            self.fill_cells(at, half, depth, mode, skipped);
        }
        self.last_qp_y = self.qp_y;
        let keep = cu.bypass || (pcm && set.pcm.as_ref().is_some_and(|pcm| pcm.loop_filter_disabled));
        for (y, x) in (0..size * size / 64).map(|i| (y0 / 8 + i / (size / 8), x0 / 8 + i % (size / 8))) {
            self.expected.qp_y[y * (set.format.width / 8) + x] = self.qp_y as i8;
            self.expected.keep[y * (set.format.width / 8) + x] = keep;
        }
    }

    /// Notes a square block for the blocks after it.
    fn fill_cells(&mut self, at: (usize, usize), size: usize, ct_depth: u8, mode: u8, skipped: bool) {
        let (slice_addr, tile_id, qp_y) = (self.header.slice_addr, self.tile_id, self.qp_y);
        let cell = Cell { slice_addr, tile_id, ct_depth, qp_y, mode, skipped };
        for row in self.cells[at.1 / 4 * self.stride..].chunks_mut(self.stride).take(size / 4) {
            row[at.0 / 4..][..size / 4].fill(Some(cell));
        }
    }

    /// The prediction modes of an intra coding unit.
    fn intra_modes(&mut self, cu: &mut WrittenUnit, depth: u8) {
        let parts = if cu.split { 4 } else { 1 };
        let pb_size = if cu.split { cu.size / 2 } else { cu.size };
        let coded = [0; 4].map(|_: i32| {
            if self.noise.between(0, 1) == 0 {
                CodedMode::MostProbable(self.noise.between(0, 2) as u8)
            } else {
                CodedMode::Remaining(self.noise.between(0, 31) as u8)
            }
        });
        for coded in &coded[..parts] {
            let flag = matches!(coded, CodedMode::MostProbable(_));
            self.w.decision(&mut self.contexts.prev_intra_luma_pred_flag[0], flag);
        }
        for (index, &coded) in coded[..parts].iter().enumerate() {
            match coded {
                CodedMode::MostProbable(mpm_idx) => {
                    self.w.bypass(mpm_idx > 0);
                    if mpm_idx > 0 {
                        self.w.bypass(mpm_idx > 1);
                    }
                }
                CodedMode::Remaining(mode) => self.w.fixed_length(u32::from(mode), 5),
            }
            let (x, y) = (cu.x + index % 2 * pb_size, cu.y + index / 2 * pb_size);
            let left = self.available(x as isize - 1, y as isize);
            // Not from the coding tree block above (8.4.2).
            let above = self.available(x as isize, y as isize - 1).filter(|_| y > self.ctb.1);
            let of = |cell: Option<Cell>| cell.map_or(INTRA_DC, |cell| cell.mode);
            cu.modes[index] = luma_mode(coded, of(left), of(above));
            self.fill_cells((x, y), pb_size, depth, cu.modes[index], false);
        }
        if !cu.split {
            cu.modes = [cu.modes[0]; 4];
        }
        let chroma = self.set.format.chroma;
        let count = match chroma.planes {
            1 => 0,
            _ if chroma.is_full() => parts,
            _ => 1,
        };
        for index in 0..count {
            let intra_chroma_pred_mode = self.noise.between(0, 4);
            let context = &mut self.contexts.intra_chroma_pred_mode[0];
            self.w.decision(context, intra_chroma_pred_mode != 4);
            if intra_chroma_pred_mode != 4 {
                self.w.fixed_length(intra_chroma_pred_mode as u32, 2);
            }
            // Table 8-2.
            let luma = cu.modes[index];
            let mode = match [0, 26, 10, 1].get(intra_chroma_pred_mode as usize) {
                None => luma,
                Some(&mode) if mode == luma => 34,
                Some(&mode) => mode,
            };
            cu.chroma[index] = if chroma.is_half() { in_half_columns(mode) } else { mode };
            cu.chroma_is_derived[index] = intra_chroma_pred_mode == 4;
        }
        if count == 1 {
            cu.chroma = [cu.chroma[0]; 4];
            cu.chroma_is_derived = [cu.chroma_is_derived[0]; 4];
        }
    }

    /// The rest of an inter coding unit of a P slice, with one reference
    /// picture.
    fn inter_unit(&mut self, cu: &mut WrittenUnit, log2_size: u32, skipped: bool) {
        let set = self.set;
        let mut parts = 1;
        if !skipped && self.one_in(2) {
            self.w.decision(&mut self.contexts.part_mode[0], true);
        } else if !skipped {
            // Table 9-45, with ctxInc by table 9-48.
            self.w.decision(&mut self.contexts.part_mode[0], false);
            parts = 2;
            let horizontal = self.one_in(2);
            self.w.decision(&mut self.contexts.part_mode[1], horizontal);
            if log2_size > set.log2_min_cb {
                if set.amp {
                    let halves = self.one_in(2);
                    self.w.decision(&mut self.contexts.part_mode[3], halves);
                    if !halves {
                        let second = self.one_in(2);
                        self.w.bypass(second);
                    }
                }
            } else if !horizontal && log2_size > 3 {
                let halves = self.one_in(2);
                self.w.decision(&mut self.contexts.part_mode[2], halves);
                parts = if halves { 2 } else { 4 };
            }
        }
        let mut merge = true;
        for _ in 0..parts {
            // 7.3.8.6.
            if !skipped {
                merge = self.one_in(3);
                self.w.decision(&mut self.contexts.merge_flag[0], merge);
            }
            let max_num_merge_cand = 5 - i32::from(self.header.five_minus_max_num_merge_cand);
            if merge && max_num_merge_cand > 1 {
                let merge_idx = self.noise.between(0, max_num_merge_cand - 1);
                self.w.decision(&mut self.contexts.merge_idx[0], merge_idx > 0);
                for bin_idx in 1..max_num_merge_cand - 1 {
                    if merge_idx >= bin_idx {
                        self.w.bypass(merge_idx > bin_idx);
                    }
                }
            } else if !merge {
                self.mvd_coding();
                let mvp_l0_flag = self.one_in(2);
                self.w.decision(&mut self.contexts.mvp_flag[0], mvp_l0_flag);
            }
        }
        if skipped {
            return;
        }
        if parts > 1 || !merge {
            let rqt_root_cbf = !self.one_in(4);
            self.w.decision(&mut self.contexts.rqt_root_cbf[0], rqt_root_cbf);
            if !rqt_root_cbf {
                return;
            }
        }
        cu.max_trafo_depth = set.max_transform_hierarchy_depth_inter;
        cu.split_at_root = cu.max_trafo_depth == 0 && parts > 1;
        self.transform_tree(cu, (cu.x, cu.y), log2_size, 0, 0, [[true, false]; 2]);
    }

    /// 7.3.8.9.
    fn mvd_coding(&mut self) {
        let largest = [0, 1, 9, 200][self.noise.between(0, 3) as usize];
        let mvd = [0; 2].map(|_: i32| self.noise.between(-largest, largest));
        for value in mvd {
            self.w.decision(&mut self.contexts.abs_mvd_greater0_flag[0], value != 0);
        }
        for value in mvd {
            if value != 0 {
                self.w.decision(&mut self.contexts.abs_mvd_greater1_flag[0], value.abs() > 1);
            }
        }
        for value in mvd {
            if value.abs() > 1 {
                self.w.exp_golomb(value.unsigned_abs() - 2, 1);
            }
            if value != 0 {
                self.w.bypass(value < 0);
            }
        }
    }

    /// 7.3.8.7.
    fn pcm_sample(&mut self, x0: usize, y0: usize, size: usize) {
        let pcm = self.set.pcm.as_ref().unwrap();
        let chroma = self.set.format.chroma;
        self.w.align();
        for c_idx in 0..chroma.planes {
            let bits = if c_idx == 0 { pcm.luma_bits } else { pcm.chroma_bits };
            let (across, down) = if c_idx == 0 { (0, 0) } else { (chroma.across, chroma.down) };
            let bit_depth = self.set.format.bit_depths[c_idx.min(1)];
            for y in y0 >> down..(y0 + size) >> down {
                for x in x0 >> across..(x0 + size) >> across {
                    let value = self.noise.next() & ((1 << bits) - 1);
                    self.w.raw(value, bits);
                    self.expected.pcm.push((c_idx, x, y, (value << (bit_depth - bits)) as u16));
                }
            }
        }
        self.w.align();
        self.w.restart();
        self.expected.blocks.push((x0, y0, size, self.segment));
    }

    /// 7.3.8.8, 7.3.8.10 and 7.3.8.14. `cbf_chroma` has two flags for Cb and
    /// two for Cr, as 4:2:2 has two blocks of each.
    fn transform_tree(
        &mut self,
        cu: &WrittenUnit,
        (x0, y0): (usize, usize),
        log2_size: u32,
        depth: u32,
        blk_idx: usize,
        mut cbf_chroma: [[bool; 2]; 2],
    ) {
        let set = self.set;
        let chroma = set.format.chroma;
        let split_at_root = cu.split_at_root && depth == 0;
        let mut split = log2_size > set.log2_max_tb || split_at_root;
        if log2_size <= set.log2_max_tb
            && log2_size > set.log2_min_tb
            && depth < cu.max_trafo_depth
            && !split_at_root
        {
            split = self.one_in(2);
            let context = &mut self.contexts.split_transform_flag[5 - log2_size as usize];
            self.w.decision(context, split);
        }
        if chroma.planes == 1 {
            cbf_chroma = [[false; 2]; 2];
        } else if log2_size > 2 || chroma.is_full() {
            for cbf in &mut cbf_chroma {
                if cbf[0] {
                    let count = if chroma.is_half() && (!split || log2_size == 3) { 2 } else { 1 };
                    *cbf = [false; 2];
                    for cbf in &mut cbf[..count] {
                        *cbf = self.noise.between(0, 1) == 1;
                        self.w.decision(&mut self.contexts.cbf_chroma[depth as usize], *cbf);
                    }
                }
            }
        }
        let size = 1usize << log2_size;
        if split {
            for index in 0..4 {
                let at = (x0 + index % 2 * size / 2, y0 + index / 2 * size / 2);
                self.transform_tree(cu, at, log2_size - 1, depth + 1, index, cbf_chroma);
            }
            return;
        }
        let any_chroma = cbf_chroma != [[false; 2]; 2];
        let mut cbf_luma = true;
        if cu.intra || depth != 0 || any_chroma {
            cbf_luma = self.noise.between(0, 1) == 1;
            self.w.decision(&mut self.contexts.cbf_luma[usize::from(depth == 0)], cbf_luma);
        }
        self.expected.blocks.push((x0, y0, size, self.segment));
        if (cbf_luma || any_chroma) && set.cu_qp_delta && !self.is_cu_qp_delta_coded {
            self.is_cu_qp_delta_coded = true;
            self.cu_qp_delta();
        }
        if any_chroma
            && self.header.cu_chroma_qp_offset_enabled_flag != 0
            && !cu.bypass
            && !self.is_cu_chroma_qp_offset_coded
        {
            self.is_cu_chroma_qp_offset_coded = true;
            self.chroma_qp_offset();
        }
        let quarter = usize::from(x0 >= cu.x + cu.size / 2) + 2 * usize::from(y0 >= cu.y + cu.size / 2);
        if cbf_luma {
            self.residual(cu, log2_size, 0, cu.modes[quarter]);
        }
        if chroma.planes > 1 && (log2_size > 2 || chroma.is_full() || blk_idx == 3) {
            let log2_size_c = if chroma.is_full() { log2_size } else { (log2_size - 1).max(2) };
            for c_idx in 1..3 {
                if set.tools.cross_component && cbf_luma && (!cu.intra || cu.chroma_is_derived[quarter]) {
                    self.cross_comp_pred(c_idx - 1);
                }
                for cbf in cbf_chroma[c_idx - 1] {
                    if cbf {
                        self.residual(cu, log2_size_c, c_idx, cu.chroma[quarter]);
                    }
                }
            }
        }
    }

    /// 7.3.8.12.
    fn cross_comp_pred(&mut self, c: usize) {
        let log2_res_scale_abs_plus1 = self.noise.between(0, 4) as usize;
        let contexts = &mut self.extended.contexts;
        for bin_idx in 0..(log2_res_scale_abs_plus1 + 1).min(4) {
            let context = &mut contexts.log2_res_scale_abs_plus1[4 * c + bin_idx];
            self.w.decision(context, bin_idx < log2_res_scale_abs_plus1);
        }
        if log2_res_scale_abs_plus1 != 0 {
            let negative = self.noise.between(0, 1) == 1;
            self.w.decision(&mut contexts.res_scale_sign_flag[c], negative);
        }
    }

    /// 7.3.8.15.
    fn chroma_qp_offset(&mut self) {
        let last = self.set.tools.chroma_qp_offsets.len() as i32 - 1;
        let on = self.one_in(2);
        self.w.decision(&mut self.extended.contexts.cu_chroma_qp_offset_flag[0], on);
        if on && last > 0 {
            let idx = self.noise.between(0, last);
            for bin_idx in 0..(idx + 1).min(last) {
                self.w.decision(&mut self.extended.contexts.cu_chroma_qp_offset_idx[0], bin_idx < idx);
            }
        }
    }

    /// 7.3.8.14 with 9.3.3.10, and equation 8-283.
    fn cu_qp_delta(&mut self) {
        let qp_bd_offset_y = 6 * (self.set.format.bit_depths[0] as i32 - 8);
        let end = 25 + qp_bd_offset_y / 2;
        let largest = [0, 3, end][self.noise.between(0, 2) as usize];
        let value = self.noise.between(-largest - i32::from(largest == end), largest);
        let abs = value.abs();
        for bin_idx in 0..abs.min(5) {
            self.w.decision(&mut self.contexts.cu_qp_delta_abs[usize::from(bin_idx > 0)], true);
        }
        if abs < 5 {
            self.w.decision(&mut self.contexts.cu_qp_delta_abs[usize::from(abs > 0)], false);
        } else {
            self.w.exp_golomb(abs as u32 - 5, 0);
        }
        if abs > 0 {
            self.w.bypass(value < 0);
        }
        self.qp_y =
            (self.qp_y_pred + value + 52 + 2 * qp_bd_offset_y) % (52 + qp_bd_offset_y) - qp_bd_offset_y;
    }

    /// The largest level of a block without a transform that keeps to
    /// [`moderate`](Self::moderate), or 0.
    fn largest_moderate(&self, cu: &WrittenUnit, log2_size: u32, c: usize) -> i32 {
        let bit_depth = self.set.format.bit_depths[c] as i32;
        let mut sample = 1;
        if !cu.bypass {
            // 8.6.3 and equation 8-298 for the largest scaling factor and, in
            // chroma, the largest offset.
            let qp = (self.qp_y + 24 * c as i32).min(51) + 6 * (bit_depth - 8);
            let factor = if log2_size == 2 { 255 } else { 16 };
            let scaled = ((factor * 72) << (qp / 6)) >> (bit_depth + log2_size as i32 - 5);
            sample = (scaled << (5 + log2_size) >> (20 - bit_depth)) + 1;
        }
        32767 / (sample << log2_size)
    }

    /// 7.3.8.11.
    fn residual(&mut self, cu: &WrittenUnit, log2_size: u32, c_idx: usize, mode: u8) {
        let set = self.set;
        let tools = &set.tools;
        let c = c_idx.min(1);
        let range = tools.ranges.map(|ranges| ranges[c]);
        // Without a transform a level says how much a sample differs.
        let largest = (1 << set.format.bit_depths[c]) - 1;
        let largest = if self.moderate { largest.min(self.largest_moderate(cu, log2_size, c)) } else { largest };
        let mut skip = false;
        if set.transform_skip && !cu.bypass && log2_size <= tools.log2_max_skip {
            skip = largest > 0 && self.noise.between(0, 1) == 1;
            self.w.decision(&mut self.contexts.transform_skip_flag[c], skip);
        }
        let no_transform = skip || cu.bypass;
        let mut explicit_rdpcm = false;
        if !cu.intra && tools.explicit_rdpcm && no_transform {
            explicit_rdpcm = self.noise.between(0, 1) == 1;
            self.w.decision(&mut self.extended.contexts.explicit_rdpcm_flag[c], explicit_rdpcm);
            if explicit_rdpcm {
                let down = self.noise.between(0, 1) == 1;
                self.w.decision(&mut self.extended.contexts.explicit_rdpcm_dir_flag[c], down);
            }
        }
        // scanIdx (7.4.9.11). In 4:2:0 a chroma block of 4x4 belongs to a
        // luma block of 8x8, so both have a log2TrafoSize of 2 or 3.
        let by_mode = log2_size == 2 || (log2_size == 3 && (c_idx == 0 || set.format.chroma.is_full()));
        let scan_idx = match mode {
            6..=14 if cu.intra && by_mode => VERTICAL,
            22..=30 if cu.intra && by_mode => HORIZONTAL,
            _ => DIAGONAL,
        };
        let implicit_rdpcm = cu.intra && tools.implicit_rdpcm && skip && (mode == 10 || mode == 26);
        let most = if no_transform { largest } else { (1 << range.unwrap_or(15)) - 1 };
        let mut levels = some_levels(self.noise, log2_size as usize, most);
        let coding = Coding {
            log2_size: log2_size as usize,
            c_idx,
            scan_idx,
            hide_signs: set.sign_data_hiding && !(cu.bypass || implicit_rdpcm || explicit_rdpcm),
            one_context: tools.skip_context && no_transform,
            sb_type: tools
                .persistent_rice
                .then_some(2 * usize::from(c_idx == 0) + usize::from(no_transform)),
            align: tools.align_bypass,
            range,
        };
        write_residual(&mut self.w, &mut self.contexts, &mut self.extended, &mut levels, &coding);
    }
}

/// A coding unit while its transform tree is written.
struct WrittenUnit {
    bypass: bool,
    intra: bool,
    /// `IntraSplitFlag`.
    split: bool,
    /// `IntraSplitFlag` or `interSplitFlag`.
    split_at_root: bool,
    max_trafo_depth: u32,
    /// `IntraPredModeY` and `IntraPredModeC`, and whether
    /// `intra_chroma_pred_mode` is 4.
    modes: [u8; 4],
    chroma: [u8; 4],
    chroma_is_derived: [bool; 4],
    x: usize,
    y: usize,
    size: usize,
}
