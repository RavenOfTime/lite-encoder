//! H.265 sample adaptive offset filter (spec 8.7.2), following ffmpeg's
//! in-place per-CTB schedule and its saved edge-sample buffers.

use super::picture::{
    PictureState, SAO_APPLIED, SAO_BAND, SAO_EDGE,
};

#[inline]
fn clip_pixel(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

#[inline]
fn cmp(a: i32, b: i32) -> i32 {
    (a > b) as i32 - (a < b) as i32
}

/// The 32-entry band offset table for a SAO band filter (spec 8.7.2):
/// four offset classes starting at `band_position`, wrapping at 32.
fn band_offset_table(band_position: u8, offsets: &[i16; 5]) -> [i32; 32] {
    let mut table = [0i32; 32];
    let left_class = usize::from(band_position & 31);
    for k in 0..4 {
        table[(k + left_class) & 31] = i32::from(offsets[k + 1]);
    }
    table
}

/// Whether a neighbour sample at plane `(nx, ny)` of `c_idx` may be read
/// across a boundary from the CTB at raster address `rs` (spec 8.7.2's
/// boundary rules).
fn neighbour_allowed(
    pic: &PictureState,
    rs: usize,
    c_idx: usize,
    nx: isize,
    ny: isize,
    plane_w: usize,
    plane_h: usize,
) -> bool {
    if nx < 0 || ny < 0 || nx as usize >= plane_w || ny as usize >= plane_h {
        return false;
    }
    let hshift = pic.hshift(c_idx);
    let vshift = pic.vshift(c_idx);
    let luma_x = (nx as usize) << hshift;
    let luma_y = (ny as usize) << vshift;
    let log2_ctb = pic.log2_ctb;
    let ctb_width = pic.ctb_width;
    let n_rs = (luma_x >> log2_ctb) + (luma_y >> log2_ctb) * ctb_width;
    if n_rs == rs || n_rs >= pic.ctb_count {
        return true;
    }
    let cur_ts = pic.tiles.rs_to_ts(rs).unwrap_or(0);
    let n_ts = pic.tiles.rs_to_ts(n_rs).unwrap_or(0);
    if pic.pps.tiles_enabled_flag != 0
        && pic.pps.loop_filter_across_tiles_enabled_flag == 0
        && pic.tiles.tile_id[cur_ts] != pic.tiles.tile_id[n_ts]
    {
        return false;
    }
    if pic.tab_slice_address[rs] != pic.tab_slice_address[n_rs] {
        let forbidden = if n_ts < cur_ts {
            pic.filter_slice_edges[rs] == 0
        } else {
            pic.filter_slice_edges[n_rs] == 0
        };
        if forbidden {
            return false;
        }
    }
    true
}

/// Per-picture SAO state: buffers holding the unfiltered edges of CTBs that
/// have already been SAO filtered, mirroring ffmpeg's `sao_pixel_buffer_h`
/// and `sao_pixel_buffer_v`.
pub struct SaoFilter {
    buf_h: [Vec<u8>; 3],
    buf_v: [Vec<u8>; 3],
}

impl SaoFilter {
    pub fn new(pic: &PictureState) -> Self {
        let mut buf_h: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut buf_v: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for c_idx in 0..3usize {
            let w = pic.width >> pic.hshift(c_idx);
            let h = pic.height >> pic.vshift(c_idx);
            buf_h[c_idx] = vec![0u8; w * 2 * pic.ctb_height];
            buf_v[c_idx] = vec![0u8; h * 2 * pic.ctb_width];
        }
        SaoFilter { buf_h, buf_v }
    }

    fn plane_applied(pic: &PictureState, rx: usize, ry: usize, c_idx: usize) -> bool {
        if rx >= pic.ctb_width || ry >= pic.ctb_height {
            return false;
        }
        pic.sao[ry * pic.ctb_width + rx].type_idx[c_idx] == SAO_APPLIED
    }

    #[allow(clippy::too_many_arguments)]
    fn save_edges(
        &mut self,
        pic: &PictureState,
        c_idx: usize,
        rx: usize,
        ry: usize,
        x0: usize,
        y0: usize,
        width: usize,
        height: usize,
    ) {
        let hshift = pic.hshift(c_idx);
        let vshift = pic.vshift(c_idx);
        let plane_w = pic.width >> hshift;
        let plane_h = pic.height >> vshift;
        let stride = pic.strides[c_idx];
        for i in 0..width {
            self.buf_h[c_idx][(2 * ry) * plane_w + x0 + i] =
                pic.planes[c_idx][y0 * stride + x0 + i];
            self.buf_h[c_idx][(2 * ry + 1) * plane_w + x0 + i] =
                pic.planes[c_idx][(y0 + height - 1) * stride + x0 + i];
        }
        for j in 0..height {
            self.buf_v[c_idx][(2 * rx) * plane_h + y0 + j] =
                pic.planes[c_idx][(y0 + j) * stride + x0];
            self.buf_v[c_idx][(2 * rx + 1) * plane_h + y0 + j] =
                pic.planes[c_idx][(y0 + j) * stride + x0 + width - 1];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn read_neighbour(
        &self,
        pic: &PictureState,
        c_idx: usize,
        rx: usize,
        ry: usize,
        x0: usize,
        y0: usize,
        width: usize,
        height: usize,
        nx: isize,
        ny: isize,
    ) -> u8 {
        let nx = nx as usize;
        let ny = ny as usize;
        let stride = pic.strides[c_idx];
        if nx >= x0 && nx < x0 + width && ny >= y0 && ny < y0 + height {
            return pic.planes[c_idx][ny * stride + nx];
        }
        let hshift = pic.hshift(c_idx);
        let vshift = pic.vshift(c_idx);
        let plane_w = pic.width >> hshift;
        let plane_h = pic.height >> vshift;
        let ctb_w = (pic.ctb_size >> hshift).max(1);
        let ctb_h = (pic.ctb_size >> vshift).max(1);
        let nrx = nx / ctb_w;
        let nry = ny / ctb_h;
        if !Self::plane_applied(pic, nrx, nry, c_idx) {
            return pic.planes[c_idx][ny * stride + nx];
        }
        if ny < y0 || ny >= y0 + height {
            let row = if ny < y0 { 2 * ry - 1 } else { 2 * ry + 2 };
            self.buf_h[c_idx][row * plane_w + nx]
        } else {
            let col = if nx < x0 { 2 * rx - 1 } else { 2 * rx + 2 };
            self.buf_v[c_idx][col * plane_h + ny]
        }
    }

    /// Run SAO for one CTB at raster address `ry * ctb_width + rx`,
    /// following ffmpeg's `sao_filter_CTB`.
    pub fn filter_ctb(&mut self, pic: &mut PictureState, rx: usize, ry: usize) {
        if pic.sps.sample_adaptive_offset_enabled_flag == 0 {
            return;
        }
        let ctb_width = pic.ctb_width;
        let rs = ry * ctb_width + rx;
        if rs >= pic.sao.len() {
            return;
        }
        let plane_count = if pic.sps.chroma_format_idc != 0 { 3 } else { 1 };
        let bit_depth = u32::from(pic.sps.bit_depth_luma_minus8) + 8;
        let band_shift = bit_depth - 5;
        let edge_pos: [[(isize, isize); 2]; 4] = [
            [(-1, 0), (1, 0)],
            [(0, -1), (0, 1)],
            [(-1, -1), (1, 1)],
            [(1, -1), (-1, 1)],
        ];
        const EDGE_IDX: [usize; 5] = [1, 2, 0, 3, 4];

        for c_idx in 0..plane_count {
            let kind = pic.sao[rs].type_idx[c_idx];
            if kind != SAO_BAND && kind != SAO_EDGE {
                continue;
            }
            let hshift = pic.hshift(c_idx);
            let vshift = pic.vshift(c_idx);
            let plane_w = pic.width >> hshift;
            let plane_h = pic.height >> vshift;
            let x0 = rx * (pic.ctb_size >> hshift);
            let y0 = ry * (pic.ctb_size >> vshift);
            if x0 >= plane_w || y0 >= plane_h {
                continue;
            }
            let width = (pic.ctb_size >> hshift).min(plane_w - x0);
            let height = (pic.ctb_size >> vshift).min(plane_h - y0);
            let stride = pic.strides[c_idx];

            if kind == SAO_BAND {
                self.save_edges(pic, c_idx, rx, ry, x0, y0, width, height);
                let offset_table = band_offset_table(
                    pic.sao[rs].band_position[c_idx],
                    &pic.sao[rs].offset_val[c_idx],
                );
                for row in 0..height {
                    let py = y0 + row;
                    for col in 0..width {
                        let px = x0 + col;
                        let luma_x = px << hshift;
                        let luma_y = py << vshift;
                        if pic.filter_bypass_at(luma_x as isize, luma_y as isize) {
                            continue;
                        }
                        let src_value =
                            i32::from(pic.planes[c_idx][py * stride + px]);
                        let band = ((src_value >> band_shift) & 31) as usize;
                        pic.planes[c_idx][py * stride + px] =
                            clip_pixel(src_value + offset_table[band]);
                    }
                }
                pic.sao[rs].type_idx[c_idx] = SAO_APPLIED;
            } else {
                self.save_edges(pic, c_idx, rx, ry, x0, y0, width, height);
                let eo = pic.sao[rs].eo_class[c_idx].min(3) as usize;
                let [dp, dq] = edge_pos[eo];
                let offset_val = pic.sao[rs].offset_val[c_idx];
                let mut out = vec![0u8; width * height];
                for row in 0..height {
                    let py = y0 + row;
                    for col in 0..width {
                        let px = x0 + col;
                        let src_value =
                            i32::from(pic.planes[c_idx][py * stride + px]);
                        let mut value = src_value as u8;
                        if !pic.filter_bypass_at(
                            (px << hshift) as isize,
                            (py << vshift) as isize,
                        ) {
                            let nx_p = px as isize + dp.0;
                            let ny_p = py as isize + dp.1;
                            let nx_q = px as isize + dq.0;
                            let ny_q = py as isize + dq.1;
                            let p_ok = neighbour_allowed(
                                pic, rs, c_idx, nx_p, ny_p, plane_w, plane_h,
                            );
                            let q_ok = neighbour_allowed(
                                pic, rs, c_idx, nx_q, ny_q, plane_w, plane_h,
                            );
                            if p_ok && q_ok {
                                let p_value = i32::from(self.read_neighbour(
                                    pic, c_idx, rx, ry, x0, y0, width, height,
                                    nx_p, ny_p,
                                ));
                                let q_value = i32::from(self.read_neighbour(
                                    pic, c_idx, rx, ry, x0, y0, width, height,
                                    nx_q, ny_q,
                                ));
                                let diff0 = cmp(src_value, p_value);
                                let diff1 = cmp(src_value, q_value);
                                let edge_idx =
                                    EDGE_IDX[(2 + diff0 + diff1) as usize];
                                let offset = i32::from(offset_val[edge_idx]);
                                value = clip_pixel(src_value + offset);
                            }
                        }
                        out[row * width + col] = value;
                    }
                }
                for row in 0..height {
                    let dst_start = (y0 + row) * stride + x0;
                    pic.planes[c_idx][dst_start..dst_start + width]
                        .copy_from_slice(&out[row * width..(row + 1) * width]);
                }
                pic.sao[rs].type_idx[c_idx] = SAO_APPLIED;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_offset_table_wraps_at_32() {
        let offsets = [0i16, 1, 2, 3, 4];
        let table = band_offset_table(30, &offsets);
        assert_eq!(table[30], 1);
        assert_eq!(table[31], 2);
        assert_eq!(table[0], 3);
        assert_eq!(table[1], 4);
        for (i, &value) in table.iter().enumerate().take(30).skip(2) {
            assert_eq!(value, 0, "entry {i}");
        }

        let table = band_offset_table(31, &offsets);
        assert_eq!(table[31], 1);
        assert_eq!(table[0], 2);
        assert_eq!(table[1], 3);
        assert_eq!(table[2], 4);
        assert_eq!(table[3], 0);
    }
}
