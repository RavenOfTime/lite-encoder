//! H.265 intra prediction (spec 8.4.4), following ffmpeg's
//! `pred_template.c`: reference sample substitution and filtering, planar,
//! DC and angular prediction.

use super::picture::{PictureState, INTRA_DC, INTRA_PLANAR};

const INTRA_PRED_ANGLE: [i32; 33] = [
    32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26,
    -21, -17, -13, -9, -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
];

const INV_ANGLE: [i32; 15] = [
    -4096, -1638, -910, -630, -482, -390, -315, -256, -315, -390, -482,
    -630, -910, -1638, -4096,
];

/// A sample array addressed by possibly negative indices.
struct Samples {
    data: Vec<i32>,
    off: isize,
}

impl Samples {
    fn new(min: isize, max: isize) -> Self {
        let len = (max - min + 1) as usize;
        Samples {
            data: vec![0; len],
            off: -min,
        }
    }

    #[inline]
    fn get(&self, index: isize) -> i32 {
        let pos = index + self.off;
        if pos < 0 || pos as usize >= self.data.len() {
            0
        } else {
            self.data[pos as usize]
        }
    }

    #[inline]
    fn set(&mut self, index: isize, value: i32) {
        let pos = index + self.off;
        if pos >= 0 && (pos as usize) < self.data.len() {
            self.data[pos as usize] = value;
        }
    }

    fn fill(&mut self, start: isize, value: i32, len: usize) {
        for i in 0..len as isize {
            self.set(start + i, value);
        }
    }
}

#[inline]
fn clip_pixel(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

fn plane_sample(
    pic: &PictureState,
    c_idx: usize,
    x: isize,
    y: isize,
) -> i32 {
    let shift_h = pic.hshift(c_idx) as usize;
    let shift_v = pic.vshift(c_idx) as usize;
    let w = (pic.width >> shift_h) as isize;
    let h = (pic.height >> shift_v) as isize;
    if x < 0 || y < 0 || x >= w || y >= h {
        return 0;
    }
    i32::from(pic.planes[c_idx][y as usize * pic.strides[c_idx] + x as usize])
}

fn put_sample(
    pic: &mut PictureState,
    c_idx: usize,
    x: isize,
    y: isize,
    value: i32,
) {
    let shift_h = pic.hshift(c_idx) as usize;
    let shift_v = pic.vshift(c_idx) as usize;
    let w = (pic.width >> shift_h) as isize;
    let h = (pic.height >> shift_v) as isize;
    if x < 0 || y < 0 || x >= w || y >= h {
        return;
    }
    pic.planes[c_idx][y as usize * pic.strides[c_idx] + x as usize] =
        clip_pixel(value);
}

/// Predict one block of `1 << log2_size` samples for plane `c_idx` at luma
/// `(x0, y0)`, writing into the reconstructed picture.
pub fn predict(
    pic: &mut PictureState,
    x0: usize,
    y0: usize,
    log2_size: u32,
    c_idx: usize,
) {
    let hshift = pic.hshift(c_idx);
    let vshift = pic.vshift(c_idx);
    let size = 1usize << log2_size;
    if size == 0 || size > 32 {
        return;
    }
    let size_in_luma_h = size << hshift;
    let size_in_luma_v = size << vshift;
    let size_in_tbs_h = size_in_luma_h >> pic.log2_min_tb;
    let size_in_tbs_v = size_in_luma_v >> pic.log2_min_tb;
    let x = x0 >> hshift;
    let y = y0 >> vshift;
    let x_tb = (x0 >> pic.log2_min_tb) & pic.tb_mask;
    let y_tb = (y0 >> pic.log2_min_tb) & pic.tb_mask;
    let spin = c_idx != 0
        && size_in_tbs_v == 0
        && ((2 * y0) & (1usize << pic.log2_min_tb)) != 0;
    let tb_mask = pic.tb_mask;
    let cur_tb_addr =
        pic.tiles
            .min_tb_addr_zs(x_tb as isize, y_tb as isize);

    let mut mode = if c_idx == 0 {
        pic.tu.intra_pred_mode
    } else {
        pic.tu.intra_pred_mode_c
    };
    if mode > 34 {
        mode = INTRA_DC;
    }

    let na = pic.na;
    let cand_bottom_left = na.cand_bottom_left
        && cur_tb_addr
            > pic.tiles.min_tb_addr_zs(
                x_tb as isize - 1,
                ((y_tb + size_in_tbs_v + usize::from(spin)) & tb_mask) as isize,
            );
    let mut cand_left = na.cand_left;
    let mut cand_up_left = na.cand_up_left;
    let mut cand_up = na.cand_up;
    let cand_up_right = na.cand_up_right
        && !spin
        && cur_tb_addr
            > pic.tiles.min_tb_addr_zs(
                ((x_tb + size_in_tbs_h) & tb_mask) as isize,
                y_tb as isize - 1,
            );

    let bottom_left_size = (y0
        .saturating_add(2 * size_in_luma_v)
        .min(pic.height)
        .saturating_sub(y0 + size_in_luma_v))
        >> vshift;
    let top_right_size = (x0
        .saturating_add(2 * size_in_luma_h)
        .min(pic.width)
        .saturating_sub(x0 + size_in_luma_h))
        >> hshift;

    let mut left = Samples::new(-1, 2 * size as isize);
    let mut top = Samples::new(-1, 2 * size as isize);

    let constrained = pic.pps.constrained_intra_pred_flag != 0;
    if constrained {
        for i in 0..2 * size {
            left.set(i as isize, 128);
            top.set(i as isize, 128);
        }
        top.set(-1, 128);
    }

    if cand_up_left {
        let value = plane_sample(pic, c_idx, x as isize - 1, y as isize - 1);
        left.set(-1, value);
        top.set(-1, value);
    }
    if cand_up && y > 0 {
        for i in 0..size {
            let value = plane_sample(
                pic,
                c_idx,
                x as isize + i as isize,
                y as isize - 1,
            );
            top.set(i as isize, value);
        }
    }
    if cand_up_right && y > 0 {
        for i in 0..size {
            let value = plane_sample(
                pic,
                c_idx,
                x as isize + size as isize + i as isize,
                y as isize - 1,
            );
            top.set(size as isize + i as isize, value);
        }
        let start = size + top_right_size;
        let value = plane_sample(
            pic,
            c_idx,
            x as isize + start as isize - 1,
            y as isize - 1,
        );
        top.fill(start as isize, value, size.saturating_sub(top_right_size));
    }
    if cand_left && x > 0 {
        for i in 0..size {
            let value = plane_sample(pic, c_idx, x as isize - 1, y as isize + i as isize);
            left.set(i as isize, value);
        }
    }
    if cand_bottom_left && x > 0 {
        for i in 0..bottom_left_size {
            let value = plane_sample(
                pic,
                c_idx,
                x as isize - 1,
                y as isize + size as isize + i as isize,
            );
            left.set(size as isize + i as isize, value);
        }
        let start = size + bottom_left_size;
        let value = plane_sample(
            pic,
            c_idx,
            x as isize - 1,
            y as isize + start as isize - 1,
        );
        left.fill(start as isize, value, size.saturating_sub(bottom_left_size));
    }

    // With constrained intra prediction on an all-intra picture every block
    // is intra, so the conditional checks in ffmpeg's IS_INTRA look at
    // decoded (intra) or still-zero (also PF_INTRA) entries and hold. The
    // reference extensions that remain are the direct fills and the
    // top-left substitution.
    if constrained
        && (cand_bottom_left || cand_left || cand_up_left || cand_up || cand_up_right)
    {
        let mut size_max_y = if y0 + ((2 * size) << vshift) < pic.height {
            2 * size
        } else {
            (pic.height - y0) >> vshift
        };
        if !cand_bottom_left {
            size_max_y = if y0 + (size << vshift) < pic.height {
                size
            } else {
                (pic.height - y0) >> vshift
            };
        }
        if !(cand_bottom_left || cand_left || cand_up_left) {
            left.set(-1, top.get(-1));
        }
        left.set(-1, top.get(-1));
        if !cand_left {
            let value = left.get(-1);
            left.fill(0, value, size);
        }
        if !cand_bottom_left {
            let value = left.get(size as isize - 1);
            left.fill(size as isize, value, size);
        }
        if x0 == 0 {
            left.fill(0, 0, size_max_y);
        }
        top.set(-1, left.get(-1));
    }

    // Infer the unavailable samples.
    if !cand_bottom_left {
        if cand_left {
            let value = left.get(size as isize - 1);
            left.fill(size as isize, value, size);
        } else if cand_up_left {
            let value = left.get(-1);
            left.fill(0, value, 2 * size);
            cand_left = true;
        } else if cand_up {
            let value = top.get(0);
            left.set(-1, value);
            left.fill(0, value, 2 * size);
            cand_up_left = true;
            cand_left = true;
        } else if cand_up_right {
            let value = top.get(size as isize);
            top.fill(0, value, size);
            left.set(-1, value);
            left.fill(0, value, 2 * size);
            cand_up = true;
            cand_up_left = true;
            cand_left = true;
        } else {
            left.set(-1, 128);
            let value = left.get(-1);
            top.fill(0, value, 2 * size);
            left.fill(0, value, 2 * size);
        }
    }
    if !cand_left {
        let value = left.get(size as isize);
        left.fill(0, value, size);
    }
    if !cand_up_left {
        let value = left.get(0);
        left.set(-1, value);
    }
    if !cand_up {
        let value = left.get(-1);
        top.fill(0, value, size);
    }
    if !cand_up_right {
        let value = top.get(size as isize - 1);
        top.fill(size as isize, value, size);
    }
    top.set(-1, left.get(-1));

    // Filtering of the reference samples.
    let mut top_ref = top;
    let mut left_ref = left;
    if pic.sps.intra_smoothing_disabled_flag == 0
        && (c_idx == 0 || pic.sps.chroma_format_idc == 3)
        && mode != INTRA_DC
        && size != 4
    {
            let threshold = match log2_size {
                0..=2 => 0,
                3 => 7,
                4 => 1,
                _ => 0,
            };
            let min_dist = (i32::from(mode) - 26)
                .abs()
                .min((i32::from(mode) - 10).abs());
            if min_dist > threshold {
                let bd_threshold = 1i32 << (8 - 5);
                let strong = pic.sps.strong_intra_smoothing_enabled_flag != 0
                    && c_idx == 0
                    && log2_size == 5
                    && (left_ref.get(-1) + top_ref.get(63) - 2 * top_ref.get(31))
                        .abs()
                        < bd_threshold
                    && (left_ref.get(-1) + left_ref.get(63) - 2 * left_ref.get(31))
                        .abs()
                        < bd_threshold;
                if strong {
                    let mut filtered_top = Samples::new(-1, 2 * size as isize);
                    filtered_top.set(-1, top_ref.get(-1));
                    filtered_top.set(63, top_ref.get(63));
                    for i in 0..63 {
                        let value = ((64 - (i + 1)) * top_ref.get(-1)
                            + (i + 1) * top_ref.get(63)
                            + 32)
                            >> 6;
                        filtered_top.set(i as isize, value);
                    }
                    for i in 0..63 {
                        let value = ((64 - (i + 1)) * left_ref.get(-1)
                            + (i + 1) * left_ref.get(63)
                            + 32)
                            >> 6;
                        left_ref.set(i as isize, value);
                    }
                    top_ref = filtered_top;
                } else {
                    let mut filtered_left = Samples::new(-1, 2 * size as isize);
                    let mut filtered_top = Samples::new(-1, 2 * size as isize);
                    let last = 2 * size as isize - 1;
                    filtered_left.set(last, left_ref.get(last));
                    filtered_top.set(last, top_ref.get(last));
                    let mut i = last - 1;
                    while i >= 0 {
                        filtered_left.set(
                            i,
                            (left_ref.get(i + 1)
                                + 2 * left_ref.get(i)
                                + left_ref.get(i - 1)
                                + 2)
                                >> 2,
                        );
                        i -= 1;
                    }
                    let corner = (left_ref.get(0)
                        + 2 * left_ref.get(-1)
                        + top_ref.get(0)
                        + 2)
                        >> 2;
                    filtered_left.set(-1, corner);
                    filtered_top.set(-1, corner);
                    let mut i = last - 1;
                    while i >= 0 {
                        filtered_top.set(
                            i,
                            (top_ref.get(i + 1)
                                + 2 * top_ref.get(i)
                                + top_ref.get(i - 1)
                                + 2)
                                >> 2,
                        );
                        i -= 1;
                    }
                    left_ref = filtered_left;
                    top_ref = filtered_top;
                }
            }
    }

    match mode {
        INTRA_PLANAR => {
            let size_i = size as i32;
            for row in 0..size {
                for col in 0..size {
                    let value = ((size_i - 1 - col as i32)
                        * left_ref.get(row as isize)
                        + (col as i32 + 1) * top_ref.get(size as isize)
                        + (size_i - 1 - row as i32) * top_ref.get(col as isize)
                        + (row as i32 + 1) * left_ref.get(size as isize)
                        + size_i)
                        >> (log2_size + 1);
                    put_sample(
                        pic,
                        c_idx,
                        x as isize + col as isize,
                        y as isize + row as isize,
                        value,
                    );
                }
            }
        }
        INTRA_DC => {
            let mut dc = size as i32;
            for i in 0..size {
                dc += left_ref.get(i as isize) + top_ref.get(i as isize);
            }
            dc >>= log2_size + 1;
            for row in 0..size {
                for col in 0..size {
                    put_sample(
                        pic,
                        c_idx,
                        x as isize + col as isize,
                        y as isize + row as isize,
                        dc,
                    );
                }
            }
            if c_idx == 0 && size < 32 {
                put_sample(
                    pic,
                    c_idx,
                    x as isize,
                    y as isize,
                    (left_ref.get(0) + 2 * dc + top_ref.get(0) + 2) >> 2,
                );
                for col in 1..size {
                    put_sample(
                        pic,
                        c_idx,
                        x as isize + col as isize,
                        y as isize,
                        (top_ref.get(col as isize) + 3 * dc + 2) >> 2,
                    );
                }
                for row in 1..size {
                    put_sample(
                        pic,
                        c_idx,
                        x as isize,
                        y as isize + row as isize,
                        (left_ref.get(row as isize) + 3 * dc + 2) >> 2,
                    );
                }
            }
        }
        _ => {
            let angle = INTRA_PRED_ANGLE
                .get((mode - 2) as usize)
                .copied()
                .unwrap_or(0);
            let last = (size as i32 * angle) >> 5;
            let mut ref_tmp = Samples::new(-(size as isize) - 4, 2 * size as isize + 4);
            let use_tmp;
            if mode >= 18 {
                let mut need_tmp = false;
                if angle < 0 && last < -1 {
                    for col in 0..=size {
                        ref_tmp.set(col as isize, top_ref.get(col as isize - 1));
                    }
                    for col in last..=-1 {
                        let inv = INV_ANGLE
                            .get((mode - 11) as usize)
                            .copied()
                            .unwrap_or(0);
                        let index = -1 + ((col * inv + 128) >> 8);
                        ref_tmp.set(col as isize, left_ref.get(index as isize));
                    }
                    need_tmp = true;
                }
                use_tmp = need_tmp;
                let ref_at = |k: isize| -> i32 {
                    if use_tmp {
                        ref_tmp.get(k)
                    } else {
                        top_ref.get(k - 1)
                    }
                };
                for row in 0..size {
                    let idx = ((row as i32 + 1) * angle) >> 5;
                    let fact = ((row as i32 + 1) * angle) & 31;
                    for col in 0..size {
                        let value = if fact != 0 {
                            ((32 - fact) * ref_at(col as isize + idx as isize + 1)
                                + fact * ref_at(col as isize + idx as isize + 2)
                                + 16)
                                >> 5
                        } else {
                            ref_at(col as isize + idx as isize + 1)
                        };
                        put_sample(
                            pic,
                            c_idx,
                            x as isize + col as isize,
                            y as isize + row as isize,
                            value,
                        );
                    }
                }
                if mode == 26 && c_idx == 0 && size < 32 {
                    for row in 0..size {
                        let value = top_ref.get(0)
                            + ((left_ref.get(row as isize) - left_ref.get(-1)) >> 1);
                        put_sample(
                            pic,
                            c_idx,
                            x as isize,
                            y as isize + row as isize,
                            value,
                        );
                    }
                }
            } else {
                let mut need_tmp = false;
                if angle < 0 && last < -1 {
                    for col in 0..=size {
                        ref_tmp.set(col as isize, left_ref.get(col as isize - 1));
                    }
                    for col in last..=-1 {
                        let inv = INV_ANGLE
                            .get((mode - 11) as usize)
                            .copied()
                            .unwrap_or(0);
                        let index = -1 + ((col * inv + 128) >> 8);
                        ref_tmp.set(col as isize, top_ref.get(index as isize));
                    }
                    need_tmp = true;
                }
                use_tmp = need_tmp;
                let ref_at = |k: isize| -> i32 {
                    if use_tmp {
                        ref_tmp.get(k)
                    } else {
                        left_ref.get(k - 1)
                    }
                };
                for col in 0..size {
                    let idx = ((col as i32 + 1) * angle) >> 5;
                    let fact = ((col as i32 + 1) * angle) & 31;
                    for row in 0..size {
                        let value = if fact != 0 {
                            ((32 - fact) * ref_at(row as isize + idx as isize + 1)
                                + fact * ref_at(row as isize + idx as isize + 2)
                                + 16)
                                >> 5
                        } else {
                            ref_at(row as isize + idx as isize + 1)
                        };
                        put_sample(
                            pic,
                            c_idx,
                            x as isize + col as isize,
                            y as isize + row as isize,
                            value,
                        );
                    }
                }
                if mode == 10 && c_idx == 0 && size < 32 {
                    for col in 0..size {
                        let value = left_ref.get(0)
                            + ((top_ref.get(col as isize) - top_ref.get(-1)) >> 1);
                        put_sample(
                            pic,
                            c_idx,
                            x as isize + col as isize,
                            y as isize,
                            value,
                        );
                    }
                }
            }
        }
    }

}
