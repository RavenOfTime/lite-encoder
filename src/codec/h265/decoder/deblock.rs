//! H.265 deblocking filter (spec 8.7.2.5), following ffmpeg's `filter.c`
//! and `h26x/h2656_deblock_template.c`.

use super::picture::PictureState;

/// `tctable`, spec table 8-12 (ffmpeg's `tctable`).
const TCTABLE: [i32; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4,
    4, 4, 5, 5, 6, 6, 7, 8, 9, 10, 11, 13,
    14, 16, 18, 20, 22, 24,
];

/// `beta`, spec table 8-13 (ffmpeg's `betatable`).
const BETATABLE: [i32; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7, 8, 9, 10, 11, 12,
    13, 14, 15, 16, 17, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42,
    44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
];

#[inline]
fn clip(value: i32, low: i32, high: i32) -> i32 {
    value.clamp(low, high)
}

#[inline]
fn clip_pixel(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

fn get_qpy(pic: &PictureState, x: usize, y: usize) -> i32 {
    let x_cb = x >> pic.log2_min_cb;
    let y_cb = y >> pic.log2_min_cb;
    if x_cb >= pic.min_cb_width || y_cb >= pic.min_cb_height {
        return 0;
    }
    i32::from(pic.qp_y_tab[y_cb * pic.min_cb_width + x_cb])
}

fn tc_calc(qp: i32, bs: u8, tc_offset: i32) -> i32 {
    let index = clip(
        qp + 2 * (i32::from(bs) - 1) + (tc_offset & !1),
        0,
        53,
    );
    TCTABLE[index as usize]
}

fn chroma_tc(
    pic: &PictureState,
    qp_y: i32,
    c_idx: usize,
    tc_offset: i32,
) -> i32 {
    let offset = if c_idx == 1 {
        i32::from(pic.pps.pps_cb_qp_offset)
    } else {
        i32::from(pic.pps.pps_cr_qp_offset)
    };
    let qp_i = clip(qp_y + offset, 0, 57);
    let qp;
    if pic.sps.chroma_format_idc == 1 {
        if qp_i < 30 {
            qp = qp_i;
        } else if qp_i > 43 {
            qp = qp_i - 6;
        } else {
            const QP_C: [i32; 14] = [
                29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37,
            ];
            qp = QP_C[(qp_i - 30) as usize];
        }
    } else {
        qp = clip(qp_i, 0, 51);
    }
    let index = clip(qp + 2 + tc_offset, 0, 53);
    TCTABLE[index as usize]
}

fn get_pcm(pic: &PictureState, x: isize, y: isize) -> u8 {
    if x < 0 || y < 0 {
        return 2;
    }
    let x_pu = (x as usize) >> pic.log2_min_pu;
    let y_pu = (y as usize) >> pic.log2_min_pu;
    if x_pu >= pic.min_pu_width || y_pu >= pic.min_pu_height {
        return 2;
    }
    u8::from(pic.is_pcm[y_pu * pic.min_pu_width + x_pu] != 0)
}

/// Strong luma filter over one 4-sample line group across an edge.
fn luma_strong(
    plane: &mut [u8],
    pix: isize,
    xstride: isize,
    ystride: isize,
    tc: i32,
    no_p: u8,
    no_q: u8,
) {
    let tc = tc * 2;
    for d in 0..4isize {
        let cur = pix + d * ystride;
        let at = |offset: isize| -> i32 {
            plane[(cur + offset) as usize] as i32
        };
        let p3 = at(-4 * xstride);
        let p2 = at(-3 * xstride);
        let p1 = at(-2 * xstride);
        let p0 = at(-xstride);
        let q0 = at(0);
        let q1 = at(xstride);
        let q2 = at(2 * xstride);
        let q3 = at(3 * xstride);
        if no_p == 0 {
            plane[(cur - xstride) as usize] = clip_pixel(
                p0 + clip(
                    ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) - p0,
                    -tc,
                    tc,
                ),
            );
            plane[(cur - 2 * xstride) as usize] = clip_pixel(
                p1 + clip(
                    ((p2 + p1 + p0 + q0 + 2) >> 2) - p1,
                    -tc,
                    tc,
                ),
            );
            plane[(cur - 3 * xstride) as usize] = clip_pixel(
                p2 + clip(
                    ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) - p2,
                    -tc,
                    tc,
                ),
            );
        }
        if no_q == 0 {
            plane[cur as usize] = clip_pixel(
                q0 + clip(
                    ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) - q0,
                    -tc,
                    tc,
                ),
            );
            plane[(cur + xstride) as usize] = clip_pixel(
                q1 + clip(
                    ((p0 + q0 + q1 + q2 + 2) >> 2) - q1,
                    -tc,
                    tc,
                ),
            );
            plane[(cur + 2 * xstride) as usize] = clip_pixel(
                q2 + clip(
                    ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) - q2,
                    -tc,
                    tc,
                ),
            );
        }
    }
}

/// Weak luma filter over one 4-sample line group.
#[allow(clippy::too_many_arguments)]
fn luma_weak(
    plane: &mut [u8],
    pix: isize,
    xstride: isize,
    ystride: isize,
    tc: i32,
    no_p: u8,
    no_q: u8,
    nd_p: i32,
    nd_q: i32,
) {
    let tc_2 = tc >> 1;
    for d in 0..4isize {
        let cur = pix + d * ystride;
        let at = |offset: isize| -> i32 {
            plane[(cur + offset) as usize] as i32
        };
        let p2 = at(-3 * xstride);
        let p1 = at(-2 * xstride);
        let p0 = at(-xstride);
        let q0 = at(0);
        let q1 = at(xstride);
        let q2 = at(2 * xstride);
        let mut delta0 = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
        if delta0.abs() < 10 * tc {
            delta0 = clip(delta0, -tc, tc);
            if no_p == 0 {
                plane[(cur - xstride) as usize] = clip_pixel(p0 + delta0);
            }
            if no_q == 0 {
                plane[cur as usize] = clip_pixel(q0 - delta0);
            }
            if no_p == 0 && nd_p > 1 {
                let deltap1 = clip(
                    (((p2 + p0 + 1) >> 1) - p1 + delta0) >> 1,
                    -tc_2,
                    tc_2,
                );
                plane[(cur - 2 * xstride) as usize] =
                    clip_pixel(p1 + deltap1);
            }
            if no_q == 0 && nd_q > 1 {
                let deltaq1 = clip(
                    (((q2 + q0 + 1) >> 1) - q1 - delta0) >> 1,
                    -tc_2,
                    tc_2,
                );
                plane[(cur + xstride) as usize] =
                    clip_pixel(q1 + deltaq1);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn luma_filter(
    plane: &mut [u8],
    pix: isize,
    xstride: isize,
    ystride: isize,
    beta: i32,
    tc: [i32; 2],
    no_p: [u8; 2],
    no_q: [u8; 2],
) {
    for j in 0..2isize {
        let cur = pix + j * 4 * ystride;
        let at = |offset: isize| -> i32 {
            plane[(cur + offset) as usize] as i32
        };
        let dp0 = (at(-3 * xstride) - 2 * at(-2 * xstride) + at(-xstride)).abs();
        let dq0 = (at(2 * xstride) - 2 * at(xstride) + at(0)).abs();
        let dp3 = (at(-3 * xstride + 3 * ystride)
            - 2 * at(-2 * xstride + 3 * ystride)
            + at(-xstride + 3 * ystride))
            .abs();
        let dq3 = (at(2 * xstride + 3 * ystride)
            - 2 * at(xstride + 3 * ystride)
            + at(3 * ystride))
            .abs();
        let d0 = dp0 + dq0;
        let d3 = dp3 + dq3;
        let tc_j = tc[j as usize];
        if d0 + d3 < beta {
            let beta_3 = beta >> 3;
            let beta_2 = beta >> 2;
            let tc25 = (tc_j * 5 + 1) >> 1;
            let strong = (at(-4 * xstride) - at(-xstride)).abs()
                + (at(3 * xstride) - at(0)).abs()
                < beta_3
                && (at(-xstride) - at(0)).abs() < tc25
                && (at(-4 * xstride + 3 * ystride)
                    - at(-xstride + 3 * ystride))
                .abs()
                    + (at(3 * xstride + 3 * ystride) - at(3 * ystride)).abs()
                    < beta_3
                && (at(-xstride + 3 * ystride) - at(3 * ystride)).abs() < tc25
                && (d0 << 1) < beta_2
                && (d3 << 1) < beta_2;
            if strong {
                luma_strong(
                    plane,
                    cur,
                    xstride,
                    ystride,
                    tc_j,
                    no_p[j as usize],
                    no_q[j as usize],
                );
            } else {
                let mut nd_p = 1;
                let mut nd_q = 1;
                if dp0 + dp3 < ((beta + (beta >> 1)) >> 3) {
                    nd_p = 2;
                }
                if dq0 + dq3 < ((beta + (beta >> 1)) >> 3) {
                    nd_q = 2;
                }
                luma_weak(
                    plane,
                    cur,
                    xstride,
                    ystride,
                    tc_j,
                    no_p[j as usize],
                    no_q[j as usize],
                    nd_p,
                    nd_q,
                );
            }
        }
    }
}

fn chroma_filter(
    plane: &mut [u8],
    pix: isize,
    xstride: isize,
    ystride: isize,
    tc: [i32; 2],
    no_p: [u8; 2],
    no_q: [u8; 2],
) {
    for j in 0..2isize {
        let tc_j = tc[j as usize];
        if tc_j <= 0 {
            continue;
        }
        let cur_base = pix + j * 4 * ystride;
        for d in 0..4isize {
            let cur = cur_base + d * ystride;
            let at = |offset: isize| -> i32 {
                plane[(cur + offset) as usize] as i32
            };
            let p1 = at(-2 * xstride);
            let p0 = at(-xstride);
            let q0 = at(0);
            let q1 = at(xstride);
            let delta0 = clip(
                (((q0 - p0) * 4) + p1 - q1 + 4) >> 3,
                -tc_j,
                tc_j,
            );
            if no_p[j as usize] == 0 {
                plane[(cur - xstride) as usize] = clip_pixel(p0 + delta0);
            }
            if no_q[j as usize] == 0 {
                plane[cur as usize] = clip_pixel(q0 - delta0);
            }
        }
    }
}

/// Filter one CTB exactly as ffmpeg's `deblocking_filter_CTB`: luma
/// vertical then horizontal edges, then chroma vertical and horizontal edges,
/// with the current and left CTB's deblocking offsets.
pub(crate) fn deblock_ctb(pic: &mut PictureState, x0: usize, y0: usize) {
    let width = pic.width;
    let height = pic.height;
    let ctb_size = pic.ctb_size;
    let log2_ctb = pic.log2_ctb;
    let ctb_width = pic.ctb_width;
    let pcmf = (pic.sps.pcm_enabled_flag != 0
        && pic.sps.pcm_loop_filter_disabled_flag != 0)
        || pic.pps.transquant_bypass_enabled_flag != 0;

    let ctb = (x0 >> log2_ctb) + (y0 >> log2_ctb) * ctb_width;
    let cur_tc = i32::from(pic.deblock_tc[ctb]);
    let cur_beta = i32::from(pic.deblock_beta[ctb]);
    let (left_tc, left_beta) = if x0 > 0 && ctb > 0 {
        (
            i32::from(pic.deblock_tc[ctb - 1]),
            i32::from(pic.deblock_beta[ctb - 1]),
        )
    } else {
        (0, 0)
    };
    let x_end = (x0 + ctb_size).min(width);
    let y_end = (y0 + ctb_size).min(height);
    let x_end2 = if x_end != width { x_end.saturating_sub(8) } else { x_end };

    // Luma: for each 8-row band, vertical edges then horizontal edges.
    let mut y = y0;
    while y < y_end {
        let mut x = if x0 > 0 { x0 } else { 8 };
        while x < x_end {
            let bs0 = pic.vertical_bs[pic.bs_index(x, y)];
            let bs1 = pic.vertical_bs[pic.bs_index(x, y + 4)];
            if bs0 != 0 || bs1 != 0 {
                let qp = (get_qpy(pic, x - 1, y) + get_qpy(pic, x, y) + 1) >> 1;
                let beta = BETATABLE[clip(qp + cur_beta, 0, 51) as usize];
                let tc = [
                    if bs0 != 0 { tc_calc(qp, bs0, cur_tc) } else { 0 },
                    if bs1 != 0 { tc_calc(qp, bs1, cur_tc) } else { 0 },
                ];
                let no_p = if pcmf {
                    [
                        get_pcm(pic, x as isize - 1, y as isize),
                        get_pcm(pic, x as isize - 1, y as isize + 4),
                    ]
                } else {
                    [0, 0]
                };
                let no_q = if pcmf {
                    [
                        get_pcm(pic, x as isize, y as isize),
                        get_pcm(pic, x as isize, y as isize + 4),
                    ]
                } else {
                    [0, 0]
                };
                let stride = pic.strides[0];
                let base = (y * stride + x) as isize;
                luma_filter(
                    &mut pic.planes[0],
                    base,
                    1,
                    stride as isize,
                    beta,
                    tc,
                    no_p,
                    no_q,
                );
            }
            x += 8;
        }
        if y == 0 {
            y += 8;
            continue;
        }
        let mut x = if x0 > 0 { x0.saturating_sub(8) } else { 0 };
        while x < x_end2 {
            let bs0 = pic.horizontal_bs[pic.bs_index(x, y)];
            let bs1 = pic.horizontal_bs[pic.bs_index(x + 4, y)];
            if bs0 != 0 || bs1 != 0 {
                let qp = (get_qpy(pic, x, y - 1) + get_qpy(pic, x, y) + 1) >> 1;
                let tc_offset = if x >= x0 { cur_tc } else { left_tc };
                let beta_offset = if x >= x0 { cur_beta } else { left_beta };
                let beta = BETATABLE[clip(qp + beta_offset, 0, 51) as usize];
                let tc = [
                    if bs0 != 0 { tc_calc(qp, bs0, tc_offset) } else { 0 },
                    if bs1 != 0 { tc_calc(qp, bs1, tc_offset) } else { 0 },
                ];
                let no_p = if pcmf {
                    [
                        get_pcm(pic, x as isize, y as isize - 1),
                        get_pcm(pic, x as isize + 4, y as isize - 1),
                    ]
                } else {
                    [0, 0]
                };
                let no_q = if pcmf {
                    [
                        get_pcm(pic, x as isize, y as isize),
                        get_pcm(pic, x as isize + 4, y as isize),
                    ]
                } else {
                    [0, 0]
                };
                let stride = pic.strides[0];
                let base = (y * stride + x) as isize;
                luma_filter(
                    &mut pic.planes[0],
                    base,
                    stride as isize,
                    1,
                    beta,
                    tc,
                    no_p,
                    no_q,
                );
            }
            x += 8;
        }
        y += 8;
    }

    // Chroma.
    for chroma in 1..=2usize {
        let hshift = pic.hshift(chroma);
        let vshift = pic.vshift(chroma);
        let h = 1usize << hshift;
        let v = 1usize << vshift;
        let stride = pic.strides[chroma];
        let mut y = y0;
        while y < y_end {
            let mut x = if x0 > 0 { x0 } else { 8 * h };
            while x < x_end {
                let bs0 = pic.vertical_bs[pic.bs_index(x, y)];
                let bs1 = pic.vertical_bs[pic.bs_index(x, y + 4 * v)];
                if bs0 == 2 || bs1 == 2 {
                    let qp0 = (get_qpy(pic, x - 1, y) + get_qpy(pic, x, y) + 1) >> 1;
                    let qp1 = (get_qpy(pic, x - 1, y + 4 * v)
                        + get_qpy(pic, x, y + 4 * v)
                        + 1)
                        >> 1;
                    let c_tc = [
                        if bs0 == 2 {
                            chroma_tc(pic, qp0, chroma, cur_tc)
                        } else {
                            0
                        },
                        if bs1 == 2 {
                            chroma_tc(pic, qp1, chroma, cur_tc)
                        } else {
                            0
                        },
                    ];
                    let no_p = [
                        get_pcm(pic, x as isize - 1, y as isize),
                        get_pcm(pic, x as isize - 1, y as isize + 4 * v as isize),
                    ];
                    let no_q = [
                        get_pcm(pic, x as isize, y as isize),
                        get_pcm(pic, x as isize, y as isize + 4 * v as isize),
                    ];
                    let base = ((y >> vshift) * stride + (x >> hshift)) as isize;
                    chroma_filter(
                        &mut pic.planes[chroma],
                        base,
                        1,
                        stride as isize,
                        c_tc,
                        no_p,
                        no_q,
                    );
                }
                x += 8 * h;
            }
            if y == 0 {
                y += 8 * v;
                continue;
            }
            let tc_offset = if x0 > 0 { left_tc } else { cur_tc };
            let x_end2 = if x_end != width {
                x_end.saturating_sub(8 * h)
            } else {
                x_end
            };
            let mut x = if x0 > 0 { x0.saturating_sub(8 * h) } else { 0 };
            while x < x_end2 {
                let bs0 = pic.horizontal_bs[pic.bs_index(x, y)];
                let bs1 = pic.horizontal_bs[pic.bs_index(x + 4 * h, y)];
                if bs0 == 2 || bs1 == 2 {
                    let qp0 = if bs0 == 2 {
                        (get_qpy(pic, x, y - 1) + get_qpy(pic, x, y) + 1) >> 1
                    } else {
                        0
                    };
                    let qp1 = if bs1 == 2 {
                        (get_qpy(pic, x + 4 * h, y - 1)
                            + get_qpy(pic, x + 4 * h, y)
                            + 1)
                            >> 1
                    } else {
                        0
                    };
                    let c_tc = [
                        if bs0 == 2 {
                            chroma_tc(pic, qp0, chroma, tc_offset)
                        } else {
                            0
                        },
                        if bs1 == 2 {
                            chroma_tc(pic, qp1, chroma, cur_tc)
                        } else {
                            0
                        },
                    ];
                    let no_p = [
                        get_pcm(pic, x as isize, y as isize - 1),
                        get_pcm(pic, x as isize + 4 * h as isize, y as isize - 1),
                    ];
                    let no_q = [
                        get_pcm(pic, x as isize, y as isize),
                        get_pcm(pic, x as isize + 4 * h as isize, y as isize),
                    ];
                    let base = ((y >> vshift) * stride + (x >> hshift)) as isize;
                    chroma_filter(
                        &mut pic.planes[chroma],
                        base,
                        stride as isize,
                        1,
                        c_tc,
                        no_p,
                        no_q,
                    );
                }
                x += 8 * h;
            }
            y += 8 * v;
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h265::params::{Pps, Sps};

    fn picture(pps: Pps) -> PictureState {
        let sps = Sps {
            chroma_format_idc: 1,
            pic_width_in_luma_samples: 64,
            pic_height_in_luma_samples: 64,
            ..Sps::default()
        };
        PictureState::new(sps, pps).unwrap()
    }

    #[test]
    fn chroma_deblock_tc_maps_qp_above_43() {
        let pic = picture(Pps::default());
        // qp_i 29 is its own chroma QP: tctable[29 + 2] = 3.
        assert_eq!(chroma_tc(&pic, 29, 1, 0), 3);
        // qp_i 43 goes through table 8-10 to 37: tctable[37 + 2] = 5.
        assert_eq!(chroma_tc(&pic, 43, 1, 0), 5);
        // qp_i 50 is 6 lower, 44: tctable[44 + 2] = 11.
        assert_eq!(chroma_tc(&pic, 50, 1, 0), 11);
        assert_eq!(chroma_tc(&pic, 50, 2, 0), 11);
        // The slice tc offset moves the table index.
        assert_eq!(chroma_tc(&pic, 50, 1, 2), 14);

        // The PPS's own cb offset shifts qp_i: 47 + 3 = 50.
        let pic = picture(Pps {
            pps_cb_qp_offset: 3,
            ..Pps::default()
        });
        assert_eq!(chroma_tc(&pic, 47, 1, 0), 11);
        // Cr has no offset of its own: qp_i 47 maps to 41, tctable[43] = 8.
        assert_eq!(chroma_tc(&pic, 47, 2, 0), 8);
    }
}
