//! H.265 inverse transforms and dequantisation for 8-bit blocks
//! (spec 8.6.2 to 8.6.4), following ffmpeg's `dsp_template.c`.

use super::tables::TRANSFORM;

#[inline]
fn clip_i16(value: i32) -> i16 {
    value.clamp(-32768, 32767) as i16
}

/// The 4-point inverse transform at the bottom of the even/odd recursion
/// (ffmpeg's `TR_4`).
fn tr4(v: [i32; 4]) -> [i32; 4] {
    let e0 = 64 * v[0] + 64 * v[2];
    let e1 = 64 * v[0] - 64 * v[2];
    let o0 = 83 * v[1] + 36 * v[3];
    let o1 = 36 * v[1] - 83 * v[3];
    [e0 + o0, e1 + o1, e1 - o1, e0 - o0]
}

fn tr8(v: &[i32; 8], end: i32) -> [i32; 8] {
    let mut odd = [0i32; 4];
    let mut j = 1i32;
    while j < end.min(8) {
        for i in 0..4 {
            odd[i] += i32::from(TRANSFORM[4 * j as usize][i]) * v[j as usize];
        }
        j += 2;
    }
    let even = tr4([v[0], v[2], v[4], v[6]]);
    let mut out = [0i32; 8];
    for i in 0..4 {
        out[i] = even[i] + odd[i];
        out[7 - i] = even[i] - odd[i];
    }
    out
}

fn tr16(v: &[i32; 16], end: i32) -> [i32; 16] {
    let mut odd = [0i32; 8];
    let mut j = 1i32;
    while j < end.min(16) {
        for i in 0..8 {
            odd[i] += i32::from(TRANSFORM[2 * j as usize][i]) * v[j as usize];
        }
        j += 2;
    }
    let mut even_in = [0i32; 8];
    for i in 0..8 {
        even_in[i] = v[2 * i];
    }
    let even = tr8(&even_in, 8);
    let mut out = [0i32; 16];
    for i in 0..8 {
        out[i] = even[i] + odd[i];
        out[15 - i] = even[i] - odd[i];
    }
    out
}

fn tr32(v: &[i32; 32], end: i32) -> [i32; 32] {
    let mut odd = [0i32; 16];
    let mut j = 1i32;
    while j < end.min(32) {
        for i in 0..16 {
            odd[i] += i32::from(TRANSFORM[j as usize][i]) * v[j as usize];
        }
        j += 2;
    }
    let mut even_in = [0i32; 16];
    for i in 0..16 {
        even_in[i] = v[2 * i];
    }
    let even = tr16(&even_in, end / 2);
    let mut out = [0i32; 32];
    for i in 0..16 {
        out[i] = even[i] + odd[i];
        out[31 - i] = even[i] - odd[i];
    }
    out
}

/// Inverse DCT of a 4x4, 8x8, 16x16 or 32x32 block, with `col_limit`
/// limiting the nonzero columns and rows the transform multiplies.
pub fn idct(coeffs: &mut [i16], log2_size: u32, col_limit: usize) {
    let size = 1usize << log2_size;
    if size > 32 || coeffs.len() < size * size {
        return;
    }
    let apply_row = |values: &[i16], end: i32| -> Vec<i32> {
        let mut input = [0i32; 32];
        for (i, &value) in values.iter().enumerate().take(32) {
            input[i] = i32::from(value);
        }
        match size {
            4 => tr4([input[0], input[1], input[2], input[3]]).to_vec(),
            8 => tr8(&input[..8].try_into().unwrap(), end).to_vec(),
            16 => tr16(&input[..16].try_into().unwrap(), end).to_vec(),
            _ => tr32(&input[..32].try_into().unwrap(), end).to_vec(),
        }
    };

    // First pass: columns, with the fixed-point shift of 7.
    let mut limit2 = (col_limit as i32 + 4).min(size as i32);
    for column in 0..size {
        let mut column_in = [0i16; 32];
        for row in 0..size {
            column_in[row] = coeffs[row * size + column];
        }
        let output = apply_row(&column_in[..size], limit2);
        for (row, &value) in output.iter().enumerate() {
            coeffs[row * size + column] = clip_i16((value + 64) >> 7);
        }
        if limit2 < size as i32 && column % 4 == 0 && column != 0 {
            limit2 -= 4;
        }
    }

    // Second pass: rows, with the shift 20 - bit depth (12 for 8-bit).
    let limit = (col_limit as i32).min(size as i32);
    for row in 0..size {
        let row_start = row * size;
        let values: Vec<i16> = coeffs[row_start..row_start + size].to_vec();
        let output = apply_row(&values, limit);
        for (column, &value) in output.iter().enumerate() {
            coeffs[row_start + column] = clip_i16((value + 2048) >> 12);
        }
    }
}

/// Inverse transform when only the DC coefficient can be nonzero.
pub fn idct_dc(coeffs: &mut [i16], log2_size: u32) {
    let size = 1usize << log2_size;
    if size > 32 || coeffs.len() < size * size {
        return;
    }
    let coeff = (((i32::from(coeffs[0]) + 1) >> 1) + 32) >> 6;
    coeffs[..size * size].fill(coeff as i16);
}

/// The 4x4 inverse DST used for intra luma blocks (spec 8.6.4.2).
pub fn transform_4x4_luma(coeffs: &mut [i16]) {
    if coeffs.len() < 16 {
        return;
    }
    fn pass(values: &[i16; 4]) -> [i32; 4] {
        let s0 = i32::from(values[0]);
        let s1 = i32::from(values[1]);
        let s2 = i32::from(values[2]);
        let s3 = i32::from(values[3]);
        let c0 = s0 + s2;
        let c1 = s2 + s3;
        let c2 = s0 - s3;
        let c3 = 74 * s1;
        [
            29 * c0 + 55 * c1 + c3,
            55 * c2 - 29 * c1 + c3,
            74 * (s0 - s2 + s3),
            55 * c0 + 29 * c2 - c3,
        ]
    }
    // Columns: gather the four samples of each column.
    for column in 0..4 {
        let values = [
            coeffs[column],
            coeffs[4 + column],
            coeffs[8 + column],
            coeffs[12 + column],
        ];
        let output = pass(&values);
        for row in 0..4 {
            coeffs[row * 4 + column] = clip_i16((output[row] + 64) >> 7);
        }
    }
    // Rows: second pass with shift 20 - bit depth = 12.
    for row in 0..4 {
        let start = row * 4;
        let values = [
            coeffs[start],
            coeffs[start + 1],
            coeffs[start + 2],
            coeffs[start + 3],
        ];
        let output = pass(&values);
        for column in 0..4 {
            coeffs[start + column] = clip_i16((output[column] + 2048) >> 12);
        }
    }
}

/// The extra shift applied to a transform-skip block in place of the
/// inverse transform (ffmpeg's `dequant`).
pub fn dequant_skip(coeffs: &mut [i16], log2_size: u32) {
    let shift = 15i32 - 8 - log2_size as i32;
    if shift > 0 {
        let add = 1i32 << (shift - 1);
        for value in coeffs.iter_mut() {
            *value = ((i32::from(*value) + add) >> shift) as i16;
        }
    }
}
