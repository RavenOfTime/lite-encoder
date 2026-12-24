//! The inverse transforms as the spec writes them (8.7.1 and 8.7.2), for the
//! tests of `transform` to compare against. The DCT and the 8 and 16 point
//! ADST are lists of the butterfly steps the spec describes, and such a list
//! is run for each row and column. Values in T are kept as `i32` and the
//! products as `i64`.

use std::sync::OnceLock;

use super::tables::{
    ADST_ADST, ADST_DCT, COS64_LOOKUP, DCT_ADST, DCT_DCT, SINPI_1_9, SINPI_2_9, SINPI_3_9, SINPI_4_9,
};

/// cos64( angle ), spec 8.7.1.1.
fn cos64(angle: i32) -> i64 {
    let angle2 = (angle & 127) as usize;
    i64::from(match angle2 {
        0..=32 => COS64_LOOKUP[angle2],
        33..=64 => -COS64_LOOKUP[64 - angle2],
        65..=96 => -COS64_LOOKUP[angle2 - 64],
        _ => COS64_LOOKUP[128 - angle2],
    })
}

/// sin64( angle ) = cos64( angle - 32 ).
fn sin64(angle: i32) -> i64 {
    cos64(angle - 32)
}

fn round2(x: i64, n: u32) -> i64 {
    (x + (1 << (n - 1))) >> n
}

/// brev( numBits, x ), spec 8.7.1.1.
fn brev(num_bits: u32, x: usize) -> usize {
    let mut t = 0;
    for i in 0..num_bits {
        let bit = (x >> i) & 1;
        t += bit << (num_bits - 1 - i);
    }
    t
}

/// One step of a 1D transform.
#[derive(Clone, Copy, Debug)]
enum Op {
    /// B( a, b, angle, flip ).
    B(u8, u8, i32, bool),
    /// H( a, b, flip ).
    H(u8, u8, bool),
    /// SB( a, b, angle, flip ).
    Sb(u8, u8, i32, bool),
    /// SH( a, b ).
    Sh(u8, u8),
}

fn b(ops: &mut Vec<Op>, a: usize, b: usize, angle: i32, flip: bool) {
    ops.push(Op::B(a as u8, b as u8, angle, flip));
}

fn h(ops: &mut Vec<Op>, a: usize, b: usize, flip: bool) {
    ops.push(Op::H(a as u8, b as u8, flip));
}

/// The inverse DCT process of 8.7.1.3 for length `1 << n`.
fn dct_ops(n: u32, ops: &mut Vec<Op>) {
    let n0 = 1usize << n;
    let n1 = n0 >> 1;
    let n2 = n0 >> 2;
    let n3 = n0 >> 3;
    let ni = n as usize;
    // Step 1.
    if n == 2 {
        b(ops, 0, 1, 16, true);
    } else {
        dct_ops(n - 1, ops);
    }
    // Step 2.
    for i in 0..n2 {
        b(ops, n1 + i, n0 - 1 - i, 32 - brev(5, n1 + i) as i32, false);
    }
    // Step 3.
    if n >= 3 {
        for i in 0..n3 {
            for j in 0..2 {
                h(ops, n1 + 4 * i + 2 * j, n1 + 1 + 4 * i + 2 * j, j == 1);
            }
        }
    }
    // Step 4.
    if n == 5 {
        for i in 0..2 {
            for j in 0..2 {
                b(
                    ops,
                    n0 - ni + 3 - n2 * j - 4 * i,
                    n1 + ni - 4 + n2 * j + 4 * i,
                    28 - 16 * i as i32 + 56 * j as i32,
                    true,
                );
            }
        }
        for i in 0..2 {
            for j in 0..4 {
                h(ops, n1 + n3 * j + i, n1 + n2 - 5 + n3 * j - i, j & 1 == 1);
            }
        }
    }
    // Step 5.
    if n >= 4 {
        let last_i = usize::from(n == 5);
        for i in 0..=last_i {
            for j in 0..2 {
                b(ops, n0 - ni + 2 - i - n2 * j, n1 + ni - 3 + i + n2 * j, 24 + 48 * j as i32, true);
            }
        }
        for i in 0..=(2 * ni - 7) {
            for j in 0..2 {
                h(ops, n1 + n2 * j + i, n1 + n2 - 1 + n2 * j - i, j & 1 == 1);
            }
        }
    }
    // Step 6.
    if n >= 3 {
        for i in 0..n3 {
            b(ops, n0 - n3 - 1 - i, n1 + n3 + i, 16, true);
        }
    }
    // Step 7.
    for i in 0..n1 {
        h(ops, i, n0 - 1 - i, false);
    }
}

/// Steps 2 to 7 of the inverse ADST8 process (8.7.1.7).
fn adst8_ops() -> Vec<Op> {
    let mut ops = Vec::new();
    for i in 0..4 {
        ops.push(Op::Sb((2 * i) as u8, (1 + 2 * i) as u8, 30 - 8 * i, true));
    }
    for i in 0..4u8 {
        ops.push(Op::Sh(i, 4 + i));
    }
    for i in 0..2 {
        ops.push(Op::Sb((4 + 3 * i) as u8, (5 + i) as u8, 24 - 16 * i, true));
    }
    for i in 0..2u8 {
        ops.push(Op::Sh(4 + i, 6 + i));
    }
    for i in 0..2 {
        h(&mut ops, i, 2 + i, false);
    }
    for i in 0..2 {
        b(&mut ops, 2 + 4 * i, 3 + 4 * i, 16, true);
    }
    ops
}

/// Steps 2 to 10 of the inverse ADST16 process (8.7.1.8).
fn adst16_ops() -> Vec<Op> {
    let mut ops = Vec::new();
    for i in 0..8 {
        ops.push(Op::Sb((2 * i) as u8, (1 + 2 * i) as u8, 31 - 4 * i, true));
    }
    for i in 0..8u8 {
        ops.push(Op::Sh(i, 8 + i));
    }
    for i in 0..4 {
        ops.push(Op::Sb((8 + 2 * i) as u8, (9 + 2 * i) as u8, 28 - 16 * i, true));
    }
    for i in 0..4u8 {
        ops.push(Op::Sh(8 + i, 12 + i));
    }
    for i in 0..4 {
        h(&mut ops, i, 4 + i, false);
    }
    for i in 0..2 {
        for j in 0..2 {
            ops.push(Op::Sb((4 + 8 * i + 3 * j) as u8, (5 + 8 * i + j) as u8, 24 - 16 * j, true));
        }
    }
    for i in 0..2u8 {
        for j in 0..2u8 {
            ops.push(Op::Sh(4 + 8 * j + i, 6 + 8 * j + i));
        }
    }
    for i in 0..2 {
        for j in 0..2 {
            h(&mut ops, 8 * j + i, 2 + 8 * j + i, false);
        }
    }
    for i in 0..2 {
        for j in 0..2 {
            b(&mut ops, 2 + 4 * j + 8 * i, 3 + 4 * j + 8 * i, 48 + 64 * (i ^ j) as i32, false);
        }
    }
    ops
}

struct Programs {
    /// Indexed by n = 2..5.
    dct: [Vec<Op>; 6],
    adst8: Vec<Op>,
    adst16: Vec<Op>,
}

fn programs() -> &'static Programs {
    static PROGRAMS: OnceLock<Programs> = OnceLock::new();
    PROGRAMS.get_or_init(|| {
        let mut dct: [Vec<Op>; 6] = Default::default();
        for (n, ops) in dct.iter_mut().enumerate().skip(2) {
            dct_ops(n as u32, ops);
        }
        Programs {
            dct,
            adst8: adst8_ops(),
            adst16: adst16_ops(),
        }
    })
}

/// Runs a list of butterfly steps over `t`, with `s` as the higher
/// precision array of the ADST.
fn run(ops: &[Op], t: &mut [i32; 32], s: &mut [i64; 32]) {
    for &op in ops {
        match op {
            Op::B(a, b, angle, flip) => {
                let (a, b) = (usize::from(a), usize::from(b));
                let (ta, tb) = (i64::from(t[a]), i64::from(t[b]));
                let (c, si) = (cos64(angle), sin64(angle));
                let x = round2(ta * c - tb * si, 14) as i32;
                let y = round2(ta * si + tb * c, 14) as i32;
                if flip {
                    t[a] = y;
                    t[b] = x;
                } else {
                    t[a] = x;
                    t[b] = y;
                }
            }
            Op::H(a, b, flip) => {
                // H( a, b, 1 ) is H( b, a, 0 ).
                let (a, b) = if flip {
                    (usize::from(b), usize::from(a))
                } else {
                    (usize::from(a), usize::from(b))
                };
                let (x, y) = (t[a], t[b]);
                t[a] = x.wrapping_add(y);
                t[b] = x.wrapping_sub(y);
            }
            Op::Sb(a, b, angle, flip) => {
                let (a, b) = (usize::from(a), usize::from(b));
                let (ta, tb) = (i64::from(t[a]), i64::from(t[b]));
                let (c, si) = (cos64(angle), sin64(angle));
                let x = ta * c - tb * si;
                let y = ta * si + tb * c;
                if flip {
                    s[a] = y;
                    s[b] = x;
                } else {
                    s[a] = x;
                    s[b] = y;
                }
            }
            Op::Sh(a, b) => {
                let (a, b) = (usize::from(a), usize::from(b));
                t[a] = round2(s[a] + s[b], 14) as i32;
                t[b] = round2(s[a] - s[b], 14) as i32;
            }
        }
    }
}

/// Inverse DCT array permutation (8.7.1.2) then the inverse DCT (8.7.1.3).
pub fn inverse_dct(t: &mut [i32; 32], s: &mut [i64; 32], n: u32) {
    let n0 = 1usize << n;
    let copy = *t;
    for i in 0..n0 {
        t[i] = copy[brev(n, i)];
    }
    run(&programs().dct[n as usize], t, s);
}

/// Inverse ADST4 (8.7.1.6).
pub fn inverse_adst4(t: &mut [i32; 32]) {
    let (t0, t1, t2, t3) = (i64::from(t[0]), i64::from(t[1]), i64::from(t[2]), i64::from(t[3]));
    let s0 = SINPI_1_9 * t0;
    let s1 = SINPI_2_9 * t0;
    let s2 = SINPI_3_9 * t1;
    let s3 = SINPI_4_9 * t2;
    let s4 = SINPI_1_9 * t2;
    let s5 = SINPI_2_9 * t3;
    let s6 = SINPI_4_9 * t3;
    let v = t0 - t2 + t3;
    let s7 = SINPI_3_9 * v;
    let x0 = s0 + s3 + s5;
    let x1 = s1 - s4 - s6;
    let x2 = s7;
    let x3 = s2;
    t[0] = round2(x0 + x3, 14) as i32;
    t[1] = round2(x1 + x3, 14) as i32;
    t[2] = round2(x2, 14) as i32;
    t[3] = round2(x0 + x1 - x3, 14) as i32;
}

/// ADST input array permutation (8.7.1.4).
fn adst_input_permutation(t: &mut [i32; 32], n: u32) {
    let n0 = 1usize << n;
    let n1 = n0 >> 1;
    let copy = *t;
    for i in 0..n1 {
        t[2 * i] = copy[n0 - 1 - 2 * i];
        t[2 * i + 1] = copy[2 * i];
    }
}

/// ADST output array permutation (8.7.1.5).
fn adst_output_permutation(t: &mut [i32; 32], n: u32) {
    let copy = *t;
    if n == 4 {
        for a in 0..2 {
            for b in 0..2 {
                for c in 0..2 {
                    for d in 0..2 {
                        t[8 * a + 4 * b + 2 * c + d] = copy[8 * (d ^ c) + 4 * (c ^ b) + 2 * (b ^ a) + a];
                    }
                }
            }
        }
    } else {
        for a in 0..2 {
            for b in 0..2 {
                for c in 0..2 {
                    t[4 * a + 2 * b + c] = copy[4 * (c ^ b) + 2 * (b ^ a) + a];
                }
            }
        }
    }
}

/// Inverse ADST process (8.7.1.9).
pub fn inverse_adst(t: &mut [i32; 32], s: &mut [i64; 32], n: u32) {
    match n {
        2 => inverse_adst4(t),
        3 => {
            adst_input_permutation(t, 3);
            run(&programs().adst8, t, s);
            adst_output_permutation(t, 3);
            for i in 0..4 {
                t[1 + 2 * i] = t[1 + 2 * i].wrapping_neg();
            }
        }
        _ => {
            adst_input_permutation(t, 4);
            run(&programs().adst16, t, s);
            adst_output_permutation(t, 4);
            for i in 0..2 {
                for j in 0..2 {
                    t[1 + 12 * j + 2 * i] = t[1 + 12 * j + 2 * i].wrapping_neg();
                }
            }
        }
    }
}

/// Inverse Walsh-Hadamard transform (8.7.1.10).
pub fn inverse_wht(t: &mut [i32; 32], shift: u32) {
    let mut a = t[0] >> shift;
    let mut c = t[1] >> shift;
    let mut d = t[2] >> shift;
    let mut b = t[3] >> shift;
    a = a.wrapping_add(c);
    d = d.wrapping_sub(b);
    let e = (a.wrapping_sub(d)) >> 1;
    b = e.wrapping_sub(b);
    c = e.wrapping_sub(c);
    a = a.wrapping_sub(b);
    d = d.wrapping_add(c);
    t[0] = a;
    t[1] = b;
    t[2] = c;
    t[3] = d;
}

/// 1D transform used by the row pass (`row == true`) or the column pass.
fn transform_1d(t: &mut [i32; 32], s: &mut [i64; 32], n: u32, tx_type: u8, lossless: bool, row: bool) {
    if lossless {
        inverse_wht(t, if row { 2 } else { 0 });
        return;
    }
    let dct = if row {
        tx_type == DCT_DCT || tx_type == ADST_DCT
    } else {
        tx_type == DCT_DCT || tx_type == DCT_ADST
    };
    if dct {
        inverse_dct(t, s, n);
    } else {
        inverse_adst(t, s, n);
    }
}

/// The 2D inverse transform of 8.7.2 on `coefs` (`1 << n` square, row
/// major), in place. Rows from `rows` onwards must be all zero: their row
/// transforms are zero and are skipped.
pub fn inverse_transform_2d(coefs: &mut [i32], n: u32, tx_type: u8, lossless: bool, rows: usize) {
    debug_assert!(matches!(tx_type, DCT_DCT | ADST_DCT | DCT_ADST | ADST_ADST));
    let n0 = 1usize << n;
    let mut t = [0i32; 32];
    let mut s = [0i64; 32];
    for row in coefs.chunks_exact_mut(n0).take(rows.min(n0)) {
        t[..n0].copy_from_slice(row);
        transform_1d(&mut t, &mut s, n, tx_type, lossless, true);
        row.copy_from_slice(&t[..n0]);
    }
    let shift = (n + 2).min(6);
    for j in 0..n0 {
        for (value, row) in t.iter_mut().zip(coefs.chunks_exact(n0)) {
            *value = row[j];
        }
        transform_1d(&mut t, &mut s, n, tx_type, lossless, false);
        for (value, row) in t.iter().zip(coefs.chunks_exact_mut(n0)) {
            row[j] = if lossless {
                *value
            } else {
                round2(i64::from(*value), shift) as i32
            };
        }
    }
}

/// Step 4 of the reconstruct process (8.6.2): adds the residual in `coefs`
/// to the `1 << n` square block at `dst` and clears `coefs` for the next
/// block.
pub fn add_residual(dst: &mut [u8], stride: usize, coefs: &mut [i32], n: u32) {
    let n0 = 1usize << n;
    for (i, residual_row) in coefs.chunks_exact_mut(n0).take(n0).enumerate() {
        let out = &mut dst[i * stride..i * stride + n0];
        for (pixel, residual) in out.iter_mut().zip(residual_row.iter_mut()) {
            *pixel = (i32::from(*pixel).saturating_add(*residual)).clamp(0, 255) as u8;
            *residual = 0;
        }
    }
}
