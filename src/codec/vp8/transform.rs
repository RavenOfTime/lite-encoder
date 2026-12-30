//! The inverse transforms (RFC 6386, section 14), and adding their results to the
//! prediction.
//!
//! The RFC works with 32-bit sums and stores 16 bits after each pass. Here all of
//! it has 16 bits, which gives the same as long as no sum leaves them. None does
//! in a stream that comes from an encoder: that would take a difference of more
//! than 4000 between two samples.

use super::tokens::{Coefficients, LINE};

/// The inverse of the transform that the means of the luma blocks went through
/// (14.3). Returns the first coefficient of each block.
pub fn inverse_y2(input: &[i16; 16]) -> [i16; 16] {
    let pass = |[i0, i1, i2, i3]: [i16; 4]| {
        let (a, b) = (i0.wrapping_add(i3), i1.wrapping_add(i2));
        let (c, d) = (i1.wrapping_sub(i2), i0.wrapping_sub(i3));
        [a.wrapping_add(b), c.wrapping_add(d), a.wrapping_sub(b), d.wrapping_sub(c)]
    };
    let mut rows = [[0; 4]; 4];
    for column in 0..4 {
        let sums = pass([0, 4, 8, 12].map(|row| input[row + column]));
        for (row, sum) in rows.iter_mut().zip(sums) {
            row[column] = sum;
        }
    }
    let mut output = [0; 16];
    for (row, out) in rows.into_iter().zip(output.as_chunks_mut::<4>().0) {
        *out = pass(row).map(|sum| sum.wrapping_add(3) >> 3);
    }
    output
}

/// `x * sqrt(2) * cos(pi / 8)`, as exact as section 14.4 wants it.
#[inline(always)]
pub fn times_cos(x: i16) -> i16 {
    x.wrapping_add(((i32::from(x) * 20091) >> 16) as i16)
}

/// `x * sqrt(2) * sin(pi / 8)`. The factor of 35468 has 17 bits with its sign, so
/// 65536 is taken off it and `x` added.
#[inline(always)]
pub fn times_sin(x: i16) -> i16 {
    x.wrapping_add(((i32::from(x) * (35468 - 65536)) >> 16) as i16)
}

/// One pass of the inverse DCT (14.4) for `N` columns.
#[inline(always)]
fn pass<const N: usize>(rows: &[[i16; N]; 4]) -> [[i16; N]; 4] {
    let mut out = [[0; N]; 4];
    for i in 0..N {
        let [i0, i1, i2, i3] = [rows[0][i], rows[1][i], rows[2][i], rows[3][i]];
        let (a, b) = (i0.wrapping_add(i2), i0.wrapping_sub(i2));
        let c = times_sin(i1).wrapping_sub(times_cos(i3));
        let d = times_cos(i1).wrapping_add(times_sin(i3));
        out[0][i] = a.wrapping_add(d);
        out[1][i] = b.wrapping_add(c);
        out[2][i] = b.wrapping_sub(c);
        out[3][i] = a.wrapping_sub(d);
    }
    out
}

/// Turns each 4x4 block in four lines on its side.
#[inline(always)]
pub fn turn<const N: usize>(rows: &[[i16; N]; 4]) -> [[i16; N]; 4] {
    let mut out = [[0; N]; 4];
    for block in (0..N).step_by(4) {
        for row in 0..4 {
            for column in 0..4 {
                out[column][block + row] = rows[row][block + column];
            }
        }
    }
    out
}

/// The differences that the coefficients in four lines stand for.
#[inline(always)]
pub fn inverse_dct<const N: usize>(rows: &[[i16; N]; 4]) -> [[i16; N]; 4] {
    let rows = turn(&pass(rows));
    let mut sums = pass(&rows);
    for row in &mut sums {
        for sum in row {
            *sum = sum.wrapping_add(4) >> 3;
        }
    }
    turn(&sums)
}

#[inline(always)]
fn add<const N: usize>(samples: &mut [u8; N], differences: &[i16; N]) {
    for (sample, &difference) in samples.iter_mut().zip(differences) {
        *sample = i16::from(*sample).wrapping_add(difference).clamp(0, 255) as u8;
    }
}

/// The four lines of coefficients from `row` of blocks on, which are 0 from now.
#[inline(always)]
fn take_row(values: &mut [i16], row: usize) -> [[i16; LINE]; 4] {
    let lines = &mut values[row * 4 * LINE..][..4 * LINE];
    let mut rows = [[0; LINE]; 4];
    rows.as_flattened_mut().copy_from_slice(lines);
    lines.fill(0);
    rows
}

/// The differences in four lines of coefficients, by what is coded of them.
#[inline(always)]
fn differences(coefficients: &mut Coefficients, row: usize) -> [[i16; LINE]; 4] {
    let rows = take_row(&mut coefficients.values[..], row);
    if coefficients.full >> (4 * row) & 15 != 0 {
        return inverse_dct(&rows);
    }
    // Only first coefficients: each block has one difference.
    let line = std::array::from_fn(|x| rows[0][x & !3].wrapping_add(4) >> 3);
    [line; 4]
}

/// Adds what the luma coefficients stand for to the macroblock at the start of
/// `plane`.
pub fn add_luma(plane: &mut [u8], stride: usize, coefficients: &mut Coefficients) {
    for row in 0..4 {
        if coefficients.coded >> (4 * row) & 15 == 0 {
            continue;
        }
        let differences = differences(coefficients, row);
        for (line, differences) in plane[4 * row * stride..].chunks_mut(stride).zip(&differences) {
            add::<16>(line.first_chunk_mut().expect("16 samples"), differences);
        }
    }
}

/// The same for the two chroma planes.
pub fn add_chroma(planes: [&mut [u8]; 2], stride: usize, coefficients: &mut Coefficients) {
    let [cb, cr] = planes;
    for row in 4..6 {
        if coefficients.coded >> (4 * row) & 15 == 0 {
            continue;
        }
        let differences = differences(coefficients, row);
        let from = 4 * (row - 4) * stride;
        let lines = cb[from..].chunks_mut(stride).zip(cr[from..].chunks_mut(stride));
        for ((cb, cr), differences) in lines.zip(&differences) {
            add::<8>(cb.first_chunk_mut().expect("8 samples"), differences[..8].as_array().expect("8 of 16"));
            add::<8>(cr.first_chunk_mut().expect("8 samples"), differences[8..].as_array().expect("8 of 16"));
        }
    }
}

/// The same for one luma block, at the start of `plane`.
pub fn add_block(plane: &mut [u8], stride: usize, coefficients: &mut Coefficients, block: usize) {
    if coefficients.coded >> block & 1 == 0 {
        return;
    }
    let from = block / 4 * 4 * LINE + 4 * (block % 4);
    let mut rows = [[0; 4]; 4];
    for (row, values) in rows.iter_mut().zip(coefficients.values[from..].chunks_mut(LINE)) {
        row.copy_from_slice(&values[..4]);
        values[..4].fill(0);
    }
    let differences = if coefficients.full >> block & 1 != 0 {
        inverse_dct(&rows)
    } else {
        [[rows[0][0].wrapping_add(4) >> 3; 4]; 4]
    };
    for (line, differences) in plane.chunks_mut(stride).zip(&differences) {
        add::<4>(line.first_chunk_mut().expect("4 samples"), differences);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Section 14.4 word for word, for one block.
    fn dct_of_the_rfc(input: &[i16; 16]) -> [i16; 16] {
        let sin = |x: i32| (x * 35468) >> 16;
        let cos = |x: i32| x + ((x * 20091) >> 16);
        let pass = |[i0, i1, i2, i3]: [i32; 4]| {
            let (a, b) = (i0 + i2, i0 - i2);
            let (c, d) = (sin(i1) - cos(i3), cos(i1) + sin(i3));
            [a + d, b + c, b - c, a - d]
        };
        let mut between = [0; 16];
        for column in 0..4 {
            let sums = pass([0, 4, 8, 12].map(|row| i32::from(input[row + column])));
            for (row, sum) in sums.into_iter().enumerate() {
                between[4 * row + column] = i32::from(sum as i16);
            }
        }
        let mut output = [0; 16];
        for (row, out) in between.as_chunks::<4>().0.iter().zip(output.as_chunks_mut::<4>().0) {
            *out = pass(*row).map(|sum| ((sum + 4) >> 3) as i16);
        }
        output
    }

    fn random(state: &mut u32) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state
    }

    /// Blocks with coefficients up to the largest an encoder can need, and all
    /// ways to add them.
    #[test]
    fn differences_are_those_of_the_rfc() {
        let mut state = 7;
        for round in 0..400 {
            let limit = [3, 40, 600, 2400][round % 4];
            let mut coefficients = Coefficients::default();
            let mut want = vec![0u8; 24 * 24];
            for sample in &mut want {
                *sample = random(&mut state) as u8;
            }
            let mut luma = want.clone();
            let mut single = want.clone();
            let mut chroma = [want.clone(), want.clone()];
            let mut want_chroma = chroma.clone();
            for block in 0..24 {
                let kind = random(&mut state) % 4;
                let mut values = [0i16; 16];
                let count = [0, 1, 4, 16][kind as usize];
                for value in &mut values[..count] {
                    *value = (random(&mut state) % (2 * limit) + 1) as i16 - limit as i16;
                }
                coefficients.coded |= u32::from(count > 0) << block;
                coefficients.full |= u32::from(count > 1) << block;
                let (row, column) = (block / 4, block % 4);
                for (i, &value) in values.iter().enumerate() {
                    coefficients.values[(4 * row + i / 4) * LINE + 4 * column + i % 4] = value;
                }
                let (plane, x, y) = match (row, column) {
                    (0..4, _) => (&mut want, 4 * column, 4 * row),
                    (_, 0..2) => (&mut want_chroma[0], 4 * column, 4 * (row - 4)),
                    _ => (&mut want_chroma[1], 4 * (column - 2), 4 * (row - 4)),
                };
                for (i, difference) in dct_of_the_rfc(&values).into_iter().enumerate() {
                    let sample = &mut plane[(y + i / 4) * 24 + x + i % 4];
                    *sample = (i32::from(*sample) + i32::from(difference)).clamp(0, 255) as u8;
                }
            }
            let mut one_by_one = Coefficients { values: coefficients.values.clone(), ..coefficients };
            for block in 0..16 {
                add_block(&mut single[(block / 4 * 24 + block % 4) * 4..], 24, &mut one_by_one, block);
            }
            assert!(single == want, "round {round}, block by block");
            add_luma(&mut luma, 24, &mut coefficients);
            assert!(luma == want, "round {round}, luma");
            let [cb, cr] = &mut chroma;
            add_chroma([cb, cr], 24, &mut coefficients);
            assert!(chroma == want_chroma, "round {round}, chroma");
            assert!(coefficients.values.iter().all(|&value| value == 0), "round {round}: something is left");
        }
    }

    #[test]
    fn the_means_of_the_luma_blocks() {
        // One value goes to all of them.
        assert_eq!(inverse_y2(&std::array::from_fn(|i| if i == 0 { 85 } else { 0 })), [11; 16]);
        // Worked out by hand from section 14.3: the second value is added in the
        // two columns to the left and taken off in the others.
        let mut input = [0; 16];
        input[0] = 80;
        input[1] = 16;
        let row = [12, 12, 8, 8];
        assert_eq!(inverse_y2(&input).as_chunks::<4>().0, [row; 4]);
    }
}
