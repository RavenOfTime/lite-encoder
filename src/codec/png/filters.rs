//! The five filters that make rows easier to compress (clause 9). Each
//! predicts a byte from the bytes at its place in the pixel to the left (`a`),
//! in the pixel above (`b`), and in the one above to the left (`c`).

/// Filter types of clause 9.2.
pub(super) const NONE: u8 = 0;
pub(super) const SUB: u8 = 1;
pub(super) const UP: u8 = 2;
pub(super) const AVERAGE: u8 = 3;
pub(super) const PAETH: u8 = 4;

/// Undo filter `kind` in `row`. `above` is the finished row above it, or
/// zeros, and `pixel` the bytes from one pixel to the next, at least 1.
/// `false` when there is no such filter.
pub(super) fn undo(kind: u8, row: &mut [u8], above: &[u8], pixel: usize) -> bool {
    match kind {
        NONE => {}
        UP => {
            for (byte, b) in row.iter_mut().zip(above) {
                *byte = byte.wrapping_add(*b);
            }
        }
        SUB | AVERAGE => match pixel {
            1 => undo_by_pixel::<1>(kind, row, above),
            2 => undo_by_pixel::<2>(kind, row, above),
            3 => undo_by_pixel::<3>(kind, row, above),
            4 => undo_by_pixel::<4>(kind, row, above),
            6 => undo_by_pixel::<6>(kind, row, above),
            8 => undo_by_pixel::<8>(kind, row, above),
            _ => unreachable!("no PNG pixel has {pixel} bytes"),
        },
        PAETH => match pixel {
            1 => undo_paeth::<1, 1>(row, above),
            2 => undo_paeth::<2, 2>(row, above),
            3 => undo_paeth::<3, 4>(row, above),
            4 => undo_paeth::<4, 4>(row, above),
            6 => undo_paeth::<6, 8>(row, above),
            8 => undo_paeth::<8, 8>(row, above),
            _ => unreachable!("no PNG pixel has {pixel} bytes"),
        },
        _ => return false,
    }
    true
}

/// The other filters that need the pixel before, which has to be finished
/// first.
fn undo_by_pixel<const N: usize>(kind: u8, row: &mut [u8], above: &[u8]) {
    let pixels = row.as_chunks_mut::<N>().0.iter_mut().zip(above.as_chunks::<N>().0);
    let mut a = [0u8; N];
    if kind == SUB {
        for (pixel, _) in pixels {
            for i in 0..N {
                a[i] = pixel[i].wrapping_add(a[i]);
            }
            *pixel = a;
        }
        return;
    }
    for (pixel, b) in pixels {
        for i in 0..N {
            a[i] = pixel[i].wrapping_add(((u16::from(a[i]) + u16::from(b[i])) / 2) as u8);
        }
        *pixel = a;
    }
}

/// Undo the Paeth filter with `N` bytes to the pixel. It reads `W` at a time,
/// a power of two, because one load is faster than several.
fn undo_paeth<const N: usize, const W: usize>(row: &mut [u8], above: &[u8]) {
    let (mut a, mut c) = ([0i16; 8], [0i16; 8]);
    let mut at = 0;
    while let (Some(x), Some(b)) = (row[at..].first_chunk::<W>(), above[at..].first_chunk::<W>()) {
        let out = undo_paeth_pixel(x, b, &mut a, &mut c);
        row[at..at + N].copy_from_slice(&out[..N]);
        at += N;
    }
    if at < row.len() {
        // The last pixel, with fewer than `W` bytes left.
        let (mut x, mut b) = ([0; W], [0; W]);
        x[..N].copy_from_slice(&row[at..]);
        b[..N].copy_from_slice(&above[at..at + N]);
        row[at..].copy_from_slice(&undo_paeth_pixel(&x, &b, &mut a, &mut c)[..N]);
    }
}

/// One pixel `x` below `b`. `a` and `c` are the ones to the left of these, and
/// move on. Eight samples in 16 bits fill a vector, whether all are used or
/// not.
#[inline(always)]
fn undo_paeth_pixel<const W: usize>(
    x: &[u8; W],
    above: &[u8; W],
    a: &mut [i16; 8],
    c: &mut [i16; 8],
) -> [u8; W] {
    let (mut wide, mut b) = ([0i16; 8], [0i16; 8]);
    for i in 0..W {
        wide[i] = i16::from(x[i]);
        b[i] = i16::from(above[i]);
    }
    for i in 0..8 {
        a[i] = (wide[i] + nearest(a[i], b[i], c[i])) & 0xFF;
    }
    *c = b;
    std::array::from_fn(|i| a[i] as u8)
}

/// Clause 9.4: whichever of the three samples is nearest to `a + b - c`, and
/// of equally near ones the first of `a`, `b` and `c`.
#[inline(always)]
fn nearest(a: i16, b: i16, c: i16) -> i16 {
    let (to_a, to_b) = (b - c, a - c);
    let to_c = (to_a + to_b).abs();
    let (to_a, to_b) = (to_a.abs(), to_b.abs());
    let nearest = if to_b <= to_c { b } else { c };
    if to_a <= to_b && to_a <= to_c { a } else { nearest }
}

#[inline(always)]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    nearest(a.into(), b.into(), c.into()) as u8
}

/// Filter `row` with each filter, and keep the one whose result looks the
/// smallest. Each of the `results` starts with its filter type.
pub(super) fn best<'a>(
    row: &[u8],
    above: &[u8],
    pixel: usize,
    results: &'a mut [Vec<u8>; 5],
) -> &'a [u8] {
    for (kind, result) in results.iter_mut().enumerate() {
        apply(kind as u8, row, above, pixel, result);
    }
    let best = (0..5).min_by_key(|&kind| size(&results[kind][1..])).unwrap_or(0);
    &results[best]
}

/// Put the filter type `kind` and the filtered `row` into `result`.
pub(super) fn apply(kind: u8, row: &[u8], above: &[u8], pixel: usize, result: &mut Vec<u8>) {
    result.clear();
    result.push(kind);
    result.resize(1 + row.len(), 0);
    let result = &mut result[1..];
    // The first pixel has only zeros to its left.
    let first = pixel.min(row.len());
    for i in 0..first {
        let predicted = match kind {
            UP | PAETH => above[i],
            AVERAGE => above[i] / 2,
            _ => 0,
        };
        result[i] = row[i].wrapping_sub(predicted);
    }
    let length = row.len() - first;
    let result = &mut result[first..];
    let (x, a) = (&row[first..], &row[..length]);
    let (b, c) = (&above[first..row.len()], &above[..length]);
    match kind {
        NONE => result.copy_from_slice(x),
        SUB => {
            for i in 0..length {
                result[i] = x[i].wrapping_sub(a[i]);
            }
        }
        UP => {
            for i in 0..length {
                result[i] = x[i].wrapping_sub(b[i]);
            }
        }
        AVERAGE => {
            for i in 0..length {
                let average = (a[i] & b[i]) + ((a[i] ^ b[i]) >> 1);
                result[i] = x[i].wrapping_sub(average);
            }
        }
        _ => {
            for i in 0..length {
                result[i] = x[i].wrapping_sub(paeth(a[i], b[i], c[i]));
            }
        }
    }
}

/// How many bits the absolute values of the bytes have, taken as signed ones.
///
/// Clause 12.7 suggests the sum of the absolute values themselves. The number
/// of bits follows the length of a Huffman code more closely, and gave smaller
/// files with every picture that was tried.
fn size(filtered: &[u8]) -> u64 {
    // At most 8 bits each, so 31 of them fit into a byte and 256 into 16 bits.
    let sum = |bytes: &[u8]| -> u16 {
        let bits = |byte: u8| {
            let value = (byte as i8).unsigned_abs();
            [0, 1, 3, 7, 15, 31, 63, 127].into_iter().map(|step| u8::from(value > step)).sum::<u8>()
        };
        bytes.iter().map(|&byte| u16::from(bits(byte))).sum()
    };
    let (blocks, rest) = filtered.as_chunks::<256>();
    blocks.iter().map(|block| u64::from(sum(block))).sum::<u64>() + u64::from(sum(rest))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paeth_prefers_left_then_above() {
        // The nearest to a + b - c, and ties in the order a, b, c.
        assert_eq!(paeth(10, 20, 10), 20);
        assert_eq!(paeth(10, 20, 20), 10);
        assert_eq!(paeth(10, 20, 15), 15);
        assert_eq!(paeth(7, 7, 9), 7);
        assert_eq!(paeth(1, 3, 2), 2);
        // a + b - c is 4: a and b are both one away.
        assert_eq!(paeth(3, 5, 4), 4);
        assert_eq!(paeth(0, 6, 1), 6);
        assert_eq!(paeth(255, 0, 255), 0);
    }

    #[test]
    fn filters_undo_themselves() {
        let mut state = 3u32;
        let mut noise = |length: usize| -> Vec<u8> {
            let mut next = || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                // Mostly small steps, as pictures have, with a few leaps.
                (state >> 24) as u8 & if state & 0x700 == 0 { 0xFF } else { 0x0F }
            };
            (0..length).map(|_| next()).collect()
        };
        for pixel in [1, 2, 3, 4, 6, 8] {
            for pixels in [1, 2, 5, 40, 300] {
                let (row, above) = (noise(pixel * pixels), noise(pixel * pixels));
                for kind in 0..5 {
                    let mut filtered = Vec::new();
                    apply(kind, &row, &above, pixel, &mut filtered);
                    assert_eq!((filtered.len(), filtered[0]), (1 + row.len(), kind));
                    let mut undone = filtered[1..].to_vec();
                    assert!(undo(kind, &mut undone, &above, pixel));
                    assert_eq!(undone, row, "filter {kind}, {pixels} pixels of {pixel}");
                }
            }
        }
        assert!(!undo(5, &mut [0], &[0], 1));
    }

    #[test]
    fn the_filter_with_the_smallest_result_wins() {
        let mut results = [const { Vec::new() }; 5];
        let ramp: Vec<u8> = (0..60).collect();
        // The same stripes in both rows, but the last one ends early in the
        // row above: only there does Paeth guess wrong.
        let stripes = |last: usize| [0u8, 90, 0, 90].map(|v| vec![v; 10]).concat().into_iter()
            .chain([vec![90; last], vec![0; 20 - last]].concat()).collect::<Vec<u8>>();
        // Every step to the right is 1.
        assert_eq!(best(&ramp, &[0; 60], 1, &mut results)[0], SUB);
        // The row above is the same.
        assert_eq!(best(&ramp, &ramp, 1, &mut results)[0], UP);
        assert_eq!(best(&stripes(20), &stripes(0), 1, &mut results)[0], PAETH);
        assert_eq!(best(&[0; 60], &ramp, 1, &mut results)[0], NONE);
        assert_eq!(size(&[255; 1000]), 1000);
        assert_eq!(size(&[128; 256]), 8 * 256);
        assert_eq!(size(&[0, 1, 2, 3, 4, 252, 251, 127]), 1 + 2 + 2 + 3 + 3 + 3 + 7);
    }
}
