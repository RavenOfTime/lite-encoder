//! How near two pictures are to each other, and whether the rows of one were
//! filmed at two moments.

use super::format::Picture;
use super::measure::{check_two, part, rows};
use crate::avx2::{self, Kernel};
use crate::Result;

/// The sum of the squares of how far the samples of a plane are from those of
/// another picture, and how many there are.
pub fn squared_error(a: &Picture, b: &Picture, plane: usize) -> Result<(u64, u64)> {
    check_two(a, b)?;
    let sum = rows(a, plane).zip(rows(b, plane)).map(|(a, b)| avx2::run(Squares { a, b })).sum();
    let (width, height) = a.format.plane_size(plane, a.width, a.height);
    Ok((sum, (width * height) as u64))
}

/// How different two pictures may be that count as the same one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sameness {
    /// No block of 8x8 samples may differ by more than this, all added up.
    pub most: u32,
    /// Blocks that differ by more than this are counted.
    pub some: u32,
    /// So many of them there may be, as a part of the picture.
    pub part: f64,
}

impl Sameness {
    /// Whether two pictures are the same by this.
    ///
    /// As in ffmpeg the blocks lie on each other, one every four samples, and
    /// begin eight samples from the left. The part is one of blocks of 16x16.
    pub fn holds(&self, a: &Picture, b: &Picture) -> Result<bool> {
        check_two(a, b)?;
        for plane in 0..a.planes.len() {
            let (a, b): (Vec<_>, Vec<_>) = (rows(a, plane).collect(), rows(b, plane).collect());
            let width = a.first().map_or(0, |row| row.len());
            let most_blocks = ((width / 16) * (a.len() / 16)) as f64 * self.part;
            let mut blocks = 0;
            for top in (0..a.len().saturating_sub(7)).step_by(4) {
                for left in (8..width.saturating_sub(7)).step_by(4) {
                    let sum: u32 = (top..top + 8)
                        .map(|y| eight(&a[y][left..left + 8], &b[y][left..left + 8]))
                        .sum();
                    blocks += u32::from(sum > self.some);
                    if sum > self.most || f64::from(blocks) > most_blocks {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }
}

fn eight(a: &[u8], b: &[u8]) -> u32 {
    a.iter().zip(b).map(|(a, b)| u32::from(a.abs_diff(*b))).sum()
}

struct Squares<'a> {
    a: &'a [u8],
    b: &'a [u8],
}

impl Kernel for Squares<'_> {
    type Output = u64;

    #[inline(always)]
    fn run(self) -> u64 {
        // So many of the largest squares are still a number of 32 bits.
        const MANY: usize = 1 << 15;
        let blocks = self.a.chunks(MANY).zip(self.b.chunks(MANY));
        let block = |(a, b): (&[u8], &[u8])| -> u64 {
            let sum: u32 = a.iter().zip(b).map(|(a, b)| u32::from(a.abs_diff(*b)).pow(2)).sum();
            u64::from(sum)
        };
        blocks.map(block).sum()
    }
}

/// The sums over the squares of 4x4 samples that lie beside each other.
#[derive(Clone, Default)]
struct Squares4 {
    a: Vec<i32>,
    b: Vec<i32>,
    /// Of the squares of both.
    squares: Vec<i32>,
    products: Vec<i32>,
}

impl Squares4 {
    fn new(count: usize) -> Self {
        let row = vec![0; count];
        Squares4 { a: row.clone(), b: row.clone(), squares: row.clone(), products: row }
    }
}

/// Structural similarity (Wang, Bovik, Sheikh and Simoncelli, 2004) of a plane
/// with that of another picture: 1 for the same, less for others.
///
/// It is the mean over windows of 8x8 samples that lie 4 samples apart, each of
/// which counts all its samples alike. What is left at the right and at the
/// bottom does not count. `None` if the plane has no room for a window.
pub fn similarity(a: &Picture, b: &Picture, plane: usize) -> Result<Option<f64>> {
    check_two(a, b)?;
    let (width, height) = a.format.plane_size(plane, a.width, a.height);
    let (across, down) = (width / 4, height / 4);
    if across < 2 || down < 2 {
        return Ok(None);
    }
    let mut above = Squares4::new(across);
    let mut below = above.clone();
    let mut sum = 0.0;
    for y in 0..down {
        std::mem::swap(&mut above, &mut below);
        let four = |picture| -> [&[u8]; 4] {
            std::array::from_fn(|row| &rows_of(picture, plane, 4 * y + row)[..4 * across])
        };
        avx2::run(Squeeze { a: four(a), b: four(b), out: &mut below });
        if y > 0 {
            sum += avx2::run(Windows { above: &above, below: &below });
        }
    }
    Ok(Some(sum / ((across - 1) * (down - 1)) as f64))
}

fn rows_of(picture: &Picture, plane: usize, y: usize) -> &[u8] {
    picture.row(plane, y)
}

struct Squeeze<'a> {
    a: [&'a [u8]; 4],
    b: [&'a [u8]; 4],
    out: &'a mut Squares4,
}

impl Kernel for Squeeze<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        /// So many squares at once, of four samples each.
        const MANY: usize = 8;
        const WIDTH: usize = 4 * MANY;
        let Squeeze { a, b, out } = self;
        let count = out.a.len();
        for start in (0..count).step_by(MANY) {
            // Down first, which is the same work for all columns.
            let (mut own, mut other) = ([0i32; WIDTH], [0i32; WIDTH]);
            let (mut squares, mut products) = ([0i32; WIDTH], [0i32; WIDTH]);
            for (a, b) in a.iter().zip(&b) {
                let (a, b): ([u8; WIDTH], [u8; WIDTH]) = (part(a, 4 * start), part(b, 4 * start));
                for x in 0..WIDTH {
                    // A square of a byte is a number of 16 bits, of which twice
                    // as many are made at once.
                    let (p, q) = (u16::from(a[x]), u16::from(b[x]));
                    own[x] += i32::from(p);
                    other[x] += i32::from(q);
                    squares[x] += i32::from(p * p) + i32::from(q * q);
                    products[x] += i32::from(p * q);
                }
            }
            let end = (start + MANY).min(count);
            let put = |out: &mut [i32], sums: &[i32; WIDTH]| {
                let mut fours = [0i32; MANY];
                for (at, four) in fours.iter_mut().enumerate() {
                    *four = sums[4 * at] + sums[4 * at + 1] + sums[4 * at + 2] + sums[4 * at + 3];
                }
                out.copy_from_slice(&fours[..out.len()]);
            };
            put(&mut out.a[start..end], &own);
            put(&mut out.b[start..end], &other);
            put(&mut out.squares[start..end], &squares);
            put(&mut out.products[start..end], &products);
        }
    }
}

struct Windows<'a> {
    above: &'a Squares4,
    below: &'a Squares4,
}

impl Kernel for Windows<'_> {
    type Output = f64;

    #[inline(always)]
    fn run(self) -> f64 {
        // (0.01 · 255)² and (0.03 · 255)², times the 64 samples of a window and
        // what a variance is multiplied with below.
        const FIRST: f64 = 416.0;
        const SECOND: f64 = 235_963.0;
        const MANY: usize = 64;
        let Windows { above, below } = self;
        let count = above.a.len() - 1;
        let mut all = 0.0;
        for start in (0..count).step_by(MANY) {
            let length = MANY.min(count - start);
            // The four squares of each window.
            let four = |above: &[i32], below: &[i32]| -> [f64; MANY] {
                let mut sums = [0.0; MANY];
                let (p, q) = (&above[start..][..length], &above[start + 1..][..length]);
                let (r, s) = (&below[start..][..length], &below[start + 1..][..length]);
                for (((sum, p), q), (r, s)) in sums.iter_mut().zip(p).zip(q).zip(r.iter().zip(s)) {
                    *sum = f64::from(p + q + r + s);
                }
                sums
            };
            let (a, b) = (four(&above.a, &below.a), four(&above.b, &below.b));
            let squares = four(&above.squares, &below.squares);
            let products = four(&above.products, &below.products);
            let mut made = [0.0; MANY];
            for x in 0..MANY {
                let (a, b) = (a[x], b[x]);
                let spread = squares[x] * 64.0 - a * a - b * b;
                let common = products[x] * 64.0 - a * b;
                made[x] = (2.0 * a * b + FIRST) * (2.0 * common + SECOND)
                    / ((a * a + b * b + FIRST) * (spread + SECOND));
            }
            // In the order of the picture, so that every machine gets the same.
            all += made[..length].iter().sum::<f64>();
        }
        all
    }
}

/// How the rows of a picture go with those of the pictures before and after it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Weaving {
    /// How rough the picture is if one of its fields came with those of its
    /// neighbours: the upper field first, and the lower one first.
    pub woven: [u64; 2],
    /// How rough it is as it is.
    pub own: u64,
    /// How far the upper and the lower rows are from those before.
    pub changes: [u64; 2],
}

/// Compare the rows of a picture with those above and below them, which are of
/// the other field, over all planes.
pub fn weaving(last: &Picture, now: &Picture, next: &Picture) -> Result<Weaving> {
    check_two(last, now)?;
    check_two(now, next)?;
    let mut all = Weaving::default();
    for plane in 0..now.planes.len() {
        let (_, height) = now.format.plane_size(plane, now.width, now.height);
        for y in 2..height.saturating_sub(2) {
            let row = |picture| rows_of(picture, plane, y);
            let [before, own, after, change] = avx2::run(Rough {
                above: rows_of(now, plane, y - 1),
                below: rows_of(now, plane, y + 1),
                last: row(last),
                now: row(now),
                next: row(next),
            });
            all.woven[y % 2] += before;
            all.woven[(y + 1) % 2] += after;
            all.own += own;
            all.changes[y % 2] += change;
        }
    }
    Ok(all)
}

struct Rough<'a> {
    above: &'a [u8],
    below: &'a [u8],
    last: &'a [u8],
    now: &'a [u8],
    next: &'a [u8],
}

impl Kernel for Rough<'_> {
    type Output = [u64; 4];

    #[inline(always)]
    fn run(self) -> [u64; 4] {
        // At most 1020 is added to a number of 16 bits each time.
        const MANY: usize = 64;
        const WIDTH: usize = 16;
        let mut all = [0u64; 4];
        let count = self.now.len();
        for start in (0..count).step_by(WIDTH * MANY) {
            let end = (start + WIDTH * MANY).min(count);
            let mut sums = [[0u16; WIDTH]; 4];
            for at in (start..end).step_by(WIDTH) {
                let row = |row: &[u8]| -> [i16; WIDTH] {
                    let part: [u8; WIDTH] = part(row, at);
                    let mut wide = [0; WIDTH];
                    for x in 0..WIDTH {
                        wide[x] = i16::from(part[x]);
                    }
                    wide
                };
                let (above, below) = (row(self.above), row(self.below));
                let (last, now, next) = (row(self.last), row(self.now), row(self.next));
                let [first, own, second, change] = &mut sums;
                for x in 0..WIDTH {
                    let both = above[x] + below[x];
                    first[x] += (both - 2 * last[x]).unsigned_abs();
                    own[x] += (both - 2 * now[x]).unsigned_abs();
                    second[x] += (both - 2 * next[x]).unsigned_abs();
                    change[x] += (last[x] - now[x]).unsigned_abs();
                }
            }
            for (all, sums) in all.iter_mut().zip(sums) {
                *all += sums.iter().map(|own| u64::from(*own)).sum::<u64>();
            }
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::PixelFormat;

    /// Samples without an order, always the same for the same `seed`.
    fn picture(width: u32, height: u32, seed: u32) -> Picture {
        let mut made = Picture::new(PixelFormat::Yuv420p, width, height).unwrap();
        let mut state = seed;
        for sample in made.planes.iter_mut().flatten() {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            *sample = (state >> 16) as u8;
        }
        made
    }

    #[test]
    fn errors_are_squares() {
        let (a, mut b) = (picture(70, 6, 1), picture(70, 6, 1));
        assert_eq!(squared_error(&a, &b, 0).unwrap(), (0, 420));
        b.planes[0][3] ^= 16;
        b.planes[2][1] = b.planes[2][1].wrapping_add(128);
        assert_eq!(squared_error(&a, &b, 0).unwrap(), (256, 420));
        assert_eq!(squared_error(&a, &b, 1).unwrap(), (0, 105));
        assert_eq!(squared_error(&a, &b, 2).unwrap(), (128 * 128, 105));
        let mut black = Picture::new(PixelFormat::Gray, 16_384, 5).unwrap();
        let mut white = black.clone();
        black.planes[0].fill(0);
        white.planes[0].fill(255);
        assert_eq!(squared_error(&black, &white, 0).unwrap().0, 255 * 255 * 16_384 * 5);
        assert!(squared_error(&a, &picture(70, 8, 1), 0).is_err());
    }

    #[test]
    fn similarity_is_one_for_the_same() {
        let (a, b) = (picture(41, 30, 1), picture(41, 30, 2));
        assert_eq!(similarity(&a, &a, 0).unwrap(), Some(1.0));
        let far = similarity(&a, &b, 0).unwrap().unwrap();
        assert!(far.abs() < 0.2, "{far}");
        assert_eq!(similarity(&picture(8, 8, 1), &picture(8, 8, 1), 1).unwrap(), None);
        // One window, by the definition.
        let (a, b) = (picture(8, 8, 3), picture(8, 8, 9));
        let mean = |own: &[u8]| own.iter().map(|&s| f64::from(s)).sum::<f64>() / 64.0;
        let (p, q) = (&a.planes[0], &b.planes[0]);
        let (m, n) = (mean(p), mean(q));
        let common = |p: &[u8], m: f64, q: &[u8], n: f64| -> f64 {
            p.iter().zip(q).map(|(&a, &b)| (f64::from(a) - m) * (f64::from(b) - n)).sum::<f64>() / 63.0
        };
        let (c, d) = ((0.01f64 * 255.0).powi(2), (0.03f64 * 255.0).powi(2));
        let wanted = (2.0 * m * n + c) * (2.0 * common(p, m, q, n) + d)
            / ((m * m + n * n + c) * (common(p, m, p, m) + common(q, n, q, n) + d));
        let found = similarity(&a, &b, 0).unwrap().unwrap();
        assert!((found - wanted).abs() < 1e-5, "{found} {wanted}");
    }

    #[test]
    fn woven_fields_are_found() {
        // A bar that moves by 4 samples from field to field.
        let at = |moment: usize| {
            let mut made = Picture::new(PixelFormat::Yuv420p, 64, 32).unwrap();
            for row in made.planes[0].chunks_mut(64) {
                row[4 * moment..4 * moment + 16].fill(200);
            }
            made
        };
        let weave = |upper: &Picture, lower: &Picture| {
            let mut made = upper.clone();
            for y in (1..32).step_by(2) {
                made.planes[0][64 * y..64 * y + 64].copy_from_slice(lower.row(0, y));
            }
            made
        };
        let films = |first: usize| -> Vec<Picture> {
            (0..3).map(|n| weave(&at(2 * n + first), &at(2 * n + 1 - first))).collect()
        };
        let sums = |film: &[Picture]| weaving(&film[0], &film[1], &film[2]).unwrap();
        let [upper, lower] = [0, 1].map(|first| sums(&films(first)));
        assert!(upper.woven[0] > 2 * upper.woven[1], "{upper:?}");
        assert!(lower.woven[1] > 2 * lower.woven[0], "{lower:?}");
        let plain = sums(&[at(0), at(1), at(2)]);
        assert_eq!((plain.own, plain.woven[0]), (0, plain.woven[1]));
        // Only the lower rows are new.
        let half = weaving(&at(0), &weave(&at(0), &at(1)), &at(2)).unwrap();
        assert!(half.changes[0] == 0 && half.changes[1] > 0, "{half:?}");
    }
}
