//! Numbers about pictures: how much of what is in them, and how far two are
//! from each other.

use super::format::{Picture, PixelFormat};
use crate::avx2::{self, Kernel};
use crate::codec::deflate::adler32;
use crate::{Error, Result};

/// How often each of the 256 values comes.
pub type Histogram = [u32; 256];

/// Whether a picture has planes of bytes, one sample after the other.
fn check(picture: &Picture) -> Result<()> {
    picture.check()?;
    let is_plain = matches!(
        picture.format,
        PixelFormat::Gray
            | PixelFormat::Gbrp
            | PixelFormat::Yuv420p
            | PixelFormat::Yuv422p
            | PixelFormat::Yuv444p
    );
    if !is_plain {
        let name = picture.format.name();
        return Err(Error::Spec(format!("this takes planes of 8-bit samples, not {name}")));
    }
    Ok(())
}

pub(super) fn check_two(a: &Picture, b: &Picture) -> Result<()> {
    check(a)?;
    check(b)?;
    if (a.format, a.width, a.height) != (b.format, b.width, b.height) {
        return Err(Error::Spec("these pictures cannot be compared".into()));
    }
    Ok(())
}

/// The samples of a plane, row by row.
pub(super) fn rows(picture: &Picture, plane: usize) -> impl Iterator<Item = &[u8]> {
    let (_, rows) = picture.format.plane_size(plane, picture.width, picture.height);
    (0..rows).map(move |y| picture.row(plane, y))
}

/// A copy of the samples of a row from `start` on, with nothing behind its end.
///
/// The compiler only works on many samples at once if it knows that what it
/// reads is not what it writes, and with many rows it does not find out.
#[inline(always)]
pub(super) fn part<T: Copy + Default, const N: usize>(row: &[T], start: usize) -> [T; N] {
    let row = &row[start..];
    row.first_chunk().copied().unwrap_or_else(|| {
        let mut part = [T::default(); N];
        part[..row.len()].copy_from_slice(row);
        part
    })
}

/// How often each value comes in a plane.
pub fn histogram(picture: &Picture, plane: usize) -> Result<Histogram> {
    check(picture)?;
    let mut counts = [[0u32; 256]; 4];
    for row in rows(picture, plane) {
        // The same value twice in a row would have to wait for itself, and one
        // load of eight samples is less than eight.
        let (blocks, rest) = row.as_chunks::<8>();
        for block in blocks {
            let eight = u64::from_le_bytes(*block);
            let of = |at: u32| usize::from((eight >> (8 * at)) as u8);
            let [a, b, c, d] = &mut counts;
            a[of(0)] += 1;
            b[of(1)] += 1;
            c[of(2)] += 1;
            d[of(3)] += 1;
            a[of(4)] += 1;
            b[of(5)] += 1;
            c[of(6)] += 1;
            d[of(7)] += 1;
        }
        rest.iter().for_each(|&sample| counts[0][usize::from(sample)] += 1);
    }
    let [a, b, c, d] = counts;
    Ok(std::array::from_fn(|value| a[value] + b[value] + c[value] + d[value]))
}

/// How many samples of a plane are at most `most`, and how many there are.
pub fn dark_samples(picture: &Picture, plane: usize, most: u8) -> Result<(u64, u64)> {
    check(picture)?;
    let dark = rows(picture, plane).map(|row| avx2::run(Dark { row, most })).sum();
    let (width, height) = picture.format.plane_size(plane, picture.width, picture.height);
    Ok((dark, (width * height) as u64))
}

struct Dark<'a> {
    row: &'a [u8],
    most: u8,
}

impl Kernel for Dark<'_> {
    type Output = u64;

    #[inline(always)]
    fn run(self) -> u64 {
        // A row is short enough for 32 bits, which leaves the compiler free.
        let count: u32 = self.row.iter().map(|sample| u32::from(*sample <= self.most)).sum();
        u64::from(count)
    }
}

/// The sum of how far the samples of a plane are from those of another
/// picture, and how many there are.
pub fn difference(a: &Picture, b: &Picture, plane: usize) -> Result<(u64, u64)> {
    check_two(a, b)?;
    let sum = rows(a, plane).zip(rows(b, plane)).map(|(a, b)| avx2::run(Apart { a, b })).sum();
    let (width, height) = a.format.plane_size(plane, a.width, a.height);
    Ok((sum, (width * height) as u64))
}

struct Apart<'a> {
    a: &'a [u8],
    b: &'a [u8],
}

impl Kernel for Apart<'_> {
    type Output = u64;

    #[inline(always)]
    fn run(self) -> u64 {
        // No row is long enough for more than 32 bits.
        let sum: u32 = self.a.iter().zip(self.b).map(|(a, b)| u32::from(a.abs_diff(*b))).sum();
        u64::from(sum)
    }
}

/// The checksums of Adler-32 that ffmpeg gives for each plane, and the one for
/// all. They start with 0 in place of 1.
pub fn checksums(picture: &Picture) -> Result<(u32, Vec<u32>)> {
    /// The largest prime below 65,536.
    const MODULUS: u64 = 65_521;

    check(picture)?;
    let more = |sums: (u64, u64), data: &[u8]| {
        let one = adler32(data);
        let length = data.len() as u64 % MODULUS;
        let (low, high) = (u64::from(one & 0xFFFF), u64::from(one >> 16));
        // Without what the 1 at the start has added.
        let (sum, weighted) = (low + MODULUS - 1, high + MODULUS - length);
        ((sums.0 + sum) % MODULUS, (sums.1 + length * sums.0 + weighted) % MODULUS)
    };
    let joined = |(low, high): (u64, u64)| (high << 16 | low) as u32;
    let mut all = (0, 0);
    let mut planes = Vec::with_capacity(picture.format.plane_count());
    for plane in 0..picture.format.plane_count() {
        let mut own = (0, 0);
        for row in rows(picture, plane) {
            own = more(own, row);
            all = more(all, row);
        }
        planes.push(joined(own));
    }
    Ok((joined(all), planes))
}

/// The mean and the standard deviation of samples that come so often.
pub fn spread(counts: &Histogram) -> (f64, f64) {
    let number: u64 = counts.iter().map(|&count| u64::from(count)).sum();
    let of = |value: &dyn Fn(f64) -> f64| {
        let sum: f64 = (0..256).zip(counts).map(|(v, &n)| value(f64::from(v)) * f64::from(n)).sum();
        sum / number.max(1) as f64
    };
    let mean = of(&|value| value);
    (mean, of(&|value| (value - mean) * (value - mean)).sqrt())
}

/// The means of all rows and of all columns of luma.
pub fn profiles(picture: &Picture) -> Result<(Vec<u32>, Vec<u32>)> {
    check(picture)?;
    let (width, height) = (picture.width, picture.height);
    let mut columns = vec![0u32; width as usize];
    let mut means = Vec::with_capacity(height as usize);
    for row in rows(picture, 0) {
        means.push(avx2::run(Collect { row, columns: &mut columns }) / width);
    }
    columns.iter_mut().for_each(|sum| *sum /= height);
    Ok((means, columns))
}

/// Adds a row to the sums of the columns, and returns its own sum.
struct Collect<'a> {
    row: &'a [u8],
    columns: &'a mut [u32],
}

impl Kernel for Collect<'_> {
    type Output = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        self.columns.iter_mut().zip(self.row).for_each(|(sum, own)| *sum += u32::from(*own));
        self.row.iter().map(|own| u32::from(*own)).sum()
    }
}

/// What is said about one plane.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PlaneStatistics {
    pub least: u32,
    /// A tenth of the samples are not above this.
    pub low: u32,
    pub mean: f64,
    /// And a tenth not below this.
    pub high: u32,
    pub most: u32,
}

impl PlaneStatistics {
    fn new(counts: &[u32]) -> Self {
        let number: u64 = counts.iter().map(|&count| u64::from(count)).sum();
        let (tenth, rest) = (number * 10 / 100, number * 90 / 100);
        let mut found = PlaneStatistics::default();
        let (mut before, mut sum) = (0, 0);
        for (value, &count) in (0..).zip(counts) {
            if count == 0 {
                continue;
            }
            if before == 0 {
                found.least = value;
            }
            let all = before + u64::from(count);
            if before < tenth && all >= tenth || before == 0 && tenth == 0 {
                found.low = value;
            }
            if before < rest && all >= rest {
                found.high = value;
            }
            found.most = value;
            before = all;
            sum += u64::from(value) * u64::from(count);
        }
        found.mean = sum as f64 / number.max(1) as f64;
        found
    }
}

/// What the `signalstats` of ffmpeg says about a picture.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SignalStatistics {
    /// Y, U and V, and how strong the colours are.
    pub planes: [PlaneStatistics; 4],
    /// The angle of the colours, in degrees: the one in the middle, and the
    /// mean.
    pub hue: (u32, f64),
    /// How far Y, U and V are from the picture before.
    pub changes: [f64; 3],
    /// How many bits are 1 in any sample.
    pub bits: [u32; 3],
}

/// Collects [`SignalStatistics`].
pub struct SignalMeter {
    /// For U and V with a zero of 128, by their bytes: how strong the colour is
    /// and its angle.
    colours: Vec<(u8, u16)>,
    before: Option<Picture>,
}

impl Default for SignalMeter {
    fn default() -> Self {
        Self::new()
    }
}

impl SignalMeter {
    pub fn new() -> Self {
        let colours = (0..1 << 16).map(|both: i32| {
            let (u, v) = (f64::from((both >> 8) - 128), f64::from((both & 255) - 128));
            let angle = (u.atan2(v).to_degrees() + 180.0).floor();
            // A whole turn is none.
            (u.hypot(v) as u8, angle as u16 % 360)
        });
        SignalMeter { colours: colours.collect(), before: None }
    }

    /// For the next picture, in yuv420p.
    pub fn measure(&mut self, picture: &Picture) -> Result<SignalStatistics> {
        check(picture)?;
        if picture.format != PixelFormat::Yuv420p {
            return Err(Error::Spec("signals are measured in yuv420p".into()));
        }
        let mut found = SignalStatistics::default();
        let same = |b: &Picture| (b.width, b.height) == (picture.width, picture.height);
        let before = self.before.take().filter(same);
        for plane in 0..3 {
            let counts = histogram(picture, plane)?;
            found.planes[plane] = PlaneStatistics::new(&counts);
            let bits = (0..256).zip(&counts).filter(|(_, &count)| count > 0);
            found.bits[plane] = bits.fold(0u32, |all, (value, _)| all | value).count_ones();
            if let Some(before) = &before {
                let (sum, number) = difference(before, picture, plane)?;
                found.changes[plane] = sum as f64 / number as f64;
            }
        }
        let (mut strengths, mut angles) = ([0u32; 256], [0u32; 360]);
        for (u, v) in rows(picture, 1).zip(rows(picture, 2)) {
            for (u, v) in u.iter().zip(v) {
                let (strength, angle) = self.colours[usize::from(*u) << 8 | usize::from(*v)];
                strengths[usize::from(strength)] += 1;
                angles[usize::from(angle)] += 1;
            }
        }
        found.planes[3] = PlaneStatistics::new(&strengths);
        let number: u32 = angles.iter().sum();
        let mut before = 0;
        let mut middle = None;
        let mut sum = 0;
        for (angle, &count) in (0u32..).zip(&angles) {
            before += count;
            if before >= number.div_ceil(2) {
                middle.get_or_insert(angle);
            }
            sum += u64::from(angle) * u64::from(count);
        }
        found.hue = (middle.unwrap_or(0), sum as f64 / f64::from(number.max(1)));
        self.before = Some(picture.clone());
        Ok(found)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pictures with samples that look like chance.
    fn noise(format: PixelFormat, width: u32, height: u32, mut state: u32) -> Picture {
        let mut picture = Picture::new(format, width, height).unwrap();
        for sample in picture.planes.iter_mut().flatten() {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            *sample = (state >> 16) as u8;
        }
        picture
    }

    #[test]
    fn histograms_and_differences_are_what_counting_gives() {
        let a = noise(PixelFormat::Yuv420p, 37, 21, 1);
        let b = noise(PixelFormat::Yuv420p, 37, 21, 2);
        for plane in 0..3 {
            let counts = histogram(&a, plane).unwrap();
            let count = |value: u8| a.planes[plane].iter().filter(|&&own| own == value).count();
            assert!((0..=255).all(|value| counts[usize::from(value)] as usize == count(value)));
            let pairs = a.planes[plane].iter().zip(&b.planes[plane]);
            let sum: u64 = pairs.map(|(a, b)| u64::from(a.abs_diff(*b))).sum();
            assert_eq!(difference(&a, &b, plane).unwrap(), (sum, a.planes[plane].len() as u64));
        }
        assert!(difference(&a, &noise(PixelFormat::Yuv420p, 36, 21, 1), 0).is_err());
    }

    #[test]
    fn checksums_are_as_the_rule_says() {
        let picture = noise(PixelFormat::Yuv420p, 25, 7, 3);
        let slow = |data: &[u8]| {
            let (mut a, mut b) = (0u32, 0u32);
            for &byte in data {
                a = (a + u32::from(byte)) % 65_521;
                b = (b + a) % 65_521;
            }
            b << 16 | a
        };
        let (all, planes) = checksums(&picture).unwrap();
        assert_eq!(all, slow(&picture.planes.concat()));
        assert_eq!(planes, picture.planes.iter().map(|p| slow(p)).collect::<Vec<_>>());
    }

    #[test]
    fn profiles_are_means() {
        let mut picture = Picture::new(PixelFormat::Yuv420p, 8, 4).unwrap();
        picture.planes[0][8..16].fill(200);
        picture.planes[0][3] = 80;
        let (rows, columns) = profiles(&picture).unwrap();
        assert_eq!(rows, [10, 200, 0, 0]);
        assert_eq!(columns, [50, 50, 50, 70, 50, 50, 50, 50]);
    }

    #[test]
    fn signals_have_tenths_and_angles() {
        let mut picture = Picture::new(PixelFormat::Yuv420p, 20, 10).unwrap();
        for (at, sample) in picture.planes[0].iter_mut().enumerate() {
            *sample = at as u8;
        }
        picture.planes[1].fill(128);
        picture.planes[2].fill(228);
        let mut meter = SignalMeter::new();
        let found = meter.measure(&picture).unwrap();
        let luma = found.planes[0];
        assert_eq!((luma.least, luma.low, luma.high, luma.most), (0, 19, 179, 199));
        assert_eq!(luma.mean, 99.5);
        assert_eq!(found.planes[3].low, 100);
        assert_eq!(found.hue, (180, 180.0));
        assert_eq!(found.changes, [0.0; 3]);
        assert_eq!(found.bits, [8, 1, 4]);
        picture.planes[0].iter_mut().for_each(|sample| *sample += 2);
        assert_eq!(meter.measure(&picture).unwrap().changes, [2.0, 0.0, 0.0]);
    }
}
