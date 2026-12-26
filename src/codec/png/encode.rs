//! Writing PNG files, still and animated.

use std::time::Duration;

use super::super::deflate::{crc32, zlib_compress};
use super::chunks::write_chunk;
use super::{filters, Effort, Layout, PngInfo, PngPicture, SIGNATURE};
use crate::media::Colour;
use crate::{Error, Result};

/// The most compressed data in one chunk.
const MAX_DATA: usize = 1 << 20;

/// Write a still picture.
pub fn encode(picture: &PngPicture, info: &PngInfo, effort: Effort) -> Result<Vec<u8>> {
    picture.check()?;
    let mut file = begin(picture, info)?;
    let packed = pack(picture, &Region::whole(picture), effort);
    for part in packed.chunks(MAX_DATA) {
        write_chunk(&mut file, b"IDAT", &[part]);
    }
    write_chunk(&mut file, b"IEND", &[]);
    Ok(file)
}

/// The signature, the header and the chunks for `info`.
fn begin(picture: &PngPicture, info: &PngInfo) -> Result<Vec<u8>> {
    let mut file = SIGNATURE.to_vec();
    let colour_type = match picture.layout {
        Layout::Gray => 0,
        Layout::Rgb => 2,
        Layout::GrayAlpha => 4,
        Layout::Rgba => 6,
    };
    let (width, height) = (picture.width.to_be_bytes(), picture.height.to_be_bytes());
    write_chunk(&mut file, b"IHDR", &[&width, &height, &[picture.depth, colour_type, 0, 0, 0]]);
    if let Some(cicp) = info.cicp {
        // The samples are RGB, whatever a video around them was.
        let Colour { primaries, transfer, full_range, .. } = cicp;
        let is_full = u8::from(full_range != Some(false));
        write_chunk(&mut file, b"cICP", &[&[primaries, transfer, 0, is_full]]);
    }
    if let Some(profile) = &info.icc_profile {
        if !(1..80).contains(&profile.name.len()) || profile.name.contains(&0) {
            return Err(Error::Spec("the name of an ICC profile has 1 to 79 characters".into()));
        }
        let packed = zlib_compress(&profile.data, Effort::Normal);
        write_chunk(&mut file, b"iCCP", &[&profile.name, &[0, 0], &packed]);
    }
    if let Some(intent) = info.srgb_intent {
        write_chunk(&mut file, b"sRGB", &[&[intent]]);
    }
    if let Some(gamma) = info.gamma {
        write_chunk(&mut file, b"gAMA", &[&gamma.to_be_bytes()]);
    }
    if let Some(chromaticities) = &info.chromaticities {
        let bytes = chromaticities.map(u32::to_be_bytes);
        write_chunk(&mut file, b"cHRM", &[bytes.as_flattened()]);
    }
    if let Some(aspect) = info.pixel_aspect {
        // Pixels per unit, so the shape is turned around.
        let (across, down) = (aspect.height().to_be_bytes(), aspect.width().to_be_bytes());
        write_chunk(&mut file, b"pHYs", &[&across, &down, &[0]]);
    }
    Ok(file)
}

/// A part of a picture, in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Region {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

impl Region {
    fn whole(picture: &PngPicture) -> Region {
        Region { x: 0, y: 0, width: picture.width as usize, height: picture.height as usize }
    }

    /// The smallest part that holds every difference between two pictures of
    /// the same kind, or one pixel when there is none.
    fn of_changes(new: &PngPicture, old: &PngPicture) -> Region {
        let (row, pixel) = (new.row_size(), new.pixel_size());
        let rows = || new.samples.chunks_exact(row).zip(old.samples.chunks_exact(row));
        let differs = |(new, old): (&[u8], &[u8])| new != old;
        let Some(top) = rows().position(differs) else {
            return Region { x: 0, y: 0, width: 1, height: 1 };
        };
        let bottom = rows().rposition(differs).unwrap_or(top);
        let (mut left, mut right) = (row, 0);
        for (new, old) in rows().take(bottom + 1).skip(top) {
            let mut bytes = new.iter().zip(old);
            let is_change = |(new, old): (&u8, &u8)| new != old;
            if let Some(first) = bytes.position(is_change) {
                left = left.min(first);
            }
            if let Some(last) = new.iter().zip(old).rposition(is_change) {
                right = right.max(last);
            }
        }
        let (left, right) = (left / pixel, right / pixel);
        Region { x: left, y: top, width: right - left + 1, height: bottom - top + 1 }
    }
}

/// Filter and compress a part of a picture.
fn pack(picture: &PngPicture, region: &Region, effort: Effort) -> Vec<u8> {
    let pixel = picture.pixel_size();
    let columns = region.x * pixel..(region.x + region.width) * pixel;
    let rows = picture.samples.chunks_exact(picture.row_size());
    let rows = rows.skip(region.y).take(region.height).map(|row| &row[columns.clone()]);
    // The file has the high byte of 16-bit samples first.
    let swapped: Vec<u8> = if picture.depth == 16 {
        rows.clone().flat_map(|row| row.as_chunks::<2>().0).flat_map(|&[low, high]| [high, low]).collect()
    } else {
        Vec::new()
    };
    let row_size = columns.len();
    let rows: Vec<&[u8]> = if picture.depth == 16 {
        swapped.chunks_exact(row_size).collect()
    } else {
        rows.collect()
    };
    let rows = Rows { rows, zeros: vec![0; row_size], pixel };
    let mut plans = Plan::ALL.to_vec();
    if effort != Effort::Slow || rows.rows.len() * row_size > SMALL {
        // A sample tells well enough which way is the smallest.
        let (share, trial) = match effort {
            Effort::Fast => (32, Effort::Fast),
            Effort::Normal => (8, Effort::Fast),
            Effort::Slow => (4, Effort::Normal),
        };
        let mut least = usize::MAX;
        plans.sort_by_cached_key(|&plan| {
            let sample = rows.sample(plan, share);
            let packed = zlib_compress(&sample, trial).len();
            least = least.min(1000 * packed / sample.len());
            packed
        });
        // Pictures with large flat areas compress fast, and a sample tells
        // less about them.
        let is_flat = least < 50 && effort != Effort::Fast;
        plans.truncate(if is_flat || effort == Effort::Slow { 2 } else { 1 });
    }
    let packed = plans.into_iter().map(|plan| zlib_compress(&rows.filtered(plan), effort));
    packed.min_by_key(Vec::len).expect("there is a way to filter")
}

/// A picture with fewer bytes is compressed in every way there is at
/// [`Effort::Slow`].
const SMALL: usize = 1 << 17;

/// How to choose the filters of a picture. What is best depends on much more
/// than the size of the numbers a filter leaves: grain, flat areas and samples
/// that were once doubled each favour another one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Plan {
    /// For each row the one that looks best.
    ByRow,
    /// The same one everywhere.
    Only(u8),
}

impl Plan {
    /// Those that are most often right come first.
    const ALL: [Plan; 6] = [
        Plan::Only(filters::PAETH),
        Plan::ByRow,
        Plan::Only(filters::SUB),
        Plan::Only(filters::UP),
        Plan::Only(filters::NONE),
        Plan::Only(filters::AVERAGE),
    ];
}

/// The rows of a picture or of a part of one, as the file has them.
struct Rows<'a> {
    rows: Vec<&'a [u8]>,
    /// The row above the first (clause 9.2).
    zeros: Vec<u8>,
    /// Bytes from one pixel to the next.
    pixel: usize,
}

impl Rows<'_> {
    fn filtered(&self, plan: Plan) -> Vec<u8> {
        self.filter(plan, 0..self.rows.len())
    }

    /// Bands of rows all over the picture, together one in `share` of all.
    fn sample(&self, plan: Plan, share: usize) -> Vec<u8> {
        /// Enough rows for matches with the ones above.
        const BAND: usize = 16;
        let starts = (0..self.rows.len()).step_by(BAND * share);
        self.filter(plan, starts.flat_map(|start| start..(start + BAND).min(self.rows.len())))
    }

    /// Filter rows, each with its filter type in front.
    fn filter(&self, plan: Plan, rows: impl Iterator<Item = usize>) -> Vec<u8> {
        let mut all = Vec::with_capacity(rows.size_hint().0 * (1 + self.zeros.len()));
        let mut results = [const { Vec::new() }; 5];
        for y in rows {
            let above = y.checked_sub(1).map_or(&self.zeros[..], |above| self.rows[above]);
            all.extend_from_slice(match plan {
                Plan::ByRow => filters::best(self.rows[y], above, self.pixel, &mut results),
                Plan::Only(kind) => {
                    filters::apply(kind, self.rows[y], above, self.pixel, &mut results[0]);
                    &results[0]
                }
            });
        }
        all
    }
}

/// Writes an animated PNG (clause 4.9). Every picture is given whole, and
/// stored as the part that differs from the one before.
pub struct AnimationWriter {
    file: Vec<u8>,
    plays: u32,
    effort: Effort,
    info: PngInfo,
    /// Where the `acTL` chunk begins. It has to state the number of frames.
    control: usize,
    before: Option<PngPicture>,
    frames: u32,
    sequence: u32,
}

impl AnimationWriter {
    /// `plays` is how often to show all pictures, and 0 is for ever.
    pub fn new(plays: u32, info: PngInfo, effort: Effort) -> Self {
        AnimationWriter {
            file: Vec::new(),
            plays,
            effort,
            info,
            control: 0,
            before: None,
            frames: 0,
            sequence: 0,
        }
    }

    /// Add a picture to be shown for `delay`. All must have the size, layout
    /// and depth of the first one. A delay is stored as a fraction of two
    /// 16-bit numbers, so it lasts at most 65,535 seconds.
    pub fn push(&mut self, picture: PngPicture, delay: Duration) -> Result<()> {
        picture.check()?;
        let region = match &self.before {
            None => {
                self.file = begin(&picture, &self.info)?;
                self.control = self.file.len();
                write_chunk(&mut self.file, b"acTL", &[&[0; 8]]);
                Region::whole(&picture)
            }
            Some(before) => {
                let kind = |p: &PngPicture| (p.width, p.height, p.layout, p.depth);
                if kind(before) != kind(&picture) {
                    return Err(Error::Spec("the pictures of an animation must be alike".into()));
                }
                Region::of_changes(&picture, before)
            }
        };

        let mut packed = pack(&picture, &region, self.effort);
        let mut is_over = false;
        if let Some(changes) = self.before.as_ref().and_then(|old| changed(&picture, old, &region)) {
            let transparent = pack(&changes, &Region::whole(&changes), self.effort);
            is_over = transparent.len() < packed.len();
            if is_over {
                packed = transparent;
            }
        }

        let (numerator, denominator) = fraction(delay);
        let numbers = [region.width, region.height, region.x, region.y]
            .map(|number| (number as u32).to_be_bytes());
        let sequence = self.next_sequence();
        write_chunk(
            &mut self.file,
            b"fcTL",
            &[
                &sequence,
                numbers.as_flattened(),
                &numerator.to_be_bytes(),
                &denominator.to_be_bytes(),
                // Kept after its time.
                &[0, u8::from(is_over)],
            ],
        );
        for part in packed.chunks(MAX_DATA) {
            if self.frames == 0 {
                write_chunk(&mut self.file, b"IDAT", &[part]);
            } else {
                let sequence = self.next_sequence();
                write_chunk(&mut self.file, b"fdAT", &[&sequence, part]);
            }
        }
        self.before = Some(picture);
        self.frames += 1;
        Ok(())
    }

    fn next_sequence(&mut self) -> [u8; 4] {
        self.sequence += 1;
        (self.sequence - 1).to_be_bytes()
    }

    /// The whole file. There must have been a picture.
    pub fn finish(mut self) -> Result<Vec<u8>> {
        if self.frames == 0 {
            return Err(Error::Encode("an animation needs a picture".into()));
        }
        write_chunk(&mut self.file, b"IEND", &[]);
        let chunk = &mut self.file[self.control + 4..][..4 + 8 + 4];
        chunk[4..8].copy_from_slice(&self.frames.to_be_bytes());
        chunk[8..12].copy_from_slice(&self.plays.to_be_bytes());
        let crc = crc32(&chunk[..12]);
        chunk[12..].copy_from_slice(&crc.to_be_bytes());
        Ok(self.file)
    }
}

/// A part of a picture for blending over the picture before it: what has not
/// changed is transparent. `None` where that is not possible, because there is
/// no alpha, or because it would shine through something new. ffmpeg 8 cannot
/// blend 16-bit samples, so they are left alone too.
fn changed(new: &PngPicture, old: &PngPicture, region: &Region) -> Option<PngPicture> {
    if !matches!(new.layout, Layout::GrayAlpha | Layout::Rgba) || new.depth != 8 {
        return None;
    }
    let (row, pixel) = (new.row_size(), new.pixel_size());
    let alpha = pixel - 1;
    let mut samples = Vec::with_capacity(region.width * region.height * pixel);
    let rows = new.samples.chunks_exact(row).zip(old.samples.chunks_exact(row));
    for (new, old) in rows.skip(region.y).take(region.height) {
        let columns = region.x * pixel..(region.x + region.width) * pixel;
        let pixels = new[columns.clone()].chunks_exact(pixel).zip(old[columns].chunks_exact(pixel));
        for (new, old) in pixels {
            if new == old {
                samples.resize(samples.len() + pixel, 0);
            } else if new[alpha] == 255 {
                samples.extend_from_slice(new);
            } else {
                return None;
            }
        }
    }
    let (width, height) = (region.width as u32, region.height as u32);
    Some(PngPicture { width, height, samples, ..*new })
}

/// The simplest fraction of two 16-bit numbers within a nanosecond of `time`,
/// or the nearest one that fits. These are the convergents of its continued
/// fraction, and at the end a step between two of them.
fn fraction(time: Duration) -> (u16, u16) {
    const SECOND: u128 = 1_000_000_000;
    const MOST: u128 = u16::MAX as u128;
    let time = time.as_nanos();
    if time >= MOST * SECOND {
        return (u16::MAX, 1);
    }
    let (mut rest, mut part) = (time, SECOND);
    let (mut old, mut best) = ((0u128, 1u128), (1u128, 0u128));
    // How far a fraction is from the time, in units of its denominator.
    let error = |(up, down): (u128, u128)| (up * SECOND).abs_diff(time * down);
    while part > 0 {
        let quotient = rest / part;
        let next = (quotient * best.0 + old.0, quotient * best.1 + old.1);
        if next.0 > MOST || next.1 > MOST {
            let steps = (MOST - old.0).checked_div(best.0).unwrap_or(MOST);
            let steps = steps.min((MOST - old.1) / best.1);
            let between = (steps * best.0 + old.0, steps * best.1 + old.1);
            if error(between) * best.1 < error(best) * between.1 {
                best = between;
            }
            break;
        }
        (old, best) = (best, next);
        if error(best) <= best.1 {
            break;
        }
        (rest, part) = (part, rest % part);
    }
    (best.0 as u16, best.1 as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delays_become_simple_fractions() {
        let of = |numerator: u64, denominator: u64| {
            fraction(Duration::from_nanos(numerator * 1_000_000_000 / denominator))
        };
        assert_eq!(of(0, 1), (0, 1));
        assert_eq!(of(1, 25), (1, 25));
        assert_eq!(of(1001, 30_000), (1001, 30_000));
        assert_eq!(of(1001, 24_000), (1001, 24_000));
        assert_eq!(of(7, 100), (7, 100));
        assert_eq!(of(12, 1), (12, 1));
        assert_eq!(of(65_535, 1), (65_535, 1));
        assert_eq!(of(100_000, 1), (65_535, 1));
        // Below the smallest step the nearest is 1/65,535 or 0.
        assert_eq!(fraction(Duration::from_nanos(20)), (0, 1));
        assert_eq!(fraction(Duration::from_nanos(15_000)), (1, 65_535));
        let (numerator, denominator) = fraction(Duration::from_nanos(1_234_567_891));
        assert!((f64::from(numerator) / f64::from(denominator) - 1.234_567_891).abs() < 2e-8);
    }

    #[test]
    fn changes_are_found_exactly() {
        let picture = |change: &[(usize, usize)]| {
            let mut samples = vec![9u8; 20 * 10 * 3];
            for &(x, y) in change {
                samples[(y * 20 + x) * 3 + 2] = 1;
            }
            PngPicture { width: 20, height: 10, layout: Layout::Rgb, depth: 8, samples }
        };
        let old = picture(&[]);
        let region = |x, y, width, height| Region { x, y, width, height };
        assert_eq!(Region::of_changes(&old, &old), region(0, 0, 1, 1));
        assert_eq!(Region::of_changes(&picture(&[(19, 9)]), &old), region(19, 9, 1, 1));
        assert_eq!(Region::of_changes(&picture(&[(3, 4), (7, 2)]), &old), region(3, 2, 5, 3));
        assert_eq!(Region::of_changes(&picture(&[(0, 0), (19, 9)]), &old), region(0, 0, 20, 10));
    }
}
