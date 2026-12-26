//! The LZW compression of GIF89a, Appendix F.

/// Codes have 12 bits at most.
const MOST_CODES: usize = 4096;

/// Expand the codes in `data` until `limit` samples are there. `first_size` is
/// the size that the file gives, 2 to 8 for whole files. Returns the samples,
/// fewer when the data ends early or is wrong.
pub(super) fn expand(data: &[u8], first_size: u32, limit: usize) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(limit.min(data.len() * 32));
    let clear = 1usize << first_size;
    let end = clear + 1;
    // Each code stands for samples that have been written already, one more
    // than the code before it did: where they start, and how many.
    let mut strings = [(0u32, 0u16); MOST_CODES];
    let mut count = end + 1;
    let mut size = first_size + 1;
    let mut before: Option<(usize, usize)> = None;
    let (mut buffer, mut loaded) = (0u32, 0);
    let mut bytes = data.iter();
    while out.len() < limit {
        while loaded < size {
            let Some(&byte) = bytes.next() else { return out };
            buffer |= u32::from(byte) << loaded;
            loaded += 8;
        }
        let code = (buffer & ((1 << size) - 1)) as usize;
        buffer >>= size;
        loaded -= size;
        if code == clear {
            (count, size, before) = (end + 1, first_size + 1, None);
            continue;
        }
        if code == end {
            return out;
        }
        // The code after this string is made of it and the sample behind it.
        // Once there are 4096 codes, no more are made until the next clear
        // code.
        if let Some((start, length)) = before {
            if count < MOST_CODES {
                strings[count] = (start as u32, length as u16 + 1);
                count += 1;
                if count == 1 << size && size < 12 {
                    size += 1;
                }
            }
        }
        let start = out.len();
        if code < clear {
            out.push(code as u8);
        } else if code < count {
            let (from, length) = strings[code];
            let (from, length) = (from as usize, usize::from(length));
            if from + length <= start {
                out.extend_from_within(from..from + length);
            } else {
                // The string of this very code: its last sample is its first.
                out.extend_from_within(from..start);
                out.push(out[from]);
            }
        } else {
            return out;
        }
        before = Some((start, out.len() - start));
    }
    out.truncate(limit);
    out
}

/// What a pixel may be written as: its colour, or also the transparent one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Choice {
    pub sample: u8,
    /// The same picture comes out with the transparent colour here.
    pub is_same: bool,
}

/// Slots of the table of strings, a few times as many as there are codes.
const SLOTS: usize = 1 << 14;

/// The strings that have a code: from the code of a string and the sample
/// after it to the code of both.
struct Strings {
    /// The key from bit 12, and the code.
    slots: Box<[u32; SLOTS]>,
}

impl Strings {
    const EMPTY: u32 = u32::MAX;

    /// The slot that has this string, or the one to put it in.
    #[inline]
    fn slot(&self, code: usize, sample: u8) -> (usize, Option<usize>) {
        let key = (code as u32) << 8 | u32::from(sample);
        let mut slot = (key.wrapping_mul(0x9E37_79B1) >> 18) as usize;
        loop {
            let entry = self.slots[slot];
            if entry == Self::EMPTY {
                return (slot, None);
            }
            if entry >> 12 == key {
                return (slot, Some((entry & 0xFFF) as usize));
            }
            slot = (slot + 1) % SLOTS;
        }
    }
}

/// Compress pixels to codes for samples of `first_size` bits. Where a pixel
/// has two choices, take the one that makes the string longer.
///
/// A full table of strings is either thrown away at once, or kept for as long
/// as it does well. Which is better depends on the picture.
pub(super) fn compress(pixels: &[Choice], transparent: u8, first_size: u32) -> Vec<u8> {
    let kept = compress_with(pixels, transparent, first_size, true);
    if kept.len() < MOST_CODES {
        // The table was never full.
        return kept;
    }
    let renewed = compress_with(pixels, transparent, first_size, false);
    if renewed.len() < kept.len() { renewed } else { kept }
}

fn compress_with(
    pixels: &[Choice],
    transparent: u8,
    first_size: u32,
    is_kept: bool,
) -> Vec<u8> {
    let clear = 1usize << first_size;
    let end = clear + 1;
    let mut strings = Strings { slots: Box::new([Strings::EMPTY; SLOTS]) };
    let mut writer = Writer { out: Vec::with_capacity(pixels.len() / 4), buffer: 0, loaded: 0 };
    let mut size = first_size + 1;
    let mut count = end + 1;
    writer.put(clear, size);

    // Pixels per code since the last clear code, to notice when the strings no
    // longer fit the picture.
    let mut since = Efficiency::default();
    let mut at = 0;
    while at < pixels.len() {
        let start = at;
        let first = pixels[at];
        // A run of unchanged pixels goes on as such.
        let sample = if first.is_same { transparent } else { first.sample };
        let mut code = usize::from(sample);
        at += 1;
        let mut free = None;
        while let Some(&next) = pixels.get(at) {
            let (slot, found) = if next.is_same {
                let seen = strings.slot(code, transparent);
                if seen.1.is_some() {
                    seen
                } else {
                    let other = strings.slot(code, next.sample);
                    if other.1.is_some() { other } else { seen }
                }
            } else {
                strings.slot(code, next.sample)
            };
            let Some(found) = found else {
                let sample = if next.is_same { transparent } else { next.sample };
                free = Some((slot, (code as u32) << 8 | u32::from(sample)));
                break;
            };
            code = found;
            at += 1;
        }
        writer.put(code, size);
        if count < MOST_CODES {
            if let Some((slot, key)) = free {
                strings.slots[slot] = key << 12 | count as u32;
            }
            // The decoder is one string behind, and changes the size when it
            // has made the last code of the old one.
            if count == 1 << size {
                size += 1;
            }
            count += 1;
        } else if (!is_kept || since.has_fallen(at - start)) && at < pixels.len() {
            writer.put(clear, size);
            strings.slots.fill(Strings::EMPTY);
            (count, size, since) = (end + 1, first_size + 1, Efficiency::default());
        }
    }
    writer.put(end, size);
    writer.finish()
}

/// Watches how many pixels a code takes once the table is full.
#[derive(Debug, Clone, Copy, Default)]
struct Efficiency {
    codes: usize,
    pixels: usize,
    /// The most pixels that a group of codes took.
    best: usize,
}

impl Efficiency {
    /// Codes in a group.
    const GROUP: usize = 256;

    /// Count a code, and say whether the table has become worse than it was.
    fn has_fallen(&mut self, pixels: usize) -> bool {
        self.codes += 1;
        self.pixels += pixels;
        if self.codes < Self::GROUP {
            return false;
        }
        let is_worse = 10 * self.pixels < 9 * self.best;
        self.best = self.best.max(self.pixels);
        (self.codes, self.pixels) = (0, 0);
        is_worse
    }
}

/// Codes one after another from the lowest bit of each byte.
struct Writer {
    out: Vec<u8>,
    buffer: u32,
    loaded: u32,
}

impl Writer {
    fn put(&mut self, code: usize, size: u32) {
        self.buffer |= (code as u32) << self.loaded;
        self.loaded += size;
        while self.loaded >= 8 {
            self.out.push(self.buffer as u8);
            self.buffer >>= 8;
            self.loaded -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.loaded > 0 {
            self.out.push(self.buffer as u8);
        }
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(samples: &[u8]) -> Vec<Choice> {
        samples.iter().map(|&sample| Choice { sample, is_same: false }).collect()
    }

    fn noise(count: usize, below: u32) -> Vec<u8> {
        let mut state = 1u32;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 16) % below) as u8
            })
            .collect()
    }

    #[test]
    fn a_short_string_has_the_known_codes() {
        // Ten equal samples: clear, 1, 6 (two), 7 (three), 8 (four), end. The
        // codes have three bits, and four from the one after code 7 was made.
        let packed = compress(&plain(&[1; 10]), 0, 2);
        let mut writer = Writer { out: Vec::new(), buffer: 0, loaded: 0 };
        for (code, size) in [(4, 3), (1, 3), (6, 3), (7, 3), (8, 4), (5, 4)] {
            writer.put(code, size);
        }
        assert_eq!(packed, writer.finish());
        assert_eq!(expand(&packed, 2, 100), [1; 10]);
    }

    #[test]
    fn everything_comes_back() {
        for size in 2..=8 {
            for count in [0, 1, 2, 3, 4, 5, 100, 5000, 60_000] {
                for below in [1, 2, 1 << size] {
                    let samples = noise(count, below);
                    let packed = compress(&plain(&samples), 0, size);
                    assert!(expand(&packed, size, count + 1) == samples, "{size} {count} {below}");
                }
            }
        }
        // Long enough to fill the table, and one that changes its nature.
        let mut samples = vec![7; 300_000];
        samples.extend(noise(300_000, 250));
        samples.extend((0..300_000).map(|i| (i / 3 % 50) as u8));
        let packed = compress(&plain(&samples), 0, 8);
        assert!(expand(&packed, 8, 900_000) == samples);
        assert_eq!(expand(&packed, 8, 299_999).len(), 299_999);
        // A table that does well stays, and one that does badly goes.
        for (samples, is_kept) in [(noise(300_000, 2), true), (samples, false)] {
            let ways = [true, false].map(|kept| compress_with(&plain(&samples), 0, 8, kept).len());
            assert_eq!(ways[0] < ways[1], is_kept);
        }
    }

    #[test]
    fn unchanged_pixels_may_be_either() {
        let samples = noise(20_000, 9);
        let same = noise(20_000, 3);
        let pixels: Vec<Choice> = samples
            .iter()
            .zip(&same)
            .map(|(&sample, &same)| Choice { sample, is_same: same > 0 })
            .collect();
        let packed = compress(&pixels, 200, 8);
        let got = expand(&packed, 8, 30_000);
        assert_eq!(got.len(), pixels.len());
        let is_right = |(got, pixel): (&u8, &Choice)| {
            *got == pixel.sample || (pixel.is_same && *got == 200)
        };
        assert!(got.iter().zip(&pixels).all(is_right));
        assert!(packed.len() < compress(&plain(&samples), 200, 8).len());
    }

    #[test]
    fn damaged_codes_end_the_data() {
        // Code 7 before there is a code 6.
        let mut writer = Writer { out: Vec::new(), buffer: 0, loaded: 0 };
        for code in [4, 1, 7, 1] {
            writer.put(code, 3);
        }
        assert_eq!(expand(&writer.finish(), 2, 100), [1]);
        assert_eq!(expand(&[], 8, 100), []);
    }
}
