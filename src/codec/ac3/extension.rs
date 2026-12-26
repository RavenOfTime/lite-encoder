//! Spectral extension, clause E.2.6: high frequencies made out of a copy of
//! lower ones and noise, as loud as the frame says.

use super::bits::BitReader;
use super::mantissas::{Noise, SCALE};

/// The most sub-bands there are, and so the most bands.
const BANDS: usize = 17;

/// The first bin of each sub-band (table E.2.11).
const fn first_bin(sub_band: usize) -> usize {
    25 + 12 * sub_band
}

/// Which sub-bands belong to the band of the one below them, if the frame
/// does not say (table E.1.12).
const DEFAULT: [bool; BANDS] = {
    let mut structure = [false; BANDS];
    let mut sub_band = 8;
    while sub_band < BANDS {
        structure[sub_band] = true;
        sub_band += 2;
    }
    structure
};

/// The part of the spectrum that is made up, the same for all channels that
/// have one.
#[derive(Clone)]
pub(super) struct Extension {
    pub(super) in_use: bool,
    /// The code for where it begins.
    begin_code: u32,
    /// The first bin to copy, the first to make, and the one after the last.
    source: usize,
    pub(super) start: usize,
    end: usize,
    structure: [bool; BANDS],
    bands: usize,
    /// Bins in each band.
    sizes: [u8; BANDS],
}

/// What one channel says about its high frequencies.
#[derive(Clone, Copy, Default)]
pub(super) struct Envelope {
    /// How much of it is copied sound and how much is noise: `spxblnd`.
    blend: u8,
    /// How loud each band is, times the 32 of clause E.2.6.4.3.
    levels: [f32; BANDS],
}

impl Extension {
    /// As it is at the start of a frame.
    pub(super) fn new() -> Self {
        Extension {
            in_use: false,
            begin_code: 0,
            source: 0,
            start: 0,
            end: 0,
            structure: DEFAULT,
            bands: 0,
            sizes: [0; BANDS],
        }
    }

    /// Reads which channels are extended, and where.
    pub(super) fn read(&mut self, r: &mut BitReader, extended: &mut [bool]) -> Option<()> {
        self.in_use = r.flag();
        if !self.in_use {
            extended.fill(false);
            return Some(());
        }
        let mono = extended.len() == 1;
        for extended in extended {
            *extended = mono || r.flag();
        }
        let source = r.read(2) as usize;
        self.begin_code = r.read(3);
        let begin = match self.begin_code as usize {
            code @ 0..6 => code + 2,
            code => code * 2 - 3,
        };
        let end = match r.read(3) as usize {
            code @ 0..3 => code + 5,
            code => code * 2 + 3,
        };
        if source >= begin || begin >= end {
            return None;
        }
        if r.flag() {
            for joined in &mut self.structure[begin + 1..end] {
                *joined = r.flag();
            }
        }
        self.source = first_bin(source);
        self.start = first_bin(begin);
        self.end = first_bin(end);
        self.sizes = [0; BANDS];
        self.bands = 0;
        for sub_band in begin..end {
            if sub_band == begin || !self.structure[sub_band] {
                self.bands += 1;
            }
            self.sizes[self.bands - 1] += 12;
        }
        Some(())
    }

    /// Reads the envelope of one channel, clause E.2.6.3.
    pub(super) fn read_envelope(&self, r: &mut BitReader, envelope: &mut Envelope) {
        envelope.blend = r.read(5) as u8;
        let master = 3 * r.read(2) as usize;
        for level in &mut envelope.levels[..self.bands] {
            let exponent = r.read(4) as usize;
            let mantissa = r.read(2) as f32;
            let mantissa =
                if exponent == 15 { mantissa / 4.0 } else { (mantissa + 4.0) / 8.0 };
            *level = 32.0 * mantissa * SCALE[exponent + master];
        }
    }

    /// Bands of rematrixing flags in a block without coupling, clause E.2.3.2.
    pub(super) fn sum_bands(&self) -> usize {
        if self.begin_code < 2 { 3 } else { 4 }
    }

    /// Makes the high frequencies of a channel from its low ones. With
    /// `attenuation` the borders between them are softened. Without `noise`
    /// its part is left out.
    pub(super) fn apply(
        &self,
        envelope: &Envelope,
        attenuation: Option<u8>,
        mut noise: Option<&mut Noise>,
        spectrum: &mut [f32; 256],
    ) {
        let sizes = self.sizes[..self.bands].iter().map(|&size| usize::from(size));
        // Clause E.2.6.4.1. A band whose copy would run into the new part
        // starts over at the lowest bin.
        let mut wrapped = [false; BANDS];
        let mut from = self.source;
        let mut to = self.start;
        for (size, wrapped) in sizes.clone().zip(&mut wrapped) {
            if from + size > self.start {
                from = self.source;
                *wrapped = true;
            }
            for _ in 0..size {
                if from == self.start {
                    from = self.source;
                }
                spectrum[to] = spectrum[from];
                from += 1;
                to += 1;
            }
        }
        let mut power = [0.0f32; BANDS];
        let mut start = self.start;
        for (size, power) in sizes.clone().zip(&mut power) {
            *power = spectrum[start..start + size].iter().map(|v| v * v).sum::<f32>()
                / size as f32;
            start += size;
        }
        if let Some(code) = attenuation {
            // Table E.2.12, which is this formula: around each border five
            // bins, the middle one the first of its band.
            let step = -f32::from(code + 1) / 15.0;
            let factors = [step.exp2(), (2.0 * step).exp2(), (3.0 * step).exp2()];
            let mut start = self.start;
            wrapped[0] = true;
            for (size, wrapped) in sizes.clone().zip(wrapped) {
                if wrapped {
                    for (offset, value) in spectrum[start - 2..start + 3].iter_mut().enumerate() {
                        *value *= factors[offset.min(4 - offset)];
                    }
                }
                start += size;
            }
        }
        let share = f32::from(envelope.blend) / 32.0;
        let mut start = self.start;
        for ((size, power), level) in sizes.zip(power).zip(envelope.levels) {
            let middle = (start as f32 + 0.5 * size as f32) / self.end as f32;
            let noisy = (middle - share).clamp(0.0, 1.0);
            let copied = (1.0 - noisy).sqrt() * level;
            // Noise that is spread evenly between -1 and 1 has a power of a
            // third.
            let added = (3.0 * noisy * power).sqrt() * level;
            let band = &mut spectrum[start..start + size];
            match &mut noise {
                Some(noise) => {
                    for value in band {
                        *value = *value * copied + noise.next() * added;
                    }
                }
                None => {
                    for value in band {
                        *value *= copied;
                    }
                }
            }
            start += size;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(text: &str) -> Vec<u8> {
        let digits: Vec<u8> =
            text.bytes().filter(|b| !b.is_ascii_whitespace()).map(|b| b - b'0').collect();
        digits
            .chunks(8)
            .map(|byte| byte.iter().enumerate().fold(0, |sum, (i, bit)| sum | bit << (7 - i)))
            .collect()
    }

    /// Copies from sub-band 1, makes 4 to 9: five bands with the structure of
    /// the standard, in which 8 belongs to 7.
    fn example() -> Extension {
        let mut extension = Extension::new();
        let mut extended = [false; 2];
        let data = bits("1 01 01 010 011 0");
        extension.read(&mut BitReader::new(&data), &mut extended).unwrap();
        assert_eq!(extended, [false, true]);
        extension
    }

    #[test]
    fn bands_follow_the_structure() {
        let extension = example();
        assert_eq!((extension.source, extension.start, extension.end), (37, 73, 133));
        assert_eq!(extension.bands, 4);
        assert_eq!(extension.sizes[..4], [12, 12, 12, 24]);
        // One of its own: 5 and 6 belong to 4.
        let mut extension = Extension::new();
        let data = bits("1 11 01 010 011 1 1100");
        extension.read(&mut BitReader::new(&data), &mut [false; 2]).unwrap();
        assert_eq!(extension.sizes[..3], [36, 12, 12]);
        // Copying from sub-band 3 what begins at 2.
        let data = bits("1 11 11 000 011 0");
        assert!(extension.read(&mut BitReader::new(&data), &mut [false; 2]).is_none());
    }

    #[test]
    fn sums_go_as_far_as_the_extension_begins() {
        let mut extension = Extension::new();
        let counts = [0, 1, 2, 7].map(|code| {
            extension.begin_code = code;
            extension.sum_bands()
        });
        assert_eq!(counts, [3, 3, 4, 4]);
    }

    #[test]
    fn copies_start_over_where_they_would_run_into_the_new_part() {
        let extension = example();
        let mut spectrum: [f32; 256] = std::array::from_fn(|bin| bin as f32);
        let mut envelope = Envelope { blend: 31, levels: [0.0; BANDS] };
        envelope.levels[..4].fill(1.0);
        // The highest band is a little noisy even so; look at the others.
        extension.apply(&envelope, None, None, &mut spectrum);
        assert_eq!(spectrum[72], 72.0);
        assert_eq!(spectrum[73..85], std::array::from_fn::<f32, 12, _>(|i| 37.0 + i as f32));
        assert_eq!(spectrum[97..109], std::array::from_fn::<f32, 12, _>(|i| 61.0 + i as f32));
        // 24 bins do not fit in after bin 73, so they start over.
        assert_eq!(spectrum[109], 37.0);
        assert_eq!(spectrum[132], 60.0);
        assert_eq!(spectrum[133], 133.0);

        let mut soft: [f32; 256] = std::array::from_fn(|bin| bin as f32);
        extension.apply(&envelope, Some(4), None, &mut soft);
        let near = |got: f32, want: f32| assert!((got - want).abs() < 1e-3, "{got} {want}");
        near(soft[70], 70.0);
        near(soft[71], 71.0 * 0.793_700_5);
        near(soft[72], 72.0 * 0.629_960_5);
        near(soft[73], 37.0 * 0.5);
        near(soft[74], 38.0 * 0.629_960_5);
        near(soft[75], 39.0 * 0.793_700_5);
        near(soft[76], 40.0);
        // No border at the bands that go on with the copy.
        near(soft[85], 49.0);
        near(soft[108], 72.0 * 0.629_960_5);
        near(soft[109], 37.0 * 0.5);
    }

    #[test]
    fn noise_keeps_the_loudness() {
        let mut extension = example();
        extension.bands = 1;
        extension.sizes[0] = 60;
        // Loud below, so that the copy has a power of 4.
        let mut spectrum = [2.0; 256];
        let mut envelope = Envelope::default();
        let data = bits("00000 01 0010 01");
        extension.read_envelope(&mut BitReader::new(&data), &mut envelope);
        assert_eq!(envelope.levels[0], 32.0 * 5.0 / 8.0 / 32.0);
        let mut power = 0.0;
        for seed in 0..200 {
            spectrum[73..].fill(0.0);
            let mut noise = Noise::new(seed);
            extension.apply(&envelope, None, Some(&mut noise), &mut spectrum);
            power += spectrum[73..133].iter().map(|v| v * v).sum::<f32>() / 60.0 / 200.0;
        }
        assert!((power / (4.0 * 0.625 * 0.625) - 1.0).abs() < 0.03, "{power}");
        // Without noise only the copied part is left: half of 206 / 266.
        extension.apply(&envelope, None, None, &mut spectrum);
        let copied = (1.0f32 - 103.0 / 133.0).sqrt() * 2.0 * 0.625;
        assert!((spectrum[90] - copied).abs() < 1e-5);
    }
}
