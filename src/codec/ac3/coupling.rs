//! Coupling, clause 6.4, and enhanced coupling, clause E.2.5: high
//! frequencies that several channels have in common, and how loud they are in
//! each.

use super::bits::BitReader;
use super::mantissas::{Noise, SCALE};

/// The first bin of each sub-band of normal coupling.
const fn first_bin(sub_band: usize) -> usize {
    37 + 12 * sub_band
}

/// The first bin of each sub-band of enhanced coupling (table E.2.9).
#[rustfmt::skip]
const ENHANCED_BINS: [u8; 23] = [
    13, 19, 25, 31, 37, 49, 61, 73, 85, 97, 109, 121,
    133, 145, 157, 169, 181, 193, 205, 217, 229, 241, 253,
];

/// The most sub-bands there are, and so the most bands.
pub(super) const BANDS: usize = 22;

/// Which sub-bands belong to the band of the one below them, if an E-AC-3
/// frame does not say (tables E.1.13 and E.1.14).
const fn joined<const N: usize>(sub_bands: [usize; N]) -> [bool; BANDS] {
    let mut structure = [false; BANDS];
    let mut i = 0;
    while i < N {
        structure[sub_bands[i]] = true;
        i += 1;
    }
    structure
}
const DEFAULT: [bool; BANDS] = joined([8, 10, 11, 13, 14, 15, 16, 17]);
const ENHANCED_DEFAULT: [bool; BANDS] = joined([9, 11, 13, 15, 16, 17, 19, 20, 21]);

/// The coupled part of the spectrum.
#[derive(Clone)]
pub(super) struct Coupling {
    pub(super) in_use: bool,
    /// Whether it is enhanced coupling, which has a finer scale for the
    /// loudness and reaches lower.
    pub(super) enhanced: bool,
    /// The code for where it begins.
    begin_code: u32,
    /// The bins.
    pub(super) start: usize,
    pub(super) end: usize,
    structure: [bool; BANDS],
    enhanced_structure: [bool; BANDS],
    /// How many bands there are, and the bin after each.
    pub(super) bands: usize,
    ends: [u8; BANDS],
    phase_flags: bool,
    /// The bands of the right channel that have the opposite sign.
    phase: [bool; BANDS],
}

/// How loud the coupled part is in one channel, by band.
pub(super) type Coordinates = [f32; BANDS];

impl Coupling {
    /// As it is at the start of a frame.
    pub(super) fn new() -> Self {
        Coupling {
            in_use: false,
            enhanced: false,
            begin_code: 0,
            start: 0,
            end: 0,
            structure: DEFAULT,
            enhanced_structure: ENHANCED_DEFAULT,
            bands: 0,
            ends: [0; BANDS],
            phase_flags: false,
            phase: [false; BANDS],
        }
    }

    /// Coupling is not used from here on.
    pub(super) fn turn_off(&mut self) {
        self.in_use = false;
        self.enhanced = false;
        self.phase_flags = false;
    }

    /// Reads which channels are coupled, and where, in an AC-3 block.
    /// `stereo` is for two channels of one programme.
    pub(super) fn read(
        &mut self,
        r: &mut BitReader,
        stereo: bool,
        coupled: &mut [bool],
    ) -> Option<()> {
        self.in_use = true;
        for coupled in coupled {
            *coupled = r.flag();
        }
        self.phase_flags = stereo && r.flag();
        self.begin_code = r.read(4);
        let begin = self.begin_code as usize;
        let end = r.read(4) as usize + 3;
        for sub_band in begin + 1..end {
            self.structure[sub_band] = r.flag();
        }
        self.set_bands(begin, end)
    }

    /// The same for E-AC-3. `extension` is the bin where spectral extension
    /// begins, if it is in use: coupling ends there.
    pub(super) fn read_enhanced(
        &mut self,
        r: &mut BitReader,
        stereo: bool,
        coupled: &mut [bool],
        extension: Option<usize>,
    ) -> Option<()> {
        self.in_use = true;
        self.enhanced = r.flag();
        for coupled in coupled {
            *coupled = stereo || r.flag();
        }
        if self.enhanced {
            self.phase_flags = false;
            self.begin_code = r.read(4);
            let begin = match self.begin_code as usize {
                code @ 0..3 => code * 2,
                code @ 3..13 => code + 2,
                code => code * 2 - 10,
            };
            let end = match extension {
                Some(bin) => ENHANCED_BINS.iter().position(|&b| usize::from(b) == bin)?,
                None => r.read(4) as usize + 7,
            };
            if r.flag() {
                for sub_band in (begin + 1).max(9)..end {
                    self.enhanced_structure[sub_band] = r.flag();
                }
            }
            self.set_bands(begin, end)
        } else {
            self.phase_flags = stereo && r.flag();
            self.begin_code = r.read(4);
            let begin = self.begin_code as usize;
            let end = match extension {
                // No sub-band is left if the extension begins below bin 37.
                Some(bin) => bin.checked_sub(first_bin(0))? / 12,
                None => r.read(4) as usize + 3,
            };
            if r.flag() {
                for sub_band in begin + 1..end {
                    self.structure[sub_band] = r.flag();
                }
            }
            self.set_bands(begin, end)
        }
    }

    fn set_bands(&mut self, begin: usize, end: usize) -> Option<()> {
        if begin >= end {
            return None;
        }
        let bin = |sub_band: usize| {
            if self.enhanced {
                usize::from(ENHANCED_BINS[sub_band])
            } else {
                first_bin(sub_band)
            }
        };
        let structure = if self.enhanced { &self.enhanced_structure } else { &self.structure };
        self.start = bin(begin);
        self.end = bin(end);
        self.bands = 0;
        for (sub_band, &joined) in structure.iter().enumerate().take(end).skip(begin) {
            if sub_band == begin || !joined {
                self.bands += 1;
            }
            self.ends[self.bands - 1] = bin(sub_band + 1) as u8;
        }
        Some(())
    }

    /// Reads the coordinates of one channel, clause 6.4.3.
    pub(super) fn read_coordinates(&self, r: &mut BitReader, out: &mut Coordinates) {
        let master = 3 * r.read(2) as usize;
        for out in &mut out[..self.bands] {
            let exponent = r.read(4) as usize;
            let mantissa = r.read(4) as f32;
            let mantissa =
                if exponent == 15 { mantissa / 16.0 } else { (mantissa + 16.0) / 32.0 };
            *out = 8.0 * mantissa * SCALE[exponent + master];
        }
    }

    /// Reads the amplitudes of one channel of enhanced coupling, clause
    /// E.2.5.5.1: steps of a quarter of 6 dB down from 1.
    pub(super) fn read_amplitudes(&self, r: &mut BitReader, out: &mut Coordinates) {
        for out in &mut out[..self.bands] {
            let code = r.read(5) as usize;
            // Table E.2.10. Its first mantissa is a whole, all others of the
            // same kind are half of one, a step further.
            let mantissa = [32, 27, 23, 19][code % 4];
            *out = match code {
                31 => 0.0,
                _ => mantissa as f32 / 32.0 * SCALE[code / 4],
            };
        }
    }

    /// Reads which bands of the right channel change their sign, if there is
    /// such a thing here.
    pub(super) fn read_phase(&mut self, r: &mut BitReader) {
        if self.phase_flags {
            for phase in &mut self.phase[..self.bands] {
                *phase = r.flag();
            }
        }
    }

    /// Bands of `rematrixing` flags in a block, clauses 4.3.3 and E.2.3.2.
    pub(super) fn sum_bands(&self) -> usize {
        match (self.enhanced, self.begin_code) {
            (false, 0) => 2,
            (false, 1..3) => 3,
            (true, code @ 0..3) => code as usize,
            (true, 3..5) => 3,
            _ => 4,
        }
    }

    /// Makes the coupled part of channel `index` from the coupling channel,
    /// clause 6.4.3, with noise of its own where that has no mantissas.
    pub(super) fn apply(
        &self,
        index: usize,
        coordinates: &Coordinates,
        shared: &Shared,
        mut noise: Option<&mut Noise>,
        out: &mut [f32; 256],
    ) {
        let mut start = self.start;
        for (band, &coordinate) in coordinates.iter().enumerate().take(self.bands) {
            let end = usize::from(self.ends[band]);
            let mut gain = coordinate;
            if index == 1 && self.phase_flags && self.phase[band] {
                gain = -gain;
            }
            for (out, value) in out[start..end].iter_mut().zip(&shared.values[start..end]) {
                *out = value * gain;
            }
            if let Some(noise) = &mut noise {
                noise.fill(
                    &shared.quantizers[start..end],
                    &shared.exponents[start..end],
                    gain * shared.noise_level,
                    &mut out[start..end],
                );
            }
            start = end;
        }
    }
}

/// The coupling channel.
pub(super) struct Shared<'a> {
    pub(super) values: &'a [f32; 256],
    pub(super) quantizers: &'a [u8],
    pub(super) exponents: &'a [u8],
    /// How loud the noise in place of its mantissas is, 1 for the usual.
    pub(super) noise_level: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bits from a text of zeros and ones; blanks do not count.
    fn bits(text: &str) -> Vec<u8> {
        let digits: Vec<u8> =
            text.bytes().filter(|b| !b.is_ascii_whitespace()).map(|b| b - b'0').collect();
        digits
            .chunks(8)
            .map(|byte| byte.iter().enumerate().fold(0, |sum, (i, bit)| sum | bit << (7 - i)))
            .collect()
    }

    #[test]
    fn sub_bands_join_to_bands() {
        // Three channels, the last two coupled, from sub-band 2 up to 6, of
        // which 4 and 5 belong to 3.
        let data = bits("011 0010 0100 0110");
        let mut r = BitReader::new(&data);
        let mut coupling = Coupling::new();
        let mut coupled = [true; 3];
        coupling.read(&mut r, false, &mut coupled).unwrap();
        assert_eq!(coupled, [false, true, true]);
        assert_eq!((coupling.start, coupling.end), (61, 121));
        assert_eq!(coupling.bands, 3);
        assert_eq!(coupling.ends[..3], [73, 109, 121]);
        assert_eq!(r.position(), 15);
        assert_eq!(coupling.sum_bands(), 3);
        // Beginning after its end.
        let data = bits("011 0101 0011 0000");
        assert!(coupling.read(&mut BitReader::new(&data), false, &mut coupled).is_some());
        let data = bits("011 0101 0010 0000");
        assert!(coupling.read(&mut BitReader::new(&data), false, &mut coupled).is_none());
    }

    #[test]
    fn enhanced_frames_have_a_structure_to_start_with() {
        let mut coupling = Coupling::new();
        let mut coupled = [false; 2];
        // Normal, no phase flags, from 6 up to the end, no structure.
        let data = bits("0 0 0110 1111 0");
        coupling.read_enhanced(&mut BitReader::new(&data), true, &mut coupled, None).unwrap();
        assert_eq!(coupled, [true; 2]);
        assert_eq!(coupling.bands, 4);
        assert_eq!(coupling.ends[..4], [121, 145, 181, 253]);
    }

    #[test]
    fn sums_go_as_far_as_the_coupling_begins() {
        let mut coupling = Coupling::new();
        let mut bands = |enhanced| -> Vec<usize> {
            coupling.enhanced = enhanced;
            let counts = (0..6).map(|code| {
                coupling.begin_code = code;
                coupling.sum_bands()
            });
            counts.collect()
        };
        assert_eq!(bands(false), [2, 3, 3, 4, 4, 4]);
        assert_eq!(bands(true), [0, 1, 2, 3, 3, 4]);
    }

    #[test]
    fn a_coordinate_is_a_small_float() {
        let mut coupling = Coupling::new();
        coupling.bands = 3;
        // Master 1, so everything is 3 steps lower.
        let data = bits("01 0000 0000 0010 1111 1111 1000");
        let mut out = [0.0; BANDS];
        coupling.read_coordinates(&mut BitReader::new(&data), &mut out);
        assert_eq!(out[..3], [0.5, 31.0 / 32.0 / 4.0, 0.5 / 32768.0]);
        // 0 dB, one step less, 6 dB less, nothing.
        coupling.bands = 4;
        let data = bits("00000 00001 00100 11111");
        coupling.read_amplitudes(&mut BitReader::new(&data), &mut out);
        assert_eq!(out[..4], [1.0, 27.0 / 32.0, 0.5, 0.0]);
    }

    #[test]
    fn every_channel_gets_its_own_noise_and_sign() {
        let mut coupling = Coupling::new();
        let data = bits("11 1 0000 0000 00");
        coupling.read(&mut BitReader::new(&data), true, &mut [false; 2]).unwrap();
        coupling.read_phase(&mut BitReader::new(&bits("010")));
        let mut values = [0.25; 256];
        values[40] = 0.0;
        let mut quantizers = [3; 256];
        quantizers[40] = 0;
        let shared = Shared { values: &values, quantizers: &quantizers, exponents: &[1; 256], noise_level: 1.0 };
        let mut coordinates = [0.0; BANDS];
        coordinates[..3].copy_from_slice(&[1.0, 2.0, 4.0]);
        let mut noise = Noise::new(5);
        let mut out = [[7.0; 256]; 2];
        for (index, out) in out.iter_mut().enumerate() {
            coupling.apply(index, &coordinates, &shared, Some(&mut noise), out);
        }
        assert_eq!([36, 37, 49, 61, 73].map(|bin| out[0][bin]), [7.0, 0.25, 0.5, 1.0, 7.0]);
        assert_eq!([36, 37, 49, 61, 73].map(|bin| out[1][bin]), [7.0, 0.25, -0.5, 1.0, 7.0]);
        assert!(out[0][40] != out[1][40] && out[0][40].abs() < 0.36);
        coupling.apply(0, &coordinates, &shared, None, &mut out[0]);
        assert_eq!(out[0][40], 0.0);
    }
}
