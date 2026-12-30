//! `individual_channel_stream()` of ISO/IEC 14496-3, subpart 4 (section
//! 4.4.2.7, tables 4.50 to 4.58): `ics_info()`, `section_data()`,
//! `scale_factor_data()`, `pulse_data()`, `tns_data()` and `spectral_data()`.
//!
//! Every count and index read here is checked against the tables before it
//! is used, so a damaged stream gives an error, never a panic.

use super::bits::BitReader;
use super::filterbank::WindowSequence;
use super::huffman;
use super::tables::{
    SWB_OFFSET_LONG, SWB_OFFSET_SHORT, TNS_MAX_BANDS_LONG, TNS_MAX_BANDS_SHORT,
    TNS_MAX_ORDER_LONG,
};
use crate::Error;

fn damaged(what: &str) -> Error {
    Error::Decode(format!("AAC {what}"))
}

/// Most scale factor bands in one window: 51, at 32 kHz.
pub(crate) const MAX_BANDS: usize = 51;

/// Section codebooks with a meaning besides a spectrum codebook (table 4.73).
pub(crate) const ZERO_HCB: u8 = 0;
pub(crate) const ESC_HCB: u8 = 11;
pub(crate) const NOISE_HCB: u8 = 13;
pub(crate) const INTENSITY_HCB2: u8 = 14;
pub(crate) const INTENSITY_HCB: u8 = 15;

/// `ics_info()` and what follows from it.
#[derive(Debug, Clone)]
pub(crate) struct IcsInfo {
    pub sequence: WindowSequence,
    /// `window_shape`: true for KBD, false for sine.
    pub kbd: bool,
    pub max_sfb: usize,
    /// Windows in each window group; one group of one window for long
    /// windows.
    pub group_lengths: Vec<usize>,
    /// Band offsets within one window, `num_swb + 1` values.
    pub swb_offset: &'static [u16],
    /// `TNS_MAX_BANDS` for this window length and rate.
    pub tns_max_bands: usize,
}

impl IcsInfo {
    pub(crate) fn num_windows(&self) -> usize {
        if self.sequence == WindowSequence::EightShort {
            8
        } else {
            1
        }
    }

    pub(crate) fn num_swb(&self) -> usize {
        self.swb_offset.len() - 1
    }

    /// Spectral lines in one window: 1024 or 128.
    pub(crate) fn window_length(&self) -> usize {
        1024 / self.num_windows()
    }

    /// Read `ics_info()`.
    pub(crate) fn read(r: &mut BitReader<'_>, sampling_index: usize) -> Result<IcsInfo, Error> {
        let _ics_reserved_bit = r.read_bit()?;
        let sequence = WindowSequence::from_bits(r.read(2)?);
        let kbd = r.read_bit()?;
        let info = if sequence == WindowSequence::EightShort {
            let max_sfb = r.read(4)? as usize;
            let grouping = r.read(7)?;
            let mut group_lengths = vec![1];
            // Each bit, first to last, says whether the next window joins
            // the group before it.
            for i in (0..7).rev() {
                match group_lengths.last_mut() {
                    Some(last) if grouping >> i & 1 == 1 => *last += 1,
                    _ => group_lengths.push(1),
                }
            }
            IcsInfo {
                sequence,
                kbd,
                max_sfb,
                group_lengths,
                swb_offset: SWB_OFFSET_SHORT[sampling_index],
                tns_max_bands: usize::from(TNS_MAX_BANDS_SHORT[sampling_index]),
            }
        } else {
            let max_sfb = r.read(6)? as usize;
            if r.read_bit()? {
                return Err(damaged("LC stream sends predictor data"));
            }
            IcsInfo {
                sequence,
                kbd,
                max_sfb,
                group_lengths: vec![1],
                swb_offset: SWB_OFFSET_LONG[sampling_index],
                tns_max_bands: usize::from(TNS_MAX_BANDS_LONG[sampling_index]),
            }
        };
        if info.max_sfb > info.num_swb() {
            return Err(damaged(&format!(
                "max_sfb {} is above the {} bands of the window",
                info.max_sfb,
                info.num_swb()
            )));
        }
        Ok(info)
    }
}

/// One TNS filter of one window, as sent.
#[derive(Debug, Clone, Default)]
pub(crate) struct TnsFilter {
    /// Bands it covers, counted down from the top of the previous filter.
    pub length: usize,
    /// `direction`: true filters from high to low frequencies.
    pub downward: bool,
    /// The dequantised reflection coefficients, `order` of them.
    pub coefficients: Vec<f32>,
}

/// `tns_data()`: the filters of each window.
#[derive(Debug, Clone, Default)]
pub(crate) struct Tns {
    pub windows: Vec<Vec<TnsFilter>>,
}

impl Tns {
    fn read(r: &mut BitReader<'_>, info: &IcsInfo) -> Result<Tns, Error> {
        let short = info.sequence == WindowSequence::EightShort;
        let (filter_bits, length_bits, order_bits) = if short { (1, 4, 3) } else { (2, 6, 5) };
        let mut windows = Vec::with_capacity(info.num_windows());
        for _ in 0..info.num_windows() {
            let count = r.read(filter_bits)?;
            let mut filters = Vec::new();
            if count > 0 {
                let resolution_bits = 3 + r.read(1)?;
                for _ in 0..count {
                    let length = r.read(length_bits)? as usize;
                    let order = r.read(order_bits)? as usize;
                    // Short windows cannot exceed their limit of 7 in 3 bits.
                    if order > TNS_MAX_ORDER_LONG {
                        return Err(damaged(&format!(
                            "TNS order {order} is above the limit of {TNS_MAX_ORDER_LONG}"
                        )));
                    }
                    let mut filter = TnsFilter {
                        length,
                        ..TnsFilter::default()
                    };
                    if order > 0 {
                        filter.downward = r.read_bit()?;
                        let compress = r.read(1)?;
                        let coef_bits = resolution_bits - compress;
                        for _ in 0..order {
                            let raw = r.read(coef_bits)?;
                            filter
                                .coefficients
                                .push(tns_coefficient(raw, coef_bits, resolution_bits));
                        }
                    }
                    filters.push(filter);
                }
            }
            windows.push(filters);
        }
        Ok(Tns { windows })
    }
}

/// Dequantise one TNS coefficient (section 4.6.9.3): `raw` is a
/// two's-complement number of `coef_bits` bits, sent at a resolution of
/// `resolution_bits` (3 or 4).
pub(crate) fn tns_coefficient(raw: u32, coef_bits: u32, resolution_bits: u32) -> f32 {
    let sign_bit = 1u32 << (coef_bits - 1);
    let value = if raw & sign_bit != 0 {
        raw as i32 - (1i32 << coef_bits)
    } else {
        raw as i32
    };
    let steps = f64::from(1u32 << (resolution_bits - 1));
    let half_pi = std::f64::consts::FRAC_PI_2;
    let divisor = if value >= 0 {
        (steps - 0.5) / half_pi
    } else {
        (steps + 0.5) / half_pi
    };
    (f64::from(value) / divisor).sin() as f32
}

/// `pulse_data()`: up to four amplitudes added to the quantised values.
#[derive(Debug, Clone, Default)]
pub(crate) struct Pulses {
    /// `(spectral line, amplitude)` pairs.
    pub pulses: Vec<(usize, i32)>,
}

impl Pulses {
    fn read(r: &mut BitReader<'_>, info: &IcsInfo) -> Result<Pulses, Error> {
        let count = r.read(2)? as usize + 1;
        let start_band = r.read(6)? as usize;
        if start_band >= info.num_swb() {
            return Err(damaged("pulse data starts past the last band"));
        }
        let end = usize::from(info.swb_offset[info.num_swb()]);
        let mut line = usize::from(info.swb_offset[start_band]);
        let mut pulses = Vec::with_capacity(count);
        for _ in 0..count {
            line += r.read(5)? as usize;
            if line >= end {
                return Err(damaged("pulse lies past the last band"));
            }
            let amplitude = r.read(4)? as i32;
            pulses.push((line, amplitude));
        }
        Ok(Pulses { pulses })
    }
}

/// One channel's decoded `individual_channel_stream()`.
#[derive(Debug, Clone)]
pub(crate) struct ChannelStream {
    pub info: IcsInfo,
    /// Section codebook of each band, by window group then band.
    pub band_types: Vec<[u8; MAX_BANDS]>,
    /// By window group then band: the scale factor of a spectrum band, the
    /// intensity position of an intensity band, the noise energy of a noise
    /// band, 0 for a zero band.
    pub scales: Vec<[i32; MAX_BANDS]>,
    pub pulses: Option<Pulses>,
    pub tns: Option<Tns>,
    /// Quantised values, 1024 of them, each window's 128 one after the other.
    pub quantised: Vec<i32>,
}

impl ChannelStream {
    /// Read an `individual_channel_stream()`. A channel of a pair with a
    /// common window passes that pair's `ics_info()`.
    pub(crate) fn read(
        r: &mut BitReader<'_>,
        common: Option<&IcsInfo>,
        sampling_index: usize,
    ) -> Result<ChannelStream, Error> {
        let global_gain = r.read(8)? as i32;
        let info = match common {
            Some(info) => info.clone(),
            None => IcsInfo::read(r, sampling_index)?,
        };
        let band_types = read_section_data(r, &info)?;
        let scales = read_scale_factor_data(r, &info, &band_types, global_gain)?;
        let pulses = if r.read_bit()? {
            if info.sequence == WindowSequence::EightShort {
                return Err(damaged("pulse data in short windows"));
            }
            Some(Pulses::read(r, &info)?)
        } else {
            None
        };
        let tns = if r.read_bit()? {
            Some(Tns::read(r, &info)?)
        } else {
            None
        };
        if r.read_bit()? {
            return Err(Error::Decode("AAC gain control data is not decoded".into()));
        }
        let quantised = read_spectral_data(r, &info, &band_types)?;
        Ok(ChannelStream {
            info,
            band_types,
            scales,
            pulses,
            tns,
            quantised,
        })
    }
}

/// `section_data()`: the codebook of every band of every window group.
fn read_section_data(r: &mut BitReader<'_>, info: &IcsInfo) -> Result<Vec<[u8; MAX_BANDS]>, Error> {
    let length_bits = if info.sequence == WindowSequence::EightShort { 3 } else { 5 };
    let escape = (1u32 << length_bits) - 1;
    let mut band_types = Vec::with_capacity(info.group_lengths.len());
    for _ in 0..info.group_lengths.len() {
        let mut types = [ZERO_HCB; MAX_BANDS];
        let mut band = 0usize;
        // Every pass reads at least 4 + 3 bits, so a damaged stream runs
        // out of data instead of looping.
        while band < info.max_sfb {
            let codebook = r.read(4)? as u8;
            if codebook == 12 {
                return Err(damaged("section uses the reserved codebook 12"));
            }
            let mut length = 0usize;
            loop {
                let increment = r.read(length_bits)?;
                length += increment as usize;
                if increment != escape {
                    break;
                }
                if band + length > info.max_sfb {
                    break;
                }
            }
            let end = band + length;
            if end > info.max_sfb {
                return Err(damaged("section runs past max_sfb"));
            }
            types[band..end].iter_mut().for_each(|t| *t = codebook);
            band = end;
        }
        band_types.push(types);
    }
    Ok(band_types)
}

/// The furthest an intensity position or noise energy may be from 0. Both are
/// exponents in steps of a quarter, and nothing stops a damaged file from
/// adding them up without end: 2^(256 / 4) is far louder than any sound and
/// still leaves an `f32` room to be scaled further.
const LARGEST_STEP: i32 = 256;

/// `scale_factor_data()`: three running values, one for scale factors (from
/// `global_gain`), one for intensity positions (from 0) and one for noise
/// energies (from `global_gain - 90`, its first step sent as 9 raw bits).
fn read_scale_factor_data(
    r: &mut BitReader<'_>,
    info: &IcsInfo,
    band_types: &[[u8; MAX_BANDS]],
    global_gain: i32,
) -> Result<Vec<[i32; MAX_BANDS]>, Error> {
    let mut scale_factor = global_gain;
    let mut position = 0i32;
    let mut noise_energy = global_gain - 90;
    let mut first_noise = true;
    let mut scales = Vec::with_capacity(band_types.len());
    for types in band_types {
        let mut values = [0i32; MAX_BANDS];
        for (value, &band_type) in values.iter_mut().zip(types).take(info.max_sfb) {
            *value = match band_type {
                ZERO_HCB => 0,
                INTENSITY_HCB | INTENSITY_HCB2 => {
                    position += huffman::scale_factor_difference(r)?;
                    position.clamp(-LARGEST_STEP, LARGEST_STEP)
                }
                NOISE_HCB => {
                    if first_noise {
                        first_noise = false;
                        noise_energy += r.read(9)? as i32 - 256;
                    } else {
                        noise_energy += huffman::scale_factor_difference(r)?;
                    }
                    noise_energy.clamp(-LARGEST_STEP, LARGEST_STEP)
                }
                _ => {
                    scale_factor += huffman::scale_factor_difference(r)?;
                    if !(0..=255).contains(&scale_factor) {
                        return Err(damaged(&format!(
                            "scale factor {scale_factor} is outside 0 to 255"
                        )));
                    }
                    scale_factor
                }
            };
        }
        scales.push(values);
    }
    Ok(scales)
}

/// `spectral_data()`: the quantised values of every band with a spectrum
/// codebook. Within a window group each band holds the values of the
/// group's windows one window after the other; they are stored here by
/// window, 128 lines apart.
fn read_spectral_data(
    r: &mut BitReader<'_>,
    info: &IcsInfo,
    band_types: &[[u8; MAX_BANDS]],
) -> Result<Vec<i32>, Error> {
    let mut quantised = vec![0i32; 1024];
    let window_length = info.window_length();
    let mut first_window = 0usize;
    for (&windows, types) in info.group_lengths.iter().zip(band_types) {
        let types = &types[..info.max_sfb];
        let mut band = 0;
        while band < types.len() {
            let codebook = types[band];
            let mut after = band + 1;
            // The lines of a window that share a codebook are read in one go,
            // if those of no other window lie between them.
            while windows == 1 && types.get(after) == Some(&codebook) {
                after += 1;
            }
            let start = usize::from(info.swb_offset[band]);
            let end = usize::from(info.swb_offset[after]);
            band = after;
            if codebook == ZERO_HCB || codebook > ESC_HCB {
                continue;
            }
            for window in first_window..first_window + windows {
                let base = window * window_length;
                huffman::spectral_lines(codebook, r, &mut quantised[base + start..base + end])?;
            }
        }
        first_window += windows;
    }
    Ok(quantised)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::aac::decoder::tables::SWB_OFFSET_SHORT;

    fn pack(fields: &[(u32, u32)]) -> Vec<u8> {
        let mut bits = Vec::new();
        for &(value, count) in fields {
            for i in (0..count).rev() {
                bits.push(((value >> i) & 1) as u8);
            }
        }
        bits.chunks(8)
            .map(|c| c.iter().enumerate().fold(0u8, |b, (i, &bit)| b | bit << (7 - i)))
            .collect()
    }

    fn long_info(max_sfb: usize) -> IcsInfo {
        IcsInfo {
            sequence: WindowSequence::OnlyLong,
            kbd: false,
            max_sfb,
            group_lengths: vec![1],
            swb_offset: SWB_OFFSET_LONG[3],
            tns_max_bands: 40,
        }
    }

    /// The scale factor codeword for a difference.
    fn sf(difference: i32) -> (u32, u32) {
        let (length, code) = super::super::huffman_tables::SCALE_FACTOR[(difference + 60) as usize];
        (code, u32::from(length))
    }

    #[test]
    fn scale_factor_and_intensity_running_values() {
        // Bands: spectrum, intensity, noise, spectrum, intensity, noise.
        let info = long_info(6);
        let mut types = [ZERO_HCB; MAX_BANDS];
        types[..6].copy_from_slice(&[1, INTENSITY_HCB, NOISE_HCB, 5, INTENSITY_HCB2, NOISE_HCB]);
        let bytes = pack(&[
            sf(-3),
            sf(7),
            (256 + 20, 9),
            sf(5),
            sf(-2),
            sf(-4),
        ]);
        let mut r = BitReader::new(&bytes);
        let scales = read_scale_factor_data(&mut r, &info, &[types], 100).unwrap();
        // Scale factors run from 100, positions from 0, noise from 100 - 90.
        assert_eq!(&scales[0][..6], &[97, 7, 30, 102, 5, 26]);
    }

    #[test]
    fn scale_factor_out_of_range_is_an_error() {
        let info = long_info(2);
        let mut types = [ZERO_HCB; MAX_BANDS];
        types[..2].copy_from_slice(&[1, 1]);
        let bytes = pack(&[sf(-60), sf(-60), (0, 8)]);
        let mut r = BitReader::new(&bytes);
        assert!(read_scale_factor_data(&mut r, &info, &[types], 100).is_err());
    }

    #[test]
    fn section_past_max_sfb_is_an_error() {
        let info = long_info(4);
        // Codebook 1 for 5 bands when max_sfb is 4.
        let bytes = pack(&[(1, 4), (5, 5), (0, 16)]);
        let mut r = BitReader::new(&bytes);
        assert!(read_section_data(&mut r, &info).is_err());
        // Codebook 1 for 2 bands, codebook 0 for 2.
        let bytes = pack(&[(1, 4), (2, 5), (0, 4), (2, 5)]);
        let mut r = BitReader::new(&bytes);
        let types = read_section_data(&mut r, &info).unwrap();
        assert_eq!(&types[0][..5], &[1, 1, 0, 0, 0]);
    }

    #[test]
    fn short_window_grouping() {
        // ics_info: reserved 0, EIGHT_SHORT, sine, max_sfb 3, grouping
        // 0b0110100: windows 0 | 1 2 3 | 4 5 | 6 | 7 ... read from the top bit.
        let bytes = pack(&[(0, 1), (2, 2), (0, 1), (3, 4), (0b0110100, 7)]);
        let mut r = BitReader::new(&bytes);
        let info = IcsInfo::read(&mut r, 3).unwrap();
        assert_eq!(info.group_lengths, [1, 3, 2, 1, 1]);
        assert_eq!(info.num_windows(), 8);
        assert_eq!(info.window_length(), 128);
    }

    #[test]
    fn max_sfb_above_the_table_is_an_error() {
        // ONLY_LONG with max_sfb 50 at 48 kHz, which has 49 bands.
        let bytes = pack(&[(0, 1), (0, 2), (0, 1), (50, 6), (0, 1)]);
        let mut r = BitReader::new(&bytes);
        assert!(IcsInfo::read(&mut r, 3).is_err());
    }

    #[test]
    fn tns_order_above_the_limit_is_an_error() {
        let info = long_info(10);
        // One filter, resolution 4 bits, length 10, order 13.
        let bytes = pack(&[(1, 2), (1, 1), (10, 6), (13, 5), (0, 32)]);
        let mut r = BitReader::new(&bytes);
        assert!(Tns::read(&mut r, &info).is_err());
    }

    #[test]
    fn reads_tns_data_at_three_bit_resolution() {
        let info = IcsInfo {
            sequence: WindowSequence::EightShort,
            kbd: false,
            max_sfb: 14,
            group_lengths: vec![8],
            swb_offset: SWB_OFFSET_SHORT[3],
            tns_max_bands: 14,
        };
        // Window 0: one filter, coef_res 0 (3 bits), length 5, order 2,
        // upward, uncompressed: coefficients 0b011 and 0b101 (3 and -3).
        // Windows 1 to 7: no filter.
        let mut fields = vec![(1, 1), (0, 1), (5, 4), (2, 3), (0, 1), (0, 1), (3, 3), (5, 3)];
        fields.extend(std::iter::repeat_n((0, 1), 7));
        let bytes = pack(&fields);
        let mut r = BitReader::new(&bytes);
        let tns = Tns::read(&mut r, &info).unwrap();
        assert_eq!(r.bits_left(), bytes.len() * 8 - 24);
        let filter = &tns.windows[0][0];
        assert_eq!(filter.length, 5);
        assert!(!filter.downward);
        let half_pi = std::f64::consts::FRAC_PI_2;
        let expected = [(3.0 * half_pi / 3.5).sin(), (-3.0 * half_pi / 4.5).sin()];
        for (got, want) in filter.coefficients.iter().zip(expected) {
            assert!((f64::from(*got) - want).abs() < 1e-7, "{got} vs {want}");
        }
        assert!(tns.windows[1..].iter().all(|w| w.is_empty()));
    }

    #[test]
    fn tns_coefficients_from_the_formula() {
        // 4-bit resolution, uncompressed: 1 is sin(1 / (7.5 / (pi / 2))), -1
        // (0b1111) is sin(-1 / (8.5 / (pi / 2))).
        let half_pi = std::f64::consts::FRAC_PI_2;
        assert!((tns_coefficient(1, 4, 4) as f64 - (half_pi / 7.5).sin()).abs() < 1e-7);
        assert!((tns_coefficient(15, 4, 4) as f64 + (half_pi / 8.5).sin()).abs() < 1e-7);
        // 3-bit resolution compressed to 2 bits: 0b10 is -2.
        assert!((tns_coefficient(2, 2, 3) as f64 + (2.0 * half_pi / 4.5).sin()).abs() < 1e-7);
        assert_eq!(tns_coefficient(0, 3, 3), 0.0);
    }

    #[test]
    fn pulse_past_the_last_band_is_an_error() {
        let info = long_info(49);
        // Four pulses from band 48 (line 928), 31 lines apart, pass 1024.
        let bytes = pack(&[
            (3, 2),
            (48, 6),
            (31, 5),
            (1, 4),
            (31, 5),
            (1, 4),
            (31, 5),
            (1, 4),
            (31, 5),
            (1, 4),
        ]);
        let mut r = BitReader::new(&bytes);
        assert!(Pulses::read(&mut r, &info).is_err());
        // Band 49 is past the 49 bands.
        let bytes = pack(&[(0, 2), (49, 6), (0, 5), (1, 4)]);
        let mut r = BitReader::new(&bytes);
        assert!(Pulses::read(&mut r, &info).is_err());
        let bytes = pack(&[(1, 2), (2, 6), (3, 5), (7, 4), (4, 5), (2, 4)]);
        let mut r = BitReader::new(&bytes);
        let pulses = Pulses::read(&mut r, &info).unwrap();
        assert_eq!(pulses.pulses, [(11, 7), (15, 2)]);
    }
}
