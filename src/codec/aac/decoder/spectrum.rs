//! The spectral tools of ISO/IEC 14496-3, subpart 4, in the order a decoder
//! applies them: inverse quantisation with the pulse data added first
//! (sections 4.6.1 and 4.6.3.3), scale factors (4.6.2.3), M/S stereo
//! (4.6.8.1), perceptual noise substitution (4.6.13), intensity stereo
//! (4.6.8.2) and temporal noise shaping (4.6.9).

use std::sync::OnceLock;

use super::huffman::MAX_ESCAPE;
use super::ics::{
    ChannelStream, ESC_HCB, INTENSITY_HCB, INTENSITY_HCB2, MAX_BANDS, NOISE_HCB, ZERO_HCB,
};
use crate::Error;

/// `|x|^(4/3)` for every magnitude the escape codebook can send.
fn power_table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=MAX_ESCAPE)
            .map(|x| f64::from(x).powf(4.0 / 3.0) as f32)
            .collect()
    })
}

/// `sign(x) * |x|^(4/3)`. `x` is at most 8191 in magnitude.
pub(crate) fn inverse_quantise(x: i32) -> f32 {
    let magnitude = power_table()[x.unsigned_abs() as usize];
    if x < 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// `2^(0.25 * (sf - 100))` for a scale factor of 0 to 255.
fn scale_factor_gain(scale_factor: i32) -> f32 {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        (0..256)
            .map(|sf| 2f64.powf(0.25 * f64::from(sf - 100)) as f32)
            .collect()
    });
    table[scale_factor.clamp(0, 255) as usize]
}

/// Whether a band of this type carries spectrum codewords.
fn is_spectrum(band_type: u8) -> bool {
    band_type != ZERO_HCB && band_type <= ESC_HCB
}

/// Add the pulses to the quantised values, inverse quantise and apply the
/// scale factors. Noise and intensity bands stay zero for their own tools.
pub(crate) fn dequantise(stream: &ChannelStream) -> Result<Vec<f32>, Error> {
    let info = &stream.info;
    let mut quantised = stream.quantised.clone();
    if let Some(pulses) = &stream.pulses {
        // Only long windows carry pulses, so the one window group is group 0.
        for &(line, amplitude) in &pulses.pulses {
            let band = info.swb_offset.partition_point(|&o| usize::from(o) <= line) - 1;
            if band >= info.max_sfb || !is_spectrum(stream.band_types[0][band]) {
                continue;
            }
            let value = &mut quantised[line];
            *value += if *value > 0 { amplitude } else { -amplitude };
            if value.abs() > MAX_ESCAPE {
                return Err(Error::Decode("AAC pulse takes a value above 8191".into()));
            }
        }
    }

    let mut spectrum = vec![0f32; 1024];
    let window_length = info.window_length();
    let mut first_window = 0;
    for (group, &windows) in info.group_lengths.iter().enumerate() {
        for band in 0..info.max_sfb {
            if !is_spectrum(stream.band_types[group][band]) {
                continue;
            }
            let gain = scale_factor_gain(stream.scales[group][band]);
            let start = usize::from(info.swb_offset[band]);
            let end = usize::from(info.swb_offset[band + 1]);
            for window in first_window..first_window + windows {
                let base = window * window_length;
                for line in base + start..base + end {
                    spectrum[line] = inverse_quantise(quantised[line]) * gain;
                }
            }
        }
        first_window += windows;
    }
    Ok(spectrum)
}

/// `ms_used` of each band of each window group in a channel pair.
#[derive(Debug, Clone)]
pub(crate) struct MidSideMask {
    pub used: Vec<[bool; MAX_BANDS]>,
}

impl MidSideMask {
    pub(crate) fn none(groups: usize) -> MidSideMask {
        MidSideMask {
            used: vec![[false; MAX_BANDS]; groups],
        }
    }

    /// Whether `ms_used` is set for a band. Window groups the mask does not
    /// cover, as when the two channels of a pair have different windows, are
    /// not set.
    fn is_used(&self, group: usize, band: usize) -> bool {
        self.used.get(group).is_some_and(|bands| bands[band])
    }
}

/// Call `f` with each window's slice of lines of a band, for every band of
/// every window group.
fn for_each_band(stream: &ChannelStream, mut f: impl FnMut(usize, usize, std::ops::Range<usize>)) {
    let info = &stream.info;
    let window_length = info.window_length();
    let mut first_window = 0;
    for (group, &windows) in info.group_lengths.iter().enumerate() {
        for band in 0..info.max_sfb {
            let start = usize::from(info.swb_offset[band]);
            let end = usize::from(info.swb_offset[band + 1]);
            for window in first_window..first_window + windows {
                let base = window * window_length;
                f(group, band, base + start..base + end);
            }
        }
        first_window += windows;
    }
}

/// M/S stereo: in each band marked in the mask, the channels hold mid and
/// side, and become `mid + side` and `mid - side`. Noise and intensity bands
/// are left to their own tools.
pub(crate) fn mid_side(
    left: &mut [f32],
    right: &mut [f32],
    left_stream: &ChannelStream,
    right_stream: &ChannelStream,
    mask: &MidSideMask,
) {
    let special = |t: u8| t == NOISE_HCB || t == INTENSITY_HCB || t == INTENSITY_HCB2;
    for_each_band(left_stream, |group, band, lines| {
        if !mask.is_used(group, band)
            || special(left_stream.band_types[group][band])
            || special(right_stream.band_types[group][band])
        {
            return;
        }
        for line in lines {
            let mid = left[line];
            let side = right[line];
            left[line] = mid + side;
            right[line] = mid - side;
        }
    });
}

/// The noise generator of perceptual noise substitution: a 32-bit linear
/// congruential generator shared by all channels in decoding order.
#[derive(Debug, Clone)]
pub(crate) struct NoiseGenerator {
    state: u32,
}

impl NoiseGenerator {
    /// Any start will do: the standard leaves the generator open (4.6.13).
    pub(crate) const SEED: u32 = 1;

    pub(crate) fn new() -> NoiseGenerator {
        NoiseGenerator::starting_at(Self::SEED)
    }

    pub(crate) fn starting_at(state: u32) -> NoiseGenerator {
        NoiseGenerator { state }
    }

    /// The next value, read as a signed 32-bit number.
    pub(crate) fn next_value(&mut self) -> i32 {
        self.state = self.state.wrapping_mul(1664525).wrapping_add(1013904223);
        self.state as i32
    }
}

/// Perceptual noise substitution: fill each noise band with generator
/// values, one per line in order, scaled so the band's energy is
/// `2^(0.5 * noise_energy)`.
pub(crate) fn noise(spectrum: &mut [f32], stream: &ChannelStream, generator: &mut NoiseGenerator) {
    for_each_band(stream, |group, band, lines| {
        if stream.band_types[group][band] != NOISE_HCB {
            return;
        }
        let mut energy = 0f64;
        for line in lines.clone() {
            let value = generator.next_value() as f32;
            spectrum[line] = value;
            energy += f64::from(value) * f64::from(value);
        }
        if energy == 0.0 {
            return;
        }
        let amplitude = 2f64.powf(0.25 * f64::from(stream.scales[group][band]));
        let scale = (amplitude / energy.sqrt()) as f32;
        for line in lines {
            spectrum[line] *= scale;
        }
    });
}

/// Intensity stereo: each intensity band of the right channel is the left
/// channel's band scaled by `0.5^(0.25 * position)`, with its sign set by the
/// codebook (15 in phase, 14 out of phase) and flipped where `ms_used` is set.
pub(crate) fn intensity(
    left: &[f32],
    right: &mut [f32],
    right_stream: &ChannelStream,
    mask: &MidSideMask,
) {
    for_each_band(right_stream, |group, band, lines| {
        let band_type = right_stream.band_types[group][band];
        if band_type != INTENSITY_HCB && band_type != INTENSITY_HCB2 {
            return;
        }
        let mut sign = if band_type == INTENSITY_HCB { 1.0 } else { -1.0 };
        if mask.is_used(group, band) {
            sign = -sign;
        }
        let position = right_stream.scales[group][band];
        let scale = (sign * 0.5f64.powf(0.25 * f64::from(position))) as f32;
        for line in lines {
            right[line] = left[line] * scale;
        }
    });
}

/// Convert reflection coefficients to the coefficients `a[1..=order]` of
/// the all-pole filter `y[n] = x[n] - sum a[i] y[n - i]`.
fn reflection_to_lpc(reflection: &[f32]) -> Vec<f32> {
    let order = reflection.len();
    let mut a = vec![0f32; order + 1];
    let mut previous = vec![0f32; order + 1];
    a[0] = 1.0;
    for m in 1..=order {
        previous[..m].copy_from_slice(&a[..m]);
        let k = reflection[m - 1];
        for i in 1..m {
            a[i] = previous[i] + k * previous[m - i];
        }
        a[m] = k;
    }
    a
}

/// Temporal noise shaping: run each window's filters over their bands, the
/// first filter covering the top bands.
pub(crate) fn temporal_noise_shaping(spectrum: &mut [f32], stream: &ChannelStream) {
    let Some(tns) = &stream.tns else {
        return;
    };
    let info = &stream.info;
    let window_length = info.window_length();
    let limit = info.tns_max_bands.min(info.max_sfb);
    for (window, filters) in tns.windows.iter().enumerate() {
        let lines = &mut spectrum[window * window_length..(window + 1) * window_length];
        let mut bottom = info.num_swb();
        for filter in filters {
            let top = bottom;
            bottom = top.saturating_sub(filter.length);
            if filter.coefficients.is_empty() {
                continue;
            }
            let start = usize::from(info.swb_offset[bottom.min(limit)]);
            let end = usize::from(info.swb_offset[top.min(limit)]);
            if end <= start {
                continue;
            }
            let a = reflection_to_lpc(&filter.coefficients);
            let region = &mut lines[start..end];
            let size = region.len();
            // The filter state is the region's own earlier outputs, so it
            // starts from zero at the region's edge.
            for step in 0..size {
                let n = if filter.downward { size - 1 - step } else { step };
                let mut value = region[n];
                for (i, &coefficient) in a.iter().enumerate().skip(1).take(step) {
                    let earlier = if filter.downward { n + i } else { n - i };
                    value -= coefficient * region[earlier];
                }
                region[n] = value;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::aac::decoder::filterbank::WindowSequence;
    use crate::codec::aac::decoder::ics::{IcsInfo, Tns, TnsFilter};
    use crate::codec::aac::decoder::tables::{SWB_OFFSET_LONG, SWB_OFFSET_SHORT};

    fn stream(info: IcsInfo) -> ChannelStream {
        let groups = info.group_lengths.len();
        ChannelStream {
            info,
            band_types: vec![[ZERO_HCB; MAX_BANDS]; groups],
            scales: vec![[0; MAX_BANDS]; groups],
            pulses: None,
            tns: None,
            quantised: vec![0; 1024],
        }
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

    #[test]
    fn inverse_quantisation_table() {
        assert_eq!(inverse_quantise(0), 0.0);
        assert_eq!(inverse_quantise(1), 1.0);
        assert_eq!(inverse_quantise(8), 16.0);
        let top = 8191f64.powf(4.0 / 3.0);
        assert!((f64::from(inverse_quantise(8191)) - top).abs() < top * 1e-7);
        assert!((f64::from(inverse_quantise(-27)) + 81.0).abs() < 1e-4);
    }

    #[test]
    fn dequantises_with_pulses_first_and_scale_factors() {
        let mut s = stream(long_info(2));
        s.band_types[0][..2].copy_from_slice(&[1, 11]);
        s.scales[0][..2].copy_from_slice(&[104, 100]);
        s.quantised[1] = -1;
        s.quantised[5] = 2;
        s.pulses = Some(super::super::ics::Pulses {
            pulses: vec![(1, 2), (5, 6), (6, 1)],
        });
        let spectrum = dequantise(&s).unwrap();
        // -1 - 2 = -3, times 2^(0.25 * 4) = 2.
        assert!((spectrum[1] + 2.0 * 3f32.powf(4.0 / 3.0)).abs() < 1e-5);
        // 2 + 6 = 8: 16, at gain 1.
        assert_eq!(spectrum[5], 16.0);
        // A pulse on 0 goes negative: -1.
        assert_eq!(spectrum[6], -1.0);
    }

    #[test]
    fn mid_side_on_one_band() {
        let mut left_stream = stream(long_info(3));
        left_stream.band_types[0][..3].copy_from_slice(&[1, 1, 1]);
        let right_stream = left_stream.clone();
        let mut left = vec![0f32; 1024];
        let mut right = vec![0f32; 1024];
        for i in 0..12 {
            left[i] = 3.0;
            right[i] = 1.0;
        }
        let mut mask = MidSideMask::none(1);
        mask.used[0][1] = true;
        mid_side(&mut left, &mut right, &left_stream, &right_stream, &mask);
        // Only band 1, lines 4 to 7, changes.
        assert_eq!(&left[..12], &[3.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 4.0, 3.0, 3.0, 3.0, 3.0]);
        assert_eq!(&right[..12], &[1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn pair_with_different_windows_keeps_to_its_own_bands() {
        // Without a common window the left channel can have eight groups
        // while the mask, sized for the right channel, has one.
        let mut left_stream = stream(IcsInfo {
            sequence: WindowSequence::EightShort,
            kbd: false,
            max_sfb: 14,
            group_lengths: vec![1; 8],
            swb_offset: SWB_OFFSET_SHORT[3],
            tns_max_bands: 14,
        });
        for types in left_stream.band_types.iter_mut() {
            types[..14].fill(1);
        }
        let right_stream = stream(long_info(49));
        let mut left = vec![1f32; 1024];
        let mut right = vec![2f32; 1024];
        let mask = MidSideMask::none(1);
        mid_side(&mut left, &mut right, &left_stream, &right_stream, &mask);
        assert!(left.iter().all(|&v| v == 1.0) && right.iter().all(|&v| v == 2.0));
    }

    #[test]
    fn intensity_follows_codebook_and_mask() {
        let mut right_stream = stream(long_info(2));
        right_stream.band_types[0][..2].copy_from_slice(&[INTENSITY_HCB, INTENSITY_HCB2]);
        right_stream.scales[0][..2].copy_from_slice(&[4, -8]);
        let left = vec![1f32; 1024];
        let mut right = vec![0f32; 1024];
        intensity(&left, &mut right, &right_stream, &MidSideMask::none(1));
        assert_eq!(right[0], 0.5);
        assert_eq!(right[4], -4.0);
        let mut mask = MidSideMask::none(1);
        mask.used[0][0] = true;
        intensity(&left, &mut right, &right_stream, &mask);
        assert_eq!(right[0], -0.5);
    }

    #[test]
    fn noise_generator_first_values() {
        let mut generator = NoiseGenerator::new();
        assert_eq!(generator.next_value(), 1015568748);
        assert_eq!(generator.next_value(), 1586005467);
        assert_eq!(generator.next_value(), -2129264258);
    }

    #[test]
    fn noise_band_has_the_sent_energy() {
        let mut s = stream(long_info(12));
        s.band_types[0][11] = NOISE_HCB;
        s.scales[0][11] = 20;
        let mut spectrum = vec![0f32; 1024];
        let mut generator = NoiseGenerator::new();
        noise(&mut spectrum, &s, &mut generator);
        // Band 11 is lines 48 to 55 at 48 kHz.
        let energy: f64 = spectrum[48..56].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        assert!((energy - 2f64.powi(10)).abs() < 1e-3, "{energy}");
        assert!(spectrum[..48].iter().chain(&spectrum[56..]).all(|&v| v == 0.0));
        // The first lines hold the first generator values, scaled.
        assert!(spectrum[48] > 0.0 && spectrum[49] > 0.0 && spectrum[50] < 0.0);
    }

    #[test]
    fn tns_on_a_short_window() {
        let info = IcsInfo {
            sequence: WindowSequence::EightShort,
            kbd: false,
            max_sfb: 14,
            group_lengths: vec![8],
            swb_offset: SWB_OFFSET_SHORT[3],
            tns_max_bands: 14,
        };
        let mut s = stream(info);
        // Window 2: one first-order filter over the top 2 bands (lines 96 to
        // 127), downward, coefficient 0.5.
        let mut windows = vec![Vec::new(); 8];
        windows[2] = vec![TnsFilter {
            length: 2,
            downward: true,
            coefficients: vec![0.5],
        }];
        s.tns = Some(Tns { windows });
        let mut spectrum = vec![0f32; 1024];
        spectrum[2 * 128 + 127] = 1.0;
        spectrum[3 * 128 + 127] = 1.0;
        temporal_noise_shaping(&mut spectrum, &s);
        // y[n] = x[n] - 0.5 y[n + 1], running down from line 127.
        let window = &spectrum[256..384];
        assert_eq!(window[127], 1.0);
        assert_eq!(window[126], -0.5);
        assert_eq!(window[125], 0.25);
        assert_eq!(window[96], -(0.5f32.powi(31)));
        assert_eq!(window[95], 0.0);
        // Other windows are untouched.
        assert_eq!(spectrum[3 * 128 + 127], 1.0);
        assert_eq!(spectrum[3 * 128 + 126], 0.0);
    }

    #[test]
    fn reflection_coefficients_to_filter() {
        // Two stages: a1 = k1 + k2 k1, a2 = k2.
        let a = reflection_to_lpc(&[0.5, 0.25]);
        assert_eq!(a, [1.0, 0.625, 0.25]);
    }
}
