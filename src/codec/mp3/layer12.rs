//! Layers I and II: ISO/IEC 11172-3 sections 2.4.1.5, 2.4.1.6, 2.4.3.1 and
//! 2.4.3.3, and the MPEG-2 allocation table of ISO/IEC 13818-3 (table B.1).
//! Bit allocation, scale factor selection, scale factors, and samples that
//! are requantised straight into subbands.

use super::bits::BitReader;
use super::damaged;
use super::header::{FrameHeader, Layer, Mode};
use crate::Error;

const SUBBANDS: usize = 32;

/// One subband's worth of time steps: 12 in Layer I, 36 in Layer II.
pub(crate) type Slot = [f32; SUBBANDS];

/// Quantiser steps by allocation code, one row per form the allocation
/// tables B.2a to B.2d (11172-3) and B.1 (13818-3) use for a subband. Code 0
/// is no samples. The subband ranges and rows were taken from `minimp3.h`
/// (public domain, CC0).
const STEPS_A: [u32; 16] =
    [0, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767, 65535];
const STEPS_B: [u32; 16] =
    [0, 3, 5, 7, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 65535];
const STEPS_C: [u32; 8] = [0, 3, 5, 7, 9, 15, 31, 65535];
const STEPS_D: [u32; 4] = [0, 3, 5, 65535];
const STEPS_E: [u32; 16] =
    [0, 3, 5, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767];
const STEPS_F: [u32; 16] =
    [0, 3, 5, 7, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383];

/// `(first subband past the row, steps)`. A row's length gives the bits of
/// its allocation codes.
pub(crate) type AllocationTable = &'static [(usize, &'static [u32])];

/// Tables B.2a and B.2b, which differ in how many subbands they use.
const HIGH_RATE: AllocationTable =
    &[(3, &STEPS_A), (11, &STEPS_B), (23, &STEPS_C), (30, &STEPS_D)];
/// Tables B.2c and B.2d. The second row is the first eight steps of the first.
const LOW_RATE: AllocationTable = &[(2, &STEPS_E), (12, STEPS_E.first_chunk::<8>().unwrap())];
/// Table B.1 of 13818-3.
const LSF: AllocationTable = &[
    (4, &STEPS_F),
    (11, STEPS_E.first_chunk::<8>().unwrap()),
    (30, STEPS_E.first_chunk::<4>().unwrap()),
];

/// The allocation table of a Layer II frame and how many subbands it uses.
pub(crate) fn allocation_table(header: &FrameHeader) -> (AllocationTable, usize) {
    if header.is_lsf() {
        return (LSF, 30);
    }
    // Free format uses the tables of the highest rates.
    let per_channel = header.bitrate.map_or(192_000, |b| b / u32::from(header.channels));
    match (per_channel, header.sample_rate) {
        (0..56_000, 32_000) => (LOW_RATE, 12),
        (0..56_000, _) => (LOW_RATE, 8),
        (56_000..96_000, _) | (_, 48_000) => (HIGH_RATE, 27),
        _ => (HIGH_RATE, 30),
    }
}

/// How each subband of each channel is coded, by channel and subband.
pub(crate) struct Allocation {
    /// Quantiser steps; 0 for a subband without samples.
    steps: [[u32; SUBBANDS]; 2],
    /// `scfsi`: which scale factors are sent.
    selection: [[u8; SUBBANDS]; 2],
    /// Subbands from here on share their samples between the channels.
    bound: usize,
}

impl Allocation {
    /// Read the bit allocation and, in Layer II, the scale factor
    /// selection. These are the bits the CRC covers after the header.
    pub(crate) fn read(header: &FrameHeader, r: &mut BitReader<'_>) -> Result<Allocation, Error> {
        let channels = usize::from(header.channels);
        let (table, limit) = match header.layer {
            Layer::I => (&[] as AllocationTable, SUBBANDS),
            _ => allocation_table(header),
        };
        let bound = match header.mode {
            Mode::JointStereo => (4 * usize::from(header.mode_extension) + 4).min(limit),
            _ => limit,
        };
        let mut allocation =
            Allocation { steps: [[0; SUBBANDS]; 2], selection: [[0; SUBBANDS]; 2], bound };
        for subband in 0..limit {
            let mut read = || match table.iter().find(|row| subband < row.0) {
                Some((_, steps)) => Ok(steps[r.read(steps.len().trailing_zeros())? as usize]),
                // Layer I: code n stands for samples of n + 1 bits.
                None => match r.read(4)? {
                    0 => Ok(0),
                    15 => Err(damaged("Layer I allocation 15 is reserved".into())),
                    n => Ok((2 << n) - 1),
                },
            };
            let first = read()?;
            allocation.steps[0][subband] = first;
            if channels == 2 {
                allocation.steps[1][subband] = if subband < bound { read()? } else { first };
            }
        }
        if header.layer == Layer::II {
            for subband in 0..limit {
                for channel in 0..channels {
                    if allocation.steps[channel][subband] != 0 {
                        allocation.selection[channel][subband] = r.read(2)? as u8;
                    }
                }
            }
        }
        Ok(allocation)
    }
}

/// Table B.1 of 11172-3: `2^(1 - i/3)`. Index 63 is not used by any
/// encoder and gets the value the row would go on with.
fn scale_factor(index: u32) -> f64 {
    (1.0 - f64::from(index) / 3.0).exp2()
}

/// Read the scale factors and samples of a frame into subband samples, by
/// channel and time step.
pub(crate) fn read_samples(
    header: &FrameHeader,
    allocation: &Allocation,
    r: &mut BitReader<'_>,
) -> Result<[Vec<Slot>; 2], Error> {
    let channels = usize::from(header.channels);
    // Layer I sends one sample at a time and one scale factor per frame;
    // Layer II three samples, and a scale factor for each 12.
    let (group, parts) = if header.layer == Layer::I { (1, 1) } else { (3, 3) };

    // What a step of the quantiser is worth in each of the three parts.
    let mut scales = [[[0f32; 3]; 2]; SUBBANDS];
    for (subband, scales) in scales.iter_mut().enumerate() {
        for (channel, scales) in scales.iter_mut().enumerate().take(channels) {
            let steps = allocation.steps[channel][subband];
            if steps == 0 {
                continue;
            }
            let mut next = || -> Result<f32, Error> {
                Ok((scale_factor(r.read(6)?) / f64::from(steps)) as f32)
            };
            *scales = if parts == 1 {
                [next()?; 3]
            } else {
                match allocation.selection[channel][subband] {
                    0 => [next()?, next()?, next()?],
                    1 => {
                        let first = next()?;
                        [first, first, next()?]
                    }
                    2 => [next()?; 3],
                    _ => {
                        let first = next()?;
                        let second = next()?;
                        [first, second, second]
                    }
                }
            };
        }
    }

    let slots = 12 * parts;
    let mut out = [vec![[0f32; SUBBANDS]; slots], vec![[0f32; SUBBANDS]; slots]];
    for time in (0..slots).step_by(group) {
        let part = time / 12;
        for subband in 0..SUBBANDS {
            let shared = subband >= allocation.bound;
            let mut codes = [0u32; 3];
            for channel in 0..channels {
                let steps = allocation.steps[channel][subband];
                if steps == 0 {
                    continue;
                }
                if channel == 0 || !shared {
                    codes = read_codes(r, steps, group)?;
                }
                let scale = scales[subband][channel][part];
                for (i, &code) in codes[..group].iter().enumerate() {
                    // The steps lie evenly around 0, two apart over `steps`.
                    let level = 2 * code as i32 - (steps as i32 - 1);
                    out[channel][time + i][subband] = level as f32 * scale;
                }
            }
        }
    }
    Ok(out)
}

/// `samplecode`, or `count` times `sample`: quantiser steps 0 to `steps` - 1.
fn read_codes(r: &mut BitReader<'_>, steps: u32, count: usize) -> Result<[u32; 3], Error> {
    let mut codes = [0; 3];
    if count == 3 && matches!(steps, 3 | 5 | 9) {
        // Three samples in one number, the first one in the lowest digit.
        let bits = match steps {
            3 => 5,
            5 => 7,
            _ => 10,
        };
        let mut rest = r.read(bits)?;
        for code in &mut codes {
            *code = rest % steps;
            rest /= steps;
        }
        if rest != 0 {
            return Err(damaged(format!("Layer II sample code is too large for {steps} steps")));
        }
        return Ok(codes);
    }
    let bits = 32 - steps.leading_zeros();
    for code in &mut codes[..count] {
        *code = r.read(bits)?;
        if *code >= steps {
            return Err(damaged("a sample of all ones is reserved".into()));
        }
    }
    Ok(codes)
}

#[cfg(test)]
mod tests {
    use super::super::bits::pack;
    use super::*;

    /// A header from its version, layer, bit rate index, sample rate index,
    /// mode and mode extension fields.
    fn header(
        version: u8,
        layer: u8,
        bitrate: u8,
        rate: u8,
        mode: u8,
        extension: u8,
    ) -> FrameHeader {
        FrameHeader::parse(&[
            0xff,
            0xe0 | version << 3 | layer << 1 | 1,
            bitrate << 4 | rate << 2,
            mode << 6 | extension << 4,
        ])
        .unwrap()
    }

    #[test]
    fn grouped_samples_come_first_digit_first() {
        for (steps, bits) in [(3u32, 5), (5, 7), (9, 10)] {
            for c in 0..steps.pow(3) {
                let data = pack(&[(c, bits)]);
                let mut r = BitReader::new(&data);
                let want = [c % steps, c / steps % steps, c / steps / steps];
                assert_eq!(read_codes(&mut r, steps, 3).unwrap(), want);
                assert_eq!(r.position(), bits as usize);
            }
            let data = pack(&[(steps.pow(3), bits)]);
            assert!(read_codes(&mut BitReader::new(&data), steps, 3).is_err());
        }
        // Other step counts send each sample on its own.
        let data = pack(&[(5, 3), (0, 3), (6, 3)]);
        assert_eq!(read_codes(&mut BitReader::new(&data), 7, 3).unwrap(), [5, 0, 6]);
        let data = pack(&[(7, 3), (0, 6)]);
        assert!(read_codes(&mut BitReader::new(&data), 7, 3).is_err());
    }

    #[test]
    fn allocation_tables_by_rate_and_mode() {
        // (version, bit rate index, sample rate index, mode) and the number
        // of subbands, then the allocation bits of one channel.
        let cases = [
            // 192 kbit/s stereo at 44.1 and 48 kHz: tables B.2b and B.2a.
            ((3, 10, 0, 0), 30, 3 * 4 + 8 * 4 + 12 * 3 + 7 * 2),
            ((3, 10, 1, 0), 27, 3 * 4 + 8 * 4 + 12 * 3 + 4 * 2),
            // 112 kbit/s stereo is 56 per channel: B.2a at every rate.
            ((3, 7, 2, 0), 27, 88),
            // 96 kbit/s stereo is 48 per channel: B.2c, and B.2d at 32 kHz.
            ((3, 6, 0, 0), 8, 2 * 4 + 6 * 3),
            ((3, 6, 2, 0), 12, 2 * 4 + 10 * 3),
            // The same rate in mono is not low, and 48 kbit/s is.
            ((3, 6, 0, 3), 30, 94),
            ((3, 2, 0, 3), 8, 26),
            // Free format.
            ((3, 0, 2, 0), 30, 94),
            // MPEG-2: one table.
            ((2, 1, 0, 3), 30, 4 * 4 + 7 * 3 + 19 * 2),
            ((2, 14, 1, 0), 30, 75),
        ];
        for ((version, bitrate, rate, mode), subbands, bits) in cases {
            let h = header(version, 2, bitrate, rate, mode, 0);
            let (table, limit) = allocation_table(&h);
            assert_eq!(limit, subbands, "{h:?}");
            assert!(table.last().unwrap().0 >= limit);
            // All codes 0: only the allocation is there to read.
            let data = [0u8; 32];
            let mut r = BitReader::new(&data);
            let allocation = Allocation::read(&h, &mut r).unwrap();
            assert_eq!(r.position(), bits * usize::from(h.channels), "{h:?}");
            assert_eq!(allocation.bound, limit);
        }
    }

    #[test]
    fn requantises_layer_one() {
        // Mono; subband 1 has 2-bit samples (3 steps), subband 2 has 15-bit.
        let h = header(3, 3, 4, 0, 3, 0);
        let mut fields = vec![(0, 4), (1, 4), (14, 4)];
        fields.extend(std::iter::repeat_n((0, 4), 29));
        // Scale factors 1.0 (index 3) and 0.5 (index 6).
        fields.extend([(3, 6), (6, 6)]);
        for i in 0..12 {
            fields.extend([(i % 3, 2), (if i == 0 { 32766 } else { 16383 }, 15)]);
        }
        let data = pack(&fields);
        let mut r = BitReader::new(&data);
        let allocation = Allocation::read(&h, &mut r).unwrap();
        assert_eq!(r.position(), 128);
        let [left, _] = read_samples(&h, &allocation, &mut r).unwrap();
        assert_eq!(left.len(), 12);
        for (i, slot) in left.iter().enumerate() {
            let want = [-2.0 / 3.0, 0.0, 2.0 / 3.0][i % 3];
            assert!((slot[1] - want).abs() < 1e-6);
            let want = if i == 0 { 0.5 * 32766.0 / 32767.0 } else { 0.0 };
            assert!((slot[2] - want).abs() < 1e-6);
            assert_eq!(slot[0], 0.0);
        }
        // Allocation 15 is reserved.
        let data = pack(&[(15, 4), (0, 124)]);
        assert!(Allocation::read(&h, &mut BitReader::new(&data)).is_err());
    }

    #[test]
    fn joint_stereo_shares_samples_above_its_bound() {
        // Layer II, 192 kbit/s at 44.1 kHz, joint stereo with bound 4.
        let h = header(3, 2, 10, 0, 1, 0);
        let mut fields = Vec::new();
        for subband in 0..30 {
            let bits = match subband {
                0..11 => 4,
                11..23 => 3,
                _ => 2,
            };
            // 7 steps in subbands 2 (code 2) and 4 (code 3), nothing else.
            let code = match subband {
                2 => 2,
                4 => 3,
                _ => 0,
            };
            fields.push((code, bits));
            if subband < 4 {
                fields.push((code, bits));
            }
        }
        // One scale factor for the whole frame, in each subband and channel.
        fields.extend([(2, 2); 4]);
        // Subband 2: 1.0 and 0.5; subband 4: 1.0 and 0.25.
        fields.extend([(3, 6), (6, 6), (3, 6), (9, 6)]);
        for _ in 0..12 {
            // Subband 2 left, subband 2 right, subband 4 for both.
            fields.extend([(6, 3), (0, 3), (3, 3)]);
            fields.extend([(0, 3), (6, 3), (3, 3)]);
            fields.extend([(6, 3), (3, 3), (0, 3)]);
        }
        let data = pack(&fields);
        let mut r = BitReader::new(&data);
        let allocation = Allocation::read(&h, &mut r).unwrap();
        assert_eq!(allocation.bound, 4);
        let [left, right] = read_samples(&h, &allocation, &mut r).unwrap();
        assert_eq!(r.position(), fields.iter().map(|f| f.1 as usize).sum::<usize>());
        let top = 6.0 / 7.0;
        for time in 0..36 {
            let at = |values: [f32; 3]| values[time % 3];
            let close = |got: f32, want: f32| assert!((got - want).abs() < 1e-6, "{got} {want}");
            close(left[time][2], at([top, -top, 0.0]));
            close(right[time][2], at([-0.5 * top, 0.5 * top, 0.0]));
            close(left[time][4], at([top, 0.0, -top]));
            close(right[time][4], at([0.25 * top, 0.0, -0.25 * top]));
        }
    }

    #[test]
    fn scale_factor_selection() {
        // Layer II mono, 48 kbit/s at 44.1 kHz: 8 subbands. Subbands 0 to 3
        // have 3 steps and each kind of selection.
        let h = header(3, 2, 2, 0, 3, 0);
        let mut fields = vec![(1, 4), (1, 4), (1, 3), (1, 3), (0, 12)];
        fields.extend([(0, 2), (1, 2), (2, 2), (3, 2)]);
        // Indices 0, 3 and 6 are 2.0, 1.0 and 0.5.
        fields.extend([(0, 6), (3, 6), (6, 6)]);
        fields.extend([(0, 6), (3, 6)]);
        fields.extend([(6, 6)]);
        fields.extend([(0, 6), (6, 6)]);
        // Every sample is the top step: 2/3 of the scale factor.
        fields.extend([(26, 5); 4 * 12]);
        let data = pack(&fields);
        let mut r = BitReader::new(&data);
        let allocation = Allocation::read(&h, &mut r).unwrap();
        let [left, _] = read_samples(&h, &allocation, &mut r).unwrap();
        for (time, slot) in left.iter().enumerate() {
            let part = time / 12;
            let want = [[2.0, 1.0, 0.5], [2.0, 2.0, 1.0], [0.5; 3], [2.0, 0.5, 0.5]];
            for (subband, want) in want.iter().enumerate() {
                assert!((slot[subband] - want[part] * 2.0 / 3.0).abs() < 1e-6);
            }
        }
    }
}
