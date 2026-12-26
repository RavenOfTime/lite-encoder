//! Layer III frames: ISO/IEC 11172-3 sections 2.4.1.7, 2.4.2.7 and 2.4.3.4,
//! ISO/IEC 13818-3 section 2.4.3. The bit reservoir, and the order the
//! tools of the other modules run in.

use super::bands::{layouts, LINES, SUBBAND};
use super::bits::BitReader;
use super::damaged;
use super::header::{FrameHeader, Mode};
use super::huffman::read_lines;
use super::hybrid::{reduce_aliases, Overlap};
use super::layer12::Slot;
use super::scale_factors::ScaleFactors;
use super::side_info::{BlockType, Granule, SideInfo};
use super::spectrum::{reorder, requantise, stereo, IntensityScale, StereoTools};
use crate::Error;

/// The farthest back `main_data_begin` can point: 9 bits.
const RESERVOIR: usize = 511;

/// What Layer III keeps from frame to frame.
#[derive(Debug, Clone)]
pub(crate) struct Layer3 {
    /// The last bytes of main data of the frames so far.
    reservoir: Vec<u8>,
    overlap: [Overlap; 2],
}

/// A decoded frame, before the synthesis filter bank.
pub(crate) struct SubbandFrame {
    /// Subband samples by channel and time step.
    pub(crate) slots: [Vec<Slot>; 2],
    /// The main data started in a frame the decoder never saw, so this is
    /// silence.
    pub(crate) lost: bool,
}

impl Layer3 {
    pub(crate) fn new() -> Layer3 {
        Layer3 { reservoir: Vec::new(), overlap: [Overlap::new(), Overlap::new()] }
    }

    pub(crate) fn reset(&mut self) {
        self.forget_main_data();
        self.reset_filter();
    }

    /// Forget the main data so far, but not the sound.
    pub(crate) fn forget_main_data(&mut self) {
        self.reservoir.clear();
    }

    /// Forget the sound so far, but not the main data.
    pub(crate) fn reset_filter(&mut self) {
        for overlap in &mut self.overlap {
            overlap.reset();
        }
    }

    /// Decode a frame's side information and main data, all the bytes after
    /// the header and the CRC.
    pub(crate) fn decode(
        &mut self,
        header: &FrameHeader,
        data: &[u8],
    ) -> Result<SubbandFrame, Error> {
        let (side, own) = data
            .split_at_checked(header.side_info_length())
            .ok_or_else(|| damaged("frame is shorter than its side information".into()))?;
        let side = SideInfo::parse(header, side)?;

        let kept = self.reservoir.len();
        self.reservoir.extend_from_slice(own);
        let result = if side.main_data_begin <= kept {
            let main = &self.reservoir[kept - side.main_data_begin..];
            decode_granules(header, &side, main, &mut self.overlap)
                .map(|slots| SubbandFrame { slots, lost: false })
        } else {
            Ok(SubbandFrame { slots: silence(header, &mut self.overlap), lost: true })
        };
        let surplus = self.reservoir.len().saturating_sub(RESERVOIR);
        self.reservoir.drain(..surplus);
        result
    }
}

/// Subband samples of a granule without lines: what the last one left.
fn silence(header: &FrameHeader, overlap: &mut [Overlap; 2]) -> [Vec<Slot>; 2] {
    let granule = Granule::default();
    let layout = layouts(header).of(&granule);
    let mut slots = [Vec::new(), Vec::new()];
    for (slots, overlap) in slots.iter_mut().zip(overlap).take(usize::from(header.channels)) {
        for _ in 0..header.samples as usize / LINES {
            let mut out = [[0f32; 32]; SUBBAND];
            overlap.transform(&[0.0; LINES], &granule, layout, &mut out);
            slots.extend_from_slice(&out);
        }
    }
    slots
}

fn decode_granules(
    header: &FrameHeader,
    side: &SideInfo,
    main: &[u8],
    overlap: &mut [Overlap; 2],
) -> Result<[Vec<Slot>; 2], Error> {
    let channels = usize::from(header.channels);
    let layouts = layouts(header);
    let joint = header.mode == Mode::JointStereo;
    let intensity = joint && header.mode_extension & 1 != 0;
    let mid_side = joint && header.mode_extension & 2 != 0;

    let mut r = BitReader::new(main);
    let mut slots = [Vec::new(), Vec::new()];
    let mut factors = [ScaleFactors::none(), ScaleFactors::none()];
    let granules = header.samples as usize / LINES;
    for (index, granule) in side.granules[..granules].iter().enumerate() {
        let mut spectra = [[0f32; LINES]; 2];
        for channel in 0..channels {
            let g = &granule[channel];
            let layout = layouts.of(g);
            let start = r.position();
            let end = start + g.part2_3_length;
            if g.part2_3_length > r.bits_left() {
                return Err(damaged("main data ends before the granule does".into()));
            }
            factors[channel] = if header.is_lsf() {
                ScaleFactors::read_lsf(&mut r, g, intensity && channel == 1)?
            } else {
                let first = (index == 1).then_some(&factors[channel]);
                ScaleFactors::read_mpeg1(&mut r, g, layout, &side.scfsi[channel], first)?
            };
            if r.position() > end {
                return Err(damaged("scale factors are longer than their granule".into()));
            }
            let mut lines = [0; LINES];
            let count = read_lines(&mut r, end, g, layouts.region_starts(g), &mut lines)?;
            requantise(&lines, count, g, &factors[channel], layout, &mut spectra[channel]);
        }

        if intensity || mid_side {
            let right = &granule[1];
            let tools = StereoTools {
                mid_side,
                intensity: intensity.then_some(match right.scalefac_compress & 1 {
                    _ if !header.is_lsf() => IntensityScale::Mpeg1,
                    0 => IntensityScale::Quarter,
                    _ => IntensityScale::Half,
                }),
            };
            let [left_spectrum, right_spectrum] = &mut spectra;
            stereo(left_spectrum, right_spectrum, tools, layouts.of(right), &factors[1]);
        }

        for channel in 0..channels {
            let g = &granule[channel];
            let layout = layouts.of(g);
            let spectrum = &mut spectra[channel];
            if g.block == BlockType::Short {
                reorder(spectrum, layout);
            }
            reduce_aliases(spectrum, layout);
            let mut out = [[0f32; 32]; SUBBAND];
            overlap[channel].transform(spectrum, g, layout, &mut out);
            slots[channel].extend_from_slice(&out);
        }
    }
    Ok(slots)
}

#[cfg(test)]
mod tests {
    use super::super::bits::pack;
    use super::*;

    /// 44.1 kHz MPEG-1 or 22.05 kHz MPEG-2, with the given fourth byte.
    fn header(lsf: bool, mode: u8) -> FrameHeader {
        FrameHeader::parse(&[0xff, if lsf { 0xf3 } else { 0xfb }, 0x90, mode]).unwrap()
    }

    const MONO: u8 = 0xc0;
    const JOINT: u8 = 0x40;

    /// A granule that puts everything in Huffman table 1, region 0, and
    /// codes the lines above in count1 table B.
    #[derive(Clone, Copy)]
    struct Coded {
        bits: u32,
        big_values: u32,
        scalefac_compress: u32,
    }

    const EMPTY: Coded = Coded { bits: 0, big_values: 0, scalefac_compress: 0 };

    /// The side information of a frame, by granule and channel.
    fn side_info(
        header: &FrameHeader,
        main_data_begin: u32,
        scfsi: u32,
        granules: &[Coded],
    ) -> Vec<u8> {
        let lsf = header.is_lsf();
        let mono = header.channels == 1;
        let mut fields = match (lsf, mono) {
            (false, true) => vec![(main_data_begin, 9), (0, 5), (scfsi, 4)],
            (false, false) => vec![(main_data_begin, 9), (0, 3), (scfsi, 8)],
            (true, true) => vec![(main_data_begin, 8), (0, 1)],
            (true, false) => vec![(main_data_begin, 8), (0, 2)],
        };
        for g in granules {
            fields.extend([(g.bits, 12), (g.big_values, 9), (210, 8)]);
            fields.push((g.scalefac_compress, if lsf { 9 } else { 4 }));
            // No window switch, table 1 three times, regions, then preflag
            // (MPEG-1 only), scalefac_scale and count1 table B.
            fields.extend([(0, 1), (1, 5), (1, 5), (1, 5), (15, 4), (7, 3)]);
            fields.push((1, if lsf { 2 } else { 3 }));
        }
        let data = pack(&fields);
        assert_eq!(data.len(), header.side_info_length());
        data
    }

    /// Table 1 codes: the pair (1, 0), and the pair (0, 1).
    const LOW: (u32, u32) = (0b010, 3);
    const HIGH: (u32, u32) = (0b0010, 4);

    fn decode(
        layer3: &mut Layer3,
        header: &FrameHeader,
        side: &[u8],
        main: &[u8],
    ) -> SubbandFrame {
        layer3.decode(header, &[side, main].concat()).unwrap()
    }

    #[test]
    fn main_data_can_start_two_frames_back() {
        let h = header(false, MONO);
        let silent = side_info(&h, 0, 0, &[EMPTY, EMPTY]);
        let sound = |begin| {
            let first = Coded { bits: 8 * 511, big_values: 1, ..EMPTY };
            let second = Coded { bits: 8, big_values: 1, ..EMPTY };
            side_info(&h, begin, 0, &[first, second])
        };
        // All ones are zero lines, so only data taken from exactly the
        // right place has a line in it.
        let ones = |fields: &[(u32, u32)], length| {
            let used: u32 = fields.iter().map(|f| f.1).sum();
            let mut data = pack(&[fields, &[(0xff, 8 - used % 8)]].concat());
            data.resize(length, 0xff);
            data
        };
        let own = ones(&[HIGH], 1);
        let mut frames = Layer3::new();
        let mut first = vec![0xff; 89];
        first.extend(ones(&[LOW], 411));
        decode(&mut frames, &h, &silent, &first);
        decode(&mut frames, &h, &silent, &[0xff; 100]);
        let got = decode(&mut frames, &h, &sound(511), &own);
        assert!(!got.lost);

        // The same data in one frame.
        let whole = [ones(&[LOW], 511), own].concat();
        let want = decode(&mut Layer3::new(), &h, &sound(0), &whole);
        assert!(want.slots[0][..18].iter().flatten().any(|&s| s != 0.0));
        assert_eq!(got.slots, want.slots);
    }

    #[test]
    fn missing_main_data_is_silence_that_keeps_the_overlap() {
        let h = header(false, MONO);
        let one = Coded { bits: 8, big_values: 1, ..EMPTY };
        let mut layer3 = Layer3::new();
        // Nothing before this frame, which wants 10 bytes of it.
        let side = side_info(&h, 10, 0, &[one, one]);
        let main = [0b0101_1111, 0b0101_1111];
        let got = decode(&mut layer3, &h, &side, &main);
        assert!(got.lost);
        assert_eq!(got.slots[0].len(), 36);
        assert!(got.slots[0].iter().flatten().all(|&s| s == 0.0));
        assert!(got.slots[1].is_empty());

        // It still filled the reservoir: a frame that starts two bytes back
        // finds the whole of its data there.
        let side = side_info(&h, 2, 0, &[one, one]);
        let got = decode(&mut layer3, &h, &side, &main);
        assert!(!got.lost && got.slots[0][0][0] != 0.0);
        // A lost frame plays out what the last one left, then nothing.
        let side = side_info(&h, 511, 0, &[one, one]);
        let got = decode(&mut layer3, &h, &side, &[]);
        assert!(got.lost && got.slots[0][0][0] != 0.0);
        assert!(got.slots[0][18..].iter().flatten().all(|&s| s == 0.0));
    }

    #[test]
    fn a_granule_that_runs_past_the_data_is_an_error() {
        let h = header(false, MONO);
        let long = Coded { bits: 17, big_values: 1, ..EMPTY };
        let side = side_info(&h, 0, 0, &[long, EMPTY]);
        assert!(Layer3::new().decode(&h, &[&side[..], &[0xff; 2]].concat()).is_err());
        assert!(Layer3::new().decode(&h, &[&side[..], &[0xff; 3]].concat()).is_ok());
        assert!(Layer3::new().decode(&h, &side[..16]).is_err());
        // Scale factors longer than their granule: 11 times 4 bits.
        let short = Coded { bits: 40, scalefac_compress: 15, ..EMPTY };
        let side = side_info(&h, 0, 0, &[short, EMPTY]);
        assert!(Layer3::new().decode(&h, &[&side[..], &[0; 99]].concat()).is_err());
    }

    #[test]
    fn scfsi_takes_the_scale_factors_of_the_first_granule() {
        let h = header(false, MONO);
        // Lengths 3 and 0: 33 bits of scale factors, 2 in every band.
        let factors = [(2, 3); 11];
        let sent = Coded { bits: 40, big_values: 1, scalefac_compress: 4 };
        let shared = Coded { bits: 8, ..sent };
        let granule = [&factors[..], &[LOW, (0xf, 4)]].concat();
        let all = pack(&[&granule[..], &granule].concat());
        let want = decode(&mut Layer3::new(), &h, &side_info(&h, 0, 0, &[sent, sent]), &all);
        // Groups 0 and 1 hold the bands with bits.
        let less = pack(&[&granule[..], &[LOW, (0x1f, 5)]].concat());
        let side = side_info(&h, 0, 0b1100, &[sent, shared]);
        let got = decode(&mut Layer3::new(), &h, &side, &less);
        assert_eq!(got.slots, want.slots);
        // The scale factors matter: 2^(-2 / 2).
        let plain = Coded { bits: 8, big_values: 1, scalefac_compress: 0 };
        let side = side_info(&h, 0, 0, &[plain, plain]);
        let loud = decode(&mut Layer3::new(), &h, &side, &[0b0101_1111; 2]);
        assert!((got.slots[0][20][0] * 2.0 - loud.slots[0][20][0]).abs() < 1e-6);
    }

    /// The level of the right channel over the left one, for a line in the
    /// left channel only and a right channel whose scale factors put its
    /// first band at position 1. `scalefac_compress` must give
    /// `position_bits` bits to each of the lowest 7 (MPEG-2) or 11 bands, and
    /// none to the others.
    fn balance(lsf: bool, extension: u8, scalefac_compress: u32, position_bits: u32) -> f32 {
        let h = header(lsf, JOINT | extension << 4);
        let used = position_bits * if lsf { 7 } else { 11 };
        // The bits after the scale factors are count1 table B's code for
        // zeros.
        let rest = 40 - used;
        let right =
            [(1, position_bits), (0, used - position_bits), ((1 << rest) - 1, rest)];
        let mut fields = Vec::new();
        let mut granules = Vec::new();
        for _ in 0..if lsf { 1 } else { 2 } {
            fields.extend([LOW, (0x1f, 5)]);
            fields.extend(right);
            granules.push(Coded { bits: 8, big_values: 1, ..EMPTY });
            granules.push(Coded { bits: 40, big_values: 0, scalefac_compress });
        }
        let side = side_info(&h, 0, 0, &granules);
        let got = decode(&mut Layer3::new(), &h, &side, &pack(&fields));
        let (left, right) = (got.slots[0][9][0], got.slots[1][9][0]);
        assert!(left != 0.0);
        right / left
    }

    #[test]
    fn stereo_modes_reach_the_spectrum() {
        // Mid/side: a line in the middle channel only is in both.
        assert!((balance(false, 2, 4, 3) - 1.0).abs() < 1e-6);
        // Plain left and right.
        assert_eq!(balance(false, 0, 4, 3), 0.0);
        // MPEG-1 intensity, position 1: left over right is tan(15 degrees).
        let tangent = (std::f32::consts::PI / 12.0).tan();
        for extension in [1, 3] {
            assert!((balance(false, extension, 4, 3) * tangent - 1.0).abs() < 1e-5);
            // MPEG-2, position 1 in 2 bits (72 is lengths 2, 0, 0): the left
            // channel goes down by 2^(-1/4), or 2^(-1/2) with
            // `intensity_scale`.
            for (scale, share) in [(0, 0.840_896_4), (1, std::f32::consts::FRAC_1_SQRT_2)] {
                let got = balance(true, extension, 72 << 1 | scale, 2);
                assert!((got * share - 1.0).abs() < 1e-5, "scale {scale}: {got}");
            }
        }
    }
}
