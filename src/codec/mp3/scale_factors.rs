//! Layer III scale factors: ISO/IEC 11172-3 sections 2.4.2.7 (`scfsi`,
//! `scalefac_compress`) and 2.4.3.4.5, and the MPEG-2 partitions of ISO/IEC
//! 13818-3 section 2.4.3.2. In the right channel of an intensity stereo
//! frame the same fields hold intensity positions.

use super::bands::{Layout, MAX_BANDS};
use super::bits::BitReader;
use super::damaged;
use super::side_info::{BlockType, Granule};
use crate::Error;

/// Bits per scale factor in the lower and the upper bands of an MPEG-1
/// granule, by `scalefac_compress`.
pub(super) const MPEG1_LENGTHS: [[u8; 2]; 16] = [
    [0, 0], [0, 1], [0, 2], [0, 3], [3, 0], [1, 1], [1, 2], [1, 3],
    [2, 1], [2, 2], [2, 3], [3, 1], [3, 2], [3, 3], [4, 2], [4, 3],
];

/// Where the four groups that `scfsi` covers start among the long bands.
pub(super) const SCFSI_GROUPS: [usize; 5] = [0, 6, 11, 16, 21];

/// How many bands each of the four lengths of an MPEG-2 granule covers: by
/// the row `scalefac_compress` picks, then long, short and mixed granules
/// (13818-3, `nr_of_sfb`; taken from `minimp3.h`, public domain, CC0).
pub(super) const LSF_COUNTS: [[[u8; 4]; 3]; 6] = [
    [[6, 5, 5, 5], [9, 9, 9, 9], [6, 9, 9, 9]],
    [[6, 5, 7, 3], [9, 9, 12, 6], [6, 9, 12, 6]],
    [[11, 10, 0, 0], [18, 18, 0, 0], [15, 18, 0, 0]],
    [[7, 7, 7, 0], [12, 12, 12, 0], [6, 15, 12, 0]],
    [[6, 6, 6, 3], [12, 9, 9, 6], [6, 12, 9, 6]],
    [[8, 8, 5, 0], [15, 12, 9, 0], [6, 18, 9, 0]],
];

/// The scale factors of one channel of one granule, by band in coded order.
#[derive(Debug, Clone)]
pub(crate) struct ScaleFactors {
    /// The last long band, or the last short band's three windows, has no
    /// scale factor and stays 0.
    pub(crate) values: [u8; MAX_BANDS],
    /// The intensity position of each band that has a legal one. The
    /// largest value a band's field can hold means "no intensity here".
    pub(crate) positions: [Option<u8>; MAX_BANDS],
    /// Add the fixed table `pretab` to the scale factors.
    pub(crate) preflag: bool,
}

impl ScaleFactors {
    pub(crate) fn none() -> ScaleFactors {
        ScaleFactors { values: [0; MAX_BANDS], positions: [None; MAX_BANDS], preflag: false }
    }

    /// Read an MPEG-1 granule's scale factors. `first` holds those of the
    /// same channel in granule 0, for the groups `scfsi` marks.
    pub(crate) fn read_mpeg1(
        r: &mut BitReader<'_>,
        granule: &Granule,
        layout: &Layout,
        scfsi: &[bool; 4],
        first: Option<&ScaleFactors>,
    ) -> Result<ScaleFactors, Error> {
        let [low, high] = MPEG1_LENGTHS[granule.scalefac_compress as usize & 15];
        let mut out = ScaleFactors { preflag: granule.preflag, ..ScaleFactors::none() };
        if granule.block == BlockType::Short {
            // Short bands 0 to 5, and the long bands of a mixed granule,
            // have the first length; short bands 6 to 11 the second.
            let count = layout.bands.len() - 3;
            out.fill(r, 0..count - 18, low)?;
            out.fill(r, count - 18..count, high)?;
        } else {
            for (group, &shared) in scfsi.iter().enumerate() {
                let bands = SCFSI_GROUPS[group]..SCFSI_GROUPS[group + 1];
                match first {
                    Some(first) if shared => {
                        out.values[bands.clone()].copy_from_slice(&first.values[bands]);
                    }
                    _ => out.fill(r, bands, if group < 2 { low } else { high })?,
                }
            }
        }
        // Three bits at most hold a position, and 7 is not one.
        for (position, &value) in out.positions.iter_mut().zip(&out.values) {
            *position = (value < 7).then_some(value);
        }
        Ok(out)
    }

    /// Read an MPEG-2 granule's scale factors. `intensity` says they are
    /// the right channel's of an intensity stereo frame.
    pub(crate) fn read_lsf(
        r: &mut BitReader<'_>,
        granule: &Granule,
        intensity: bool,
    ) -> Result<ScaleFactors, Error> {
        let compress = granule.scalefac_compress;
        let (row, lengths) = if intensity {
            // The lowest bit is `intensity_scale`.
            let c = compress >> 1;
            match c {
                0..180 => (3, [c / 36, c % 36 / 6, c % 6, 0]),
                180..244 => (4, [(c - 180) >> 4, ((c - 180) >> 2) & 3, (c - 180) & 3, 0]),
                _ => (5, [(c - 244) / 3, (c - 244) % 3, 0, 0]),
            }
        } else {
            let c = compress;
            match c {
                0..400 => (0, [(c >> 4) / 5, (c >> 4) % 5, (c >> 2) & 3, c & 3]),
                400..500 => (1, [((c - 400) >> 2) / 5, ((c - 400) >> 2) % 5, (c - 400) & 3, 0]),
                _ => (2, [(c - 500) / 3, (c - 500) % 3, 0, 0]),
            }
        };
        let kind = match (granule.block, granule.mixed) {
            (BlockType::Short, false) => 1,
            (BlockType::Short, true) => 2,
            _ => 0,
        };
        let mut out = ScaleFactors { preflag: row == 2, ..ScaleFactors::none() };
        let mut band = 0;
        for (count, length) in LSF_COUNTS[row][kind].into_iter().zip(lengths) {
            let bands = band..band + usize::from(count);
            out.fill(r, bands.clone(), length as u8)?;
            // A field without bits is position 0; otherwise all ones is no
            // position.
            let largest = (1u8 << length) - 1;
            for i in bands.clone() {
                let value = out.values[i];
                out.positions[i] = (length == 0 || value != largest).then_some(value);
            }
            band = bands.end;
        }
        Ok(out)
    }

    fn fill(
        &mut self,
        r: &mut BitReader<'_>,
        bands: std::ops::Range<usize>,
        length: u8,
    ) -> Result<(), Error> {
        for value in &mut self.values[bands] {
            *value = r
                .read(u32::from(length))
                .map_err(|_| damaged("scale factors run past the main data".into()))?
                as u8;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::bands::layouts;
    use super::super::bits::pack;
    use super::super::FrameHeader;
    use super::*;

    fn header(version: u8) -> FrameHeader {
        FrameHeader::parse(&[0xff, 0xe0 | version << 3 | 3, 0x90, 0x40]).unwrap()
    }

    fn granule(block: BlockType, mixed: bool, scalefac_compress: u32) -> Granule {
        Granule { block, mixed, scalefac_compress, ..Granule::default() }
    }

    #[test]
    fn mpeg1_lengths_change_at_band_eleven() {
        // Lengths 4 and 3: long bands 0 to 10, then 11 to 20.
        let g = granule(BlockType::Long, false, 15);
        let want: Vec<u8> = (0..21).map(|b| if b < 11 { b } else { (b - 11) & 7 }).collect();
        let fields: Vec<_> = want
            .iter()
            .enumerate()
            .map(|(band, &v)| (u32::from(v), if band < 11 { 4 } else { 3 }))
            .collect();
        let data = pack(&fields);
        let mut r = BitReader::new(&data);
        let layout = layouts(&header(3)).of(&g);
        let s = ScaleFactors::read_mpeg1(&mut r, &g, layout, &[false; 4], None).unwrap();
        assert_eq!(r.position(), 11 * 4 + 10 * 3);
        assert_eq!(s.values[..21], want[..]);
        assert_eq!(s.values[21], 0);
        assert_eq!(s.positions[6], Some(6));
        assert_eq!(s.positions[7], None);
        assert_eq!(s.positions[18], None);
    }

    #[test]
    fn mpeg1_short_and_mixed_counts() {
        for (mixed, low, high) in [(false, 18, 18), (true, 17, 18)] {
            let g = granule(BlockType::Short, mixed, 14);
            let data = pack(&[vec![(9, 4); low], vec![(2, 2); high]].concat());
            let mut r = BitReader::new(&data);
            let layout = layouts(&header(3)).of(&g);
            // Short granules read every scale factor, whatever scfsi says.
            let first = ScaleFactors::none();
            let s =
                ScaleFactors::read_mpeg1(&mut r, &g, layout, &[true; 4], Some(&first)).unwrap();
            assert_eq!(r.position(), low * 4 + high * 2);
            assert!(s.values[..low].iter().all(|&v| v == 9));
            assert!(s.values[low..low + high].iter().all(|&v| v == 2));
            assert!(s.values[low + high..].iter().all(|&v| v == 0));
        }
    }

    #[test]
    fn scfsi_reuses_the_groups_it_marks() {
        let g = granule(BlockType::Long, false, 13);
        let layout = layouts(&header(3)).of(&g);
        let mut first = ScaleFactors::none();
        for (band, value) in first.values[..21].iter_mut().enumerate() {
            *value = band as u8;
        }
        // Groups 1 and 3 come from granule 0; 0 and 2 are read, 3 bits each.
        let data = pack(&[(5, 3); 11]);
        let mut r = BitReader::new(&data);
        let scfsi = [false, true, false, true];
        let s = ScaleFactors::read_mpeg1(&mut r, &g, layout, &scfsi, Some(&first)).unwrap();
        assert_eq!(r.position(), 33);
        let want = [5, 5, 5, 5, 5, 5, 6, 7, 8, 9, 10, 5, 5, 5, 5, 5, 16, 17, 18, 19, 20];
        assert_eq!(s.values[..21], want);
    }

    #[test]
    fn lsf_lengths_and_partitions() {
        // `scalefac_compress`, intensity, the four lengths, how many bands
        // each covers, and `preflag`.
        type Case = (u32, bool, [usize; 4], [usize; 4], bool);
        let cases: [Case; 6] = [
            (((4 * 5 + 3) << 4) | (2 << 2) | 1, false, [4, 3, 2, 1], [6, 5, 5, 5], false),
            (400 + (((3 * 5 + 2) << 2) | 3), false, [3, 2, 3, 0], [6, 5, 7, 3], false),
            (500 + 3 * 3 + 2, false, [3, 2, 0, 0], [11, 10, 0, 0], true),
            ((4 * 36 + 5 * 6 + 3) << 1, true, [4, 5, 3, 0], [7, 7, 7, 0], false),
            ((180 + (3 << 4 | 2 << 2 | 1)) << 1, true, [3, 2, 1, 0], [6, 6, 6, 3], false),
            ((244 + 2 * 3 + 1) << 1, true, [2, 1, 0, 0], [8, 8, 5, 0], false),
        ];
        let ones = [0xffu8; 40];
        for (compress, intensity, lengths, counts, preflag) in cases {
            let g = granule(BlockType::Long, false, compress);
            let mut r = BitReader::new(&ones);
            let s = ScaleFactors::read_lsf(&mut r, &g, intensity).unwrap();
            let bits: usize = lengths.iter().zip(counts).map(|(l, c)| l * c).sum();
            assert_eq!(r.position(), bits, "{compress}");
            assert_eq!(s.preflag, preflag);
            let want: Vec<u8> = lengths
                .iter()
                .zip(counts)
                .flat_map(|(&l, c)| std::iter::repeat_n(((1u32 << l) - 1) as u8, c))
                .collect();
            assert_eq!(s.values[..21], want[..], "{compress}");
        }
    }

    #[test]
    fn the_largest_lsf_value_is_no_position() {
        // Lengths 3, 2, 1 over the partitions of a long granule.
        let g = granule(BlockType::Long, false, (180 + (3 << 4 | 2 << 2)) << 1);
        let data = pack(&[(7, 3), (6, 3), (0, 3), (3, 3), (7, 3), (1, 3), (3, 2), (2, 2), (0, 8)]);
        let mut r = BitReader::new(&data);
        let s = ScaleFactors::read_lsf(&mut r, &g, true).unwrap();
        assert_eq!(s.positions[..6], [None, Some(6), Some(0), Some(3), None, Some(1)]);
        assert_eq!(s.positions[6..8], [None, Some(2)]);
        // The third length is 0: position 0.
        assert_eq!(s.positions[12], Some(0));
    }
}
