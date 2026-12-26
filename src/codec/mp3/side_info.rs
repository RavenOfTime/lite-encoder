//! Layer III side information: ISO/IEC 11172-3 sections 2.4.1.7 and
//! 2.4.2.7, and the shorter MPEG-2 form of ISO/IEC 13818-3 section 2.4.1.7.

use super::bands::LINES;
use super::bits::BitReader;
use super::damaged;
use super::header::FrameHeader;
use crate::Error;

/// `block_type`: which window the granule's transform uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum BlockType {
    #[default]
    Long,
    Start,
    Short,
    Stop,
}

/// What the side information says about one channel of one granule.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Granule {
    /// Bits of scale factors and Huffman codes in the main data.
    pub(crate) part2_3_length: usize,
    /// Pairs of lines in the big values part.
    pub(crate) big_values: usize,
    pub(crate) global_gain: i32,
    pub(crate) scalefac_compress: u32,
    pub(crate) block: BlockType,
    /// The lowest subbands keep the normal long window.
    pub(crate) mixed: bool,
    /// Huffman table of each region of the big values.
    pub(crate) table_select: [u8; 3],
    pub(crate) subblock_gain: [i32; 3],
    /// `region0_count` and `region1_count`; `None` in a granule that
    /// switches windows, where the regions are fixed.
    pub(crate) regions: Option<(usize, usize)>,
    /// Never set by an MPEG-2 frame: there it comes with `scalefac_compress`.
    pub(crate) preflag: bool,
    pub(crate) scalefac_scale: bool,
    pub(crate) count1table_select: bool,
}

/// The side information of one frame.
#[derive(Debug, Clone, Default)]
pub(crate) struct SideInfo {
    /// Where the main data starts, in bytes back from the end of the
    /// previous frame's main data.
    pub(crate) main_data_begin: usize,
    /// By channel and scale factor group: granule 1 reuses granule 0's.
    pub(crate) scfsi: [[bool; 4]; 2],
    /// By granule and channel. LSF frames use only the first granule.
    pub(crate) granules: [[Granule; 2]; 2],
}

impl SideInfo {
    pub(crate) fn parse(header: &FrameHeader, data: &[u8]) -> Result<SideInfo, Error> {
        let mut r = BitReader::new(data);
        let channels = usize::from(header.channels);
        let lsf = header.is_lsf();
        let mut side = SideInfo {
            main_data_begin: r.read(if lsf { 8 } else { 9 })? as usize,
            ..SideInfo::default()
        };
        // private_bits.
        r.read(match (lsf, channels) {
            (false, 1) => 5,
            (false, _) => 3,
            (true, 1) => 1,
            (true, _) => 2,
        })?;
        if !lsf {
            for group in side.scfsi[..channels].iter_mut().flatten() {
                *group = r.read_bit()?;
            }
        }
        for granule in &mut side.granules[..if lsf { 1 } else { 2 }] {
            for channel in &mut granule[..channels] {
                *channel = Granule::read(&mut r, lsf)?;
            }
        }
        debug_assert_eq!(r.position(), 8 * header.side_info_length());
        Ok(side)
    }
}

impl Granule {
    fn read(r: &mut BitReader<'_>, lsf: bool) -> Result<Granule, Error> {
        let mut g = Granule {
            part2_3_length: r.read(12)? as usize,
            big_values: r.read(9)? as usize,
            global_gain: r.read(8)? as i32,
            scalefac_compress: r.read(if lsf { 9 } else { 4 })?,
            ..Granule::default()
        };
        if 2 * g.big_values > LINES {
            return Err(damaged(format!("big_values {} is over 288", g.big_values)));
        }
        if r.read_bit()? {
            g.block = match r.read(2)? {
                1 => BlockType::Start,
                2 => BlockType::Short,
                3 => BlockType::Stop,
                _ => return Err(damaged("block type 0 is reserved in a window switch".into())),
            };
            g.mixed = r.read_bit()?;
            for table in &mut g.table_select[..2] {
                *table = r.read(5)? as u8;
            }
            for gain in &mut g.subblock_gain {
                *gain = r.read(3)? as i32;
            }
        } else {
            for table in &mut g.table_select {
                *table = r.read(5)? as u8;
            }
            g.regions = Some((r.read(4)? as usize, r.read(3)? as usize));
        }
        if !lsf {
            g.preflag = r.read_bit()?;
        }
        g.scalefac_scale = r.read_bit()?;
        g.count1table_select = r.read_bit()?;
        Ok(g)
    }
}

#[cfg(test)]
mod tests {
    use super::super::bits::pack;
    use super::*;

    fn header(version: u8, mode: u8) -> FrameHeader {
        FrameHeader::parse(&[0xff, 0xe0 | version << 3 | 3, 0x90, mode << 6]).unwrap()
    }

    #[test]
    fn reads_an_mpeg1_stereo_frame() {
        let mut fields = vec![(300, 9), (0, 3), (0b0101, 4), (0b1000, 4)];
        for i in 0..4 {
            fields.extend([(1000 + i, 12), (100 + i, 9), (200 + i, 8), (i, 4)]);
            if i == 2 {
                // Window switching: short, mixed, two tables, three gains.
                fields.extend([(1, 1), (2, 2), (1, 1), (13, 5), (24, 5), (1, 3), (2, 3), (7, 3)]);
            } else {
                fields.extend([(0, 1), (1, 5), (2, 5), (31, 5), (15, 4), (7, 3)]);
            }
            fields.extend([(1, 1), (0, 1), (1, 1)]);
        }
        let data = pack(&fields);
        assert_eq!(data.len(), 32);
        let side = SideInfo::parse(&header(3, 0), &data).unwrap();
        assert_eq!(side.main_data_begin, 300);
        assert_eq!(side.scfsi, [[false, true, false, true], [true, false, false, false]]);
        let g = &side.granules[0][1];
        assert_eq!((g.part2_3_length, g.big_values, g.global_gain), (1001, 101, 201));
        assert_eq!((g.scalefac_compress, g.block, g.mixed), (1, BlockType::Long, false));
        assert_eq!((g.table_select, g.regions), ([1, 2, 31], Some((15, 7))));
        assert!(g.preflag && !g.scalefac_scale && g.count1table_select);
        let g = &side.granules[1][0];
        assert_eq!((g.block, g.mixed, g.regions), (BlockType::Short, true, None));
        assert_eq!((g.table_select, g.subblock_gain), ([13, 24, 0], [1, 2, 7]));
    }

    #[test]
    fn reads_an_mpeg2_mono_frame() {
        let data = pack(&[
            (200, 8),
            (1, 1),
            (900, 12),
            (288, 9),
            (255, 8),
            (511, 9),
            (0, 1),
            (3, 5),
            (5, 5),
            (6, 5),
            (4, 4),
            (3, 3),
            (1, 1),
            (0, 1),
        ]);
        assert_eq!(data.len(), 9);
        let side = SideInfo::parse(&header(2, 3), &data).unwrap();
        assert_eq!(side.main_data_begin, 200);
        let g = &side.granules[0][0];
        assert_eq!((g.big_values, g.scalefac_compress), (288, 511));
        assert_eq!(g.table_select, [3, 5, 6]);
        assert!(!g.preflag && g.scalefac_scale && !g.count1table_select);
    }

    #[test]
    fn refuses_reserved_and_impossible_values() {
        let frame = |big_values, switch, block| {
            pack(&[
                (0, 9),
                (0, 5),
                (0, 4),
                (0, 12),
                (big_values, 9),
                (0, 8),
                (0, 4),
                (switch, 1),
                (block, 2),
                (0, 82),
            ])
        };
        assert!(SideInfo::parse(&header(3, 3), &frame(289, 0, 0)).is_err());
        assert!(SideInfo::parse(&header(3, 3), &frame(0, 1, 0)).is_err());
        assert!(SideInfo::parse(&header(3, 3), &frame(288, 1, 1)).is_ok());
        assert!(SideInfo::parse(&header(3, 3), &frame(288, 1, 1)[..16]).is_err());
    }
}
