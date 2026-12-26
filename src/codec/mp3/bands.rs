//! Layer III scale factor bands: ISO/IEC 11172-3 table B.8, ISO/IEC 13818-3
//! table B.2, and the bands MPEG-2.5 decoders agree on. The widths were
//! taken from `minimp3.h` (public domain, CC0).

use std::sync::OnceLock;

use super::header::{FrameHeader, Version};
use super::side_info::{BlockType, Granule};

/// Frequency lines in one granule of one channel.
pub(crate) const LINES: usize = 576;

/// Lines in one of the 32 subbands.
pub(crate) const SUBBAND: usize = 18;

/// The most bands a granule can have: 13 short bands of three windows.
pub(crate) const MAX_BANDS: usize = 39;

/// Widths of the 22 long bands, by version and sampling frequency. The last
/// band has no scale factor of its own.
const LONG: [[[u16; 22]; 3]; 3] = [
    // MPEG-1: 44.1, 48 and 32 kHz.
    [
        [4, 4, 4, 4, 4, 4, 6, 6, 8, 8, 10, 12, 16, 20, 24, 28, 34, 42, 50, 54, 76, 158],
        [4, 4, 4, 4, 4, 4, 6, 6, 6, 8, 10, 12, 16, 18, 22, 28, 34, 40, 46, 54, 54, 192],
        [4, 4, 4, 4, 4, 4, 6, 6, 8, 10, 12, 16, 20, 24, 30, 38, 46, 56, 68, 84, 102, 26],
    ],
    // MPEG-2: 22.05, 24 and 16 kHz.
    [
        [6, 6, 6, 6, 6, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 38, 46, 52, 60, 68, 58, 54],
        [6, 6, 6, 6, 6, 6, 8, 10, 12, 14, 16, 18, 22, 26, 32, 38, 46, 54, 62, 70, 76, 36],
        [6, 6, 6, 6, 6, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 38, 46, 52, 60, 68, 58, 54],
    ],
    // MPEG-2.5: 11.025, 12 and 8 kHz.
    [
        [6, 6, 6, 6, 6, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 38, 46, 52, 60, 68, 58, 54],
        [6, 6, 6, 6, 6, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 38, 46, 52, 60, 68, 58, 54],
        [12, 12, 12, 12, 12, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 76, 90, 2, 2, 2, 2, 2],
    ],
];

/// Widths of one window of the 13 short bands, in the same order.
const SHORT: [[[u16; 13]; 3]; 3] = [
    [
        [4, 4, 4, 4, 6, 8, 10, 12, 14, 18, 22, 30, 56],
        [4, 4, 4, 4, 6, 6, 10, 12, 14, 16, 20, 26, 66],
        [4, 4, 4, 4, 6, 8, 12, 16, 20, 26, 34, 42, 12],
    ],
    [
        [4, 4, 4, 6, 6, 8, 10, 14, 18, 26, 32, 42, 18],
        [4, 4, 4, 6, 8, 10, 12, 14, 18, 24, 32, 44, 12],
        [4, 4, 4, 6, 8, 10, 12, 14, 18, 24, 30, 40, 18],
    ],
    [
        [4, 4, 4, 6, 8, 10, 12, 14, 18, 24, 30, 40, 18],
        [4, 4, 4, 6, 8, 10, 12, 14, 18, 24, 30, 40, 18],
        [8, 8, 8, 12, 16, 20, 24, 28, 36, 2, 2, 2, 26],
    ],
];

/// A run of lines that shares one scale factor. In a short band each of the
/// three windows is a band of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Band {
    /// First line, in the order the lines are coded.
    pub(crate) start: usize,
    pub(crate) width: usize,
    /// 0 to 2 in a short band, `None` in a long one.
    pub(crate) window: Option<u8>,
}

/// The bands of one granule, in coded order: long bands, then short ones,
/// each short band window by window.
#[derive(Debug)]
pub(crate) struct Layout {
    pub(crate) bands: Vec<Band>,
    /// How many of `bands` are long.
    pub(crate) long_bands: usize,
}

impl Layout {
    fn new(long: &[u16], short_from: usize, short: &[u16]) -> Layout {
        let mut bands = Vec::with_capacity(MAX_BANDS);
        let mut start = 0;
        for &width in long {
            let width = usize::from(width);
            bands.push(Band { start, width, window: None });
            start += width;
        }
        for &width in &short[short_from..] {
            let width = usize::from(width);
            for window in 0..3 {
                bands.push(Band { start, width, window: Some(window) });
                start += width;
            }
        }
        debug_assert_eq!(start, LINES);
        Layout { bands, long_bands: long.len() }
    }

    /// The first line that belongs to short bands; `LINES` when none does.
    pub(crate) fn short_start(&self) -> usize {
        self.bands.get(self.long_bands).map_or(LINES, |b| b.start)
    }
}

/// The bands of one version and sampling frequency.
pub(crate) struct Layouts {
    long: Layout,
    short: Layout,
    /// Long bands below short band 3, short bands from there on. The long
    /// part is two subbands, or four at 8 kHz, whose bands are twice as wide.
    mixed: Layout,
}

impl Layouts {
    /// The bands `granule` is coded in.
    pub(crate) fn of(&self, granule: &Granule) -> &Layout {
        match (granule.block, granule.mixed) {
            (BlockType::Short, false) => &self.short,
            (BlockType::Short, true) => &self.mixed,
            _ => &self.long,
        }
    }

    /// The first lines of regions 1 and 2 of the big values (section
    /// 2.4.2.7, `region0_count` and `region1_count`; `region_address` in
    /// 13818-3).
    pub(crate) fn region_starts(&self, granule: &Granule) -> (usize, usize) {
        match granule.regions {
            // Three short bands, or eight long ones, then all the rest.
            None if granule.block == BlockType::Short => (self.short.bands[9].start, LINES),
            None => (self.long.bands[8].start, LINES),
            Some((region0, region1)) => {
                let start = |band: usize| self.long.bands.get(band).map_or(LINES, |b| b.start);
                (start(region0 + 1), start(region0 + region1 + 2))
            }
        }
    }
}

/// The bands of the version and sampling frequency `header` states.
pub(crate) fn layouts(header: &FrameHeader) -> &'static Layouts {
    static ALL: OnceLock<Vec<Layouts>> = OnceLock::new();
    let all = ALL.get_or_init(|| {
        (0..9)
            .map(|i| {
                let long = &LONG[i / 3][i % 3];
                let short = &SHORT[i / 3][i % 3];
                Layouts {
                    long: Layout::new(long, 13, short),
                    short: Layout::new(&[], 0, short),
                    mixed: Layout::new(&long[..if i < 3 { 8 } else { 6 }], 3, short),
                }
            })
            .collect()
    });
    let version = match header.version {
        Version::Mpeg1 => 0,
        Version::Mpeg2 => 1,
        Version::Mpeg25 => 2,
    };
    &all[version * 3 + usize::from(header.rate_index)]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bands of a sampling frequency, through a real header.
    fn at(sample_rate: u32) -> &'static Layouts {
        let header = (0..=0xffu8)
            .flat_map(|b| (0..3u8).map(move |rate| [0xff, 0xe0 | b, 0x10 | rate << 2, 0]))
            .filter_map(|h| FrameHeader::parse(&h))
            .find(|h| h.sample_rate == sample_rate && h.layer == super::super::Layer::III);
        layouts(&header.unwrap())
    }

    fn starts(layout: &Layout, windows: usize) -> Vec<usize> {
        layout.bands.iter().step_by(windows).map(|b| b.start / windows).collect()
    }

    #[test]
    fn every_layout_covers_the_granule() {
        for rate in [44100, 48000, 32000, 22050, 24000, 16000, 11025, 12000, 8000] {
            let all = at(rate);
            let (mixed_long, mixed) = if rate >= 32000 { (8, 38) } else { (6, 36) };
            for (layout, long, count) in
                [(&all.long, 22, 22), (&all.short, 0, 39), (&all.mixed, mixed_long, mixed)]
            {
                assert_eq!((layout.long_bands, layout.bands.len()), (long, count), "{rate}");
                let mut next = 0;
                for band in &layout.bands {
                    assert_eq!(band.start, next);
                    next += band.width;
                }
                assert_eq!(next, LINES);
            }
            // A mixed granule changes over on a subband boundary.
            let change = all.mixed.short_start();
            assert_eq!(change, if rate == 8000 { 72 } else { 36 }, "{rate}");
        }
    }

    #[test]
    fn mpeg25_has_its_own_bands() {
        // 11.025 and 12 kHz use the bands of 16 kHz, not those of the MPEG-2
        // rate with the same code.
        for rate in [11025, 12000] {
            assert_eq!(starts(&at(rate).long, 1), starts(&at(16000).long, 1));
            assert_eq!(starts(&at(rate).short, 3), starts(&at(16000).short, 3));
        }
        assert_ne!(starts(&at(11025).short, 3), starts(&at(22050).short, 3));
        assert_ne!(starts(&at(12000).long, 1), starts(&at(24000).long, 1));
        assert_eq!(
            starts(&at(8000).long, 1),
            [
                0, 12, 24, 36, 48, 60, 72, 88, 108, 132, 160, 192, 232, 280, 336, 400, 476, 566,
                568, 570, 572, 574
            ]
        );
        assert_eq!(
            starts(&at(8000).short, 3),
            [0, 8, 16, 24, 36, 52, 72, 96, 124, 160, 162, 164, 166]
        );
    }

    #[test]
    fn regions_of_window_switching_granules() {
        let granule =
            |block, mixed, regions| Granule { block, mixed, regions, ..Granule::default() };
        let long = granule(BlockType::Long, false, Some((2, 4)));
        assert_eq!(at(44100).region_starts(&long), (12, 36));
        let past_the_end = granule(BlockType::Long, false, Some((15, 7)));
        assert_eq!(at(44100).region_starts(&past_the_end), (162, LINES));
        let short = granule(BlockType::Short, false, None);
        let start = granule(BlockType::Start, false, None);
        for (rate, short_lines, long_lines) in [(44100, 36, 36), (24000, 36, 54), (8000, 72, 108)] {
            assert_eq!(at(rate).region_starts(&short), (short_lines, LINES));
            assert_eq!(at(rate).region_starts(&start), (long_lines, LINES));
        }
    }
}
