//! Raw samples that a file has in another form than a [`Codec::Pcm`] packet:
//! with the highest byte first, or with the channels in another order.
//!
//! Packets have the channels in the order of a WAV file's speaker mask, from its
//! lowest bit on. Apple's files (`CoreAudioTypes.h`) and MP4 (ISO/IEC 14496-12,
//! 12.2.4, with the numbers of ISO/IEC 23091-3) name each channel, or give a
//! number that stands for a list of them.
//!
//! [`Codec::Pcm`]: crate::media::Codec::Pcm

use bytes::Bytes;

/// What has to be done to the bytes of each sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Change {
    #[default]
    None,
    /// The first byte of a sample of so many is the last one here.
    Reverse(usize),
    /// 8 bits with a sign, which have none here.
    Sign,
}

impl Change {
    pub(crate) fn apply(self, data: &mut [u8]) {
        match self {
            Change::None => {}
            Change::Reverse(2) => data.as_chunks_mut::<2>().0.iter_mut().for_each(|s| s.reverse()),
            Change::Reverse(3) => data.as_chunks_mut::<3>().0.iter_mut().for_each(|s| s.reverse()),
            Change::Reverse(size) => data.chunks_exact_mut(size.max(1)).for_each(<[u8]>::reverse),
            Change::Sign => data.iter_mut().for_each(|sample| *sample ^= 0x80),
        }
    }
}

/// Everything that has to be done to the packets of a track.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Recast {
    pub(crate) change: Change,
    /// Bytes in a sample, and where in the file's order each channel is. Empty
    /// if they are in order.
    pub(crate) order: (usize, Vec<u8>),
}

impl Recast {
    pub(crate) fn is_needed(&self) -> bool {
        *self != Recast::default()
    }

    pub(crate) fn apply(&self, data: Bytes) -> Bytes {
        let mut data = Vec::from(data);
        self.change.apply(&mut data);
        let (bytes, order) = (self.order.0.max(1), &self.order.1);
        if !order.is_empty() {
            let mut before = vec![0; bytes * order.len()];
            for all in data.chunks_exact_mut(before.len()) {
                before.copy_from_slice(all);
                for (to, &from) in all.chunks_exact_mut(bytes).zip(order) {
                    to.copy_from_slice(&before[usize::from(from) * bytes..][..bytes]);
                }
            }
        }
        data.into()
    }
}

/// Where the channels of a file are heard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Speakers {
    /// As in a WAV file.
    pub(crate) mask: u32,
    /// See [`Recast::order`].
    pub(crate) order: Vec<u8>,
}

impl Speakers {
    /// `places` has the bit of the mask for each channel. `None` when two have the
    /// same one.
    fn new(places: &[u8]) -> Option<Self> {
        let mask = places.iter().fold(0_u32, |mask, &place| mask | 1 << place);
        if places.is_empty() || mask.count_ones() as usize != places.len() {
            return None;
        }
        let mut order: Vec<u8> = (0..places.len() as u8).collect();
        order.sort_by_key(|&channel| places[usize::from(channel)]);
        if order.is_sorted() {
            order.clear();
        }
        Some(Speakers { mask, order })
    }

    /// From the bytes of an `AudioChannelLayout`, which a `chan` box has behind its
    /// version.
    pub(crate) fn from_apple(layout: &[u8], channels: u32) -> Option<Self> {
        let number = |at: usize| {
            layout.get(at..at + 4).map(|four| u32::from_be_bytes([four[0], four[1], four[2], four[3]]))
        };
        let speakers = match number(0)? {
            // One label for each channel, with coordinates behind it.
            0 => {
                let count = number(8)?.min(MOST) as usize;
                let labels: Vec<u32> = (0..count).map_while(|n| number(12 + 20 * n)).collect();
                // The other two are at the sides then.
                let has_rear = labels.contains(&33);
                let places: Option<Vec<u8>> = labels
                    .iter()
                    .map(|&label| match label {
                        5 | 6 if has_rear => Some(label as u8 + 4),
                        1..=18 => Some(label as u8 - 1),
                        33 | 34 => Some(label as u8 - 29),
                        42 => Some(2),
                        _ => None,
                    })
                    .collect();
                Speakers::new(&places?)
            }
            BITMAP => Some(Speakers { mask: number(4)?, order: Vec::new() }),
            tag => APPLE.iter().find(|&&(known, _)| known == tag).and_then(|(_, places)| Speakers::new(places)),
        };
        speakers.filter(|speakers| speakers.mask.count_ones() == channels)
    }

    /// From the bytes of a `chnl` box behind its version.
    pub(crate) fn from_iso(layout: &[u8], channels: u32) -> Option<Self> {
        // Bit 0 says that there are channels, and not only objects.
        let speakers = match layout {
            [structure, 0, places @ ..] if structure & 1 != 0 => {
                let places = places.get(..channels.min(MOST) as usize)?;
                let places: Option<Vec<u8>> = places
                    .iter()
                    .map(|&place| ISO.iter().find(|&&(number, _)| number == place).map(|&(_, bit)| bit))
                    .collect();
                Speakers::new(&places?)
            }
            [structure, known, ..] if structure & 1 != 0 => ISO_LISTS
                .iter()
                .find(|(number, _)| number == known)
                .and_then(|(_, places)| Speakers::new(places)),
            _ => None,
        };
        speakers.filter(|speakers| speakers.mask.count_ones() == channels)
    }

    /// The mask as a track has it.
    pub(crate) fn extra_data(&self) -> Vec<u8> {
        self.mask.to_le_bytes().to_vec()
    }
}

/// More channels than any list has.
const MOST: u32 = 32;

/// The tag that is followed by a mask, whose first 18 bits are those of a WAV file.
pub(crate) const BITMAP: u32 = 1 << 16;
/// The tags for one channel, and for two.
pub(crate) const MONO: u32 = 100 << 16 | 1;
pub(crate) const STEREO: u32 = 101 << 16 | 2;

/// Apple's tags for lists of channels: the count is in the lower half.
const APPLE: [(u32, &[u8]); 28] = [
    (MONO, &[2]),
    (STEREO, &[0, 1]),
    (102 << 16 | 2, &[0, 1]),
    (103 << 16 | 2, &[0, 1]),
    (108 << 16 | 4, &[0, 1, 4, 5]),
    (113 << 16 | 3, &[0, 1, 2]),
    (114 << 16 | 3, &[2, 0, 1]),
    (115 << 16 | 4, &[0, 1, 2, 8]),
    (116 << 16 | 4, &[2, 0, 1, 8]),
    (117 << 16 | 5, &[0, 1, 2, 9, 10]),
    (118 << 16 | 5, &[0, 1, 9, 10, 2]),
    (119 << 16 | 5, &[0, 2, 1, 9, 10]),
    (120 << 16 | 5, &[2, 0, 1, 9, 10]),
    (121 << 16 | 6, &[0, 1, 2, 3, 9, 10]),
    (122 << 16 | 6, &[0, 1, 9, 10, 2, 3]),
    (123 << 16 | 6, &[0, 2, 1, 9, 10, 3]),
    (124 << 16 | 6, &[2, 0, 1, 9, 10, 3]),
    (125 << 16 | 7, &[0, 1, 2, 3, 9, 10, 8]),
    (126 << 16 | 8, &[0, 1, 2, 3, 9, 10, 6, 7]),
    (127 << 16 | 8, &[2, 6, 7, 0, 1, 9, 10, 3]),
    (128 << 16 | 8, &[0, 1, 2, 3, 9, 10, 4, 5]),
    (131 << 16 | 3, &[0, 1, 8]),
    (132 << 16 | 4, &[0, 1, 9, 10]),
    (133 << 16 | 3, &[0, 1, 3]),
    (134 << 16 | 4, &[0, 1, 3, 8]),
    (135 << 16 | 5, &[0, 1, 3, 9, 10]),
    (136 << 16 | 4, &[0, 1, 2, 3]),
    (137 << 16 | 5, &[0, 1, 2, 3, 8]),
];

/// The numbers of ISO/IEC 23091-3 for a place, and the bits of the mask.
const ISO: [(u8, u8); 18] = [
    (0, 0),
    (1, 1),
    (2, 2),
    (3, 3),
    (8, 4),
    (9, 5),
    (6, 6),
    (7, 7),
    (10, 8),
    (4, 9),
    (5, 10),
    (25, 11),
    (17, 12),
    (19, 13),
    (18, 14),
    (20, 15),
    (22, 16),
    (21, 17),
];

/// The same for whole lists.
const ISO_LISTS: [(u8, &[u8]); 12] = [
    (1, &[2]),
    (2, &[0, 1]),
    (3, &[2, 0, 1]),
    (4, &[2, 0, 1, 8]),
    (5, &[2, 0, 1, 9, 10]),
    (6, &[2, 0, 1, 9, 10, 3]),
    (7, &[2, 6, 7, 0, 1, 9, 10, 3]),
    (9, &[0, 1, 8]),
    (10, &[0, 1, 9, 10]),
    (11, &[2, 0, 1, 9, 10, 8, 3]),
    (12, &[2, 0, 1, 9, 10, 4, 5, 3]),
    (14, &[2, 0, 1, 9, 10, 3, 12, 14]),
];

/// The bytes of a `chan` box behind its version, for a WAV file's `mask` if it is known.
/// Empty when nothing can be said.
pub(crate) fn apple_layout(mask: Option<u32>, channels: u8) -> Vec<u8> {
    let (tag, mask) = match (mask, channels) {
        (None, 1) => (MONO, 0),
        (None, 2) => (STEREO, 0),
        (Some(mask), _) if mask.count_ones() == channels.into() => {
            // More programs know the lists.
            let is_same = |places: &[u8]| {
                Speakers::new(places).is_some_and(|new| new.mask == mask && new.order.is_empty())
            };
            let known = APPLE.iter().find(|(_, places)| is_same(places));
            known.map_or((BITMAP, mask), |&(tag, _)| (tag, 0))
        }
        _ => return Vec::new(),
    };
    [tag, mask, 0].map(u32::to_be_bytes).concat()
}

/// The bytes of a `chnl` box behind its version; see [`apple_layout`].
pub(crate) fn iso_layout(mask: Option<u32>, channels: u8) -> Vec<u8> {
    let mask = match (mask, channels) {
        // One channel needs none.
        (None | Some(3), 2) => return vec![1, 2, 0, 0, 0, 0, 0, 0, 0, 0],
        (Some(mask), 2..) if mask.count_ones() == channels.into() => mask,
        _ => return Vec::new(),
    };
    let places = (0..32).filter(|bit| mask >> bit & 1 != 0);
    let places: Option<Vec<u8>> = places
        .map(|place| ISO.iter().find(|&&(_, bit)| bit == place).map(|&(number, _)| number))
        .collect();
    places.map_or(Vec::new(), |places| [&[1, 0][..], &places].concat())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_are_put_in_order() {
        let all = |change, data: &[u8]| {
            Recast { change, ..Recast::default() }.apply(Bytes::copy_from_slice(data)).to_vec()
        };
        assert_eq!(all(Change::None, &[1, 2, 3]), [1, 2, 3]);
        assert_eq!(all(Change::Reverse(2), &[1, 2, 3, 4]), [2, 1, 4, 3]);
        assert_eq!(all(Change::Reverse(3), &[1, 2, 3, 4, 5, 6]), [3, 2, 1, 6, 5, 4]);
        assert_eq!(all(Change::Reverse(4), &[1, 2, 3, 4]), [4, 3, 2, 1]);
        assert_eq!(all(Change::Sign, &[0, 0x80, 0xff]), [0x80, 0, 0x7f]);
    }

    #[test]
    fn channels_are_put_in_order() {
        // Centre, left, right, surround, low: as MPEG has them.
        let speakers = Speakers::from_iso(&[1, 6, 0, 0, 0, 0, 0, 0, 0, 0], 6).unwrap();
        assert_eq!(speakers, Speakers { mask: 0x60f, order: vec![1, 2, 0, 5, 3, 4] });
        let recast = Recast { change: Change::Reverse(2), order: (2, speakers.order) };
        assert!(recast.is_needed());
        let file: Vec<u8> = (0..24).collect();
        let packet = recast.apply(file.into());
        assert_eq!(packet[..12], [3, 2, 5, 4, 1, 0, 11, 10, 7, 6, 9, 8]);
        assert_eq!(packet[12..14], [15, 14]);
    }

    #[test]
    fn every_list_is_as_long_as_its_tag_says() {
        for (tag, places) in APPLE {
            assert_eq!(tag & 0xffff, places.len() as u32);
            let layout = [tag, 0, 0].map(u32::to_be_bytes).concat();
            assert!(Speakers::from_apple(&layout, tag & 0xffff).is_some(), "{tag:#x}");
        }
        for (number, places) in ISO_LISTS {
            assert!(Speakers::from_iso(&[1, number], places.len() as u32).is_some(), "{number}");
        }
    }

    #[test]
    fn layouts_are_read_as_they_are_written() {
        for (mask, channels) in [(4, 1), (3, 2), (0x3f, 6), (0x60f, 6), (0x63f, 8), (0x103, 3), (0x2d63f, 12)] {
            let apple = apple_layout(Some(mask), channels);
            let count = channels.into();
            assert_eq!(Speakers::from_apple(&apple, count).unwrap().mask, mask);
            let iso = iso_layout(Some(mask), channels);
            assert!(iso.is_empty() && channels == 1 || Speakers::from_iso(&iso, count).unwrap().mask == mask);
        }
        // What does not fit is not said, and one is not believed for another count.
        assert!(apple_layout(Some(3), 6).is_empty() && iso_layout(None, 6).is_empty());
        assert_eq!(Speakers::from_apple(&apple_layout(None, 2), 3), None);
        assert_eq!(Speakers::from_apple(&[0; 3], 1), None);
    }

    #[test]
    fn labels_say_where_each_channel_is() {
        let layout = |labels: &[u32]| {
            let mut layout = [0, 0, labels.len() as u32].map(u32::to_be_bytes).concat();
            for label in labels {
                layout.extend([*label, 0, 0, 0, 0].map(u32::to_be_bytes).concat());
            }
            Speakers::from_apple(&layout, labels.len() as u32)
        };
        assert_eq!(layout(&[2, 1]), Some(Speakers { mask: 3, order: vec![1, 0] }));
        assert_eq!(layout(&[42]).unwrap().mask, 4);
        assert_eq!(layout(&[1, 2, 3, 4, 5, 6]).unwrap().mask, 0x3f);
        assert_eq!(layout(&[1, 2, 3, 4, 5, 6, 33, 34]).unwrap().mask, 0x63f);
        assert_eq!(layout(&[1, 1]), None);
        assert_eq!(layout(&[1, 400]), None);
    }
}
