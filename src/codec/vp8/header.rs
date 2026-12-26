//! The start of a frame: the bytes that are not compressed (RFC 6386, section
//! 9.1) and the frame header behind them (9.2 to 9.11, 19.2).

use std::ops::Range;

use super::bits::BoolDecoder;
use super::tables::{TOKENS, TOKEN_UPDATES, VECTORS, VECTOR_UPDATES};
use crate::Error;

/// The start code of a key frame.
const START_CODE: [u8; 3] = [0x9d, 0x01, 0x2a];
/// The bytes in front of the first partition.
const TAG_SIZE: usize = 3;
const KEY_TAG_SIZE: usize = TAG_SIZE + 7;

/// How much larger than it is coded a picture should be shown in one direction.
/// It changes nothing about the decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Upscaling {
    #[default]
    None,
    FiveFourths,
    FiveThirds,
    Double,
}

impl Upscaling {
    fn from_bits(bits: u16) -> Self {
        match bits & 3 {
            0 => Upscaling::None,
            1 => Upscaling::FiveFourths,
            2 => Upscaling::FiveThirds,
            _ => Upscaling::Double,
        }
    }
}

/// The size a key frame sets for itself and the frames after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Size {
    pub width: u16,
    pub height: u16,
    /// What the encoder asks a player to do: across, then down.
    pub upscaling: [Upscaling; 2],
}

/// The uncompressed bytes at the start of a frame (9.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tag {
    /// 0 to 3, and more for versions that do not exist yet.
    pub version: u8,
    pub shown: bool,
    /// The size of the first partition in bytes.
    first_partition: usize,
    /// Set for a key frame.
    pub key: Option<Size>,
}

impl Tag {
    pub fn parse(data: &[u8]) -> Result<Tag, Error> {
        let &[a, b, c, ..] = data else {
            return Err(cut_short());
        };
        let bits = u32::from_le_bytes([a, b, c, 0]);
        let mut tag = Tag {
            version: (bits >> 1 & 7) as u8,
            shown: bits >> 4 & 1 == 1,
            first_partition: (bits >> 5) as usize,
            key: None,
        };
        if bits & 1 == 0 {
            let Some(&[s0, s1, s2, w0, w1, h0, h1]) = data[TAG_SIZE..].first_chunk() else {
                return Err(cut_short());
            };
            if [s0, s1, s2] != START_CODE {
                return Err(Error::Decode("a VP8 key frame has no start code".into()));
            }
            let (across, down) = (u16::from_le_bytes([w0, w1]), u16::from_le_bytes([h0, h1]));
            let size = Size {
                width: across & 0x3fff,
                height: down & 0x3fff,
                upscaling: [across, down].map(|field| Upscaling::from_bits(field >> 14)),
            };
            if size.width == 0 || size.height == 0 {
                return Err(Error::Decode(format!("a VP8 key frame is {}x{}", size.width, size.height)));
            }
            tag.key = Some(size);
        }
        Ok(tag)
    }

    /// Where the first partition is in the frame.
    fn first_partition(&self) -> Range<usize> {
        let start = if self.key.is_some() { KEY_TAG_SIZE } else { TAG_SIZE };
        start..start + self.first_partition
    }
}

fn cut_short() -> Error {
    Error::Decode("a VP8 frame is cut short".into())
}

/// Whether a packet is a key frame, for a file that does not say so.
pub fn is_key_frame(data: &[u8]) -> bool {
    data.first().is_some_and(|byte| byte & 1 == 0)
}

/// Four values that replace a frame's own (or are added to it), one for each
/// segment (9.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Segmentation {
    pub enabled: bool,
    /// Whether the frame has a new map of segments.
    pub updates_map: bool,
    /// The values are the segment's own, not something to add.
    absolute: bool,
    quantizers: [i8; 4],
    filter_levels: [i8; 4],
    /// The probabilities of the map's tree.
    pub tree: [u8; 3],
}

impl Segmentation {
    fn read(&mut self, bits: &mut BoolDecoder) {
        self.updates_map = false;
        self.enabled = bits.flag();
        if !self.enabled {
            return;
        }
        self.updates_map = bits.flag();
        if bits.flag() {
            self.absolute = bits.flag();
            self.quantizers = std::array::from_fn(|_| bits.optional_signed(7).unwrap_or(0));
            self.filter_levels = std::array::from_fn(|_| bits.optional_signed(6).unwrap_or(0));
        }
        if self.updates_map {
            self.tree = std::array::from_fn(|_| if bits.flag() { bits.literal(8) } else { 255 });
        }
    }

    /// What `segment` makes of the frame's value `base`, which is at most `most`.
    fn adjusted(&self, values: &[i8; 4], segment: usize, base: u8, most: i32) -> i32 {
        let value = i32::from(values[segment]);
        match (self.enabled, self.absolute) {
            (false, _) => i32::from(base),
            (true, true) => value.clamp(0, most),
            (true, false) => (i32::from(base) + value).clamp(0, most),
        }
    }
}

/// What the header says about the loop filter (9.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct FilterHeader {
    pub simple: bool,
    /// 0 for no filter at all, whatever the segments say.
    pub level: u8,
    pub sharpness: u8,
    adjusts: bool,
    /// Added to the level by what the macroblock is predicted from: its own
    /// frame, the last one, golden, altref.
    reference_deltas: [i8; 4],
    /// The same by its mode, see [`FrameHeader::filter_level`].
    mode_deltas: [i8; 4],
}

impl FilterHeader {
    fn read(&mut self, bits: &mut BoolDecoder) {
        self.simple = bits.flag();
        self.level = bits.literal(6);
        self.sharpness = bits.literal(3);
        self.adjusts = bits.flag();
        if self.adjusts && bits.flag() {
            for delta in self.reference_deltas.iter_mut().chain(&mut self.mode_deltas) {
                if let Some(new) = bits.optional_signed(6) {
                    *delta = new;
                }
            }
        }
    }
}

/// The quantizer index of the frame and what is added to it for each kind of
/// coefficient (9.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Quantizer {
    pub index: u8,
    pub y_dc: i8,
    pub y2_dc: i8,
    pub y2_ac: i8,
    pub uv_dc: i8,
    pub uv_ac: i8,
}

/// Where golden or altref comes from after a frame (9.7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refresh {
    Keep,
    /// The frame itself.
    This,
    /// The last frame, as it was before this one.
    Last,
    /// The other one of golden and altref.
    Other,
}

impl Refresh {
    fn copied(bits: u8) -> Self {
        match bits {
            1 => Refresh::Last,
            2 => Refresh::Other,
            _ => Refresh::Keep,
        }
    }
}

/// The probabilities that last from frame to frame (9.9 to 9.11).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Probabilities {
    /// By the kind of block, the band and what came before (13.3).
    pub tokens: [[[[u8; 11]; 3]; 8]; 4],
    /// Of vertical and horizontal vector parts (17.1).
    pub vectors: [[u8; 19]; 2],
    /// Of the intra modes in an inter frame (16.1).
    pub luma_modes: [u8; 4],
    pub chroma_modes: [u8; 3],
}

impl Default for Probabilities {
    /// What every key frame starts from.
    fn default() -> Self {
        Probabilities {
            tokens: TOKENS,
            vectors: VECTORS,
            luma_modes: [112, 86, 140, 37],
            chroma_modes: [162, 101, 204],
        }
    }
}

impl Probabilities {
    fn read_tokens(&mut self, bits: &mut BoolDecoder) {
        let values = self.tokens.as_flattened_mut().as_flattened_mut().as_flattened_mut();
        for (value, &update) in values.iter_mut().zip(TOKEN_UPDATES.as_flattened().as_flattened().as_flattened()) {
            if bits.read(update) {
                *value = bits.literal(8);
            }
        }
    }

    fn read_modes_and_vectors(&mut self, bits: &mut BoolDecoder) {
        if bits.flag() {
            self.luma_modes = std::array::from_fn(|_| bits.literal(8));
        }
        if bits.flag() {
            self.chroma_modes = std::array::from_fn(|_| bits.literal(8));
        }
        let values = self.vectors.as_flattened_mut().iter_mut();
        for (value, &update) in values.zip(VECTOR_UPDATES.as_flattened()) {
            if bits.read(update) {
                *value = (bits.literal(7) << 1).max(1);
            }
        }
    }
}

/// What carries over from one frame header to the next.
#[derive(Clone, Debug, Default)]
pub struct HeaderState {
    pub size: Size,
    segmentation: Segmentation,
    filter: FilterHeader,
    /// Boxed: a frame gets a copy, and so does what it leaves behind.
    probabilities: Box<Probabilities>,
}

/// Everything the start of a frame says about it.
#[derive(Clone, Debug)]
pub struct FrameHeader {
    pub is_key: bool,
    pub version: u8,
    pub shown: bool,
    pub size: Size,
    pub segmentation: Segmentation,
    pub filter: FilterHeader,
    pub quantizer: Quantizer,
    pub golden: Refresh,
    pub altref: Refresh,
    /// Whether vectors into the last frame, golden and altref point the other
    /// way (9.7). Never set for the last frame.
    pub sign_bias: [bool; 3],
    pub refreshes_last: bool,
    /// Whether later frames start from the probabilities of this one.
    pub keeps_probabilities: bool,
    pub probabilities: Box<Probabilities>,
    /// How probable it is that a macroblock has coefficients, if macroblocks say
    /// so.
    pub not_skipped: Option<u8>,
    /// How probable an intra macroblock is, one that uses the last frame, and one
    /// that uses golden rather than altref.
    pub intra: u8,
    pub last: u8,
    pub golden_not_altref: u8,
    /// Where the partition is that has the rest of this header and what there is
    /// to say about each macroblock.
    pub first_partition: Range<usize>,
    /// Where each partition with coefficients is in the frame.
    pub partitions: Vec<Range<usize>>,
}

impl FrameHeader {
    /// Reads the header of the frame in `data`, which follows those that left
    /// `state` behind. Returns the decoder too, now at the first macroblock.
    /// `state` changes only if the header has no error.
    pub fn parse<'a>(data: &'a [u8], state: &mut HeaderState) -> Result<(FrameHeader, BoolDecoder<'a>), Error> {
        let tag = Tag::parse(data)?;
        let place = tag.first_partition();
        let first = data.get(place.clone()).ok_or_else(cut_short)?;
        let mut bits = BoolDecoder::new(first);
        let is_key = tag.key.is_some();
        // A key frame starts everything over.
        let mut next = match tag.key {
            Some(size) => HeaderState { size, ..HeaderState::default() },
            None => state.clone(),
        };
        if is_key {
            // The colour space, of which there is one, and whether the encoder
            // promises that no sample needs clamping. Clamping them all the same
            // changes nothing then.
            bits.literal(2);
        }
        next.segmentation.read(&mut bits);
        next.filter.read(&mut bits);
        let partitions = partitions(data, place.end, 1 << bits.literal(2))?;
        let quantizer = Quantizer {
            index: bits.literal(7),
            y_dc: bits.optional_signed(4).unwrap_or(0),
            y2_dc: bits.optional_signed(4).unwrap_or(0),
            y2_ac: bits.optional_signed(4).unwrap_or(0),
            uv_dc: bits.optional_signed(4).unwrap_or(0),
            uv_ac: bits.optional_signed(4).unwrap_or(0),
        };
        let (mut golden, mut altref) = (Refresh::This, Refresh::This);
        let mut sign_bias = [false; 3];
        if !is_key {
            let refreshed = [bits.flag(), bits.flag()];
            [golden, altref] =
                refreshed.map(|refreshed| if refreshed { Refresh::This } else { Refresh::copied(bits.literal(2)) });
            sign_bias = [false, bits.flag(), bits.flag()];
        }
        let keeps_probabilities = bits.flag();
        let refreshes_last = is_key || bits.flag();
        let mut probabilities = next.probabilities.clone();
        probabilities.read_tokens(&mut bits);
        let not_skipped = bits.flag().then(|| bits.literal(8));
        let (mut intra, mut last, mut golden_not_altref) = (0, 0, 0);
        if !is_key {
            [intra, last, golden_not_altref] = std::array::from_fn(|_| bits.literal(8));
            probabilities.read_modes_and_vectors(&mut bits);
        }
        // Two zero bytes at the end can have been left out.
        if bits.lacks_more_than(2) {
            return Err(cut_short());
        }
        if keeps_probabilities {
            next.probabilities.clone_from(&probabilities);
        }
        let header = FrameHeader {
            is_key,
            version: tag.version,
            shown: tag.shown,
            size: next.size,
            segmentation: next.segmentation,
            filter: next.filter,
            quantizer,
            golden,
            altref,
            sign_bias,
            refreshes_last,
            keeps_probabilities,
            probabilities,
            not_skipped,
            intra,
            last,
            golden_not_altref,
            first_partition: place,
            partitions,
        };
        *state = next;
        Ok((header, bits))
    }

    /// The quantizer index of the macroblocks in `segment`.
    pub fn quantizer_index(&self, segment: usize) -> i32 {
        self.segmentation.adjusted(&self.segmentation.quantizers, segment, self.quantizer.index, 127)
    }

    /// The loop filter level of a macroblock (9.3, 9.4): `reference` is 0 for one
    /// that is predicted from its own frame, 1 to 3 for the last frame, golden
    /// and altref.
    pub fn filter_level(&self, segment: usize, reference: usize, mode: FilterMode) -> u8 {
        let mut level = self.segmentation.adjusted(&self.segmentation.filter_levels, segment, self.filter.level, 63);
        if self.filter.adjusts {
            level += i32::from(self.filter.reference_deltas[reference]);
            if let Some(delta) = mode.delta() {
                level += i32::from(self.filter.mode_deltas[delta]);
            }
        }
        level.clamp(0, 63) as u8
    }
}

/// The kinds of macroblock that can have a loop filter level of their own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterMode {
    /// Intra, with one mode for all of the luma.
    Whole,
    /// Intra, with a mode for each 4x4 block.
    Blocks,
    /// Predicted from the same place in another frame.
    Zero,
    /// With one vector.
    Vector,
    /// With several.
    Split,
}

impl FilterMode {
    pub const ALL: [FilterMode; 5] =
        [FilterMode::Whole, FilterMode::Blocks, FilterMode::Zero, FilterMode::Vector, FilterMode::Split];

    /// Which of the mode deltas applies.
    fn delta(self) -> Option<usize> {
        match self {
            FilterMode::Whole => None,
            FilterMode::Blocks => Some(0),
            FilterMode::Zero => Some(1),
            FilterMode::Vector => Some(2),
            FilterMode::Split => Some(3),
        }
    }
}

/// Where the `count` partitions with coefficients are (9.5). The sizes of all but
/// the last stand at `start`, in three bytes each.
fn partitions(data: &[u8], start: usize, count: usize) -> Result<Vec<Range<usize>>, Error> {
    let sizes = data.get(start..start + 3 * (count - 1)).ok_or_else(cut_short)?;
    let mut at = start + sizes.len();
    let mut places = Vec::with_capacity(count);
    for size in sizes.as_chunks::<3>().0 {
        let size = u32::from_le_bytes([size[0], size[1], size[2], 0]) as usize;
        // What is missing at the end is noticed by whoever reads it.
        let end = (at + size).min(data.len());
        places.push(at..end);
        at = end;
    }
    places.push(at..data.len());
    Ok(places)
}

#[cfg(test)]
mod tests {
    use super::super::bits::encode;
    use super::*;

    /// The bools of a header.
    #[derive(Default)]
    struct Bools(Vec<(bool, u8)>);

    impl Bools {
        fn flags(mut self, flags: &[u8]) -> Self {
            self.0.extend(flags.iter().map(|&flag| (flag == 1, 128)));
            self
        }

        fn number(mut self, value: u32, bits: u32) -> Self {
            self.0.extend((0..bits).rev().map(|bit| (value >> bit & 1 == 1, 128)));
            self
        }

        /// A flag, a size and a sign.
        fn signed(self, value: i32, bits: u32) -> Self {
            self.flags(&[1]).number(value.unsigned_abs(), bits).flags(&[u8::from(value < 0)])
        }

        /// The token probabilities, with one new one if there is a value.
        fn tokens(mut self, first: Option<u8>) -> Self {
            let updates = TOKEN_UPDATES.as_flattened().as_flattened().as_flattened();
            self.0.push((first.is_some(), updates[0]));
            if let Some(value) = first {
                self = self.number(value.into(), 8);
            }
            self.0.extend(updates[1..].iter().map(|&update| (false, update)));
            self
        }

        fn vectors(mut self) -> Self {
            self.0.extend(VECTOR_UPDATES.as_flattened().iter().map(|&update| (false, update)));
            self
        }

        /// A frame with these bools in its first partition and nothing behind it.
        fn frame(self, tag: u8, size: Option<[u16; 2]>) -> Vec<u8> {
            let first = encode(&self.0);
            let tag = u32::from(tag) | (first.len() as u32) << 5;
            let mut frame = tag.to_le_bytes()[..3].to_vec();
            if let Some(size) = size {
                frame.extend(START_CODE);
                frame.extend(size.iter().flat_map(|side| side.to_le_bytes()));
            }
            frame.extend(first);
            frame
        }
    }

    /// Up to the partitions: segments with a value each, and filter deltas.
    fn with_segments() -> Bools {
        let mut bools = Bools::default().flags(&[1, 1, 1, 1]);
        for value in [10, -20, 0, 127] {
            bools = if value == 0 { bools.flags(&[0]) } else { bools.signed(value, 7) };
        }
        for value in [5, 0, -6, 63] {
            bools = if value == 0 { bools.flags(&[0]) } else { bools.signed(value, 6) };
        }
        bools = bools.flags(&[1]).number(200, 8).flags(&[0, 1]).number(3, 8);
        // The simple filter, level 33, sharpness 5.
        bools = bools.flags(&[1]).number(33, 6).number(5, 3).flags(&[1, 1]);
        for value in [2, 0, -2, -63, 4, -2, 2, 40] {
            bools = if value == 0 { bools.flags(&[0]) } else { bools.signed(value, 6) };
        }
        bools
    }

    /// Key frames have two bits more, for the colour space and for clamping.
    fn key_frame() -> Vec<u8> {
        let mut bools = Bools::default().flags(&[0, 1]);
        bools.0.extend(with_segments().0);
        bools
            .number(0, 2)
            .number(100, 7)
            .signed(-15, 4)
            .flags(&[0, 0])
            .signed(3, 4)
            // No sixth value, and the probabilities are kept.
            .flags(&[0, 1])
            .tokens(Some(77))
            .flags(&[1])
            .number(250, 8)
            .frame(0b1_0010, Some([176 | 1 << 14, 145 | 3 << 14]))
    }

    /// An inter frame that says as little as it can: `keeps` is whether later
    /// ones start from its probabilities, of which it changes one.
    fn inter_frame(keeps: u8, token: Option<u8>) -> Vec<u8> {
        Bools::default()
            .flags(&[1, 0, 0])
            // The normal filter, level 7, the same deltas as before.
            .flags(&[0])
            .number(7, 6)
            .number(0, 3)
            .flags(&[1, 0])
            .number(0, 2)
            .number(9, 7)
            .flags(&[0; 5])
            // Golden stays, altref becomes a copy of golden.
            .flags(&[0, 0])
            .number(0, 2)
            .number(2, 2)
            .flags(&[0, 1, keeps, 1])
            .tokens(token)
            .flags(&[0])
            .number(11, 8)
            .number(22, 8)
            .number(33, 8)
            .flags(&[0, 0])
            .vectors()
            .frame(0b0001, None)
    }

    #[test]
    fn a_key_frame_says_everything() {
        let data = key_frame();
        let mut state = HeaderState::default();
        let (header, _) = FrameHeader::parse(&data, &mut state).unwrap();
        assert!(header.is_key && header.shown && is_key_frame(&data));
        assert_eq!(header.version, 1);
        let size = Size { width: 176, height: 145, upscaling: [Upscaling::FiveFourths, Upscaling::Double] };
        assert_eq!((header.size, state.size), (size, size));
        assert_eq!(header.segmentation.tree, [200, 255, 3]);
        assert_eq!([0, 1, 2, 3].map(|segment| header.quantizer_index(segment)), [10, 0, 0, 127]);
        let quantizer = Quantizer { index: 100, y_dc: -15, uv_dc: 3, ..Quantizer::default() };
        assert_eq!(header.quantizer, quantizer);
        assert_eq!((header.golden, header.altref, header.refreshes_last), (Refresh::This, Refresh::This, true));
        assert_eq!(header.probabilities.tokens[0][0][0][0], 77);
        assert_eq!(header.not_skipped, Some(250));
        assert_eq!(header.partitions.len(), 1);
        assert_eq!(header.partitions[0], data.len()..data.len());
        // The level of segment 3 is 63, and of segment 1 it is 0.
        assert!(header.filter.simple && header.filter.level == 33 && header.filter.sharpness == 5);
        let level = |segment, reference, mode| header.filter_level(segment, reference, mode);
        assert_eq!(level(0, 0, FilterMode::Whole), 5 + 2);
        assert_eq!(level(0, 0, FilterMode::Blocks), 5 + 2 + 4);
        assert_eq!(level(1, 1, FilterMode::Split), 40);
        assert_eq!(level(3, 2, FilterMode::Zero), 63 - 2 - 2);
        assert_eq!(level(3, 3, FilterMode::Vector), 2);
        assert_eq!(level(3, 0, FilterMode::Blocks), 63);
    }

    #[test]
    fn inter_frames_go_on_from_what_was_there() {
        let mut state = HeaderState::default();
        FrameHeader::parse(&key_frame(), &mut state).unwrap();
        // One that changes a probability for itself only.
        let data = inter_frame(0, Some(99));
        let (header, _) = FrameHeader::parse(&data, &mut state).unwrap();
        assert!(!header.is_key && !header.shown);
        assert_eq!((header.size.width, header.size.height), (176, 145));
        assert_eq!((header.golden, header.altref), (Refresh::Keep, Refresh::Other));
        assert_eq!(header.sign_bias, [false, false, true]);
        assert_eq!((header.intra, header.last, header.golden_not_altref), (11, 22, 33));
        assert_eq!(header.not_skipped, None);
        assert_eq!(header.probabilities.tokens[0][0][0][0], 99);
        // The segments and the filter deltas are those of the key frame.
        assert!(header.segmentation.enabled && !header.segmentation.updates_map);
        assert_eq!(header.quantizer_index(3), 127);
        assert_eq!(header.filter_level(0, 0, FilterMode::Blocks), 11);
        let (header, _) = FrameHeader::parse(&inter_frame(1, None), &mut state).unwrap();
        assert_eq!(header.probabilities.tokens[0][0][0][0], 77);
        // And this one passes it on.
        FrameHeader::parse(&inter_frame(1, Some(44)), &mut state).unwrap();
        let (header, _) = FrameHeader::parse(&inter_frame(0, None), &mut state).unwrap();
        assert_eq!(header.probabilities.tokens[0][0][0][0], 44);
        // A key frame starts over.
        FrameHeader::parse(&key_frame(), &mut state).unwrap();
        let (header, _) = FrameHeader::parse(&inter_frame(0, None), &mut state).unwrap();
        assert_ne!(header.probabilities.tokens[0][0][0][0], 44);
    }

    #[test]
    fn a_damaged_header_is_an_error_and_changes_nothing() {
        let mut state = HeaderState::default();
        FrameHeader::parse(&key_frame(), &mut state).unwrap();
        let before = format!("{state:?}");
        let mut no_start_code = key_frame();
        no_start_code[3] ^= 1;
        let mut no_width = key_frame();
        no_width[6..8].copy_from_slice(&[0, 0x40]);
        let whole = inter_frame(1, Some(12));
        let key = key_frame();
        for (data, message) in [
            (&whole[..2], "cut short"),
            (&whole[..whole.len() - 1], "cut short"),
            (&key[..9], "cut short"),
            (&no_start_code[..], "start code"),
            (&no_width[..], "0x145"),
        ] {
            let error = FrameHeader::parse(data, &mut state).unwrap_err().to_string();
            assert!(error.contains(message), "{error}");
        }
        assert_eq!(format!("{state:?}"), before);
    }

    #[test]
    fn partitions_lie_where_their_sizes_say() {
        let mut data = vec![9; 5];
        data.extend([4, 0, 0, 0, 0, 0, 1, 1, 0]);
        data.extend([7; 20]);
        // The third is larger than what is left, so the last one is empty.
        assert_eq!(partitions(&data, 5, 4).unwrap(), [14..18, 18..18, 18..34, 34..34]);
        let whole = partitions(&data, 5, 1).unwrap();
        assert_eq!((whole.len(), whole[0].clone()), (1, 5..34));
        assert!(partitions(&data[..13], 5, 4).is_err());
    }
}
