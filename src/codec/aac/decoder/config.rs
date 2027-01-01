//! The decoder's view of the setup data: `AudioSpecificConfig` and
//! `GASpecificConfig` (ISO/IEC 14496-3, subpart 1, section 1.6.2.1, and
//! subpart 4, section 4.4.1), the channel configurations of table 1.19, and
//! `program_config_element()` (subpart 4, section 4.4.1.1, table 4.2).
//!
//! It refuses every stream this decoder cannot play correctly, naming why,
//! and works out which syntax element carries which output channel.

use super::bits::BitReader;
use super::tables::SAMPLE_RATES;
use crate::Error;

fn refuse(what: &str) -> Error {
    Error::Decode(format!("{what} is not decoded"))
}

/// The kind of a channel-carrying syntax element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ElementKind {
    /// `single_channel_element()`: one channel.
    Single,
    /// `channel_pair_element()`: two channels.
    Pair,
    /// `lfe_channel_element()`: one low-frequency channel.
    Lfe,
}

impl ElementKind {
    pub(crate) fn channels(self) -> usize {
        match self {
            ElementKind::Pair => 2,
            ElementKind::Single | ElementKind::Lfe => 1,
        }
    }
}

/// One element a frame must carry, and where its channels go in the output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Slot {
    pub kind: ElementKind,
    /// `element_instance_tag` the element must carry. `None` for the fixed
    /// channel configurations, whose elements are matched by their order.
    pub tag: Option<u8>,
    /// Output channel of each of the element's channels.
    pub outputs: [usize; 2],
}

/// Whether a stream has spectral band replication (SBR), as far as its setup data
/// says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Replication {
    /// It says that there is none. Data for it is left alone.
    Never,
    /// It says nothing. The first frame decides, as in ffmpeg.
    AsFound { is_half: bool },
    /// `is_half` is for a stream whose setup data gives the output the rate of the
    /// core: only the lower half of the bands is put together. Every other output
    /// has twice the rate of the core, whatever the setup data says.
    Always { is_half: bool },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DecoderConfig {
    /// Index into the rate-dependent tables, 0 to 12.
    pub sampling_index: usize,
    pub sample_rate: u32,
    /// Channels of the core.
    pub channels: usize,
    /// Samples of the core in a frame.
    pub frame: usize,
    pub replication: Replication,
    /// Whether one channel can become two through parametric stereo. Without a word
    /// about that in the setup data it can, and ffmpeg gives two channels then,
    /// whether the frames have any data for it or not.
    pub may_split: bool,
    /// The elements every frame carries, in the order the bitstream must
    /// send them when `tag` is `None`.
    pub slots: Vec<Slot>,
}

fn read_object_type(r: &mut BitReader<'_>) -> Result<u32, Error> {
    let value = r.read(5)?;
    Ok(if value == 31 { 32 + r.read(6)? } else { value })
}

/// `samplingFrequencyIndex`, or a 24-bit rate after index 15. Returns the
/// table index and the rate in Hz.
fn read_sampling(r: &mut BitReader<'_>) -> Result<(usize, u32), Error> {
    let index = r.read(4)? as usize;
    match index {
        0..=12 => Ok((index, SAMPLE_RATES[index])),
        15 => {
            let rate = r.read(24)?;
            if rate == 0 {
                return Err(Error::Decode("AAC sample rate is 0".into()));
            }
            Ok((index_for_rate(rate), rate))
        }
        _ => Err(Error::Decode(format!("AAC sample rate index {index} is reserved"))),
    }
}

/// The table index for a rate given in full (subpart 4, table 4.82): the
/// nearest standard rate, with the boundaries halfway between them.
pub(crate) fn index_for_rate(rate: u32) -> usize {
    const LOWER_BOUNDS: [u32; 11] =
        [92017, 75132, 55426, 46009, 37566, 27713, 23004, 18783, 13856, 11502, 9391];
    LOWER_BOUNDS.iter().position(|&bound| rate >= bound).unwrap_or(11)
}

/// Channel positions in the order the output interleaves them. Only the
/// positions a supported layout can use are listed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Position {
    FrontLeft,
    FrontRight,
    FrontCentre,
    LowFrequency,
    BackLeft,
    BackRight,
    FrontLeftOfCentre,
    FrontRightOfCentre,
    BackCentre,
    SideLeft,
    SideRight,
}

/// An element, the tag it must carry, and the positions of its channels.
type Placed = (ElementKind, Option<u8>, [Position; 2]);

/// Turn a list of elements with the positions of their channels into slots
/// that send each channel to its place in the output order.
fn slots_from_positions(elements: &[Placed]) -> Vec<Slot> {
    let mut used: Vec<Position> = Vec::new();
    for (kind, _, positions) in elements {
        used.extend_from_slice(&positions[..kind.channels()]);
    }
    used.sort();
    let output = |p: Position| used.iter().position(|&u| u == p).unwrap_or(0);
    elements
        .iter()
        .map(|&(kind, tag, positions)| Slot {
            kind,
            tag,
            outputs: [output(positions[0]), output(positions[1])],
        })
        .collect()
}

/// The elements of channel configurations 1 to 7 (subpart 1, table 1.19),
/// in bitstream order. The places in configuration 7 are not the table's, see
/// there.
pub(crate) fn fixed_layout(configuration: u32) -> Vec<Slot> {
    use ElementKind::*;
    use Position::*;
    let elements: &[Placed] = match configuration {
        1 => &[(Single, None, [FrontCentre, FrontCentre])],
        2 => &[(Pair, None, [FrontLeft, FrontRight])],
        3 => &[(Single, None, [FrontCentre, FrontCentre]), (Pair, None, [FrontLeft, FrontRight])],
        4 => &[
            (Single, None, [FrontCentre, FrontCentre]),
            (Pair, None, [FrontLeft, FrontRight]),
            (Single, None, [BackCentre, BackCentre]),
        ],
        5 => &[
            (Single, None, [FrontCentre, FrontCentre]),
            (Pair, None, [FrontLeft, FrontRight]),
            (Pair, None, [BackLeft, BackRight]),
        ],
        6 => &[
            (Single, None, [FrontCentre, FrontCentre]),
            (Pair, None, [FrontLeft, FrontRight]),
            (Pair, None, [BackLeft, BackRight]),
            (Lfe, None, [LowFrequency, LowFrequency]),
        ],
        // Centre, two front pairs, back pair, LFE. The table puts the first
        // front pair between the centre and the second. Files in the wild mean
        // the usual 7.1 with speakers at the sides, and ffmpeg plays them that
        // way, so the first pair is left and right here and the second is the
        // sides: FL FR FC LFE BL BR SL SR.
        _ => &[
            (Single, None, [FrontCentre, FrontCentre]),
            (Pair, None, [FrontLeft, FrontRight]),
            (Pair, None, [SideLeft, SideRight]),
            (Pair, None, [BackLeft, BackRight]),
            (Lfe, None, [LowFrequency, LowFrequency]),
        ],
    };
    slots_from_positions(elements)
}

/// What a `program_config_element()` says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProgramConfig {
    pub sampling_index: usize,
    /// `(is_cpe, element_instance_tag)` of the front, side and back elements.
    pub front: Vec<(bool, u8)>,
    pub side: Vec<(bool, u8)>,
    pub back: Vec<(bool, u8)>,
    pub lfe: Vec<u8>,
    pub coupling: usize,
}

/// Read a `program_config_element()` after its 3-bit element id. `r` must
/// count bits from the start of the block the element sits in, so its byte
/// alignment lands where the encoder put it.
pub(crate) fn read_program_config(r: &mut BitReader<'_>) -> Result<ProgramConfig, Error> {
    let _element_instance_tag = r.read(4)?;
    let _object_type = r.read(2)?;
    let sampling_index = r.read(4)? as usize;
    let front_count = r.read(4)?;
    let side_count = r.read(4)?;
    let back_count = r.read(4)?;
    let lfe_count = r.read(2)?;
    let data_count = r.read(3)?;
    let coupling_count = r.read(4)?;
    // mono_mixdown, stereo_mixdown: a flag and a 4-bit element number each.
    for _ in 0..2 {
        if r.read_bit()? {
            r.skip(4)?;
        }
    }
    // matrix_mixdown_idx (2 bits) and pseudo_surround_enable (1 bit).
    if r.read_bit()? {
        r.skip(3)?;
    }
    let mut read_list = |count: u32| -> Result<Vec<(bool, u8)>, Error> {
        (0..count).map(|_| Ok((r.read_bit()?, r.read(4)? as u8))).collect()
    };
    let front = read_list(front_count)?;
    let side = read_list(side_count)?;
    let back = read_list(back_count)?;
    let lfe = (0..lfe_count).map(|_| Ok(r.read(4)? as u8)).collect::<Result<Vec<_>, Error>>()?;
    r.skip(4 * data_count as usize)?;
    // cc_element_is_ind_sw and valid_cc_element_tag_select.
    r.skip(5 * coupling_count as usize)?;
    r.byte_align()?;
    let comment_bytes = r.read(8)? as usize;
    r.skip(8 * comment_bytes)?;
    Ok(ProgramConfig {
        sampling_index,
        front,
        side,
        back,
        lfe,
        coupling: coupling_count as usize,
    })
}

/// The output layout of a program config element. A layout of the usual
/// shape (front elements a centre channel and then pairs from the centre
/// outwards, a side pair, a back pair and back centre, one LFE) comes out in
/// the order of the fixed layouts; any other comes out in the order the
/// element lists its channels: front, side, back, LFE, each pair left first.
fn program_layout(pce: &ProgramConfig) -> Result<Vec<Slot>, Error> {
    if pce.coupling != 0 {
        return Err(Error::Decode("AAC coupling channel elements are not decoded".into()));
    }
    let kind = |is_pair: bool| if is_pair { ElementKind::Pair } else { ElementKind::Single };
    let listed: Vec<(ElementKind, u8)> = pce
        .front
        .iter()
        .chain(&pce.side)
        .chain(&pce.back)
        .map(|&(is_pair, tag)| (kind(is_pair), tag))
        .chain(pce.lfe.iter().map(|&tag| (ElementKind::Lfe, tag)))
        .collect();
    if listed.is_empty() {
        return Err(Error::Decode("AAC program config element has no channels".into()));
    }
    // Two elements of one kind with one tag could not be told apart.
    for (i, a) in listed.iter().enumerate() {
        if listed[..i].contains(a) {
            return Err(Error::Decode(
                "AAC program config element lists one element twice".into(),
            ));
        }
    }
    if let Some(elements) = placed_program_layout(pce) {
        return Ok(slots_from_positions(&elements));
    }
    let mut next = 0;
    Ok(listed
        .into_iter()
        .map(|(kind, tag)| {
            let first = next;
            next += kind.channels();
            Slot {
                kind,
                tag: Some(tag),
                outputs: [first, next - 1],
            }
        })
        .collect())
}

/// The positions of a program config element's channels, when its layout
/// has the usual shape.
fn placed_program_layout(pce: &ProgramConfig) -> Option<Vec<Placed>> {
    use ElementKind::*;
    use Position::*;
    let mut elements: Vec<Placed> = Vec::new();

    let mut front = pce.front.as_slice();
    if let Some(&(false, tag)) = front.first() {
        elements.push((Single, Some(tag), [FrontCentre, FrontCentre]));
        front = &front[1..];
    }
    // Pairs from the centre outwards: the outermost pair is front left and
    // right, one more pair inside it is left and right of centre.
    let pair_positions: &[[Position; 2]] = match front.len() {
        0 => &[],
        1 => &[[FrontLeft, FrontRight]],
        2 => &[[FrontLeftOfCentre, FrontRightOfCentre], [FrontLeft, FrontRight]],
        _ => return None,
    };
    for (&(is_pair, tag), &positions) in front.iter().zip(pair_positions) {
        if !is_pair {
            return None;
        }
        elements.push((Pair, Some(tag), positions));
    }

    match pce.side.as_slice() {
        [] => (),
        [(true, tag)] => elements.push((Pair, Some(*tag), [SideLeft, SideRight])),
        _ => return None,
    }

    let mut back_pair_used = false;
    let mut back_single_used = false;
    for &(is_pair, tag) in &pce.back {
        if is_pair && !back_pair_used {
            back_pair_used = true;
            elements.push((Pair, Some(tag), [BackLeft, BackRight]));
        } else if !is_pair && !back_single_used {
            back_single_used = true;
            elements.push((Single, Some(tag), [BackCentre, BackCentre]));
        } else {
            return None;
        }
    }

    match pce.lfe.as_slice() {
        [] => (),
        [tag] => elements.push((Lfe, Some(*tag), [LowFrequency, LowFrequency])),
        _ => return None,
    }
    Some(elements)
}

impl DecoderConfig {
    /// Read an `AudioSpecificConfig` and refuse what this decoder does not
    /// play: anything but AAC-LC with 1024-sample frames, with or without the tools
    /// of HE-AAC, and a channel layout it can place.
    pub(crate) fn parse(data: &[u8]) -> Result<DecoderConfig, Error> {
        let mut r = BitReader::new(data);
        let mut object_type = read_object_type(&mut r)?;
        let (sampling_index, sample_rate) = read_sampling(&mut r)?;
        let configuration = r.read(4)?;
        let mut replication = Replication::AsFound { is_half: false };
        let mut may_split = true;
        // HE-AAC, version 1 or 2: what the core is comes after the output rate.
        let is_explicit = matches!(object_type, 5 | 29);
        if is_explicit {
            let (_, extended) = read_sampling(&mut r)?;
            replication = Replication::Always { is_half: extended == sample_rate };
            object_type = read_object_type(&mut r)?;
        }
        if object_type != 2 {
            return Err(refuse(match object_type {
                1 => "AAC Main",
                3 => "AAC SSR",
                4 => "AAC LTP",
                17 => "ER AAC-LC",
                19 => "ER AAC LTP",
                23 => "AAC-LD",
                39 => "AAC-ELD",
                42 => "USAC",
                other => return Err(refuse(&format!("audio object type {other}"))),
            }));
        }
        if configuration > 7 {
            return Err(refuse(&format!("AAC channel configuration {configuration}")));
        }

        // GASpecificConfig.
        if r.read_bit()? {
            return Err(Error::Decode("960-sample AAC frames are not decoded".into()));
        }
        if r.read_bit()? {
            // dependsOnCoreCoder: coreCoderDelay.
            r.skip(14)?;
        }
        let extension = r.read_bit()?;
        let slots = if configuration == 0 {
            let pce = read_program_config(&mut r)?;
            program_layout(&pce)?
        } else {
            fixed_layout(configuration)
        };
        if extension {
            // extensionFlag3 is the only field for this object type.
            r.skip(1)?;
        }

        // The signalling that decoders without these tools don't see:
        // syncExtensionType 0x2b7, then the extension's object type, whether it is
        // present, and the output rate. Behind that comes another one, 0x548, for
        // parametric stereo.
        if !is_explicit && r.bits_left() >= 16 && r.read(11)? == 0x2b7 {
            let extension_type = read_object_type(&mut r)?;
            if extension_type == 5 && !r.read_bit()? {
                replication = Replication::Never;
            } else if extension_type == 5 {
                let (_, extended) = read_sampling(&mut r)?;
                // Where both rates are the same, ffmpeg looks at the first frame.
                replication = match extended == sample_rate {
                    true => Replication::AsFound { is_half: true },
                    false => Replication::Always { is_half: false },
                };
                if r.bits_left() >= 12 && r.read(11)? == 0x548 {
                    may_split = r.read_bit()?;
                }
            }
        }

        let channels = slots.iter().map(|s| s.kind.channels()).sum();
        Ok(DecoderConfig {
            sampling_index,
            sample_rate,
            channels,
            frame: 1024,
            replication,
            may_split: may_split && channels == 1,
            slots,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn pack(fields: &[(u32, u32)]) -> Vec<u8> {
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

    fn outputs(config: &DecoderConfig) -> Vec<(ElementKind, Vec<usize>)> {
        config
            .slots
            .iter()
            .map(|s| (s.kind, s.outputs[..s.kind.channels()].to_vec()))
            .collect()
    }

    #[test]
    fn places_the_51_and_71_channels() {
        use ElementKind::*;
        // LC, 48 kHz, configuration 6.
        let config = DecoderConfig::parse(&pack(&[(2, 5), (3, 4), (6, 4), (0, 3)])).unwrap();
        assert_eq!(config.channels, 6);
        // FL FR FC LFE BL BR: the centre goes third and the LFE fourth.
        assert_eq!(
            outputs(&config),
            [
                (Single, vec![2]),
                (Pair, vec![0, 1]),
                (Pair, vec![4, 5]),
                (Lfe, vec![3])
            ]
        );
        let config = DecoderConfig::parse(&pack(&[(2, 5), (3, 4), (7, 4), (0, 3)])).unwrap();
        assert_eq!(config.channels, 8);
        // FL FR FC LFE BL BR SL SR.
        assert_eq!(
            outputs(&config),
            [
                (Single, vec![2]),
                (Pair, vec![0, 1]),
                (Pair, vec![6, 7]),
                (Pair, vec![4, 5]),
                (Lfe, vec![3])
            ]
        );
    }

    #[test]
    fn reads_a_program_config_layout() {
        use ElementKind::*;
        // LC, 44.1 kHz, configuration 0, then a PCE: tag 0, profile 1, rate
        // 4, 2 front (SCE 0, CPE 0), 0 side, 1 back (CPE 1), 1 LFE (0), no
        // data or coupling elements, no mixdowns, then align and an empty
        // comment.
        let mut fields = vec![
            (2, 5),
            (4, 4),
            (0, 4),
            (0, 3),
            (0, 4),
            (1, 2),
            (4, 4),
            (2, 4),
            (0, 4),
            (1, 4),
            (1, 2),
            (0, 3),
            (0, 4),
            (0, 3),
            (0, 5),
            (0x10, 5),
            (0x11, 5),
            (0, 4),
        ];
        let bits: u32 = fields.iter().map(|f| f.1).sum();
        fields.push((0, (8 - bits % 8) % 8));
        fields.push((0, 8));
        let config = DecoderConfig::parse(&pack(&fields)).unwrap();
        assert_eq!(config.channels, 6);
        assert_eq!(
            outputs(&config),
            [
                (Single, vec![2]),
                (Pair, vec![0, 1]),
                (Pair, vec![4, 5]),
                (Lfe, vec![3])
            ]
        );
        assert_eq!(config.slots[2].tag, Some(1));
    }

    #[test]
    fn keeps_the_listed_order_of_an_unusual_program_config() {
        use ElementKind::*;
        // Front: a pair then a single channel (as FFmpeg's encoder writes for
        // 3.1), then an LFE. No usual position fits, so the channels come
        // out as listed: pair, single, LFE.
        let pce = ProgramConfig {
            sampling_index: 3,
            front: vec![(true, 0), (false, 0)],
            side: vec![],
            back: vec![],
            lfe: vec![0],
            coupling: 0,
        };
        let slots = program_layout(&pce).unwrap();
        let outputs: Vec<(ElementKind, Vec<usize>)> = slots
            .iter()
            .map(|s| (s.kind, s.outputs[..s.kind.channels()].to_vec()))
            .collect();
        assert_eq!(outputs, [(Pair, vec![0, 1]), (Single, vec![2]), (Lfe, vec![3])]);
        // Coupling channels are refused.
        let coupled = ProgramConfig { coupling: 1, ..pce };
        assert!(program_layout(&coupled).is_err());
    }

    #[test]
    fn maps_explicit_rates_to_table_indices() {
        assert_eq!(index_for_rate(96000), 0);
        assert_eq!(index_for_rate(48000), 3);
        assert_eq!(index_for_rate(44100), 4);
        assert_eq!(index_for_rate(46008), 4);
        assert_eq!(index_for_rate(8000), 11);
        assert_eq!(index_for_rate(7350), 11);
    }
}
