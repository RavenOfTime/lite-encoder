//! More channels than the core has: one behind the listener (XCh, clause 6.4),
//! or any others (XXCh, clause 6.5). They are coded like those of the core, in
//! which they are mixed down for those who don't know about them.

use super::bits::{crc16, BitReader};
use super::channels::{Bands, Coding, Damage, Group, Manner, Span};
use super::core::Core;
use super::downmix::{DOWNMIX, DOWNMIX_INVERSE};
use super::header::CoreHeader;
use super::speakers::Mask;

const XCH_SYNC_WORD: u32 = 0x5a5a_5a5a;
const XXCH_SYNC_WORD: u32 = 0x4700_4a03;

/// A channel that comes on top of the core's.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Added {
    /// The bit of its speaker.
    pub(super) speaker: u32,
    /// How much of it is in which other speaker's channel, in units of 2^-15.
    pub(super) mixed: Vec<(u32, i32)>,
}

/// The channels that come on top of the core's in this frame.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct More {
    /// By set, and then by channel. Each set is one [`Group`].
    pub(super) sets: Vec<Vec<Added>>,
    /// The speakers of the core's channels, if they are not the usual ones, as
    /// a mask.
    pub(super) core_speakers: Option<u32>,
    /// For each set: what the channels before must be multiplied with, since
    /// they were made softer when it was mixed into them, in units of 2^-16.
    pub(super) scales: Vec<i32>,
}

/// Finds an extension in a core frame. It starts at a multiple of four bytes,
/// after the core. Since its first word can be there by chance, `is_right`
/// looks at all from there to the end of the frame.
pub(super) fn find(frame: &[u8], end: usize, is_right: impl Fn(&[u8]) -> bool) -> Option<&[u8]> {
    let places = (end.next_multiple_of(4)..frame.len()).step_by(4);
    places.map(|start| &frame[start..]).find(|data| is_right(data))
}

/// Whether the extension for one channel starts here.
pub(super) fn starts_xch(data: &[u8]) -> bool {
    let mut r = BitReader::new(data);
    let has_word = r.read(32) == XCH_SYNC_WORD;
    let length = r.read(10) as usize;
    // The standard wants the first length, and knows of streams with the
    // second. Then comes the arrangement for one channel, and their number.
    let is_right = length >= 95 && (length + 1 == data.len() || length == data.len());
    has_word && is_right && r.read(7) == 1 << 3
}

/// Whether the one for any channels does.
pub(super) fn starts_xxch(data: &[u8]) -> bool {
    let mut r = BitReader::new(data);
    let has_word = r.read(32) == XXCH_SYNC_WORD;
    let size = r.read(6) as usize + 1;
    has_word && data.get(4..size).is_some_and(|header| crc16(header) == 0)
}

/// Reads the subframes of a group.
fn read_group(
    r: &mut BitReader,
    group: &mut Group,
    header: &CoreHeader,
    spans: &[Span],
    before: &[&Bands],
) -> Result<(), Damage> {
    let manner = Manner::of(header);
    for &span in spans {
        group.read_side(r, span)?;
        if manner.has_checksums {
            r.skip(16);
        }
        group.read_shapes(r, span);
        group.read_samples(r, span, manner)?;
    }
    group.finish(spans, header.samples as usize / 32, before);
    Ok(())
}

/// Reads the channel behind the listener. It can take bands from the core.
pub(super) fn read_xch(
    data: &[u8],
    header: &CoreHeader,
    core: &Core,
    groups: &mut Vec<Group>,
) -> Result<More, Damage> {
    let mut r = BitReader::new(data);
    r.skip(49);
    let before: Vec<&Coding> = core.group.codings.iter().collect();
    let codings = Coding::read(&mut r, 1, &before, 0)?;
    groups.resize_with(groups.len().max(1), Group::new);
    groups[0].start(codings, header.keeps_history);
    if header.has_checksums {
        r.skip(16);
    }
    let before: Vec<&Bands> = core.group.active().iter().collect();
    read_group(&mut r, &mut groups[0], header, &core.spans, &before)?;
    // If it is in the two beside it, it is 3 dB softer there.
    let mut mixed = vec![(Mask::LEFT_SURROUND, HALF_POWER), (Mask::RIGHT_SURROUND, HALF_POWER)];
    mixed.retain(|_| header.is_surround_matrixed);
    let added = Added { speaker: Mask::CENTRE_SURROUND, mixed };
    Ok(More { sets: vec![vec![added]], core_speakers: None, scales: vec![1 << 16] })
}

const HALF_POWER: i32 = 23_170;

/// How much of a channel is mixed into another: a sign and a code of six bits,
/// which stands for every fourth entry of the table.
fn factor(r: &mut BitReader) -> Result<i32, Damage> {
    let is_positive = r.flag();
    let code = r.read(6) as usize;
    if code == 0 {
        return Ok(0);
    }
    let factor = DOWNMIX.get(4 * code - 4).ok_or("a factor for mixing is outside of its table")?;
    Ok(if is_positive { *factor } else { -factor })
}

/// One over what everything was multiplied with after that, which has a code of
/// the same kind.
fn inverse_scale(r: &mut BitReader) -> Result<i32, Damage> {
    let place = (4 * r.read(6) as usize).checked_sub(44);
    let scale = place.and_then(|place| DOWNMIX_INVERSE.get(place));
    scale.copied().ok_or("a scale for mixing is outside of its table")
}

/// Reads any channels.
pub(super) fn read_xxch(
    data: &[u8],
    header: &CoreHeader,
    core: &Core,
    groups: &mut Vec<Group>,
) -> Result<More, Damage> {
    let mut r = BitReader::new(data);
    if r.read(32) != XXCH_SYNC_WORD {
        return Err("the extension for more channels does not start as it should");
    }
    let header_size = r.read(6) as usize + 1;
    if data.get(4..header_size).is_none_or(|header| crc16(header) != 0) {
        return Err("the header of the extension for more channels is damaged");
    }
    let has_checksum = r.flag();
    let mask_bits = r.read(5) + 1;
    let count = r.read(2) as usize + 1;
    let sizes: Vec<usize> = (0..count).map(|_| r.read(14) as usize + 1).collect();
    let mut more = More { core_speakers: Some(r.read(mask_bits)), ..More::default() };
    if mask_bits <= 6 {
        return Err("the extension for more channels has no speakers for them");
    }
    groups.resize_with(groups.len().max(count), Group::new);
    let mut start = header_size;
    for (index, size) in sizes.into_iter().enumerate() {
        let (sets_before, group) = groups.split_at_mut(index);
        let group = &mut group[0];
        let groups_before = || std::iter::once(&core.group).chain(&*sets_before);
        let data = data.get(start..start + size).ok_or("a set of channels ends early")?;
        start += size;
        let mut r = BitReader::new(data);
        let header_size = r.read(7) as usize + 1;
        if has_checksum && data.get(..header_size).is_none_or(|header| crc16(header) != 0) {
            return Err("the header of a set of channels is damaged");
        }
        let channels = r.read(3) as usize + 1;
        let mask = r.read(mask_bits - 6) << 6;
        let speakers: Vec<u32> = (0..32).filter(|bit| mask >> bit & 1 == 1).collect();
        if speakers.len() != channels {
            return Err("a set of channels does not have as many speakers");
        }
        let mut added: Vec<Added> =
            speakers.into_iter().map(|speaker| Added { speaker, mixed: Vec::new() }).collect();
        let mut scale = 1 << 16;
        if r.flag() {
            let is_mixed = r.flag();
            let whole = inverse_scale(&mut r);
            let masks: Vec<u32> = (0..channels).map(|_| r.read(mask_bits)).collect();
            for (mask, added) in masks.into_iter().zip(&mut added) {
                for speaker in (0..32).filter(|bit| mask >> bit & 1 == 1) {
                    added.mixed.push((speaker, factor(&mut r)?));
                }
            }
            if is_mixed {
                scale = whole?;
            } else {
                added.iter_mut().for_each(|added| added.mixed.clear());
            }
        }
        let before: Vec<&Coding> = groups_before().flat_map(|group| &group.codings).collect();
        let codings = Coding::read(&mut r, channels, &before, before.len() - 1)?;
        group.start(codings, header.keeps_history);
        r.seek(8 * header_size);
        let before: Vec<&Bands> = groups_before().flat_map(Group::active).collect();
        read_group(&mut r, group, header, &core.spans, &before)?;
        more.sets.push(added);
        more.scales.push(scale);
    }
    Ok(more)
}
