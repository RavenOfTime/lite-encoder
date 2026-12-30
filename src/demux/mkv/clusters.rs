//! Where every block of a Matroska file is, and when.
//!
//! A block can hold several frames of sound ("lacing"), which are packets of
//! their own here. Files that were cut short, or damaged in the middle, are
//! read as far as they make sense: what a cluster has lost ends that cluster,
//! and reading goes on at the next one.

use std::collections::HashMap;
use std::ops::Range;

use super::super::source::Headers;
use super::super::Source;
use super::{child_body, file_child, file_element, last_bytes, read_int, read_uint, read_vint_size};
use crate::mux::ebml::id;
use crate::mux::matroska::DISCARD_PADDING;
use crate::Error;

/// What can stand next to a cluster. In one of unknown size, which is what
/// browsers record, the first of these is where it ends.
pub(super) const TOP_LEVEL: [u32; 8] = [
    id::CLUSTER,
    id::CUES,
    id::INFO,
    id::TRACKS,
    0x114D_9B74, // SeekHead
    0x1941_A469, // Attachments
    0x1043_A770, // Chapters
    0x1254_C367, // Tags
];

/// One frame, without the time that its track adds to it.
#[derive(Debug, Clone)]
pub(super) struct RawPacket {
    pub(super) track: u32,
    /// Of the block, in nanoseconds.
    pub(super) time: i64,
    pub(super) keyframe: bool,
    /// Nanoseconds of padding at the end of what the block decodes to.
    pub(super) discard: i64,
    pub(super) bytes: Range<u64>,
    /// Which frame of its block this is, and how many there are.
    pub(super) lace: (u16, u16),
    /// How far behind the start of the frame the `BlockAdditions` are, which only
    /// subtitles need. 0 if there are none.
    pub(super) additions: u32,
    /// How long the block lasts in nanoseconds, if it says so.
    pub(super) duration: Option<u64>,
}

/// What was wrong with a file that could be read all the same.
#[derive(Debug, Default)]
pub(super) struct Damage {
    /// The first error, for a file of which nothing is left.
    pub(super) error: Option<Error>,
    /// Bytes from an error to where reading went on.
    lost: u64,
    ends_early: bool,
}

impl Damage {
    /// Reading went on `bytes` after an error.
    pub(super) fn lost(&mut self, bytes: u64, error: Error) {
        self.lost += bytes;
        self.error.get_or_insert(error);
    }

    pub(super) fn ends_early(&mut self) {
        self.ends_early = true;
        self.error.get_or_insert_with(|| {
            Error::Demux("the file ends before its last element, which overruns it".into())
        });
    }

    pub(super) fn describe(&self) -> Option<String> {
        self.error.as_ref()?;
        Some(match (self.ends_early, self.lost) {
            (true, 0) => "the file has been cut short; what is there is read".into(),
            (true, lost) => {
                format!("the file has been cut short, and {lost} bytes of it are damaged")
            }
            (false, lost) => format!("{lost} bytes of the file are damaged and left out"),
        })
    }
}

/// The cluster whose body is `body`, or, without an end, whose body starts
/// there. Returns where to go on.
pub(super) fn read_cluster(
    file: &mut Headers,
    source: &Source,
    body: (u64, Option<u64>),
    segment_end: u64,
    scale: u64,
    packets: &mut Vec<RawPacket>,
    damage: &mut Damage,
) -> Result<u64, Error> {
    let (start, stated_end) = body;
    let end = stated_end.unwrap_or(segment_end).min(segment_end);
    let mut base = None;
    let mut position = start;
    while position < end {
        let child = file_element(file, position).and_then(|(eid, size, body)| {
            if stated_end.is_none() && TOP_LEVEL.contains(&eid) {
                return Ok(None);
            }
            let body = child_body(size, body, end, "Cluster")?;
            read_child(file, eid, &body, scale, &mut base, packets)?;
            Ok(Some(body.end))
        });
        match child {
            Ok(None) => return Ok(position),
            Ok(Some(next)) => position = next,
            Err(Error::Io(error)) => return Err(error.into()),
            Err(error) => {
                // The last thing in a file that was cut short.
                let next = next_element(source, position + 1, segment_end, false);
                if next.is_none() && stated_end.is_none_or(|stated| stated > segment_end) {
                    damage.ends_early();
                } else {
                    damage.lost(next.unwrap_or(end) - position, error);
                }
                return Ok(next.unwrap_or(segment_end));
            }
        }
    }
    if stated_end.is_some_and(|stated| stated > segment_end) {
        damage.ends_early();
    }
    Ok(end)
}

pub(super) fn read_child(
    file: &mut Headers,
    eid: u32,
    body: &Range<u64>,
    scale: u64,
    base: &mut Option<u64>,
    packets: &mut Vec<RawPacket>,
) -> Result<(), Error> {
    let base_ticks = |what: &str| {
        base.ok_or_else(|| Error::Demux(format!("{what} before Cluster Timestamp")))
    };
    match eid {
        id::TIMESTAMP => *base = Some(read_uint(last_bytes(file, body)?)),
        id::SIMPLE_BLOCK => {
            let clock = Clock { base: base_ticks("SimpleBlock")?, scale };
            let block = read_block(file, body.clone(), clock, "SimpleBlock")?;
            let keyframe = block.flags & 0x80 != 0;
            packets.extend(block.packets(keyframe, 0, None, None));
        }
        id::BLOCK_GROUP => {
            let clock = Clock { base: base_ticks("BlockGroup")?, scale };
            packets.extend(read_block_group(file, body, clock)?);
        }
        _ => {}
    }
    Ok(())
}

/// The next cluster from `from` on, known by its ID and what always comes
/// first in it. With `or_tracks` it can also be what comes before those.
pub(super) fn next_element(
    source: &Source,
    from: u64,
    end: u64,
    or_tracks: bool,
) -> Option<u64> {
    const PIECE: u64 = 1 << 20;
    // An ID, a size and the ID of the first child.
    const LONGEST: u64 = 4 + 8 + 1;
    let mut start = from;
    while start < end {
        let data = source.read_up_to(start, (PIECE + LONGEST).min(end - start)).ok()?;
        if data.is_empty() {
            return None;
        }
        let is_start = |&at: &usize| {
            let rest = &data[at..];
            let Some(&eid) = rest.first_chunk::<4>() else {
                return false;
            };
            let eid = u32::from_be_bytes(eid);
            let is_wanted = eid == id::CLUSTER || or_tracks && [id::INFO, id::TRACKS].contains(&eid);
            if !is_wanted {
                return false;
            }
            let Some((size, length)) = read_vint_size(rest, 4) else {
                return false;
            };
            if eid != id::CLUSTER {
                return size <= end - start - at as u64;
            }
            // Its time, or a checksum in front of that.
            rest.get(4 + length)
                .is_some_and(|&first| first == id::TIMESTAMP as u8 || first == 0xBF)
        };
        if let Some(at) = (0..data.len()).find(is_start) {
            return Some(start + at as u64);
        }
        start += PIECE;
    }
    None
}

/// What a time in a cluster counts.
#[derive(Clone, Copy)]
struct Clock {
    /// Ticks at which the cluster starts.
    base: u64,
    /// Nanoseconds in a tick.
    scale: u64,
}

struct Block {
    track: u32,
    time: i64,
    flags: u8,
    frames: Vec<Range<u64>>,
}

impl Block {
    fn packets(
        self,
        keyframe: bool,
        discard: i64,
        duration: Option<u64>,
        additions: Option<u64>,
    ) -> impl Iterator<Item = RawPacket> {
        let count = self.frames.len() as u16;
        self.frames.into_iter().zip(0..).map(move |(bytes, n)| RawPacket {
            track: self.track,
            time: self.time,
            keyframe,
            discard,
            additions: additions
                .and_then(|at| u32::try_from(at.checked_sub(bytes.start)?).ok())
                .unwrap_or(0),
            bytes,
            lace: (n, count),
            duration,
        })
    }
}

/// A `BlockGroup`: exactly one `Block`, whose keyframe flag comes from the
/// absence of a `ReferenceBlock` rather than from the block header.
fn read_block_group(
    file: &mut Headers,
    group: &Range<u64>,
    clock: Clock,
) -> Result<impl Iterator<Item = RawPacket>, Error> {
    let mut block: Option<Range<u64>> = None;
    let mut has_reference = false;
    let mut discard = 0;
    let mut duration = None;
    let mut additions = None;
    let mut pos = group.start;
    while pos < group.end {
        let start = pos;
        let (eid, body) = file_child(file, pos, group.end, "BlockGroup")?;
        pos = body.end;
        match eid {
            id::BLOCK => {
                if block.is_some() {
                    return Err(Error::Demux("BlockGroup has more than one Block".into()));
                }
                block = Some(body);
            }
            id::REFERENCE_BLOCK => has_reference = true,
            id::BLOCK_DURATION => {
                duration = read_uint(last_bytes(file, &body)?).checked_mul(clock.scale);
            }
            DISCARD_PADDING => discard = read_int(last_bytes(file, &body)?),
            id::BLOCK_ADDITIONS => additions = Some(start),
            _ => {}
        }
    }
    let block = block.ok_or_else(|| Error::Demux("BlockGroup has no Block".into()))?;
    let block = read_block(file, block, clock, "Block")?;
    Ok(block.packets(!has_reference, discard, duration, additions))
}

/// What a `Block` and a `SimpleBlock` have in common.
fn read_block(
    file: &mut Headers,
    block: Range<u64>,
    clock: Clock,
    what: &str,
) -> Result<Block, Error> {
    let length = block.end - block.start;
    // The longest number, two bytes of time and one of flags.
    let head = file.at(block.start, length.min(8 + 3) as usize)?;
    let (track, n) = read_vint_size(head, 0)
        .ok_or_else(|| Error::Demux(format!("{what}: truncated track number")))?;
    let rest = &head[n..];
    if rest.len() < 3 {
        return Err(Error::Demux(format!("{what} shorter than its header")));
    }
    let relative = i16::from_be_bytes([rest[0], rest[1]]);
    let flags = rest[2];
    let time = i64::try_from(clock.base)
        .ok()
        .and_then(|base| base.checked_add(i64::from(relative)))
        .and_then(|ticks| ticks.checked_mul(i64::try_from(clock.scale).ok()?))
        .ok_or_else(|| Error::Demux(format!("{what}: timestamp overflow")))?;
    let start = block.start + n as u64 + 3;
    let mut frames = Vec::new();
    if flags & 0x06 == 0 {
        frames.push(start..block.end);
    } else {
        // Sizes hardly ever need more than this.
        let most = (block.end - start).min(1024);
        let sizes = lace_sizes(file.at(start, most as usize)?, flags, block.end - start);
        let sizes = match sizes {
            None if most < block.end - start => {
                let most = (block.end - start).min(1 << 20);
                lace_sizes(file.at(start, most as usize)?, flags, block.end - start)
            }
            sizes => sizes,
        };
        let (skip, sizes) =
            sizes.ok_or_else(|| Error::Demux(format!("{what}: damaged lacing")))?;
        let mut at = start + skip;
        for size in sizes {
            frames.push(at..at + size);
            at += size;
        }
    }
    Ok(Block { track: track as u32, time, flags, frames })
}

/// How many bytes of `head` say how large the frames of a laced block are,
/// and the sizes. `length` is that of the block from there on.
fn lace_sizes(head: &[u8], flags: u8, length: u64) -> Option<(u64, Vec<u64>)> {
    let count = usize::from(*head.first()?) + 1;
    let mut at = 1;
    let mut sizes = Vec::with_capacity(count);
    match flags & 0x06 {
        // All the same.
        0x04 => {
            let all = length.checked_sub(1)?;
            if all % count as u64 != 0 {
                return None;
            }
            return Some((1, vec![all / count as u64; count]));
        }
        // Xiph: bytes are added up until one is not 255.
        0x02 => {
            for _ in 1..count {
                let mut size = 0;
                loop {
                    let byte = *head.get(at)?;
                    at += 1;
                    size += u64::from(byte);
                    if byte != 255 {
                        break;
                    }
                }
                sizes.push(size);
            }
        }
        // EBML: a size, and then by how much the next one differs.
        _ => {
            let mut size = 0;
            for n in 1..count {
                let (value, length) = read_vint_size(head, at)?;
                at += length;
                size = if n == 1 {
                    i64::try_from(value).ok()?
                } else {
                    let middle = (1i64 << (7 * length - 1)) - 1;
                    i64::checked_add(size, value as i64 - middle)?
                };
                sizes.push(u64::try_from(size).ok()?);
            }
        }
    }
    let known = sizes.iter().try_fold(at as u64, |sum, &size| sum.checked_add(size))?;
    sizes.push(length.checked_sub(known)?);
    Some((at as u64, sizes))
}

/// Give every frame of a laced block its own time. Tracks mostly say how long
/// a frame of theirs lasts (`frames`); the time to the next block says it for
/// the others.
pub(super) fn spread_laces(
    packets: &mut [RawPacket],
    frames: &HashMap<u32, u64>,
) -> Result<(), Error> {
    if packets.iter().all(|packet| packet.lace.1 < 2) {
        return Ok(());
    }
    /// Of one track: where it starts and ends, and how many frames there are
    /// in between.
    #[derive(Default)]
    struct Span {
        first: Option<i64>,
        last: i64,
        between: i64,
        latest: i64,
    }
    let mut spans: HashMap<u32, Span> = HashMap::new();
    for packet in packets.iter().filter(|packet| packet.lace.0 == 0) {
        let span = spans.entry(packet.track).or_default();
        span.first.get_or_insert(packet.time);
        span.between += span.latest;
        span.latest = i64::from(packet.lace.1);
        span.last = packet.time;
    }
    let average = |track: u32| {
        let span = spans.get(&track).filter(|span| span.between > 0);
        span.map_or(0, |span| {
            span.last.saturating_sub(span.first.unwrap_or(0)).max(0) / span.between
        })
    };
    // From the back, so that the time of the next block is known.
    let mut next: HashMap<u32, i64> = HashMap::new();
    for packet in packets.iter_mut().rev() {
        let (n, count) = packet.lace;
        let length = match (frames.get(&packet.track), packet.duration) {
            (Some(&length), _) => i64::try_from(length).ok(),
            (None, Some(all)) => i64::try_from(all / u64::from(count)).ok(),
            (None, None) => match next.get(&packet.track) {
                Some(&next) if next > packet.time => Some((next - packet.time) / i64::from(count)),
                _ => Some(average(packet.track)),
            },
        };
        if n == 0 {
            next.insert(packet.track, packet.time);
        }
        packet.time = length
            .and_then(|length| length.checked_mul(i64::from(n)))
            .and_then(|later| packet.time.checked_add(later))
            .ok_or_else(|| Error::Demux("timestamp overflow".into()))?;
    }
    Ok(())
}
