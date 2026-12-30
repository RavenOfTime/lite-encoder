//! The subtitles of a Matroska file. Opening the file only puts aside where their blocks
//! are. The blocks are read when somebody asks for the subtitles.

use std::ops::Range;
use std::time::Duration;

use bytes::Bytes;

use super::super::source::Headers;
use super::super::{SkippedKind, SkippedTrack, Source};
use super::clusters::RawPacket;
use super::packing::Packing;
use super::{file_child, read_child};
use crate::media::TrackInfo;
use crate::mux::ebml::id;
use crate::subtitle::{plain_text, vtt, Cue, Format, SubtitleTrack};
use crate::Error;

const BLOCK_MORE: u32 = 0xA6;

/// More than all cues of a film have. Packed ones can claim to be much larger than the file.
const MOST_BYTES: usize = 1 << 28;

/// What a `TrackEntry` says.
pub(super) struct Entry {
    pub(super) number: u32,
    pub(super) codec_id: String,
    pub(super) format: Format,
    pub(super) header: Vec<u8>,
    pub(super) info: TrackInfo,
    pub(super) packing: Option<Packing>,
}

/// The format behind a CodecID, for one of subtitles.
pub(super) fn format(codec_id: &str) -> Option<Format> {
    Some(match codec_id {
        "S_TEXT/UTF8" | "S_TEXT/ASCII" => Format::Srt,
        // Those without `TEXT` are from the first years.
        "S_TEXT/ASS" | "S_TEXT/SSA" | "S_ASS" | "S_SSA" => Format::Ass,
        "S_TEXT/WEBVTT" | "D_WEBVTT/SUBTITLES" | "D_WEBVTT/CAPTIONS" => Format::WebVtt,
        other if other.starts_with("S_") => Format::Other(other.to_string()),
        _ => return None,
    })
}

struct Block {
    track: u32,
    /// In nanoseconds, as in the file.
    time: i64,
    duration: Option<u64>,
    bytes: Range<u64>,
    /// Where the `BlockAdditions` are, if there are any.
    additions: Option<u64>,
}

#[derive(Default)]
pub(super) struct Subtitles {
    /// Without cues.
    tracks: Vec<SubtitleTrack>,
    /// The CodecID of each track, and how its blocks are packed.
    ways: Vec<(String, Option<Packing>)>,
    /// Those of one track are next to each other.
    blocks: Vec<Block>,
}

impl Subtitles {
    pub(super) fn add(&mut self, entry: Entry) {
        let header = Bytes::from(entry.header);
        self.tracks.push(SubtitleTrack {
            id: entry.number,
            header: if entry.format.is_text() { plain_text(header) } else { header },
            format: entry.format,
            info: entry.info,
            cues: Vec::new(),
        });
        self.ways.push((entry.codec_id, entry.packing));
    }

    pub(super) fn tracks(&self) -> &[SubtitleTrack] {
        &self.tracks
    }

    /// Whether there is not a single cue.
    pub(super) fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    pub(super) fn take_blocks<'a>(&mut self, blocks: impl Iterator<Item = &'a RawPacket>) {
        let is_known = |raw: &&RawPacket| self.tracks.iter().any(|track| track.id == raw.track);
        let place = |raw: &RawPacket| Block {
            track: raw.track,
            time: raw.time,
            duration: raw.duration,
            bytes: raw.bytes.clone(),
            additions: (raw.additions > 0).then(|| raw.bytes.start + u64::from(raw.additions)),
        };
        self.blocks = blocks.filter(is_known).map(place).collect();
        self.blocks.sort_by_key(|block| block.track);
    }

    pub(super) fn into_skipped(self) -> impl Iterator<Item = SkippedTrack> {
        let kind = SkippedKind::Other;
        let tracks = self.tracks.into_iter().zip(self.ways);
        tracks.map(move |(track, (format, _))| SkippedTrack { id: track.id, kind, format })
    }

    /// One track with its cues, which are `shift` nanoseconds later than in the file.
    pub(super) fn read(
        &self,
        id: u32,
        source: &Source,
        shift: i64,
    ) -> Result<SubtitleTrack, Error> {
        let (track, (codec_id, packing)) = (self.tracks.iter().zip(&self.ways))
            .find(|(track, _)| track.id == id)
            .ok_or_else(|| Error::Demux(format!("there are no subtitles with the number {id}")))?;
        let first = self.blocks.partition_point(|block| block.track < id);
        let mut cues = Vec::new();
        let mut unpacked = 0;
        for block in self.blocks[first..].iter().take_while(|block| block.track == id) {
            let mut data = source.read(block.bytes.clone())?;
            if let Some(packing) = packing {
                data = packing.unpack(&data)?;
                unpacked += data.len();
                if unpacked > MOST_BYTES {
                    return Err(Error::Demux(format!("the subtitles with the number {id} are too large")));
                }
            }
            if track.format.is_text() {
                data = plain_text(data);
            }
            let time = |time: i64| Duration::from_nanos(u64::try_from(time).unwrap_or(0));
            if codec_id == "S_TEXT/WEBVTT" {
                data = join(&data, &additions(source, block)?);
            } else if track.format == Format::WebVtt {
                // Here the times in the text are those of the file it came from.
                data = vtt::counted_from(&data, time(block.time));
            }
            cues.push(Cue {
                start: time(block.time.saturating_add(shift)),
                duration: block.duration.map(Duration::from_nanos),
                data,
            });
        }
        cues.sort_by_key(|cue| cue.start);
        Ok(SubtitleTrack { cues, ..track.clone() })
    }
}

/// The settings and the name of a WebVTT cue, each on a line.
fn additions(source: &Source, block: &Block) -> Result<Bytes, Error> {
    let Some(at) = block.additions else { return Ok(Bytes::new()) };
    let (_, body) = file_child(&mut Headers::new(source), at, u64::MAX, "BlockGroup")?;
    let body = source.read(body)?;
    let child = |body: &[u8], wanted: u32| {
        let mut position = 0;
        while position < body.len() {
            let (eid, child, next) = read_child(body, position, body.len(), "").ok()?;
            if eid == wanted {
                return Some(child.to_vec());
            }
            position = next;
        }
        None
    };
    let additional = child(&body, BLOCK_MORE).and_then(|more| child(&more, id::BLOCK_ADDITIONAL));
    Ok(plain_text(additional.unwrap_or_default().into()))
}

/// Puts them in front of the text, as WebM has it.
fn join(words: &[u8], additions: &[u8]) -> Bytes {
    let mut lines = additions.split(|&byte| byte == b'\n');
    let settings = lines.next().unwrap_or_default();
    let name = lines.next().unwrap_or_default();
    [name, settings, words].join(&b'\n').into()
}
