//! The subtitles of an MP4 file: tracks with timed text (3GPP TS 26.245). Which sample is
//! seen when is known once the file is open. The samples are read when somebody asks.

use std::ops::Range;
use std::time::Duration;

use bytes::Bytes;

use super::{read_box, u32_at, TrackReader};
use crate::demux::Source;
use crate::media::tags::TrackInfo;
use crate::subtitle::{mov_text, Cue, Format, SubtitleTrack};
use crate::Error;

/// In the header, for a track in which everything is forced. Apple's players write it.
const ALL_FORCED: u32 = 0x8000_0000;

pub(super) struct Texts {
    /// Without cues.
    pub(super) track: SubtitleTrack,
    samples: Vec<Shown>,
}

struct Shown {
    /// In nanoseconds, before the file's zero point is chosen.
    start: i128,
    end: i128,
    bytes: Range<u64>,
}

/// The track with this sample description, for text that can be read.
pub(super) fn track(
    data: &[u8],
    id: u32,
    (stsd, stsd_end): (usize, usize),
    mut info: TrackInfo,
) -> Option<SubtitleTrack> {
    let (name, body, end) = read_box(data, stsd.checked_add(8)?, stsd_end).ok()?;
    let header = match &name {
        b"tx3g" => data.get(body.checked_add(8)?..end)?,
        // QuickTime's own kind of text. Its samples are the same, but not its header.
        b"text" => &[],
        _ => return None,
    };
    info.is_forced |= u32_at(header, 0).is_ok_and(|flags| flags & ALL_FORCED != 0);
    let header = Bytes::copy_from_slice(header);
    Some(SubtitleTrack { id, format: Format::MovText, header, info, cues: Vec::new() })
}

impl Texts {
    /// `length` is that of the file.
    pub(super) fn new(
        track: SubtitleTrack,
        reader: TrackReader,
        length: u64,
    ) -> Result<Self, Error> {
        let end = reader.ticks_to_timeline(i64::try_from(reader.next_decode).unwrap_or(i64::MAX))?;
        let mut packets = Vec::new();
        reader.add_packets(length, &mut packets)?;
        let ends = packets.iter().skip(1).map(|packet| packet.pts_ns).chain([end]);
        let ends: Vec<i128> = ends.collect();
        let shown = packets.into_iter().zip(ends).map(|(packet, end)| {
            let start = packet.pts_ns;
            Shown { start, end: end.max(start), bytes: packet.packet.bytes }
        });
        // What has no text only fills the time between two others.
        let samples = shown.filter(|shown| shown.bytes.end - shown.bytes.start > 2).collect();
        Ok(Texts { track, samples })
    }

    /// With the cues, `shift` nanoseconds later than in the file.
    pub(super) fn read(&self, source: &Source, shift: Duration) -> Result<SubtitleTrack, Error> {
        let mut cues = Vec::with_capacity(self.samples.len());
        for shown in &self.samples {
            let data = source.read(shown.bytes.clone())?;
            if mov_text::is_empty(&data) {
                continue;
            }
            let time = |time: i128| {
                let time = time.saturating_add(shift.as_nanos() as i128);
                Duration::from_nanos(time.clamp(0, i128::from(u64::MAX)) as u64)
            };
            let (start, end) = (time(shown.start), time(shown.end));
            if end.is_zero() && shown.end > shown.start {
                // Over before the first picture.
                continue;
            }
            cues.push(Cue { start, duration: Some(end - start), data });
        }
        cues.sort_by_key(|cue| cue.start);
        Ok(SubtitleTrack { cues, ..self.track.clone() })
    }
}
