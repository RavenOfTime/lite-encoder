//! Subtitles in a Matroska file. They are known as a whole before the first packet, and
//! each cue goes into the file where the packets come to its time, so that a player that
//! reads on finds it when it needs it.

use std::collections::VecDeque;
use std::time::Duration;

use bytes::Bytes;

use super::super::ebml::{self, id};
use crate::media::tags::matroska;
use crate::media::time::webm_ticks;
use crate::media::TrackInfo;
use crate::subtitle::{ass, vtt, Format, SubtitleTrack};
use crate::Error;

struct Entry {
    number: u32,
    codec_id: String,
    header: Bytes,
    info: TrackInfo,
}

/// A cue that isn't in the file yet.
pub(super) struct Waiting {
    pub(super) track: u32,
    pub(super) start: Duration,
    duration: Option<Duration>,
    data: Bytes,
}

#[derive(Default)]
pub(super) struct Subtitles {
    entries: Vec<Entry>,
    /// In the order of their starts.
    waiting: VecDeque<Waiting>,
}

/// Whether a file can have these. WebM has only one kind.
pub(super) fn takes(format: &Format, is_webm: bool) -> bool {
    match format {
        Format::WebVtt => true,
        Format::Srt | Format::Ass => !is_webm,
        Format::Other(name) => !is_webm && name.starts_with("S_"),
        Format::MovText => false,
    }
}

impl Subtitles {
    /// `taken` are the numbers of the other tracks.
    pub(super) fn add(
        &mut self,
        track: SubtitleTrack,
        taken: impl Iterator<Item = u32>,
        is_webm: bool,
    ) -> Result<(), Error> {
        if !takes(&track.format, is_webm) {
            let file = if is_webm { "WebM" } else { "Matroska" };
            return Err(Error::Mux(format!("{file} has no {} subtitles", track.format.name())));
        }
        let taken: Vec<u32> = taken.chain(self.entries.iter().map(|entry| entry.number)).collect();
        let is_free = track.id > 0 && !taken.contains(&track.id);
        let highest = taken.iter().max().map_or(0, |&highest| highest);
        let number = if is_free { track.id } else { highest.saturating_add(1) };
        let codec_id = match &track.format {
            Format::Srt => "S_TEXT/UTF8",
            Format::Ass if ass::is_old(&String::from_utf8_lossy(&track.header)) => "S_TEXT/SSA",
            Format::Ass => "S_TEXT/ASS",
            // `S_TEXT/WEBVTT` is the newer name, but ffmpeg doesn't know it.
            Format::WebVtt => "D_WEBVTT/SUBTITLES",
            other => other.name_in_matroska(),
        };
        let is_vtt = track.format == Format::WebVtt;
        self.entries.push(Entry {
            number,
            codec_id: codec_id.to_string(),
            // WebM has no place for the styles of WebVTT.
            header: if is_webm { Bytes::new() } else { track.header },
            info: track.info,
        });
        self.waiting.extend(track.cues.into_iter().map(|cue| Waiting {
            track: number,
            start: cue.start,
            duration: cue.duration,
            data: if is_vtt { vtt::counted_from_zero(&cue.data, cue.start) } else { cue.data },
        }));
        self.waiting.make_contiguous().sort_by_key(|cue| cue.start);
        Ok(())
    }

    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn infos(&self) -> impl Iterator<Item = &TrackInfo> {
        self.entries.iter().map(|entry| &entry.info)
    }

    /// Adds a `TrackEntry` for each.
    pub(super) fn write_entries(&self, out: &mut Vec<u8>) {
        for entry in &self.entries {
            let mut e = Vec::new();
            ebml::write_uint(&mut e, id::TRACK_NUMBER, u64::from(entry.number));
            ebml::write_uint(&mut e, id::TRACK_UID, u64::from(entry.number));
            ebml::write_uint(&mut e, id::FLAG_LACING, 0);
            ebml::write_string(&mut e, id::CODEC_ID, &entry.codec_id);
            matroska::write_track(&mut e, Some(&entry.info));
            ebml::write_uint(&mut e, id::TRACK_TYPE, 17);
            if !entry.header.is_empty() {
                ebml::write_bytes(&mut e, id::CODEC_PRIVATE, &entry.header);
            }
            ebml::write_master(out, id::TRACK_ENTRY, &e);
        }
    }

    /// Nothing more goes into the file.
    pub(super) fn end(&mut self) {
        self.waiting.clear();
    }

    /// The next cue, if it starts before `time`, or in any case without one.
    pub(super) fn next_before(&mut self, time: Option<Duration>) -> Option<Waiting> {
        let next = self.waiting.front()?;
        let is_due = time.is_none_or(|time| next.start < time);
        if is_due {
            self.waiting.pop_front()
        } else {
            None
        }
    }
}

impl Waiting {
    pub(super) fn end(&self) -> Duration {
        self.start.saturating_add(self.duration.unwrap_or(Duration::ZERO))
    }

    /// How long it is seen in the ticks of the file.
    pub(super) fn ticks(&self) -> Option<u64> {
        self.duration.map(|_| webm_ticks(self.end()) - webm_ticks(self.start))
    }

    /// `offset` counts from the time of the cluster.
    pub(super) fn write(&self, cluster: &mut Vec<u8>, offset: i16) {
        let mut block = Vec::with_capacity(self.data.len() + 8);
        ebml::write_size(&mut block, u64::from(self.track));
        block.extend_from_slice(&offset.to_be_bytes());
        block.push(0);
        block.extend_from_slice(&self.data);
        let mut group = Vec::with_capacity(block.len() + 16);
        ebml::write_bytes(&mut group, id::BLOCK, &block);
        if let Some(ticks) = self.ticks() {
            ebml::write_uint(&mut group, id::BLOCK_DURATION, ticks);
        }
        ebml::write_master(cluster, id::BLOCK_GROUP, &group);
    }
}
