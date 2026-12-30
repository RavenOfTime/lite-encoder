//! The subtitles of an MP4 file: a track with timed text (3GPP TS 26.245).
//!
//! In such a track something is always shown, if only a text without letters. So there is a
//! sample for the time between two cues as well, and one for where several overlap.

use std::collections::VecDeque;
use std::time::Duration;

use bytes::Bytes;

use super::about::Naming;
use super::boxes::{self, bx, Edit, TrakHeader, MOVIE_TIMESCALE};
use super::{chunk_offset_box, stsc_body, stsz_body, stts_body, Sample};
use crate::media::tags::TrackInfo;
use crate::media::{Display, Rotation, TrackKind};
use crate::subtitle::{mov_text, Format, SubtitleTrack};
use crate::Error;

/// Ticks a second. Milliseconds are whole in it, and so are pictures at 24, 25 and 30 a
/// second and at 1000/1001 of those.
const TIMESCALE: u32 = 120_000;

/// Text of no length.
const NOTHING: Bytes = Bytes::from_static(&[0, 0]);

/// All tracks with subtitles are in one group. A player shows one of a group at a time.
const GROUP: u16 = 2;

/// In the header, for a track in which everything is forced.
const ALL_FORCED: u8 = 0x80;

pub(super) struct TextTrack {
    header: Vec<u8>,
    info: TrackInfo,
    /// What isn't in the file yet: when it is shown and until when.
    waiting: VecDeque<(Duration, Duration, Bytes)>,
    /// What is, without gaps.
    samples: Vec<(Duration, Duration, Sample)>,
}

impl TextTrack {
    pub(super) fn new(track: SubtitleTrack) -> Result<Self, Error> {
        if track.format != Format::MovText {
            return Err(Error::Mux(format!("MP4 has no {} subtitles", track.format.name())));
        }
        let shown = mov_text::one_at_a_time(&track.header, &track.cues, &track.ends());
        let mut waiting = VecDeque::with_capacity(2 * shown.len());
        let mut before = Duration::ZERO;
        for (start, end, data) in shown {
            if start > before {
                waiting.push_back((before, start, NOTHING));
            }
            waiting.push_back((start, end, data));
            before = end;
        }
        let mut header = mov_text::whole_header(&track.header).to_vec();
        header[0] = header[0] & !ALL_FORCED | if track.info.is_forced { ALL_FORCED } else { 0 };
        Ok(TextTrack { header, info: track.info, waiting, samples: Vec::new() })
    }

    /// The bytes of the next sample, if it is shown before `time`, or in any case without
    /// one. [`TextTrack::stored`] says where they went. What is over before the film starts,
    /// at `first`, is never seen and has no place in the file.
    pub(super) fn next_before(&mut self, time: Option<Duration>, first: Duration) -> Option<Bytes> {
        while self.samples.is_empty() && self.waiting.front().is_some_and(|(_, end, _)| *end <= first) {
            self.waiting.pop_front();
        }
        let (start, _, data) = self.waiting.front()?;
        time.is_none_or(|time| *start < time).then(|| data.clone())
    }

    /// Nothing more goes into the file.
    pub(super) fn end(&mut self) {
        self.waiting.clear();
    }

    pub(super) fn stored(&mut self, sample: Sample) {
        if let Some((start, end, _)) = self.waiting.pop_front() {
            self.samples.push((start, end, sample));
        }
    }

    pub(super) fn samples(&mut self) -> impl Iterator<Item = &mut Sample> {
        self.samples.iter_mut().map(|(_, _, sample)| sample)
    }

    /// Whether there is nothing to show, so that the track is left out.
    pub(super) fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// The `trak` box of the track with number `id`, and how long it plays in the ticks of
    /// the movie. Time 0 is at `start`. `picture` is the track that the text is shown on.
    pub(super) fn trak(
        &self,
        id: u32,
        start: Duration,
        picture: Option<&TrackKind>,
    ) -> (Vec<u8>, u64) {
        let ticks = |time: Duration| {
            let time = time.saturating_sub(start).as_nanos() * u128::from(TIMESCALE);
            u64::try_from((time + 500_000_000) / 1_000_000_000).unwrap_or(u64::MAX)
        };
        let mut samples = Vec::with_capacity(self.samples.len());
        let mut deltas = Vec::with_capacity(self.samples.len());
        for (start, end, sample) in &self.samples {
            let mut left = ticks(*end) - ticks(*start);
            // One that lasts longer than a sample can is there several times.
            while left > 0 {
                let delta = u32::try_from(left).unwrap_or(u32::MAX);
                deltas.push(delta);
                samples.push(Sample { ..*sample });
                left -= u64::from(delta);
            }
        }
        let media_duration: u64 = deltas.iter().map(|&delta| u64::from(delta)).sum();
        let of_movie = |ticks: u64| {
            let scaled = u128::from(ticks) * u128::from(MOVIE_TIMESCALE);
            scaled.div_ceil(u128::from(TIMESCALE)) as u64
        };
        let played = of_movie(media_duration);
        // A track that began later than the others can still have had the first picture, so
        // that there is a time before the first sample.
        let first = of_movie(self.samples.first().map_or(0, |&(first, ..)| ticks(first)));
        let edits = match first {
            0 => Vec::new(),
            _ => vec![
                Edit { duration: first, media_time: -1 },
                Edit { duration: played, media_time: 0 },
            ],
        };
        let movie_duration = first + played;
        let header = TrakHeader { id, movie_duration, media_duration, edits };

        let reserved_and_reference = [0, 0, 0, 0, 0, 0, 0, 1];
        let entry = bx(b"tx3g", &[&reserved_and_reference[..], &self.header].concat());
        let mut tables = bx(b"stts", &stts_body(&deltas));
        tables.extend(bx(b"stsc", &stsc_body(samples.len())));
        tables.extend(bx(b"stsz", &stsz_body(&samples)));
        tables.extend(chunk_offset_box(&samples));

        // The text is on the whole picture as it is seen.
        let (width, height) = match picture {
            Some(&TrackKind::Video { width, height, display }) => match display.rotation {
                Rotation::Clockwise90 | Rotation::Clockwise270 => (height, width),
                _ => (width, height),
            },
            _ => (0, 0),
        };
        let kind = TrackKind::Video { width, height, display: Display::default() };
        let media = boxes::Media {
            kind: &kind,
            handler: b"sbtl",
            header: bx(b"nmhd", &[0; 4]),
            timescale: TIMESCALE,
            group: GROUP,
        };
        let naming = Naming::of_text(self.info.clone());
        (boxes::any_trak_box(&media, &header, &naming, &entry, &tables), movie_duration)
    }
}
