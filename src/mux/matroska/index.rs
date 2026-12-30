//! What a player needs to jump around in a Matroska file: how long it is, and
//! where the clusters are that start with a key picture.
//!
//! None of it is known before the end. So the start of the file gets `Void`
//! elements, which every reader skips, and at the end what was missing is
//! written over them. Until then, and if the end never comes, the file is one
//! without an index.

use std::io::{Seek, SeekFrom, Write};
use std::time::Duration;

use super::super::ebml::{self, id};
use crate::audio::{decoded_rate, frames_to_time, packet_frames};
use crate::media::time::webm_ticks;
use crate::media::{Packet, Track, TrackId};
use crate::Error;

const VOID: u32 = 0xEC;
const SEEK_HEAD: u32 = 0x114D_9B74;
const SEEK: u32 = 0x4DBB;
const SEEK_ID: u32 = 0x53AB;
const SEEK_POSITION: u32 = 0x53AC;

/// How far a time in the file can be from the one it stands for: it may have
/// been rounded to a millisecond twice.
const SLACK: f64 = 1_100_000.0;
/// So many times of a track are looked at one by one.
const MOST_TIMES: usize = 100_000;

/// Goes to a place in the file.
pub(super) type Go<W> = fn(&mut W, SeekFrom) -> std::io::Result<u64>;

pub(super) fn go<W: Write + Seek>(out: &mut W, to: SeekFrom) -> std::io::Result<u64> {
    out.seek(to)
}

#[derive(Debug, Default)]
pub(super) struct Index {
    /// Where the content of the segment starts. All positions count from there.
    origin: u64,
    /// What is in front of the clusters, and where.
    parts: Vec<(u32, u64)>,
    /// Where the place for the duration is, and those for the length of each
    /// video track's pictures.
    duration: Option<u64>,
    rates: Vec<(u64, u64)>,
    /// The time, the track and the place of each cluster to jump to, or in which
    /// there is a cue of subtitles. For those also how long they are seen.
    cues: Vec<(u64, u64, u64, Option<u64>)>,
    /// When the last subtitles end.
    subtitles_end: Duration,
    /// Of each track.
    seen: Vec<(TrackId, Seen)>,
}

/// What the index says about a cue of subtitles.
#[derive(Debug)]
pub(super) struct Subtitle {
    pub(super) track: u32,
    pub(super) start: Duration,
    pub(super) end: Duration,
    /// How long it is seen, if it says so.
    pub(super) ticks: Option<u64>,
}

#[derive(Debug, Default)]
struct Seen {
    first: Duration,
    last: Duration,
    /// Of the packet that ends last, if packets say how long they are.
    end: Duration,
    count: u64,
    /// The first ones in nanoseconds.
    times: Vec<u64>,
}

impl Index {
    /// The start of a file with room for what comes later. `head` is all that
    /// goes in front of the clusters, with a segment of unknown size.
    pub(super) fn reserve(&mut self, head: &[u8]) -> Vec<u8> {
        let mut reader = Elements(head);
        let Some((id::EBML, _)) = reader.next() else {
            return head.to_vec();
        };
        let start = head.len() - reader.0.len() + 4 + ebml::UNKNOWN_SIZE.len();
        self.origin = start as u64;
        let mut out = head[..start].to_vec();

        let parts: Vec<(u32, &[u8])> = Elements(&head[start..]).collect();
        self.parts = parts.iter().map(|&(eid, _)| (eid, 0)).collect();
        out.extend(void(self.seek_head(Some(0)).len()));
        for (part, (eid, body)) in self.parts.iter_mut().zip(parts) {
            part.1 = (out.len() - start) as u64;
            let mut inside = body.to_vec();
            // Where the places are in it.
            let mut duration = None;
            let mut rates = Vec::new();
            match eid {
                id::INFO => {
                    duration = Some(inside.len());
                    inside.extend(void(DURATION_LENGTH));
                }
                id::TRACKS => {
                    inside.clear();
                    for (eid, body) in Elements(body) {
                        let mut entry = body.to_vec();
                        let of = |wanted| Elements(body).find(|&(eid, _)| eid == wanted);
                        let is_video = of(id::VIDEO).is_some();
                        if is_video {
                            entry.extend(void(RATE_LENGTH));
                        }
                        ebml::write_master(&mut inside, eid, &entry);
                        if let (true, Some((_, number))) = (is_video, of(id::TRACK_NUMBER)) {
                            rates.push((number, inside.len() - RATE_LENGTH));
                        }
                    }
                }
                _ => {}
            }
            ebml::write_master(&mut out, eid, &inside);
            let before = out.len() - inside.len();
            self.duration = self.duration.or(duration.map(|at| (before + at) as u64));
            for (number, at) in rates {
                let number = number.iter().fold(0, |all, &byte| all << 8 | u64::from(byte));
                self.rates.push((number, (before + at) as u64));
            }
        }
        out
    }

    /// A cluster starts at `position` in the file with a packet of `track`, and
    /// everything from there on can be decoded.
    pub(super) fn add_cue(&mut self, time: Duration, track: TrackId, position: u64) {
        let place = position.saturating_sub(self.origin);
        self.cues.push((webm_ticks(time), u64::from(track.0), place, None));
    }

    /// The cluster at `position` has this cue of subtitles. A player that jumps to a time
    /// while one is seen finds it here, although it is further ahead in the file.
    pub(super) fn add_subtitle(&mut self, cue: &Subtitle, position: u64) {
        let place = position.saturating_sub(self.origin);
        self.cues.push((webm_ticks(cue.start), u64::from(cue.track), place, cue.ticks));
        self.subtitles_end = self.subtitles_end.max(cue.end);
    }

    /// `discard` is how much of what the packet decodes to isn't heard.
    pub(super) fn add_packet(&mut self, track: &Track, packet: &Packet, discard: Duration) {
        let place = self.seen.iter().position(|(id, _)| *id == track.id);
        let place = place.unwrap_or_else(|| {
            self.seen.push((track.id, Seen { first: packet.pts, ..Seen::default() }));
            self.seen.len() - 1
        });
        let seen = &mut self.seen[place].1;
        seen.count += 1;
        seen.first = seen.first.min(packet.pts);
        seen.last = seen.last.max(packet.pts);
        let length = match decoded_rate(track) {
            0 => Duration::ZERO,
            rate => {
                frames_to_time(packet_frames(track, &packet.data).unwrap_or(0).into(), rate)
            }
        };
        seen.end = seen.end.max(packet.pts + length.saturating_sub(discard));
        if track.codec.is_video() && seen.times.len() < MOST_TIMES {
            seen.times.push(packet.pts.as_nanos() as u64);
        }
    }

    /// Write the index at the end of the file, where `out` is, and go back to
    /// fill in the rest. `length` is that of the file. Returns the new one.
    pub(super) fn finish<W: Write>(
        mut self,
        out: &mut W,
        go: Go<W>,
        length: u64,
    ) -> Result<u64, Error> {
        let mut cues = Vec::new();
        self.cues.sort_by_key(|cue| cue.0);
        for &(time, track, place, duration) in &self.cues {
            let mut positions = Vec::new();
            ebml::write_uint(&mut positions, id::CUE_TRACK, track);
            ebml::write_uint(&mut positions, id::CUE_CLUSTER_POSITION, place);
            if let Some(duration) = duration {
                ebml::write_uint(&mut positions, id::CUE_DURATION, duration);
            }
            let mut point = Vec::new();
            ebml::write_uint(&mut point, id::CUE_TIME, time);
            ebml::write_master(&mut point, id::CUE_TRACK_POSITIONS, &positions);
            ebml::write_master(&mut cues, id::CUE_POINT, &point);
        }
        let place = (!cues.is_empty()).then(|| length - self.origin);
        let mut end = Vec::new();
        if place.is_some() {
            ebml::write_master(&mut end, id::CUES, &cues);
        }
        out.write_all(&end)?;
        let length = length + end.len() as u64;

        // The file may not start where `out` does.
        let after = go(out, SeekFrom::Current(0))?;
        let mut patch = |at: u64, bytes: &[u8]| -> Result<(), Error> {
            go(out, SeekFrom::Start(after - length + at))?;
            Ok(out.write_all(bytes)?)
        };
        let size = (1 << 56 | (length - self.origin)).to_be_bytes();
        patch(self.origin - size.len() as u64, &size)?;
        patch(self.origin, &self.seek_head(place))?;
        if let (Some(at), Some(duration)) = (self.duration, self.length()) {
            let mut bytes = Vec::with_capacity(DURATION_LENGTH);
            ebml::write_float(&mut bytes, id::DURATION, duration.as_secs_f64() * 1000.0);
            patch(at, &bytes)?;
        }
        let rates = std::mem::take(&mut self.rates);
        for (number, at) in rates {
            let seen = self.seen.iter_mut().find(|(id, _)| u64::from(id.0) == number);
            if let Some(length) = seen.and_then(|(_, seen)| seen.regular_length()) {
                let mut bytes = Vec::with_capacity(RATE_LENGTH);
                ebml::write_bytes(&mut bytes, id::DEFAULT_DURATION, &length.to_be_bytes());
                patch(at, &bytes)?;
            }
        }
        go(out, SeekFrom::Start(after))?;
        Ok(length)
    }

    /// Where everything is, always of the same length.
    fn seek_head(&self, cues: Option<u64>) -> Vec<u8> {
        let mut body = Vec::new();
        for (eid, place) in self.parts.iter().copied().chain(cues.map(|at| (id::CUES, at))) {
            let mut seek = Vec::new();
            let mut name = Vec::new();
            ebml::write_id(&mut name, eid);
            ebml::write_bytes(&mut seek, SEEK_ID, &name);
            ebml::write_bytes(&mut seek, SEEK_POSITION, &place.to_be_bytes());
            ebml::write_master(&mut body, SEEK, &seek);
        }
        if cues.is_none() {
            body.extend(void(SEEK_LENGTH));
        }
        let mut out = Vec::new();
        ebml::write_master(&mut out, SEEK_HEAD, &body);
        out
    }

    /// How long the file plays. The last picture is seen as long as the others
    /// on average.
    fn length(&self) -> Option<Duration> {
        let end = |seen: &Seen| {
            if seen.end > seen.last {
                return seen.end;
            }
            let steps = u32::try_from(seen.count.saturating_sub(1)).unwrap_or(u32::MAX).max(1);
            seen.last + (seen.last - seen.first) / steps
        };
        let subtitles = Some(self.subtitles_end).filter(|end| !end.is_zero());
        self.seen.iter().map(|(_, seen)| end(seen)).chain(subtitles).max()
    }
}

/// An ID of four bytes, a size and a position of eight.
const SEEK_LENGTH: usize = 3 + (3 + 4) + (3 + 8);
const DURATION_LENGTH: usize = 3 + 8;
const RATE_LENGTH: usize = 4 + 8;

/// An element of `length` bytes, at least 2, that says nothing.
fn void(length: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(length);
    ebml::write_id(&mut out, VOID);
    if length < 2 + 127 {
        ebml::write_size(&mut out, length as u64 - 2);
    } else {
        out.extend((1 << 56 | (length as u64 - 9)).to_be_bytes());
    }
    out.resize(length, 0);
    out
}

/// The elements in what was just written here, each with its body.
struct Elements<'a>(&'a [u8]);

impl<'a> Iterator for Elements<'a> {
    type Item = (u32, &'a [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        let first = *self.0.first()?;
        let length = first.leading_zeros() as usize + 1;
        let eid = self.0.get(..length)?.iter().fold(0, |all, &byte| all << 8 | u32::from(byte));
        let rest = &self.0[length..];
        let first = *rest.first()?;
        let length = first.leading_zeros() as usize + 1;
        let size = rest.get(..length)?.iter().fold(0, |all, &byte| all << 8 | u64::from(byte));
        let size = size & !(1 << (7 * length));
        let (body, rest) = rest[length..].split_at_checked(usize::try_from(size).ok()?)?;
        self.0 = rest;
        Some((eid, body))
    }
}

impl Seen {
    /// How long each picture is seen in nanoseconds, if that is the same for
    /// all but for rounding. Nearly always it is a whole number a second or one
    /// of the NTSC rates, which are meant then.
    fn regular_length(&mut self) -> Option<u64> {
        let steps = self.count.checked_sub(1).filter(|&steps| steps > 0)?;
        let first = self.first.as_nanos() as f64;
        let all = (self.last - self.first).as_nanos() as f64;
        let average = all / steps as f64;
        if average < 1.0 {
            return None;
        }
        self.times.sort_unstable();
        // With more pictures than times those at the end are out of order.
        let known = if self.count as usize > self.times.len() {
            self.times.len().saturating_sub(100)
        } else {
            self.times.len()
        };
        let is_even = self.times[..known]
            .iter()
            .enumerate()
            .all(|(n, &time)| (time as f64 - first - n as f64 * average).abs() < SLACK);
        if !is_even {
            return None;
        }
        let rate = 1e9 / average;
        let whole = rate.round().max(1.0);
        let ntsc = (rate * 1.001).round().max(1.0) / 1.001;
        let usual = if (rate - whole).abs() <= (rate - ntsc).abs() { whole } else { ntsc };
        let is_near = (1e9 / usual - average).abs() * steps as f64 <= SLACK;
        Some(if is_near { 1e9 / usual } else { average }.round() as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_void_has_the_length_it_is_to_have() {
        for length in [2, 11, 12, 126, 127, 128, 129, 130, 200, 5_000] {
            let bytes = void(length);
            assert_eq!(bytes.len(), length);
            let elements: Vec<_> = Elements(&bytes).map(|(eid, _)| eid).collect();
            assert_eq!(elements, [VOID], "{length}");
        }
    }

    #[test]
    fn the_length_of_a_picture_is_the_usual_one_where_all_are_even() {
        let length = |times: &[u64]| {
            let mut seen = Seen {
                first: Duration::from_nanos(times.iter().copied().min().unwrap_or(0)),
                last: Duration::from_nanos(times.iter().copied().max().unwrap_or(0)),
                count: times.len() as u64,
                times: times.to_vec(),
                ..Seen::default()
            };
            seen.regular_length()
        };
        let at = |rate: f64, unit: f64| {
            (0..500).map(|n| ((n as f64 / rate / unit).round() * unit * 1e9) as u64).collect()
        };
        for (rate, unit, expected) in [
            (25.0, 0.001, 40_000_000),
            (30.0, 0.001, 33_333_333),
            (30_000.0 / 1001.0, 0.001, 33_366_667),
            (24_000.0 / 1001.0, 1.0 / 90_000.0, 41_708_333),
            (12.5, 0.001, 80_000_000),
        ] {
            let mut times: Vec<u64> = at(rate, unit);
            assert_eq!(length(&times), Some(expected), "{rate}");
            // In the order of decoding.
            times.swap(1, 3);
            assert_eq!(length(&times), Some(expected), "{rate}");
            times[250] += 9_000_000;
            assert_eq!(length(&times), None, "{rate}");
        }
        assert_eq!(length(&[]), None);
        assert_eq!(length(&[5]), None);
        assert_eq!(length(&[5, 5]), None);
    }
}
