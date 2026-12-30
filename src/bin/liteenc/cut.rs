//! `-ss`, `-t`, `-to`, `-frames:v` and `-shortest`: only a part of the input
//! goes into the output.
//!
//! [`Window::find`] reads the input once and says which packets are needed for
//! the part. [`CutDemuxer`] then leaves out all others, so that the rest of
//! `liteenc` sees a shorter input with the times it had.
//!
//! Every packet in front of the part is looked at, but in the containers that
//! list them (MP4, Matroska) only the bytes that say something are read.
//! Pictures in front of the last key picture are not decoded. Sound is,
//! because some decoders remember more than the last packet; it takes little
//! time, and the samples are exactly those of a whole conversion.

use std::ops::Range;
use std::time::Duration;

use bytes::Bytes;

use lite_encoder::audio::{
    decoded_rate, frames_to_time, packet_frames, SampleClock, MAX_JITTER,
};
use lite_encoder::codec::h264::{annexb, avcc};
use lite_encoder::codec::h265::hvcc;
use lite_encoder::codec::h265::nal::NalHeader;
use lite_encoder::demux::{Audible, Demuxer, PacketInfo, SkippedTrack};
use lite_encoder::filter::Fps;
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use lite_encoder::probe::Container;
use lite_encoder::Error;

use crate::frame_rate::Times;
use crate::run::Failure;
use crate::say::caution;

/// What is done with the packets of a track.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Use {
    Decode,
    Copy {
        /// Whether the output can say which samples of a sound track are not
        /// meant to be heard.
        trims: bool,
    },
}

/// A track that goes into the output.
pub struct Wanted {
    pub track: Track,
    pub usage: Use,
    /// The number of its input.
    pub input: usize,
}

/// How the times of several inputs go together.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Joined {
    /// The time where the output starts, unless it is cut.
    pub start: Duration,
    /// The part of each input that is wanted.
    pub parts: Vec<Range<Duration>>,
}

/// What ends the output early, next to the time it is to end at.
#[derive(Debug, Clone, Copy, Default)]
pub struct Limits {
    /// The number of pictures, and what rate a filter gives them.
    pub pictures: Option<(u64, Option<(u32, u32)>)>,
    /// Whether to end with the track that ends first.
    pub shortest: bool,
    /// Whether the output can hold pictures that are not to be shown.
    pub can_hide: bool,
}

/// The part of the input that goes into the output, on the packets' timeline.
pub struct Window {
    /// What the output has at its start and what comes behind its end.
    pub from: Duration,
    pub to: Duration,
    /// How much earlier than `from` a picture may be and still count as one
    /// from then, since containers round times.
    slack: Duration,
    tracks: Vec<Needed>,
    /// The lowest and the highest time of all pictures, for their rate.
    times: Vec<(TrackId, Times)>,
    /// How many copied pictures there are at most.
    most_copied: usize,
    /// Whether a picture comes at the end or behind it.
    has_more: bool,
}

/// The packets of one track that are needed.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Needed {
    id: TrackId,
    /// What is seen or heard of it.
    part: Range<Duration>,
    /// By their number in the track.
    packets: Range<usize>,
    /// Copied pictures before this are left out as well.
    shown_from: Duration,
    /// Copied pictures before this are there, but not to be shown.
    hidden_until: Option<Duration>,
    /// Copied samples that can be cut anywhere.
    slices: bool,
}

/// What is known about a packet of the input.
#[derive(Clone, Copy)]
struct Note {
    pts: Duration,
    /// Where its sound ends, or when a picture is shown.
    end: Duration,
    is_key: bool,
    /// Whether decoding can start here and give the same pictures.
    is_entry: bool,
}

/// A track with all its packets.
type Noted = (Track, Vec<Note>);

impl Default for Window {
    /// All of the input.
    fn default() -> Self {
        Window {
            from: Duration::ZERO,
            to: Duration::MAX,
            slack: Duration::ZERO,
            tracks: Vec::new(),
            times: Vec::new(),
            most_copied: usize::MAX,
            has_more: false,
        }
    }
}

impl Window {
    /// All of the input, but with `from` where the first thing is seen or
    /// heard.
    pub fn whole(demuxer: &mut dyn Demuxer) -> Result<Self, Failure> {
        let (from, _) = look_through(demuxer)?;
        Ok(Window { from, ..Window::default() })
    }

    /// Whether it is less than the whole input.
    pub fn is_cut(&self) -> bool {
        !self.tracks.is_empty()
    }

    /// The times of a track that are seen or heard.
    fn part(&self, track: TrackId) -> Range<Duration> {
        let needed = self.tracks.iter().find(|needed| needed.id == track);
        needed.map_or(self.from..self.to, |needed| needed.part.clone())
    }

    /// The same for a track of which `part` is wanted, whatever the output is
    /// cut to.
    fn within(&self, part: &Range<Duration>) -> Range<Duration> {
        self.from.max(part.start)..self.to.min(part.end)
    }

    /// The times that a picture of a track can have in the output.
    pub fn shown(&self, track: TrackId) -> Range<Duration> {
        self.rounded(self.part(track))
    }

    fn rounded(&self, part: Range<Duration>) -> Range<Duration> {
        part.start.saturating_sub(self.slack)..part.end.saturating_sub(self.slack)
    }

    /// Until when the last picture of a track is shown, at least and at most.
    pub fn held_to(&self, track: TrackId) -> Range<Duration> {
        let end = self.part(track).end;
        (if self.has_more { end } else { Duration::ZERO })..end
    }

    /// The times of all pictures of a track, those that are left out as well.
    pub fn times(&self, track: TrackId) -> Option<&Times> {
        self.times.iter().find(|(id, _)| *id == track).map(|(_, times)| times)
    }

    /// Find `cut` in the input, for the tracks that go into the output. It counts
    /// from the first thing that is seen or heard, or from where several inputs
    /// start together.
    pub fn find(
        demuxer: &mut dyn Demuxer,
        cut: Range<Duration>,
        container: Container,
        tracks: &[Wanted],
        joined: Option<Joined>,
        limits: Limits,
    ) -> Result<Self, Failure> {
        let (first, all) = look_through(demuxer)?;
        let everything = Joined { start: first, parts: vec![Duration::ZERO..Duration::MAX] };
        let Joined { start, mut parts } = joined.unwrap_or(everything);
        let mut window = Window {
            from: start.saturating_add(cut.start),
            to: start.saturating_add(cut.end),
            // Matroska has whole milliseconds. Elsewhere only the digits that
            // somebody typed are rounded, to a millionth of a second.
            slack: match container {
                Container::Matroska | Container::WebM => Duration::from_micros(500),
                _ => Duration::from_micros(1),
            },
            ..Window::default()
        };
        let notes_of = |id: TrackId| all.iter().find(|(t, _)| t.id == id).map_or(&[][..], |t| &t.1);

        let is_video = |track: &Track| matches!(track.kind, TrackKind::Video { .. });
        let last = tracks.iter().flat_map(|wanted| notes_of(wanted.track.id)).map(|note| note.end);
        let last = last.max().unwrap_or_default();
        if last.saturating_add(window.slack) < window.from {
            return Err(Failure::usage(format!(
                "nothing is left: the input ends at about {:.3} s, before the start at {:.3} s",
                last.saturating_sub(start).as_secs_f64(),
                cut.start.as_secs_f64()
            )));
        }

        // Copied pictures decide where everything starts, unless those in front
        // can be hidden.
        let wanted = window.from;
        for Wanted { track, input, .. } in
            tracks.iter().filter(|w| is_video(&w.track) && w.usage != Use::Decode)
        {
            let notes = notes_of(track.id);
            let part = window.within(&parts[*input]);
            if limits.can_hide && window.first_shown(notes, &part).is_some() {
                continue;
            }
            if let Some(key) = window.last_before(notes, &part, |note| note.is_key) {
                // The sound from the same input starts with it.
                let key = notes[key].pts;
                window.from = window.from.min(key);
                parts[*input].start = parts[*input].start.min(key);
            }
        }
        if window.from < start {
            caution!(
                "{:.3} s of pictures at the start are not to be shown, but the output cannot \
                 say so",
                start.saturating_sub(window.from).as_secs_f64()
            );
        } else if window.from < wanted {
            caution!(
                "starting at {:.3} s in place of {:.3} s: copied pictures have to start with a \
                 key picture",
                (window.from.saturating_sub(start)).as_secs_f64(),
                cut.start.as_secs_f64()
            );
        }
        window.limit(limits, tracks, &parts, notes_of, |id| demuxer.audible(id).to);
        for Wanted { track, usage, input } in tracks {
            let part = window.within(&parts[*input]);
            let mut needed = window.needed(track, *usage, notes_of(track.id), part);
            if is_video(track) && *usage != Use::Decode && window.from == wanted {
                needed.hidden_until = window.first_shown(notes_of(track.id), &needed.part);
            }
            window.tracks.push(needed);
            if is_video(track) {
                let mut times = Times::default();
                notes_of(track.id).iter().for_each(|note| times.add(note.pts));
                window.times.push((track.id, times));
            }
        }
        Ok(window)
    }

    /// End earlier if `limits` say so. `heard_to` is the end of a sound track
    /// that its container states.
    fn limit<'a>(
        &mut self,
        limits: Limits,
        tracks: &[Wanted],
        parts: &[Range<Duration>],
        notes_of: impl Fn(TrackId) -> &'a [Note],
        heard_to: impl Fn(TrackId) -> Option<Duration>,
    ) {
        let is_video = |track: &Track| matches!(track.kind, TrackKind::Video { .. });
        if limits.shortest && tracks.len() > 1 {
            let end = |Wanted { track, input, .. }: &Wanted| {
                let notes = notes_of(track.id);
                let part = &parts[*input];
                let end = notes.iter().map(|note| note.end).max()?;
                let first = notes.iter().map(|note| note.pts).min()?;
                if !is_video(track) {
                    return Some(heard_to(track.id).map_or(end, |to| to.min(end)).min(part.end));
                }
                // The last picture is shown as long as the others.
                let steps = u32::try_from(notes.len() - 1).unwrap_or(u32::MAX).max(1);
                Some((end + (end - first) / steps).min(part.end))
            };
            let first = tracks.iter().filter_map(end).min();
            self.to = first.map_or(self.to, |end| end.min(self.to));
        }
        let Some(Wanted { track: video, usage, input }) =
            tracks.iter().find(|wanted| is_video(&wanted.track))
        else {
            return;
        };
        let shown = self.rounded(self.within(&parts[*input]));
        let mut times: Vec<Duration> = notes_of(video.id).iter().map(|note| note.pts).collect();
        times.sort_unstable();
        if let Some((count, rate)) = limits.pictures {
            let count = usize::try_from(count).unwrap_or(usize::MAX);
            let end = match rate {
                Some(rate) => Some(Fps::<()>::new(rate, self.from).time(count as u64)),
                None => times.iter().filter(|time| **time >= shown.start).nth(count).copied(),
            };
            self.to = end.map_or(self.to, |end| end.min(self.to));
            if *usage != Use::Decode {
                self.most_copied = count;
            }
        }
        let shown = self.rounded(self.within(&parts[*input]));
        self.has_more = times.last().is_some_and(|last| *last >= shown.end);
    }

    /// The time of the first picture that is shown, with `part` of its track
    /// wanted.
    fn first_shown(&self, notes: &[Note], part: &Range<Duration>) -> Option<Duration> {
        let shown = self.rounded(part.clone());
        notes.iter().map(|note| note.pts).filter(|time| shown.contains(time)).min()
    }

    /// Before when the copied pictures of a track are not to be shown.
    pub fn hidden_until(&self, track: TrackId) -> Option<Duration> {
        self.tracks.iter().find(|needed| needed.id == track)?.hidden_until
    }

    /// The number of the last packet of its kind that is not after the start of
    /// `part`.
    fn last_before(
        &self,
        notes: &[Note],
        part: &Range<Duration>,
        wanted: impl Fn(&Note) -> bool,
    ) -> Option<usize> {
        let is_before = |note: &Note| note.pts <= part.start.saturating_add(self.slack);
        notes.iter().rposition(|note| wanted(note) && is_before(note))
    }

    fn needed(&self, track: &Track, usage: Use, notes: &[Note], part: Range<Duration>) -> Needed {
        let is_video = matches!(track.kind, TrackKind::Video { .. });
        // The pictures that others build on come before them, whatever their
        // time. So all up to the last that is shown are needed. A packet of
        // sound may be a little off the count of the samples.
        let slices = usage != Use::Decode && track.codec.sample_bytes().is_some();
        let is_counted = !is_video && (usage == Use::Decode || slices);
        let more = if is_counted { MAX_JITTER } else { Duration::ZERO };
        let is_before_end = |note: &Note| {
            note.pts.saturating_add(self.slack) < part.end.saturating_add(more)
        };
        let end = notes.iter().rposition(is_before_end).map_or(0, |last| last + 1);
        let mut shown_from = Duration::ZERO;
        let start = match (is_video, usage) {
            (true, Use::Decode) => self.last_before(notes, &part, |note| note.is_entry),
            (true, Use::Copy { .. }) => {
                let key = self.last_before(notes, &part, |note| note.is_key);
                // Pictures that come behind a key picture and are shown before
                // it may need some from before it.
                shown_from = key.map_or(Duration::ZERO, |key| notes[key].pts);
                key.or_else(|| notes.iter().position(|note| note.is_key))
            }
            (false, Use::Copy { trims }) if !slices => {
                let extra = if trims { warm_up(track.codec) } else { 0 };
                self.last_before(notes, &part, |_| true).map(|first| first.saturating_sub(extra))
            }
            (false, _) => None,
        };
        let start = start.unwrap_or(0);
        let mut end = end.max(start);
        if is_video && usage != Use::Decode {
            // In the order of the file, so that nothing is missing that a
            // picture builds on.
            let mut shown = (start..end).filter(|&n| notes[n].pts >= shown_from);
            end = shown.nth(self.most_copied).unwrap_or(end);
        }
        Needed {
            id: track.id,
            part,
            packets: start..end,
            shown_from,
            hidden_until: None,
            slices,
        }
    }
}

/// Read the input for its packets, and for the time of the first thing that is
/// seen or heard.
fn look_through(demuxer: &mut dyn Demuxer) -> Result<(Duration, Vec<Noted>), Error> {
    let mut all: Vec<Noted> =
        demuxer.tracks().iter().map(|track| (track.clone(), Vec::new())).collect();
    let tracks: Vec<Track> = demuxer.tracks().to_vec();
    // Of pictures only those where decoding might start, of sound what doesn't
    // always have the same length.
    let mut tells = |info: &PacketInfo| {
        tracks.iter().find(|track| track.id == info.track).is_some_and(|track| match track.codec {
            Codec::H264 | Codec::H265 => info.keyframe,
            codec => !codec.is_video() && codec != Codec::Aac,
        })
    };
    while let Some(packet) = demuxer.read_packet_if(&mut tells)? {
        if let Some((track, notes)) = all.iter_mut().find(|(t, _)| t.id == packet.track) {
            notes.push(Note {
                pts: packet.pts,
                end: packet.pts.saturating_add(length(track, &packet)),
                is_key: packet.keyframe,
                is_entry: is_entry(track, &packet),
            });
        }
    }
    let first = |(track, notes): &Noted| {
        let first = notes.iter().map(|note| note.pts).min()?;
        Some(first.max(demuxer.audible(track.id).from))
    };
    let start = all.iter().filter_map(first).min().unwrap_or_default();
    Ok((start, all))
}

/// How much there is of an input: from the first thing that is seen or heard to
/// the last packet, and how many pictures if there is a track of them.
pub fn reach(demuxer: &mut dyn Demuxer) -> Result<(Duration, Option<usize>), Error> {
    let (start, all) = look_through(demuxer)?;
    let last = all.iter().flat_map(|(_, notes)| notes).map(|note| note.pts).max();
    let pictures = all.iter().filter(|(track, _)| track.codec.is_video());
    let pictures = pictures.map(|(_, notes)| notes.len()).max();
    Ok((last.unwrap_or_default().saturating_sub(start), pictures))
}

/// From the first thing that is seen or heard in an input to the last.
pub fn extent(demuxer: &mut dyn Demuxer) -> Result<Range<Duration>, Error> {
    let (start, all) = look_through(demuxer)?;
    let end = |(track, notes): &Noted| {
        let end = notes.iter().map(|note| note.end).max()?;
        let to = demuxer.audible(track.id).to;
        Some(to.map_or(end, |to| to.min(end)))
    };
    let end = all.iter().filter_map(end).max().unwrap_or_default();
    Ok(start..end.max(start))
}

/// The same with the time that the last picture is seen, which is as long as
/// the others are on average.
pub fn play_time(demuxer: &mut dyn Demuxer) -> Result<Range<Duration>, Error> {
    let (start, all) = look_through(demuxer)?;
    let end = |(track, notes): &Noted| {
        let last = notes.iter().map(|note| note.end).max()?;
        let to = demuxer.audible(track.id).to.unwrap_or(Duration::MAX);
        if !track.codec.is_video() {
            return Some(last.min(to));
        }
        let first = notes.iter().map(|note| note.pts).min()?;
        let each = match u32::try_from(notes.len() - 1) {
            Ok(0) | Err(_) => Duration::from_secs(1) / crate::args::DEFAULT_FRAME_RATE,
            Ok(count) => (last - first) / count,
        };
        Some((last + each).min(to))
    };
    let end = all.iter().filter_map(end).max().unwrap_or_default();
    Ok(start..end.max(start))
}

/// How long the sound in a packet is.
pub fn length(track: &Track, packet: &Packet) -> Duration {
    let samples = packet_frames(track, &packet.data).unwrap_or(0);
    match decoded_rate(track) {
        0 => Duration::ZERO,
        rate => frames_to_time(u64::from(samples), rate),
    }
}

/// How many packets of sound in front of the first that is heard its decoder
/// needs to get that one right.
fn warm_up(codec: Codec) -> usize {
    match codec {
        // The second half of each packet's sound comes with the next.
        Codec::Aac | Codec::Vorbis => 1,
        // A packet can use bits left over by those before it.
        Codec::Mp3 => 2,
        // 80 ms of the usual 20 ms packets (RFC 7845, 4.2).
        Codec::Opus => 4,
        _ => 0,
    }
}

/// Whether decoding can start with this packet and give the same pictures from
/// here on. So a key picture whose followers use what was before it doesn't
/// count, nor does one that needs parameter sets from before it.
fn is_entry(track: &Track, packet: &Packet) -> bool {
    if !packet.keyframe {
        return false;
    }
    let setup = &track.extra_data;
    match track.codec {
        Codec::H264 => {
            let has_record = avcc::is_avcc_record(setup);
            let length = has_record.then(|| avcc::nal_length_size(setup).ok()).flatten();
            let types: Vec<u8> =
                nal_units(&packet.data, length).iter().map(|nal| nal[0] & 0x1f).collect();
            types.contains(&5) && (has_record || (types.contains(&7) && types.contains(&8)))
        }
        Codec::H265 => {
            let has_record = hvcc::is_record(setup);
            let length = has_record.then(|| hvcc::nal_length_size(setup).ok()).flatten();
            let types: Vec<u8> = nal_units(&packet.data, length)
                .iter()
                .filter_map(|nal| Some(NalHeader::parse(nal)?.nal_unit_type))
                .collect();
            types.iter().any(|n| (16..=21).contains(n))
                && (has_record || (32..=34).all(|set| types.contains(&set)))
        }
        _ => true,
    }
}

/// The NAL units of a packet, none of them empty. `length` is the size of the
/// number in front of each, if that is how they are framed.
fn nal_units(data: &[u8], length: Option<usize>) -> Vec<&[u8]> {
    let Some(length) = length else {
        return annexb::nal_units(data).filter(|nal| !nal.is_empty()).collect();
    };
    let mut units = Vec::new();
    let mut rest = data;
    while let Some((size, behind)) = rest.split_at_checked(length) {
        let size = size.iter().fold(0_usize, |size, &byte| size << 8 | usize::from(byte));
        let Some((unit, behind)) = behind.split_at_checked(size) else {
            break;
        };
        if !unit.is_empty() {
            units.push(unit);
        }
        rest = behind;
    }
    units
}

/// The packets of a [`Window`].
pub struct CutDemuxer {
    input: Box<dyn Demuxer>,
    /// The part of tracks that aren't needed, if somebody asks.
    window: Range<Duration>,
    tracks: Vec<Place>,
}

/// How far a track has been read.
struct Place {
    needed: Needed,
    next: usize,
    /// Of a track that is cut between two samples.
    clock: Option<SampleClock>,
}

impl CutDemuxer {
    pub fn new(input: Box<dyn Demuxer>, window: &Window) -> Self {
        let place = |needed: &Needed| Place {
            needed: needed.clone(),
            next: 0,
            clock: None,
        };
        CutDemuxer {
            input,
            window: window.from..window.to,
            tracks: window.tracks.iter().map(place).collect(),
        }
    }
}

impl Place {
    /// Whether any of the next packet is needed.
    fn needs(&self, pts: Duration) -> bool {
        let Needed { packets, shown_from, slices, .. } = &self.needed;
        *slices || (packets.contains(&self.next) && pts >= *shown_from)
    }

    /// The packet, or what is left of it, if it is needed.
    fn take(&mut self, track: Option<&Track>, packet: Packet) -> Option<Packet> {
        let is_needed = self.needs(packet.pts);
        self.next += 1;
        if !self.needed.slices {
            return is_needed.then_some(packet);
        }
        let Some(&Track { codec, kind: TrackKind::Audio { channels, .. }, .. }) = track else {
            return Some(packet);
        };
        let Some(bytes) = codec.sample_bytes() else {
            return Some(packet);
        };
        let rate = track.map_or(0, decoded_rate);
        let clock = self.clock.get_or_insert_with(|| SampleClock::new(rate, packet.pts));
        let width = (bytes * usize::from(channels)).max(1);
        let length = (packet.data.len() / width) as u64;
        clock.take(packet.pts, length);
        let first = clock.count().saturating_sub(length);
        let place = |time| {
            let number = u64::try_from(clock.sample_at(time)).unwrap_or(0);
            number.clamp(first, clock.count())
        };
        let (from, to) = (place(self.needed.part.start), place(self.needed.part.end));
        let bytes = |number: u64| (number - first) as usize * width;
        let data: Bytes = packet.data.slice(bytes(from)..bytes(to));
        (!data.is_empty()).then(|| Packet { pts: clock.time(from), data, ..packet })
    }
}

impl Demuxer for CutDemuxer {
    fn tracks(&self) -> &[Track] {
        self.input.tracks()
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        self.read_packet_if(&mut |_| true)
    }

    fn read_packet_if(
        &mut self,
        wants: &mut dyn FnMut(&PacketInfo) -> bool,
    ) -> Result<Option<Packet>, Error> {
        // Nothing behind the last needed packet is read.
        while self.tracks.iter().any(|place| place.next < place.needed.packets.end) {
            // Samples can only be cut out of a packet that is there.
            let mut is_wanted = |info: &PacketInfo| {
                let place = self.tracks.iter().find(|place| place.needed.id == info.track);
                place.is_some_and(|place| {
                    place.needs(info.pts) && (place.needed.slices || wants(info))
                })
            };
            let Some(packet) = self.input.read_packet_if(&mut is_wanted)? else {
                break;
            };
            let Some(place) = self.tracks.iter_mut().find(|p| p.needed.id == packet.track) else {
                continue;
            };
            let track = self.input.tracks().iter().find(|track| track.id == packet.track);
            if let Some(packet) = place.take(track, packet) {
                return Ok(Some(packet));
            }
        }
        Ok(None)
    }

    fn skipped(&self) -> &[SkippedTrack] {
        self.input.skipped()
    }

    fn audible(&self, track: TrackId) -> Audible {
        let part = match self.tracks.iter().find(|place| place.needed.id == track) {
            Some(place) if place.needed.slices => return Audible::ALL,
            Some(place) => &place.needed.part,
            None => &self.window,
        };
        let Audible { from, to } = self.input.audible(track);
        let to = to.map_or(part.end, |to| to.min(part.end));
        Audible {
            from: from.max(part.start),
            to: (to != Duration::MAX).then_some(to),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lite_encoder::audio::format::SampleFormat;

    fn track(codec: Codec, extra_data: &[u8]) -> Track {
        let kind = match codec.is_video() {
            true => TrackKind::Video { width: 16, height: 16, display: Default::default() },
            false => TrackKind::Audio { sample_rate: 1_000, channels: 1 },
        };
        Track { id: TrackId(1), codec, kind, extra_data: extra_data.to_vec() }
    }

    fn packet(ms: u64, keyframe: bool, data: &[u8]) -> Packet {
        let pts = Duration::from_millis(ms);
        Packet { track: TrackId(1), pts, keyframe, data: data.to_vec().into() }
    }

    #[test]
    fn decoding_starts_where_nothing_from_before_is_needed() {
        let annexb = |types: &[u8]| -> Vec<u8> {
            types.iter().flat_map(|&first| [0, 0, 1, first, 0x01, 0x80]).collect()
        };
        let lengths = |types: &[u8]| -> Vec<u8> {
            types.iter().flat_map(|&first| [0, 0, 0, 3, first, 0x01, 0x80]).collect()
        };
        // Version 1, profile, and lengths of 4 bytes.
        let avcc = [1, 0x64, 0, 0x0a, 0xff, 0xe0, 0];
        let entry = |setup: &[u8], key, data: &[u8]| {
            is_entry(&track(Codec::H264, setup), &packet(0, key, data))
        };
        assert!(entry(&avcc, true, &lengths(&[0x65])));
        assert!(!entry(&avcc, false, &lengths(&[0x65])));
        // An I picture that is not IDR: pictures after it may look back.
        assert!(!entry(&avcc, true, &lengths(&[0x06, 0x41])));
        assert!(entry(&[], true, &annexb(&[0x67, 0x68, 0x65])));
        assert!(!entry(&[], true, &annexb(&[0x65])));
        assert!(!entry(&avcc, true, &[0, 0, 0, 9, 0x65]));

        let entry = |types: &[u8]| {
            let data = annexb(&types.iter().map(|n| n << 1).collect::<Vec<u8>>());
            is_entry(&track(Codec::H265, &[]), &packet(0, true, &data))
        };
        assert!(entry(&[32, 33, 34, 19]) && entry(&[32, 33, 34, 21]));
        assert!(!entry(&[19]) && !entry(&[32, 33, 34, 1]));
        assert!(is_entry(&track(Codec::Vp9, &[]), &packet(0, true, &[])));
    }

    /// Packets of 10 ms with their number in each sample, at these times.
    struct Sound(Track, Vec<u64>, u8);

    impl Demuxer for Sound {
        fn tracks(&self) -> &[Track] {
            std::slice::from_ref(&self.0)
        }

        fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
            self.2 += 1;
            let time = self.1.get(usize::from(self.2) - 1);
            Ok(time.map(|&ms| packet(ms, true, &[self.2; 10])))
        }
    }

    #[test]
    fn copied_samples_are_cut_with_gaps_and_repeats_counted() {
        let codec = Codec::Pcm(SampleFormat::U8);
        let cut = |times: &[u64], from, to| {
            let sound = || Sound(track(codec, &[]), times.to_vec(), 0);
            let range = Duration::from_millis(from)..Duration::from_millis(to);
            let usage = Use::Copy { trims: true };
            let wanted = [Wanted { track: track(codec, &[]), usage, input: 0 }];
            let limits = Limits::default();
            let window = Window::find(&mut sound(), range, Container::Wav, &wanted, None, limits);
            let window = window.ok().unwrap();
            let mut demuxer = CutDemuxer::new(Box::new(sound()), &window);
            assert_eq!(demuxer.audible(TrackId(1)), Audible::ALL);
            let mut out = Vec::new();
            while let Some(packet) = demuxer.read_packet().unwrap() {
                out.push((packet.pts.as_millis(), packet.data[0], packet.data.len()));
            }
            out
        };
        assert_eq!(cut(&[0, 10, 20, 30], 5, 23), [(5, 1, 5), (10, 2, 10), (20, 3, 3)]);
        // The input starts at 100 ms, and has nothing from 110 ms to 150 ms.
        assert_eq!(cut(&[100, 150, 160], 3, 57), [(103, 1, 7), (150, 2, 7)]);
    }
}
