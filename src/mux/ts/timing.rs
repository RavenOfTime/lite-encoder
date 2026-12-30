//! Times on the 90 kHz clock, and in which order packets are sent.
//!
//! A [`Packet`] has the time it is shown at, but not the one it is decoded
//! at, which a transport stream needs. As in this crate's MP4 files, the
//! pictures' decode times are their presentation times in rising order, all
//! earlier by the same delay, so that no picture is due before it is decoded.
//! That takes knowing the pictures that follow, so some are held back.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::time::Duration;

use crate::audio::{decoded_rate, packet_frames};
use crate::media::{Packet, Track, TrackId};
use crate::Error;

/// Ticks per second of the clock that times are given in: ISO/IEC 13818-1,
/// 2.4.3.7.
pub(crate) const CLOCK: i64 = 90_000;

/// How many pictures that are decoded later can be shown before one, at most.
/// No level of H.264 or H.265 lets a decoder keep more than 16 pictures.
const MAX_REORDER: usize = 16;

/// How much later one track's packets may come than those of the others. When
/// a track has nothing for longer, the others go on without it.
const MAX_WAIT: i64 = 10 * CLOCK;

/// How much later than it should a packet may still be sent. They are all
/// sent [`super::HEAD_START`] early, so it is there in time even so.
const MAX_LATE: i64 = CLOCK / 4;

/// `time` in 90 kHz ticks, to the nearest.
pub(crate) fn ticks(time: Duration) -> Result<i64, Error> {
    // Room is left for adding a few such times.
    i64::try_from((time.as_nanos() * 9 + 50_000) / 100_000)
        .ok()
        .filter(|&ticks| ticks < i64::MAX / 8)
        .ok_or_else(|| Error::Mux(format!("the time {time:?} is too large")))
}

/// How long `samples` at `rate` last, in ticks, to the nearest.
pub(crate) fn samples_to_ticks(samples: u64, rate: u32) -> i64 {
    let rate = u128::from(rate.max(1));
    let ticks = (u128::from(samples) * CLOCK as u128 + rate / 2) / rate;
    i64::try_from(ticks).unwrap_or(i64::MAX / 8)
}

/// A packet that is ready to be sent, with its times in ticks.
#[derive(Debug, Clone)]
pub(crate) struct Unit {
    /// Which track it is on, counting from 0.
    pub(crate) track: usize,
    pub(crate) pts: i64,
    pub(crate) dts: i64,
    /// The presentation time that is in this place when all are put in rising
    /// order. For sound that is its own.
    pub(crate) sorted: i64,
    /// When it is over, if it is sound.
    pub(crate) end: i64,
    /// For a key picture, when the first of the pictures that follow it up to
    /// the next key picture is shown. That is before the key picture itself
    /// when it has leading pictures.
    pub(crate) first_shown: i64,
    /// Samples at its end that are not meant to be heard.
    pub(crate) padding: u32,
    pub(crate) packet: Packet,
}

/// A picture waiting for its decode time.
struct Waiting {
    pts: i64,
    packet: Packet,
}

/// Gives the pictures of one track their decode times.
#[derive(Default)]
struct Pictures {
    waiting: VecDeque<Waiting>,
    /// The presentation times that no decode time was made of yet.
    times: BinaryHeap<Reverse<i64>>,
    /// How far decode times are behind the sorted presentation times.
    delay: Option<i64>,
    last_dts: Option<i64>,
}

impl Pictures {
    fn push(&mut self, pts: i64, packet: Packet) {
        self.times.push(Reverse(pts));
        self.waiting.push_back(Waiting { pts, packet });
    }

    /// The next picture, if its time is known. When no more are to be waited
    /// for, `is_over`, it always is.
    fn pop(&mut self, track: usize, is_over: bool) -> Result<Option<Unit>, Error> {
        if self.waiting.len() <= MAX_REORDER && !is_over {
            return Ok(None);
        }
        let delay = self.delay.unwrap_or_else(|| self.first_delay(is_over));
        let (Some(picture), Some(Reverse(sorted))) = (self.waiting.pop_front(), self.times.pop())
        else {
            return Ok(None);
        };
        let Waiting { pts, packet } = picture;
        // Every decode time is at least a tick after the one before it, so
        // the pictures that follow put a limit on this one too.
        let following = self.waiting.iter().zip(1..).map(|(later, i)| later.pts - i);
        let limit = following.fold(pts, i64::min);
        let earliest = self.last_dts.map_or(i64::MIN, |last| last + 1);
        let dts = (sorted - delay).min(limit).max(earliest);
        if dts > pts {
            return Err(Error::Mux(format!(
                "the picture at {:?} would have to be shown before it can be decoded",
                packet.pts
            )));
        }
        // A stream may start to reorder its pictures, or do it more, at any
        // point. From there on the delay is longer.
        self.delay = Some(delay.max(sorted - dts));
        self.last_dts = Some(dts);
        let first_shown = self
            .waiting
            .iter()
            .take_while(|later| !later.packet.keyframe)
            .fold(pts, |first, later| first.min(later.pts));
        Ok(Some(Unit {
            track,
            pts,
            dts,
            sorted,
            end: pts,
            first_shown,
            padding: 0,
            packet,
        }))
    }

    /// The delay that all waiting pictures can do with. If more are to come,
    /// some of those may be shown before the last ones here, whose places in
    /// the order are not known then.
    fn first_delay(&self, is_over: bool) -> i64 {
        let times: Vec<i64> = self.waiting.iter().map(|picture| picture.pts).collect();
        let overtaken = |(i, &pts): (usize, &i64)| times[..i].iter().filter(|&&t| t > pts).count();
        let reorder = times.iter().enumerate().map(overtaken).max().unwrap_or(0);
        let certain = if is_over { times.len() } else { times.len() - reorder };
        let mut sorted = times.clone();
        sorted.sort_unstable();
        let late = times.iter().zip(sorted).take(certain).map(|(pts, dts)| dts - pts);
        late.max().unwrap_or(0)
    }
}

/// Gives the packets of one sound track times that follow each other without
/// a gap where only rounding makes one.
struct Sound {
    rate: u32,
    /// When the samples in `count` start, and how many there were since.
    start: i64,
    count: u64,
    last_pts: Option<i64>,
    ready: VecDeque<Unit>,
}

impl Sound {
    fn push(&mut self, index: usize, track: &Track, pts: i64, padding: u32, packet: Packet) {
        let expected = self.start + samples_to_ticks(self.count, self.rate);
        // Matroska and others store whole milliseconds. Any other time is as
        // exact as this clock can be.
        let is_rounded = packet.pts.subsec_nanos().is_multiple_of(1_000_000);
        let tolerance = if is_rounded { CLOCK / 1000 + 1 } else { 1 };
        if self.count == 0 || (pts - expected).abs() > tolerance {
            // Times never stand still or go back, whatever the source says.
            self.start = self.last_pts.map_or(pts, |last| pts.max(last + 1));
            self.count = 0;
        }
        let pts = self.start + samples_to_ticks(self.count, self.rate);
        self.last_pts = Some(pts);
        let samples = packet_frames(track, &packet.data).unwrap_or(0);
        self.count = self.count.saturating_add(u64::from(samples));
        self.ready.push_back(Unit {
            track: index,
            pts,
            dts: pts,
            sorted: pts,
            end: self.start + samples_to_ticks(self.count, self.rate),
            first_shown: pts,
            padding,
            packet,
        });
    }
}

enum Queue {
    Pictures(Pictures, Option<Unit>),
    Sound(Sound),
}

impl Queue {
    /// Move the next unit to where it can be looked at. `latest` is the time
    /// that the tracks have come to.
    fn advance(&mut self, track: usize, latest: i64, is_over: bool) -> Result<(), Error> {
        if let Queue::Pictures(pictures, next @ None) = self {
            let has_stopped =
                pictures.waiting.back().is_some_and(|last| latest - last.pts >= MAX_WAIT);
            *next = pictures.pop(track, is_over || has_stopped)?;
        }
        Ok(())
    }

    /// Whether there are pictures here whose decode times are not known yet.
    fn is_undecided(&self) -> bool {
        matches!(self, Queue::Pictures(pictures, None) if !pictures.waiting.is_empty())
    }

    fn next_dts(&self) -> Option<i64> {
        self.next().map(|unit| unit.dts)
    }

    fn next(&self) -> Option<&Unit> {
        match self {
            Queue::Pictures(_, next) => next.as_ref(),
            Queue::Sound(sound) => sound.ready.front(),
        }
    }

    fn take(&mut self) -> Option<Unit> {
        match self {
            Queue::Pictures(_, next) => next.take(),
            Queue::Sound(sound) => sound.ready.pop_front(),
        }
    }
}

/// Puts the packets of all tracks in the order of their decode times.
pub(crate) struct Interleaver {
    tracks: Vec<Track>,
    queues: Vec<Queue>,
    /// The latest time of any packet so far.
    latest: i64,
    /// The decode time of the last unit that was handed out.
    sent: i64,
}

impl Interleaver {
    pub(crate) fn new(tracks: Vec<Track>) -> Self {
        let queues = tracks
            .iter()
            .map(|track| {
                if track.codec.is_video() {
                    Queue::Pictures(Pictures::default(), None)
                } else {
                    Queue::Sound(Sound {
                        rate: decoded_rate(track),
                        start: 0,
                        count: 0,
                        last_pts: None,
                        ready: VecDeque::new(),
                    })
                }
            })
            .collect();
        Interleaver {
            tracks,
            queues,
            latest: i64::MIN,
            sent: i64::MIN,
        }
    }

    pub(crate) fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn index(&self, id: TrackId) -> Result<usize, Error> {
        self.tracks
            .iter()
            .position(|track| track.id == id)
            .ok_or_else(|| Error::Mux(format!("unknown track {id:?}")))
    }

    /// Take a packet. `padding` samples at its end are not meant to be heard.
    pub(crate) fn push(&mut self, packet: &Packet, padding: u32) -> Result<(), Error> {
        let index = self.index(packet.track)?;
        let pts = ticks(packet.pts)?;
        self.latest = self.latest.max(pts);
        match &mut self.queues[index] {
            Queue::Pictures(pictures, _) => pictures.push(pts, packet.clone()),
            Queue::Sound(sound) => {
                sound.push(index, &self.tracks[index], pts, padding, packet.clone());
            }
        }
        Ok(())
    }

    /// The next packet of this track, if it is known by now.
    pub(crate) fn next_of(&self, track: usize) -> Option<&Unit> {
        self.queues.get(track)?.next()
    }

    /// The next packet to send, once it is known which one that is. After the
    /// last packet has come, `is_over`, it always is.
    pub(crate) fn pop(&mut self, is_over: bool) -> Result<Option<Unit>, Error> {
        let mut next: Option<(i64, usize)> = None;
        let mut has_all = true;
        for (index, queue) in self.queues.iter_mut().enumerate() {
            queue.advance(index, self.latest, is_over)?;
            if queue.is_undecided() {
                return Ok(None);
            }
            match queue.next_dts() {
                Some(dts) => {
                    if next.is_none_or(|(first, _)| dts < first) {
                        next = Some((dts, index));
                    }
                }
                None => has_all = false,
            }
        }
        let Some((dts, index)) = next else {
            return Ok(None);
        };
        if !has_all && !is_over && self.latest - dts < MAX_WAIT {
            return Ok(None);
        }
        let unit = self.queues[index].take();
        if let Some(unit) = &unit {
            let late = self.sent.saturating_sub(unit.dts);
            if self.sent != i64::MIN && late > MAX_LATE {
                return Err(Error::Mux(format!(
                    "the {} packet at {:?} comes {:.1} s behind those of the other tracks",
                    self.tracks[index].codec.name(),
                    unit.packet.pts,
                    late as f64 / CLOCK as f64,
                )));
            }
            self.sent = self.sent.max(unit.dts);
        }
        Ok(unit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::{Codec, Display, TrackKind};
    use bytes::Bytes;

    const MS: i64 = CLOCK / 1000;

    fn video(id: u32) -> Track {
        Track {
            id: TrackId(id),
            codec: Codec::H264,
            kind: TrackKind::Video {
                width: 16,
                height: 16,
                display: Display::default(),
            },
            extra_data: Vec::new(),
        }
    }

    fn mp3(id: u32, sample_rate: u32) -> Track {
        Track {
            id: TrackId(id),
            codec: Codec::Mp3,
            kind: TrackKind::Audio {
                sample_rate,
                channels: 2,
            },
            extra_data: Vec::new(),
        }
    }

    fn packet(track: u32, micros: u64, keyframe: bool) -> Packet {
        // An MPEG-1 Layer III header at 44.1 kHz: 1152 samples.
        Packet {
            track: TrackId(track),
            pts: Duration::from_micros(micros),
            keyframe,
            data: Bytes::from_static(&[0xff, 0xfb, 0x90, 0]),
        }
    }

    /// All units of a stream whose pictures are shown at `times` (ms).
    fn pictures(times: &[u64]) -> Result<Vec<Unit>, Error> {
        let mut interleaver = Interleaver::new(vec![video(1)]);
        let mut units = Vec::new();
        for (i, time) in times.iter().enumerate() {
            interleaver.push(&packet(1, time * 1000, i == 0), 0)?;
            while let Some(unit) = interleaver.pop(false)? {
                units.push(unit);
            }
        }
        while let Some(unit) = interleaver.pop(true)? {
            units.push(unit);
        }
        assert_eq!(units.len(), times.len());
        for pair in units.windows(2) {
            assert!(pair[0].dts < pair[1].dts, "decode times rise");
        }
        assert!(units.iter().all(|unit| unit.dts <= unit.pts));
        Ok(units)
    }

    fn decode_times(units: &[Unit]) -> Vec<i64> {
        units.iter().map(|unit| unit.dts / MS).collect()
    }

    #[test]
    fn decode_times_are_the_sorted_ones_less_the_delay() {
        let units = pictures(&[0, 40, 80, 120]).unwrap();
        assert_eq!(decode_times(&units), [0, 40, 80, 120]);
        // I B B P with B pictures as reference: two pictures of delay.
        let units = pictures(&[0, 160, 80, 40, 120, 320, 240, 200, 280]).unwrap();
        assert_eq!(decode_times(&units), [-80, -40, 0, 40, 80, 120, 160, 200, 240]);
        // Uneven times.
        let units = pictures(&[0, 100, 33, 200, 133]).unwrap();
        assert_eq!(decode_times(&units), [-67, -34, 33, 66, 133]);
    }

    #[test]
    fn the_delay_is_no_longer_than_it_has_to_be() {
        // Groups of a P picture 5 ahead, a B picture in the middle that others
        // are predicted from, and those. 17 pictures end within a group.
        let mut times = vec![0];
        for group in 0..8 {
            times.extend([5, 3, 1, 2, 4].map(|n| (group * 5 + n) * 40));
        }
        let units = pictures(&times).unwrap();
        assert_eq!(decode_times(&units)[..4], [-80, -40, 0, 40]);
    }

    #[test]
    fn a_delay_that_begins_late_is_made_up_for() {
        let mut times: Vec<u64> = (0..60).map(|i| i * 40).collect();
        for i in (40..60).step_by(2) {
            times.swap(i, i + 1);
        }
        let units = pictures(&times).unwrap();
        assert_eq!(units[0].dts, 0);
        assert_eq!(units[59].dts, units[59].pts.min(units[58].pts) - 40 * MS + 40 * MS);
    }

    #[test]
    fn pictures_too_close_together_still_get_rising_decode_times() {
        let units = pictures(&[5, 5, 5, 6]);
        assert!(units.is_err() || units.unwrap().windows(2).all(|pair| pair[0].dts < pair[1].dts));
        // The same time twice, far enough into the stream.
        let units = pictures(&[0, 40, 40, 80]).unwrap();
        assert_eq!(units[2].pts, units[1].pts);
    }

    #[test]
    fn the_first_picture_shown_is_known() {
        // An open group: the key picture at 80 comes before those at 0 and 40.
        let units = pictures(&[80, 0, 40, 200, 120, 160]).unwrap();
        assert_eq!(units[0].first_shown, 0);
        assert_eq!(units[3].first_shown, 120 * MS);
    }

    #[test]
    fn whole_milliseconds_are_put_back_on_the_samples() {
        let mut interleaver = Interleaver::new(vec![mp3(1, 44_100)]);
        for i in 0..200u64 {
            let millis = (i * 1152 * 1000 + 22_050) / 44_100;
            interleaver.push(&packet(1, millis * 1000, true), 0).unwrap();
        }
        for i in 0..200 {
            let unit = interleaver.pop(true).unwrap().unwrap();
            assert_eq!(unit.pts, samples_to_ticks(i * 1152, 44_100));
            assert_eq!(unit.end, samples_to_ticks((i + 1) * 1152, 44_100));
        }
        // A gap stays, and times that go back don't.
        for (micros, expected) in [(9_000_000, 9 * CLOCK), (0, 9 * CLOCK + 1)] {
            interleaver.push(&packet(1, micros, true), 0).unwrap();
            assert_eq!(interleaver.pop(true).unwrap().unwrap().pts, expected);
        }
    }

    #[test]
    fn tracks_come_in_the_order_of_their_decode_times() {
        let mut interleaver = Interleaver::new(vec![video(1), mp3(2, 44_100)]);
        let mut times = Vec::new();
        // One second of a track at a time, as in most MP4 files.
        for second in 0..5 {
            for i in 0..25 {
                interleaver.push(&packet(1, second * 1_000_000 + i * 40_000, i == 0), 0).unwrap();
            }
            for i in 0..38 {
                let micros = (second * 38 + i) * 1152 * 1_000_000 / 44_100;
                interleaver.push(&packet(2, micros, true), 0).unwrap();
            }
            while let Some(unit) = interleaver.pop(false).unwrap() {
                times.push(unit.dts);
            }
        }
        assert!(times.len() > 200);
        assert!(times.is_sorted());
    }

    #[test]
    fn a_silent_track_is_waited_for_but_not_forever() {
        // Two pictures a minute, and sound all the time.
        let mut interleaver = Interleaver::new(vec![video(1), mp3(2, 44_100)]);
        let mut held = 0i64;
        let mut most = 0;
        let mut times = Vec::new();
        for i in 0..40_000u64 {
            let micros = i * 1152 * 1_000_000 / 44_100;
            if i % 1150 == 0 {
                interleaver.push(&packet(1, micros, true), 0).unwrap();
                held += 1;
            }
            interleaver.push(&packet(2, micros, true), 0).unwrap();
            held += 1;
            while let Some(unit) = interleaver.pop(false).unwrap() {
                times.push(unit.dts);
                held -= 1;
            }
            most = most.max(held);
        }
        assert!(times.is_sorted());
        // Ten seconds before a picture comes, and ten until it is sent alone.
        assert!(most < 21 * 39, "{most} units were held back");
    }

    #[test]
    fn a_track_too_far_behind_is_refused() {
        let mut interleaver = Interleaver::new(vec![mp3(1, 44_100), mp3(2, 44_100)]);
        for i in 0..20 {
            interleaver.push(&packet(1, i * 1_000_000, true), 0).unwrap();
        }
        while interleaver.pop(false).unwrap().is_some() {}
        interleaver.push(&packet(2, 0, true), 0).unwrap();
        let error = interleaver.pop(false).unwrap_err().to_string();
        assert!(error.contains("behind those of the other tracks"), "{error}");
    }

    #[test]
    fn times_are_rounded_to_the_nearest_tick() {
        assert_eq!(ticks(Duration::from_nanos(11_111)).unwrap(), 1);
        assert_eq!(ticks(Duration::from_nanos(5_555)).unwrap(), 0);
        assert_eq!(ticks(Duration::from_nanos(5_556)).unwrap(), 1);
        assert_eq!(ticks(Duration::from_secs(3)).unwrap(), 3 * CLOCK);
        assert!(ticks(Duration::MAX).is_err());
        assert_eq!(samples_to_ticks(1152, 44_100), 2351);
    }
}
