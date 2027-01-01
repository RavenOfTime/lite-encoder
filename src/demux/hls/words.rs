//! Subtitles in a playlist of their own, in segments of WebVTT: RFC 8216, 3.5.

use std::path::Path;
use std::time::Duration;

use crate::media::time::mpegts_pts_to_duration;
use crate::media::TrackInfo;
use crate::subtitle::{vtt, Cue, Format, SubtitleTrack};
use crate::Error;

use super::files::Files;
use super::playlist::Segment;
use super::stream::ClockTime;

/// Which time of a segment is which time of the clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Map {
    local: Duration,
    clock: ClockTime,
}

/// How far a cue may be from where its segment is in the playlist. Further
/// away, the times are not what the map says that they are.
const MOST_APART: Duration = Duration::from_secs(60);

/// Take the line that ties the times to the clock out of the head of a segment.
fn split_map(segment: &str) -> (String, Option<Map>) {
    let mut map = None;
    let mut is_head = true;
    let mut out = String::with_capacity(segment.len());
    for line in segment.split_inclusive('\n') {
        is_head &= !line.trim().is_empty();
        match line.trim().strip_prefix("X-TIMESTAMP-MAP=").filter(|_| is_head) {
            Some(text) => map = read_map(text),
            None => out.push_str(line),
        }
    }
    (out, map)
}

/// `MPEGTS:900000,LOCAL:00:00:00.000`, in any order.
fn read_map(text: &str) -> Option<Map> {
    let value = |name: &str| {
        text.split(',').find_map(|part| part.trim().strip_prefix(name)?.strip_prefix(':'))
    };
    let ticks: u64 = value("MPEGTS")?.trim().parse().ok()?;
    Some(Map {
        local: vtt::time(value("LOCAL")?.trim())?,
        clock: ClockTime {
            time: mpegts_pts_to_duration(ticks),
            starts_again: true,
        },
    })
}

/// Everything that `segments` say, on the timeline whose 0 is `zero` on the
/// clock. `None` for a clock that isn't known.
pub(super) fn read(
    files: &Files,
    base: &Path,
    segments: &[Segment],
    zero: Option<ClockTime>,
    id: u32,
    info: TrackInfo,
) -> Result<SubtitleTrack, Error> {
    let mut whole = SubtitleTrack {
        id,
        format: Format::WebVtt,
        header: Default::default(),
        info,
        cues: Vec::new(),
    };
    let mut start = Duration::ZERO;
    for segment in segments {
        let data = files.read(base, &segment.resource, segment.number, false)?;
        let (text, map) = split_map(&String::from_utf8_lossy(&data));
        if !text.trim_start_matches('\u{feff}').starts_with("WEBVTT") {
            return Err(Error::Demux(format!(
                "the segment {:?} is no WebVTT",
                segment.resource.uri
            )));
        }
        let part = SubtitleTrack::read(Format::WebVtt, text.as_bytes())?;
        if whole.header.is_empty() {
            whole.header = part.header;
        }
        let length = Duration::try_from_secs_f64(segment.length).unwrap_or_default();
        whole.cues.extend(placed(part.cues, map, zero, start, length));
        start = start.saturating_add(length);
    }
    whole.cues.sort_by_key(|cue| cue.start);
    // One that is still shown when the next segment starts is in both.
    let mut last: Vec<Cue> = Vec::new();
    whole.cues.retain(|cue| {
        last.retain(|other| other.start == cue.start);
        let is_new = !last.contains(cue);
        last.push(cue.clone());
        is_new
    });
    Ok(whole)
}

/// The cues of a segment that is at `start` in the playlist, on the timeline of
/// the stream.
fn placed(
    cues: Vec<Cue>,
    map: Option<Map>,
    zero: Option<ClockTime>,
    start: Duration,
    length: Duration,
) -> Vec<Cue> {
    let Some(first) = cues.first().map(|cue| cue.start) else {
        return cues;
    };
    // Without a map the times are those of the clock. But a transport stream
    // hardly ever starts at 0, and then programs that leave out the map count
    // from the start of the stream.
    let of_clock = zero.filter(|zero| !zero.starts_again).map(|zero| Map {
        local: Duration::ZERO,
        clock: ClockTime {
            time: Duration::ZERO,
            ..zero
        },
    });
    let shift = map.or(of_clock).zip(zero).map(|(map, zero)| map.clock.since(zero) - map.local.as_nanos() as i128);
    let moved = |time: Duration, shift: i128| {
        let nanos = (time.as_nanos() as i128 + shift).max(0);
        Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
    };
    let is_near = |shift: &i128| {
        let later = first.as_nanos() as i128 + shift - start.as_nanos() as i128;
        let most = MOST_APART.as_nanos() as i128;
        (-most..=most + length.as_nanos() as i128).contains(&later)
    };
    let shift = shift.filter(is_near).unwrap_or(0);
    let place = |cue: Cue| Cue {
        start: moved(cue.start, shift),
        ..cue
    };
    cues.into_iter().map(place).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECOND: Duration = Duration::from_secs(1);

    #[test]
    fn the_map_is_taken_out_of_the_head() {
        let (text, map) = split_map(
            "WEBVTT\r\nX-TIMESTAMP-MAP=LOCAL:00:00:02.500,MPEGTS:900000\r\n\r\n\
             00:01.000 --> 00:02.000\r\nX-TIMESTAMP-MAP=MPEGTS:1,LOCAL:00:00.000\r\n",
        );
        assert_eq!(
            text,
            "WEBVTT\r\n\r\n00:01.000 --> 00:02.000\r\nX-TIMESTAMP-MAP=MPEGTS:1,LOCAL:00:00.000\r\n"
        );
        let map = map.unwrap();
        assert_eq!((map.local, map.clock.time), (Duration::from_millis(2500), 10 * SECOND));
        for text in ["", "MPEGTS:1", "LOCAL:00:00.000", "MPEGTS:x,LOCAL:00:00.000", "MPEGTS:1,LOCAL:x"] {
            assert_eq!(read_map(text), None, "{text}");
        }
    }

    #[test]
    fn cues_are_put_where_the_map_says() {
        let clock = |seconds: u64| ClockTime {
            time: SECOND * seconds as u32,
            starts_again: true,
        };
        let start = |local: u64, map: Option<(u64, u64)>, zero: Option<u64>, segment: u64| {
            let cue = Cue {
                start: SECOND * local as u32,
                duration: Some(SECOND),
                data: Default::default(),
            };
            let map = map.map(|(local, time)| Map {
                local: SECOND * local as u32,
                clock: clock(time),
            });
            let at = SECOND * segment as u32;
            placed(vec![cue], map, zero.map(clock), at, 6 * SECOND)[0].start.as_secs()
        };
        assert_eq!(start(3, None, Some(10), 0), 3);
        assert_eq!(start(3, Some((0, 10)), Some(10), 0), 3);
        assert_eq!(start(3, Some((0, 12)), Some(10), 0), 5);
        // Every segment counts from its own start.
        assert_eq!(start(3, Some((0, 610)), Some(10), 600), 603);
        // All of them count from the time of day.
        assert_eq!(start(7203, Some((7200, 10)), Some(10), 0), 3);
        // A map that can't be true, and one for a clock that isn't known.
        assert_eq!(start(603, Some((0, 5000)), Some(10), 600), 603);
        assert_eq!(start(3, Some((0, 12)), None, 0), 3);
        // The clock started again in between: 2^33 ticks are 95443.7 s.
        assert_eq!(start(8, Some((0, 0)), Some(95441), 5), 10);

        // The clock of MP4 files is that of the cues, if they are not too far apart.
        let cue = |time| Cue {
            start: SECOND * time,
            duration: None,
            data: Default::default(),
        };
        let own = |time| ClockTime {
            time: SECOND * time,
            starts_again: false,
        };
        let start = |local, zero| placed(vec![cue(local)], None, Some(own(zero)), SECOND, SECOND)[0].start;
        assert_eq!((start(7, 5), start(1007, 1005), start(7, 1005)), (2 * SECOND, 2 * SECOND, 7 * SECOND));
    }
}
