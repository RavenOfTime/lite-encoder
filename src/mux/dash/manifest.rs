//! The text of a manifest: ISO/IEC 23009-1, clause 5. The names of its elements are those
//! of the standard.

use std::fmt::Write;
use std::time::{Duration, SystemTime};

use super::super::hls::codecs;
use super::{DashMuxer, Representation};
use crate::media::{Codec, Track, TrackKind};
use crate::mux::ts::nal::ParameterSets;

/// The name that a codec has in `codecs`. What the setup data of the MP4 file says is
/// there whatever form the track came in.
pub(super) fn codec_name(track: &Track, init: &[u8]) -> Option<String> {
    let record = |kind: &[u8; 4]| {
        let at = init.windows(4).position(|bytes| bytes == kind)?;
        init.get(at + 4..)
    };
    match track.codec {
        Codec::H264 => {
            let [profile, constraints, level] = *record(b"avcC")?.get(1..4)?.first_chunk()?;
            Some(format!("avc1.{profile:02x}{constraints:02x}{level:02x}"))
        }
        Codec::H265 => {
            let name = codecs::hevc_name(record(b"hvcC")?.get(1..13)?)?;
            Some(if record(b"hev1").is_some() { name.replace("hvc1", "hev1") } else { name })
        }
        Codec::Av1 => {
            let setup = record(b"av1C")?.get(..4)?.to_vec();
            codecs::codec_name(&Track { extra_data: setup, ..track.clone() }, None)
        }
        // VP Codec ISO Media File Format Binding: behind the version and the flags.
        Codec::Vp9 => {
            let [profile, level, depth] = *record(b"vpcC")?.get(4..7)?.first_chunk()?;
            Some(format!("vp09.{profile:02}.{level:02}.{:02}", depth >> 4))
        }
        _ => codecs::codec_name(track, None::<&ParameterSets>),
    }
}

/// A text as the value of an attribute, or between tags.
fn escaped(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            // XML has no way to write these at all.
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn seconds(time: Duration) -> String {
    format!("PT{}.{:03}S", time.as_secs(), time.subsec_millis())
}

/// A point in time as `2026-12-31T01:02:03Z`.
fn date(time: SystemTime) -> String {
    let seconds = time.duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default().as_secs();
    let (days, second) = (seconds / 86_400, seconds % 86_400);
    // The calendar repeats after 400 years, or 146097 days. Counted from a 1 March, leap
    // days are at the end of their years.
    let days = days + 719_468;
    let (era, day) = (days / 146_097, days % 146_097);
    let year = (day - day / 1460 + day / 36_524 - day / 146_096) / 365;
    let day = day - (365 * year + year / 4 - year / 100);
    let month = (5 * day + 2) / 153;
    let day_of_month = day - (153 * month + 2) / 5 + 1;
    let month = if month < 10 { month + 3 } else { month - 9 };
    let year = era * 400 + year + u64::from(month <= 2);
    let (hour, minute, second) = (second / 3600, second / 60 % 60, second % 60);
    format!("{year:04}-{month:02}-{day_of_month:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Pictures per second as a fraction, if it is one that films have.
fn frame_rate(own: &Representation) -> Option<String> {
    let span = own.last.checked_sub(own.first)?.as_secs_f64();
    if own.pictures < 2 || span <= 0.0 {
        return None;
    }
    let rate = (own.pictures - 1) as f64 / span;
    let whole = rate.round();
    let is_near = |other: f64| (rate / other - 1.0).abs() < 0.0002;
    if whole >= 1.0 && is_near(whole) {
        Some(format!("{whole}"))
    } else if whole >= 1.0 && is_near(whole / 1.001) {
        Some(format!("{}/1001", whole * 1000.0))
    } else {
        None
    }
}

/// How long the segments are that are listed at the same time, or all there were.
fn end(own: &Representation) -> Duration {
    let last = own.segments.back().map_or(0, |segment| segment.start + segment.length);
    let nanos = u128::from(last) * 1_000_000_000 / u128::from(own.scale.max(1));
    let end = Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX));
    end.saturating_sub(own.muxer.pre_skip())
}

fn longest(own: &Representation) -> Duration {
    let ticks = own.segments.iter().map(|segment| segment.length).max().unwrap_or(0);
    Duration::from_secs_f64(ticks as f64 / f64::from(own.scale.max(1)))
}

/// The whole manifest. It says that there is more to come until it `is_over`.
pub(super) fn text(muxer: &DashMuxer, is_over: bool) -> String {
    let mut out = String::from("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n");
    let tracks = || muxer.sets.iter().flat_map(|(_, tracks)| tracks).map(|&i| &muxer.tracks[i]);
    let longest = tracks().map(longest).max().unwrap_or_default();
    let profile = if muxer.options.is_single_file { "full" } else { "isoff-live" };
    // Writing to a string can't fail.
    let _ = write!(
        out,
        "<MPD xmlns=\"urn:mpeg:dash:schema:mpd:2011\" profiles=\"urn:mpeg:dash:profile:{profile}:2011\""
    );
    if is_over {
        let end = tracks().map(end).max().unwrap_or_default();
        let _ = write!(out, " type=\"static\" mediaPresentationDuration=\"{}\"", seconds(end));
    } else {
        let _ = write!(
            out,
            " type=\"dynamic\" minimumUpdatePeriod=\"{}\" availabilityStartTime=\"{}\" \
             publishTime=\"{}\"",
            seconds(muxer.options.target),
            date(muxer.started),
            date(SystemTime::now())
        );
        if let Some(window) = muxer.options.window {
            let count = u32::try_from(window).unwrap_or(u32::MAX);
            let shown = seconds(longest.saturating_mul(count));
            let _ = write!(out, " timeShiftBufferDepth=\"{shown}\"");
        }
    }
    let longest = seconds(longest);
    let _ = writeln!(out, " maxSegmentDuration=\"{longest}\" minBufferTime=\"{longest}\">");
    if let Some(title) = muxer.about.tags.get("title") {
        let _ = writeln!(out, "  <ProgramInformation><Title>{}</Title></ProgramInformation>", escaped(title));
    }
    out.push_str("  <Period id=\"0\" start=\"PT0.000S\">\n");
    for (id, tracks) in &muxer.sets {
        let first = &muxer.tracks[tracks[0]];
        let kind = if first.track.codec.is_video() { "video" } else { "audio" };
        let _ = write!(
            out,
            "    <AdaptationSet id=\"{id}\" contentType=\"{kind}\" segmentAlignment=\"true\" \
             startWithSAP=\"1\""
        );
        let about = muxer.about.tracks.get(tracks[0]);
        if let Some(language) = about.and_then(|about| about.language.as_ref()) {
            let _ = write!(out, " lang=\"{}\"", escaped(language));
        }
        out.push_str(">\n");
        for &index in tracks {
            representation(&mut out, muxer, index, kind);
        }
        out.push_str("    </AdaptationSet>\n");
    }
    out.push_str("  </Period>\n</MPD>\n");
    out
}

fn representation(out: &mut String, muxer: &DashMuxer, index: usize, kind: &str) {
    let own = &muxer.tracks[index];
    let _ = write!(out, "      <Representation id=\"{index}\" mimeType=\"{kind}/mp4\"");
    if let Some(codec) = &own.codec {
        let _ = write!(out, " codecs=\"{codec}\"");
    }
    let _ = write!(out, " bandwidth=\"{}\"", own.playlist.peak_bandwidth().max(1));
    match own.track.kind {
        TrackKind::Video { width, height, display } => {
            let _ = write!(out, " width=\"{width}\" height=\"{height}\"");
            let aspect = display.pixel_aspect;
            let _ = write!(out, " sar=\"{}:{}\"", aspect.width(), aspect.height());
            if let Some(rate) = frame_rate(own) {
                let _ = write!(out, " frameRate=\"{rate}\"");
            }
            out.push_str(">\n");
        }
        TrackKind::Audio { sample_rate, channels } => {
            let _ = writeln!(out, " audioSamplingRate=\"{sample_rate}\">");
            // Table 8 of ISO/IEC 23001-8: 7 is for 7.1, and the others are how many there are.
            let layout = if channels == 8 { 7 } else { channels };
            let _ = writeln!(
                out,
                "        <AudioChannelConfiguration \
                 schemeIdUri=\"urn:mpeg:dash:23003:3:audio_channel_configuration:2011\" \
                 value=\"{layout}\"/>"
            );
        }
    }
    let first = own.removed + 1;
    let options = &muxer.options;
    if options.is_single_file {
        let _ = write!(
            out,
            "        <BaseURL>{}</BaseURL>\n        <SegmentList timescale=\"{}\" startNumber=\"{first}\">\n",
            escaped(&own.init_name),
            own.scale
        );
        let _ = writeln!(out, "          <Initialization range=\"0-{}\"/>", own.init_bytes.saturating_sub(1));
        timeline(out, own);
        for segment in &own.segments {
            let last = segment.offset + segment.bytes - 1;
            let _ = writeln!(out, "          <SegmentURL mediaRange=\"{}-{last}\"/>", segment.offset);
        }
        out.push_str("        </SegmentList>\n");
    } else {
        // `$ext$` is a word of ffmpeg's that players don't know.
        let name = |pattern: &str| escaped(&pattern.replace("$ext$", "m4s"));
        let _ = write!(
            out,
            "        <SegmentTemplate timescale=\"{}\" initialization=\"{}\" media=\"{}\" \
             startNumber=\"{first}\"",
            own.scale,
            name(&options.init_name),
            name(&options.media_name)
        );
        if options.has_timeline {
            out.push_str(">\n");
            timeline(out, own);
            out.push_str("        </SegmentTemplate>\n");
        } else {
            let ticks = options.target.as_secs_f64() * f64::from(own.scale);
            let _ = writeln!(out, " duration=\"{}\"/>", ticks.round() as u64);
        }
    }
    out.push_str("      </Representation>\n");
}

/// When each segment starts and how long it is, with one line for several of the same
/// length.
fn timeline(out: &mut String, own: &Representation) {
    out.push_str("          <SegmentTimeline>\n");
    let mut expected = None;
    let mut segments = own.segments.iter().peekable();
    while let Some(segment) = segments.next() {
        let mut next = segment.start + segment.length;
        let mut repeats = 0;
        while segments.next_if(|other| (other.start, other.length) == (next, segment.length)).is_some() {
            repeats += 1;
            next += segment.length;
        }
        out.push_str("            <S");
        if expected != Some(segment.start) {
            let _ = write!(out, " t=\"{}\"", segment.start);
        }
        let _ = write!(out, " d=\"{}\"", segment.length);
        if repeats > 0 {
            let _ = write!(out, " r=\"{repeats}\"");
        }
        out.push_str("/>\n");
        expected = Some(next);
    }
    out.push_str("          </SegmentTimeline>\n");
}

/// A master playlist for the same segments: RFC 8216, 4.3.4. Each track is a playlist of
/// its own, and the sound goes with every one of the pictures.
pub(super) fn master(muxer: &DashMuxer) -> String {
    let mut out = String::from("#EXTM3U\n#EXT-X-VERSION:6\n");
    let is_picture = |own: &&(usize, &Representation)| own.1.track.codec.is_video();
    let there = muxer.tracks.iter().enumerate().filter(|(_, own)| !own.segments.is_empty());
    let (pictures, sound): (Vec<_>, Vec<_>) = there.partition(|own| is_picture(&own));
    let peak = |own: &Representation| own.playlist.peak_bandwidth();
    if !pictures.is_empty() {
        for (number, (index, _)) in sound.iter().enumerate() {
            let about = muxer.about.tracks.get(*index);
            let language = about.and_then(|about| about.language.as_ref());
            let _ = write!(
                out,
                "#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"sound\",NAME=\"audio_{index}\",DEFAULT={}",
                if number == 0 { "YES" } else { "NO" }
            );
            if let Some(language) = language.filter(|language| !language.contains(['"', '\n'])) {
                let _ = write!(out, ",LANGUAGE=\"{language}\"");
            }
            let _ = writeln!(out, ",URI=\"media_{index}.m3u8\"");
        }
    }
    let loudest = sound.iter().map(|(_, own)| peak(own)).max().unwrap_or(0);
    for (index, own) in if pictures.is_empty() { &sound } else { &pictures } {
        let with = if pictures.is_empty() { 0 } else { loudest };
        let _ = write!(out, "#EXT-X-STREAM-INF:BANDWIDTH={}", (peak(own) + with).max(1));
        let others = sound.iter().filter(|_| !pictures.is_empty()).map(|(_, own)| *own);
        let mut names: Vec<&str> = Vec::new();
        for own in std::iter::once(*own).chain(others) {
            names.extend(own.codec.as_deref().filter(|name| !names.contains(name)));
        }
        if !names.is_empty() {
            let _ = write!(out, ",CODECS=\"{}\"", names.join(","));
        }
        if let TrackKind::Video { width, height, .. } = own.track.kind {
            let _ = write!(out, ",RESOLUTION={width}x{height}");
            if !sound.is_empty() {
                out.push_str(",AUDIO=\"sound\"");
            }
        }
        let _ = writeln!(out, "\nmedia_{index}.m3u8");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_and_times() {
        let at = |seconds| date(SystemTime::UNIX_EPOCH + Duration::from_secs(seconds));
        assert_eq!(at(0), "1970-01-01T00:00:00Z");
        assert_eq!(at(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(at(1_798_722_123), "2026-12-31T13:02:03Z");
        assert_eq!(at(4_107_542_399), "2100-02-28T23:59:59Z");
        assert_eq!(at(4_107_542_400), "2100-03-01T00:00:00Z");
        assert_eq!(seconds(Duration::from_millis(61_040)), "PT61.040S");
        assert_eq!(escaped("a<b & \"c\"\n"), "a&lt;b &amp; &quot;c&quot; ");
    }
}
