//! The media playlist: RFC 8216, section 4.

use std::collections::VecDeque;
use std::fmt::Write;

use super::{HlsOptions, PlaylistKind};

/// Microseconds in a second.
const SECOND: u64 = 1_000_000;

/// A segment that is complete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::mux) struct Segment {
    pub(in crate::mux) name: String,
    /// The file with the setup data that it needs, if it is one of its own.
    pub(in crate::mux) init: Option<String>,
    pub(in crate::mux) micros: u64,
    pub(in crate::mux) bytes: u64,
    /// It has other setup data than the one before.
    pub(in crate::mux) is_discontinuous: bool,
    /// All its pictures can be decoded without another segment.
    pub(in crate::mux) is_independent: bool,
}

/// A file that a player may still ask for until the stream has come to a
/// certain time, in microseconds.
struct Retired {
    name: String,
    until: u64,
}

pub(in crate::mux) struct Playlist {
    kind: PlaylistKind,
    /// Where the key is that the segments are encrypted with.
    key_uri: Option<String>,
    base_url: String,
    /// The number of the first segment there was.
    first: u64,
    /// The length that segments are meant to have.
    target: u64,
    listed: VecDeque<Segment>,
    /// How many segments, and how many discontinuities, came before those
    /// that are listed.
    removed: u64,
    removed_discontinuities: u64,
    retired: Vec<Retired>,
    /// The longest segment, and the longest playlist so far.
    longest: u64,
    longest_list: u64,
    is_independent: bool,
    /// The length and the bytes of every segment there was.
    sizes: Vec<(u64, u64)>,
    total: u64,
}

fn length<'a>(segments: impl IntoIterator<Item = &'a Segment>) -> u64 {
    segments.into_iter().map(|segment| segment.micros).sum()
}

impl Playlist {
    pub(in crate::mux) fn new(options: &HlsOptions, key_uri: Option<String>) -> Self {
        Playlist {
            kind: options.kind,
            key_uri,
            base_url: options.names.base_url.clone(),
            first: options.names.first,
            target: u64::try_from(options.target.as_micros()).unwrap_or(u64::MAX / 8),
            listed: VecDeque::new(),
            removed: 0,
            removed_discontinuities: 0,
            retired: Vec::new(),
            longest: 0,
            longest_list: 0,
            is_independent: true,
            sizes: Vec::new(),
            total: 0,
        }
    }

    /// `EXT-X-TARGETDURATION`. No segment is longer. It is not meant to change
    /// while players read a playlist again and again, so there it is at least
    /// what the caller asked for, and rises only for a longer segment.
    fn target_seconds(&self) -> u64 {
        let asked = if self.kind == PlaylistKind::OnDemand { 0 } else { self.target };
        self.longest.max(asked).div_ceil(SECOND).max(1)
    }

    /// List a segment. Returns the files that nobody needs any more.
    pub(in crate::mux) fn add(&mut self, segment: Segment) -> Vec<String> {
        self.longest = self.longest.max(segment.micros);
        self.is_independent &= segment.is_independent;
        self.sizes.push((segment.micros, segment.bytes));
        self.total += segment.micros;
        self.listed.push_back(segment);

        let PlaylistKind::Live { segments, delete } = self.kind else {
            return Vec::new();
        };
        let least = 3 * self.target_seconds() * SECOND;
        while self.listed.len() > segments.max(1)
            && length(self.listed.iter().skip(1)) >= least
        {
            let Some(old) = self.listed.pop_front() else {
                break;
            };
            self.removed += 1;
            // The tag goes with its segment.
            self.removed_discontinuities += u64::from(old.is_discontinuous);
            if delete {
                let until = self.total + old.micros + self.longest_list;
                let next = self.listed.front().and_then(|next| next.init.as_ref());
                if let Some(init) = old.init.filter(|init| next != Some(init)) {
                    self.retired.push(Retired { name: init, until });
                }
                self.retired.push(Retired {
                    name: old.name,
                    until,
                });
            }
        }
        self.longest_list = self.longest_list.max(length(&self.listed));
        let now = self.total;
        let old = self.retired.extract_if(.., |retired| retired.until <= now);
        old.map(|retired| retired.name).collect()
    }

    /// The playlist. No segments will follow if it `is_over`.
    pub(in crate::mux) fn text(&self, is_over: bool) -> String {
        let has_init = self.listed.iter().any(|segment| segment.init.is_some());
        let mut out = String::from("#EXTM3U\n");
        // Writing to a string can't fail.
        let mut line = |text: std::fmt::Arguments| {
            let _ = writeln!(out, "{text}");
        };
        // Section 7: lengths with a fraction need version 3, `EXT-X-MAP` for
        // more than lists of key pictures version 6.
        line(format_args!("#EXT-X-VERSION:{}", if has_init { 6 } else { 3 }));
        line(format_args!("#EXT-X-TARGETDURATION:{}", self.target_seconds()));
        line(format_args!("#EXT-X-MEDIA-SEQUENCE:{}", self.first + self.removed));
        if self.removed_discontinuities > 0 {
            line(format_args!("#EXT-X-DISCONTINUITY-SEQUENCE:{}", self.removed_discontinuities));
        }
        match self.kind {
            PlaylistKind::OnDemand => line(format_args!("#EXT-X-PLAYLIST-TYPE:VOD")),
            PlaylistKind::Event => line(format_args!("#EXT-X-PLAYLIST-TYPE:EVENT")),
            PlaylistKind::Live { .. } => {}
        }
        if self.is_independent && !self.listed.is_empty() {
            line(format_args!("#EXT-X-INDEPENDENT-SEGMENTS"));
        }
        let mut init = None;
        let mut has_key = false;
        for segment in &self.listed {
            if segment.is_discontinuous {
                line(format_args!("#EXT-X-DISCONTINUITY"));
            }
            if segment.init != init {
                // A key goes for the setup data behind it as well, and that
                // is not encrypted.
                if std::mem::take(&mut has_key) {
                    line(format_args!("#EXT-X-KEY:METHOD=NONE"));
                }
                init.clone_from(&segment.init);
                if let Some(name) = &init {
                    line(format_args!("#EXT-X-MAP:URI=\"{name}\""));
                }
            }
            if let Some(uri) = self.key_uri.as_ref().filter(|_| !has_key) {
                line(format_args!("#EXT-X-KEY:METHOD=AES-128,URI=\"{uri}\""));
                has_key = true;
            }
            let (seconds, rest) = (segment.micros / SECOND, segment.micros % SECOND);
            line(format_args!("#EXTINF:{seconds}.{rest:06},"));
            if self.base_url.is_empty() {
                line(format_args!("{}", segment.name));
            } else {
                let name = segment.name.rsplit('/').next().unwrap_or_default();
                line(format_args!("{}{name}", self.base_url));
            }
        }
        if is_over {
            line(format_args!("#EXT-X-ENDLIST"));
        }
        out
    }

    pub(in crate::mux) fn bytes(&self) -> u64 {
        self.sizes.iter().map(|&(_, bytes)| bytes).sum()
    }

    pub(in crate::mux) fn average_bandwidth(&self) -> u64 {
        bandwidth(self.total, self.bytes())
    }

    /// The peak segment bit rate of section 4.3.4.2: the largest one of any
    /// segments in a row that last between half and one and a half times the
    /// target duration.
    pub(in crate::mux) fn peak_bandwidth(&self) -> u64 {
        let target = self.target_seconds() * SECOND;
        let mut peak = 0;
        for from in 0..self.sizes.len() {
            let (mut micros, mut bytes) = (0, 0);
            for &(length, size) in &self.sizes[from..] {
                micros += length;
                bytes += size;
                if micros * 2 > target * 3 {
                    break;
                }
                if micros * 2 >= target {
                    peak = peak.max(bandwidth(micros, bytes));
                }
            }
        }
        // All of it may be too short for that.
        peak.max(self.average_bandwidth())
    }
}

/// Bits per second, rounded up.
fn bandwidth(micros: u64, bytes: u64) -> u64 {
    let bits = u128::from(bytes) * 8 * u128::from(SECOND);
    u64::try_from(bits.div_ceil(u128::from(micros.max(1)))).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(number: u64, millis: u64) -> Segment {
        Segment {
            name: format!("{number}.ts"),
            init: None,
            micros: millis * 1000,
            bytes: 1000,
            is_discontinuous: false,
            is_independent: true,
        }
    }

    fn playlist(kind: PlaylistKind) -> Playlist {
        Playlist::new(&HlsOptions { kind, ..Default::default() }, None)
    }

    #[test]
    fn on_demand() {
        let mut list = playlist(PlaylistKind::OnDemand);
        for (i, millis) in [6000, 6006, 2041].into_iter().enumerate() {
            assert!(list.add(segment(i as u64, millis)).is_empty());
        }
        let expected = "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:7\n\
            #EXT-X-MEDIA-SEQUENCE:0\n#EXT-X-PLAYLIST-TYPE:VOD\n#EXT-X-INDEPENDENT-SEGMENTS\n\
            #EXTINF:6.000000,\n0.ts\n#EXTINF:6.006000,\n1.ts\n#EXTINF:2.041000,\n2.ts\n\
            #EXT-X-ENDLIST\n";
        assert_eq!(list.text(true), expected);
        assert_eq!(list.bytes(), 3000);
        assert_eq!(list.average_bandwidth(), (24_000_000u64).div_ceil(14_047));
        // The last two: the last one alone is less than half the target, and
        // the first two are more than one and a half times.
        assert_eq!(list.peak_bandwidth(), 16_000_000u64.div_ceil(8047));
    }

    #[test]
    fn the_peak_is_that_of_several_short_ones() {
        let mut list = playlist(PlaylistKind::Event);
        for (millis, bytes) in [(1000, 9000), (1000, 100), (1000, 900), (1000, 8000), (2000, 0)] {
            let mut segment = segment(0, millis);
            segment.bytes = bytes;
            list.add(segment);
        }
        // Three to nine seconds: the first four.
        assert_eq!(list.peak_bandwidth(), 18_000 * 8 / 4);
    }

    #[test]
    fn a_live_playlist_moves_on() {
        let kind = PlaylistKind::Live {
            segments: 4,
            delete: true,
        };
        let mut list = playlist(kind);
        let mut gone = Vec::new();
        for i in 0..20 {
            let mut segment = segment(i, 6000);
            segment.is_discontinuous = i == 2;
            segment.init = Some(if i < 2 { "a.mp4" } else { "b.mp4" }.into());
            for name in list.add(segment) {
                gone.push((i, name));
            }
            let text = list.text(false);
            let first = i.saturating_sub(3);
            assert!(text.contains(&format!("#EXT-X-MEDIA-SEQUENCE:{first}\n")), "{text}");
            assert_eq!(text.matches("#EXTINF").count() as u64, i - first + 1);
            assert_eq!(text.contains("#EXT-X-DISCONTINUITY\n"), (2..=5).contains(&i));
            assert_eq!(text.contains("#EXT-X-DISCONTINUITY-SEQUENCE:1\n"), i > 5);
            assert_eq!(text.matches("#EXT-X-MAP").count(), if (2..=4).contains(&i) { 2 } else { 1 });
            assert!(text.contains("#EXT-X-VERSION:6\n") && !text.contains("PLAYLIST-TYPE"));
            assert!(!text.contains("#EXT-X-ENDLIST"));
        }
        // Segment 0 leaves the list when 4 is there. It may be asked for by
        // someone who has the list from before, which lasts 24 seconds, and
        // then be loaded: 5 segments later.
        assert_eq!(gone[0], (9, "0.ts".into()));
        assert_eq!(gone[1..3], [(10, "a.mp4".into()), (10, "1.ts".into())]);
        assert_eq!(gone.last(), Some(&(19, "10.ts".into())));
        assert_eq!(gone.len(), 12);
    }

    #[test]
    fn setup_data_is_not_encrypted() {
        let mut list = playlist(PlaylistKind::Event);
        list.key_uri = Some("k".into());
        for (i, init) in ["a", "a", "b"].into_iter().enumerate() {
            let mut segment = segment(i as u64, 6000);
            segment.init = Some(init.into());
            list.add(segment);
        }
        let text = list.text(false);
        let tags: Vec<&str> =
            text.lines().filter(|line| line.contains("MAP") || line.contains("KEY")).collect();
        let key = "#EXT-X-KEY:METHOD=AES-128,URI=\"k\"";
        let none = "#EXT-X-KEY:METHOD=NONE";
        let expected =
            ["#EXT-X-MAP:URI=\"a\"", key, none, "#EXT-X-MAP:URI=\"b\"", key];
        assert_eq!(tags, expected);
    }

    #[test]
    fn a_live_playlist_is_never_too_short() {
        let kind = PlaylistKind::Live {
            segments: 2,
            delete: false,
        };
        let mut list = playlist(kind);
        for i in 0..20 {
            assert!(list.add(segment(i, 2000)).is_empty());
        }
        // Three times six seconds.
        assert_eq!(list.text(false).matches("#EXTINF").count(), 9);
        assert!(list.text(false).contains("#EXT-X-MEDIA-SEQUENCE:11\n"));
    }
}
