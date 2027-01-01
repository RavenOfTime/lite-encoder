//! HTTP Live Streaming (RFC 8216): a media playlist (`.m3u8`) and the media
//! segments it lists, as files next to it.
//!
//! [`HlsMuxer`] cuts the stream at key pictures and never changes a picture
//! or a frame of sound. Each segment is a file of its own: a piece of an MPEG
//! transport stream, or of a fragmented MP4 file, whose setup data is in one
//! more file then. For several renditions of the same programme, write one
//! playlist for each and list them with [`write_master_playlist`].

pub(crate) mod aes;
pub(in crate::mux) mod codecs;
mod master;
pub(in crate::mux) mod package;
pub(in crate::mux) mod playlist;

pub use master::{master_playlist, write_master_playlist, Variant};

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::demux::images::NamePattern;
use crate::media::{Packet, Rotation, Track, TrackKind};
use crate::Error;

use super::ts::timing::{Interleaver, Unit, CLOCK};
use super::Muxer;
use aes::Encryptor;
use package::Packager;
use playlist::{Playlist, Segment};

/// What the segments are.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SegmentFormat {
    /// MPEG transport streams (`.ts`), which every player knows: H.264 or
    /// H.265 with AAC, MP3, MP2 or Opus.
    #[default]
    Ts,
    /// Fragmented MP4 (`.m4s`), for whatever [`FragmentedMp4Muxer`] writes.
    /// Most players want H.265 this way.
    ///
    /// [`FragmentedMp4Muxer`]: super::FragmentedMp4Muxer
    Mp4,
}

/// Which segments the playlist lists, and when it is written.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PlaylistKind {
    /// All of them, once all are there.
    #[default]
    OnDemand,
    /// All so far, after each one.
    Event,
    /// The last ones, after each one.
    Live {
        /// How many it lists. There are more when these don't last three
        /// times the target duration, which a playlist never may fall below
        /// (RFC 8216, 6.2.2).
        segments: usize,
        /// Delete the files of older ones as soon as no player can need them:
        /// once a segment was off the playlist for as long as itself and the
        /// longest playlist that listed it. Those that are not that old at the
        /// end stay.
        delete: bool,
    },
}

/// Encrypts the segments with `METHOD=AES-128`: whole files, each in CBC mode
/// starting from its number in the playlist. This keeps out who has the
/// segments but not the key, as long as they can't time this program: see
/// `aes.rs`. The setup data of MP4 segments stays readable.
#[derive(Clone, PartialEq, Eq)]
pub struct HlsKey {
    /// It should be random, and used for one stream only.
    pub key: [u8; 16],
    /// Where players get the key from. `None` writes it next to the playlist,
    /// as `NAME.key`: good for trying things out, but whoever can get the
    /// segments can get that too.
    pub uri: Option<String>,
}

impl std::fmt::Debug for HlsKey {
    /// Without the key, which has no place in a log.
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.debug_struct("HlsKey").field("uri", &self.uri).finish_non_exhaustive()
    }
}

/// How [`HlsMuxer`] writes.
#[derive(Debug, Clone)]
pub struct HlsOptions {
    /// A segment ends in front of the first key picture that comes this long
    /// after its start, or later. Without pictures, it ends at the first frame
    /// of sound that does.
    pub target: Duration,
    pub format: SegmentFormat,
    pub kind: PlaylistKind,
    /// `None` leaves the segments readable for everyone.
    pub key: Option<HlsKey>,
    pub names: SegmentNames,
}

/// What the segments are called.
#[derive(Debug, Clone, Default)]
pub struct SegmentNames {
    /// The files, as seen from the playlist's folder, with `%d` or `%05d` for
    /// the number. Their folder has to exist. `None` is for `NAME-00000.ts`
    /// next to `NAME.m3u8`.
    pub files: Option<NamePattern>,
    /// Stands in front of the bare name of a segment in the playlist, for those
    /// that players get from elsewhere.
    pub base_url: String,
    /// The number of the first one.
    pub first: u64,
}

impl Default for HlsOptions {
    fn default() -> Self {
        HlsOptions {
            target: Duration::from_secs(6),
            format: SegmentFormat::default(),
            kind: PlaylistKind::default(),
            key: None,
            names: SegmentNames::default(),
        }
    }
}

/// What a master playlist says about a media playlist.
#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    /// The bit rate of the segments in the worst case: over any that follow
    /// each other and together last half to one and a half times the target
    /// duration.
    pub peak_bandwidth: u64,
    /// The bit rate over all segments.
    pub average_bandwidth: u64,
    /// The codecs as RFC 6381 names them, if all of them have a name there.
    pub codecs: Option<String>,
    /// The size that the pictures are shown at.
    pub resolution: Option<(u32, u32)>,
    /// Pictures per second, on average.
    pub frame_rate: Option<f64>,
    /// How many bytes all segments have.
    pub bytes: u64,
}

/// Key pictures may be this much too early for the target, in ticks: 2 ms.
/// Times that were rounded to milliseconds often are, by less.
const TOLERANCE: i64 = CLOCK / 500;

/// The segment that is being written.
struct Open {
    segment: Segment,
    file: BufWriter<File>,
    path: PathBuf,
    encryptor: Option<Encryptor>,
    /// When it starts, in ticks: when its first picture is shown.
    start: i64,
    has_picture: bool,
}

impl Open {
    fn write(&mut self, data: &mut Vec<u8>) -> Result<(), Error> {
        if let Some(encryptor) = &mut self.encryptor {
            let mut coded = Vec::new();
            encryptor.push(data, &mut coded);
            *data = coded;
        }
        self.write_out(data)
    }

    /// Write what is left, and close the file.
    fn finish(mut self) -> Result<Segment, Error> {
        if let Some(encryptor) = self.encryptor.take() {
            let mut coded = Vec::new();
            encryptor.finish(&mut coded);
            self.write_out(&mut coded)?;
        }
        self.file.flush().map_err(|error| failed("write", &self.path, &error))?;
        Ok(self.segment)
    }

    fn write_out(&mut self, data: &mut Vec<u8>) -> Result<(), Error> {
        self.file.write_all(data).map_err(|error| failed("write", &self.path, &error))?;
        self.segment.bytes += data.len() as u64;
        data.clear();
        Ok(())
    }
}

/// Counts pictures, for the frame rate.
#[derive(Default)]
struct Pictures {
    count: u64,
    first: i64,
    last: i64,
}

/// Writes a media playlist and its segments. See the [module
/// documentation](self).
pub struct HlsMuxer {
    path: PathBuf,
    /// The start of the names of all other files.
    stem: String,
    options: HlsOptions,
    interleaver: Interleaver,
    packager: Packager,
    /// The track that segments start at: the pictures, or the first sound.
    lead: usize,
    playlist: Playlist,
    open: Option<Open>,
    segments: u64,
    /// When the leading track's last packet starts, and when what came so far
    /// ends, both in ticks.
    lead_time: i64,
    end: i64,
    pictures: Pictures,
    buffer: Vec<u8>,
}

impl HlsMuxer {
    /// Start a playlist at `path`, whose folder has to exist. The segments
    /// are written next to it, and are named after it: `NAME-00000.ts` and so
    /// on for `NAME.m3u8`, unless [`HlsOptions::names`] says otherwise. Files of
    /// that name are written over.
    ///
    /// Fails when the segments can't hold one of the tracks, and for more
    /// than one track of pictures: that is what several playlists are for.
    pub fn create(
        path: impl AsRef<Path>,
        tracks: Vec<Track>,
        options: HlsOptions,
    ) -> Result<Self, Error> {
        let path = path.as_ref().to_path_buf();
        let name = path.file_name().ok_or_else(|| {
            Error::Mux(format!("{} is not a name for a playlist", path.display()))
        })?;
        let stem = safe_stem(&name.to_string_lossy());
        let is_picture = |track: &&Track| track.codec.is_video();
        if tracks.iter().filter(is_picture).count() > 1 {
            return Err(Error::Mux(
                "an HLS playlist has one video track; write one playlist for each".into(),
            ));
        }
        if options.names.files.as_ref().is_some_and(|names| !names.is_numbered()) {
            return Err(Error::Mux(
                "the name of the segments needs a `%d` for their number, as in part%03d.ts".into(),
            ));
        }
        if options.names.base_url.chars().any(char::is_control) {
            return Err(Error::Mux("a URL has no control characters".into()));
        }
        let lead = tracks.iter().position(|track| track.codec.is_video()).unwrap_or(0);
        let packager = Packager::new(options.format, tracks.clone(), &stem)?;
        let key_uri = match &options.key {
            None => None,
            Some(HlsKey { uri: Some(uri), .. }) => {
                if uri.is_empty() || uri.chars().any(|c| c == '"' || c.is_control()) {
                    return Err(Error::Mux(format!("{uri:?} can't be the URI of a key")));
                }
                Some(uri.clone())
            }
            Some(HlsKey { key, uri: None }) => {
                let name = format!("{stem}.key");
                replace_file(&path.with_file_name(&name), key)?;
                Some(name)
            }
        };
        Ok(HlsMuxer {
            path,
            stem,
            playlist: Playlist::new(&options, key_uri),
            segments: options.names.first,
            options,
            interleaver: Interleaver::new(tracks),
            packager,
            lead,
            open: None,
            lead_time: i64::MIN,
            end: i64::MIN,
            pictures: Pictures::default(),
            buffer: Vec::new(),
        })
    }

    /// Add a packet, and write what can be written by now. The packets of a
    /// track come in decode order, and those of different tracks less than ten
    /// seconds apart.
    pub fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        self.write_last_packet(pkt, 0)
    }

    /// Add the last packet of a sound track that ends with `padding` samples
    /// per channel which are not meant to be heard. Only Opus in transport
    /// streams has a place to say so; otherwise this is
    /// [`Self::write_packet`].
    pub fn write_last_packet(&mut self, pkt: &Packet, padding: u32) -> Result<(), Error> {
        self.interleaver.push(pkt, padding)?;
        self.send(false)
    }

    fn send(&mut self, is_over: bool) -> Result<(), Error> {
        while let Some(unit) = self.interleaver.pop(is_over)? {
            self.write_unit(unit)?;
        }
        Ok(())
    }

    fn write_unit(&mut self, mut unit: Unit) -> Result<(), Error> {
        let is_lead = unit.track == self.lead;
        let is_picture = self.interleaver.tracks()[unit.track].codec.is_video();
        // All sound can start a segment.
        let is_key = is_lead && (unit.packet.keyframe || !is_picture);
        let change = self.packager.look_at(&mut unit)?;

        let is_due = match &self.open {
            None => true,
            Some(open) => {
                let is_long = |start: i64| {
                    let target = i64::try_from(self.options.target.as_nanos() * 9 / 100_000);
                    start - open.start >= target.unwrap_or(i64::MAX) - TOLERANCE
                };
                if is_key {
                    change.is_new_setup || is_long(unit.first_shown)
                } else {
                    // The pictures have ended before the sound did, or have a
                    // very long pause.
                    !is_lead && is_long(unit.pts) && is_long(open.start + unit.pts - self.lead_time)
                }
            }
        };
        if is_due {
            self.start_segment(&unit, is_key, change)?;
        }
        if is_lead {
            self.lead_time = unit.pts;
        }
        if is_picture {
            if self.pictures.count == 0 {
                self.pictures.first = unit.pts;
            }
            self.pictures.count += 1;
            self.pictures.last = self.pictures.last.max(unit.pts);
        }
        self.end = self.end.max(unit.end);

        if let Some(open) = &mut self.open {
            if is_lead && !open.has_picture {
                // Sound may come a little before the first picture.
                if self.segments == self.options.names.first + 1 && unit.first_shown - open.start < CLOCK / 2 {
                    open.start = unit.first_shown;
                }
                open.has_picture = true;
                open.segment.is_independent &= is_key && change.is_independent;
            }
        }
        self.packager.write(&unit, &mut self.buffer)?;
        self.write_buffer()
    }

    fn write_buffer(&mut self) -> Result<(), Error> {
        match &mut self.open {
            Some(open) if !self.buffer.is_empty() => open.write(&mut self.buffer),
            _ => Ok(()),
        }
    }

    /// End the open segment, and start one with `unit`.
    fn start_segment(&mut self, unit: &Unit, is_key: bool, change: Change) -> Result<(), Error> {
        if self.open.is_some() {
            // A picture that ends the one before says how long its last one
            // is shown.
            let is_picture = self.interleaver.tracks()[unit.track].codec.is_video();
            let has_picture = self.open.as_ref().is_some_and(|open| open.has_picture);
            let is_next = is_key && is_picture && has_picture && !change.is_new_setup;
            let next = is_next.then_some(unit);
            self.packager.end_segment(next, &mut self.buffer)?;
            self.end_segment(unit.first_shown)?;
            if change.is_new_setup {
                self.packager.start_anew()?;
            }
        }
        let number = self.segments;
        self.segments += 1;
        let name = match &self.options.names.files {
            Some(names) => {
                let number = u32::try_from(number).unwrap_or(u32::MAX);
                names.path(number).to_string_lossy().into_owned()
            }
            None => format!("{}-{number:05}.{}", self.stem, self.packager.extension()),
        };
        let path = self.path.with_file_name(&name);
        let file = File::create(&path).map_err(|error| failed("create", &path, &error))?;
        self.open = Some(Open {
            segment: Segment {
                name,
                init: self.packager.init_name().map(str::to_owned),
                micros: 0,
                bytes: 0,
                is_discontinuous: change.is_new_setup && number > self.options.names.first,
                is_independent: true,
            },
            file: BufWriter::with_capacity(1 << 17, file),
            path,
            // Section 5.2: without an `IV`, it is the segment's number.
            encryptor: self
                .options
                .key
                .as_ref()
                .map(|key| Encryptor::new(&key.key, &u128::from(number).to_be_bytes())),
            start: unit.first_shown,
            has_picture: false,
        });
        Ok(())
    }

    /// Close the open segment, which ends at `end`, and list it.
    fn end_segment(&mut self, end: i64) -> Result<(), Error> {
        self.write_buffer()?;
        if let Some((name, data)) = self.packager.take_init() {
            replace_file(&self.path.with_file_name(name), &data)?;
        }
        let Some(mut open) = self.open.take() else {
            return Ok(());
        };
        // Each time is rounded on its own, so that the lengths add up.
        open.segment.micros = micros(end).saturating_sub(micros(open.start)).max(0) as u64;
        let old = self.playlist.add(open.finish()?);
        if self.options.kind != PlaylistKind::OnDemand {
            self.write_playlist(false)?;
        }
        for name in old {
            let path = self.path.with_file_name(name);
            match std::fs::remove_file(&path) {
                Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                    return Err(failed("delete", &path, &error));
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn write_playlist(&self, is_over: bool) -> Result<(), Error> {
        replace_file(&self.path, self.playlist.text(is_over).as_bytes())
    }

    /// Hand what is written so far to the system. The open segment is not
    /// listed before it is over.
    pub fn flush(&mut self) -> Result<(), Error> {
        if let Some(open) = &mut self.open {
            open.file.flush().map_err(|error| failed("write", &open.path, &error))?;
        }
        Ok(())
    }

    /// Write the last segment, and the playlist with its end.
    pub fn finalize(mut self) -> Result<Summary, Error> {
        self.send(true)?;
        self.packager.end_segment(None, &mut self.buffer)?;
        // Nothing says how long the last picture is shown, so it is as long
        // as the others.
        let pictures = &self.pictures;
        let span = pictures.last - pictures.first;
        let intervals = pictures.count.saturating_sub(1) as i64;
        if pictures.count > 0 {
            let length = if intervals > 0 { span / intervals } else { CLOCK / 25 };
            self.end = self.end.max(pictures.last + length);
        }
        self.end_segment(self.end)?;
        self.write_playlist(true)?;

        let tracks = self.interleaver.tracks();
        let resolution = match tracks.get(self.lead).map(|track| &track.kind) {
            Some(&TrackKind::Video {
                width,
                height,
                display,
            }) => {
                let across = u64::from(width) * u64::from(display.pixel_aspect.width());
                let shown = across / u64::from(display.pixel_aspect.height().max(1));
                let shown = u32::try_from(shown).unwrap_or(width);
                // Only MP4 can say that pictures are to be turned.
                let is_turned = self.options.format == SegmentFormat::Mp4
                    && matches!(display.rotation, Rotation::Clockwise90 | Rotation::Clockwise270);
                Some(if is_turned { (height, shown) } else { (shown, height) })
            }
            _ => None,
        };
        Ok(Summary {
            peak_bandwidth: self.playlist.peak_bandwidth(),
            average_bandwidth: self.playlist.average_bandwidth(),
            codecs: self.packager.codecs(),
            resolution,
            frame_rate: (intervals > 0 && span > 0)
                .then(|| intervals as f64 * CLOCK as f64 / span as f64),
            bytes: self.playlist.bytes(),
        })
    }
}

impl Muxer for HlsMuxer {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        HlsMuxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        HlsMuxer::flush(self)
    }
}

/// What a key picture brings.
#[derive(Debug, Clone, Copy, Default)]
struct Change {
    /// Its setup data differs from what came before, so that a player has to
    /// set up its decoder anew.
    is_new_setup: bool,
    /// Every picture after it can be decoded without those before it.
    is_independent: bool,
}

/// `ticks` in microseconds, to the nearest.
fn micros(ticks: i64) -> i64 {
    (ticks * 100 + 4).div_euclid(9)
}

pub(in crate::mux) fn failed(what: &str, path: &Path, error: &std::io::Error) -> Error {
    Error::Mux(format!("cannot {what} {}: {error}", path.display()))
}

/// Write a file so that nobody ever sees half of it: next to its place, then
/// into it in one step.
pub(in crate::mux) fn replace_file(path: &Path, data: &[u8]) -> Result<(), Error> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let draft = path.with_file_name(format!(".{name}.tmp"));
    std::fs::write(&draft, data).map_err(|error| failed("write", &draft, &error))?;
    std::fs::rename(&draft, path).map_err(|error| failed("write", path, &error))
}

/// The name of a playlist without its extension, as the start of a name that
/// means the same in a URI and in a file system. Players don't agree on what
/// `%20` means in a playlist on a disk, so there is none.
pub(in crate::mux) fn safe_stem(name: &str) -> String {
    let stem = name.rsplit_once('.').map_or(name, |(stem, _)| stem);
    let is_safe = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.');
    let mut safe: String = stem.chars().map(|c| if is_safe(c) { c } else { '_' }).collect();
    if safe != stem || safe.is_empty() {
        // Two names that only differ in what was replaced stay apart: FNV-1a.
        let hash = name.bytes().fold(0x811c_9dc5u32, |hash, byte| {
            (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)
        });
        safe.push_str(&format!("-{hash:08x}"));
    }
    safe
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_safe_and_stay_apart() {
        assert_eq!(safe_stem("live.m3u8"), "live");
        assert_eq!(safe_stem("a.b-c_1.m3u8"), "a.b-c_1");
        assert_eq!(safe_stem("live"), "live");
        let odd: Vec<String> =
            ["a b.m3u8", "a#b.m3u8", "a%20b.m3u8", "\u{e4}.m3u8", ".m3u8"].map(safe_stem).into();
        for (i, name) in odd.iter().enumerate() {
            assert!(name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'));
            assert!(!odd[..i].contains(name));
        }
    }

    #[test]
    fn ticks_become_microseconds() {
        assert_eq!([0, 1, 3003, 90_000, -1].map(micros), [0, 11, 33_367, 1_000_000, -11]);
    }
}
