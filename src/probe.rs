//! Container sniffing (ffprobe-shaped).
//!
//! Starts with extension + magic bytes, the same two signals `file(1)` and
//! ffprobe both lean on first. It grows into real parsing (actual track
//! listing) as each container gets a [`crate::demux::Demuxer`] in P2; until
//! then this only answers "what container is this", not "what is in it".

use std::path::Path;

use crate::audio::format::SampleFormat;
use crate::codec::aac::adts::AdtsHeader;
use crate::codec::g711::Law;
use crate::codec::mp3::FrameHeader;
use crate::codec::still::StillKind;
use crate::codec::{mpeg2, webp};
use crate::demux::ac3::is_ac3;
use crate::demux::dts::is_dts;
use crate::demux::id3v2_length;
use crate::demux::images::{ImageFormat, NamePattern};
use crate::demux::ps::is_programme_stream;
use crate::media::tags::ffmetadata;
use crate::mux::Checksum;
use crate::demux::ts::packets;
use crate::subtitle::Format;
use crate::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Container {
    /// Elementary H.264 or H.265, Annex B start codes.
    AnnexB,
    /// Bare VP9 or AV1 frames, each behind its size and time.
    Ivf,
    WebM,
    Matroska,
    Mp4,
    MpegTs,
    /// MPEG programme streams, as on DVDs and in `.mpg` files. Only read.
    MpegPs,
    /// MPEG-1 or MPEG-2 video and nothing else. Only read.
    MpegVideo,
    /// Microsoft's old one.
    Avi,
    /// Flash video, which streaming programs still record.
    Flv,
    /// An HTTP Live Streaming playlist, and the segments it lists.
    Hls,
    /// MPEG-DASH: a manifest and its segments.
    Dash,
    /// YUV4MPEG2: raw pictures behind a one-line text header.
    Y4m,
    /// Raw pictures and nothing else. A reader has to be told what they are.
    RawVideo,
    /// Uncompressed sound, in RIFF or RF64.
    Wav,
    /// Apple's file for uncompressed sound, also as AIFF-C.
    Aiff,
    /// FLAC's own file format.
    Flac,
    /// MPEG audio frames without a container: MP3 or MP2.
    Mp3,
    /// AAC frames, each behind an ADTS header.
    Adts,
    /// Ogg, with Opus, Vorbis or FLAC. Pictures in it are not read.
    Ogg,
    /// AC-3 or E-AC-3 frames without a container.
    Ac3,
    /// DTS frames without a container, or in a WAV file in place of samples.
    Dts,
    /// Samples and nothing else. A reader has to be told the rest.
    Pcm(SampleFormat),
    /// The same for telephone sound, one byte a sample.
    G711(Law),
    /// JPEG, PNG or BMP files, one or numbered ones.
    Image,
    /// The same one behind the other, in a file or through a pipe.
    ImagePipe,
    /// A GIF file, still or moving.
    Gif,
    /// A WebP file with several pictures, or one that is to be written.
    Webp,
    /// Files with nothing but subtitles.
    Srt,
    WebVtt,
    Ass,
    /// ffmpeg's text files with tags and chapters, and no streams.
    Ffmetadata,
    /// No file at all: whatever goes in is thrown away. For finding out whether
    /// an input can be read, and how fast.
    Null,
    /// Checksums of what goes in, as text.
    Checksum(Checksum),
}

impl Container {
    /// Every container this build knows, in matrix order.
    pub const ALL: &'static [Container] = &[
        Container::AnnexB,
        Container::Ivf,
        Container::WebM,
        Container::Matroska,
        Container::Mp4,
        Container::MpegTs,
        Container::MpegPs,
        Container::MpegVideo,
        Container::Avi,
        Container::Flv,
        Container::Hls,
        Container::Dash,
        Container::Y4m,
        Container::RawVideo,
        Container::Wav,
        Container::Aiff,
        Container::Flac,
        Container::Mp3,
        Container::Adts,
        Container::Ogg,
        Container::Ac3,
        Container::Dts,
        Container::Pcm(SampleFormat::U8),
        Container::Pcm(SampleFormat::S16),
        Container::Pcm(SampleFormat::S24),
        Container::Pcm(SampleFormat::S32),
        Container::Pcm(SampleFormat::F32),
        Container::Pcm(SampleFormat::F64),
        Container::G711(Law::A),
        Container::G711(Law::Mu),
        Container::Image,
        Container::ImagePipe,
        Container::Gif,
        Container::Webp,
        Container::Srt,
        Container::WebVtt,
        Container::Ass,
        Container::Ffmetadata,
        Container::Null,
        Container::Checksum(Checksum::Md5),
        Container::Checksum(Checksum::Crc),
        Container::Checksum(Checksum::Hash),
        Container::Checksum(Checksum::StreamHash),
        Container::Checksum(Checksum::FrameMd5),
        Container::Checksum(Checksum::FrameHash),
        Container::Checksum(Checksum::FrameCrc),
    ];

    /// The CLI's name for this container, as accepted by `liteenc -f`.
    pub fn name(self) -> &'static str {
        match self {
            Container::AnnexB => "annexb",
            Container::Ivf => "ivf",
            Container::WebM => "webm",
            Container::Matroska => "matroska",
            Container::Mp4 => "mp4",
            Container::MpegTs => "mpegts",
            Container::MpegPs => "mpeg",
            Container::MpegVideo => "mpegvideo",
            Container::Avi => "avi",
            Container::Flv => "flv",
            Container::Hls => "hls",
            Container::Dash => "dash",
            Container::Y4m => "y4m",
            Container::RawVideo => "rawvideo",
            Container::Wav => "wav",
            Container::Aiff => "aiff",
            Container::Flac => "flac",
            Container::Mp3 => "mp3",
            Container::Adts => "adts",
            Container::Ogg => "ogg",
            Container::Ac3 => "ac3",
            Container::Dts => "dts",
            Container::Pcm(SampleFormat::U8) => "u8",
            Container::Pcm(SampleFormat::S16) => "s16le",
            Container::Pcm(SampleFormat::S24) => "s24le",
            Container::Pcm(SampleFormat::S32) => "s32le",
            Container::Pcm(SampleFormat::F32) => "f32le",
            Container::Pcm(SampleFormat::F64) => "f64le",
            Container::G711(Law::A) => "alaw",
            Container::G711(Law::Mu) => "mulaw",
            Container::Image => "image2",
            Container::ImagePipe => "image2pipe",
            Container::Gif => "gif",
            Container::Webp => "webp",
            Container::Srt => "srt",
            Container::WebVtt => "webvtt",
            Container::Ass => "ass",
            Container::Ffmetadata => "ffmetadata",
            Container::Null => "null",
            Container::Checksum(kind) => kind.name(),
        }
    }

    /// Whether what goes in here is decoded unless somebody says otherwise,
    /// because nothing is to be played.
    pub fn is_for_tests(self) -> bool {
        matches!(self, Container::Null | Container::Checksum(_))
    }

    /// Whether this crate writes files of this kind with one sound track and
    /// nothing else.
    pub fn is_sound_only(self) -> bool {
        matches!(
            self,
            Container::Wav
                | Container::Aiff
                | Container::Flac
                | Container::Mp3
                | Container::Adts
                | Container::Ogg
                | Container::Ac3
                | Container::Dts
                | Container::Pcm(_)
                | Container::G711(_)
        )
    }

    /// Whether this crate writes files of this kind out of single pictures, which
    /// need no codec to be named.
    pub fn is_for_pictures(self) -> bool {
        matches!(self, Container::Image | Container::Gif | Container::Webp)
    }

    /// Whether a file of this kind holds one video track and nothing else.
    pub fn is_video_only(self) -> bool {
        matches!(
            self,
            Container::AnnexB
                | Container::Ivf
                | Container::MpegVideo
                | Container::Y4m
                | Container::RawVideo
                | Container::ImagePipe
        )
    }

    /// What a file of this kind holds if that is one track of subtitles and nothing
    /// else.
    pub fn subtitles(self) -> Option<Format> {
        match self {
            Container::Srt => Some(Format::Srt),
            Container::WebVtt => Some(Format::WebVtt),
            Container::Ass => Some(Format::Ass),
            _ => None,
        }
    }

    /// Parse a `-f` format name, accepting the file extensions as aliases so
    /// `-f mkv` works as well as `-f matroska`, the only one ffmpeg knows.
    pub fn from_name(name: &str) -> Option<Container> {
        let lower = name.to_ascii_lowercase();
        if let Some(c) = Container::ALL.iter().find(|c| c.name() == lower) {
            return Some(*c);
        }
        sniff_extension_str(&lower)
    }
}

impl std::fmt::Display for Container {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The container an output path's extension implies.
///
/// An output file has no bytes to sniff yet, so this is all the CLI has to go
/// on when `-f` is absent.
pub fn container_from_path(path: &Path) -> Option<Container> {
    let container = sniff_extension(path)?;
    // Numbered files have one picture each.
    let is_numbered =
        || path.to_str().and_then(|name| NamePattern::new(name).ok()).is_some_and(|name| name.is_numbered());
    let is_moving = matches!(container, Container::Gif | Container::Webp);
    Some(if is_moving && is_numbered() { Container::Image } else { container })
}

/// Identify `data`'s container.
///
/// `path` is an optional hint used when magic bytes are ambiguous or `data`
/// is too short to carry them (an empty or truncated capture, for instance).
pub fn probe(data: &[u8], path: Option<&Path>) -> Result<Container, Error> {
    if let Some(c) = sniff_magic(data) {
        // One picture looks like the first of many.
        let is_stream = c == Container::Image && path.and_then(sniff_extension) == Some(Container::ImagePipe);
        return Ok(if is_stream { Container::ImagePipe } else { c });
    }
    if let Some(c) = path.and_then(sniff_extension) {
        return Ok(c);
    }
    Err(Error::Demux("could not identify container".into()))
}

fn sniff_magic(data: &[u8]) -> Option<Container> {
    if data.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        // EBML doesn't distinguish WebM from Matroska in its magic; both use
        // the same four bytes. The DocType string a few dozen bytes into the
        // header does, so look for it directly rather than parsing EBML here.
        let window = &data[..data.len().min(4096)];
        return Some(if contains(window, b"webm") {
            Container::WebM
        } else {
            Container::Matroska
        });
    }
    // A photo of a phone has the boxes of a film.
    if StillKind::from_bytes(data) == Some(StillKind::Heif) {
        return Some(Container::Image);
    }
    if data.len() >= 8 && &data[4..8] == b"ftyp" {
        return Some(Container::Mp4);
    }
    if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"AVI ") {
        return Some(Container::Avi);
    }
    if data.starts_with(b"FLV\x01") {
        return Some(Container::Flv);
    }
    if data.starts_with(b"DKIF") {
        return Some(Container::Ivf);
    }
    if data.starts_with(b"YUV4MPEG2") {
        return Some(Container::Y4m);
    }
    if data.strip_prefix(b"\xef\xbb\xbf").unwrap_or(data).starts_with(ffmetadata::START.as_bytes()) {
        return Some(Container::Ffmetadata);
    }
    if data.starts_with(b"#EXTM3U") {
        return Some(Container::Hls);
    }
    if is_dash(data) {
        return Some(Container::Dash);
    }
    match ImageFormat::from_bytes(data) {
        Some(ImageFormat::Gif) => return Some(Container::Gif),
        Some(ImageFormat::Webp) if webp::is_animated(data) => return Some(Container::Webp),
        Some(_) => return Some(Container::Image),
        None => {}
    }
    if is_mpeg_ts(data) {
        return Some(Container::MpegTs);
    }
    if is_programme_stream(data) {
        return Some(Container::MpegPs);
    }
    if data.starts_with(&[0, 0, 1, mpeg2::header::start::SEQUENCE]) {
        return Some(Container::MpegVideo);
    }
    if starts_with_annexb_code(data) {
        return Some(Container::AnnexB);
    }
    // An ID3v2 tag may stand in front of any of these.
    sniff_sound(&data[id3v2_length(data)..]).or_else(|| {
        // A recording may start in the middle of a packet.
        packets::is_transport_stream(data).then_some(Container::MpegTs)
    }).or_else(|| {
        Container::ALL.iter().copied().find(|c| c.subtitles().is_some() && c.subtitles() == Format::sniff(data))
    })
}

fn sniff_sound(data: &[u8]) -> Option<Container> {
    let is_riff = [&b"RIFF"[..], b"RF64", b"BW64"].iter().any(|id| data.starts_with(id));
    if is_riff && data.get(8..12) == Some(b"WAVE") {
        return Some(if is_dts(data) { Container::Dts } else { Container::Wav });
    }
    if data.starts_with(b"FORM") && matches!(data.get(8..12), Some(b"AIFF" | b"AIFC")) {
        return Some(Container::Aiff);
    }
    if data.starts_with(b"fLaC") {
        return Some(Container::Flac);
    }
    if data.starts_with(b"OggS") {
        return Some(Container::Ogg);
    }
    // These start with a sync word that other data may start with too, so
    // there have to be two frames, one right after the other.
    if is_ac3(data) {
        return Some(Container::Ac3);
    }
    if is_dts(data) {
        return Some(Container::Dts);
    }
    let is_adts = |data: &[u8]| data.get(1).is_some_and(|byte| byte & 0x06 == 0);
    if let Some(header) = AdtsHeader::parse(data).ok().filter(|_| is_adts(data)) {
        let next = data.get(header.frame_length..)?;
        return (is_adts(next) && AdtsHeader::parse(next).is_ok()).then_some(Container::Adts);
    }
    let header = FrameHeader::parse(data)?;
    let next = FrameHeader::parse(data.get(header.frame_length()?..)?)?;
    header.same_stream(&next).then_some(Container::Mp3)
}

/// MPEG-TS packets are a fixed 188 bytes, each starting with sync byte 0x47.
/// One matching byte could be coincidence; four in a row is the format. In
/// `.m2ts` files each packet has four more bytes in front.
fn is_mpeg_ts(data: &[u8]) -> bool {
    const PACKET: usize = 188;
    const CHECK: usize = 4;
    let is_in_step = |start: usize, step: usize, count: usize| {
        (0..count).all(|i| data.get(start + i * step) == Some(&0x47))
    };
    let available = data.len() / PACKET;
    available > 0 && is_in_step(0, PACKET, available.min(CHECK)) || is_in_step(4, PACKET + 4, CHECK)
}

fn starts_with_annexb_code(data: &[u8]) -> bool {
    data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1])
}

/// An XML document whose outermost element is `MPD`. Remarks may stand in front of it.
fn is_dash(data: &[u8]) -> bool {
    let data = data.strip_prefix(b"\xef\xbb\xbf").unwrap_or(data).trim_ascii_start();
    data.starts_with(b"<") && contains(&data[..data.len().min(4096)], b"<MPD")
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn sniff_extension(path: &Path) -> Option<Container> {
    sniff_extension_str(&path.extension()?.to_str()?.to_ascii_lowercase())
}

fn sniff_extension_str(ext: &str) -> Option<Container> {
    match ext {
        "h264" | "264" | "avc" | "h265" | "265" | "hevc" | "annexb" => {
            Some(Container::AnnexB)
        }
        "ivf" => Some(Container::Ivf),
        "mjpeg" | "mjpg" => Some(Container::ImagePipe),
        "webm" => Some(Container::WebM),
        "mkv" | "mka" | "mks" => Some(Container::Matroska),
        "mp4" | "m4v" | "m4a" | "m4b" | "m4r" | "mov" | "qt" | "3gp" | "3g2" | "f4v" | "ipod" => Some(Container::Mp4),
        "ts" | "m2ts" | "m2t" | "mts" => Some(Container::MpegTs),
        "mpg" | "mpeg" | "vob" | "m2p" | "dvd" | "svcd" | "vcd" => Some(Container::MpegPs),
        "m2v" | "m1v" | "mpv" | "mpeg1video" | "mpeg2video" => Some(Container::MpegVideo),
        "avi" => Some(Container::Avi),
        "flv" => Some(Container::Flv),
        "m3u8" => Some(Container::Hls),
        "mpd" => Some(Container::Dash),
        "y4m" => Some(Container::Y4m),
        "yuv" | "rgb" => Some(Container::RawVideo),
        "wav" => Some(Container::Wav),
        "al" => Some(Container::G711(Law::A)),
        "ul" | "ulaw" => Some(Container::G711(Law::Mu)),
        "aif" | "aiff" | "aifc" | "afc" => Some(Container::Aiff),
        "flac" => Some(Container::Flac),
        "mp3" | "mp2" | "mp1" | "mpga" => Some(Container::Mp3),
        "aac" | "adts" => Some(Container::Adts),
        "ogg" | "oga" | "opus" | "ogv" => Some(Container::Ogg),
        "ac3" | "eac3" | "ec3" => Some(Container::Ac3),
        "dts" | "dtshd" => Some(Container::Dts),
        "jpg" | "jpeg" | "jpe" | "jfif" | "png" | "apng" | "bmp" | "dib" => Some(Container::Image),
        "gif" => Some(Container::Gif),
        "webp" => Some(Container::Webp),
        "srt" => Some(Container::Srt),
        "vtt" => Some(Container::WebVtt),
        "ass" | "ssa" => Some(Container::Ass),
        other => StillKind::from_ending(other).map(|_| Container::Image),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sniffs_pictures() {
        let first = |data: &[u8]| probe(data, None).unwrap();
        assert_eq!(first(&[0xFF, 0xD8, 0xFF, 0xE0]), Container::Image);
        assert_eq!(first(b"\x89PNG\r\n\x1a\n"), Container::Image);
        assert_eq!(first(b"GIF89a"), Container::Gif);
        assert_eq!(first(b"RIFF\x1a\0\0\0WEBPVP8L\x0d\0\0\0/"), Container::Image);
        let moving = b"RIFF\0\0\0\0WEBPVP8X\x0a\0\0\0\x02\0\0\0\0\0\0\0\0\0";
        assert_eq!(first(moving), Container::Webp);
        let path = Path::new("shot%04d.png");
        assert_eq!(probe(&[], Some(path)).unwrap(), Container::Image);
    }

    #[test]
    fn numbered_files_have_one_picture_each() {
        let of = |name: &str| container_from_path(Path::new(name)).unwrap();
        assert_eq!((of("a.gif"), of("a.webp")), (Container::Gif, Container::Webp));
        assert_eq!((of("%03d.gif"), of("a%d.webp")), (Container::Image, Container::Image));
        assert_eq!(of("50%.webp"), Container::Webp);
    }

    #[test]
    fn sniffs_subtitles() {
        for (start, name, container) in [
            (&b"1\r\n00:00:01,000 --> 00:00:02,000\r\nA"[..], "a.txt", Container::Srt),
            (b"\xef\xbb\xbfWEBVTT\n\n", "a.srt", Container::WebVtt),
            (b"[Script Info]\n", "a.txt", Container::Ass),
            (b"(typed by hand)\n\n1\n", "a.srt", Container::Srt),
            (b"", "a.SSA", Container::Ass),
        ] {
            assert_eq!(probe(start, Some(Path::new(name))).unwrap(), container);
            assert!(container.subtitles().is_some());
        }
        assert!(probe(b"1\nand 2\n", None).is_err());
        assert_eq!(Container::from_name("vtt"), Some(Container::WebVtt));
    }

    #[test]
    fn sniffs_annexb_by_start_code() {
        assert_eq!(probe(&[0, 0, 1, 0x67], None).unwrap(), Container::AnnexB);
        assert_eq!(probe(&[0, 0, 0, 1, 0x67], None).unwrap(), Container::AnnexB);
    }

    #[test]
    fn sniffs_webm_vs_matroska_by_doctype() {
        let mut webm = vec![0x1A, 0x45, 0xDF, 0xA3];
        webm.extend_from_slice(b"junkwebmjunk");
        assert_eq!(probe(&webm, None).unwrap(), Container::WebM);

        let mut mkv = vec![0x1A, 0x45, 0xDF, 0xA3];
        mkv.extend_from_slice(b"junkmatroskajunk");
        assert_eq!(probe(&mkv, None).unwrap(), Container::Matroska);
    }

    #[test]
    fn sniffs_mp4_by_ftyp() {
        let mut data = vec![0, 0, 0, 0x20];
        data.extend_from_slice(b"ftypisom");
        assert_eq!(probe(&data, None).unwrap(), Container::Mp4);
    }

    #[test]
    fn sniffs_mpeg_ts_by_repeated_sync_byte() {
        let mut data = vec![0u8; 188 * 4];
        for i in 0..4 {
            data[i * 188] = 0x47;
        }
        assert_eq!(probe(&data, None).unwrap(), Container::MpegTs);
    }

    #[test]
    fn sniffs_mpeg_ts_with_arrival_times_or_cut_anywhere() {
        // Zeros in front look like the start code of Annex B.
        let mut data = vec![0u8; 192 * 6];
        for i in 0..6 {
            data[i * 192 + 3] = 1;
            data[i * 192 + 4] = 0x47;
        }
        assert_eq!(probe(&data, None).unwrap(), Container::MpegTs);
        let mut data = vec![0xaau8; 188 * 6];
        for i in 0..6 {
            data[i * 188 + 100] = 0x47;
        }
        assert_eq!(probe(&data, None).unwrap(), Container::MpegTs);
        assert!(probe(&data[..188 * 4], None).is_err(), "too few to tell");
        data[188 * 2 + 100] = 0;
        assert!(probe(&data, None).is_err());
    }

    #[test]
    fn sniffs_y4m_by_its_signature_and_extension() {
        assert_eq!(
            probe(b"YUV4MPEG2 W2 H2 F25:1\n", None).unwrap(),
            Container::Y4m
        );
        assert_eq!(
            container_from_path(Path::new("out.y4m")),
            Some(Container::Y4m)
        );
        assert_eq!(Container::from_name("y4m"), Some(Container::Y4m));
    }

    #[test]
    fn sniffs_bare_sound_files_by_their_first_bytes() {
        for (data, container) in [
            (&include_bytes!("../tests/fixtures/wav-f32-mono.wav")[..], Container::Wav),
            (include_bytes!("../tests/fixtures/flac-s24-51.flac"), Container::Flac),
            (include_bytes!("../tests/fixtures/ogg-opus-stereo.opus"), Container::Ogg),
            (include_bytes!("../tests/fixtures/mp3-stereo-44k.mp3"), Container::Mp3),
            (include_bytes!("../tests/fixtures/mp2-stereo-48k.mp2"), Container::Mp3),
            (include_bytes!("../tests/fixtures/aac-stereo-48k.aac"), Container::Adts),
            (include_bytes!("../tests/fixtures/ac3-noise-stereo-32k.ac3"), Container::Ac3),
        ] {
            assert_eq!(probe(data, None).unwrap(), container);
            // A tag in front changes nothing.
            let tagged = [b"ID3\x04\x00\x00\x00\x00\x00\x02ab", data].concat();
            assert_eq!(probe(&tagged, None).unwrap(), container);
            // Not enough to tell, but for the ones with a proper signature.
            let known =
                matches!(container, Container::Wav | Container::Flac | Container::Ogg);
            assert_eq!(probe(&data[..20], None).is_ok(), known);
        }
    }

    #[test]
    fn sound_extensions_are_known() {
        for (name, container) in [
            ("a.wav", Container::Wav),
            ("a.FLAC", Container::Flac),
            ("a.mp3", Container::Mp3),
            ("a.mp2", Container::Mp3),
            ("a.aac", Container::Adts),
            ("a.ac3", Container::Ac3),
            ("a.eac3", Container::Ac3),
            ("a.dts", Container::Dts),
            ("a.mka", Container::Matroska),
            ("a.m4a", Container::Mp4),
        ] {
            assert_eq!(container_from_path(Path::new(name)), Some(container), "{name}");
        }
    }

    #[test]
    fn falls_back_to_extension_when_magic_is_ambiguous() {
        let data = [0xffu8; 16];
        assert_eq!(
            probe(&data, Some(Path::new("clip.mkv"))).unwrap(),
            Container::Matroska
        );
    }

    #[test]
    fn names_round_trip_through_from_name() {
        for c in Container::ALL {
            assert_eq!(Container::from_name(c.name()), Some(*c));
        }
        assert_eq!(Container::from_name("mkv"), Some(Container::Matroska));
        assert_eq!(Container::from_name("MP4"), Some(Container::Mp4));
        assert_eq!(Container::from_name("ts"), Some(Container::MpegTs));
        assert_eq!(Container::from_name("oga"), Some(Container::Ogg));
        assert_eq!(Container::from_name("ogm"), None);
    }

    #[test]
    fn h265_and_hevc_extensions_mean_annexb() {
        for name in ["clip.h265", "clip.265", "clip.hevc"] {
            assert_eq!(
                probe(&[0xff; 16], Some(Path::new(name))).unwrap(),
                Container::AnnexB
            );
        }
        assert_eq!(Container::from_name("hevc"), Some(Container::AnnexB));
        assert_eq!(Container::from_name("h265"), Some(Container::AnnexB));
        assert_eq!(Container::from_name("265"), Some(Container::AnnexB));
    }

    #[test]
    fn output_container_comes_from_the_extension() {
        assert_eq!(
            container_from_path(Path::new("out.webm")),
            Some(Container::WebM)
        );
        assert_eq!(container_from_path(Path::new("out")), None);
    }

    #[test]
    fn errors_when_nothing_matches() {
        assert!(probe(&[0xff; 16], None).is_err());
        assert!(probe(&[0xff; 16], Some(Path::new("clip.unknown"))).is_err());
    }
}
