//! Checksums in place of a file, for telling whether two files hold the same
//! thing: ffmpeg's formats `md5`, `crc`, `hash`, `streamhash`, `framemd5`,
//! `framehash` and `framecrc`.

mod digest;

use std::io::Write;
use std::time::Duration;

use crate::audio::ChannelLayout;
use crate::media::{Codec, Packet, Track, TrackId, TrackKind};
use crate::Error;

use super::Muxer;
pub use digest::Digest;
use digest::Sum;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Checksum {
    /// One MD5 of all packets, in the order they come.
    Md5,
    /// The same as an Adler-32, or any [`Digest`].
    Crc,
    Hash,
    /// One of each track.
    StreamHash,
    /// The MD5 of each packet, or any other sum.
    FrameMd5,
    FrameHash,
    /// The Adler-32 of each packet.
    FrameCrc,
}

impl Checksum {
    pub const ALL: [Checksum; 7] = [
        Checksum::Md5,
        Checksum::Crc,
        Checksum::Hash,
        Checksum::StreamHash,
        Checksum::FrameMd5,
        Checksum::FrameHash,
        Checksum::FrameCrc,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Checksum::Md5 => "md5",
            Checksum::Crc => "crc",
            Checksum::Hash => "hash",
            Checksum::StreamHash => "streamhash",
            Checksum::FrameMd5 => "framemd5",
            Checksum::FrameHash => "framehash",
            Checksum::FrameCrc => "framecrc",
        }
    }

    /// Which sum it is if nobody says.
    fn usual(self) -> Digest {
        match self {
            Checksum::Md5 | Checksum::FrameMd5 => Digest::Md5,
            Checksum::Crc | Checksum::FrameCrc => Digest::Adler32,
            Checksum::Hash | Checksum::StreamHash | Checksum::FrameHash => Digest::Sha256,
        }
    }

    /// Whether every packet has a line.
    fn is_for_frames(self) -> bool {
        matches!(self, Checksum::FrameMd5 | Checksum::FrameHash | Checksum::FrameCrc)
    }
}

/// Writes checksums as text.
pub struct ChecksumMuxer<W: Write> {
    out: W,
    kind: Checksum,
    digest: Digest,
    tracks: Vec<Listed>,
    all: Sum,
    bytes_written: u64,
    has_head: bool,
    /// The time of the first packet, from which all others are counted.
    start: Option<Duration>,
}

struct Listed {
    track: Track,
    /// Units of time in a second, as a fraction.
    clock: (u32, u32),
    sum: Sum,
}

impl Listed {
    fn time(&self, time: Duration) -> u128 {
        let (units, seconds) = (u128::from(self.clock.0), u128::from(self.clock.1));
        let nanos = 1_000_000_000 * seconds;
        (time.as_nanos() * units + nanos / 2) / nanos
    }

    /// How long a packet is. Pictures are one unit, if those are pictures.
    fn length(&self, packet: &Packet) -> u64 {
        match self.track.kind {
            TrackKind::Video { .. } => 1,
            TrackKind::Audio { channels, .. } => {
                if let Some(bytes) = self.track.codec.sample_bytes() {
                    let frame = bytes * usize::from(channels.max(1));
                    return (packet.data.len() / frame) as u64;
                }
                crate::audio::packet_frames(&self.track, &packet.data).unwrap_or(0).into()
            }
        }
    }
}

impl<W: Write> ChecksumMuxer<W> {
    /// With the frame rate of the pictures times are counted in pictures. `digest` takes
    /// the place of the usual sum of `kind`, but for the CRCs.
    pub fn new(
        out: W,
        kind: Checksum,
        digest: Option<Digest>,
        tracks: Vec<Track>,
        frame_rate: Option<(u32, u32)>,
    ) -> ChecksumMuxer<W> {
        let usual = kind.usual();
        let digest = digest.filter(|_| usual != Digest::Adler32).unwrap_or(usual);
        let tracks = tracks.into_iter().map(|track| {
            let clock = match track.kind {
                TrackKind::Video { .. } => frame_rate.unwrap_or((90_000, 1)),
                TrackKind::Audio { sample_rate, .. } => (sample_rate.max(1), 1),
            };
            Listed { track, clock, sum: Sum::new(digest) }
        });
        ChecksumMuxer {
            out,
            kind,
            digest,
            tracks: tracks.collect(),
            all: Sum::new(digest),
            bytes_written: 0,
            has_head: false,
            start: None,
        }
    }

    fn write_line(&mut self, line: &str) -> Result<(), Error> {
        self.bytes_written += line.len() as u64 + 1;
        writeln!(self.out, "{line}")?;
        Ok(())
    }

    fn write_head(&mut self) -> Result<(), Error> {
        if std::mem::replace(&mut self.has_head, true) || !self.kind.is_for_frames() {
            return Ok(());
        }
        let has_name = self.kind != Checksum::FrameCrc;
        let mut lines = Vec::new();
        if has_name {
            lines.extend(["#format: frame checksums", "#version: 2"].map(String::from));
            lines.push(format!("#hash: {}", self.digest.name()));
        }
        for (number, Listed { track, .. }) in self.tracks.iter().enumerate() {
            let is_raw = matches!(track.codec, Codec::Pcm(_) | Codec::RawVideo(_));
            if !track.extra_data.is_empty() && !is_raw {
                let size = track.extra_data.len();
                let sum = self.sum(&track.extra_data);
                lines.push(format!("#extradata {number}, {size:31}, {sum}"));
            }
        }
        lines.push(format!("#software: lite-encoder {}", env!("CARGO_PKG_VERSION")));
        for (number, Listed { track, clock, .. }) in self.tracks.iter().enumerate() {
            lines.push(format!("#tb {number}: {}/{}", clock.1, clock.0));
            let kind = if track.codec.is_video() { "video" } else { "audio" };
            lines.push(format!("#media_type {number}: {kind}"));
            lines.push(format!("#codec_id {number}: {}", track.codec.name()));
            match track.kind {
                TrackKind::Video { width, height, display } => {
                    let pixels = display.pixel_aspect;
                    lines.push(format!("#dimensions {number}: {width}x{height}"));
                    lines.push(format!("#sar {number}: {}/{}", pixels.width(), pixels.height()));
                }
                TrackKind::Audio { sample_rate, channels } => {
                    lines.push(format!("#sample_rate {number}: {sample_rate}"));
                    let mut layouts = ChannelLayout::ALL.into_iter();
                    let usual =
                        layouts.find(|layout| layout.speakers().len() == usize::from(channels));
                    let name = usual
                        .map_or_else(|| format!("{channels} channels"), |usual| usual.name().into());
                    lines.push(format!("#channel_layout_name {number}: {name}"));
                }
            }
        }
        if has_name {
            lines.push("#stream#, dts,        pts, duration,     size, hash".into());
        }
        lines.iter().try_for_each(|line| self.write_line(line))
    }

    pub fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        self.write_head()?;
        let number = self.number(packet.track)?;
        if !self.kind.is_for_frames() {
            let sum = match self.kind {
                Checksum::StreamHash => &mut self.tracks[number].sum,
                _ => &mut self.all,
            };
            sum.update(&packet.data);
            return Ok(());
        }
        let listed = &self.tracks[number];
        // There is no other time here than the one it is shown at.
        let start = *self.start.get_or_insert(packet.pts);
        let time = listed.time(packet.pts.saturating_sub(start));
        let line = format!(
            "{number}, {time:10}, {time:10}, {:8}, {:8}, {}",
            listed.length(packet),
            packet.data.len(),
            self.sum(&packet.data)
        );
        self.write_line(&line)
    }

    fn sum(&self, data: &[u8]) -> String {
        match self.kind {
            // Starting from 0 and not from 1, as ffmpeg has it here, and only here.
            Checksum::FrameCrc => format!("0x{}", Sum::Adler32(0, 0).with(data)),
            _ => self.digest.of(data),
        }
    }

    fn number(&self, id: TrackId) -> Result<usize, Error> {
        let number = self.tracks.iter().position(|listed| listed.track.id == id);
        number.ok_or_else(|| Error::Mux(format!("unknown track {id:?}")))
    }

    /// Returns the number of bytes written.
    pub fn finalize(mut self) -> Result<u64, Error> {
        self.write_head()?;
        let all = self.all.clone().finish();
        let name = self.digest.name();
        match self.kind {
            Checksum::Crc => self.write_line(&format!("CRC=0x{all}"))?,
            Checksum::Md5 | Checksum::Hash => self.write_line(&format!("{name}={all}"))?,
            Checksum::StreamHash => {
                for number in 0..self.tracks.len() {
                    let Listed { track, sum, .. } = &self.tracks[number];
                    let kind = if track.codec.is_video() { 'v' } else { 'a' };
                    let line = format!("{number},{kind},{name}={}", sum.clone().finish());
                    self.write_line(&line)?;
                }
            }
            Checksum::FrameMd5 | Checksum::FrameHash | Checksum::FrameCrc => {}
        }
        self.out.flush()?;
        Ok(self.bytes_written)
    }
}

impl<W: Write> Muxer for ChecksumMuxer<W> {
    fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        ChecksumMuxer::write_packet(self, packet)
    }

    fn flush(&mut self) -> Result<(), Error> {
        Ok(self.out.flush()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::PixelFormat;
    use crate::audio::format::SampleFormat;
    use crate::media::Display;

    fn text(kind: Checksum) -> String {
        text_with(kind, None)
    }

    fn text_with(kind: Checksum, digest: Option<Digest>) -> String {
        let video = Track {
            id: TrackId(1),
            codec: Codec::RawVideo(PixelFormat::Yuv420p),
            kind: TrackKind::Video { width: 2, height: 2, display: Display::default() },
            extra_data: Vec::new(),
        };
        let sound = Track {
            id: TrackId(2),
            codec: Codec::Pcm(SampleFormat::S16),
            kind: TrackKind::Audio { sample_rate: 8000, channels: 2 },
            extra_data: Vec::new(),
        };
        let mut out = Vec::new();
        let mut muxer = ChecksumMuxer::new(&mut out, kind, digest, vec![video, sound], Some((30_000, 1001)));
        for (track, millis, data) in [(1, 21, &b"abcdef"[..]), (2, 21, b"abcd"), (1, 54, b"abcdeg")] {
            let packet = Packet {
                track: TrackId(track),
                pts: Duration::from_millis(millis),
                keyframe: true,
                data: data.to_vec().into(),
            };
            muxer.write_packet(&packet).unwrap();
        }
        let bytes = muxer.finalize().unwrap();
        assert_eq!(bytes, out.len() as u64);
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn one_sum_is_for_everything() {
        // Of `abcdefabcdabcdeg`, from coreutils.
        assert_eq!(text(Checksum::Md5), "MD5=ad296e562dbd179f08527e2615f6c03b\n");
        assert_eq!(text_with(Checksum::Crc, Some(Digest::Sha512)), text(Checksum::Crc));
        let sum = "eda34ca993c83c5b0578a1181d4a704802ca290c782bf33e266f1b23b6fe5a29";
        assert_eq!(text(Checksum::Hash), format!("SHA256={sum}\n"));
        assert_eq!(text_with(Checksum::Hash, Some(Digest::Sha160)), "SHA160=833b7d738cc924d63f8c036f593779381213c46e\n");
        assert!(text(Checksum::Crc).starts_with("CRC=0x"));
    }

    #[test]
    fn every_track_has_a_sum() {
        let expected = "0,v,MD5=035e9885477b48a930b9f8680f7f78ec\n1,a,MD5=e2fc714c4727ee9395f324cd2e7f331f\n";
        assert_eq!(text_with(Checksum::StreamHash, Some(Digest::Md5)), expected);
    }

    #[test]
    fn every_packet_has_a_line() {
        let all = text(Checksum::FrameMd5);
        assert!(all.starts_with("#format: frame checksums\n#version: 2\n#hash: MD5\n#software"));
        for line in ["#tb 0: 1001/30000", "#dimensions 0: 2x2", "#channel_layout_name 1: stereo"] {
            assert!(all.contains(&format!("{line}\n")), "{line}: {all}");
        }
        let lines: Vec<&str> = all.lines().filter(|line| !line.starts_with('#')).collect();
        assert_eq!(
            lines,
            [
                "0,          0,          0,        1,        6, e80b5017098950fc58aad83c8c14978e",
                "1,          0,          0,        1,        4, e2fc714c4727ee9395f324cd2e7f331f",
                "0,          1,          1,        1,        6, 75eeb2d5e87b9f02cd7093e604ab11e9",
            ]
        );
        assert!(text(Checksum::FrameCrc).ends_with("6, 0x08190256\n"));
    }
}
