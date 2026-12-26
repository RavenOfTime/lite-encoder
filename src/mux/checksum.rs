//! Checksums in place of a file, for telling whether two files hold the same
//! thing: ffmpeg's formats `md5`, `framemd5` and `framecrc`.

use std::io::Write;
use std::time::Duration;

use crate::audio::ChannelLayout;
use crate::codec::flac::md5::Md5;
use crate::media::{Codec, Packet, Track, TrackId, TrackKind};
use crate::Error;

use super::Muxer;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Checksum {
    /// One MD5 of all packets, in the order they come.
    Md5,
    /// The MD5 of each packet.
    FrameMd5,
    /// The Adler-32 of each packet.
    FrameCrc,
}

impl Checksum {
    pub const ALL: [Checksum; 3] = [Checksum::Md5, Checksum::FrameMd5, Checksum::FrameCrc];

    pub fn name(self) -> &'static str {
        match self {
            Checksum::Md5 => "md5",
            Checksum::FrameMd5 => "framemd5",
            Checksum::FrameCrc => "framecrc",
        }
    }
}

/// Writes checksums as text.
pub struct ChecksumMuxer<W: Write> {
    out: W,
    kind: Checksum,
    tracks: Vec<Listed>,
    all: Md5,
    bytes_written: u64,
    has_head: bool,
    /// The time of the first packet, from which all others are counted.
    start: Option<Duration>,
}

struct Listed {
    track: Track,
    /// Units of time in a second, as a fraction.
    clock: (u32, u32),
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
                if let Codec::Pcm(format) = self.track.codec {
                    let frame = format.bytes() * usize::from(channels.max(1));
                    return (packet.data.len() / frame) as u64;
                }
                crate::audio::packet_frames(&self.track, &packet.data).unwrap_or(0).into()
            }
        }
    }
}

impl<W: Write> ChecksumMuxer<W> {
    /// With the frame rate of the pictures times are counted in pictures.
    pub fn new(
        out: W,
        kind: Checksum,
        tracks: Vec<Track>,
        frame_rate: Option<(u32, u32)>,
    ) -> ChecksumMuxer<W> {
        let tracks = tracks.into_iter().map(|track| {
            let clock = match track.kind {
                TrackKind::Video { .. } => frame_rate.unwrap_or((90_000, 1)),
                TrackKind::Audio { sample_rate, .. } => (sample_rate.max(1), 1),
            };
            Listed { track, clock }
        });
        ChecksumMuxer {
            out,
            kind,
            tracks: tracks.collect(),
            all: Md5::new(),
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
        if std::mem::replace(&mut self.has_head, true) || self.kind == Checksum::Md5 {
            return Ok(());
        }
        let has_md5 = self.kind == Checksum::FrameMd5;
        let mut lines = Vec::new();
        if has_md5 {
            lines.extend(["#format: frame checksums", "#version: 2", "#hash: MD5"].map(String::from));
        }
        for (number, Listed { track, .. }) in self.tracks.iter().enumerate() {
            let is_raw = matches!(track.codec, Codec::Pcm(_) | Codec::RawVideo(_));
            if !track.extra_data.is_empty() && !is_raw {
                let size = track.extra_data.len();
                let sum = sum(self.kind, &track.extra_data);
                lines.push(format!("#extradata {number}, {size:31}, {sum}"));
            }
        }
        lines.push(format!("#software: lite-encoder {}", env!("CARGO_PKG_VERSION")));
        for (number, Listed { track, clock }) in self.tracks.iter().enumerate() {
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
        if has_md5 {
            lines.push("#stream#, dts,        pts, duration,     size, hash".into());
        }
        lines.iter().try_for_each(|line| self.write_line(line))
    }

    pub fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        self.write_head()?;
        if self.kind == Checksum::Md5 {
            self.all.update(&packet.data);
            return Ok(());
        }
        let number = self.number(packet.track)?;
        let listed = &self.tracks[number];
        // There is no other time here than the one it is shown at.
        let start = *self.start.get_or_insert(packet.pts);
        let time = listed.time(packet.pts.saturating_sub(start));
        let line = format!(
            "{number}, {time:10}, {time:10}, {:8}, {:8}, {}",
            listed.length(packet),
            packet.data.len(),
            sum(self.kind, &packet.data)
        );
        self.write_line(&line)
    }

    fn number(&self, id: TrackId) -> Result<usize, Error> {
        let number = self.tracks.iter().position(|listed| listed.track.id == id);
        number.ok_or_else(|| Error::Mux(format!("unknown track {id:?}")))
    }

    /// Returns the number of bytes written.
    pub fn finalize(mut self) -> Result<u64, Error> {
        self.write_head()?;
        if self.kind == Checksum::Md5 {
            let line = format!("MD5={}", hex(&self.all.clone().finish()));
            self.write_line(&line)?;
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

fn sum(kind: Checksum, data: &[u8]) -> String {
    if kind == Checksum::FrameCrc {
        return format!("0x{:08x}", adler32(data));
    }
    let mut md5 = Md5::new();
    md5.update(data);
    hex(&md5.finish())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Adler-32 (RFC 1950), but starting from 0, which is how ffmpeg has it here.
fn adler32(data: &[u8]) -> u32 {
    const PRIME: u32 = 65_521;
    let (mut a, mut b) = (0u32, 0u32);
    // So many can't get over 32 bits.
    for part in data.chunks(5552) {
        for &byte in part {
            a += u32::from(byte);
            b += a;
        }
        (a, b) = (a % PRIME, b % PRIME);
    }
    b << 16 | a
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::PixelFormat;
    use crate::audio::format::SampleFormat;
    use crate::media::Display;

    fn text(kind: Checksum) -> String {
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
        let mut muxer = ChecksumMuxer::new(&mut out, kind, vec![video, sound], Some((30_000, 1001)));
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
