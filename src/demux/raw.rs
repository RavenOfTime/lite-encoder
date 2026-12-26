//! Pictures without any codec: YUV4MPEG2 files (`.y4m`), and files that are
//! nothing but the samples (`.yuv`), as other programs send them.
//!
//! Each packet is one picture in the layout of
//! [`Picture::to_raw`](crate::filter::Picture::to_raw).

use std::time::Duration;

use super::{Demuxer, PacketInfo, Source};
use crate::filter::{Picture, PixelFormat};
use crate::media::{Codec, Display, Packet, PixelAspect, Track, TrackId, TrackKind};
use crate::Error;

const TRACK_ID: TrackId = TrackId(1);
const FRAME: &[u8] = b"FRAME";
/// Longer lines than this are none.
const MAX_LINE: u64 = 4096;

fn bad(message: impl Into<String>) -> Error {
    Error::Demux(message.into())
}

/// Reads raw pictures at a constant rate. What is left of a picture that is
/// cut off at the end is not read.
pub struct RawVideoDemuxer {
    source: Source,
    track: Track,
    /// Pictures, and the seconds they take.
    frame_rate: (u32, u32),
    /// Whether a line stands in front of every picture.
    has_lines: bool,
    /// Bytes in a picture.
    size: u64,
    position: u64,
    count: u64,
}

impl RawVideoDemuxer {
    /// A file that is only pictures, which somebody has to describe.
    pub fn bare(
        source: Source,
        format: PixelFormat,
        (width, height): (u32, u32),
        frame_rate: (u32, u32),
    ) -> Result<Self, Error> {
        let display = Display::default();
        Self::new(source, 0, format, (width, height), frame_rate, display)
    }

    /// A YUV4MPEG2 file.
    pub fn y4m(source: Source) -> Result<Self, Error> {
        let (line, start) =
            line_at(&source, 0)?.ok_or_else(|| bad("a Y4M file without its first line"))?;
        let mut words = line.split(' ');
        if words.next() != Some("YUV4MPEG2") {
            return Err(bad("not a Y4M file: it doesn't start with YUV4MPEG2"));
        }
        let mut size = (0, 0);
        let mut rate = None;
        let mut format = PixelFormat::Yuv420p;
        let mut display = Display::default();
        for word in words {
            let Some((kind, value)) = word.split_at_checked(1) else {
                continue;
            };
            let wrong = || bad(format!("`{word}` in the first line of a Y4M file"));
            let ratio = || {
                let (one, other) = value.split_once(':').ok_or_else(wrong)?;
                Ok::<_, Error>((one.parse().map_err(|_| wrong())?, other.parse().map_err(|_| wrong())?))
            };
            match kind {
                "W" => size.0 = value.parse().map_err(|_| wrong())?,
                "H" => size.1 = value.parse().map_err(|_| wrong())?,
                "F" => rate = Some(ratio()?),
                // 0:0 is one that is not known.
                "A" => {
                    let (width, height): (u32, u32) = ratio()?;
                    display.pixel_aspect =
                        PixelAspect::new(width.into(), height.into()).unwrap_or_default();
                }
                "C" => format = chroma(value).ok_or_else(|| {
                    bad(format!("Y4M pictures of the kind C{value} are not supported"))
                })?,
                "X" => match value {
                    "COLORRANGE=FULL" => display.colour.full_range = Some(true),
                    "COLORRANGE=LIMITED" => display.colour.full_range = Some(false),
                    _ => {}
                },
                // The order of fields, which pictures keep as they are.
                _ => {}
            }
        }
        // 0:0 again.
        let rate = rate.filter(|&rate| rate != (0, 0)).unwrap_or((25, 1));
        let mut demuxer = Self::new(source, start, format, size, rate, display)?;
        demuxer.has_lines = true;
        Ok(demuxer)
    }

    fn new(
        source: Source,
        position: u64,
        format: PixelFormat,
        (width, height): (u32, u32),
        frame_rate: (u32, u32),
        display: Display,
    ) -> Result<Self, Error> {
        if frame_rate.0 == 0 || frame_rate.1 == 0 {
            return Err(bad(format!("{}:{} is not a frame rate", frame_rate.0, frame_rate.1)));
        }
        Ok(RawVideoDemuxer {
            source,
            track: Track {
                id: TRACK_ID,
                codec: Codec::RawVideo(format),
                kind: TrackKind::Video { width, height, display },
                extra_data: Vec::new(),
            },
            frame_rate,
            has_lines: false,
            size: Picture::raw_size(format, width, height)? as u64,
            position,
            count: 0,
        })
    }

    /// Pictures, and the seconds they take.
    pub fn frame_rate(&self) -> (u32, u32) {
        self.frame_rate
    }

    /// Where the next picture starts, `None` at the end.
    fn next_picture(&self) -> Result<Option<u64>, Error> {
        let start = if self.has_lines {
            // Nearly always this is all there is.
            let usual = self.source.read_up_to(self.position, FRAME.len() as u64 + 1)?;
            if usual.is_empty() {
                return Ok(None);
            }
            if usual.starts_with(FRAME) && usual.ends_with(b"\n") {
                self.position + usual.len() as u64
            } else {
                let (line, start) = line_at(&self.source, self.position)?
                    .filter(|(line, _)| line.split(' ').next() == Some("FRAME"))
                    .ok_or_else(|| bad(format!("no Y4M picture at byte {}", self.position)))?;
                // A picture may have parameters of its own, such as `I`.
                debug_assert!(line.len() > FRAME.len());
                start
            }
        } else {
            self.position
        };
        let is_whole = self.source.reaches(start + self.size)?;
        Ok(is_whole.then_some(start))
    }
}

/// The line that starts at `position`, and where the next one does.
fn line_at(source: &Source, position: u64) -> Result<Option<(String, u64)>, Error> {
    let data = source.read_up_to(position, MAX_LINE)?;
    let Some(length) = data.iter().position(|&byte| byte == b'\n') else {
        return Ok(None);
    };
    let line = String::from_utf8_lossy(&data[..length]).into_owned();
    Ok(Some((line, position + length as u64 + 1)))
}

/// The layout that a Y4M file calls `name`. The endings of the names for 4:2:0
/// say where the chroma samples are, which nothing here goes by.
fn chroma(name: &str) -> Option<PixelFormat> {
    Some(match name {
        "420" | "420jpeg" | "420mpeg2" | "420paldv" => PixelFormat::Yuv420p,
        "422" => PixelFormat::Yuv422p,
        "444" => PixelFormat::Yuv444p,
        "mono" => PixelFormat::Gray,
        "420p10" => PixelFormat::Yuv420p10,
        _ => return None,
    })
}

impl Demuxer for RawVideoDemuxer {
    fn tracks(&self) -> &[Track] {
        std::slice::from_ref(&self.track)
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        self.read_packet_if(&mut |_| true)
    }

    fn read_packet_if(
        &mut self,
        wants: &mut dyn FnMut(&PacketInfo) -> bool,
    ) -> Result<Option<Packet>, Error> {
        let Some(start) = self.next_picture()? else {
            return Ok(None);
        };
        let end = start + self.size;
        let units = u128::from(self.count) * u128::from(self.frame_rate.1) * 1_000_000_000;
        let nanos = units / u128::from(self.frame_rate.0);
        let pts = Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX));
        let info = PacketInfo { track: TRACK_ID, pts, keyframe: true, size: self.size };
        let data = if wants(&info) { self.source.read(start..end)? } else { Default::default() };
        self.position = end;
        self.count += 1;
        Ok(Some(Packet { track: TRACK_ID, pts, keyframe: true, data }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::Frame;
    use crate::mux::y4m::{Y4mFormat, Y4mWriter};
    use bytes::Bytes;

    fn packets(mut demuxer: RawVideoDemuxer) -> Vec<(u128, Vec<u8>)> {
        std::iter::from_fn(|| demuxer.read_packet().unwrap())
            .map(|packet| (packet.pts.as_micros(), packet.data.to_vec()))
            .collect()
    }

    fn source(data: impl Into<Vec<u8>>) -> Source {
        Bytes::from(data.into()).into()
    }

    #[test]
    fn y4m_reads_back_what_was_written() {
        let format = Y4mFormat {
            width: 5,
            height: 3,
            frame_rate: (30_000, 1001),
            pixel_aspect: PixelAspect::new(4, 3),
            full_range: Some(true),
        };
        let mut file = Vec::new();
        let mut writer = Y4mWriter::new(&mut file, format).unwrap();
        let mut expected = Vec::new();
        for number in 0..3u8 {
            let picture: Vec<u8> = (0..15 + 2 * 6).map(|n| n + 50 * number).collect();
            let raw = Picture::from_raw(PixelFormat::Yuv420p, 5, 3, &picture).unwrap();
            writer.write_frame(&Frame::try_from(raw).unwrap()).unwrap();
            expected.push((u128::from(number) * 1001 * 1000 / 30, picture));
        }
        writer.finalize().unwrap();

        let demuxer = RawVideoDemuxer::y4m(source(file.clone())).unwrap();
        let track = &demuxer.tracks()[0];
        assert_eq!(track.codec, Codec::RawVideo(PixelFormat::Yuv420p));
        let TrackKind::Video { width: 5, height: 3, display } = track.kind else {
            panic!("{:?}", track.kind)
        };
        assert_eq!(Some(display.pixel_aspect), PixelAspect::new(4, 3));
        assert_eq!(display.colour.full_range, Some(true));
        assert_eq!(demuxer.frame_rate(), (30_000, 1001));
        assert_eq!(packets(demuxer), expected);
        // Without the last bytes the last picture is none.
        file.pop();
        expected.pop();
        assert_eq!(packets(RawVideoDemuxer::y4m(source(file)).unwrap()), expected);
    }

    #[test]
    fn other_lines_and_layouts_are_read() {
        let file = b"YUV4MPEG2 H2 W2 F0:0 Ib A0:0 C444 XYSCSS=444\nFRAME Ipp\n012345678901FRAME\nabcdefghijkl";
        let demuxer = RawVideoDemuxer::y4m(source(*file)).unwrap();
        assert_eq!(demuxer.tracks()[0].codec, Codec::RawVideo(PixelFormat::Yuv444p));
        let read = packets(demuxer);
        assert_eq!(read, [(0, b"012345678901".to_vec()), (40_000, b"abcdefghijkl".to_vec())]);

        for (line, reason) in [
            ("YUV4MPEG2 W2 H2 F25:1 C411\n", "C411"),
            ("YUV4MPEG2 W2 H2 F25\n", "`F25`"),
            ("YUV4MPEG2 F25:1\n", "0x0"),
            ("YUV4MPEG2 W99999 H2 F25:1\n", "99999"),
            ("YUV4MPEG2 W2 H2 F25:0\n", "frame rate"),
            ("YUV4MPEG W2 H2\n", "not a Y4M file"),
            ("YUV4MPEG2 W2 H2", "without its first line"),
        ] {
            let error = RawVideoDemuxer::y4m(source(line)).err().unwrap().to_string();
            assert!(error.contains(reason), "{line}: {error}");
        }
        let damaged = *b"YUV4MPEG2 W2 H2 Cmono\nFRAME\n0123frame\n0123";
        let mut demuxer = RawVideoDemuxer::y4m(source(damaged)).unwrap();
        assert!(demuxer.read_packet().unwrap().is_some());
        assert!(demuxer.read_packet().unwrap_err().to_string().contains("at byte 32"));
    }

    #[test]
    fn bare_pictures_follow_one_another() {
        let read = |data: &[u8]| {
            let format = PixelFormat::Rgb24;
            packets(RawVideoDemuxer::bare(source(data), format, (2, 1), (2, 1)).unwrap())
        };
        assert_eq!(
            read(b"abcdefghijkl"),
            [(0, b"abcdef".to_vec()), (500_000, b"ghijkl".to_vec())]
        );
        assert_eq!(read(b"abcdefghijk").len(), 1);
        assert!(read(b"").is_empty());
    }
}
