//! Picture files one behind the other, as programs send them through a pipe, and as
//! `.mjpeg` files have them.
//!
//! Nothing says where one ends but the picture itself, so that this only works for
//! formats that show it: JPEG, PNG, BMP, WebP and netpbm's. Of any other the stream
//! has one.

use std::time::Duration;

use bytes::Bytes;

use super::images::{ImageFormat, StillImage};
use super::{Demuxer, Source};
use crate::codec::still::{self, StillKind};
use crate::media::{Codec, Display, Packet, PixelAspect, Track, TrackId, TrackKind};
use crate::Error;

const TRACK_ID: TrackId = TrackId(1);
/// How much is read at a time, if so much is there.
const PIECE: u64 = 1 << 16;
/// No picture is larger than this.
const MOST: usize = 1 << 30;

/// Reads pictures at a constant rate.
pub struct PictureStreamDemuxer {
    stream: Stream,
    tracks: [Track; 1],
    /// Pictures, and the seconds they take.
    frame_rate: (u32, u32),
    count: u64,
    first: Option<Bytes>,
}

impl PictureStreamDemuxer {
    /// The size and the shape of all pictures is that of the first.
    pub fn new(source: Source, frame_rate: (u32, u32)) -> Result<Self, Error> {
        if frame_rate.0 == 0 || frame_rate.1 == 0 {
            return Err(Error::Demux("a frame rate of 0".into()));
        }
        let mut stream = Stream { source, at: 0, held: Vec::new() };
        let first = stream.next_picture()?;
        let data = first.as_deref().unwrap_or(&[]);
        let codec = ImageFormat::from_bytes(data).map_or(Codec::Mjpeg, ImageFormat::codec);
        let image = StillImage::decode(data)?;
        let (width, height) = image.size();
        let display = Display {
            rotation: image.rotation,
            pixel_aspect: image.pixel_aspect.unwrap_or(PixelAspect::SQUARE),
            ..Display::default()
        };
        let kind = TrackKind::Video { width, height, display };
        let tracks = [Track { id: TRACK_ID, codec, kind, extra_data: Vec::new() }];
        Ok(PictureStreamDemuxer { stream, tracks, frame_rate, count: 0, first })
    }

    /// When picture `index` appears.
    fn time(&self, index: u64) -> Duration {
        let (pictures, seconds) = self.frame_rate;
        let units = u128::from(index) * u128::from(seconds);
        let nanoseconds = units * 1_000_000_000 / u128::from(pictures);
        Duration::from_nanos(u64::try_from(nanoseconds).unwrap_or(u64::MAX))
    }
}

impl Demuxer for PictureStreamDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        let data = match self.first.take() {
            Some(first) => Some(first),
            None => self.stream.next_picture()?,
        };
        let pts = self.time(self.count);
        self.count += 1;
        Ok(data.map(|data| Packet { track: TRACK_ID, pts, keyframe: true, data }))
    }
}

struct Stream {
    source: Source,
    /// Where `held` ends.
    at: u64,
    /// What was read and not yet handed on, from the start of a picture.
    held: Vec<u8>,
}

impl Stream {
    /// Have at least so many bytes. Returns whether there are as many.
    fn fill(&mut self, count: usize) -> Result<bool, Error> {
        while self.held.len() < count {
            if count > MOST {
                return Err(Error::Demux("a picture of more than 1 GB".into()));
            }
            let least = (count - self.held.len()) as u64;
            let piece = self.source.read_some(self.at, least, least.max(PIECE))?;
            if piece.is_empty() {
                return Ok(false);
            }
            self.at += piece.len() as u64;
            self.held.extend_from_slice(&piece);
        }
        Ok(true)
    }

    /// Have everything up to the end of the stream.
    fn fill_all(&mut self) -> Result<usize, Error> {
        while self.fill(self.held.len() + 1)? {}
        Ok(self.held.len())
    }

    /// The bytes of the next picture, nothing at the end.
    fn next_picture(&mut self) -> Result<Option<Bytes>, Error> {
        loop {
            // As much as the detection of any format looks at, if it is there.
            self.fill(HEAD)?;
            let head = &self.held[..self.held.len().min(HEAD)];
            // Some programs put a line feed or zeros behind a picture.
            let filling = head.iter().take_while(|&&byte| matches!(byte, 0 | b'\n' | b'\r')).count();
            let format = ImageFormat::from_bytes(head);
            if format.is_none() && filling > 0 {
                self.held.drain(..filling);
                continue;
            }
            if head.is_empty() {
                return Ok(None);
            }
            let end = match format {
                Some(ImageFormat::Jpeg) => self.end_of_jpeg()?,
                Some(ImageFormat::Png) => self.end_of_png()?,
                Some(ImageFormat::Bmp) => self.held.get(2..6).map(little).filter(|&size| size > 26),
                Some(ImageFormat::Webp) => {
                    let size = self.held.get(4..8).map(little);
                    size.map(|size| size.saturating_add(8).next_multiple_of(2))
                }
                Some(ImageFormat::Still(
                    StillKind::Ppm | StillKind::Pgm | StillKind::Pbm | StillKind::Pam | StillKind::Pfm,
                )) => still::netpbm_length(&self.held),
                Some(_) => None,
                None => {
                    // As after a damaged picture: go on with the next one.
                    let next = (1..head.len()).find(|&at| {
                        head[at..].starts_with(&[0xFF, 0xD8, 0xFF]) || head[at..].starts_with(b"\x89PNG")
                    });
                    let skipped = next.unwrap_or(head.len());
                    if self.at == self.held.len() as u64 {
                        return Err(Error::Demux("the stream doesn't start with a picture".into()));
                    }
                    self.held.drain(..skipped);
                    continue;
                }
            };
            let end = match end {
                // A picture that is cut off is decoded as far as it goes.
                Some(end) => if self.fill(end)? { end } else { self.held.len() },
                None => self.fill_all()?,
            };
            let rest = self.held.split_off(end);
            return Ok(Some(std::mem::replace(&mut self.held, rest).into()));
        }
    }

    /// Goes from marker to marker (ITU-T T.81, clause B.1).
    fn end_of_jpeg(&mut self) -> Result<Option<usize>, Error> {
        let mut at = 2;
        loop {
            if !self.fill(at + 4)? {
                // The end may be the last thing there is.
                let is_end = self.held.get(at..at + 2) == Some(&[0xFF, 0xD9]);
                return Ok(is_end.then_some(at + 2));
            }
            let &[first, marker, high, low] = &self.held[at..at + 4] else { unreachable!("four bytes") };
            match (first, marker) {
                (0xFF, 0xD9) => return Ok(Some(at + 2)),
                // Another one without the end of this.
                (0xFF, 0xD8) => return Ok(Some(at)),
                (0xFF, 0xFF) => at += 1,
                (0xFF, 0x01 | 0xD0..=0xD7) => at += 2,
                (0xFF, _) => at += 2 + usize::from(u16::from_be_bytes([high, low])).max(2),
                _ => at += 1,
            }
            if !matches!((first, marker), (0xFF, 0xDA) | (0..=0xFE, _)) {
                continue;
            }
            // Behind the header of a scan come its samples, where FF has a 0 behind
            // it, up to the next marker that isn't one of the marks between them.
            loop {
                if !self.fill(at + 2)? {
                    return Ok(None);
                }
                let found = self.held[at..].windows(2).position(|pair| {
                    pair[0] == 0xFF && !matches!(pair[1], 0 | 0xD0..=0xD7 | 0xFF)
                });
                match found {
                    Some(found) => {
                        at += found;
                        break;
                    }
                    None => at = self.held.len() - 1,
                }
            }
        }
    }

    /// Goes from chunk to chunk up to the last.
    fn end_of_png(&mut self) -> Result<Option<usize>, Error> {
        let mut at = 8;
        while self.fill(at + 8)? {
            let chunk = &self.held[at..at + 8];
            let length = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
            let is_last = &chunk[4..] == b"IEND";
            at = at.saturating_add(length).saturating_add(12);
            if is_last {
                return Ok(Some(at));
            }
        }
        Ok(None)
    }
}

/// Enough to know any format, with the longest header of a PNM file.
const HEAD: usize = 1024;

fn little(bytes: &[u8]) -> usize {
    bytes.iter().rev().fold(0, |sum, &byte| sum << 8 | usize::from(byte))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::jpeg::YuvKind;
    use crate::demux::Pipe;
    use crate::filter::{Picture, PixelFormat};
    use crate::mux::images::{encode_image, ImageOptions};

    fn picture(value: u8) -> Picture {
        let mut picture = Picture::new(PixelFormat::Rgb24, 33, 21).unwrap();
        let samples = picture.planes[0].iter_mut().zip(0_u32..);
        samples.for_each(|(sample, i)| *sample = (i * i / 7) as u8 ^ value);
        picture
    }

    fn file(format: ImageFormat, value: u8) -> Vec<u8> {
        encode_image(&picture(value), YuvKind::JPEG, format, &ImageOptions::default()).unwrap()
    }

    fn sizes(stream: Vec<u8>, is_pipe: bool) -> Vec<usize> {
        let source = if is_pipe {
            let pipe = Pipe::new(std::io::Cursor::new(stream));
            pipe.forget();
            pipe.go_on()
        } else {
            Bytes::from(stream).into()
        };
        let mut demuxer = PictureStreamDemuxer::new(source, (25, 1)).unwrap();
        let mut sizes = Vec::new();
        while let Some(packet) = demuxer.read_packet().unwrap() {
            assert_eq!(packet.pts, Duration::from_millis(40 * sizes.len() as u64));
            StillImage::decode(&packet.data).unwrap();
            sizes.push(packet.data.len());
        }
        sizes
    }

    #[test]
    fn pictures_are_found_one_behind_the_other() {
        use ImageFormat::*;
        for format in [Jpeg, Png, Bmp, Webp, Still(StillKind::Ppm), Still(StillKind::Pam), Still(StillKind::Pbm)] {
            let files: Vec<Vec<u8>> = (0..5).map(|i| file(format, i * 40)).collect();
            let expected: Vec<usize> = files.iter().map(Vec::len).collect();
            for is_pipe in [false, true] {
                assert_eq!(sizes(files.concat(), is_pipe), expected, "{format:?}");
            }
            // With something between them.
            assert_eq!(sizes(files.join(&b"\n"[..]), false).len(), 5, "{format:?}");
        }
    }

    #[test]
    fn formats_can_be_mixed_and_the_last_may_be_cut_off() {
        let (jpeg, png) = (file(ImageFormat::Jpeg, 0), file(ImageFormat::Png, 0));
        let cut = &jpeg[..jpeg.len() - 60];
        let stream = [&jpeg[..], &png, cut].concat();
        assert_eq!(sizes(stream, true), [jpeg.len(), png.len(), cut.len()]);
        // Without its end a JPEG picture goes up to the next one.
        let endless = &jpeg[..jpeg.len() - 2];
        assert_eq!(sizes([endless, &jpeg].concat(), false), [endless.len(), jpeg.len()]);
    }

    #[test]
    fn a_format_without_an_end_has_one_picture() {
        let file = file(ImageFormat::Still(StillKind::Tiff), 0);
        assert_eq!(sizes(file.clone(), true), [file.len()]);
    }

    #[test]
    fn something_else_is_refused() {
        for data in [&b""[..], b"\0\0\0", b"nothing of the kind"] {
            assert!(PictureStreamDemuxer::new(Bytes::from_static(data).into(), (25, 1)).is_err());
        }
    }
}
