//! Motion JPEG: a video whose pictures are JPEG files.
//!
//! There is no common standard. What containers have are files as `decode`
//! reads them, but the Huffman tables may be missing, which stands for those
//! of clause K.3, and a picture may come as two files in one packet, each with
//! every other line.

use super::decode::Decoder;
use super::markers::{marker, Markers};
use super::{ChromaPlace, Component, JpegImage, JpegPicture, YuvKind};
use crate::filter::{Matrix, Range};
use crate::media::{self, Frame, Packet};
use crate::{Error, Result};

/// Decodes the pictures of a Motion JPEG track.
#[derive(Debug, Clone, Default)]
pub struct MjpegDecoder {
    decoder: Decoder,
    /// The height that the container gives, if it does.
    height: Option<u32>,
}

/// What the samples of a frame mean: those of [`super::COLOUR`], with chroma
/// where videos have it.
const FRAME_KIND: YuvKind =
    YuvKind { matrix: Matrix::Bt601, range: Range::Full, place: ChromaPlace::Left };

impl MjpegDecoder {
    /// The height of the track tells pictures from halves of them.
    pub fn new(height: Option<u32>) -> MjpegDecoder {
        MjpegDecoder { decoder: Decoder::default(), height }
    }

    /// Decode one packet.
    pub fn decode_picture(&mut self, data: &[u8]) -> Result<JpegImage> {
        let start = next_start(data, 0).ok_or(Error::Decode("a packet without a JPEG file".into()))?;
        let mut markers = Markers { data, at: start };
        let (mut first, field) = self.decoder.decode(&mut markers)?;
        let half = first.picture.height;
        // Half of the height, or of one line more.
        let is_half = match self.height {
            Some(height) => half < height && 2 * half >= height,
            None => field.is_some(),
        };
        if !is_half {
            return Ok(first);
        }
        let second = next_start(data, markers.at).map(|at| {
            self.decoder.decode(&mut Markers { data, at }).map(|(image, _)| image)
        });
        let Some(second) = second else {
            // One file is all there is, whatever the container says.
            return Ok(first);
        };
        let second = second?;
        let height = self.height.unwrap_or(half + second.picture.height);
        // The one that starts at the top comes first, unless it says not to.
        let fields = if field == Some(2) {
            [&second.picture, &first.picture]
        } else {
            [&first.picture, &second.picture]
        };
        let picture = woven(fields, height)?;
        first.picture = picture;
        first.broken = first.broken.or(second.broken);
        Ok(first)
    }
}

impl media::Decoder for MjpegDecoder {
    /// The picture in 4:2:0, with the matrix and range of [`super::COLOUR`].
    fn decode(&mut self, pkt: &Packet) -> Result<Vec<Frame>> {
        // AVI files have empty packets where a picture stays.
        if pkt.data.is_empty() {
            return Ok(Vec::new());
        }
        let image = self.decode_picture(&pkt.data)?;
        let frame = Frame::try_from(image.picture.to_video(FRAME_KIND)?)?;
        let concealed_macroblocks = u32::from(image.broken.is_some());
        Ok(vec![Frame { pts: pkt.pts, concealed_macroblocks, ..frame }])
    }

    fn flush(&mut self) -> Result<Vec<Frame>> {
        Ok(Vec::new())
    }
}

/// Where the next file starts, from `at` on.
fn next_start(data: &[u8], at: usize) -> Option<usize> {
    let rest = data.get(at..)?;
    rest.windows(3).position(|bytes| bytes == [0xFF, marker::SOI, 0xFF]).map(|found| at + found)
}

/// One picture of the lines of two in turn.
fn woven([top, bottom]: [&JpegPicture; 2], height: u32) -> Result<JpegPicture> {
    let shape = |picture: &JpegPicture| {
        let factors = picture.components.iter().map(|c| (c.across, c.down)).collect::<Vec<_>>();
        (picture.width, picture.colours, factors)
    };
    if shape(top) != shape(bottom) || bottom.height > top.height {
        return Err(Error::Decode("the two fields of a JPEG picture do not fit".into()));
    }
    let most = top.largest_factors().1;
    let components = top.components.iter().zip(&bottom.components).map(|(top, bottom)| {
        let rows = (height * u32::from(top.down)).div_ceil(most.into());
        let width = top.width as usize;
        let mut samples = Vec::with_capacity(width * rows as usize);
        for y in 0..rows as usize {
            let field = if y % 2 == 0 { top } else { bottom };
            // A field may have a line less than half the picture needs.
            let y = (y / 2).min(field.height as usize - 1);
            samples.extend_from_slice(&field.samples[y * field.stride..][..width]);
        }
        Component { height: rows, stride: width, samples, ..top.clone() }
    });
    Ok(JpegPicture { height, components: components.collect(), ..top.clone() })
}

/// The files in a stream of nothing else, as `.mjpeg` files are.
pub fn split_pictures(data: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut at = 0;
    std::iter::from_fn(move || {
        let start = next_start(data, at)?;
        let mut markers = Markers { data, at: start + 2 };
        // Segments are passed over whole: some have a small picture inside.
        at = loop {
            match markers.next_segment() {
                Ok(Some(segment)) if segment.marker == marker::EOI => break markers.at,
                Ok(Some(segment)) if segment.marker == marker::SOI => break markers.at - 2,
                Ok(Some(_)) => {}
                Ok(None) => break data.len(),
                // A damaged length: go on with whatever follows.
                Err(_) => {}
            }
        };
        Some(&data[start..at])
    })
}
