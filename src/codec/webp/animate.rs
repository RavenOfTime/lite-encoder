//! Writing files, still and moving (sections 2.6 to 2.7).
//!
//! Of each picture only the rectangle that changes is written, and in it the
//! pixels that stay are transparent. That costs next to nothing, since they can
//! have any colour. Lossy pictures do the same by macroblock.

use std::io::{Seek, SeekFrom, Write};
use std::time::Duration;

use super::lossy::Planes;
use super::{add_chunk, encode, to_pixels, Effort};
use crate::codec::jpeg::YuvKind;
use crate::filter::Picture;
use crate::{Error, Result};

/// How long a picture can be shown, in milliseconds.
const MOST_DELAY: u64 = (1 << 24) - 1;

/// The bytes in front of the pictures of an animation.
const HEAD: usize = 12 + 8 + 10 + 8 + 6;

/// Where the flags of the `VP8X` chunk are.
const FLAGS: u64 = 20;

/// More pictures at the same time would only take memory.
const MOST_THREADS: usize = 32;

/// How a file is written.
#[derive(Debug, Clone, PartialEq)]
pub struct WebpOptions {
    /// How much is kept of the pictures, from 0 to 100, or nothing for all of it.
    pub quality: Option<f32>,
    pub effort: Effort,
    /// How often the file plays. 0 stands for without end.
    pub plays: u16,
    /// How many pictures are encoded at the same time, 0 for as many as the
    /// machine has cores. The file is the same.
    pub threads: usize,
}

impl Default for WebpOptions {
    fn default() -> Self {
        WebpOptions { quality: None, effort: Effort::Normal, plays: 0, threads: 0 }
    }
}

/// The samples of a picture.
#[derive(Clone)]
enum Samples {
    /// As in [`super::lossless`].
    Exact(Vec<u32>),
    Lossy(Planes),
}

impl Samples {
    fn has_alpha(&self) -> bool {
        match self {
            Samples::Exact(pixels) => pixels.iter().any(|pixel| pixel >> 24 != 255),
            Samples::Lossy(planes) => planes.has_alpha(),
        }
    }
}

/// A picture that is not written yet.
struct Piece {
    /// The part of it that is written: left, top, width and height.
    area: [usize; 4],
    samples: Samples,
    /// Whether what is there shows through where it is transparent.
    is_blended: bool,
    /// In milliseconds.
    start: u64,
}

/// Writes a file picture by picture. With only one it is a still picture.
pub struct WebpWriter<W: Write + Seek> {
    out: W,
    options: WebpOptions,
    width: usize,
    height: usize,
    /// What is on the canvas, once there is something.
    canvas: Option<Samples>,
    /// The last one can't be written before it is known how long it is shown.
    waiting: Vec<Piece>,
    has_alpha: bool,
    /// How many bytes there are already.
    size: u64,
}

impl<W: Write + Seek> WebpWriter<W> {
    /// Start a file for pictures of this size, at most 16,384 a side.
    pub fn new(out: W, width: u32, height: u32, options: WebpOptions) -> Result<Self> {
        super::check_size(width, height)?;
        Ok(WebpWriter {
            out,
            options,
            width: width as usize,
            height: height as usize,
            canvas: None,
            waiting: Vec::new(),
            has_alpha: false,
            size: 0,
        })
    }

    /// Add a picture in RGB, with or without alpha, or grey, that is shown from
    /// `start` on. The file counts in milliseconds. A lossy one can have all that
    /// [`can_take`](super::can_take) says, and `kind` is what its samples mean.
    pub fn write(&mut self, picture: &Picture, kind: YuvKind, start: Duration) -> Result<()> {
        if [picture.width, picture.height].map(|side| side as usize) != [self.width, self.height] {
            return Err(Error::Encode("the pictures of a WebP file have one size".into()));
        }
        let samples = match self.options.quality {
            None => Samples::Exact(to_pixels(picture)?),
            Some(_) => Samples::Lossy(Planes::new(picture, kind)?),
        };
        let start = u64::try_from((start.as_micros() + 500) / 1000).unwrap_or(u64::MAX);
        let whole = [0, 0, self.width, self.height];
        let piece = match (&self.canvas, &samples) {
            (Some(Samples::Exact(before)), Samples::Exact(now)) => {
                changed(before, now, self.width).map(|[left, top, width, height]| {
                    // The file can only have even ones for the first two.
                    let area = [left & !1, top & !1, width + left % 2, height + top % 2];
                    piece(before, now, self.width, area, start)
                })
            }
            (Some(Samples::Lossy(before)), Samples::Lossy(now)) => {
                now.changed_part(before).map(|(area, part, is_blended)| {
                    Piece { area, samples: Samples::Lossy(part), is_blended, start }
                })
            }
            _ => Some(Piece { area: whole, samples: samples.clone(), is_blended: false, start }),
        };
        let Some(piece) = piece else { return Ok(()) };
        // Of pictures at the same time the last one stays, and it may be on top
        // of what the one before has changed.
        if let Some(last) = self.waiting.last().filter(|last| last.start >= start) {
            let start = last.start;
            self.waiting.pop();
            self.canvas = Some(samples.clone());
            self.waiting.push(Piece { area: whole, samples, is_blended: false, start });
            return Ok(());
        }
        self.canvas = Some(samples);
        self.waiting.push(piece);
        if self.waiting.len() > self.threads().min(MOST_THREADS) {
            self.write_waiting(start)?;
        }
        Ok(())
    }

    fn threads(&self) -> usize {
        match self.options.threads {
            0 => std::thread::available_parallelism().map_or(1, usize::from),
            threads => threads,
        }
    }

    /// Write all pictures but one that starts at `end`.
    fn write_waiting(&mut self, end: u64) -> Result<()> {
        let count = self.waiting.partition_point(|piece| piece.start < end);
        let rest = self.waiting.split_off(count);
        let pieces = std::mem::replace(&mut self.waiting, rest);
        if self.size == 0 {
            self.write_head()?;
        }
        let bodies = self.encode_all(&pieces)?;
        let ends = pieces.iter().skip(1).map(|piece| piece.start).chain([end]);
        for ((piece, body), end) in pieces.iter().zip(&bodies).zip(ends) {
            self.has_alpha |= piece.samples.has_alpha();
            let [left, top, width, height] = piece.area;
            let delay = (end - piece.start).min(MOST_DELAY);
            let numbers = [left / 2, top / 2, width - 1, height - 1, delay as usize];
            let mut data: Vec<u8> =
                numbers.iter().flat_map(|number| number.to_le_bytes().into_iter().take(3)).collect();
            data.push(if piece.is_blended { 0 } else { 2 });
            data.extend_from_slice(body);
            let mut chunk = Vec::with_capacity(data.len() + 8);
            add_chunk(&mut chunk, b"ANMF", &data);
            self.put(&chunk)?;
        }
        Ok(())
    }

    /// The start of an animation. Its size and its flags are set at the end.
    fn write_head(&mut self) -> Result<()> {
        let mut head = b"RIFF\0\0\0\0WEBP".to_vec();
        let mut body = vec![super::ANIMATED, 0, 0, 0];
        for side in [self.width, self.height] {
            body.extend_from_slice(&(side as u32 - 1).to_le_bytes()[..3]);
        }
        add_chunk(&mut head, b"VP8X", &body);
        let mut body = vec![0; 4];
        body.extend_from_slice(&self.options.plays.to_le_bytes());
        add_chunk(&mut head, b"ANIM", &body);
        debug_assert_eq!(head.len(), HEAD);
        self.put(&head)
    }

    fn put(&mut self, data: &[u8]) -> Result<()> {
        self.out.write_all(data)?;
        self.size += data.len() as u64;
        Ok(())
    }

    /// Write what is left and give back the output. The last picture is shown
    /// until `end`.
    pub fn finish(mut self, end: Duration) -> Result<W> {
        if let (0, [piece]) = (self.size, &self.waiting[..]) {
            let chunks = encode_piece(piece, &self.options, self.threads())?;
            // Lossless pictures say themselves that they have alpha.
            let has_alpha = matches!(piece.samples, Samples::Lossy(_)) && piece.samples.has_alpha();
            let file = super::still_file(&chunks, has_alpha.then_some([self.width, self.height]))?;
            self.out.write_all(&file)?;
            self.out.flush()?;
            return Ok(self.out);
        }
        let Some(last) = self.waiting.last() else {
            return Err(Error::Encode("a WebP file without a picture".into()));
        };
        let end = u64::try_from((end.as_micros() + 500) / 1000).unwrap_or(u64::MAX);
        self.write_waiting(end.max(last.start + 1))?;
        let size = u32::try_from(self.size - 8).map_err(|_| super::too_long())?;
        self.out.seek_relative(4 - self.size as i64)?;
        self.out.write_all(&size.to_le_bytes())?;
        self.out.seek_relative(FLAGS as i64 - 8)?;
        self.out.write_all(&[super::ANIMATED | if self.has_alpha { super::HAS_ALPHA } else { 0 }])?;
        self.out.seek(SeekFrom::End(0))?;
        self.out.flush()?;
        Ok(self.out)
    }

    /// The chunks of all pictures, made at the same time.
    fn encode_all(&self, pieces: &[Piece]) -> Result<Vec<Vec<u8>>> {
        if let [piece] = pieces {
            return Ok(vec![encode_piece(piece, &self.options, self.threads())?]);
        }
        let threads = (self.threads() / pieces.len().max(1)).max(1);
        let options = &self.options;
        std::thread::scope(|scope| {
            let workers: Vec<_> =
                pieces.iter().map(|piece| scope.spawn(move || encode_piece(piece, options, threads))).collect();
            let failed = |_| Error::Encode("a picture could not be encoded".into());
            workers.into_iter().map(|worker| worker.join().map_err(failed)?).collect()
        })
    }
}

/// The rectangle in which two pictures of this width are different: left, top, width
/// and height.
pub fn changed<T: PartialEq>(before: &[T], now: &[T], width: usize) -> Option<[usize; 4]> {
    let rows = || before.chunks_exact(width).zip(now.chunks_exact(width));
    let top = rows().position(|(before, now)| before != now)?;
    let bottom = rows().rposition(|(before, now)| before != now)?;
    let (mut left, mut right) = (width, 0);
    for (before, now) in rows().take(bottom + 1).skip(top) {
        let is_other = |(before, now): (&T, &T)| before != now;
        // Only what is outside of what is known already matters.
        let first = before[..left].iter().zip(&now[..left]).position(is_other);
        left = first.unwrap_or(left);
        let last = before[right..].iter().zip(&now[right..]).rposition(is_other);
        right = last.map_or(right, |last| right + last + 1);
    }
    Some([left, top, right - left, bottom + 1 - top])
}

/// What to write of a picture that is only different in one area.
fn piece(before: &[u32], now: &[u32], across: usize, area: [usize; 4], start: u64) -> Piece {
    let [left, top, width, height] = area;
    let rows = |pixels: &[u32]| -> Vec<u32> {
        let rows = pixels.chunks_exact(across).skip(top).take(height);
        rows.flat_map(|row| &row[left..left + width]).copied().collect()
    };
    let (before, mut pixels) = (rows(before), rows(now));
    // Others would be mixed with what is there.
    let is_blended =
        before.iter().zip(&pixels).all(|(before, now)| before == now || now >> 24 == 255);
    if is_blended {
        let same = pixels.iter_mut().zip(&before).filter(|(now, before)| now == before);
        same.for_each(|(now, _)| *now = 0);
    }
    Piece { area, samples: Samples::Exact(pixels), is_blended, start }
}

/// The chunks of a picture.
fn encode_piece(piece: &Piece, options: &WebpOptions, threads: usize) -> Result<Vec<u8>> {
    match &piece.samples {
        Samples::Exact(pixels) => {
            let mut chunk = Vec::new();
            add_chunk(&mut chunk, b"VP8L", &encode::encode(pixels, piece.area[2], options.effort));
            Ok(chunk)
        }
        Samples::Lossy(planes) => planes.encode(options.quality.unwrap_or(100.0), options.effort, threads),
    }
}
