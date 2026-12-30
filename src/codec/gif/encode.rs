//! Writing GIF files, still and moving.
//!
//! Only the rectangle that changes is written for each picture, and in it the
//! pixels that stay are transparent where that makes the data shorter.

use std::io::Write;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::lzw::{self, Choice};
use super::palette::{Matcher, Palette, PaletteMaker, MOST_COLOURS};
use crate::filter::{Picture, PixelFormat};
use crate::{Error, Result};

/// The least delay between two pictures, in hundredths of a second. Browsers
/// show pictures with a shorter one much too slowly.
const LEAST_DELAY: u64 = 2;

/// How much memory the pictures may take that are in work at the same time.
const MOST_MEMORY: usize = 128 << 20;

/// What a pixel of such a picture takes: its colour, whether it is drawn, with
/// which index, and how it can be written.
const BYTES_A_PIXEL: usize = 8;

/// The ordered dither of B. Bayer ("An Optimum Method for Two-Level Rendition
/// of Continuous-Tone Pictures", IEEE International Conference on
/// Communications, 1973), 8 by 8.
pub(crate) const BAYER: [[u8; 8]; 8] = [
    [0, 32, 8, 40, 2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
];

/// How colours between those of the palette are shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Dither {
    /// The nearest colour. Smooth areas get steps.
    None,
    /// A fixed pattern, which stays where it is from picture to picture.
    #[default]
    Ordered,
    /// The error goes on to the pixels around, after R. Floyd and L. Steinberg
    /// ("An Adaptive Algorithm for Spatial Greyscale", Proceedings of the SID,
    /// 1976). The best to look at, and the largest file.
    ErrorDiffusion,
}

/// How a GIF file is written.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GifOptions {
    pub dither: Dither,
    /// One palette for all pictures, from a [`PaletteMaker`] that has seen
    /// them. Without it every picture gets its own.
    pub palette: Option<Palette>,
    /// A pixel stays as it is until one of its channels has changed by more
    /// than this. A few steps take the noise of a film out of the file.
    pub tolerance: u8,
    /// How often the file plays. 0 stands for without end.
    pub plays: u32,
    /// How many threads work on it. 0 stands for as many as there are cores.
    /// The file is the same with any number.
    pub threads: usize,
}

impl PaletteMaker {
    /// Count the colours of a picture in RGB, with or without alpha, or grey.
    pub fn add_picture(&mut self, picture: &Picture) -> Result<()> {
        let pixels = read_pixels(picture)?;
        self.has_clear |= pixels.iter().any(|pixel| pixel.is_none());
        self.pictures += 1;
        self.add(pixels.into_iter().flatten());
        Ok(())
    }

    /// The palette for all pictures so far.
    pub fn finish(&self) -> Palette {
        // One colour of the table stands for transparent pixels.
        let has_clear = self.has_clear || self.pictures > 1;
        self.choose(MOST_COLOURS - usize::from(has_clear))
    }
}

/// The pixels of a picture. Those less than half opaque are `None`.
fn read_pixels(picture: &Picture) -> Result<Vec<Option<[u8; 3]>>> {
    let (size, [red, green, blue]) = match picture.format {
        PixelFormat::Gray => (1, [0; 3]),
        PixelFormat::Rgb24 => (3, [0, 1, 2]),
        PixelFormat::Rgba => (4, [0, 1, 2]),
        PixelFormat::Bgra => (4, [2, 1, 0]),
        other => return Err(Error::Encode(format!("GIF is made from RGB or grey, not {other:?}"))),
    };
    let (width, height) = (picture.width as usize, picture.height as usize);
    let mut pixels = Vec::with_capacity(width * height);
    for row in picture.planes[0].chunks(picture.strides[0]).take(height) {
        let row = &row[..width * size];
        pixels.extend(row.chunks_exact(size).map(|pixel| {
            let is_shown = pixel.get(3).is_none_or(|&alpha| alpha >= 128);
            is_shown.then(|| [pixel[red], pixel[green], pixel[blue]])
        }));
    }
    Ok(pixels)
}

/// A picture that is not written yet.
struct Waiting {
    pixels: Vec<Option<[u8; 3]>>,
    /// The colours it is drawn with already.
    palette: Option<Arc<Palette>>,
    /// In hundredths of a second.
    start: u64,
}

/// A picture of which all is known that it takes to write it.
struct Due {
    picture: Waiting,
    /// In hundredths of a second.
    delay: u64,
    /// The pixels that are transparent in the next picture.
    gaps: Vec<usize>,
}

/// Chooses the colours of one picture after the other.
#[derive(Default)]
struct Painter {
    /// For the palette of the file.
    matcher: Option<Matcher>,
    maker: Option<PaletteMaker>,
}

/// A picture in the colours of a palette.
struct Painted {
    is_drawn: Vec<bool>,
    /// The colours of the drawn pixels.
    indices: Vec<u8>,
    /// The palette, if it is not that of the file.
    own: Option<Palette>,
}

/// The part of a picture that goes into the file.
struct Piece {
    area: Area,
    samples: Vec<Choice>,
    transparent: Option<u8>,
    table: ColourTable,
    is_own: bool,
    delay: u64,
    /// The area is empty when the next picture comes.
    goes: bool,
}

/// Writes a GIF file, picture by picture.
pub struct GifWriter<W: Write> {
    out: W,
    width: usize,
    height: usize,
    options: GifOptions,
    /// One for each thread.
    painters: Vec<Painter>,
    /// What the canvas shows: the colours of the palettes, with their index in
    /// the palette of the file.
    canvas: Vec<Option<([u8; 3], u8)>>,
    /// The colours that those stand for. It is ahead of `canvas` by the
    /// pictures in work.
    meant: Vec<Option<[u8; 3]>>,
    /// How many pictures are drawn and compressed together.
    most_due: usize,
    due: Vec<Due>,
    /// The last two pictures. The next one decides how long a picture is shown
    /// and what happens to it afterwards, and as long as it is the last it may
    /// be replaced.
    before: Option<Waiting>,
    last: Option<Waiting>,
}

impl<W: Write> GifWriter<W> {
    /// Start a file for pictures of this size, at most 65,535 a side.
    pub fn new(mut out: W, width: u32, height: u32, options: GifOptions) -> Result<Self> {
        let sides = [width, height].map(|side| u16::try_from(side).unwrap_or(0));
        if sides.contains(&0) {
            return Err(Error::Encode(format!("GIF has no pictures of {width}x{height}")));
        }
        // 18 and 19: the header, and the size of the canvas.
        let mut head = b"GIF89a".to_vec();
        head.extend(sides.iter().flat_map(|side| side.to_le_bytes()));
        let palette = options.palette.as_ref();
        let table = palette.map(|palette| colour_table(&palette.colours));
        // No palette still states the 8 bits a channel of the pictures.
        head.extend([0x70 | table.as_ref().map_or(0, |table| 0x80 | table.size_bits), 0, 0]);
        head.extend(table.iter().flat_map(|table| &table.bytes));
        if options.plays != 1 {
            // The extension of Netscape 2.0: the times after the first.
            let again = u16::try_from(options.plays.saturating_sub(1)).unwrap_or(u16::MAX);
            head.extend(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01");
            head.extend(again.to_le_bytes());
            head.push(0);
        }
        out.write_all(&head)?;
        let (width, height) = (width as usize, height as usize);
        let threads = match options.threads {
            0 => std::thread::available_parallelism().map_or(1, usize::from),
            threads => threads,
        };
        // Two for each thread, as some take longer than others.
        let most_due = if threads == 1 { 1 } else { 2 * threads };
        Ok(Self {
            out,
            width,
            height,
            options,
            painters: (0..threads).map(|_| Painter::default()).collect(),
            canvas: vec![None; width * height],
            meant: vec![None; width * height],
            most_due: most_due.min(MOST_MEMORY / (BYTES_A_PIXEL * width * height)).max(1),
            due: Vec::new(),
            before: None,
            last: None,
        })
    }

    /// Add a picture in RGB, with or without alpha, or grey, that is shown from
    /// `start` on. The file counts in hundredths of a second, and of pictures
    /// closer than two of them only the last is kept.
    pub fn write(&mut self, picture: &Picture, start: Duration) -> Result<()> {
        self.take(picture, start, None)
    }

    /// The same for a picture that has no other colours than those of a
    /// palette, and is to be written with that.
    pub fn write_drawn(
        &mut self,
        picture: &Picture,
        start: Duration,
        palette: Arc<Palette>,
    ) -> Result<()> {
        self.take(picture, start, Some(palette))
    }

    fn take(
        &mut self,
        picture: &Picture,
        start: Duration,
        palette: Option<Arc<Palette>>,
    ) -> Result<()> {
        if [picture.width, picture.height].map(|side| side as usize) != [self.width, self.height] {
            return Err(Error::Encode("the pictures of a GIF have one size".into()));
        }
        let pixels = read_pixels(picture)?;
        let start = hundredths(start);
        let Some(last) = &mut self.last else {
            self.last = Some(Waiting { pixels, palette, start });
            return Ok(());
        };
        if start < last.start {
            return Err(Error::Encode("the pictures of a GIF come in the order of time".into()));
        }
        if start - last.start < LEAST_DELAY {
            (last.pixels, last.palette) = (pixels, palette);
        } else if last.pixels != pixels {
            self.put_before()?;
            self.before = self.last.replace(Waiting { pixels, palette, start });
        }
        Ok(())
    }

    /// Write the last pictures, shown until `end`, and close the file.
    pub fn finish(mut self, end: Duration) -> Result<W> {
        self.put_before()?;
        let Some(last) = self.last.take() else {
            return Err(Error::Encode("a GIF needs a picture".into()));
        };
        let delay = hundredths(end).saturating_sub(last.start).max(LEAST_DELAY);
        self.due.push(Due { picture: last, delay, gaps: Vec::new() });
        self.put_due()?;
        // 27: the trailer.
        self.out.write_all(&[0x3B])?;
        self.out.flush()?;
        Ok(self.out)
    }

    /// All is known about the last picture but one.
    fn put_before(&mut self) -> Result<()> {
        if let (Some(picture), Some(last)) = (self.before.take(), &self.last) {
            let delay = last.start - picture.start;
            let next = last.pixels.iter().enumerate();
            let gaps: Vec<_> = next.filter(|(_, pixel)| pixel.is_none()).map(|(at, _)| at).collect();
            // How much such a picture takes away is only known once it is drawn.
            let is_end = !gaps.is_empty();
            self.due.push(Due { picture, delay, gaps });
            if is_end || self.due.len() >= self.most_due {
                self.put_due()?;
            }
        }
        Ok(())
    }

    /// Write the pictures that are due.
    ///
    /// What of a picture has to be drawn, and what it leaves on the canvas,
    /// depends on the one before it. The long work in between and afterwards
    /// does not, and is done for all of them at the same time.
    fn put_due(&mut self) -> Result<()> {
        let due = std::mem::take(&mut self.due);
        let is_drawn: Vec<_> = due.iter().map(|due| self.changes(&due.picture.pixels)).collect();
        let (width, options) = (self.width, &self.options);
        let jobs = due.iter().zip(is_drawn).collect();
        let painted = share(&mut self.painters, jobs, |painter, (due, is_drawn)| {
            painter.paint(&due.picture, is_drawn, width, options)
        })?;
        let pieces = due.iter().zip(painted).map(|(due, painted)| self.place(due, painted?));
        let pieces = pieces.collect::<Result<Vec<_>>>()?;
        for bytes in share(&mut self.painters, pieces, |_, piece| piece.into_bytes())? {
            self.out.write_all(&bytes)?;
        }
        Ok(())
    }

    /// The pixels of a picture that the canvas does not show yet.
    fn changes(&mut self, pixels: &[Option<[u8; 3]>]) -> Vec<bool> {
        // What the canvas shows already stays. It never shows anything where
        // the picture is transparent: the picture before saw to that.
        let tolerance = self.options.tolerance;
        let change = |(meant, pixel): (&mut Option<[u8; 3]>, &Option<[u8; 3]>)| {
            let is_drawn = match (&meant, pixel) {
                (_, None) => false,
                (None, _) => true,
                (Some(meant), Some(pixel)) => {
                    let mut changes = meant.iter().zip(pixel).map(|(a, b)| a.abs_diff(*b));
                    changes.any(|change| change > tolerance)
                }
            };
            if is_drawn {
                *meant = *pixel;
            }
            is_drawn
        };
        self.meant.iter_mut().zip(pixels).map(change).collect()
    }

    /// Put a picture on the canvas, and say what of it goes into the file.
    fn place(&mut self, due: &Due, painted: Painted) -> Result<Piece> {
        let Painted { is_drawn, indices, own } = painted;
        let is_own = own.is_some();
        let Some(palette) = own.as_ref().or(self.options.palette.as_ref()) else {
            return Err(Error::Encode("a GIF needs a palette".into()));
        };
        let colours = &palette.colours;
        if colours.is_empty() && is_drawn.contains(&true) {
            return Err(Error::Encode("the palette has no colours".into()));
        }
        let transparent = u8::try_from(colours.len()).ok();
        if transparent.is_none() && due.picture.pixels.contains(&None) {
            return Err(Error::Encode("the palette has no room for transparent pixels".into()));
        }
        let same = Choice { sample: transparent.unwrap_or(0), is_same: true };
        let mut choices = vec![same; is_drawn.len()];
        if !is_own {
            for (choice, shown) in choices.iter_mut().zip(&self.canvas) {
                if let Some((_, index)) = shown {
                    choice.sample = *index;
                }
            }
        }
        // The rectangle around everything that changes.
        let mut area = Area { columns: self.width..0, rows: self.height..0 };
        for (at, _) in is_drawn.iter().enumerate().filter(|(_, &is_drawn)| is_drawn) {
            let index = indices[at];
            let colour = colours[usize::from(index)];
            let is_same = self.canvas[at].is_some_and(|(shown, _)| shown == colour);
            choices[at] = Choice { sample: index, is_same };
            self.canvas[at] = Some((colour, index));
            if !is_same {
                area.add(at % self.width, at / self.width);
            }
        }
        // Where the next picture is transparent, this one must go.
        let mut goes = false;
        for &at in &due.gaps {
            if self.canvas[at].is_some() {
                goes = true;
                area.add(at % self.width, at / self.width);
            }
        }
        if area.columns.is_empty() {
            area = Area { columns: 0..1, rows: 0..1 };
        }
        let mut samples = Vec::with_capacity(area.columns.len() * area.rows.len());
        for row in area.rows.clone() {
            samples.extend_from_slice(&choices[row * self.width..][area.columns.clone()]);
        }
        if transparent.is_none() {
            samples.iter_mut().for_each(|choice| choice.is_same = false);
        }
        if goes {
            for row in area.rows.clone() {
                self.canvas[row * self.width..][area.columns.clone()].fill(None);
                self.meant[row * self.width..][area.columns.clone()].fill(None);
            }
        }
        let table = colour_table(colours);
        Ok(Piece { area, samples, transparent, table, is_own, delay: due.delay, goes })
    }
}

impl Painter {
    /// Choose a colour for all pixels that have to be drawn.
    fn paint(
        &mut self,
        picture: &Waiting,
        is_drawn: Vec<bool>,
        width: usize,
        options: &GifOptions,
    ) -> Result<Painted> {
        let mut dither = options.dither;
        let own = if let Some(palette) = &picture.palette {
            dither = Dither::None;
            (options.palette.as_ref() != Some(&**palette)).then(|| Palette::clone(palette))
        } else if options.palette.is_none() {
            let maker = self.maker.get_or_insert_with(PaletteMaker::new);
            maker.clear();
            let drawn = picture.pixels.iter().zip(&is_drawn).filter(|(_, &is_drawn)| is_drawn);
            maker.add(drawn.filter_map(|(&pixel, _)| pixel));
            let is_whole = is_drawn.iter().all(|&is_drawn| is_drawn);
            Some(maker.choose(MOST_COLOURS - usize::from(!is_whole)))
        } else {
            None
        };
        let mut indices = vec![0; is_drawn.len()];
        let mut of_own = own.as_ref().map(Matcher::new);
        let matcher = match (&mut of_own, &options.palette) {
            (Some(matcher), _) => Some(matcher),
            (None, Some(palette)) => {
                Some(self.matcher.get_or_insert_with(|| Matcher::new(palette)))
            }
            (None, None) => None,
        };
        if let Some(matcher) = matcher.filter(|matcher| matcher.has_colours()) {
            choose_colours(dither, matcher, width, &picture.pixels, &is_drawn, &mut indices);
        }
        Ok(Painted { is_drawn, indices, own })
    }
}

impl Piece {
    /// 23: the delay, the transparent index, and what happens afterwards: 1
    /// leaves the picture, 2 takes it away. A time that the field cannot hold
    /// goes on with transparent pictures, and only the last one takes the area
    /// away.
    fn into_bytes(self) -> Vec<u8> {
        let Piece { area, mut samples, transparent, table, is_own, delay, goes } = self;
        let mut out = Vec::new();
        let mut left = delay;
        let mut next_delay = || {
            let part = left.min(u64::from(u16::MAX));
            left -= part;
            let disposal = if goes && left == 0 { 2 } else { 1 };
            (part > 0).then_some((part as u16, disposal))
        };
        if let Some((part, disposal)) = next_delay() {
            put_control(&mut out, disposal, part, transparent);
            put_image(&mut out, &area, &samples, transparent, &table, is_own);
        }
        samples.fill(Choice { sample: 0, is_same: true });
        while let Some((part, disposal)) = next_delay() {
            put_control(&mut out, disposal, part, Some(0));
            put_image(&mut out, &area, &samples, Some(0), &colour_table(&[]), true);
        }
        out
    }
}

/// Do every job, with a thread for each of the workers, and give the results in
/// the order of the jobs.
fn share<S: Send, J: Send, T: Send>(
    workers: &mut [S],
    jobs: Vec<J>,
    work: impl Fn(&mut S, J) -> T + Sync,
) -> Result<Vec<T>> {
    let threads = workers.len().min(jobs.len());
    if threads <= 1 {
        let worker = &mut workers[0];
        return Ok(jobs.into_iter().map(|job| work(worker, job)).collect());
    }
    let jobs = Mutex::new(jobs.into_iter().enumerate());
    let next = || jobs.lock().ok().and_then(|mut jobs| jobs.next());
    let work = |worker: &mut S| {
        let results = std::iter::from_fn(next).map(|(at, job)| (at, work(worker, job)));
        results.collect::<Vec<_>>()
    };
    let mut done = std::thread::scope(|scope| {
        let start = |worker| scope.spawn(|| work(worker));
        let workers: Vec<_> = workers[..threads].iter_mut().map(start).collect();
        let mut done = Vec::new();
        for worker in workers {
            let failed = |_| Error::Encode("a picture could not be encoded".into());
            done.extend(worker.join().map_err(failed)?);
        }
        Ok::<_, Error>(done)
    })?;
    done.sort_unstable_by_key(|&(at, _)| at);
    Ok(done.into_iter().map(|(_, result)| result).collect())
}

fn hundredths(time: Duration) -> u64 {
    ((time.as_millis() + 5) / 10) as u64
}

/// The colours that stand for the drawn pixels.
fn choose_colours(
    dither: Dither,
    matcher: &mut Matcher,
    width: usize,
    pixels: &[Option<[u8; 3]>],
    is_drawn: &[bool],
    indices: &mut [u8],
) {
    let rows = pixels.chunks(width).zip(is_drawn.chunks(width)).zip(indices.chunks_mut(width));
    match dither {
        Dither::None => {
            for ((pixels, is_drawn), indices) in rows {
                for (x, index) in indices.iter_mut().enumerate().filter(|&(x, _)| is_drawn[x]) {
                    *index = matcher.nearest(pixels[x].unwrap_or_default());
                }
            }
        }
        Dither::Ordered => {
            for (y, ((pixels, is_drawn), indices)) in rows.enumerate() {
                for (x, index) in indices.iter_mut().enumerate().filter(|&(x, _)| is_drawn[x]) {
                    let colour = pixels[x].unwrap_or_default();
                    *index = matcher.nearest(colour);
                    if let Some((other, part)) = partner(matcher, colour, *index) {
                        if part * 128.0 > f32::from(2 * BAYER[y % 8][x % 8] + 1) {
                            *index = other;
                        }
                    }
                }
            }
        }
        Dither::ErrorDiffusion => {
            // Sixteenths of steps, for this row and the next, with a pixel
            // more on both sides.
            let mut errors = vec![[0_i32; 3]; width + 2];
            let mut below = errors.clone();
            for ((pixels, is_drawn), indices) in rows {
                below.fill([0; 3]);
                for (x, index) in indices.iter_mut().enumerate().filter(|&(x, _)| is_drawn[x]) {
                    let error = errors[x + 1];
                    let colour = pixels[x].unwrap_or_default();
                    let wanted: [i32; 3] = std::array::from_fn(|i| {
                        (i32::from(colour[i]) + ((error[i] + 8) >> 4)).clamp(0, 255)
                    });
                    *index = matcher.nearest(wanted.map(|value| value as u8));
                    let found = matcher.colour(*index);
                    for i in 0..3 {
                        let error = wanted[i] - i32::from(found[i]);
                        errors[x + 2][i] += 7 * error;
                        below[x][i] += 3 * error;
                        below[x + 1][i] += 5 * error;
                        below[x + 2][i] += error;
                    }
                }
                std::mem::swap(&mut errors, &mut below);
            }
        }
    }
}

/// The colour on the other side of `colour` from its nearest one, and the part
/// of it, from 0 to 1, that a mixture of the two needs.
fn partner(matcher: &mut Matcher, colour: [u8; 3], nearest: u8) -> Option<(u8, f32)> {
    let from = matcher.colour(nearest).map(i32::from);
    let error: [i32; 3] = std::array::from_fn(|i| i32::from(colour[i]) - from[i]);
    if error == [0; 3] {
        // Drawings whose colours are all there stay as they are.
        return None;
    }
    for reach in [1, 2, 4] {
        let beyond = std::array::from_fn(|i| {
            (i32::from(colour[i]) + reach * error[i]).clamp(0, 255) as u8
        });
        let other = matcher.nearest(beyond);
        if other != nearest {
            let to = matcher.colour(other).map(i32::from);
            let way: [i32; 3] = std::array::from_fn(|i| to[i] - from[i]);
            let along: i32 = way.iter().zip(error).map(|(way, error)| way * error).sum();
            let length: i32 = way.iter().map(|way| way * way).sum();
            return Some((other, along as f32 / length as f32));
        }
    }
    None
}

/// A rectangle of the canvas.
struct Area {
    columns: Range<usize>,
    rows: Range<usize>,
}

impl Area {
    fn add(&mut self, x: usize, y: usize) {
        self.columns = self.columns.start.min(x)..self.columns.end.max(x + 1);
        self.rows = self.rows.start.min(y)..self.rows.end.max(y + 1);
    }
}

/// A table of colours as the file has it.
struct ColourTable {
    /// The table has two to the power of this plus 1 colours.
    size_bits: u8,
    bytes: Vec<u8>,
}

/// 19 and 22: the table for some colours and, where there is room, one more
/// for the transparent index.
fn colour_table(colours: &[[u8; 3]]) -> ColourTable {
    let count = (colours.len() + 1).clamp(2, MOST_COLOURS).next_power_of_two();
    let mut bytes = colours.concat();
    bytes.resize(3 * count, 0);
    ColourTable { size_bits: count.trailing_zeros() as u8 - 1, bytes }
}

/// 23: the graphic control extension.
fn put_control(out: &mut Vec<u8>, disposal: u8, delay: u16, transparent: Option<u8>) {
    out.extend([0x21, 0xF9, 4, (disposal << 2) | u8::from(transparent.is_some())]);
    out.extend(delay.to_le_bytes());
    out.extend([transparent.unwrap_or(0), 0]);
}

/// 20 to 22: a picture, with its place and maybe its own table.
fn put_image(
    out: &mut Vec<u8>,
    area: &Area,
    samples: &[Choice],
    transparent: Option<u8>,
    table: &ColourTable,
    is_own: bool,
) {
    let place = [area.columns.start, area.rows.start, area.columns.len(), area.rows.len()];
    out.push(0x2C);
    out.extend(place.iter().flat_map(|&value| (value as u16).to_le_bytes()));
    out.push(if is_own { 0x80 | table.size_bits } else { 0 });
    if is_own {
        out.extend(&table.bytes);
    }
    // Appendix F: codes of black and white pictures start with 2 bits too.
    let first_size = (u32::from(table.size_bits) + 1).max(2);
    out.push(first_size as u8);
    // 15: blocks of at most 255 bytes, and an empty one.
    for block in lzw::compress(samples, transparent.unwrap_or(0), first_size).chunks(255) {
        out.push(block.len() as u8);
        out.extend(block);
    }
    out.push(0);
}
