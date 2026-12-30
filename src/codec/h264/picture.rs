//! Decoded pictures as others predict from them.
//!
//! A reference picture is filled row by row while it is decoded, and other
//! pictures may read the rows that are there. Which pictures are references,
//! and in what order, is up to [`super::dpb`].

use std::sync::Arc;

use super::format::{Chroma, SampleFormat};
use super::inter::{Tiles, TILE};
use super::state::NO_REF;
use super::turns;
use crate::codec::frame_threads::{BandWriter, Bands, Stash};

/// What a coded picture is: a whole frame, or one of the two fields an
/// interlaced frame consists of. The top field has lines 0, 2, 4 and so on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Structure {
    Frame,
    Top,
    Bottom,
}

impl Structure {
    /// One bit for the top field and one for the bottom field.
    pub fn mask(self) -> u8 {
        match self {
            Self::Top => 1,
            Self::Bottom => 2,
            Self::Frame => 3,
        }
    }

    /// 0 for a top field and 1 for a bottom field. A frame starts with line 0
    /// too.
    pub fn parity(self) -> usize {
        usize::from(self == Self::Bottom)
    }

    /// The other field of the frame.
    pub fn opposite(self) -> Self {
        match self {
            Self::Top => Self::Bottom,
            Self::Bottom => Self::Top,
            Self::Frame => Self::Frame,
        }
    }
}

/// The motion a reference picture leaves behind for direct prediction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColocatedMb {
    /// The picture each 8x8 block was predicted from: its `Picture::id`, or in
    /// interlaced video its [`RefPicture::name`]. Only valid where `ref_idx`
    /// is not `NO_REF`.
    pub ref_id: [u32; 4],
    /// The index that block used, or `NO_REF` when it was intra.
    pub ref_idx: [i8; 4],
    /// Per 4x4 block.
    pub mv: [[i16; 2]; 16],
}

impl ColocatedMb {
    /// An intra or uncovered macroblock: no reference and zero vectors.
    pub const EMPTY: ColocatedMb = ColocatedMb {
        ref_id: [0; 4],
        ref_idx: [NO_REF; 4],
        mv: [[0; 2]; 16],
    };
}

/// Lines per macroblock row in each plane, 4:2:0.
pub const MB_LINES: [usize; 3] = [16, 8, 8];

/// One macroblock row of a finished picture: deblocked samples, and the motion
/// direct prediction reads.
///
/// The samples lie in tiles of [`TILE`] columns, all lines of the first one,
/// then all of the second one. The rows of a block to predict from are then
/// next to each other in memory, which the processor notices: it loads the
/// lower ones in advance. In whole lines each row of the block is at a place of
/// its own, and prediction waits for one after the other.
///
/// More rows to a band would mean fewer blocks that lie in two of them, but a
/// picture that waits for a row would also wait for the others of its band.
#[derive(Debug, Default)]
pub struct Band {
    luma: Vec<[u8; TILE]>,
    /// Half a tile of Cb and beside it the same place in Cr: they are always
    /// read together.
    chroma: Vec<[u8; TILE]>,
    /// The planes of a picture in any but the common format, line by line. The
    /// two above are empty then.
    wide: [Vec<u16>; 3],
    /// How many lines of each plane are there.
    written: [usize; 3],
    /// One entry per macroblock.
    pub motion: Vec<ColocatedMb>,
    /// For each macroblock pair that starts in this row, whether it is two
    /// field macroblocks. Empty if the picture is not coded in pairs.
    field_pairs: Vec<bool>,
}

impl Band {
    /// An empty band with room for `width_mbs` macroblocks, in a used buffer if
    /// there is one. Samples it held before stay until others replace them.
    fn empty(spare: Option<Band>, format: SampleFormat, width_mbs: usize) -> Self {
        let mut band = spare.unwrap_or_default();
        if format.is_common() {
            let tiles = (width_mbs * MB_LINES[0]).div_ceil(TILE);
            band.luma.resize(tiles * MB_LINES[0], [128; TILE]);
            band.chroma.resize(tiles * MB_LINES[1], [128; TILE]);
        } else {
            for (plane, (columns, lines)) in format.mb_sizes().into_iter().enumerate() {
                band.wide[plane].resize(width_mbs * columns * lines, format.grey(plane));
            }
        }
        band.written = [0; 3];
        band.motion.clear();
        band.motion.reserve_exact(width_mbs);
        band.field_pairs.clear();
        band
    }

    /// A band nothing was decoded into: mid-grey, without motion.
    ///
    /// Mid-grey rather than black: a picture that is somehow displayed without
    /// being decoded is then visibly wrong rather than plausibly dark.
    fn grey(spare: Option<Band>, format: SampleFormat, width_mbs: usize) -> Self {
        let mut band = Self::empty(spare, format, width_mbs);
        band.luma.fill([128; TILE]);
        band.chroma.fill([128; TILE]);
        for (plane, samples) in band.wide.iter_mut().enumerate() {
            samples.fill(format.grey(plane));
        }
        band.motion.resize(width_mbs, ColocatedMb::EMPTY);
        band
    }

    /// Appends whole lines of `width` samples to a plane.
    fn put(&mut self, plane: usize, width: usize, samples: &[u8]) {
        let from = self.written[plane];
        self.written[plane] += samples.len() / width;
        match plane {
            0 => put_lines::<TILE>(&mut self.luma, MB_LINES[0], (from, 0), width, samples),
            _ => {
                let side = (plane - 1) * CHROMA_PART;
                put_lines::<CHROMA_PART>(&mut self.chroma, MB_LINES[1], (from, side), width, samples);
            }
        }
    }

    /// The same in any but the common format.
    fn put_wide(&mut self, plane: usize, width: usize, samples: &[u16]) {
        let from = self.written[plane];
        self.written[plane] += samples.len() / width;
        self.wide[plane][from * width..][..samples.len()].copy_from_slice(samples);
    }

    /// Both chroma planes if the band has `LINES` lines of them, or luma.
    #[inline(always)]
    fn samples<const LINES: usize>(&self) -> &[[u8; TILE]] {
        if LINES == MB_LINES[0] {
            &self.luma
        } else {
            &self.chroma
        }
    }
}

/// How many columns of each chroma plane a tile has.
const CHROMA_PART: usize = TILE / 2;

/// How many columns a tile has of a plane with so many lines to a band.
const fn part<const LINES: usize>() -> usize {
    if LINES == MB_LINES[0] { TILE } else { CHROMA_PART }
}

/// Puts whole lines of a plane of `width` columns into tiles of `size` lines,
/// from line `line` on and `PART` samples per tile, at `side` of its line.
fn put_lines<const PART: usize>(
    tiles: &mut [[u8; TILE]],
    size: usize,
    (line, side): (usize, usize),
    width: usize,
    samples: &[u8],
) {
    for (tile, x) in tiles.chunks_exact_mut(size).zip((0..width).step_by(PART)) {
        let rows = tile[line..].iter_mut().zip(samples.chunks_exact(width));
        for (to, row) in rows {
            let to = &mut to[side..][..PART];
            match row[x..].first_chunk::<PART>() {
                Some(from) => to.copy_from_slice(from),
                // The last tile can be wider than what is left.
                None => to[..width - x].copy_from_slice(&row[x..]),
            }
        }
    }
}

/// A picture that others can predict from: what orders it among them, and a
/// share in its samples, which may still be on their way.
///
/// Dimensions are the *coded* ones, a whole number of macroblocks. The
/// display rectangle is usually smaller: 1080 is not a multiple of 16, so
/// every 1080p stream codes 1088 lines and crops eight of them away. Cropping
/// happens on the way out, in [`super::window::Finished`], because prediction
/// and deblocking work on coded samples throughout.
#[derive(Debug, Clone)]
pub struct Picture {
    /// Identifies this picture for direct prediction, independently of any
    /// buffer position it occupies.
    pub id: u32,
    width_mbs: usize,
    height_mbs: usize,
    /// The bands of the frame, or of its top field if it was decoded as two
    /// fields.
    bands: Arc<Bands<Band>>,
    /// Those of the bottom field, if it was decoded as two fields.
    bottom: Option<Arc<Bands<Band>>>,
    format: SampleFormat,
    /// Cb and Cr, if the planes are coded like three grey pictures. This one is
    /// luma then.
    others: Option<Box<[Picture; 2]>>,
}

impl Picture {
    /// A picture whose rows are still to come, and what publishes them.
    pub fn new(
        width_mbs: usize,
        height_mbs: usize,
        stash: &Arc<Stash<Band>>,
    ) -> (Self, PictureWriter) {
        Self::of(SampleFormat::COMMON, width_mbs, height_mbs, stash)
    }

    /// The same in another format.
    pub fn of(
        format: SampleFormat,
        width_mbs: usize,
        height_mbs: usize,
        stash: &Arc<Stash<Band>>,
    ) -> (Self, PictureWriter) {
        let (picture, [writer]) = by_planes(format, |format| {
            let (bands, writer) = new_bands(format, width_mbs, height_mbs, stash);
            let picture =
                Self { id: 0, width_mbs, height_mbs, bands, bottom: None, format, others: None };
            (picture, [writer])
        });
        (picture, writer)
    }

    /// A frame that is decoded as two fields, and what publishes the rows of
    /// the top and of the bottom one. `height_mbs` is that of the frame.
    pub fn in_fields(
        format: SampleFormat,
        width_mbs: usize,
        height_mbs: usize,
        stash: &Arc<Stash<Band>>,
    ) -> (Self, [PictureWriter; 2]) {
        by_planes(format, |format| {
            let (bands, top_writer) = new_bands(format, width_mbs, height_mbs / 2, stash);
            let (bottom, bottom_writer) = new_bands(format, width_mbs, height_mbs / 2, stash);
            let bottom = Some(bottom);
            let picture =
                Self { id: 0, width_mbs, height_mbs, bands, bottom, format, others: None };
            (picture, [top_writer, bottom_writer])
        })
    }

    /// A picture that is all there, with these samples `(plane, x, y)` and no
    /// motion.
    #[cfg(test)]
    pub fn ready(
        width_mbs: usize,
        height_mbs: usize,
        sample: impl Fn(usize, usize, usize) -> u8,
    ) -> Self {
        let (picture, mut writer) = Self::new(width_mbs, height_mbs, &Arc::default());
        for row in 0..height_mbs {
            for (plane, size) in MB_LINES.into_iter().enumerate() {
                for y in row * size..(row + 1) * size {
                    let line: Vec<u8> =
                        (0..width_mbs * size).map(|x| sample(plane, x, y)).collect();
                    writer.lines(plane, &line);
                }
            }
            writer.motion((0..width_mbs).map(|_| ColocatedMb::EMPTY));
            writer.end_row();
        }
        picture
    }

    /// How many of its macroblock rows can be read by now.
    #[cfg(test)]
    pub fn rows_there(&self) -> usize {
        (0..self.height_mbs)
            .take_while(|&row| self.bands.get(row).is_some())
            .count()
    }

    /// The luma plane, as inter prediction wants it.
    #[inline(always)]
    pub fn luma(&self) -> BandedPlane<'_, 16> {
        self.plane()
    }

    /// Both chroma planes.
    #[inline(always)]
    pub fn chroma(&self) -> BandedPlane<'_, 8> {
        self.plane()
    }

    #[inline(always)]
    fn plane<const LINES: usize>(&self) -> BandedPlane<'_, LINES> {
        BandedPlane {
            bands: &self.bands,
            width: self.width_mbs * LINES,
            height: self.height_mbs * LINES,
        }
    }

    /// Gives it the number that direct prediction knows it by.
    pub fn set_id(&mut self, id: u32) {
        self.id = id;
        self.others.iter_mut().flat_map(|others| others.iter_mut()).for_each(|other| other.id = id);
    }

    /// The picture that has colour plane `plane`, if the planes are coded apart,
    /// or this one.
    pub fn colour_plane(&self, plane: usize) -> &Picture {
        match &self.others {
            Some(others) if plane > 0 => &others[plane - 1],
            _ => self,
        }
    }

    /// The motion of the macroblock at column `x` of row `y`, for direct
    /// prediction. Waits until that row is there.
    pub fn motion(&self, x: usize, y: usize) -> &ColocatedMb {
        &row(&self.bands, y).motion[x]
    }

    /// Whether this frame was decoded as two fields.
    pub fn is_in_fields(&self) -> bool {
        self.bottom.is_some()
    }

    /// As [`Self::motion`], from one field of a frame that was decoded as two.
    pub fn field_motion(&self, parity: usize, x: usize, y: usize) -> &ColocatedMb {
        &row(self.field_bands(parity), y).motion[x]
    }

    /// Whether the macroblocks in rows `2 * pair_row` and the one after it at
    /// column `x` are field macroblocks of a frame.
    pub fn is_field_pair(&self, x: usize, pair_row: usize) -> bool {
        !self.is_in_fields() && row(&self.bands, 2 * pair_row).field_pairs.get(x) == Some(&true)
    }

    fn field_bands(&self, parity: usize) -> &Bands<Band> {
        match &self.bottom {
            Some(bottom) if parity == 1 => bottom,
            _ => &self.bands,
        }
    }
}

/// What `make` makes for a picture of this format, or for each of its planes
/// if they are coded apart.
fn by_planes<const PARTS: usize>(
    format: SampleFormat,
    make: impl Fn(SampleFormat) -> (Picture, [PictureWriter; PARTS]),
) -> (Picture, [PictureWriter; PARTS]) {
    if !format.separate {
        return make(format);
    }
    let grey = SampleFormat { chroma: Chroma::Absent, separate: false, ..format };
    let [(mut picture, mut writers), (cb, for_cb), (cr, for_cr)] = [(); 3].map(|()| make(grey));
    for (writer, others) in writers.iter_mut().zip(for_cb.into_iter().zip(for_cr)) {
        writer.others = Some(Box::new(others.into()));
    }
    picture.others = Some(Box::new([cb, cr]));
    (picture, writers)
}

/// Bands for `rows` macroblock rows and what publishes them.
fn new_bands(
    format: SampleFormat,
    width_mbs: usize,
    rows: usize,
    stash: &Arc<Stash<Band>>,
) -> (Arc<Bands<Band>>, PictureWriter) {
    let (bands, writer) = Bands::new(rows, Arc::clone(stash), {
        let stash = Arc::clone(stash);
        move |_| Band::grey(stash.take(), format, width_mbs)
    });
    let writer = PictureWriter { writer, open: None, width_mbs, format, others: None };
    (bands, writer)
}

/// The band at `index`. If it is not there yet, others get to work until it is.
#[inline(always)]
fn row(bands: &Bands<Band>, index: usize) -> &Band {
    bands.get(index).unwrap_or_else(|| turns::pause(|| bands.wait(index)))
}

/// What an entry of a reference list stands for: a picture, or one field of
/// it.
#[derive(Debug, Clone, Copy)]
pub struct RefPicture<'a> {
    pub picture: &'a Picture,
    pub part: Structure,
}

impl<'a> RefPicture<'a> {
    /// A number that no other picture or field has.
    pub fn name(&self) -> u32 {
        part_name(self.picture.id, self.part.mask())
    }

    /// The luma plane of it, as inter prediction wants it.
    pub fn luma(&self) -> PartPlane<'a, 16> {
        self.plane()
    }

    /// Both chroma planes.
    pub fn chroma(&self) -> PartPlane<'a, 8> {
        self.plane()
    }

    /// A plane of a picture that is not in the common format.
    pub fn wide(&self, plane: usize) -> WidePlane<'a> {
        let picture = self.picture;
        let (columns, lines) = picture.format.mb_sizes()[plane];
        let of_frame = self.part == Structure::Frame;
        let (step, first) = match (of_frame, picture.is_in_fields()) {
            (false, false) => (2, self.part.parity()),
            _ => (1, 0),
        };
        WidePlane {
            bands: match of_frame {
                true => &picture.bands,
                false => picture.field_bands(self.part.parity()),
            },
            woven_with: picture.bottom.as_deref().filter(|_| of_frame),
            plane,
            width: picture.width_mbs * columns,
            height: picture.height_mbs * lines / if of_frame { 1 } else { 2 },
            band_shift: lines.trailing_zeros(),
            step,
            first,
        }
    }

    fn plane<const LINES: usize>(&self) -> PartPlane<'a, LINES> {
        let picture = self.picture;
        let lines = LINES.trailing_zeros();
        let whole = PartPlane {
            bands: &picture.bands,
            woven_with: None,
            width: picture.width_mbs * LINES,
            height: picture.height_mbs * LINES,
            step: 1,
            first: 0,
            piece_shift: lines,
        };
        match (self.part, &picture.bottom) {
            (Structure::Frame, None) => whole,
            (Structure::Frame, Some(bottom)) => PartPlane {
                woven_with: Some(bottom),
                piece_shift: 0,
                ..whole
            },
            // Every other line of the bands of the frame.
            (part, None) => PartPlane {
                height: whole.height / 2,
                step: 2,
                first: part.parity(),
                piece_shift: lines - 1,
                ..whole
            },
            (part, Some(_)) => PartPlane {
                bands: picture.field_bands(part.parity()),
                height: whole.height / 2,
                ..whole
            },
        }
    }

    /// One sample of it. Plane 0 is luma.
    #[cfg(test)]
    pub fn sample(&self, plane: usize, x: usize, y: usize) -> u8 {
        match plane {
            0 => sample(&self.luma(), x / TILE, x % TILE, y),
            _ => {
                let side = (plane - 1) * CHROMA_PART;
                sample(&self.chroma(), x / CHROMA_PART, side + x % CHROMA_PART, y)
            }
        }
    }
}

/// The sample in column `x` of line `y` of a column of tiles.
#[cfg(test)]
fn sample(lines: &impl Tiles, tile: usize, x: usize, y: usize) -> u8 {
    let per_piece = 1 << lines.piece_shift();
    lines.tile(y / per_piece, tile)[y % per_piece * lines.step()][x]
}

/// The [`RefPicture::name`] of the part `mask`, see [`Structure::mask`], of the
/// picture with this id.
pub fn part_name(id: u32, mask: u8) -> u32 {
    id << 2 | u32::from(mask)
}

/// Luma or both chroma planes of a picture of an interlaced video or of one of
/// its fields, whichever way it was decoded. Like [`BandedPlane`] otherwise.
#[derive(Debug, Clone, Copy)]
pub struct PartPlane<'a, const LINES: usize> {
    bands: &'a Bands<Band>,
    /// The bottom field, if this is a frame that was decoded as two fields.
    /// `bands` is the top field then, and each line is a piece of its own.
    woven_with: Option<&'a Bands<Band>>,
    width: usize,
    height: usize,
    step: usize,
    /// The first line in each band.
    first: usize,
    piece_shift: u32,
}

impl<const LINES: usize> Tiles for PartPlane<'_, LINES> {
    const PART: usize = part::<LINES>();

    #[inline(always)]
    fn width(&self) -> usize {
        self.width
    }

    #[inline(always)]
    fn height(&self) -> usize {
        self.height
    }

    #[inline(always)]
    fn piece_shift(&self) -> u32 {
        self.piece_shift
    }

    #[inline(always)]
    fn step(&self) -> usize {
        self.step
    }

    #[inline(always)]
    fn tile(&self, piece: usize, tile: usize) -> &[[u8; TILE]] {
        let Some(bottom) = self.woven_with else {
            let lines = &row(self.bands, piece).samples::<LINES>()[tile * LINES..][..LINES];
            return &lines[self.first..];
        };
        let field = if piece.is_multiple_of(2) { self.bands } else { bottom };
        let line = piece / 2;
        let lines = &row(field, line / LINES).samples::<LINES>()[tile * LINES..][..LINES];
        &lines[line % LINES..]
    }
}

/// Luma, with 16 lines to a macroblock row, or both chroma planes, with 8, of a
/// reference picture. Reading a line waits until its band is published; there
/// is no way to read one before that.
#[derive(Debug, Clone, Copy)]
pub struct BandedPlane<'a, const LINES: usize> {
    bands: &'a Bands<Band>,
    width: usize,
    height: usize,
}

impl<const LINES: usize> Tiles for BandedPlane<'_, LINES> {
    const PART: usize = part::<LINES>();

    #[inline(always)]
    fn width(&self) -> usize {
        self.width
    }

    #[inline(always)]
    fn height(&self) -> usize {
        self.height
    }

    #[inline(always)]
    fn piece_shift(&self) -> u32 {
        LINES.trailing_zeros()
    }

    #[inline(always)]
    fn step(&self) -> usize {
        1
    }

    #[inline(always)]
    fn tile(&self, piece: usize, tile: usize) -> &[[u8; TILE]] {
        &row(self.bands, piece).samples::<LINES>()[tile * LINES..][..LINES]
    }
}

/// A plane of a picture that is not in the common format, or of one of its
/// fields. Its lines are read one by one; each waits until its band is
/// published.
#[derive(Debug, Clone, Copy)]
pub struct WidePlane<'a> {
    bands: &'a Bands<Band>,
    /// As in [`PartPlane`].
    woven_with: Option<&'a Bands<Band>>,
    plane: usize,
    pub width: usize,
    pub height: usize,
    /// The number of lines in a band, as a power of two.
    band_shift: u32,
    step: usize,
    first: usize,
}

impl<'a> WidePlane<'a> {
    #[inline(always)]
    pub fn line(&self, y: usize) -> &'a [u16] {
        let (bands, y) = match self.woven_with {
            Some(bottom) => (if y.is_multiple_of(2) { self.bands } else { bottom }, y / 2),
            None => (self.bands, y * self.step + self.first),
        };
        let samples = &row(bands, y >> self.band_shift).wide[self.plane];
        &samples[(y & ((1 << self.band_shift) - 1)) * self.width..][..self.width]
    }

    /// `columns` samples of each line of a block that is inside the picture, its
    /// first sample at `(x, y)`.
    #[inline(always)]
    pub fn block(&self, (x, y): (usize, usize), columns: usize, rows: &mut [&'a [u16]]) {
        if self.woven_with.is_some() {
            for (row, y) in rows.iter_mut().zip(y..) {
                *row = &self.line(y)[x..][..columns];
            }
            return;
        }
        let mut y = y * self.step + self.first;
        let mut rest = rows;
        // Band by band, because finding one takes longer than finding a line.
        while !rest.is_empty() {
            let samples = &row(self.bands, y >> self.band_shift).wide[self.plane];
            let from = y & ((1 << self.band_shift) - 1);
            let here = ((1usize << self.band_shift) - from).div_ceil(self.step).min(rest.len());
            let (now, later) = rest.split_at_mut(here);
            let first = from * self.width + x;
            for (row, at) in now.iter_mut().zip((first..).step_by(self.step * self.width)) {
                *row = &samples[at..][..columns];
            }
            rest = later;
            y += here * self.step;
        }
    }
}

/// Fills a reference picture from the top down and publishes each macroblock
/// row as soon as it is complete, its motion together with its samples.
#[derive(Debug)]
pub struct PictureWriter {
    writer: BandWriter<Band>,
    /// The row being filled. Its buffer is taken only when the first lines
    /// come, so a picture that waits for its thread holds no memory.
    open: Option<Band>,
    width_mbs: usize,
    format: SampleFormat,
    /// For Cb and Cr, if the planes are coded apart.
    others: Option<Box<[PictureWriter; 2]>>,
}

impl PictureWriter {
    /// What publishes each plane, if they are coded apart.
    pub fn into_planes(mut self) -> [Option<PictureWriter>; 3] {
        let [cb, cr] = self.others.take().map_or([None, None], |others| others.map(Some));
        [Some(self), cb, cr]
    }

    fn open(&mut self) -> &mut Band {
        self.open
            .get_or_insert_with(|| Band::empty(self.writer.spare(), self.format, self.width_mbs))
    }

    /// Appends whole lines to a plane of a picture that is not in the common
    /// format.
    pub fn wide_lines(&mut self, plane: usize, lines: &[u16]) {
        let width = self.width_mbs * self.format.mb_sizes()[plane].0;
        self.open().put_wide(plane, width, lines);
    }

    /// Appends whole lines to a plane.
    pub fn lines(&mut self, plane: usize, lines: &[u8]) {
        let width = self.width_mbs * MB_LINES[plane];
        self.open().put(plane, width, lines);
    }

    /// Appends the motion of the next macroblocks.
    pub fn motion(&mut self, motion: impl Iterator<Item = ColocatedMb>) {
        self.open().motion.extend(motion);
    }

    /// Appends whether the next macroblock pairs are field macroblocks.
    pub fn field_pairs(&mut self, field_pairs: impl Iterator<Item = bool>) {
        self.open().field_pairs.extend(field_pairs);
    }

    /// Publishes the row that was handed over.
    pub fn end_row(&mut self) {
        if let Some(band) = self.open.take() {
            // A buffer that was used before would show old samples there. Some
            // tests hand over motion and no samples at all.
            debug_assert!(
                [self.format.mb_sizes().map(|(_, lines)| lines), [0; 3]].contains(&band.written),
                "a part of the row is missing"
            );
            self.writer.publish(band);
        }
    }
}

/// The display rectangle, as an inset from the coded picture in luma samples.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Cropping {
    pub left: usize,
    pub right: usize,
    pub top: usize,
    pub bottom: usize,
}

impl Cropping {
    /// Builds a crop from the sequence parameter set's offsets.
    ///
    /// The offsets are in chroma samples for 4:2:0, so each is worth two luma
    /// samples. That factor is why a stream can only crop an even number of
    /// columns, and why 1088-to-1080 works but an odd inset could not be
    /// expressed at all. `format` has the factors.
    ///
    /// In an `interlaced` sequence both fields lose the same lines, so the
    /// offsets from the top and bottom count twice as much.
    pub fn from_sps_offsets(
        format: SampleFormat,
        left: u32,
        right: u32,
        top: u32,
        bottom: u32,
        interlaced: bool,
    ) -> Self {
        let (columns, lines) = format.crop_units();
        let lines = if interlaced { 2 * lines } else { lines };
        Self {
            left: left as usize * columns,
            right: right as usize * columns,
            top: top as usize * lines,
            bottom: bottom as usize * lines,
        }
    }

    /// The part of the rectangle in each field of the picture.
    pub fn of_field(self) -> Self {
        Self {
            top: self.top / 2,
            bottom: self.bottom / 2,
            ..self
        }
    }

    /// The visible size of a coded picture of the given dimensions.
    pub fn display_size(&self, width: usize, height: usize) -> (usize, usize) {
        (
            width.saturating_sub(self.left + self.right).max(1),
            height.saturating_sub(self.top + self.bottom).max(1),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nobody can tell what a missing row should look like, but whoever waits
    /// for it must get something.
    #[test]
    fn rows_that_never_come_are_grey_and_do_not_move() {
        let (picture, mut writer) = Picture::new(2, 3, &Arc::default());
        for (plane, lines) in MB_LINES.into_iter().enumerate() {
            writer.lines(plane, &vec![9; 2 * lines * lines]);
        }
        let moving = ColocatedMb {
            ref_id: [7; 4],
            ref_idx: [0; 4],
            mv: [[1, 2]; 16],
        };
        writer.motion([moving; 2].into_iter());
        writer.end_row();
        drop(writer);
        let frame = RefPicture { picture: &picture, part: Structure::Frame };
        assert_eq!((frame.sample(0, 0, 15), frame.sample(2, 0, 7)), (9, 9));
        assert_eq!((frame.sample(0, 0, 47), frame.sample(2, 0, 23)), (128, 128));
        assert_eq!(*picture.motion(1, 0), moving);
        assert_eq!(*picture.motion(1, 2), ColocatedMb::EMPTY);
    }

    #[test]
    fn a_band_buffer_is_used_again_and_shows_nothing_of_its_past() {
        let stash = Arc::default();
        let (picture, mut writer) = Picture::new(1, 2, &stash);
        for _ in 0..2 {
            for (plane, lines) in MB_LINES.into_iter().enumerate() {
                writer.lines(plane, &vec![200; lines * lines]);
            }
            writer.motion([ColocatedMb::EMPTY].into_iter());
            writer.end_row();
        }
        drop(picture);
        drop(writer);
        assert_eq!(stash.len(), 2);
        let (picture, writer) = Picture::new(1, 2, &stash);
        drop(writer);
        assert!(stash.is_empty(), "the spare buffers were not taken");
        assert!(picture.luma().tile(0, 0).iter().flatten().all(|&sample| sample == 128));
    }

    /// However a frame was decoded, it and its fields read the same.
    #[test]
    fn fields_and_frames_have_the_same_lines_whichever_way_they_were_decoded() {
        let sample = |plane: usize, x: usize, y: usize| (plane * 90 + y * 5 + x) as u8;
        // Five macroblocks, so that there are two tiles.
        let whole = Picture::ready(5, 4, sample);
        let (halves, writers) = Picture::in_fields(SampleFormat::COMMON, 5, 4, &Arc::default());
        for (parity, mut writer) in writers.into_iter().enumerate() {
            for row in 0..2 {
                for (plane, size) in MB_LINES.into_iter().enumerate() {
                    for y in row * size..(row + 1) * size {
                        let line: Vec<u8> =
                            (0..5 * size).map(|x| sample(plane, x, 2 * y + parity)).collect();
                        writer.lines(plane, &line);
                    }
                }
                writer.motion([ColocatedMb::EMPTY; 5].into_iter());
                writer.end_row();
            }
        }
        for (picture, in_fields) in [(&whole, false), (&halves, true)] {
            assert_eq!(picture.is_in_fields(), in_fields);
            for part in [Structure::Frame, Structure::Top, Structure::Bottom] {
                let step = if part == Structure::Frame { 1 } else { 2 };
                let of = RefPicture { picture, part };
                let sizes = [(of.luma().width(), of.luma().height()), (of.chroma().width(), of.chroma().height())];
                assert_eq!(sizes, [(80, 64 / step), (40, 32 / step)]);
                for (plane, size) in MB_LINES.into_iter().enumerate() {
                    for y in 0..4 * size / step {
                        for x in 0..5 * size {
                            assert_eq!(
                                of.sample(plane, x, y),
                                sample(plane, x, y * step + part.parity()),
                                "{part:?} of a frame in fields: {in_fields}, plane {plane}: {x}, {y}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// A field can be read before the other one is decoded, and nothing waits
    /// for ever for one that never comes.
    #[test]
    fn each_field_of_a_frame_is_published_on_its_own() {
        let (picture, [mut top, bottom]) = Picture::in_fields(SampleFormat::COMMON, 1, 2, &Arc::default());
        for (plane, size) in MB_LINES.into_iter().enumerate() {
            top.lines(plane, &vec![9; size * size]);
        }
        let moving = ColocatedMb { ref_id: [7; 4], ref_idx: [0; 4], mv: [[1, 2]; 16] };
        top.motion([moving].into_iter());
        top.end_row();
        let sample = |part, y| RefPicture { picture: &picture, part }.sample(0, 15, y);
        assert_eq!(sample(Structure::Top, 0), 9);
        assert_eq!(*picture.field_motion(0, 0, 0), moving);
        drop(bottom);
        assert_eq!(sample(Structure::Bottom, 0), 128);
        assert_eq!(*picture.field_motion(1, 0, 0), ColocatedMb::EMPTY);
        assert_eq!([0, 1, 30, 31].map(|y| sample(Structure::Frame, y)), [9, 128, 9, 128]);
    }

    #[test]
    fn the_planes_report_their_own_dimensions_for_edge_clamping() {
        let (p, _) = Picture::new(4, 3, &Arc::default());
        let luma = p.luma();
        assert_eq!((luma.width(), luma.height()), (64, 48));
        let chroma = p.chroma();
        assert_eq!((chroma.width(), chroma.height()), (32, 24));
    }

    /// The case every 1080p stream hits: 1080 is not a multiple of 16, so the
    /// picture is coded as 1088 lines and eight are cropped away.
    #[test]
    fn cropping_removes_the_padding_rows_of_a_1080_picture() {
        let crop = Cropping::from_sps_offsets(SampleFormat::COMMON, 0, 0, 0, 4, false);
        assert_eq!(crop.bottom, 8);
        assert_eq!(crop.display_size(1920, 1088), (1920, 1080));
    }
}
