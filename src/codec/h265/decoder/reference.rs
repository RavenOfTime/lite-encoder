//! Pictures that others predict from, and how they are read while they are
//! still being decoded.
//!
//! A picture is published in bands, each once and for good (see
//! [`frame_threads`](crate::codec::frame_threads)). A band is what the window
//! of the picture being decoded held at one time, see [`super::window`]: the
//! samples of a row of coding tree blocks, or of a whole row of tiles that lie
//! next to each other, moved up by the lines that are not final before the
//! next row is filtered. So a band can be published as soon as its row is
//! filtered, and it is the very buffer the row was decoded in. H.264 copies
//! its samples into bands of whole macroblock rows instead; those are four
//! times smaller than the largest rows here, and wait for one row more.
//!
//! The motion that temporal prediction reads (8.5.3.2.8) is in the same band
//! as the samples of its row, and so can never be missing when they are there.
//! It is not moved up: all of a row's motion is known once it is decoded.

use std::ops::Range;
use std::sync::Arc;

use super::motion_data::StoredMotion;
use super::sample::{Depth, Sample};
use super::window::ABOVE;
use crate::codec::frame_threads::{BandWriter, Bands, Stash};

/// The samples and the motion of a row of coding tree blocks, or of several.
#[derive(Default)]
pub struct Band<S> {
    /// Whole lines of Y, Cb and Cr without padding: first the last [`ABOVE`]
    /// lines of the rows before, then those of its own rows. The last
    /// [`ABOVE`] of them are not final and belong to the next band, unless
    /// there is none.
    pub planes: [Vec<S>; 3],
    /// The motion of each block of 16x16 luma samples in its rows.
    pub motion: Vec<StoredMotion>,
}

/// The chroma planes of a picture (table 6-1).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Chroma {
    /// How often they halve the width and the height of the luma plane.
    pub across: u32,
    pub down: u32,
    /// How many planes there are with luma: 3, or 1 for 4:0:0.
    pub planes: usize,
}

impl Default for Chroma {
    fn default() -> Self {
        Self::QUARTER
    }
}

impl Chroma {
    /// 4:2:0.
    pub const QUARTER: Chroma = Chroma { across: 1, down: 1, planes: 3 };

    /// By `ChromaArrayType`.
    pub fn of_type(chroma_array_type: u8) -> Chroma {
        match chroma_array_type {
            0 => Chroma { planes: 1, ..Self::QUARTER },
            1 => Self::QUARTER,
            2 => Chroma { across: 1, down: 0, planes: 3 },
            _ => Chroma { across: 0, down: 0, planes: 3 },
        }
    }

    /// Whether every luma sample has its own chroma, 4:4:4.
    #[inline(always)]
    pub fn is_full(self) -> bool {
        (self.across, self.down) == (0, 0)
    }

    /// Whether a square of luma has two squares of chroma, one above the other,
    /// as in 4:2:2.
    #[inline(always)]
    pub fn is_half(self) -> bool {
        self.across != self.down
    }

    /// How many planes a picture of `S` has.
    #[inline(always)]
    pub fn count<S: Sample>(self) -> usize {
        if S::COMMON { 3 } else { self.planes }
    }

    /// How often plane `plane` of a picture of `S` halves the width and the
    /// height of the luma plane.
    #[inline(always)]
    pub fn shifts<S: Sample>(self, plane: usize) -> (u32, u32) {
        if S::COMMON {
            const SHIFT: [u32; 3] = [0, 1, 1];
            (SHIFT[plane], SHIFT[plane])
        } else if plane == 0 {
            (0, 0)
        } else {
            (self.across, self.down)
        }
    }

    /// How many lines of plane `plane` [`ABOVE`] luma lines are.
    #[inline(always)]
    pub fn above<S: Sample>(self, plane: usize) -> usize {
        ABOVE >> self.shifts::<S>(plane).1
    }
}

/// What the samples of a picture are like. A picture can only predict from
/// others of the same format.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Format {
    /// `pic_width_in_luma_samples` and `pic_height_in_luma_samples`.
    pub width: usize,
    pub height: usize,
    /// `BitDepthY` and `BitDepthC`.
    pub bit_depths: [u32; 2],
    pub chroma: Chroma,
}

impl Format {
    /// The bit depth of a colour component.
    pub fn depth<S: Sample>(&self, component: usize) -> Depth<S> {
        Depth::new(self.bit_depths[component.min(1)])
    }
}

/// The size, the chroma if it is not 4:2:0, and the bits a sample has if they
/// are not 8.
impl std::fmt::Display for Format {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}x{}", self.width, self.height)?;
        match self.chroma {
            Chroma::QUARTER => {}
            chroma if chroma.planes == 1 => write!(f, " grey")?,
            chroma if chroma.is_half() => write!(f, " 4:2:2")?,
            _ => write!(f, " 4:4:4")?,
        }
        match self.bit_depths {
            [8, 8] => Ok(()),
            [luma, chroma] if luma == chroma => write!(f, " {luma}-bit"),
            [luma, chroma] => write!(f, " {luma}-bit and {chroma}-bit"),
        }
    }
}

/// Where the lines of a picture are in its bands.
pub struct BandLayout {
    pub format: Format,
    /// `CtbLog2SizeY`.
    pub log2_ctb: u32,
    /// The luma lines of the coding tree blocks each band has.
    pub bands: Vec<Range<usize>>,
    /// The place of each row of coding tree blocks, and that of the last one
    /// once more for the lines that are moved up beyond the bottom.
    places: Vec<Place>,
}

#[derive(Clone, Copy)]
struct Place {
    band: u32,
    /// The first luma line of the band's own rows.
    start: u32,
    /// How many final luma lines the band has, those above its rows included.
    lines: u32,
}

impl BandLayout {
    /// `row_ends` is [`TileLayout::row_ends`](super::tiles::TileLayout::row_ends).
    pub fn new(format: Format, log2_ctb: u32, row_ends: &[usize]) -> BandLayout {
        let height = format.height;
        let line = |row: usize| (row << log2_ctb).min(height);
        let mut bands = Vec::with_capacity(row_ends.len());
        let mut places = Vec::with_capacity(row_ends.len() + 1);
        let mut row = 0;
        while let Some(&end) = row_ends.get(row) {
            let own = line(row)..line(end);
            let final_lines = if own.end == height { own.len() + ABOVE } else { own.len() };
            let place = Place { band: bands.len() as u32, start: own.start as u32, lines: final_lines as u32 };
            places.resize(end, place);
            bands.push(own);
            row = end;
        }
        places.extend(places.last().copied());
        BandLayout { format, log2_ctb, bands, places }
    }

    /// The row lengths of the planes, 0 for one that is not there.
    pub fn strides<S: Sample>(&self) -> [usize; 3] {
        let Format { width, chroma, .. } = self.format;
        std::array::from_fn(|plane| {
            if plane < chroma.count::<S>() { width >> chroma.shifts::<S>(plane).0 } else { 0 }
        })
    }

    /// Gives `band` the size of the band at `index`. Its samples stay what they
    /// were, and new ones are 0.
    pub fn size<S: Sample>(&self, band: &mut Band<S>, index: usize) {
        let chroma = self.format.chroma;
        for (plane, stride) in self.strides::<S>().into_iter().enumerate() {
            let lines = chroma.above::<S>(plane) + (self.bands[index].len() >> chroma.shifts::<S>(plane).1);
            band.planes[plane].resize(lines * stride, S::default());
        }
    }
}

/// A picture that others can predict from. Its samples and motion may still be
/// on their way.
pub struct RefPicture<S> {
    /// `PicOrderCntVal`.
    pub poc: i32,
    layout: Arc<BandLayout>,
    bands: Arc<Bands<Band<S>>>,
}

impl<S: Sample> RefPicture<S> {
    /// A picture whose rows are still to come, and what publishes them. Rows
    /// that never come are published as [`Self::generated`] has them.
    pub fn new(
        poc: i32,
        layout: Arc<BandLayout>,
        stash: &Arc<Stash<Band<S>>>,
    ) -> (RefPicture<S>, BandWriter<Band<S>>) {
        let blank = {
            let (layout, stash) = (Arc::clone(&layout), Arc::clone(stash));
            move |index: usize| {
                let mut band = stash.take().unwrap_or_default();
                layout.size(&mut band, index);
                for (component, plane) in band.planes.iter_mut().enumerate() {
                    plane.fill(layout.format.depth(component).middle());
                }
                band.motion.clear();
                let blocks = layout.format.width.div_ceil(16) * layout.bands[index].len().div_ceil(16);
                band.motion.resize(blocks, StoredMotion::default());
                band
            }
        };
        let (bands, writer) = Bands::new(layout.bands.len(), Arc::clone(stash), blank);
        (RefPicture { poc, layout, bands }, writer)
    }

    /// A picture generated for a missing reference (8.3.3.2), all of it there
    /// at once: every sample mid-grey and every block intra, so it gives no
    /// temporal candidates.
    pub fn generated(poc: i32, layout: Arc<BandLayout>, stash: &Arc<Stash<Band<S>>>) -> RefPicture<S> {
        Self::new(poc, layout, stash).0
    }

    pub fn format(&self) -> Format {
        self.layout.format
    }

    /// The part of the picture around luma line `y`. Waits until it is there.
    #[inline]
    pub fn near(&self, y: usize) -> Near<'_, S> {
        let place = self.layout.places[(y + ABOVE) >> self.layout.log2_ctb];
        let Format { width, height, chroma, .. } = self.layout.format;
        Near { picture: self, band: self.bands.wait(place.band as usize), place, width, height, chroma }
    }

    /// The motion stored for the 16x16 block that covers luma `(x, y)`: that of
    /// its top left 4x4 block, with the order count and the long-term marking
    /// of each vector's reference picture from when it was decoded (8.5.3.2.8).
    /// Intra blocks have none. Waits until that row is there.
    pub fn col_motion_at(&self, x: usize, y: usize) -> StoredMotion {
        let Some(place) = self.layout.places.get(y >> self.layout.log2_ctb) else {
            return StoredMotion::default();
        };
        let row = (y - place.start as usize) >> 4;
        let motion = &self.bands.wait(place.band as usize).motion;
        motion.get(row * self.layout.format.width.div_ceil(16) + (x >> 4)).copied().unwrap_or_default()
    }
}

/// A picture, and the band that one of its lines is in. Looking for a band
/// takes longer than reading a small block, so it is done once for all planes
/// and lines of a block: nearly always they are in the same one.
#[derive(Clone, Copy)]
pub struct Near<'a, S> {
    picture: &'a RefPicture<S>,
    band: &'a Band<S>,
    place: Place,
    width: usize,
    height: usize,
    chroma: Chroma,
}

impl<'a, S: Sample> Near<'a, S> {
    #[inline(always)]
    pub fn chroma(&self) -> Chroma {
        self.chroma
    }

    /// Plane 0, 1 or 2: Y, Cb or Cr samples before cropping.
    #[inline(always)]
    pub fn plane(&self, component: usize) -> RefPlane<'a, S> {
        let (across, down) = self.chroma.shifts::<S>(component);
        RefPlane {
            picture: self.picture,
            component,
            samples: &self.band.planes[component],
            skipped: self.chroma.above::<S>(component).wrapping_sub(self.place.start as usize >> down),
            lines: self.place.lines as usize >> down,
            width: self.width >> across,
            height: self.height >> down,
        }
    }
}

/// One plane of a reference picture. Reading a line waits until its band is
/// published; there is no way to read one before that.
#[derive(Clone, Copy)]
pub struct RefPlane<'a, S> {
    picture: &'a RefPicture<S>,
    component: usize,
    /// The lines of the band that was found already: how many are final, and
    /// what to add to the number of a line for its place among them. That goes
    /// round for a line before them.
    samples: &'a [S],
    lines: usize,
    skipped: usize,
    /// There is no padding, so this is also how far apart two lines are.
    pub width: usize,
    pub height: usize,
}

impl<'a, S: Sample> RefPlane<'a, S> {
    /// The samples from the start of line `y` on, and how many lines there are
    /// in one piece from there.
    #[inline(always)]
    pub fn lines_from(&self, y: usize) -> (&'a [S], usize) {
        let line = y.wrapping_add(self.skipped);
        if line < self.lines {
            (&self.samples[line * self.width..], self.lines - line)
        } else {
            self.lines_elsewhere(y)
        }
    }

    /// The same for a line in another band.
    #[inline(never)]
    fn lines_elsewhere(&self, y: usize) -> (&'a [S], usize) {
        let down = self.picture.layout.format.chroma.shifts::<S>(self.component).1;
        let plane = self.picture.near(y << down).plane(self.component);
        let line = y.wrapping_add(plane.skipped);
        (&plane.samples[line * plane.width..], plane.lines - line)
    }

    /// The samples from `(x, y)` on, [`Self::width`] to a line, if the `h`
    /// lines from there are in one piece. Nearly every block is.
    #[inline(always)]
    pub fn piece(&self, x: usize, y: usize, h: usize) -> Option<&'a [S]> {
        let (lines, count) = self.lines_from(y);
        (h <= count).then(|| &lines[x..])
    }

    /// Line `y` alone.
    #[inline(always)]
    pub fn line(&self, y: usize) -> &'a [S] {
        &self.lines_from(y).0[..self.width]
    }

    /// The lines from `y` on, one after the other, each from column `x` on.
    #[inline(always)]
    pub fn rows(&self, x: usize, y: usize) -> Rows<'a, S> {
        Rows { plane: *self, x, y, samples: &[], left: 0 }
    }
}

/// The lines of a plane from one on, with no end. See [`RefPlane::rows`].
pub struct Rows<'a, S> {
    plane: RefPlane<'a, S>,
    x: usize,
    /// The next line, and the lines from there on that are in one piece.
    y: usize,
    samples: &'a [S],
    left: usize,
}

impl<'a, S: Sample> Iterator for Rows<'a, S> {
    type Item = &'a [S];

    #[inline(always)]
    fn next(&mut self) -> Option<&'a [S]> {
        if self.left == 0 {
            (self.samples, self.left) = self.plane.lines_from(self.y);
        }
        let line;
        (line, self.samples) = self.samples.split_at(self.plane.width);
        self.y += 1;
        self.left -= 1;
        Some(&line[self.x..])
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::codec::h265::decoder::motion_data::{Motion, PRED_L0};
    use crate::codec::h265::decoder::sample::Wide;

    /// A picture that is all there, with these samples `(plane, x, y)` and this
    /// motion for each 16x16 block.
    pub fn ready<S: Sample>(
        poc: i32,
        layout: BandLayout,
        sample: impl Fn(usize, usize, usize) -> S,
        motion: impl Fn(usize, usize) -> StoredMotion,
    ) -> RefPicture<S> {
        let layout = Arc::new(layout);
        let Format { width, height, chroma, .. } = layout.format;
        let (picture, mut writer) = RefPicture::new(poc, Arc::clone(&layout), &Arc::default());
        for (index, own) in layout.bands.iter().enumerate() {
            let mut band = Band::default();
            for plane in 0..chroma.count::<S>() {
                let ((across, down), above) = (chroma.shifts::<S>(plane), chroma.above::<S>(plane));
                let end = own.end >> down;
                for y in 0..above + (own.len() >> down) {
                    // What is not final or outside the picture is wrong.
                    let y = (y + (own.start >> down)).checked_sub(above);
                    let is_final = own.end == height || y.is_some_and(|y| y < end - above);
                    band.planes[plane].extend((0..width >> across).map(|x| match y {
                        Some(y) if is_final => sample(plane, x, y),
                        Some(y) => S::from_u16(1).minus(sample(plane, x, y)),
                        None => S::from_u16(1),
                    }));
                }
            }
            for y in own.clone().step_by(16) {
                band.motion.extend((0..width.div_ceil(16)).map(|x| motion(x, y / 16)));
            }
            assert_eq!(writer_index(&picture), index);
            writer.publish(band);
        }
        picture
    }

    /// How many bands can be read by now.
    pub fn writer_index<S>(picture: &RefPicture<S>) -> usize {
        (0..picture.bands.len()).take_while(|&index| picture.bands.get(index).is_some()).count()
    }

    /// A picture of 8 bits.
    pub fn eight(width: usize, height: usize) -> Format {
        Format { width, height, bit_depths: [8; 2], ..Format::default() }
    }

    fn sample(plane: usize, x: usize, y: usize) -> u8 {
        (y * 7 + x * 3 + plane * 40) as u8
    }

    fn motion(x: usize, y: usize) -> StoredMotion {
        let motion = Motion { pred: PRED_L0, ref_idx: [0, -1], mv: [[x as i16, y as i16], [0; 2]] };
        StoredMotion { motion, ..StoredMotion::default() }
    }

    /// Whether every line of every plane is found, whichever band is first.
    fn check_lines<S: Sample>(picture: &RefPicture<S>, height: usize, sample: impl Fn(usize, usize, usize) -> S) {
        let chroma = picture.format().chroma;
        for component in 0..chroma.count::<S>() {
            for near in [0, height / 2, height - 1] {
                let plane = picture.near(near).plane(component);
                let (across, down) = chroma.shifts::<S>(component);
                assert_eq!((plane.width, plane.height), (24 >> across, height >> down));
                for y in 0..plane.height {
                    let line: Vec<S> = (0..plane.width).map(|x| sample(component, x, y)).collect();
                    assert_eq!(plane.line(y), line, "{}, {component}: {y}", picture.format());
                }
                let rows = plane.rows(5, 1).take(plane.height - 1);
                for (y, row) in (1..).zip(rows) {
                    assert_eq!(row[0], sample(component, 5, y));
                }
            }
        }
    }

    /// Every line and every block of motion is found, whatever the bands are,
    /// and however short the last row of coding tree blocks is.
    #[test]
    fn lines_and_motion_are_found_in_their_bands() {
        for log2_ctb in 4..=6u32 {
            for height in (8..=200usize).step_by(8) {
                let rows = height.div_ceil(1 << log2_ctb);
                let single: Vec<usize> = (1..=rows).collect();
                // Two rows of tiles, the first a third of the picture.
                let first = rows.div_ceil(3);
                let tiles: Vec<usize> = (0..rows).map(|row| if row < first { first } else { rows }).collect();
                for row_ends in [single, tiles] {
                    let layout = BandLayout::new(eight(24, height), log2_ctb, &row_ends);
                    let picture = ready(0, layout, sample, motion);
                    assert_eq!(picture.format(), eight(24, height));
                    check_lines(&picture, height, sample);
                    // The same with every other kind of chroma.
                    let wide = |component, x, y| Wide(sample(component, x, y).into());
                    for chroma in [0, 2, 3].map(Chroma::of_type) {
                        let layout = BandLayout::new(Format { chroma, ..eight(24, height) }, log2_ctb, &row_ends);
                        check_lines(&ready(0, layout, wide, motion), height, wide);
                    }
                    for y in (0..height).step_by(8) {
                        assert_eq!(picture.col_motion_at(23, y), motion(1, y / 16), "{log2_ctb}, {height}: {y}");
                    }
                }
            }
        }
    }

    /// Half of the range of each component, whatever was there before.
    fn generated_is_grey<S: Sample>(bit_depths: [u32; 2], grey: [u16; 3]) {
        let stash = Arc::default();
        // A buffer that was used before, and smaller.
        let mut used = Band { motion: vec![motion(3, 3)], ..Band::default() };
        used.planes[0] = vec![S::from_u16(7); 100];
        Stash::put(&stash, used);
        let format = Format { width: 40, height: 24, bit_depths, ..Format::default() };
        let layout = Arc::new(BandLayout::new(format, 4, &[1, 2]));
        let picture = RefPicture::generated(5, layout, &stash);
        assert_eq!(picture.poc, 5);
        for (component, grey) in grey.into_iter().enumerate() {
            let plane = picture.near(0).plane(component);
            assert!((0..plane.height).all(|y| plane.line(y).iter().all(|&sample| sample.to_u16() == grey)));
        }
        assert_eq!(picture.col_motion_at(39, 23), StoredMotion::default());
        assert_eq!(picture.col_motion_at(0, 0), StoredMotion::default());
    }

    #[test]
    fn a_generated_picture_is_grey_and_has_no_motion() {
        generated_is_grey::<u8>([8, 8], [128; 3]);
        generated_is_grey::<u16>([10, 10], [512; 3]);
        generated_is_grey::<u16>([8, 9], [128, 256, 256]);
    }
}
