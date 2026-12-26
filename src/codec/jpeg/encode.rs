//! From a picture to a baseline JPEG file, with Huffman tables made for it.
//!
//! The coefficients of the whole picture are chosen and written down as
//! [`Token`]s first. Their counts give the tables, and with these the tokens
//! become the data of the one scan.

use super::dct::{forward, forward_factors, PLACES};
use super::markers::marker;
use super::tables::{
    HuffmanSpec, AC_CHROMA, AC_LUMA, CHROMA_QUANTISERS, LUMA_QUANTISERS, MPEG_QUANTISERS, ZIGZAG,
};
use super::trellis::Trellis;
use super::{Colours, Component, JpegInfo, JpegPicture};
use crate::codec::deflate::lengths::{canonical_codes, code_lengths};
use crate::codec::deflate::Effort;
use crate::{Error, Result};

/// How coarsely the coefficients are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quality {
    /// 1 to 100, with 100 the finest: the example tables of Annex K, scaled
    /// as in the software of the Independent JPEG Group and so in most others.
    /// 50 is the tables as they are.
    Percent(u8),
    /// 1 to 31, with 1 the finest: ffmpeg's `-q:v`.
    Scale(u8),
}

impl Quality {
    /// The quantisers for luma and chroma, in zig-zag order.
    fn tables(self) -> Result<[[u8; 64]; 2]> {
        let in_order = |table: &[u8; 64], scaled: &dyn Fn(u32) -> u32| -> [u8; 64] {
            ZIGZAG.map(|place| scaled(table[usize::from(place)].into()).clamp(1, 255) as u8)
        };
        match self {
            Quality::Percent(percent @ 1..=100) => {
                let percent = u32::from(percent);
                let scale = if percent < 50 { 5000 / percent } else { 200 - 2 * percent };
                let scaled = |value: u32| (value * scale + 50) / 100;
                Ok([&LUMA_QUANTISERS, &CHROMA_QUANTISERS].map(|table| in_order(table, &scaled)))
            }
            Quality::Scale(scale @ 1..=31) => {
                let mut table = in_order(&MPEG_QUANTISERS, &|value| value * u32::from(scale) / 8);
                // The first coefficient does not follow the scale in MPEG-1.
                table[0] = 8;
                Ok([table; 2])
            }
            _ => Err(Error::Spec(format!("JPEG has no quality {self:?}"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JpegOptions {
    pub quality: Quality,
    pub effort: Effort,
    /// Units between two restart markers, which let a decoder go on after
    /// damage. 0 is for none.
    pub restart_interval: u16,
}

/// Encode a picture as a baseline JPEG file. The orientation, the shape of the
/// pixels and the ICC profile of `info` go into the file.
pub fn encode(picture: &JpegPicture, info: &JpegInfo, options: &JpegOptions) -> Result<Vec<u8>> {
    picture.check()?;
    let quantisers = options.quality.tables()?;
    let blocks: u32 = picture.components.iter().map(Component::blocks).sum();
    if picture.components.len() > 1 && blocks > 10 {
        // Clause B.2.3.
        return Err(Error::Spec("the sampling factors of the JPEG picture are too large".into()));
    }

    let mut chooser = Chooser::new(picture, &quantisers, options);
    let mut tokens = Vec::new();
    let mut counts = chooser.run(&mut tokens);
    if options.effort == Effort::Slow {
        // Again, with what the codes really take.
        chooser.trellises = [0, 1].map(|class| {
            Trellis::new(&quantisers[class], &code_sizes(&counts.0[2 + class]), 64)
        });
        counts = chooser.run(&mut tokens);
    }
    let codes = counts.0.each_ref().map(Code::new);

    let mut file = vec![0xFF, marker::SOI];
    write_applications(picture, info, &mut file)?;
    let has_chroma = picture.colours == Colours::YCbCr;
    let classes = if has_chroma { 2 } else { 1 };
    let mut body = Vec::new();
    for (class, table) in quantisers[..classes].iter().enumerate() {
        body.push(class as u8);
        body.extend(table);
    }
    write_segment(&mut file, marker::DQT, &body);

    let size = |side: u32| (side as u16).to_be_bytes();
    body = [&[8][..], &size(picture.height), &size(picture.width)].concat();
    body.push(picture.components.len() as u8);
    for (id, component) in (1..).zip(&picture.components) {
        body.extend([id, component.across << 4 | component.down, u8::from(has_chroma && id > 1)]);
    }
    write_segment(&mut file, marker::SOF0, &body);

    body.clear();
    for (i, code) in codes.iter().enumerate().filter(|(i, _)| i % 2 < classes) {
        // The first two are for first coefficients, the last two for others.
        body.push((((i / 2) << 4) | (i % 2)) as u8);
        body.extend(code.counts);
        body.extend(&code.symbols);
    }
    write_segment(&mut file, marker::DHT, &body);
    if options.restart_interval > 0 {
        write_segment(&mut file, marker::DRI, &options.restart_interval.to_be_bytes());
    }

    body = vec![picture.components.len() as u8];
    for (id, _) in (1..).zip(&picture.components) {
        body.extend([id, if has_chroma && id > 1 { 0x11 } else { 0 }]);
    }
    body.extend([0, 63, 0]);
    write_segment(&mut file, marker::SOS, &body);
    write_tokens(&tokens, &codes, &mut file);
    file.extend([0xFF, marker::EOI]);
    Ok(file)
}

fn write_segment(file: &mut Vec<u8>, marker: u8, body: &[u8]) {
    file.extend([0xFF, marker]);
    file.extend((body.len() as u16 + 2).to_be_bytes());
    file.extend(body);
}

/// What says how to show the picture.
fn write_applications(picture: &JpegPicture, info: &JpegInfo, file: &mut Vec<u8>) -> Result<()> {
    match picture.colours {
        Colours::Gray | Colours::YCbCr => {
            // T.871, clause 10.1: a pixel is as wide as there are dots down.
            let aspect = info.pixel_aspect.map(|aspect| [aspect.height(), aspect.width()]);
            let [across, down] = aspect.unwrap_or([1, 1]).map(|side| u16::try_from(side).ok());
            let (across, down) = across.zip(down).unwrap_or((1, 1));
            let [x, y] = [across, down].map(u16::to_be_bytes);
            let body = [&b"JFIF\0\x01\x02\0"[..], &x, &y, &[0, 0]].concat();
            write_segment(file, marker::APP0, &body);
        }
        // The last byte is the transform.
        Colours::Rgb | Colours::Cmyk => write_segment(file, marker::APP14, b"Adobe\0\x64\0\0\0\0\0"),
        Colours::Ycck => write_segment(file, marker::APP14, b"Adobe\0\x64\0\0\0\0\x02"),
    }
    match info.orientation {
        1 => {}
        orientation @ 2..=8 => {
            // A TIFF header, and a directory with one entry and none after it.
            let mut body = b"Exif\0\0MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0".to_vec();
            body.extend([orientation, 0, 0, 0, 0, 0, 0]);
            write_segment(file, marker::APP1, &body);
        }
        other => return Err(Error::Spec(format!("{other} is no orientation"))),
    }
    if let Some(profile) = &info.icc_profile {
        // ICC.1, clause B.4.
        let pieces = profile.chunks(65_519);
        let count = u8::try_from(pieces.len())
            .map_err(|_| Error::Spec("the ICC profile is too large for a JPEG file".into()))?;
        for (number, piece) in (1..=count).zip(pieces) {
            let body = [&b"ICC_PROFILE\0"[..], &[number, count], piece].concat();
            write_segment(file, marker::APP2, &body);
        }
    }
    Ok(())
}

/// A symbol to encode and the bits after its code: the class of the code from
/// bit 24, the symbol from bit 16, and then the bits. The low half of the
/// symbol says how many there are.
type Token = u32;

/// How far `Effort::Fast` moves coefficients towards 0 before it rounds them.
/// Smaller values are cheaper and more frequent, so that this pays.
const FAST_SHRINK: f32 = 0.12;

/// Stands for a restart marker.
const RESTART: Token = u32::MAX;

/// Classes of codes: first coefficients of luma and of chroma, and then the
/// other coefficients of both.
const CLASSES: usize = 4;

/// The symbols after which a block ends, and for 16 zeros (clause F.1.2.2.1).
const END: u32 = 0;
const ZEROS: u32 = 0xF0;

/// How often each symbol of each class occurs.
#[derive(Debug, Clone)]
struct Counts([[u32; 256]; CLASSES]);

/// Goes over a picture and chooses its coefficients.
struct Chooser<'a> {
    picture: &'a JpegPicture,
    /// What to multiply the results of [`forward`] by, in the order of a block,
    /// for luma and chroma.
    factors: [[f32; 64]; 2],
    trellises: [Trellis; 2],
    is_fast: bool,
    restart_interval: usize,
}

impl<'a> Chooser<'a> {
    fn new(picture: &'a JpegPicture, quantisers: &[[u8; 64]; 2], options: &JpegOptions) -> Self {
        let factors = quantisers.map(|table| {
            let mut factors = forward_factors();
            for (&place, quantiser) in PLACES.iter().zip(table) {
                factors[usize::from(place)] /= f32::from(quantiser);
            }
            factors
        });
        // Until the picture has codes of its own, the example ones will do.
        let [luma, chroma] = [AC_LUMA, AC_CHROMA].map(sizes_of);
        // More than two dropped in a row are rare, except at the end.
        let trellis = |class: usize, sizes| Trellis::new(&quantisers[class], sizes, 3);
        let trellises = [trellis(0, &luma), trellis(1, &chroma)];
        Chooser {
            picture,
            factors,
            trellises,
            is_fast: options.effort == Effort::Fast,
            restart_interval: options.restart_interval.into(),
        }
    }

    /// Choose all coefficients anew.
    fn run(&self, tokens: &mut Vec<Token>) -> Counts {
        tokens.clear();
        let mut counts = Counts([[0; 256]; CLASSES]);
        let components = &self.picture.components;
        let has_chroma = self.picture.colours == Colours::YCbCr;
        let (across, down) = self.picture.largest_factors();
        // Clause A.2: with one component a unit is a block.
        let is_alone = components.len() == 1;
        let unit = if is_alone { (8, 8) } else { (8 * u32::from(across), 8 * u32::from(down)) };
        let units_across = self.picture.width.div_ceil(unit.0) as usize;
        let units_down = self.picture.height.div_ceil(unit.1) as usize;
        let mut predictions = [0; 4];
        for i in 0..units_across * units_down {
            if self.restart_interval > 0 && i > 0 && i % self.restart_interval == 0 {
                tokens.push(RESTART);
                predictions = [0; 4];
            }
            let (unit_x, unit_y) = (i % units_across, i / units_across);
            for (number, component) in components.iter().enumerate() {
                let class = usize::from(has_chroma && number > 0);
                let (across, down) = if is_alone {
                    (1, 1)
                } else {
                    (usize::from(component.across), usize::from(component.down))
                };
                for part in 0..across * down {
                    let x = unit_x * across + part % across;
                    let y = unit_y * down + part / across;
                    let prediction = &mut predictions[number];
                    self.block(component, (x, y), class, prediction, tokens, &mut counts);
                }
            }
        }
        counts
    }

    /// Choose the coefficients of one block.
    fn block(
        &self,
        component: &Component,
        (x, y): (usize, usize),
        class: usize,
        prediction: &mut i32,
        tokens: &mut Vec<Token>,
        counts: &mut Counts,
    ) {
        let mut push = |class: usize, symbol: u32, bits: u32| {
            counts.0[class][symbol as usize] += 1;
            tokens.push((class as u32) << 24 | symbol << 16 | bits);
        };
        let Some(samples) = component.block(x, y) else {
            // Nobody sees this block: the cheapest one will do.
            push(class, 0, 0);
            push(2 + class, END, 0);
            return;
        };
        let mut block = forward(&samples);
        for (value, factor) in block.as_flattened_mut().iter_mut().zip(&self.factors[class]) {
            *value *= factor;
        }

        let first = block[0][0].round_ties_even() as i32;
        let (size, bits) = magnitude(first - *prediction);
        *prediction = first;
        push(class, size, bits);

        let shrink = if self.is_fast { FAST_SHRINK } else { 0.0 };
        let (mut levels, mut used) = rounded(&block, shrink);
        if !self.is_fast {
            self.trellises[class].choose(&block, &mut levels, &mut used);
        }
        let mut next = 1;
        while used != 0 {
            let place = used.trailing_zeros();
            used &= used - 1;
            let mut zeros = place - next;
            next = place + 1;
            while zeros > 15 {
                push(2 + class, ZEROS, 0);
                zeros -= 16;
            }
            let level = levels[usize::from(PLACES[place as usize])];
            let (size, bits) = magnitude(level.into());
            push(2 + class, zeros << 4 | size, bits);
        }
        if next < 64 {
            push(2 + class, END, 0);
        }
    }
}

/// The nearest whole numbers to the coefficients of a block moved towards 0 by
/// `shrink`, in the same order, and which of them are not 0, in zig-zag order.
/// The first one is left out of that.
fn rounded(block: &[[f32; 8]; 8], shrink: f32) -> ([i16; 64], u64) {
    let mut levels = [0i16; 64];
    for (level, &value) in levels.iter_mut().zip(block.as_flattened()) {
        // The rounding constant of `dct`. No coefficient has over 11 bits.
        *level = (value - shrink.copysign(value) + 12_582_912.0).to_bits() as i16;
    }
    let mut is_used = [0u8; 64];
    for (used, &level) in is_used.iter_mut().zip(&levels) {
        *used = u8::from(level != 0);
    }
    let mut used = 0;
    for (eight, places) in is_used.as_chunks::<8>().0.iter().zip(&COLUMN_BITS) {
        // Gather the eight bytes into eight bits.
        let bits = u64::from_le_bytes(*eight).wrapping_mul(0x0102_0408_1020_4080) >> 56;
        used |= places[bits as usize];
    }
    (levels, used & !1)
}

/// For each column of a block and each set of its coefficients, their places
/// in the zig-zag order.
static COLUMN_BITS: [[u64; 256]; 8] = {
    let mut table = [[0; 256]; 8];
    let mut i = 0;
    while i < 64 {
        let (column, row) = ((PLACES[i] / 8) as usize, PLACES[i] % 8);
        let mut set = 0;
        while set < 256 {
            if set >> row & 1 == 1 {
                table[column][set] |= 1 << i;
            }
            set += 1;
        }
        i += 1;
    }
    table
};

/// How many bits a value takes, and these bits (clause F.1.2.1).
fn magnitude(value: i32) -> (u32, u32) {
    let size = 32 - value.unsigned_abs().leading_zeros();
    let bits = if value < 0 { value - 1 } else { value };
    (size, bits as u32 & ((1 << size) - 1))
}

impl Component {
    /// Blocks in a unit of several components.
    fn blocks(&self) -> u32 {
        u32::from(self.across) * u32::from(self.down)
    }

    /// The samples of a block, less 128, with those at the edge repeated
    /// outside of the picture. `None` when all of it lies outside.
    fn block(&self, x: usize, y: usize) -> Option<[[f32; 8]; 8]> {
        let (left, top) = (8 * x, 8 * y);
        let (width, height) = (self.width as usize, self.height as usize);
        if left >= width || top >= height {
            return None;
        }
        let mut out = [[0.0; 8]; 8];
        for (i, out) in out.iter_mut().enumerate() {
            let row = &self.samples[(top + i).min(height - 1) * self.stride..][..width];
            if let Some(samples) = row[left..].first_chunk::<8>() {
                *out = samples.map(|sample| f32::from(sample) - 128.0);
            } else {
                *out = std::array::from_fn(|j| f32::from(row[(left + j).min(width - 1)]) - 128.0);
            }
        }
        Some(out)
    }
}

/// How many bits each symbol of a table takes, without the bits after it.
fn sizes_of(table: HuffmanSpec) -> [u8; 256] {
    let mut sizes = [0; 256];
    let lengths = (1..).zip(table.counts);
    let lengths = lengths.flat_map(|(length, &count)| std::iter::repeat_n(length, count.into()));
    for (&symbol, length) in table.symbols.iter().zip(lengths) {
        sizes[usize::from(symbol)] = length;
    }
    sizes
}

/// The lengths of the best code of at most 16 bits for these symbols.
fn code_sizes(counts: &[u32; 256]) -> [u8; 256] {
    // No code may be all ones (clause C.2). One more symbol, rarer than all
    // others, takes that one.
    let doubled: Vec<u32> = counts.iter().map(|count| 2 * count).chain([1]).collect();
    let lengths = code_lengths(&doubled, 16);
    std::array::from_fn(|symbol| lengths[symbol])
}

/// A Huffman code, for a file and for encoding.
#[derive(Debug, Clone)]
struct Code {
    /// Clause B.2.4.2.
    counts: [u8; 16],
    symbols: Vec<u8>,
    /// The code of each symbol from bit 8, and its length below.
    codes: [u32; 256],
}

impl Code {
    fn new(counts: &[u32; 256]) -> Code {
        let sizes = code_sizes(counts);
        let codes = canonical_codes(&sizes);
        let mut symbols: Vec<u8> = (0..=255).filter(|&s| sizes[usize::from(s)] > 0).collect();
        symbols.sort_by_key(|&symbol| sizes[usize::from(symbol)]);
        Code {
            counts: std::array::from_fn(|i| {
                sizes.iter().filter(|&&size| usize::from(size) == i + 1).count() as u8
            }),
            symbols,
            codes: std::array::from_fn(|i| u32::from(codes[i]) << 8 | u32::from(sizes[i])),
        }
    }
}

/// Write the entropy-coded segments (clause F.1.2).
fn write_tokens(tokens: &[Token], codes: &[Code; CLASSES], file: &mut Vec<u8>) {
    let mut writer = Writer { out: file, buffer: 0, count: 0 };
    let mut restarts = 0;
    for &token in tokens {
        if token == RESTART {
            writer.finish();
            writer.out.extend([0xFF, marker::RST0 + restarts % 8]);
            restarts = (restarts + 1) % 8;
            continue;
        }
        let code = codes[(token >> 24 & 3) as usize].codes[(token >> 16 & 0xFF) as usize];
        let (length, size) = (code & 0xFF, token >> 16 & 15);
        writer.put(u64::from(code >> 8) << size | u64::from(token & 0xFFFF), length + size);
    }
    writer.finish();
}

struct Writer<'a> {
    out: &'a mut Vec<u8>,
    /// The last bits, at the low end.
    buffer: u64,
    count: u32,
}

impl Writer<'_> {
    /// Write up to 32 bits.
    #[inline(always)]
    fn put(&mut self, bits: u64, count: u32) {
        self.buffer = self.buffer << count | bits;
        self.count += count;
        if self.count >= 32 {
            self.count -= 32;
            let bytes = ((self.buffer >> self.count) as u32).to_be_bytes();
            self.write(&bytes);
        }
    }

    /// Clause F.1.2.3: a zero goes after each 0xFF.
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        if !bytes.contains(&0xFF) {
            self.out.extend_from_slice(bytes);
            return;
        }
        for &byte in bytes {
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0);
            }
        }
    }

    /// Fill the last byte with ones.
    fn finish(&mut self) {
        let missing = (8 - self.count % 8) % 8;
        let bits = self.buffer << missing | ((1 << missing) - 1);
        let count = (self.count + missing) / 8;
        let bytes = (bits as u32).to_be_bytes();
        self.write(&bytes[4 - count as usize..]);
        (self.buffer, self.count) = (0, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_have_the_bits_of_the_standard() {
        // Table F.1 and the text after it.
        for (value, size, bits) in
            [(0, 0, 0), (1, 1, 1), (-1, 1, 0), (5, 3, 5), (-5, 3, 2), (-1024, 11, 1023)]
        {
            assert_eq!(magnitude(value), (size, bits));
        }
    }

    #[test]
    fn no_code_is_all_ones() {
        for used in [1, 2, 3, 200] {
            let counts = std::array::from_fn(|i| u32::from(i < used) * (1 << (i % 20)));
            let code = Code::new(&counts);
            let number: usize = code.counts.iter().map(|&count| usize::from(count)).sum();
            assert_eq!((number, code.symbols.len()), (used, used));
            for entry in code.codes.iter().filter(|&&entry| entry & 0xFF > 0) {
                assert_ne!(entry >> 8, (1 << (entry & 0xFF)) - 1);
            }
        }
    }

    #[test]
    fn a_byte_of_ones_is_followed_by_zero() {
        let mut out = Vec::new();
        let mut writer = Writer { out: &mut out, buffer: 0, count: 0 };
        for _ in 0..5 {
            writer.put(0xFF, 8);
        }
        writer.put(1, 3);
        writer.finish();
        assert_eq!(out, [0xFF, 0, 0xFF, 0, 0xFF, 0, 0xFF, 0, 0xFF, 0, 0b0011_1111]);
    }

    #[test]
    fn coefficients_are_rounded_and_found() {
        let mut block = [[0.0; 8]; 8];
        // The second, third and last of the zig-zag order.
        (block[0][0], block[1][0], block[0][1], block[7][7]) = (9.0, -1.6, 0.4, 0.6);
        let (levels, used) = rounded(&block, 0.0);
        assert_eq!((levels[0], levels[8], levels[1], levels[63]), (9, -2, 0, 1));
        assert_eq!(used, 1 << 63 | 1 << 1);
    }
}
