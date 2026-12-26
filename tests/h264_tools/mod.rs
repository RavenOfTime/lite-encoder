//! Writes tiny H.264 streams by hand, for tests of what no encoder at hand
//! produces. Every macroblock has either a colour of its own or shows what a
//! picture before it has, so what a decoder should give can be told by eye.

#![allow(dead_code)]

use std::time::Duration;

use lite_encoder::codec::h264::annexb;
use lite_encoder::codec::h264::decoder::Frontend;
use lite_encoder::codec::h264::picture::Structure;
use lite_encoder::media::{Decoder, Frame};
use lite_encoder::Error;

/// A bit string.
#[derive(Default, Clone)]
pub struct Bits {
    bytes: Vec<u8>,
    /// Bits used of the last byte, 0 when that is full.
    used: u32,
}

impl Bits {
    pub fn u(&mut self, value: u32, count: u32) -> &mut Self {
        for shift in (0..count).rev() {
            if self.used == 0 {
                self.bytes.push(0);
            }
            let bit = (value >> shift & 1) as u8;
            *self.bytes.last_mut().unwrap() |= bit << (7 - self.used);
            self.used = (self.used + 1) % 8;
        }
        self
    }

    pub fn flag(&mut self, value: bool) -> &mut Self {
        self.u(u32::from(value), 1)
    }

    pub fn ue(&mut self, value: u32) -> &mut Self {
        let code = value + 1;
        let length = 32 - code.leading_zeros();
        self.u(0, length - 1).u(code, length)
    }

    pub fn se(&mut self, value: i32) -> &mut Self {
        self.ue(if value > 0 { 2 * value as u32 - 1 } else { 2 * value.unsigned_abs() })
    }

    fn align(&mut self) -> &mut Self {
        while self.used != 0 {
            self.u(0, 1);
        }
        self
    }

    /// The unit with this header byte and these bits: start code, stop bit and
    /// escapes added.
    pub fn nal(&self, header: u8) -> Vec<u8> {
        let mut bits = self.clone();
        bits.u(1, 1).align();
        let mut out = vec![0, 0, 0, 1, header];
        let mut zeros = 0;
        for byte in bits.bytes {
            if zeros == 2 && byte <= 3 {
                out.push(3);
                zeros = 0;
            }
            out.push(byte);
            zeros = if byte == 0 { zeros + 1 } else { 0 };
        }
        out
    }
}

/// What the parameter sets say. The rest is fixed: CAVLC, 4 bits of
/// `frame_num`, order count type 0 with 8 bits, no deblocking.
#[derive(Clone, Copy)]
pub struct Sets {
    pub width_mbs: u32,
    /// Of a whole frame.
    pub height_mbs: u32,
    pub max_refs: u32,
    pub gaps_allowed: bool,
    /// `weighted_bipred_idc`; P slices have weights if it is 1.
    pub weighting: u32,
    /// How many pictures can come before one in the stream and after it on
    /// the screen.
    pub reorder: u32,
    /// Whether frames can be coded as two fields. Every picture then has a
    /// `structure`.
    pub interlaced: bool,
}

impl Default for Sets {
    fn default() -> Self {
        Self {
            width_mbs: 2,
            height_mbs: 2,
            max_refs: 4,
            gaps_allowed: false,
            weighting: 0,
            reorder: 0,
            interlaced: false,
        }
    }
}

impl Sets {
    pub fn write(&self) -> Vec<u8> {
        let mut sps = Bits::default();
        // Main profile, level 3.
        sps.u(77, 8).u(0, 8).u(30, 8).ue(0).ue(0).ue(0).ue(4);
        sps.ue(self.max_refs).flag(self.gaps_allowed);
        if self.interlaced {
            sps.ue(self.width_mbs - 1).ue(self.height_mbs / 2 - 1).flag(false).flag(false);
        } else {
            sps.ue(self.width_mbs - 1).ue(self.height_mbs - 1).flag(true);
        }
        // Direct prediction by 8x8 blocks, no cropping, and of the rest only
        // how much reordering there is.
        sps.flag(true).flag(false).flag(true);
        sps.u(0, 8).flag(true).flag(true);
        sps.ue(0).ue(0).ue(10).ue(10).ue(self.reorder).ue(self.max_refs);
        let mut pps = Bits::default();
        pps.ue(0).ue(0).flag(false).flag(false).ue(0).ue(0).ue(0);
        pps.flag(self.weighting == 1).u(self.weighting, 2);
        pps.se(0).se(0).se(0).flag(true).flag(false).flag(false);
        [sps.nal(0x67), pps.nal(0x68)].concat()
    }
}

/// A macroblock.
#[derive(Clone, Copy)]
pub enum Mb {
    /// Every sample has this value.
    Colour(u8),
    /// The same place in entry `.0` of list 0, or wherever the blocks around
    /// it come from.
    First(u32),
    /// As `First`, this many quarter samples right and down of that.
    Moved(u32, i32, i32),
    /// In entry `.0` of list 1.
    Second(u32),
    /// Predicted from an entry of each list.
    Both(u32, u32),
    /// Left out of the stream.
    Skip,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    I,
    P,
    B,
}

/// Three bits each in `modification_of_pic_nums_idc` and its operand.
pub type ListMod = (u32, u32);

/// Weight and offset for luma and for both chroma planes alike.
pub type Weight = Option<(i32, i32)>;

/// A picture of one slice.
#[derive(Clone)]
pub struct Coded<'a> {
    pub kind: Kind,
    pub idr: bool,
    /// Whether others may refer to it.
    pub reference: bool,
    pub frame_num: u32,
    /// What it is, if the video is interlaced.
    pub structure: Option<Structure>,
    /// For a B picture: skipped macroblocks take their motion from the first
    /// picture of list 1 rather than from the macroblocks around them.
    pub temporal: bool,
    pub poc: u32,
    /// Entries of list 0 and 1.
    pub active: [u32; 2],
    pub mods: [&'a [ListMod]; 2],
    /// Denominator (log 2) and the weights of every entry, if the parameter
    /// sets ask for them.
    pub weights: Option<(u32, [&'a [Weight]; 2])>,
    pub long_term_idr: bool,
    /// Memory management operations: number and operands. Empty for the sliding
    /// window.
    pub operations: &'a [&'a [u32]],
    pub mbs: &'a [Mb],
}

impl Default for Coded<'_> {
    fn default() -> Self {
        Self {
            kind: Kind::I,
            idr: false,
            reference: true,
            frame_num: 0,
            structure: None,
            temporal: false,
            poc: 0,
            active: [1, 1],
            mods: [&[], &[]],
            weights: None,
            long_term_idr: false,
            operations: &[],
            mbs: &[],
        }
    }
}

impl Coded<'_> {
    pub fn write(&self) -> Vec<u8> {
        let lists = match self.kind {
            Kind::I => 0,
            Kind::P => 1,
            Kind::B => 2,
        };
        let mut bits = Bits::default();
        bits.ue(0).ue([7, 5, 6][lists]);
        bits.ue(0).u(self.frame_num, 4);
        match self.structure {
            None => {}
            Some(Structure::Frame) => {
                bits.flag(false);
            }
            Some(field) => {
                bits.flag(true).flag(field == Structure::Bottom);
            }
        }
        if self.idr {
            bits.ue(0);
        }
        bits.u(self.poc, 8);
        if self.kind == Kind::B {
            bits.flag(!self.temporal);
        }
        if lists > 0 {
            bits.flag(true);
            self.active[..lists].iter().for_each(|&count| {
                bits.ue(count - 1);
            });
        }
        for mods in &self.mods[..lists] {
            bits.flag(!mods.is_empty());
            if !mods.is_empty() {
                for &(idc, operand) in *mods {
                    bits.ue(idc).ue(operand);
                }
                bits.ue(3);
            }
        }
        if let Some((denominator, tables)) = self.weights {
            bits.ue(denominator).ue(denominator);
            for weight in tables[..lists].iter().copied().flatten() {
                bits.flag(weight.is_some());
                if let Some((weight, offset)) = *weight {
                    bits.se(weight).se(offset);
                }
                bits.flag(weight.is_some());
                if let Some((weight, offset)) = *weight {
                    bits.se(weight).se(offset).se(weight).se(offset);
                }
            }
        }
        if self.idr {
            bits.flag(false).flag(self.long_term_idr);
        } else if self.reference {
            bits.flag(!self.operations.is_empty());
            if !self.operations.is_empty() {
                for &value in self.operations.iter().copied().flatten() {
                    bits.ue(value);
                }
                bits.ue(0);
            }
        }
        // Quantiser, no deblocking.
        bits.se(0).ue(1);
        self.write_macroblocks(&mut bits);
        bits.nal(if self.idr {
            0x65
        } else if self.reference {
            0x41
        } else {
            0x01
        })
    }

    fn write_macroblocks(&self, bits: &mut Bits) {
        let mut skipped = 0;
        for &mb in self.mbs {
            if matches!(mb, Mb::Skip) {
                skipped += 1;
                continue;
            }
            if self.kind != Kind::I {
                bits.ue(std::mem::take(&mut skipped));
            }
            let ref_idx = |bits: &mut Bits, list: usize, idx: u32| {
                match self.active[list] {
                    1 => {}
                    2 => {
                        bits.flag(idx == 0);
                    }
                    _ => {
                        bits.ue(idx);
                    }
                };
            };
            match mb {
                Mb::Colour(colour) => {
                    bits.ue(match self.kind {
                        Kind::I => 25,
                        Kind::P => 30,
                        Kind::B => 48,
                    });
                    bits.align();
                    for _ in 0..384 {
                        bits.u(u32::from(colour), 8);
                    }
                    continue;
                }
                Mb::First(idx) => {
                    bits.ue(u32::from(self.kind == Kind::B));
                    ref_idx(bits, 0, idx);
                    bits.se(0).se(0);
                }
                Mb::Moved(idx, x, y) => {
                    bits.ue(u32::from(self.kind == Kind::B));
                    ref_idx(bits, 0, idx);
                    bits.se(x).se(y);
                }
                Mb::Second(idx) => {
                    bits.ue(2);
                    ref_idx(bits, 1, idx);
                    bits.se(0).se(0);
                }
                Mb::Both(first, second) => {
                    bits.ue(3);
                    ref_idx(bits, 0, first);
                    ref_idx(bits, 1, second);
                    bits.se(0).se(0).se(0).se(0);
                }
                Mb::Skip => unreachable!(),
            }
            // Nothing is added to the prediction.
            bits.ue(0);
        }
        if skipped > 0 {
            bits.ue(skipped);
        }
    }
}

/// Everything a decoder gives for a stream: a value per picture, or the error
/// in its place.
pub fn decode<T>(
    stream: &[u8],
    threads: usize,
    mut look: impl FnMut(&Frame) -> T,
) -> Vec<Result<T, String>> {
    let mut decoder = Frontend::with_threads(threads);
    let mut results = Vec::new();
    let mut take = |result: Result<Vec<Frame>, Error>| {
        let more = !matches!(&result, Ok(frames) if frames.is_empty());
        match result {
            Ok(frames) => results.extend(frames.iter().map(&mut look).map(Ok)),
            Err(error) => results.push(Err(error.to_string())),
        }
        more
    };
    for unit in annexb::access_units(stream) {
        take(decoder.decode_access_unit(unit, Duration::ZERO));
    }
    while take(decoder.flush()) {}
    results
}

/// The colour of every macroblock of a frame, checking that it has only one,
/// and the same in all planes.
pub fn colours(frame: &Frame) -> Vec<u8> {
    let (columns, rows) = (frame.width as usize / 16, frame.height as usize / 16);
    let mut colours = Vec::new();
    for mb in 0..columns * rows {
        let first = frame.planes[0][mb / columns * 16 * frame.strides[0] + mb % columns * 16];
        for (plane, size) in [16, 8, 8].into_iter().enumerate() {
            for y in 0..size {
                let line = (mb / columns * size + y) * frame.strides[plane] + mb % columns * size;
                let line = &frame.planes[plane][line..][..size];
                assert!(
                    line.iter().all(|&sample| sample == first),
                    "macroblock {mb} plane {plane} line {y}: {line:?}, not {first}"
                );
            }
        }
        colours.push(first);
    }
    colours
}

/// [`colours`] of the top and of the bottom field of a frame.
pub fn field_colours(frame: &Frame) -> [Vec<u8>; 2] {
    [0, 1].map(|parity| {
        let planes = std::array::from_fn(|plane| {
            let lines = frame.planes[plane].chunks(frame.strides[plane]);
            lines.skip(parity).step_by(2).collect::<Vec<_>>().concat()
        });
        colours(&Frame { height: frame.height / 2, planes, ..frame.clone() })
    })
}

/// [`colours`] of all pictures at several thread counts, which must agree.
pub fn decode_colours(stream: &[u8]) -> Vec<Result<Vec<u8>, String>> {
    decode_alike(stream, colours)
}

/// What `look` sees in all pictures at several thread counts, which must agree.
///
/// With `H264_TOOLS_KEEP` set to a folder the streams are written there, to
/// look at them with another decoder.
pub fn decode_alike<T: PartialEq + std::fmt::Debug>(
    stream: &[u8],
    look: impl Fn(&Frame) -> T,
) -> Vec<Result<T, String>> {
    if let Some(folder) = std::env::var_os("H264_TOOLS_KEEP") {
        let sum = stream.iter().fold(0u32, |sum, &byte| {
            sum.wrapping_mul(16_777_619) ^ u32::from(byte)
        });
        let name = std::path::Path::new(&folder).join(format!("{sum:08x}.h264"));
        std::fs::write(name, stream).unwrap();
    }
    let alone = decode(stream, 1, &look);
    for threads in [2, 7] {
        assert_eq!(decode(stream, threads, &look), alone, "{threads} threads");
    }
    alone
}
