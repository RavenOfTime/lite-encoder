//! Pictures in, packets out: the four 4:2:2 kinds, from 8-bit 4:2:0 pictures.
//!
//! Every picture is a key picture and is to have the size that goes with its kind.
//! So its coefficients are counted by size, which tells about how coarse they have
//! to be. All slices are encoded like that, side by side. Then some of them are
//! encoded once more, a little finer or coarser, until the picture has its size.

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use super::codes::{write_coefficients, Signed, MOST_BYTES};
use super::forward::{leftover, Forward, Strip, BLOCKS_PER_MB};
use super::header::{scale, slice_in_row, slices_per_row, FrameHeader, Matrix, Scan, MOST_IN_SLICE};
use super::transform::scan;
use super::NAMES;
use crate::avx2::{self, Kernel};
use crate::codec::frame_threads::{thread_count, Bands, Stash, Task, Workers};
use crate::media::{Codec, Colour, Encoder, Frame, Packet, TrackId};
use crate::Error;

/// How large the files are, and how good.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum Profile {
    /// For cutting on a slow computer, before the real files take its place.
    Proxy,
    Light,
    #[default]
    Standard,
    High,
}

impl Profile {
    pub const ALL: [Profile; 4] = [Profile::Proxy, Profile::Light, Profile::Standard, Profile::High];

    /// The letters that QuickTime calls it.
    pub fn name(self) -> [u8; 4] {
        NAMES[self as usize]
    }

    /// The bits that a macroblock has on average. Large pictures need fewer,
    /// because there is less in each of them. These are about the sizes that the
    /// files of other encoders have.
    fn bits_per_mb(self, mbs: usize) -> u32 {
        let sizes = match mbs {
            // Up to 720x576, 1024x576 and 1600x900, and beyond.
            ..=1800 => [305, 720, 1050, 1560],
            1801..=3000 => [246, 562, 810, 1216],
            3001..=6000 => [225, 493, 713, 1072],
            _ => [200, 444, 636, 954],
        };
        sizes[self as usize]
    }

    /// How coarse each frequency is, row by row. High frequencies are seen less, but
    /// steep weights make the samples worse for the same size.
    fn matrix(self) -> Matrix {
        let quarters = [6, 4, 2, 0][self as usize];
        std::array::from_fn(|i| (4 + (i / 8 + i % 8) * quarters / 4) as u8)
    }

    /// Nothing is finer than this.
    fn least_scale(self) -> u8 {
        if self == Profile::Proxy { 4 } else { 1 }
    }
}

/// What is up to the caller.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Settings {
    pub profile: Profile,
    /// How large files are, in bits a macroblock, in place of what goes with the
    /// profile.
    pub bits_per_mb: Option<u32>,
    /// How coarse all slices are, from 1 to 224, in place of a size.
    pub quantizer: Option<u8>,
    /// That of the pictures. If they have the full range they are brought to that
    /// of video, which the file always has.
    pub colour: Colour,
    /// How many rows of macroblocks to encode at once, 0 for as many as keep all
    /// processors busy. The files do not depend on it.
    pub threads: usize,
}

/// How much of a step rounds up. Less than a half makes fewer coefficients, which
/// is worth more than what is lost.
const ROUNDING: f32 = 0.40;

/// What all rows of all pictures need.
struct Plan {
    width: usize,
    mbs_per_row: usize,
    rows: usize,
    /// The slices of a row of macroblocks.
    slices: Vec<SlicePlace>,
    header: Vec<u8>,
    is_full_range: bool,
    /// What to multiply the coefficients by, for a quantiser of 1.
    factors: [f32; 64],
    least_scale: u8,
    quantizer: Option<u8>,
    /// The bytes for all slices of a picture, with what stands in front of them.
    target: usize,
}

#[derive(Debug, Clone, Copy)]
struct SlicePlace {
    first_mb: usize,
    mbs: usize,
    /// Where its coefficients are among those of the row.
    start: usize,
}

/// Coefficients of a macroblock in all planes.
const PER_MB: usize = 64 * (BLOCKS_PER_MB[0] + BLOCKS_PER_MB[1] + BLOCKS_PER_MB[2]);

/// Encodes 8-bit 4:2:0 pictures as progressive ProRes 422.
pub struct ProResEncoder {
    track: TrackId,
    size: (u32, u32),
    profile: Profile,
    plan: Arc<Plan>,
    workers: Workers,
    rows: Arc<Stash<Row>>,
    coded: Arc<Stash<CodedRow>>,
    running: VecDeque<Running>,
}

struct Running {
    pts: Duration,
    /// The jobs for its rows.
    parts: Vec<Task<()>>,
    whole: Task<Vec<u8>>,
}

/// A row of macroblocks as coefficients.
#[derive(Debug, Default)]
struct Row {
    strip: Strip,
    /// Slice by slice, in each the three planes, as [`Forward`] makes them.
    coefficients: Vec<f32>,
    counts: Counts,
}

/// The slices of a row of macroblocks, one after the other.
#[derive(Debug, Default)]
struct CodedRow {
    data: Vec<u8>,
    sizes: Vec<usize>,
}

/// Room for a plane of a slice on its way from coefficients to bytes.
struct Scratch {
    levels: Vec<[[Signed; 8]; 8]>,
    bytes: [u8; MOST_BYTES],
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch { levels: Vec::new(), bytes: [0; MOST_BYTES] }
    }
}

impl ProResEncoder {
    pub fn new(width: u32, height: u32, settings: Settings) -> Result<Self, Error> {
        if width == 0 || height == 0 || width > 0xffff || height > 0xffff {
            return Err(Error::Encode(format!("ProRes pictures can't be {width}x{height}")));
        }
        if settings.quantizer.is_some_and(|index| scale(index).is_none()) {
            return Err(Error::Encode("a quantiser of ProRes is a number from 1 to 224".into()));
        }
        let matrix = settings.profile.matrix();
        let header = FrameHeader {
            width,
            height,
            is_444: false,
            scan: Scan::Progressive,
            colour: settings.colour,
            alpha_bits: 0,
            luma: matrix,
            chroma: matrix,
        };
        let mbs_per_row = width.div_ceil(16) as usize;
        let rows = height.div_ceil(16) as usize;
        let slices = (0..slices_per_row(mbs_per_row, MOST_IN_SLICE)).map(|i| {
            let (first_mb, log2_mbs) = slice_in_row(mbs_per_row, MOST_IN_SLICE, i);
            SlicePlace { first_mb, mbs: 1 << log2_mbs, start: first_mb * PER_MB }
        });
        let slices: Vec<SlicePlace> = slices.collect();
        if slices.len() * rows > 0xffff {
            return Err(Error::Encode(format!("{width}x{height} is too large for ProRes")));
        }
        let mbs = mbs_per_row * rows;
        let bits = settings.bits_per_mb.unwrap_or(settings.profile.bits_per_mb(mbs));
        let (leftover, places) = (leftover(), scan(true));
        let plan = Plan {
            width: width as usize,
            mbs_per_row,
            rows,
            slices,
            header: header.write(),
            is_full_range: settings.colour.full_range == Some(true),
            factors: std::array::from_fn(|i| {
                let place = usize::from(places[i]);
                leftover[i] / f32::from(matrix[place % 8 * 8 + place / 8])
            }),
            least_scale: settings.profile.least_scale(),
            quantizer: settings.quantizer,
            target: (mbs as u64 * u64::from(bits) / 8) as usize,
        };
        Ok(ProResEncoder {
            track: TrackId(0),
            size: (width, height),
            profile: settings.profile,
            plan: Arc::new(plan),
            workers: Workers::new(thread_count(settings.threads)),
            rows: Arc::default(),
            coded: Arc::default(),
            running: VecDeque::new(),
        })
    }

    /// The track that the packets are for.
    pub fn set_track(&mut self, track: TrackId) {
        self.track = track;
    }
}

/// How many coefficients of each size there are, to know how large a picture gets
/// without encoding it. Not all are looked at.
#[derive(Debug, Clone)]
struct Counts {
    /// Eight for each doubling, from a quarter of the finest step on. These are four
    /// tables that are summed up later: neighbours are often alike, and adding to
    /// a number that has just been added to makes the processor wait.
    others: [[u32; BINS]; 4],
    /// The same for the differences of the first coefficients of the blocks.
    dc: [u32; BINS],
}

const BINS: usize = 128;

/// The first bits of a quarter as an `f32`.
const FIRST_BIN: i32 = 125 << 3;

impl Default for Counts {
    fn default() -> Self {
        Counts { others: [[0; BINS]; 4], dc: [0; BINS] }
    }
}

impl Counts {
    fn add(&mut self, others: &Counts) {
        let pairs = self.others.as_flattened_mut().iter_mut().zip(others.others.as_flattened());
        pairs.for_each(|(a, b)| *a += b);
        self.dc.iter_mut().zip(&others.dc).for_each(|(a, b)| *a += b);
    }
}

#[inline(always)]
fn bin(size: f32) -> usize {
    // The exponent and the first three bits behind the point.
    ((size.abs().to_bits() >> 20) as i32 - FIRST_BIN).clamp(0, BINS as i32 - 1) as usize
}

/// Counts the coefficients of a plane of a slice.
struct Count<'a> {
    coefficients: &'a [f32],
    factors: &'a [f32; 64],
    counts: &'a mut Counts,
    /// Of so many groups of blocks one is looked at, another one at each place.
    step: usize,
    /// Which one is the first.
    first: usize,
}

impl Kernel for Count<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Count { coefficients, factors, counts, step, first } = self;
        let blocks = coefficients.len() / 64;
        let mut before = 0.0;
        for &dc in &coefficients[..blocks] {
            counts.dc[bin((dc - before) * factors[0])] += 1;
            before = dc;
        }
        for (i, (row, &factor)) in coefficients.chunks_exact(blocks).zip(factors).enumerate().skip(1) {
            let (eights, rest) = row.as_chunks::<8>();
            for eight in eights.iter().skip((first + i) % step).step_by(step) {
                let bins = eight.map(|value| bin(value * factor));
                for (j, bin) in bins.into_iter().enumerate() {
                    counts.others[j % 4][bin] += step as u32;
                }
            }
            for &value in rest {
                counts.others[0][bin(value * factor)] += 1;
            }
        }
    }
}

/// Encodes a slice with one quantiser behind what `out` has, and says how many bytes
/// it has.
struct EncodeSlice<'a> {
    planes: [&'a [f32]; 3],
    factors: &'a [f32; 64],
    index: u8,
    scratch: &'a mut Scratch,
    out: &'a mut Vec<u8>,
}

impl Kernel for EncodeSlice<'_> {
    type Output = usize;

    #[inline(always)]
    fn run(self) -> usize {
        /// Added to a small number this leaves it rounded in the lowest bits.
        const TO_BITS: f32 = 12_582_912.0;
        let EncodeSlice { planes, factors, index, scratch: Scratch { levels, bytes }, out } = self;
        let finer = 1.0 / scale(index).unwrap_or(1) as f32;
        let start = out.len();
        out.extend([6 << 3, index, 0, 0, 0, 0]);
        for (plane, coefficients) in planes.into_iter().enumerate() {
            let blocks = coefficients.len() / 64;
            let (first, others) = coefficients.split_at(blocks);
            let mut dc = [0; 32];
            for (dc, &value) in dc.iter_mut().zip(first) {
                *dc = (value * (factors[0] * finer) + TO_BITS).to_bits() as i16;
            }
            levels.resize(others.len().div_ceil(64), [[0; 8]; 8]);
            let flat = levels.as_flattened_mut();
            // Behind the end there are zeros.
            flat[others.len() / 8..].fill([0; 8]);
            let quantized = |value: f32, factor: f32| {
                let size = (value.abs() * factor - (0.5 - ROUNDING) + TO_BITS).to_bits() & 0x7fff;
                let minus = value.to_bits() >> 31;
                (size << 1 | if size == 0 { 0 } else { minus }) as Signed
            };
            if blocks >= 8 {
                let rows = others.chunks_exact(blocks).zip(flat.chunks_exact_mut(blocks / 8));
                for ((row, levels), &factor) in rows.zip(&factors[1..]) {
                    let factor = factor * finer;
                    for (eight, levels) in row.as_chunks::<8>().0.iter().zip(levels) {
                        *levels = eight.map(|value| quantized(value, factor));
                    }
                }
            } else {
                for (i, &value) in others.iter().enumerate() {
                    flat[i / 8][i % 8] = quantized(value, factors[1 + i / blocks] * finer);
                }
            }
            let length = write_coefficients(&dc[..blocks], levels, bytes);
            out.extend_from_slice(&bytes[..length]);
            if plane < 2 {
                out[start + 2 + 2 * plane..][..2].copy_from_slice(&(length as u16).to_be_bytes());
            }
        }
        out.len() - start
    }
}

impl Plan {
    /// Reads a row of the picture and transforms it.
    fn transform(&self, frame: &Frame, index: usize, row: &mut Row) {
        debug_assert_eq!(frame.width as usize, self.width);
        row.strip.fill(frame, index, self.is_full_range);
        row.coefficients.resize(self.mbs_per_row * PER_MB, 0.0);
        row.counts = Counts::default();
        let mut rest = &mut row.coefficients[..];
        // Of small pictures all are counted.
        let mbs = self.mbs_per_row * self.rows;
        let share = if mbs < 1000 { 1 } else if mbs < 5000 { 4 } else { 8 };
        for (i, &SlicePlace { first_mb, mbs, .. }) in self.slices.iter().enumerate() {
            for (plane, blocks) in BLOCKS_PER_MB.into_iter().enumerate() {
                let (out, behind) = std::mem::take(&mut rest).split_at_mut(64 * blocks * mbs);
                rest = behind;
                avx2::run(Forward { strip: &row.strip, plane, first_mb, mbs, out });
                // A slice at the end of the row may have less than one group.
                let step = if blocks * mbs < 8 { 1 } else { share.min(blocks * mbs / 4) };
                let counts = &mut row.counts;
                avx2::run(Count { coefficients: out, factors: &self.factors, counts, step, first: index + i });
            }
        }
    }

    /// Encodes one slice of a row behind what `out` has, and says how many bytes it
    /// has.
    fn encode(&self, row: &Row, slice: &SlicePlace, index: u8, scratch: &mut Scratch, out: &mut Vec<u8>) -> usize {
        let mut rest = &row.coefficients[slice.start..][..slice.mbs * PER_MB];
        let planes = BLOCKS_PER_MB.map(|blocks| {
            let (plane, behind) = rest.split_at(64 * blocks * slice.mbs);
            rest = behind;
            plane
        });
        avx2::run(EncodeSlice { planes, factors: &self.factors, index, scratch, out })
    }
}

/// A picture on its way through the threads.
struct Picture {
    plan: Arc<Plan>,
    rows: Vec<Arc<Bands<Row>>>,
    /// How coarse all slices are at first.
    index: OnceLock<u8>,
}

/// A slice of the frame as far as it is known.
struct Piece {
    size: usize,
    start: usize,
    /// Whether it is among those that were encoded once more, and not in the data of
    /// its row.
    is_new: bool,
}

impl Picture {
    fn index(&self) -> u8 {
        *self.index.get_or_init(|| {
            self.plan.quantizer.unwrap_or_else(|| {
                let mut counts = Counts::default();
                self.rows.iter().for_each(|row| counts.add(&row.wait(0).counts));
                self.plan.index(&counts)
            })
        })
    }

    fn encode_row(&self, row: usize, out: &mut CodedRow) {
        let (index, row) = (self.index(), self.rows[row].wait(0));
        let mut scratch = Scratch::default();
        out.data.clear();
        out.sizes.clear();
        for slice in &self.plan.slices {
            out.sizes.push(self.plan.encode(row, slice, index, &mut scratch, &mut out.data));
        }
    }

    /// The finished frame, once all rows are encoded.
    fn finish(&self, coded: &[Arc<Bands<CodedRow>>]) -> Vec<u8> {
        let mut pieces = Vec::new();
        for row in coded.iter().map(|row| row.wait(0)) {
            let mut start = 0;
            pieces.extend(row.sizes.iter().map(|&size| {
                start += size;
                Piece { size, start: start - size, is_new: false }
            }));
        }
        let mut new = Vec::new();
        if self.plan.quantizer.is_none() {
            self.fit(&mut pieces, &mut new);
        }

        let mut out = self.plan.header.clone();
        let start = out.len();
        out.extend([8 << 3, 0, 0, 0, 0]);
        out.extend((pieces.len() as u16).to_be_bytes());
        out.push((MOST_IN_SLICE << 4) as u8);
        // A slice has 25 KB at most.
        out.extend(pieces.iter().flat_map(|piece| (piece.size as u16).to_be_bytes()));
        for (i, &Piece { size, start, is_new }) in pieces.iter().enumerate() {
            let data = if is_new { &new } else { &coded[i / self.plan.slices.len()].wait(0).data };
            out.extend_from_slice(&data[start..start + size]);
        }
        let picture = (out.len() - start) as u32;
        out[start + 1..][..4].copy_from_slice(&picture.to_be_bytes());
        let size = out.len() as u32;
        out[..4].copy_from_slice(&size.to_be_bytes());
        out
    }

    /// Encodes slices once more until the picture has its size: the largest ones
    /// coarser, where that is seen the least, or the smallest ones finer. Nearly
    /// always that is only for some of them.
    fn fit(&self, pieces: &mut [Piece], new: &mut Vec<u8>) {
        let (plan, target) = (&self.plan, self.plan.target);
        let mut scratch = Scratch::default();
        let mut encode = |i: usize, index: u8, new: &mut Vec<u8>| {
            let (row, slice) = (i / plan.slices.len(), i % plan.slices.len());
            let start = new.len();
            let size = plan.encode(self.rows[row].wait(0), &plan.slices[slice], index, &mut scratch, new);
            Piece { size, start, is_new: true }
        };
        let mut order: Vec<usize> = (0..pieces.len()).collect();
        order.sort_unstable_by_key(|&i| (pieces[i].size, i));
        let mut total: usize = pieces.iter().map(|piece| piece.size).sum();
        // In each round all slices have this one at first.
        let mut index = self.index();
        while total > target && index < MOST_SCALE {
            index = plan.coarser(index, total);
            for &i in order.iter().rev() {
                if total <= target {
                    return;
                }
                let piece = encode(i, index, new);
                total = total + piece.size - pieces[i].size;
                pieces[i] = piece;
            }
        }
        while total < target - target / 64 && index > plan.least_scale {
            index = plan.finer(index, total);
            for &i in &order {
                let piece = encode(i, index, new);
                if total + piece.size > target + pieces[i].size {
                    return;
                }
                total = total + piece.size - pieces[i].size;
                pieces[i] = piece;
            }
        }
    }
}

/// The index of the coarsest scale.
const MOST_SCALE: u8 = 224;

/// The index of the last scale that is not above `wanted`.
fn index_below(wanted: f64) -> u8 {
    let index = if wanted < 129.0 { wanted } else { 128.0 + (wanted - 128.0) / 4.0 };
    index.clamp(1.0, f64::from(MOST_SCALE)) as u8
}

impl Plan {
    /// About how many bytes the slices of a picture have with this quantiser.
    ///
    /// Each coefficient that is not 0 takes some bits, more of them the longer the
    /// runs of zeros are and the larger it is. How many was found with real
    /// pictures; it is wrong by 2 to 3 % on average.
    fn estimate(&self, counts: &Counts, scale: f64) -> f64 {
        let lowest = |bin: usize| f64::from(1 << (bin / 8)) * (1.0 + (bin % 8) as f64 / 8.0) / 4.0;
        let threshold = scale * f64::from(1.0 - ROUNDING);
        let (mut coefficients, mut doublings, mut dc) = (0.0, 0.0, 0.0);
        for (i, &first) in counts.dc.iter().enumerate() {
            let others: u32 = counts.others.iter().map(|table| table[i]).sum();
            let (low, high) = (lowest(i), lowest(i + 1));
            let steps = (low + high) / 2.0 / scale;
            dc += f64::from(first) * (1.0 + steps).log2();
            let part = ((high - threshold) / (high - low)).clamp(0.0, 1.0) * f64::from(others);
            coefficients += part;
            doublings += part * steps.max(1.0).log2();
        }
        let blocks = (8 * self.mbs_per_row * self.rows) as f64;
        let run = (63.0 * blocks / f64::max(coefficients, 1.0)).log2();
        let bits = coefficients * (3.916 + 0.369 * run) + 1.37 * doublings + 0.769 * dc + 2.531 * blocks;
        bits / 8.0
    }

    /// The quantiser that makes a picture about as large as it is to be, or the
    /// finest one if even that makes it smaller.
    fn index(&self, counts: &Counts) -> u8 {
        let (mut low, mut high) = (f64::from(self.least_scale) / 2.0, 512.0);
        // Each step halves what is between them on a scale of ratios.
        for _ in 0..12 {
            let middle = f64::sqrt(low * high);
            if self.estimate(counts, middle) > self.target as f64 { low = middle } else { high = middle }
        }
        index_below(high + 0.5).max(self.least_scale)
    }

    /// One that is coarse enough if some slices of a picture get it, whose slices all
    /// had `index` and have too many bytes.
    fn coarser(&self, index: u8, total: usize) -> u8 {
        let ratio = total as f64 / self.target as f64;
        let step = f64::from(scale(index).unwrap_or(1));
        index_below(step * ratio.powf(1.4).max(1.1)).clamp(index, MOST_SCALE - 1) + 1
    }

    /// One that is fine enough if they have too few.
    fn finer(&self, index: u8, total: usize) -> u8 {
        let ratio = self.target as f64 / total.max(1) as f64;
        let step = f64::from(scale(index).unwrap_or(1));
        index_below(step / ratio.powf(1.4).max(1.15)).clamp(self.least_scale, index - 1)
    }
}

impl ProResEncoder {
    fn start(&mut self, frame: &Frame) -> Result<(), Error> {
        if (frame.width, frame.height) != self.size {
            return Err(Error::Encode(format!(
                "a picture of {}x{} in a track of {}x{}",
                frame.width, frame.height, self.size.0, self.size.1
            )));
        }
        let shared = Arc::new(frame.clone());
        let mut parts = Vec::new();
        let mut rows = Vec::new();
        for i in 0..self.plan.rows {
            let (row, mut writer) = Bands::new(1, Arc::clone(&self.rows), |_| Row::default());
            rows.push(row);
            let (plan, frame) = (Arc::clone(&self.plan), Arc::clone(&shared));
            parts.push(self.workers.run(move |_| {
                let mut row = writer.spare().unwrap_or_default();
                plan.transform(&frame, i, &mut row);
                writer.publish(row);
                Ok(())
            }));
        }
        let picture = Arc::new(Picture { plan: Arc::clone(&self.plan), rows, index: OnceLock::new() });
        let mut coded = Vec::new();
        for i in 0..self.plan.rows {
            let (row, mut writer) = Bands::new(1, Arc::clone(&self.coded), |_| CodedRow::default());
            coded.push(row);
            let picture = Arc::clone(&picture);
            parts.push(self.workers.run(move |_| {
                let mut row = writer.spare().unwrap_or_default();
                picture.encode_row(i, &mut row);
                writer.publish(row);
                Ok(())
            }));
        }
        let whole = self.workers.run(move |_| Ok(picture.finish(&coded)));
        self.running.push_back(Running { pts: frame.pts, parts, whole });
        Ok(())
    }

    fn take(&self, running: Running) -> Result<Packet, Error> {
        running.parts.into_iter().try_for_each(Task::wait)?;
        let data = running.whole.wait()?.into();
        Ok(Packet { track: self.track, pts: running.pts, keyframe: true, data })
    }
}

impl Encoder for ProResEncoder {
    fn codec(&self) -> Codec {
        Codec::ProRes
    }

    fn extra_data(&self) -> Vec<u8> {
        self.profile.name().to_vec()
    }

    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        self.start(frame)?;
        let mut packets = Vec::new();
        // The rows of a picture keep that many threads busy, but in its last part
        // it is one.
        let at_most = 3 + 2 * self.workers.at_once() / self.plan.rows;
        while let Some(first) = self.running.front_mut() {
            if !first.whole.is_done() && self.running.len() <= at_most {
                break;
            }
            let Some(first) = self.running.pop_front() else { break };
            packets.push(self.take(first)?);
        }
        Ok(packets)
    }

    fn encode_keyframe(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        self.encode(frame)
    }

    fn flush(&mut self) -> Result<Vec<Packet>, Error> {
        std::mem::take(&mut self.running).into_iter().map(|running| self.take(running)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(profile: Profile, (width, height): (u32, u32)) -> Arc<Plan> {
        ProResEncoder::new(width, height, Settings { profile, threads: 1, ..Settings::default() }).unwrap().plan
    }

    #[test]
    fn scales_have_their_index() {
        for index in 1..=MOST_SCALE {
            let step = f64::from(scale(index).unwrap());
            assert_eq!((index_below(step), index_below(step + 0.9)), (index, index));
        }
        assert_eq!([0.2, 131.9, 9999.0].map(index_below), [1, 128, 224]);
        // Each round goes on, up to the ends.
        for profile in Profile::ALL {
            let plan = plan(profile, (64, 64));
            for index in plan.least_scale..=MOST_SCALE {
                for total in [0, 1, plan.target / 2, plan.target - 1] {
                    assert!(index == plan.least_scale || plan.finer(index, total) < index);
                }
                for total in [plan.target + 1, 3 * plan.target, 900 * plan.target] {
                    assert!(index == MOST_SCALE || plan.coarser(index, total) > index);
                }
            }
        }
    }

    #[test]
    fn sizes_are_told_from_counts() {
        let (width, height) = (320_usize, 192);
        let mut noise = 1_u32;
        let mut plane = |width: usize, height: usize| {
            let sample = |i: usize| {
                noise = noise.wrapping_mul(1_103_515_245).wrapping_add(12345);
                let (x, y) = ((i % width) as f64, (i / width) as f64);
                let waves = 60.0 * (x / 9.0).sin() * (y / 14.0).cos() + 30.0 * (x * y / 900.0).sin();
                (128.0 + waves + f64::from(noise >> 16 & 15)) as u8
            };
            (0..width * height).map(sample).collect::<Vec<u8>>()
        };
        let frame = Frame {
            pts: Duration::ZERO,
            width: width as u32,
            height: height as u32,
            planes: [plane(width, height), plane(width / 2, height / 2), plane(width / 2, height / 2)],
            strides: [width, width / 2, width / 2],
            concealed_macroblocks: 0,
        };
        for profile in Profile::ALL {
            let plan = plan(profile, (width as u32, height as u32));
            let mut counts = Counts::default();
            let mut rows = Vec::new();
            for index in 0..plan.rows {
                let mut row = Row::default();
                plan.transform(&frame, index, &mut row);
                counts.add(&row.counts);
                rows.push(row);
            }
            let index = plan.index(&counts);
            for index in [index, 2 * index, 200] {
                let (mut out, mut scratch) = (Vec::new(), Scratch::default());
                for row in &rows {
                    plan.slices.iter().for_each(|slice| {
                        plan.encode(row, slice, index, &mut scratch, &mut out);
                    });
                }
                let told = plan.estimate(&counts, scale(index).unwrap().into());
                let ratio = told / out.len() as f64;
                assert!((0.85..1.15).contains(&ratio), "{profile:?} {index}: {told} {}", out.len());
            }
        }
    }
}
