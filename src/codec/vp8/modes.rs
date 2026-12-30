//! What the first partition says about each macroblock: its segment, whether it
//! has coefficients, and how it is predicted (RFC 6386, sections 10, 11, 16, 17).

use std::ops::{Add, Neg};

use super::bits::BoolDecoder;
use super::header::{FilterMode, FrameHeader, Probabilities};
use super::tables::{KEY_BLOCK_MODES, PART_MODES, VECTOR_MODES};

/// How a whole macroblock is predicted from the samples around it, in luma or in
/// chroma (12.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WholeMode {
    /// The mean of the samples above and to the left.
    #[default]
    Mean,
    Vertical,
    Horizontal,
    /// "True motion": the row above, moved by what the samples to the left differ
    /// from the corner.
    Gradient,
}

/// The same for a 4x4 block of luma (12.3). The numbers are those of the RFC,
/// which the tables go by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum BlockMode {
    #[default]
    Mean,
    Gradient,
    Vertical,
    Horizontal,
    LeftDown,
    RightDown,
    VerticalRight,
    VerticalLeft,
    HorizontalDown,
    HorizontalUp,
}

impl BlockMode {
    pub const ALL: [BlockMode; 10] = [
        BlockMode::Mean,
        BlockMode::Gradient,
        BlockMode::Vertical,
        BlockMode::Horizontal,
        BlockMode::LeftDown,
        BlockMode::RightDown,
        BlockMode::VerticalRight,
        BlockMode::VerticalLeft,
        BlockMode::HorizontalDown,
        BlockMode::HorizontalUp,
    ];

    /// What the blocks of a macroblock with one mode count as for the blocks
    /// around it (11.3).
    pub fn of_whole(mode: WholeMode) -> Self {
        match mode {
            WholeMode::Mean => BlockMode::Mean,
            WholeMode::Vertical => BlockMode::Vertical,
            WholeMode::Horizontal => BlockMode::Horizontal,
            WholeMode::Gradient => BlockMode::Gradient,
        }
    }
}

/// A motion vector in quarters of a luma sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Vector {
    pub x: i16,
    pub y: i16,
}

impl Vector {
    pub const ZERO: Vector = Vector { x: 0, y: 0 };
}

impl Neg for Vector {
    type Output = Vector;

    fn neg(self) -> Vector {
        Vector { x: self.x.wrapping_neg(), y: self.y.wrapping_neg() }
    }
}

impl Add for Vector {
    type Output = Vector;

    /// Damaged frames can add up to more than there is room for.
    fn add(self, other: Vector) -> Vector {
        Vector { x: self.x.wrapping_add(other.x), y: self.y.wrapping_add(other.y) }
    }
}

/// How far a vector taken from a neighbour may point: no further than to the
/// macroblock just outside the picture (16.3).
#[derive(Clone, Copy, Debug)]
struct Bounds {
    from: (i32, i32),
    to: (i32, i32),
}

impl Bounds {
    fn new((x, y): (usize, usize), (across, down): (usize, usize)) -> Self {
        let before = |at: usize| -64 * (at as i32 + 1);
        let after = |at: usize, count: usize| 64 * (count as i32 - at as i32);
        Bounds { from: (before(x), before(y)), to: (after(x, across), after(y, down)) }
    }

    fn clamp(&self, vector: Vector) -> Vector {
        // Beyond 8191 samples the bounds do not fit, and nor do the vectors.
        let within = |value: i16, from: i32, to: i32| {
            i32::from(value).clamp(from, to).clamp(i16::MIN.into(), i16::MAX.into()) as i16
        };
        Vector {
            x: within(vector.x, self.from.0, self.to.0),
            y: within(vector.y, self.from.1, self.to.1),
        }
    }
}

/// How a macroblock is divided among several vectors (16.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Split {
    Halves,
    #[default]
    Quarters,
    Sixteenths,
}

/// A macroblock as the first partition describes it. Only the fields that `kind`
/// calls for mean anything.
#[derive(Clone, Debug)]
pub struct Macroblock {
    pub kind: FilterMode,
    /// 0 for intra, 1 to 3 for the last frame, golden and altref.
    pub reference: u8,
    pub segment: u8,
    /// It has no coefficients, and none of the partitions says anything about it.
    pub skipped: bool,
    pub luma: WholeMode,
    pub chroma: WholeMode,
    pub blocks: [BlockMode; 16],
    pub vector: Vector,
    pub split: Split,
    pub vectors: [Vector; 16],
}

impl Default for Macroblock {
    fn default() -> Self {
        Macroblock {
            kind: FilterMode::Whole,
            reference: 0,
            segment: 0,
            skipped: false,
            luma: WholeMode::default(),
            chroma: WholeMode::default(),
            blocks: [BlockMode::default(); 16],
            vector: Vector::ZERO,
            split: Split::default(),
            vectors: [Vector::ZERO; 16],
        }
    }
}

impl Macroblock {
    /// Whether the mean of its luma blocks comes in a block of its own, "Y2".
    #[inline(always)]
    pub fn has_y2(&self) -> bool {
        !matches!(self.kind, FilterMode::Blocks | FilterMode::Split)
    }
}

/// What the macroblocks after this one need to know of it. The default stands for
/// one outside the picture.
#[derive(Clone, Copy, Debug, Default)]
struct Neighbour {
    /// That of its last block if it has several.
    vector: Vector,
    reference: u8,
    is_split: bool,
}

/// Reads macroblock after macroblock and remembers what the next ones need.
#[derive(Default)]
pub struct ModeReader {
    /// The macroblocks above, at 1 the one in column 0. At 0 is the one outside.
    above: Vec<Neighbour>,
    left: Neighbour,
    above_left: Neighbour,
    /// The vectors of the bottom row of blocks of those above, and of the right
    /// column of the one to the left.
    vectors_above: Vec<[Vector; 4]>,
    vectors_left: [Vector; 4],
    /// The same for the modes. Only key frames need them.
    modes_above: Vec<[BlockMode; 4]>,
    modes_left: [BlockMode; 4],
    size: (usize, usize),
}

impl ModeReader {
    /// Starts a picture of `size` macroblocks.
    pub fn begin_picture(&mut self, size: (usize, usize)) {
        self.size = size;
        self.above.clear();
        self.above.resize(size.0 + 1, Neighbour::default());
        self.vectors_above.clear();
        self.vectors_above.resize(size.0, [Vector::ZERO; 4]);
        self.modes_above.clear();
        self.modes_above.resize(size.0, [BlockMode::default(); 4]);
    }

    pub fn begin_row(&mut self) {
        self.left = Neighbour::default();
        self.above_left = Neighbour::default();
        self.vectors_left = [Vector::ZERO; 4];
        self.modes_left = [BlockMode::default(); 4];
    }

    /// Reads the macroblock at `at`. Its segment is `mb.segment` unless the frame
    /// has a new map.
    #[inline]
    pub fn read(&mut self, bits: &mut BoolDecoder, header: &FrameHeader, at: (usize, usize), mb: &mut Macroblock) {
        if header.segmentation.updates_map {
            let tree = &header.segmentation.tree;
            mb.segment = if bits.read(tree[0]) {
                2 + u8::from(bits.read(tree[2]))
            } else {
                u8::from(bits.read(tree[1]))
            };
        }
        mb.skipped = header.not_skipped.is_some_and(|probability| bits.read(probability));
        if header.is_key {
            self.read_key_modes(bits, at.0, mb);
            return;
        }
        if bits.read(header.intra) {
            self.read_vectors(bits, header, at, mb);
        } else {
            read_intra_modes(bits, &header.probabilities, mb);
            mb.vector = Vector::ZERO;
        }
        if mb.kind == FilterMode::Split {
            self.vectors_above[at.0].copy_from_slice(&mb.vectors[12..]);
            self.vectors_left = [3, 7, 11, 15].map(|block| mb.vectors[block]);
        } else {
            self.vectors_above[at.0] = [mb.vector; 4];
            self.vectors_left = [mb.vector; 4];
        }
        self.left = Neighbour {
            vector: mb.vector,
            reference: mb.reference,
            is_split: mb.kind == FilterMode::Split,
        };
        self.above_left = std::mem::replace(&mut self.above[at.0 + 1], self.left);
    }

    /// The modes in a key frame, whose probabilities are fixed (11.2 to 11.4).
    fn read_key_modes(&mut self, bits: &mut BoolDecoder, column: usize, mb: &mut Macroblock) {
        mb.reference = 0;
        let above = &mut self.modes_above[column];
        let left = &mut self.modes_left;
        if bits.read(145) {
            mb.kind = FilterMode::Whole;
            mb.luma = if !bits.read(156) {
                if bits.read(163) { WholeMode::Vertical } else { WholeMode::Mean }
            } else {
                if bits.read(128) { WholeMode::Gradient } else { WholeMode::Horizontal }
            };
            *above = [BlockMode::of_whole(mb.luma); 4];
            *left = *above;
        } else {
            mb.kind = FilterMode::Blocks;
            for (row, left) in mb.blocks.as_chunks_mut::<4>().0.iter_mut().zip(left) {
                for (mode, above) in row.iter_mut().zip(&mut *above) {
                    *mode = read_block_mode(bits, &KEY_BLOCK_MODES[*above as usize][*left as usize]);
                    *above = *mode;
                    *left = *mode;
                }
            }
        }
        mb.chroma = read_chroma_mode(bits, &[142, 114, 183]);
    }

    /// An inter macroblock from its reference on (16.2 to 16.4).
    fn read_vectors(&mut self, bits: &mut BoolDecoder, header: &FrameHeader, at: (usize, usize), mb: &mut Macroblock) {
        mb.reference = match bits.read(header.last) {
            false => 1,
            true => 2 + u8::from(bits.read(header.golden_not_altref)),
        };
        let around = [self.above[at.0 + 1], self.left, self.above_left];
        let near = Near::find(&around, &header.sign_bias, mb.reference);
        let probability = |which: usize| VECTOR_MODES[usize::from(near.weights[which])][which];
        if !bits.read(probability(0)) {
            mb.kind = FilterMode::Zero;
            mb.vector = Vector::ZERO;
            return;
        }
        let bounds = Bounds::new(at, self.size);
        mb.kind = FilterMode::Vector;
        if !bits.read(probability(1)) {
            mb.vector = bounds.clamp(near.nearest);
        } else if !bits.read(probability(2)) {
            mb.vector = bounds.clamp(near.near);
        } else {
            let best = bounds.clamp(near.best);
            if bits.read(probability(3)) {
                mb.kind = FilterMode::Split;
                self.read_split(bits, &header.probabilities.vectors, best, at.0, mb);
            } else {
                mb.vector = best + read_vector(bits, &header.probabilities.vectors);
            }
        }
    }

    /// The vectors of a macroblock with several (16.4). `best` is what new ones
    /// are the difference from.
    fn read_split(
        &self,
        bits: &mut BoolDecoder,
        probabilities: &[[u8; 19]; 2],
        best: Vector,
        column: usize,
        mb: &mut Macroblock,
    ) {
        // The size of a part in blocks, and the first block of each.
        let (split, (wide, high), first): (_, _, &[usize]) = if !bits.read(110) {
            (Split::Sixteenths, (1, 1), &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
        } else if !bits.read(111) {
            (Split::Quarters, (2, 2), &[0, 2, 8, 10])
        } else if !bits.read(150) {
            (Split::Halves, (4, 2), &[0, 8])
        } else {
            (Split::Halves, (2, 4), &[0, 2])
        };
        mb.split = split;
        let above = &self.vectors_above[column];
        for &block in first {
            let left = if block % 4 == 0 { self.vectors_left[block / 4] } else { mb.vectors[block - 1] };
            let above = if block < 4 { above[block] } else { mb.vectors[block - 4] };
            let context = match (left == above, left == Vector::ZERO, above == Vector::ZERO) {
                (true, true, _) => 4,
                (true, false, _) => 3,
                (false, _, true) => 2,
                (false, true, false) => 1,
                (false, false, false) => 0,
            };
            let probability = &PART_MODES[context];
            let vector = if !bits.read(probability[0]) {
                left
            } else if !bits.read(probability[1]) {
                above
            } else if !bits.read(probability[2]) {
                Vector::ZERO
            } else {
                best + read_vector(bits, probabilities)
            };
            for row in 0..high {
                mb.vectors[block + 4 * row..][..wide].fill(vector);
            }
        }
        mb.vector = mb.vectors[15];
    }
}

/// What the macroblocks around one suggest for its vector (16.3).
struct Near {
    nearest: Vector,
    near: Vector,
    /// What new vectors are the difference from.
    best: Vector,
    /// How much speaks for the zero vector, `nearest`, `near` and several
    /// vectors.
    weights: [u8; 4],
}

impl Near {
    /// `around` are the macroblocks above, to the left, and above that one.
    fn find(around: &[Neighbour; 3], sign_bias: &[bool; 3], reference: u8) -> Near {
        let bias = |reference: u8| sign_bias[usize::from(reference) - 1];
        // At 0 the zero vector, then the others in the order they are found.
        let mut vectors = [Vector::ZERO; 4];
        let mut weights = [0; 4];
        let mut found = 0;
        for (neighbour, weight) in around.iter().zip([2, 2, 1]) {
            if neighbour.reference == 0 {
                continue;
            }
            if neighbour.vector == Vector::ZERO {
                weights[0] += weight;
                continue;
            }
            let turned = bias(neighbour.reference) != bias(reference);
            let vector = if turned { -neighbour.vector } else { neighbour.vector };
            // Only the one found last counts as the same.
            if vector != vectors[found] {
                found += 1;
                vectors[found] = vector;
            }
            weights[found] += weight;
        }
        if weights[3] > 0 && vectors[3] == vectors[1] {
            weights[1] += 1;
        }
        weights[3] = around.iter().zip([2, 2, 1]).map(|(n, weight)| if n.is_split { weight } else { 0 }).sum();
        if weights[2] > weights[1] {
            weights.swap(1, 2);
            vectors.swap(1, 2);
        }
        let best = if weights[1] >= weights[0] { vectors[1] } else { Vector::ZERO };
        Near { nearest: vectors[1], near: vectors[2], best, weights }
    }
}

/// The modes of an intra macroblock in an inter frame (16.1).
fn read_intra_modes(bits: &mut BoolDecoder, probabilities: &Probabilities, mb: &mut Macroblock) {
    const BLOCK_MODES: [u8; 9] = [120, 90, 79, 133, 87, 85, 80, 111, 151];
    mb.reference = 0;
    mb.kind = FilterMode::Whole;
    let luma = &probabilities.luma_modes;
    mb.luma = if !bits.read(luma[0]) {
        WholeMode::Mean
    } else if !bits.read(luma[1]) {
        if bits.read(luma[2]) { WholeMode::Horizontal } else { WholeMode::Vertical }
    } else if !bits.read(luma[3]) {
        WholeMode::Gradient
    } else {
        mb.kind = FilterMode::Blocks;
        mb.blocks.fill_with(|| read_block_mode(bits, &BLOCK_MODES));
        WholeMode::default()
    };
    mb.chroma = read_chroma_mode(bits, &probabilities.chroma_modes);
}

fn read_chroma_mode(bits: &mut BoolDecoder, probabilities: &[u8; 3]) -> WholeMode {
    if !bits.read(probabilities[0]) {
        WholeMode::Mean
    } else if !bits.read(probabilities[1]) {
        WholeMode::Vertical
    } else if !bits.read(probabilities[2]) {
        WholeMode::Horizontal
    } else {
        WholeMode::Gradient
    }
}

fn read_block_mode(bits: &mut BoolDecoder, probabilities: &[u8; 9]) -> BlockMode {
    // Down the tree of section 11.2, from the most common mode on.
    if !bits.read(probabilities[0]) {
        return BlockMode::Mean;
    }
    if !bits.read(probabilities[1]) {
        return BlockMode::Gradient;
    }
    if !bits.read(probabilities[2]) {
        return BlockMode::Vertical;
    }
    if !bits.read(probabilities[3]) {
        if !bits.read(probabilities[4]) {
            return BlockMode::Horizontal;
        }
        return if bits.read(probabilities[5]) { BlockMode::VerticalRight } else { BlockMode::RightDown };
    }
    if !bits.read(probabilities[6]) {
        return BlockMode::LeftDown;
    }
    if !bits.read(probabilities[7]) {
        return BlockMode::VerticalLeft;
    }
    if bits.read(probabilities[8]) { BlockMode::HorizontalUp } else { BlockMode::HorizontalDown }
}

/// A coded vector, or rather the difference from the best guess (17.1).
fn read_vector(bits: &mut BoolDecoder, probabilities: &[[u8; 19]; 2]) -> Vector {
    let y = read_vector_part(bits, &probabilities[0]);
    let x = read_vector_part(bits, &probabilities[1]);
    Vector { x, y }
}

fn read_vector_part(bits: &mut BoolDecoder, probabilities: &[u8; 19]) -> i16 {
    let [is_long, sign, tree @ .., _, _, _, _, _, _, _, _, _, _] = probabilities;
    let bit_probabilities = &probabilities[9..];
    let mut size = 0;
    if bits.read(*is_long) {
        for bit in [0, 1, 2, 9, 8, 7, 6, 5, 4] {
            size += i16::from(bits.read(bit_probabilities[bit])) << bit;
        }
        // Without a higher bit this one has to be set, or the short form would
        // have been enough.
        if size <= 15 || bits.read(bit_probabilities[3]) {
            size += 8;
        }
    } else {
        // Three bits, each with a probability that depends on those before.
        let mut node = 0;
        for bit in [2, 1, 0] {
            let set = bits.read(tree[node]);
            size += i16::from(set) << bit;
            // The nodes stand in the order of a walk through the tree.
            node += match (set, bit) {
                (false, _) => 1,
                (true, 2) => 4,
                (true, _) => 2,
            };
        }
    }
    if size != 0 && bits.read(*sign) { -size } else { size }
}

#[cfg(test)]
mod tests {
    use super::super::bits::encode;
    use super::super::tables::VECTORS;
    use super::*;

    fn neighbour(x: i16, y: i16, reference: u8) -> Neighbour {
        Neighbour { vector: Vector { x, y }, reference, is_split: false }
    }

    const NONE: Neighbour = Neighbour { vector: Vector::ZERO, reference: 0, is_split: false };

    fn found(near: &Near) -> [(i16, i16); 3] {
        [near.nearest, near.near, near.best].map(|vector| (vector.x, vector.y))
    }

    /// Each case follows section 16.3 by hand.
    #[test]
    fn neighbours_suggest_vectors() {
        let find = |around| Near::find(&around, &[false, false, true], 1);
        // Nobody says anything.
        let near = find([NONE; 3]);
        assert_eq!((found(&near), near.weights), ([(0, 0); 3], [0; 4]));
        // Above and left agree, the corner does not move.
        let near = find([neighbour(4, -8, 1), neighbour(4, -8, 2), neighbour(0, 0, 1)]);
        assert_eq!((found(&near), near.weights), ([(4, -8), (0, 0), (4, -8)], [1, 4, 0, 0]));
        // A vector into altref counts the other way round.
        let near = find([neighbour(4, -8, 1), neighbour(-4, 8, 3), NONE]);
        assert_eq!((found(&near), near.weights), ([(4, -8), (0, 0), (4, -8)], [0, 4, 0, 0]));
        // An intra macroblock above, so the corner cannot beat the left one.
        let near = find([NONE, neighbour(1, 1, 1), neighbour(2, 2, 1)]);
        assert_eq!((found(&near), near.weights), ([(1, 1), (2, 2), (1, 1)], [0, 2, 1, 0]));
        // The second found has more weight and becomes the nearest.
        let near = Near::find(&[neighbour(1, 1, 1), neighbour(2, 2, 1), neighbour(2, 2, 1)], &[false; 3], 1);
        assert_eq!((found(&near), near.weights), ([(2, 2), (1, 1), (2, 2)], [0, 3, 2, 0]));
        // All different, the third the same as the first: one more for that.
        let near = find([neighbour(1, 1, 1), neighbour(2, 2, 1), neighbour(1, 1, 1)]);
        assert_eq!((found(&near), near.weights), ([(1, 1), (2, 2), (1, 1)], [0, 3, 2, 0]));
        // Two that stand still outweigh the corner: new vectors start from 0.
        let near = find([neighbour(0, 0, 1), neighbour(0, 0, 1), neighbour(6, 0, 1)]);
        assert_eq!((found(&near), near.weights), ([(6, 0), (0, 0), (0, 0)], [4, 1, 0, 0]));
        // The last weight is about how many have several vectors.
        let split = Neighbour { is_split: true, ..neighbour(1, 1, 1) };
        assert_eq!(find([split, NONE, split]).weights, [0, 3, 0, 3]);
    }

    #[test]
    fn suggested_vectors_stay_near_the_picture() {
        let bounds = Bounds::new((0, 2), (3, 4));
        let far = Vector { x: 1000, y: 1000 };
        // One macroblock beyond the edges, in quarters of a sample.
        assert_eq!(bounds.clamp(far), Vector { x: 3 * 64, y: 2 * 64 });
        assert_eq!(bounds.clamp(-far), Vector { x: -64, y: -3 * 64 });
        let inside = Vector { x: -63, y: 127 };
        assert_eq!(bounds.clamp(inside), inside);
    }

    /// Codes a part of a vector as section 17.2 says.
    fn vector_part(value: i16, p: &[u8; 19]) -> Vec<(bool, u8)> {
        let size = value.unsigned_abs();
        let bit = |at: usize| size >> at & 1 == 1;
        let mut bools = vec![(size > 7, p[0])];
        if size > 7 {
            bools.extend([0, 1, 2, 9, 8, 7, 6, 5, 4].map(|at| (bit(at), p[9 + at])));
            if size > 15 {
                bools.push((bit(3), p[9 + 3]));
            }
        } else {
            // The nodes of the tree for the short form in the RFC's order.
            let second = if bit(2) { 4 } else { 1 };
            let third = second + if bit(1) { 2 } else { 1 };
            bools.extend([(bit(2), p[2]), (bit(1), p[2 + second]), (bit(0), p[2 + third])]);
        }
        if size > 0 {
            bools.push((value < 0, p[1]));
        }
        bools
    }

    #[test]
    fn every_vector_can_be_read() {
        let values = || (-1023..1024).step_by(7).chain(-20..20);
        let bools: Vec<_> = values().flat_map(|value| vector_part(value, &VECTORS[0])).collect();
        let data = encode(&bools);
        let mut bits = BoolDecoder::new(&data);
        for value in values() {
            assert_eq!(read_vector_part(&mut bits, &VECTORS[0]), value);
        }
    }
}
