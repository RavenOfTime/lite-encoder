//! What is written around the macroblocks: the frame header (RFC 6386, 9.2 to
//! 9.11 and 19.2) and the parts of a frame (9.1, 9.5).

use super::bits::BoolWriter;
use super::places::{Table, FILLED, SEGMENTS};
use super::tokens::Probabilities;
use crate::codec::vp8::header::Refresh;

/// What the macroblocks of each segment have on top of the frame's quantizer and
/// of the level of its loop filter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extras {
    pub quantizers: [i8; 4],
    pub levels: [i8; 4],
}

/// What is added to the level of the loop filter by what a macroblock is predicted
/// from (its own frame, the last one, golden, altref), and by how: in blocks,
/// without motion, with a vector, with several.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Deltas {
    pub references: [i8; 4],
    pub modes: [i8; 4],
}

/// All that is decided about a frame before its macroblocks are written.
#[derive(Clone, Debug)]
pub struct Header {
    /// The size, in a key frame.
    pub key: Option<(u16, u16)>,
    pub is_shown: bool,
    /// Whether there are segments, and whether the macroblocks say theirs. If not,
    /// they have those of the last frame that did.
    pub extras: Option<Extras>,
    pub has_map: bool,
    pub level: u8,
    pub sharpness: u8,
    pub deltas: Deltas,
    /// How many parts the coefficients are in, as a power of two.
    pub partitions: u8,
    pub quantizer: u8,
    /// What becomes of golden and altref, and whether the frame is the last one for
    /// the next.
    pub golden: Refresh,
    pub altref: Refresh,
    pub is_last: bool,
    /// Whether golden and altref are shown later than this frame, so that vectors
    /// into them point the other way.
    pub turned: [bool; 2],
    /// Whether the next frame starts from the probabilities of this one.
    pub is_kept: bool,
}

/// What a decoder has kept of the frames before.
#[derive(Clone, Default)]
pub struct State {
    pub extras: Extras,
    deltas: Deltas,
    pub tokens: Probabilities,
    pub table: Table,
}

impl State {
    /// What it is after a frame with this header and these probabilities.
    pub fn after(&self, header: &Header, tokens: &Probabilities, table: &Table) -> State {
        let mut next = if header.key.is_some() { State::default() } else { self.clone() };
        next.extras = header.extras.unwrap_or(next.extras);
        next.deltas = header.deltas;
        if header.is_kept {
            (next.tokens, next.table) = (tokens.clone(), table.clone());
        }
        next
    }
}

fn copied(refresh: Refresh) -> u32 {
    match refresh {
        Refresh::Last => 1,
        Refresh::Other => 2,
        Refresh::Keep | Refresh::This => 0,
    }
}

impl Header {
    /// The start of the first part, up to the first macroblock. `state` is what the
    /// decoder has, which for a key frame is what it starts with.
    pub fn write(&self, state: &State, tokens: &Probabilities, table: &Table) -> BoolWriter {
        let mut bits = BoolWriter::new();
        let is_key = self.key.is_some();
        if is_key {
            // The colour space, and that samples have to be clamped.
            bits.literal(0, 2);
        }
        bits.flag(self.extras.is_some());
        if let Some(extras) = self.extras {
            bits.flag(self.has_map);
            let is_new = is_key || extras != state.extras;
            bits.flag(is_new);
            if is_new {
                // The values are to be added.
                bits.flag(false);
                extras.quantizers.iter().for_each(|&value| bits.optional_signed(value.into(), 7));
                extras.levels.iter().for_each(|&value| bits.optional_signed(value.into(), 6));
            }
            if self.has_map {
                for number in SEGMENTS..SEGMENTS + 3 {
                    let probability = table.of(number);
                    bits.flag(probability != 255);
                    if probability != 255 {
                        bits.literal(probability.into(), 8);
                    }
                }
            }
        }
        // The normal loop filter.
        bits.flag(false);
        bits.literal(self.level.into(), 6);
        bits.literal(self.sharpness.into(), 3);
        let has_deltas = self.deltas != Deltas::default();
        bits.flag(has_deltas);
        if has_deltas {
            let is_new = self.deltas != state.deltas;
            bits.flag(is_new);
            if is_new {
                let all = |deltas: &Deltas| [deltas.references, deltas.modes].concat();
                for (new, old) in all(&self.deltas).into_iter().zip(all(&state.deltas)) {
                    bits.flag(new != old);
                    if new != old {
                        bits.literal(new.unsigned_abs().into(), 6);
                        bits.flag(new < 0);
                    }
                }
            }
        }
        bits.literal(self.partitions.into(), 2);
        // The quantizer, the same for all kinds of coefficients.
        bits.literal(self.quantizer.into(), 7);
        bits.literal(0, 5);
        if !is_key {
            let kinds = [self.golden, self.altref];
            kinds.iter().for_each(|&kind| bits.flag(kind == Refresh::This));
            kinds.iter().filter(|&&kind| kind != Refresh::This).for_each(|&kind| bits.literal(copied(kind), 2));
            self.turned.iter().for_each(|&turned| bits.flag(turned));
        }
        bits.flag(self.is_kept);
        if !is_key {
            bits.flag(self.is_last);
        }
        tokens.write(&state.tokens, &mut bits);
        // Every macroblock says whether it has coefficients.
        bits.flag(true);
        bits.literal(table.of(FILLED).into(), 8);
        if !is_key {
            table.write(&state.table, &mut bits);
        }
        bits
    }

    /// Puts the parts of a frame together.
    pub fn frame(&self, first: &[u8], partitions: &[Vec<u8>]) -> Vec<u8> {
        let size = partitions.iter().map(|part| part.len() + 3).sum::<usize>();
        let mut frame = Vec::with_capacity(10 + first.len() + size);
        // The version is 0.
        let tag = u32::from(self.key.is_none()) | u32::from(self.is_shown) << 4 | (first.len() as u32) << 5;
        frame.extend_from_slice(&tag.to_le_bytes()[..3]);
        if let Some((width, height)) = self.key {
            frame.extend_from_slice(&[0x9d, 0x01, 0x2a]);
            frame.extend_from_slice(&width.to_le_bytes());
            frame.extend_from_slice(&height.to_le_bytes());
        }
        frame.extend_from_slice(first);
        for part in &partitions[..partitions.len() - 1] {
            frame.extend_from_slice(&(part.len() as u32).to_le_bytes()[..3]);
        }
        partitions.iter().for_each(|part| frame.extend_from_slice(part));
        frame
    }
}
