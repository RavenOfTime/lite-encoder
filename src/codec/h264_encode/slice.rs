//! Slice data: the macroblocks of a picture one after the other, spec 7.3.4,
//! with either entropy coder.
//!
//! This happens in two steps, so that several rows of macroblocks can be
//! chosen at the same time while the stream has only one place to write to. A
//! [`Tape`] takes down the decisions of one row. The [`SliceWriter`] then
//! plays the tapes in order, and only it knows what the arithmetic coder and
//! the quantizer of the macroblock before are really like.

use super::arith::{ArithmeticWriter, Bins, Contexts};
use super::bits::{BitWriter, Sink};
use super::cabac::{self, Hints};
use super::macroblock::{write_residual, Counts, Header, Manner, PictureType, MOST_BITS, PCM_TYPE};
use super::plan::Samples;
use super::residual::{ChromaCoded, LumaCoded};
use crate::codec::h264::mb::next_qp;

/// What surrounds a macroblock, as far as its bits depend on it.
#[derive(Clone, Copy)]
pub(super) struct Surroundings<'a> {
    pub(super) hints: &'a Hints,
    pub(super) counts: &'a Counts,
}

/// The decisions of a row of macroblocks, one after the other.
///
/// With CABAC most entries are a decision and twice its context. The others,
/// all of them with CAVLC, start at [`OTHER`].
#[derive(Default)]
pub(super) struct Tape {
    entries: Vec<u16>,
    /// Raw macroblocks, in order.
    raw: Vec<Samples>,
    /// What the contexts are likely to be here. They start out as a guess and
    /// learn from this row. `None` with CAVLC.
    pub(super) contexts: Option<Box<Contexts>>,
}

/// Contexts are below 1024, so everything from here on is something else.
const OTHER: u16 = 1 << 11;
/// The last decision of a macroblock type, spec 9.3.4.5, with its value in
/// the lowest bit.
const FINAL: u16 = OTHER;
/// The macroblock is over.
const OVER: u16 = OTHER + 2;
/// The bits that spec A.3.1 limits start here.
const LAYER: u16 = OTHER + 3;
/// With CAVLC in P and B slices: a skipped macroblock, and one that is not.
const SKIPPED: u16 = OTHER + 4;
const CODED: u16 = OTHER + 5;
/// Raw samples.
const RAW: u16 = OTHER + 6;
/// The macroblock has this quantizer, in the low six bits. How it is written
/// depends on the one before, which may be in a row that is not done yet.
const QUANTIZER: u16 = OTHER + 64;
/// Bits as they are: how many, from bit 10 on, and which.
const BITS: u16 = 1 << 15;
/// How many of them fit one entry.
const MOST: u32 = 10;

/// Adds [`BITS`] entries.
#[inline]
fn push_bits(entries: &mut Vec<u16>, value: u32, mut count: u32) {
    while count > 0 {
        let now = count.min(MOST);
        count -= now;
        let part = (value >> count) as u16 & ((1 << MOST) - 1) & ((1 << now) - 1);
        entries.push(BITS | (now as u16) << MOST | part);
    }
}

/// Takes down decisions, and lets the contexts learn from them.
struct Recorder<'a> {
    entries: &'a mut Vec<u16>,
    contexts: &'a mut Contexts,
    qp: u8,
}

impl Bins for Recorder<'_> {
    #[inline(always)]
    fn bin(&mut self, context: usize, value: u32) {
        self.contexts.learn(context, value);
        self.entries.push((context as u16) << 1 | value as u16);
    }

    #[inline]
    fn even(&mut self, value: u32, count: u32) {
        push_bits(self.entries, value, count);
    }

    fn end(&mut self, value: u32) {
        self.entries.push(FINAL | value as u16);
    }

    fn quantizer(&mut self, increment: usize, delta: i32) {
        cabac::for_quantizer(increment, delta, |context, value| self.contexts.learn(context, value));
        self.entries.push(QUANTIZER | u16::from(self.qp));
    }
}

/// The same for CAVLC, which has no contexts.
struct BitRecorder<'a> {
    entries: &'a mut Vec<u16>,
    qp: u8,
}

impl Sink for BitRecorder<'_> {
    #[inline]
    fn put(&mut self, value: u32, length: u32) {
        push_bits(self.entries, value, length);
    }

    fn quantizer(&mut self, _delta: i32) {
        self.entries.push(QUANTIZER | u16::from(self.qp));
    }
}

impl Tape {
    /// Makes it ready for another row.
    pub(super) fn clear(&mut self, contexts: Option<Box<Contexts>>) {
        self.entries.clear();
        self.raw.clear();
        self.contexts = contexts;
    }

    pub(super) fn skip(&mut self, picture: PictureType, hints: &Hints) {
        match &mut self.contexts {
            None => self.entries.push(SKIPPED),
            Some(contexts) => {
                let mut bins = Recorder { entries: &mut self.entries, contexts, qp: 0 };
                cabac::write_skip(&mut bins, picture, hints, true);
            }
        }
        self.entries.push(OVER);
    }

    /// Takes down a macroblock that is neither skipped nor raw. `qp` is its
    /// quantizer, which the header has only as a difference to a guess.
    pub(super) fn coded(
        &mut self,
        manner: &Manner,
        Surroundings { hints, counts }: Surroundings<'_>,
        (header, qp): (&Header, u8),
        (luma, chroma): (&LumaCoded, &ChromaCoded),
    ) {
        let pattern = luma.pattern | chroma.pattern << 4;
        let inter = manner.picture.is_inter();
        let entries = &mut self.entries;
        match &mut self.contexts {
            None => {
                if inter {
                    entries.push(CODED);
                }
                entries.push(LAYER);
                let mut sink = BitRecorder { entries, qp };
                header.write(&mut sink, manner, pattern);
                write_residual(&mut sink, counts, luma, chroma);
            }
            Some(contexts) => {
                let mut bins = Recorder { entries, contexts, qp };
                if inter {
                    cabac::write_skip(&mut bins, manner.picture, hints, false);
                }
                bins.entries.push(LAYER);
                cabac::write_header(&mut bins, hints, header, manner, pattern);
                cabac::write_residual(&mut bins, counts, luma, chroma, header.kind.is_intra());
            }
        }
        self.entries.push(OVER);
    }

    pub(super) fn raw(&mut self, picture: PictureType, hints: &Hints, samples: &Samples) {
        let inter = picture.is_inter();
        let entries = &mut self.entries;
        match &mut self.contexts {
            None => {
                if inter {
                    entries.push(CODED);
                }
                let mb_type = PCM_TYPE + picture.inter_types();
                BitRecorder { entries, qp: 0 }.ue(mb_type);
            }
            Some(contexts) => {
                let mut bins = Recorder { entries, contexts, qp: 0 };
                if inter {
                    cabac::write_skip(&mut bins, picture, hints, false);
                }
                cabac::write_raw_type(&mut bins, hints, picture);
            }
        }
        self.raw.push(samples.clone());
        self.entries.extend([RAW, OVER]);
    }
}

/// Writes the macroblocks of the only slice of a picture, from its header on.
pub(super) struct SliceWriter {
    coder: Coder,
    /// The quantizer of the macroblock before.
    qp: u8,
    /// Whether it changed the quantizer.
    changed: bool,
    /// Whether all macroblocks so far kept to the limit of spec A.3.1.
    pub(super) legal: bool,
}

enum Coder {
    /// With the number of macroblocks skipped since the last coded one.
    Cavlc(BitWriter, u32),
    Cabac(Box<ArithmeticWriter>),
}

/// `mb_qp_delta` from one quantizer to another. It goes from -26 to 25 and
/// wraps around, spec 7.4.5.
pub(super) fn qp_delta(from: u8, to: u8) -> i32 {
    let delta = (i32::from(to) - i32::from(from) + 26).rem_euclid(52) - 26;
    debug_assert_eq!(next_qp(from, delta), to);
    delta
}

/// Whether a macroblock that takes these bits is too long.
fn too_long(start: Option<usize>, now: usize) -> bool {
    start.is_some_and(|start| now - start > MOST_BITS as usize)
}

impl SliceWriter {
    /// `contexts` makes it a CABAC slice. `qp` is the quantizer in the slice
    /// header.
    pub(super) fn new(header: BitWriter, contexts: Option<Contexts>, qp: u8) -> Self {
        let coder = match contexts {
            Some(contexts) => Coder::Cabac(Box::new(ArithmeticWriter::new(header, contexts))),
            None => Coder::Cavlc(header, 0),
        };
        SliceWriter { coder, qp, changed: false, legal: true }
    }

    /// Writes the next row of macroblocks. `last` says whether the picture
    /// ends with it.
    pub(super) fn play(&mut self, tape: &Tape, last: bool) {
        match &mut self.coder {
            Coder::Cavlc(..) => self.play_cavlc(tape, last),
            Coder::Cabac(_) => self.play_cabac(tape, last),
        }
    }

    fn play_cabac(&mut self, tape: &Tape, last: bool) {
        let Coder::Cabac(w) = &mut self.coder else { return };
        let mut raw = tape.raw.iter();
        let (mut start, mut changes) = (None, false);
        for (i, &entry) in tape.entries.iter().enumerate() {
            if entry < OTHER {
                w.bin(usize::from(entry >> 1), u32::from(entry & 1));
            } else if entry & BITS != 0 {
                w.even(u32::from(entry) & ((1 << MOST) - 1), u32::from(entry & !BITS) >> MOST);
            } else if entry >= QUANTIZER {
                let qp = (entry - QUANTIZER) as u8;
                let delta = qp_delta(self.qp, qp);
                w.quantizer(self.changed.into(), delta);
                (self.qp, changes) = (qp, delta != 0);
            } else if entry == LAYER {
                start = Some(w.length());
            } else if entry == OVER {
                self.legal &= !too_long(start.take(), w.length());
                self.changed = std::mem::take(&mut changes);
                w.end(u32::from(last && i + 1 == tape.entries.len()));
            } else if entry == RAW {
                if let Some(samples) = raw.next() {
                    w.raw(&samples.luma);
                    w.raw(samples.chroma.as_flattened());
                }
            } else {
                w.end(u32::from(entry - FINAL));
            }
        }
    }

    fn play_cavlc(&mut self, tape: &Tape, last: bool) {
        let Coder::Cavlc(w, skipped) = &mut self.coder else { return };
        let mut raw = tape.raw.iter();
        let mut start = None;
        for &entry in &tape.entries {
            if entry & BITS != 0 {
                w.put(u32::from(entry) & ((1 << MOST) - 1), u32::from(entry & !BITS) >> MOST);
            } else if entry >= QUANTIZER {
                let qp = (entry - QUANTIZER) as u8;
                w.se(qp_delta(self.qp, qp));
                self.qp = qp;
            } else {
                match entry {
                    SKIPPED => *skipped += 1,
                    CODED => w.ue(std::mem::take(skipped)),
                    LAYER => start = Some(w.length()),
                    OVER => self.legal &= !too_long(start.take(), w.length()),
                    RAW => {
                        if let Some(samples) = raw.next() {
                            w.align();
                            w.raw(&samples.luma);
                            w.raw(samples.chroma.as_flattened());
                        }
                    }
                    _ => {}
                }
            }
        }
        if last && *skipped > 0 {
            w.ue(std::mem::take(skipped));
        }
    }

    /// The payload of the NAL unit, and how many arithmetic decisions are in it.
    pub(super) fn finish(self) -> (Vec<u8>, u64) {
        match self.coder {
            Coder::Cavlc(w, _) => (w.finish(), 0),
            Coder::Cabac(w) => {
                let bins = w.bins();
                (w.finish(), bins)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::arith::Start;
    use super::*;
    use crate::codec::h264::cabac::{ArithDecoder, ContextState, ContextVariant};

    /// A macroblock of this many bits, all of them even.
    fn plain(bits: u32, contexts: Option<Contexts>) -> Tape {
        let mut tape = Tape::default();
        tape.clear(contexts.map(Box::new));
        tape.entries.push(LAYER);
        for _ in 0..bits {
            push_bits(&mut tape.entries, 0, 1);
        }
        tape.entries.push(OVER);
        tape
    }

    fn contexts() -> Option<Contexts> {
        Some(Contexts::new(Start::Intra, 30))
    }

    #[test]
    fn a_macroblock_beyond_the_limit_is_noticed() {
        for contexts in [None, contexts()] {
            for (bits, legal) in [(MOST_BITS, true), (MOST_BITS + 1, false)] {
                let mut w = SliceWriter::new(BitWriter::default(), contexts.clone(), 30);
                w.play(&plain(100, contexts.clone()), false);
                w.play(&plain(bits, contexts.clone()), false);
                w.play(&plain(10, contexts.clone()), true);
                assert_eq!(w.legal, legal, "{bits} bits, CABAC {}", contexts.is_some());
            }
        }
    }

    #[test]
    fn bits_of_any_length_arrive() {
        let values = [(0xdead_beef, 32), (1, 1), (0x3ff, 10), (0x401, 11), (0, 20), (5, 3)];
        let mut tape = plain(0, None);
        let mut plain = BitWriter::default();
        for (value, length) in values {
            push_bits(&mut tape.entries, value, length);
            plain.put(value, length);
        }
        let mut w = SliceWriter::new(BitWriter::default(), None, 30);
        w.play(&tape, true);
        assert_eq!(w.finish().0, plain.finish());
    }

    /// The first quantizer of a row is written against the last one of the
    /// row above, which nobody knew when the row was taken down, spec 7.4.5.
    #[test]
    fn quantizers_are_written_against_the_row_above() {
        let row = |qps: &[u8]| {
            let mut tape = plain(0, contexts());
            tape.entries.clear();
            for &qp in qps {
                tape.entries.extend([QUANTIZER | u16::from(qp), OVER]);
            }
            tape
        };
        let mut w = SliceWriter::new(BitWriter::default(), contexts(), 30);
        w.play(&row(&[30, 33]), false);
        w.play(&row(&[31, 31]), true);
        let bytes = w.finish().0;

        let mut decoder = ArithDecoder::new(&bytes).expect("bytes");
        let mut real = ContextState::new(ContextVariant::Intra, 30);
        let mut changed = 0;
        for (i, delta) in [0, 3, -2, 0].into_iter().enumerate() {
            cabac::for_quantizer(changed, delta, |context, value| {
                let read = decoder.decode_decision(&mut real[context]);
                assert_eq!(u32::from(read), value, "macroblock {i}");
            });
            changed = usize::from(delta != 0);
            assert_eq!(u32::from(decoder.decode_terminate()), u32::from(i == 3), "macroblock {i}");
        }
    }
}
