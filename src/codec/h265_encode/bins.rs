//! The decisions that CABAC codes, spec 9.3: how likely each is, what it
//! costs, and where they go.
//!
//! The code that turns a block into decisions, [`super::syntax`], is written
//! once for anything that takes [`Bins`]. While the encoder compares choices
//! that is a [`Tally`], which adds up what they cost. For the choice that wins
//! it is a [`Recorder`], which takes them down on a tape. The tape is played
//! into the arithmetic coder later, when what stands before it is known too.

use crate::codec::encode_common::range::{prices, start_state, Coder, NEXT};
pub(super) use crate::codec::encode_common::range::BIT;

/// Where the contexts of each syntax element begin in [`Contexts`].
pub(super) mod at {
    /// `sao_merge_left_flag` and `sao_merge_up_flag`.
    pub(in super::super) const SAO_MERGE: usize = 0;
    /// `sao_type_idx_luma` and `sao_type_idx_chroma`.
    pub(in super::super) const SAO_TYPE: usize = 1;
    pub(in super::super) const SPLIT_CU: usize = 2;
    pub(in super::super) const SKIP: usize = 5;
    pub(in super::super) const PRED_MODE: usize = 8;
    pub(in super::super) const PART_MODE: usize = 9;
    /// `prev_intra_luma_pred_flag`.
    pub(in super::super) const LIKELY_MODE: usize = 13;
    pub(in super::super) const CHROMA_MODE: usize = 14;
    pub(in super::super) const ROOT_CBF: usize = 15;
    pub(in super::super) const MERGE_FLAG: usize = 16;
    pub(in super::super) const MERGE_IDX: usize = 17;
    pub(in super::super) const INTER_PRED_IDC: usize = 18;
    pub(in super::super) const REF_IDX: usize = 23;
    pub(in super::super) const MVP_FLAG: usize = 25;
    pub(in super::super) const SPLIT_TRANSFORM: usize = 26;
    pub(in super::super) const CBF_LUMA: usize = 29;
    pub(in super::super) const CBF_CHROMA: usize = 31;
    pub(in super::super) const MVD_GREATER0: usize = 35;
    pub(in super::super) const MVD_GREATER1: usize = 36;
    pub(in super::super) const QP_DELTA: usize = 37;
    /// `last_sig_coeff_x_prefix`, 15 for luma and 3 for chroma.
    pub(in super::super) const LAST_X: usize = 39;
    pub(in super::super) const LAST_Y: usize = 57;
    /// `coded_sub_block_flag`, 2 for luma and 2 for chroma.
    pub(in super::super) const CODED_GROUP: usize = 75;
    /// `sig_coeff_flag`, 27 for luma and 15 for chroma.
    pub(in super::super) const SIG: usize = 79;
    /// `coeff_abs_level_greater1_flag`, 16 for luma and 8 for chroma.
    pub(in super::super) const GREATER1: usize = 121;
    /// `coeff_abs_level_greater2_flag`, 4 for luma and 2 for chroma.
    pub(in super::super) const GREATER2: usize = 145;
    pub(in super::super) const END: usize = 151;
}

/// Which start values the contexts of a slice get: `initType`, spec 9-7.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Start {
    Intra = 0,
    /// What a B slice has with `cabac_init_flag` 0.
    Inter = 2,
}

/// Stands where the standard has no value, because the element does not occur
/// in I slices.
const NONE: u8 = 154;

/// `initValue` of every context, tables 9-5 to 9-31, for I slices and for B
/// slices.
const START_VALUES: [[u8; at::END]; 2] = [
    join(&[
        &[153],
        &[200],
        &[139, 141, 157],
        &[NONE; 3],
        &[NONE],
        &[184, NONE, NONE, NONE],
        &[184],
        &[63],
        &[NONE],
        &[NONE],
        &[NONE],
        &[NONE; 5],
        &[NONE; 2],
        &[NONE],
        &[153, 138, 138],
        &[111, 141],
        &[94, 138, 182, 154],
        &[NONE],
        &[NONE],
        &[154, 154],
        &[110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63],
        &[110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63],
        &[91, 171, 134, 141],
        &[
            111, 111, 125, 110, 110, 94, 124, 108, 124, 107, 125, 141, 179, 153, //
            125, 107, 125, 141, 179, 153, 125, 107, 125, 141, 179, 153, 125, 140, //
            139, 182, 182, 152, 136, 152, 136, 153, 136, 139, 111, 136, 139, 111,
        ],
        &[
            140, 92, 137, 138, 140, 152, 138, 139, 153, 74, 149, 92, //
            139, 107, 122, 152, 140, 179, 166, 182, 140, 227, 122, 197,
        ],
        &[138, 153, 136, 167, 152, 152],
    ]),
    join(&[
        &[153],
        &[160],
        &[107, 139, 126],
        &[197, 185, 201],
        &[134],
        &[154, 139, 154, 154],
        &[183],
        &[152],
        &[79],
        &[154],
        &[137],
        &[95, 79, 63, 31, 31],
        &[153, 153],
        &[168],
        &[224, 167, 122],
        &[153, 111],
        &[149, 92, 167, 154],
        &[169],
        &[198],
        &[154, 154],
        &[125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93],
        &[125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93],
        &[121, 140, 61, 154],
        &[
            170, 154, 139, 153, 139, 123, 123, 63, 124, 166, 183, 140, 136, 153, //
            154, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154, 170, //
            153, 138, 138, 122, 121, 122, 121, 167, 151, 183, 140, 151, 183, 140,
        ],
        &[
            154, 196, 167, 167, 154, 152, 167, 182, 182, 134, 149, 136, //
            153, 121, 136, 122, 169, 208, 166, 167, 154, 152, 167, 182,
        ],
        &[107, 167, 91, 107, 107, 167],
    ]),
];

const fn join(parts: &[&[u8]]) -> [u8; at::END] {
    let mut all = [0; at::END];
    let (mut part, mut to) = (0, 0);
    while part < parts.len() {
        let mut i = 0;
        while i < parts[part].len() {
            all[to] = parts[part][i];
            (i, to) = (i + 1, to + 1);
        }
        part += 1;
    }
    assert!(to == at::END);
    all
}

/// Room for a whole number of registers, which makes copies cheap.
const ROOM: usize = 160;

/// How likely every kind of decision is at the moment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Contexts {
    states: [u8; ROOM],
}

impl Contexts {
    /// The start values for a slice at this quantizer, spec 9-4 to 9-6.
    pub(super) fn new(start: Start, qp: u8) -> Self {
        let values = &START_VALUES[usize::from(start != Start::Intra)];
        let mut states = [0; ROOM];
        for (state, &value) in states.iter_mut().zip(values) {
            let (slope, offset) = (i32::from(value >> 4) * 5 - 45, (i32::from(value & 15) << 3) - 16);
            *state = start_state(((slope * i32::from(qp)) >> 4) + offset);
        }
        Contexts { states }
    }

    /// Takes over the contexts for the corrections of samples, which are
    /// decided apart from everything else.
    pub(super) fn take_corrections(&mut self, from: &Contexts) {
        const COUNT: usize = at::SPLIT_CU;
        self.states[..COUNT].copy_from_slice(&from.states[..COUNT]);
    }

    /// The price of a decision as its context stands.
    #[inline(always)]
    pub(super) fn price(&self, prices: &[u16; 128], context: usize, value: u32) -> u32 {
        u32::from(prices[usize::from(self.states[context] ^ value as u8) & 127])
    }
}

/// The table for [`Contexts::price`].
pub(super) fn price_table() -> &'static [u16; 128] {
    prices()
}

/// Where decisions go.
pub(super) trait Bins {
    /// One decision, 0 or 1, with the context that knows about it.
    fn bin(&mut self, context: usize, value: u32);
    /// The low `count` bits of `value`, which are as likely one way as the
    /// other. At most 32.
    fn even(&mut self, value: u32, count: u32);
    /// Whether samples come here as they are, one byte each and after a new
    /// start of the coder: those of each component of a block.
    fn raw(&mut self, samples: Option<[&[i16]; 3]>);
}

/// What it costs to say that there are no raw samples, and what it takes to
/// stop for them and to start again, with what is lost at the end of a byte.
const NO_RAW: u32 = 2;
const BEFORE_RAW: u32 = 12 * BIT;

/// Adds up prices. The contexts learn as they do when the decisions are
/// written.
pub(super) struct Tally<'a> {
    pub(super) contexts: &'a mut Contexts,
    prices: &'static [u16; 128],
    /// In parts of [`BIT`].
    pub(super) price: u32,
}

impl<'a> Tally<'a> {
    pub(super) fn new(contexts: &'a mut Contexts) -> Self {
        Tally { contexts, prices: prices(), price: 0 }
    }
}

impl Bins for Tally<'_> {
    #[inline(always)]
    fn bin(&mut self, context: usize, value: u32) {
        let slot = &mut self.contexts.states[context];
        let now = usize::from(*slot & 127);
        self.price += u32::from(self.prices[(now ^ value as usize) & 127]);
        *slot = NEXT[now][(value & 1) as usize];
    }

    #[inline(always)]
    fn even(&mut self, _value: u32, count: u32) {
        self.price += count * BIT;
    }

    #[inline]
    fn raw(&mut self, samples: Option<[&[i16]; 3]>) {
        self.price += match samples {
            Some(samples) => BEFORE_RAW + 8 * BIT * samples.concat().len() as u32,
            None => NO_RAW,
        };
    }
}

/// The decisions of a row of coding tree blocks. Most entries are a decision
/// and twice its context.
#[derive(Debug, Default)]
pub(super) struct Tape {
    entries: Vec<u16>,
}

/// Bits as they are: how many, from bit 11 on, and which.
const BITS: u16 = 1 << 15;
/// How many of them fit one entry.
const MOST: u32 = 11;
/// A coding tree block is over.
const OVER: u16 = 1 << 14;
/// `pcm_flag`, in the lowest bit. After a 1 come the samples, as eight bits
/// each.
const RAW: u16 = 1 << 13;
/// How many samples a block of raw ones has: 8x8 of luma and as much of chroma
/// as goes with them.
const RAW_COUNT: usize = 96;

impl Tape {
    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }

    pub(super) fn end_block(&mut self) {
        self.entries.push(OVER);
    }
}

/// Takes down decisions, and lets the contexts learn from them.
pub(super) struct Recorder<'a> {
    pub(super) tape: &'a mut Tape,
    pub(super) contexts: &'a mut Contexts,
}

impl Bins for Recorder<'_> {
    #[inline(always)]
    fn bin(&mut self, context: usize, value: u32) {
        let slot = &mut self.contexts.states[context];
        *slot = NEXT[usize::from(*slot & 127)][(value & 1) as usize];
        self.tape.entries.push((context as u16) << 1 | value as u16);
    }

    #[inline]
    fn even(&mut self, value: u32, mut count: u32) {
        while count > 0 {
            let now = count.min(MOST);
            count -= now;
            let part = (value >> count) as u16 & ((1 << now) - 1);
            self.tape.entries.push(BITS | (now as u16) << MOST | part);
        }
    }

    #[inline]
    fn raw(&mut self, samples: Option<[&[i16]; 3]>) {
        self.tape.entries.push(RAW | u16::from(samples.is_some()));
        for &sample in samples.into_iter().flatten().flatten() {
            self.even(sample as u32, 8);
        }
    }
}

/// The bits of an entry that has them, and how many they are.
#[inline(always)]
fn bits_in(entry: u16) -> (u32, u32) {
    (u32::from(entry) & ((1 << MOST) - 1), u32::from(entry & !BITS) >> MOST)
}

/// Writes a row of coding tree blocks as a substream of its own.
pub(super) struct RowWriter {
    contexts: Contexts,
    coder: Coder,
    /// Decisions so far.
    bins: u64,
}

/// A substream, and how many decisions are in it.
pub(super) struct Substream {
    pub(super) bytes: Vec<u8>,
    pub(super) bins: u64,
}

impl Bins for RowWriter {
    #[inline(always)]
    fn bin(&mut self, context: usize, value: u32) {
        self.bins += 1;
        self.coder.bin(&mut self.contexts.states[context], value);
    }

    #[inline]
    fn even(&mut self, value: u32, count: u32) {
        debug_assert!(count <= 16);
        self.bins += u64::from(count);
        self.coder.even(value, count);
    }

    fn raw(&mut self, samples: Option<[&[i16]; 3]>) {
        self.bins += 1;
        self.coder.end(samples.is_some().into());
        for samples in samples.into_iter().flatten() {
            self.coder.raw(&samples.iter().map(|&sample| sample as u8).collect::<Vec<u8>>());
        }
    }
}

impl RowWriter {
    /// `buffer` is used again for the bytes.
    pub(super) fn new(contexts: Contexts, mut buffer: Vec<u8>) -> Self {
        buffer.clear();
        RowWriter { contexts, coder: Coder::new(buffer), bins: 0 }
    }

    /// Plays the tape of a row. Before each coding tree block it calls `before`
    /// with its number for what the tape does not have. `last` says whether the
    /// picture ends with this row.
    pub(super) fn play(
        mut self,
        tape: &Tape,
        last: bool,
        mut before: impl FnMut(&mut Self, usize),
    ) -> Substream {
        let mut blocks = tape.entries.split(|&entry| entry == OVER).enumerate().peekable();
        while let Some((x, entries)) = blocks.next() {
            // The mark behind the last block leaves an empty rest.
            if blocks.peek().is_none() {
                break;
            }
            before(&mut self, x);
            let mut entries_left = entries.iter();
            while let Some(&entry) = entries_left.next() {
                if entry & BITS != 0 {
                    let (value, count) = bits_in(entry);
                    self.even(value, count);
                } else if entry & RAW == 0 {
                    self.bin(usize::from(entry >> 1), u32::from(entry & 1));
                } else if entry == RAW {
                    self.raw(None);
                } else {
                    let samples: Vec<i16> =
                        entries_left.by_ref().take(RAW_COUNT).map(|&entry| bits_in(entry).0 as i16).collect();
                    self.raw(Some([&samples, &[], &[]]));
                }
            }
            // `end_of_slice_segment_flag`, and behind a row that is not the
            // last one `end_of_subset_one_bit`.
            let is_end = tape.entries.len() == end_of(entries, &tape.entries);
            self.bins += 1;
            self.coder.end(u32::from(is_end && last));
            if is_end && !last {
                self.bins += 1;
                self.coder.end(1);
            }
        }
        Substream { bytes: self.coder.finish(), bins: self.bins }
    }
}

/// Where the mark behind some `entries` of a tape ends.
fn end_of(entries: &[u16], tape: &[u16]) -> usize {
    let start = (entries.as_ptr() as usize - tape.as_ptr() as usize) / size_of::<u16>();
    start + entries.len() + 1
}

/// How many `cabac_zero_word`s a picture needs behind its slice, spec 7.4.3.10
/// and A.4.1: decoders are only prepared for so many decisions per byte.
/// `bytes` is the size of the NAL unit, `samples` that of the picture.
pub(super) fn zero_words(bins: u64, bytes: usize, samples: usize) -> usize {
    // `RawMinCuBits * PicSizeInMinCbsY` is 12 bits a sample.
    let above = 32 * bins as i64 - 12 * samples as i64;
    // bins <= 32 / 3 * bytes + raw / 32
    let least = (3 * above).div_euclid(1024) + i64::from((3 * above).rem_euclid(1024) != 0);
    let missing = least - bytes as i64;
    if missing > 0 { (missing as usize).div_ceil(3) } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Decisions with and without contexts, some of them raw samples.
    fn decide(bins: &mut impl Bins, has_raw: bool) {
        let mut state = 3u32;
        let samples: Vec<i16> = (0..96).map(|i| i * 5 % 256).collect();
        for i in 0..6000 {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            // Some contexts are nearly always the same, others are not.
            let context = (state >> 16) as usize % 60;
            bins.bin(context, u32::from((state >> 8) as usize % 60 < context));
            bins.even(state >> 27, 5);
            if has_raw && i % 500 == 0 {
                bins.raw(Some([&samples[..64], &samples[64..80], &samples[80..]]));
            }
        }
    }

    #[test]
    fn prices_add_up_to_the_real_length() {
        for has_raw in [false, true] {
            let start = Contexts::new(Start::Inter, 30);
            let mut contexts = start.clone();
            let mut tally = Tally::new(&mut contexts);
            decide(&mut tally, has_raw);
            let expected = f64::from(tally.price) / f64::from(BIT) / 8.0;

            let mut recorded = start.clone();
            let mut tape = Tape::default();
            decide(&mut Recorder { tape: &mut tape, contexts: &mut recorded }, has_raw);
            tape.end_block();
            assert_eq!(recorded, contexts, "both learn the same");
            let row = RowWriter::new(start, Vec::new()).play(&tape, true, |_, _| {});
            let off = expected / row.bytes.len() as f64 - 1.0;
            assert!(off.abs() < 0.01, "{expected:.0} bytes, really {}", row.bytes.len());
            assert_eq!(row.bins, 6000 * 6 + 1 + if has_raw { 12 } else { 0 });
        }
    }

    #[test]
    fn zero_words_fill_up_to_the_limit() {
        // `bins <= 32 / 3 * bytes + 12 / 32 * samples`, spec 7.4.3.10.
        let allowed = |bytes: usize, samples: usize| 32.0 / 3.0 * bytes as f64 + 12.0 * samples as f64 / 32.0;
        for (bytes, samples) in [(100, 64), (100, 6400), (5000, 25_344), (1, 64)] {
            let most = allowed(bytes, samples).floor() as u64;
            assert_eq!(zero_words(most, bytes, samples), 0);
            for more in [1, 10, 33, 3200] {
                let words = zero_words(most + more, bytes, samples);
                assert!(words > 0 && (most + more) as f64 <= allowed(bytes + 3 * words, samples));
                assert!((most + more) as f64 > allowed(bytes + 3 * (words - 1), samples), "one too many");
            }
        }
    }
}
