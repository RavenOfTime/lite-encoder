//! Choosing how to code each macroblock, and coding it.
//!
//! Every choice minimises `error + price * bits`. Vectors and prediction
//! modes are first compared by transformed difference, which is quick; the
//! few that remain are then coded in full, with their real bits and the real
//! squared error of what a decoder shows.

use super::arith::{Bins, Contexts, Tally, BIT};
use super::bits::Counter;
use super::cabac::{self, Hints, Prices};
use super::cavlc::BitCounter;
use super::cells::{Cell, Cells};
use super::cost::{satd, Block};
use super::guide::Guide;
use super::headers::Level;
use super::intra::{Edges, DC_4X4};
use super::macroblock::{
    direct_moves, Around, ChoicePrices, Counts, Header, Kind, Manner, Motion, Moves, PictureType,
    Record, Shape, Split, PCM_BITS,
};
use super::motion::{Depth, Limits, Search, COST_SHIFT};
use super::plan::{predict, Plan, Planner, Samples};
use super::plan_b::{Between, Direct};
use super::planes::{Lens, Mv, Picture};
use super::residual::{ChromaCoded, Costs, LumaCoded, ResidualCoder};
use super::slice::{qp_delta, Surroundings, Tape};
use super::{Effort, Statistics};

/// What each effort does and leaves out. The margins are factors on a cost:
/// something that looks worse than the best so far by more than that is not
/// tried in full.
#[derive(Debug, Clone, Copy)]
pub(super) struct Tools {
    /// Weigh each level against its bits.
    pub(super) weigh_levels: bool,
    /// How many ways of splitting a macroblock are searched.
    pub(super) shapes: usize,
    /// For splitting, against one vector for the whole macroblock.
    pub(super) split_margin: f64,
    /// Split 8x8 blocks further.
    pub(super) small_blocks: bool,
    /// For coding a second inter plan, against the best one.
    plan_margin: f64,
    /// For intra prediction in a P picture, against the best inter plan.
    /// Above 1 because predicting 4x4 blocks can do much better than
    /// predicting the whole macroblock, by which this is judged.
    intra_margin: f64,
    /// For Intra_4x4, against the best type so far, by how much the
    /// macroblock costs as Intra_16x16.
    intra_4x4_margin: f64,
    /// Below which part of the cost as Intra_16x16 that as Intra_8x8 makes
    /// Intra_4x4 not worth trying.
    wide_is_enough: f64,
    /// How many Intra_4x4 modes per block are coded in full.
    pub(super) modes_tried: usize,
    /// The same for Intra_8x8.
    pub(super) wide_modes_tried: usize,
    /// How many reference pictures there are.
    pub(super) references: u8,
    depth: Depth,
}

impl Tools {
    pub(super) fn new(effort: Effort) -> Self {
        match effort {
            Effort::Fast => Tools {
                weigh_levels: false,
                shapes: 0,
                split_margin: 1.0,
                small_blocks: false,
                plan_margin: 1.0,
                intra_margin: 1.25,
                intra_4x4_margin: 1.0,
                wide_is_enough: 0.7,
                modes_tried: 1,
                wide_modes_tried: 1,
                references: 1,
                depth: Depth { steps: 4, fine: [1, 1], part_fine: [0, 0] },
            },
            Effort::Normal => Tools {
                weigh_levels: true,
                shapes: 1,
                split_margin: 1.1,
                small_blocks: false,
                plan_margin: 1.05,
                intra_margin: 2.0,
                intra_4x4_margin: 1.3,
                wide_is_enough: 0.7,
                modes_tried: 2,
                wide_modes_tried: 1,
                references: 2,
                depth: Depth { steps: 8, fine: [1, 2], part_fine: [0, 3] },
            },
            Effort::Slow => Tools {
                weigh_levels: true,
                shapes: 3,
                split_margin: 1.25,
                small_blocks: true,
                plan_margin: 1.25,
                intra_margin: 3.0,
                intra_4x4_margin: 2.0,
                wide_is_enough: 0.0,
                modes_tried: 4,
                wide_modes_tried: 3,
                references: 4,
                depth: Depth { steps: 32, fine: [4, 4], part_fine: [2, 4] },
            },
        }
    }
}

/// The price of a bit in squared differences: the usual formula from the
/// quantizer, which comes from fitting the slope of error against bits
/// (Sullivan and Wiegand, 1998). They found a factor of 0.85 for one picture
/// alone. Here every picture is what the next one is predicted from, so less
/// error is worth more bits; 0.57 gave the smallest streams at equal PSNR, and
/// smaller ones still at equal SSIM.
pub(super) fn bit_price(qp: u8) -> f64 {
    0.57 * 2f64.powf((f64::from(qp) - 12.0) / 3.0)
}

/// The macroblock being coded and what surrounds it.
pub(super) struct Current<'a> {
    /// In macroblocks.
    pub(super) x: usize,
    pub(super) y: usize,
    /// The row of the strip that holds this one, see [`Row::strip`].
    pub(super) line: usize,
    pub(super) source: Samples,
    pub(super) around: Around<'a>,
    pub(super) counts: Counts,
    pub(super) hints: Hints,
}

/// One way of coding a macroblock, finished down to its samples.
pub(super) struct Candidate {
    pub(super) header: Header,
    pub(super) luma: Box<LumaCoded>,
    pub(super) chroma: ChromaCoded,
    pub(super) modes: [u8; 16],
    moves: [Moves; 2],
    /// In parts of [`BIT`].
    bits: u32,
    /// Error and bits together; `u64::MAX` when it cannot be used.
    pub(super) cost: u64,
}

impl Candidate {
    fn new() -> Box<Self> {
        Box::new(Candidate {
            header: Header::new(Kind::Skip),
            luma: Box::new(LumaCoded::EMPTY),
            chroma: ChromaCoded::EMPTY,
            modes: [DC_4X4; 16],
            moves: [Moves::NONE; 2],
            bits: 0,
            cost: u64::MAX,
        })
    }
}

/// What a [`RowCoder`] reads. All rows of a picture share it.
#[derive(Clone, Copy)]
pub(super) struct Inputs<'a> {
    pub(super) source: &'a Picture,
    pub(super) picture: PictureType,
    /// Both lists of reference pictures, the nearest first.
    pub(super) references: [&'a [Lens<'a>]; 2],
    /// How the picture moves against the first one of each list.
    pub(super) guides: [Option<&'a Guide>; 2],
    /// The macroblocks of this picture, and those of the reference picture
    /// that was coded last.
    pub(super) cells: &'a Cells,
    pub(super) earlier: Option<&'a Cells>,
    /// By luma quantizer.
    pub(super) residual: &'a [ResidualCoder],
    /// By luma quantizer too.
    pub(super) prices: &'a [BitPrice],
    /// The quantizer of each macroblock.
    pub(super) quantizers: &'a [u8],
    /// The quantizer in the slice header, and the contexts at the start of
    /// the slice.
    pub(super) qp: u8,
    pub(super) contexts: Option<&'a Contexts>,
    pub(super) mode: Mode,
    /// Macroblocks that seem to take more bits than this become raw ones.
    pub(super) most_bits: u32,
}

/// What a row of macroblocks comes to.
pub(super) struct Row {
    pub(super) tape: Tape,
    /// Its samples as a decoder has them, not deblocked yet. The second row
    /// of macroblocks in here, but the first one for the first of the
    /// picture.
    pub(super) strip: Picture,
    /// How many macroblocks there are before the first with a quantizer of
    /// its own. They have that of the last one in the row above.
    pub(super) leading: usize,
    /// The quantizer at the end, if any macroblock has one of its own.
    pub(super) qp: Option<u8>,
    /// Without the quantizers of the leading ones.
    pub(super) statistics: Statistics,
}

impl Row {
    /// A strip for pictures that are this many macroblocks wide.
    pub(super) fn strip(width: usize) -> Picture {
        super::planes::blank(width, 2)
    }
}

/// The row of macroblocks of a [`Row`]'s strip that holds a row `y`.
pub(super) fn line_of(y: usize) -> usize {
    y.min(1)
}

/// What does not change from picture to picture.
#[derive(Debug, Clone, Copy)]
pub(super) struct Rules {
    pub(super) level: Level,
    /// See [`Level::limits_spread`].
    pub(super) limits_spread: bool,
    pub(super) wide_allowed: bool,
    /// Whether raw macroblocks may hold samples of 0. Baseline and Main forbid
    /// it, spec A.2.1 and A.2.2.
    pub(super) raw_zeros: bool,
}

/// How a [`RowCoder`] goes about it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Usual,
    /// Codes as little as possible: repeats the picture before, or fills an
    /// IDR picture with grey. For when nothing else is small enough.
    Blank,
}

/// The price of a bit, against both measures of error.
#[derive(Debug, Clone, Copy)]
pub(super) struct BitPrice {
    lambda: u64,
    price: u32,
}

impl BitPrice {
    /// From the price in squared differences, see [`bit_price`].
    pub(super) fn new(lambda: f64) -> Self {
        BitPrice {
            lambda: (lambda * 256.0).round() as u64,
            // Absolute differences grow with the root of squared ones.
            price: (lambda.sqrt() * f64::from(1 << COST_SHIFT)).round() as u32,
        }
    }
}

/// Error and bits as one number. The price of a bit is in 256ths, and so are
/// the bits.
#[inline(always)]
pub(super) fn weigh(lambda: u64, error: u32, bits: u32) -> u64 {
    if error == u32::MAX {
        return u64::MAX;
    }
    (u64::from(error) << 16) + lambda * u64::from(bits)
}

/// Codes rows of macroblocks, or parts of them, possibly while others code
/// those above and below.
///
/// Nothing in here depends on which rows it codes or when. That is what makes
/// the stream the same for any number of threads.
pub(super) struct RowCoder<'a> {
    pub(super) io: Inputs<'a>,
    pub(super) tools: Tools,
    rules: Rules,
    manner: Manner,
    /// The row at hand.
    pub(super) row: Row,
    /// The quantizer of the macroblock at hand, and what follows from it.
    qp: u8,
    pub(super) residual: &'a ResidualCoder,
    /// The price of a bit in squared differences, in 256ths.
    pub(super) lambda: u64,
    /// The price of a bit in absolute differences, in parts.
    pub(super) price: u32,
    /// The quantizer that a macroblock without coefficients takes over. At
    /// the start of a row it is only a guess.
    last_qp: u8,
    /// Whether the macroblock before changed the quantizer.
    quantizer_changed: bool,
    pub(super) costs: Costs,
    pub(super) choices: ChoicePrices,
    /// See [`Scratch`].
    pub(super) best: Box<Candidate>,
    pub(super) trial: Box<Candidate>,
    other: Box<LumaCoded>,
    /// What a skipped macroblock would be.
    skipped: Box<Samples>,
    plans: Vec<Plan>,
}

/// Memory that a [`RowCoder`] works in. What is in it means nothing to the next
/// one.
pub(super) struct Scratch {
    /// The best candidate so far and the one being tried. They change places
    /// instead of being copied.
    best: Box<Candidate>,
    trial: Box<Candidate>,
    /// The luma of an inter macroblock with the other transform.
    other: Box<LumaCoded>,
    skipped: Box<Samples>,
    plans: Vec<Plan>,
    costs: Costs,
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch {
            best: Candidate::new(),
            trial: Candidate::new(),
            other: Box::new(LumaCoded::EMPTY),
            skipped: Box::new(Samples::EMPTY),
            plans: Vec::new(),
            costs: Costs::Cavlc(BitCounter::new()),
        }
    }
}

/// A row that has been begun, or is about to be. Any [`RowCoder`] of its
/// picture can go on with it.
pub(super) struct Begun {
    pub(super) y: usize,
    /// The next macroblock.
    pub(super) x: usize,
    pub(super) row: Row,
    /// See [`RowCoder::last_qp`] and the one after it.
    last_qp: u8,
    quantizer_changed: bool,
}

impl Begun {
    pub(super) fn new(y: usize, row: Row) -> Self {
        Begun { y, x: 0, row, last_qp: 0, quantizer_changed: false }
    }
}

impl<'a> RowCoder<'a> {
    pub(super) fn new(io: Inputs<'a>, tools: Tools, rules: Rules, scratch: Scratch) -> Self {
        let Scratch { best, trial, other, skipped, plans, costs } = scratch;
        let costs = match (io.contexts, costs) {
            // The prices are worked out before each use.
            (Some(_), costs) => costs,
            (None, _) => Costs::Cavlc(BitCounter::new()),
        };
        let manner = Manner {
            picture: io.picture,
            wide_allowed: rules.wide_allowed,
            references: io.references.map(|list| list.len() as u8),
        };
        RowCoder {
            io,
            tools,
            rules,
            manner,
            row: Row {
                tape: Tape::default(),
                strip: Row::strip(0),
                leading: 0,
                qp: None,
                statistics: Statistics::default(),
            },
            qp: io.qp,
            residual: &io.residual[usize::from(io.qp)],
            lambda: 0,
            price: 0,
            last_qp: io.qp,
            quantizer_changed: false,
            costs,
            choices: ChoicePrices::cavlc(manner.references),
            best,
            trial,
            other,
            skipped,
            plans,
        }
    }

    pub(super) fn into_scratch(self) -> Scratch {
        let RowCoder { best, trial, other, skipped, plans, costs, .. } = self;
        Scratch { best, trial, other, skipped, plans, costs }
    }

    /// Takes this quantizer for the next macroblock, and the prices that go
    /// with it.
    fn set_quantizer(&mut self, qp: u8) {
        self.qp = qp;
        self.residual = &self.io.residual[usize::from(qp)];
        BitPrice { lambda: self.lambda, price: self.price } = self.io.prices[usize::from(qp)];
    }

    /// Goes on with a row, or begins it, until it is done or has to wait for
    /// the one above. `passed` hears of every macroblock that is done.
    pub(super) fn code(&mut self, begun: &mut Begun, passed: impl Fn(usize)) {
        std::mem::swap(&mut self.row, &mut begun.row);
        let y = begun.y;
        (self.last_qp, self.quantizer_changed) = (begun.last_qp, begun.quantizer_changed);
        if begun.x == 0 {
            self.start_row(y);
        }
        let width = self.io.source.luma.width / 16;
        while begun.x < width && self.io.cells.serve(begun.x, y) {
            let x = begun.x;
            if y > 0 {
                // Everything a macroblock needs is there once the one above
                // and to the right is.
                for x in if x == 0 { 0..2 } else { x + 1..x + 2 } {
                    if x < width {
                        self.look_up(x, y);
                    }
                }
            }
            let cells = self.io.cells;
            let around = Around::new(|x, y| cells.record(x, y), width, x, y);
            let counts = Counts::new(&around);
            let hints = Hints::new(&around, self.quantizer_changed);
            let source = self.read_source(x, y);
            let current = Current { x, y, line: line_of(y), source, around, counts, hints };
            self.best.cost = u64::MAX;
            self.set_quantizer(self.io.quantizers[y * width + x]);
            match self.io.picture {
                _ if self.io.mode == Mode::Blank => self.leave_blank(&current),
                PictureType::I => {
                    self.update_prices(&current);
                    self.try_intra(&current, None);
                }
                PictureType::P => self.choose_inter(&current),
                PictureType::B => self.choose_between(&current),
            }
            self.finish(&current);
            begun.x += 1;
            passed(begun.x);
        }
        (begun.last_qp, begun.quantizer_changed) = (self.last_qp, self.quantizer_changed);
        std::mem::swap(&mut self.row, &mut begun.row);
    }

    fn start_row(&mut self, y: usize) {
        (self.row.leading, self.row.qp, self.row.statistics) = (0, None, Statistics::default());
        let (contexts, qp) = match y {
            0 => (self.io.contexts.cloned().map(Box::new), self.io.qp),
            _ => {
                let width = self.io.source.luma.width / 16;
                (self.io.cells.contexts(y - 1).map(Box::new), self.io.quantizers[y * width - 1])
            }
        };
        self.row.tape.clear(contexts);
        (self.last_qp, self.quantizer_changed) = (qp, false);
    }

    /// Copies the lowest samples of a macroblock in the row above to where
    /// intra prediction reads them.
    fn look_up(&mut self, x: usize, y: usize) {
        let cell = self.io.cells.cell(x, y - 1);
        let Picture { luma, chroma } = &mut self.row.strip;
        luma.write::<16>(x * 16, 15, &cell.luma);
        for (plane, samples) in chroma.iter_mut().zip(&cell.chroma) {
            plane.write::<8>(x * 8, 7, samples);
        }
    }

    /// Works out what everything costs as the contexts stand. With CAVLC that
    /// never changes.
    fn update_prices(&mut self, current: &Current<'_>) {
        if let Some(contexts) = &self.row.tape.contexts {
            self.choices = cabac::choice_prices(contexts, &current.hints, &self.manner);
            match &mut self.costs {
                Costs::Cabac(prices) => prices.update(contexts),
                Costs::Cavlc(_) => self.costs = Costs::Cabac(Box::new(Prices::new(contexts))),
            }
        }
    }

    fn read_source(&self, x: usize, y: usize) -> Samples {
        let mut source = Samples::EMPTY;
        let block = self.io.source.luma.block(x as i32 * 16, y as i32 * 16);
        for (r, row) in source.luma.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            *row = *block.row(r);
        }
        for (plane, chroma) in self.io.source.chroma.iter().zip(&mut source.chroma) {
            let block = plane.block(x as i32 * 8, y as i32 * 8);
            for (r, row) in chroma.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                *row = *block.row(r);
            }
        }
        source
    }

    /// Writes the chosen candidate and notes what later ones need of it.
    fn finish(&mut self, current: &Current<'_>) {
        let (x, y) = (current.x, current.y);
        let Candidate { header, luma, chroma, .. } = &*self.best;
        let tape = &mut self.row.tape;
        // Raw samples have no error and a known size. That is the better deal
        // for noise at a fine quantizer, and the only legal way out when a
        // macroblock would take more bits than the standard allows.
        let mut raw = self.best.cost > weigh(self.lambda, 0, PCM_BITS * BIT);
        let blank = self.io.mode == Mode::Blank;
        raw |= header.kind != Kind::Skip && self.best.bits > self.io.most_bits * BIT && !blank;
        if !raw && header.kind == Kind::Skip {
            tape.skip(self.io.picture, &current.hints);
        } else if !raw {
            let around = Surroundings { hints: &current.hints, counts: &current.counts };
            tape.coded(&self.manner, around, (header, self.qp), (luma, chroma));
        }

        let kind = if raw { Kind::Pcm } else { header.kind };
        let mut record = Record { kind, ..Record::EMPTY };
        let mut samples;
        let (luma_samples, chroma_samples) = if raw {
            record.counts = [16; 24];
            (record.filled, record.pattern, record.dc) = (0xffff, 0x2f, 7);
            self.quantizer_changed = false;
            samples = current.source.clone();
            if !self.rules.raw_zeros {
                let all = samples.luma.iter_mut().chain(samples.chroma.as_flattened_mut());
                all.for_each(|sample| *sample = (*sample).max(1));
            }
            tape.raw(self.io.picture, &current.hints, &samples);
            (&samples.luma, &samples.chroma)
        } else {
            record.counts[..16].copy_from_slice(&luma.counts);
            record.counts[16..].copy_from_slice(&chroma.counts);
            record.pattern = luma.pattern | chroma.pattern << 4;
            record.wide = header.wide;
            record.filled = luma.filled();
            let filled = |levels: &[i16]| u8::from(levels.iter().any(|&level| level != 0));
            record.dc = luma.dc.map_or(0, |dc| filled(&dc));
            if chroma.pattern > 0 {
                record.dc |= filled(&chroma.dc[0]) << 1 | filled(&chroma.dc[1]) << 2;
            }
            match kind {
                Kind::Intra4x4 | Kind::Intra8x8 => record.modes = self.best.modes,
                Kind::Skip | Kind::Direct | Kind::Inter(_) => {
                    (record.moves, record.direct) = (self.best.moves, header.direct);
                    for list in 0..2 {
                        let [right, below] = cabac::outer_differences(header, list);
                        record.differences_right[list] = right;
                        record.differences_below[list] = below;
                    }
                }
                _ => {}
            }
            record.chroma_mode = header.chroma_mode;
            let says_quantizer = matches!(kind, Kind::Intra16x16(_)) || record.pattern != 0;
            self.quantizer_changed = says_quantizer && header.qp_delta != 0;
            if says_quantizer {
                self.last_qp = self.qp;
                self.row.qp = Some(self.qp);
            }
            (&luma.samples, &chroma.samples)
        };
        record.qp = self.last_qp;
        let row = &mut self.row;
        match row.qp {
            None => {
                row.leading += 1;
                row.statistics.count(kind, record.wide, 0);
            }
            Some(qp) => row.statistics.count(kind, record.wide, qp),
        }
        row.strip.luma.write::<16>(x * 16, current.line * 16, luma_samples);
        for (plane, samples) in row.strip.chroma.iter_mut().zip(chroma_samples) {
            plane.write::<8>(x * 8, current.line * 8, samples);
        }
        let lowest = |samples: &[u8; 64]| *samples.last_chunk().expect("eight rows");
        let cell = Cell {
            record,
            luma: *luma_samples.last_chunk().expect("sixteen rows"),
            chroma: chroma_samples.each_ref().map(lowest),
        };
        self.io.cells.publish(x, y, cell, row.tape.contexts.as_deref());
    }

    /// Works out bits and cost of the trial, and makes it the best if it is.
    /// Returns the cost.
    fn compare(&mut self, current: &Current<'_>) -> u64 {
        let inter = self.io.picture.is_inter();
        let trial = &mut *self.trial;
        let pattern = trial.luma.pattern | trial.chroma.pattern << 4;
        if pattern == 0 && trial.header.kind == Kind::Direct {
            // That would be a skipped macroblock, which is there already.
            return u64::MAX;
        }
        // Without coefficients there is nothing to quantise.
        let empty = pattern == 0 && trial.luma.dc.is_none_or(|dc| dc == [0; 16]);
        trial.header.wide = trial.luma.wide;
        trial.header.qp_delta = if empty { 0 } else { qp_delta(self.last_qp, self.qp) };
        let bits = match &self.row.tape.contexts {
            None => {
                // In P and B pictures the run of skipped macroblocks before this
                // one takes at least one bit.
                let mut counter = Counter(u32::from(inter));
                trial.header.write(&mut counter, &self.manner, pattern);
                counter.0 * BIT
            }
            Some(contexts) => {
                let mut tally = Tally::new(contexts);
                if inter {
                    cabac::write_skip(&mut tally, self.io.picture, &current.hints, false);
                }
                let (hints, header) = (&current.hints, &trial.header);
                cabac::write_header(&mut tally, hints, header, &self.manner, pattern);
                tally.end(0);
                tally.price
            }
        };
        trial.bits = bits + trial.luma.bits + trial.chroma.bits;
        let error = trial.luma.error.saturating_add(trial.chroma.error);
        let cost = weigh(self.lambda, error, trial.bits);
        trial.cost = cost;
        if cost < self.best.cost {
            std::mem::swap(&mut self.best, &mut self.trial);
        }
        cost
    }

    /// Codes nothing but what the syntax asks for.
    fn leave_blank(&mut self, current: &Current<'_>) {
        let source = &current.source;
        let trial = &mut *self.trial;
        let mut prediction = Samples::EMPTY;
        if self.io.picture.is_inter() {
            // With nothing but skipped macroblocks every vector is zero, and
            // the pictures around stay.
            let origin = (current.x as i32 * 16, current.y as i32 * 16);
            trial.moves = match self.io.picture {
                PictureType::B => [Moves::whole(0, Mv::ZERO); 2],
                _ => [Moves::whole(0, Mv::ZERO), Moves::NONE],
            };
            predict(self.io.references, origin, Shape::Whole, &trial.moves, &mut prediction);
            trial.header = Header::new(Kind::Skip);
        } else {
            let (x, y) = (current.x, current.line);
            Edges::<16>::read(&self.row.strip.luma, x * 16, y * 16).predict(DC, &mut prediction.luma);
            for (plane, out) in self.row.strip.chroma.iter().zip(&mut prediction.chroma) {
                Edges::<8>::read(plane, x * 8, y * 8).predict(DC_CHROMA, out);
            }
            trial.header = Header::new(Kind::Intra16x16(DC));
        }
        trial.luma.set_plain(&source.luma, &prediction.luma);
        trial.chroma.set_plain(&source.chroma, &prediction.chroma, self.residual);
        if self.io.picture == PictureType::I {
            trial.luma.dc = Some([0; 16]);
        }
        // Raw samples would cost less error, but far too many bits.
        (trial.bits, trial.cost) = (0, 0);
        std::mem::swap(&mut self.best, &mut self.trial);
    }

    /// Tries skipping, moving, and where that goes badly intra prediction.
    fn choose_inter(&mut self, current: &Current<'_>) {
        let list = self.io.references[0];
        let origin = (current.x as i32 * 16, current.y as i32 * 16);
        let limits = Limits::new(list[0].picture, origin, self.rules.level.vertical_range);
        let mut motion = Motion::new(&current.around, 0);

        // Skipping first: when its prediction leaves nothing to code, no
        // vector can do much better, and the search is saved. Most of a still
        // picture ends here.
        let skip = motion.skip_vector(&current.around);
        let moves = [Moves::whole(0, skip), Moves::NONE];
        if limits.contains(skip) && self.try_skip(current, origin, &moves) {
            return;
        }
        self.update_prices(current);

        // What the same place did in the picture before, and the places that
        // are not coded yet in this one.
        let width = self.io.source.luma.width / 16;
        let address = current.y * width + current.x;
        let (earlier, distance) = (self.io.earlier, list[0].distance);
        let earlier = [address, address + 1, address + width]
            .into_iter()
            .filter_map(|address| earlier?.movement(address))
            .map(|(mv, over)| mv.stretched(distance, over))
            .chain(self.guided(current, 0));
        let planner = Planner {
            references: list,
            list: 0,
            search: Search {
                reference: list[0],
                index: 0,
                source: &current.source.luma,
                origin,
                limits,
                price: self.price,
                vectors: &self.choices.vectors[0],
                depth: self.tools.depth,
            },
            tools: &self.tools,
            choices: &self.choices,
            // Half of what two macroblocks may have together, so that any two
            // in a row are fine.
            most_vectors: (self.rules.level.vectors_per_pair / 2) as usize,
            limits_spread: self.rules.limits_spread,
        };
        let mut plans = std::mem::take(&mut self.plans);
        planner.plan(&mut motion, [Mv::ZERO, skip].into_iter().chain(earlier), &mut plans);

        self.try_plans(current, origin, plans);
    }

    /// Where the macroblock came from by a rough look.
    fn guided(&self, current: &Current<'_>, list: usize) -> Option<Mv> {
        Some(self.io.guides[list]?.row(current.y)[current.x])
    }

    /// The same between two pictures.
    fn choose_between(&mut self, current: &Current<'_>) {
        let lists = self.io.references;
        let origin = (current.x as i32 * 16, current.y as i32 * 16);
        let limits = Limits::new(lists[0][0].picture, origin, self.rules.level.vertical_range);
        let mut motion = [Motion::new(&current.around, 0), Motion::new(&current.around, 1)];
        let width = self.io.source.luma.width / 16;
        let address = current.y * width + current.x;
        let still = self.io.earlier.map_or([false; 4], |cells| cells.still(address));

        let direct = direct_moves(&motion, still);
        let mut corners = direct.iter().flat_map(|moves| [0, 3, 12, 15].map(|corner| moves.vectors[corner]));
        let possible = corners.all(|mv| limits.contains(mv));
        if possible && self.try_skip(current, origin, &direct) {
            return;
        }
        self.update_prices(current);

        // Where the macroblock in the same place of the picture after this one
        // came from, it probably passed through here.
        let passed = self.io.earlier.and_then(|cells| cells.movement(address));
        let starts = [0, 1].map(|list| {
            let distance = lists[list][0].distance;
            let passed = passed.map_or(Mv::ZERO, |(mv, over)| mv.stretched(distance, over));
            [Mv::ZERO, direct[list].vectors[0], passed, self.guided(current, list).unwrap_or(Mv::ZERO)]
        });
        let planner = |list: usize| Planner {
            references: lists[list],
            list,
            search: Search {
                reference: lists[list][0],
                index: 0,
                source: &current.source.luma,
                origin,
                limits,
                price: self.price,
                vectors: &self.choices.vectors[list],
                depth: self.tools.depth,
            },
            tools: &self.tools,
            choices: &self.choices,
            most_vectors: 0,
            limits_spread: false,
        };
        let between = Between { sides: [planner(0), planner(1)] };
        let mut plans = std::mem::take(&mut self.plans);
        let direct = possible.then_some(Direct { moves: &direct, prediction: &self.skipped });
        between.plan(&mut motion, starts.each_ref().map(|starts| starts.as_slice()), direct, &mut plans);
        self.try_plans(current, origin, plans);
    }

    /// Codes the most promising plans, and tries intra prediction if none is
    /// good.
    fn try_plans(&mut self, current: &Current<'_>, origin: (i32, i32), plans: Vec<Plan>) {
        let least = plans.iter().map(|plan| plan.cost).min().expect("one plan at least");
        for plan in &plans {
            let most = f64::from(least) * self.tools.plan_margin;
            if plan.cost == least || f64::from(plan.cost) < most {
                self.code_inter(current, origin, plan);
                self.compare(current);
            }
        }
        self.plans = plans;
        self.try_intra(current, Some(least));
    }

    /// Tries to skip the macroblock, which then moves like this. Returns true
    /// when that leaves nothing to code, so that nothing else needs trying. The
    /// prediction stays in `skipped`.
    fn try_skip(&mut self, current: &Current<'_>, origin: (i32, i32), moves: &[Moves; 2]) -> bool {
        let source = &current.source;
        let prediction = &mut *self.skipped;
        predict(self.io.references, origin, largest_parts(moves), moves, prediction);
        let nothing_left = self.residual.is_empty(
            (&source.luma, &source.chroma),
            (&prediction.luma, &prediction.chroma),
        );
        let trial = &mut *self.trial;
        trial.luma.set_plain(&source.luma, &prediction.luma);
        trial.chroma.set_plain(&source.chroma, &prediction.chroma, self.residual);
        trial.header = Header::new(Kind::Skip);
        trial.moves = *moves;
        trial.bits = match &self.row.tape.contexts {
            None => BIT,
            Some(contexts) => {
                let mut tally = Tally::new(contexts);
                cabac::write_skip(&mut tally, self.io.picture, &current.hints, true);
                tally.price
            }
        };
        let error = trial.luma.error + trial.chroma.error;
        trial.cost = weigh(self.lambda, error, trial.bits);
        std::mem::swap(&mut self.best, &mut self.trial);
        nothing_left
    }

    /// Codes the residual of a plan into the trial.
    fn code_inter(&mut self, current: &Current<'_>, origin: (i32, i32), plan: &Plan) {
        let shape = match plan.header.kind {
            Kind::Inter(shape) => shape,
            _ => largest_parts(&plan.moves),
        };
        let mut prediction = Samples::EMPTY;
        predict(self.io.references, origin, shape, &plan.moves, &mut prediction);
        let trial = &mut *self.trial;
        let source = &current.source;
        let with = (&self.costs, &current.counts);
        self.residual.inter_luma(&source.luma, &prediction.luma, with, &mut trial.luma);
        if self.rules.wide_allowed && plan.header.kind.may_choose_transform() {
            let other = &mut *self.other;
            self.residual.inter_luma_8x8(&source.luma, &prediction.luma, with, other);
            let cost = |luma: &LumaCoded| {
                let flag = if luma.pattern == 0 { 0 } else { self.choices.transforms[usize::from(luma.wide)] };
                weigh(self.lambda, luma.error, luma.bits + flag)
            };
            if cost(other) < cost(&trial.luma) {
                std::mem::swap(&mut self.other, &mut trial.luma);
            }
        }
        self.residual.chroma(&source.chroma, &prediction.chroma, false, with, &mut trial.chroma);
        trial.header = plan.header.clone();
        trial.moves = plan.moves;
    }

    /// Tries the intra types. `inter` is what the best inter plan costs by
    /// transformed difference.
    fn try_intra(&mut self, current: &Current<'_>, inter: Option<u32>) {
        let source = &current.source;
        let (x, y) = (current.x, current.line);
        // What `cost` may not exceed in a P picture.
        let most = inter.map(|inter| f64::from(inter) * self.tools.intra_margin);
        let least = INTRA_BITS * self.price;
        if most.is_some_and(|most| f64::from(least) > most) {
            return;
        }
        let edges = Edges::<16>::read(&self.row.strip.luma, x * 16, y * 16);
        let mut prediction = Samples::EMPTY;
        let mut best = (u32::MAX, 0);
        for mode in (0..4).filter(|&mode| edges.allows(mode)) {
            edges.predict(mode, &mut prediction.luma);
            let predicted = Block::new(&prediction.luma, 16);
            best = best.min((satd::<16>(Block::new(&source.luma, 16), predicted, 16), mode));
        }
        let (cost, mode) = best;
        if most.is_some_and(|most| f64::from((cost << COST_SHIFT) + least) > most) {
            return;
        }
        edges.predict(mode, &mut prediction.luma);
        let chroma_mode = self.predict_chroma(current, &mut prediction.chroma);

        let trial = &mut *self.trial;
        let with = (&self.costs, &current.counts);
        self.residual.chroma(&source.chroma, &prediction.chroma, true, with, &mut trial.chroma);
        if weigh(self.lambda, trial.chroma.error, trial.chroma.bits) >= self.best.cost {
            // Whatever becomes of the luma, it will not be the best.
            return;
        }
        let chroma = trial.chroma.clone();
        self.residual.intra_luma(&source.luma, &prediction.luma, with, &mut trial.luma);
        trial.header = Header::new(Kind::Intra16x16(mode));
        trial.header.chroma_mode = chroma_mode;
        let cost = self.compare(current);
        if cost as f64 > self.best.cost as f64 * self.tools.intra_4x4_margin {
            return;
        }
        if self.rules.wide_allowed {
            self.trial.chroma = chroma.clone();
            self.trial.header = Header::new(Kind::Intra8x8);
            self.trial.header.chroma_mode = chroma_mode;
            let mut wide = u64::MAX;
            if self.code_8x8(current) {
                wide = self.compare(current);
            }
            // Where 8x8 blocks do much better than one prediction for all, 4x4
            // blocks hardly ever do better still. In a B picture they seldom
            // do where 8x8 blocks don't.
            let enough = match wide == self.best.cost {
                true => (wide as f64) < cost as f64 * self.tools.wide_is_enough,
                false => self.io.picture == PictureType::B && self.tools.wide_is_enough > 0.0,
            };
            if enough {
                return;
            }
        }
        self.trial.chroma = chroma;
        self.trial.header = Header::new(Kind::Intra4x4);
        self.trial.header.chroma_mode = chroma_mode;
        if self.code_4x4(current) {
            self.compare(current);
        }
    }

    /// Finds the best intra prediction for chroma, writes it to `out` and
    /// returns its mode.
    fn predict_chroma(&self, current: &Current<'_>, out: &mut [[u8; 64]; 2]) -> u8 {
        let source = &current.source.chroma;
        let read = |plane| Edges::<8>::read(plane, current.x * 8, current.line * 8);
        let edges = self.row.strip.chroma.each_ref().map(read);
        let mut best = (u32::MAX, 0);
        for mode in (0..4).filter(|&mode| edges[0].allows(mode)) {
            let mut cost = self.price * self.choices.chroma_modes[usize::from(mode)] / BIT;
            for ((edges, out), source) in edges.iter().zip(&mut *out).zip(source) {
                edges.predict(mode, out);
                cost += satd::<8>(Block::new(source, 8), Block::new(out, 8), 8) << COST_SHIFT;
            }
            best = best.min((cost, mode));
        }
        for (edges, out) in edges.iter().zip(out) {
            edges.predict(best.1, out);
        }
        best.1
    }
}

/// How to predict a macroblock whose quarters have one vector each.
fn largest_parts(moves: &[Moves; 2]) -> Shape {
    match moves.iter().all(Moves::is_uniform) {
        true => Shape::Whole,
        false => Shape::Quarters([Split::Whole; 4]),
    }
}

/// The mode without a direction, for luma and for chroma, spec tables 7-11 and
/// 7-16.
const DC: u8 = 2;
const DC_CHROMA: u8 = 0;

/// About what the header of an intra macroblock takes in a P picture.
const INTRA_BITS: u32 = 7;
