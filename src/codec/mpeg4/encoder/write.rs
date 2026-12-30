//! The second pass: writing the macroblocks of a band.
//!
//! Vectors and some levels are coded as differences from those around them, and
//! only now is it known what those in the band above have become.

use super::band::{Band, Coded, Kind};
use super::codes::{
    Event, Writer, INTRA_EVENTS, INTRA_LENGTHS, LUMA_PATTERNS, OTHER_EVENTS, TYPES_I, TYPES_P,
};
use super::shot::Shot;
use crate::codec::mpeg2::dct::Coefficients;
use crate::codec::mpeg4::header::PictureKind;
use crate::codec::mpeg4::intra::{Around as IntraAround, Rules as IntraRules};
use crate::codec::mpeg4::macroblock::Around;
use crate::codec::mpeg4::motion::Vector;
use crate::codec::mpeg4::picture::{Mode, Motion};
use crate::codec::mpeg4::tables::{dc_scale, kind, SCANS};

/// Writes the band whose first row is `row`. `above` is the band before it.
pub fn write(shot: &Shot, row: usize, above: Option<&Band>, band: &Band) -> Writer {
    let across = shot.size.0;
    let mut around = IntraAround::new(across);
    let first_row = above.map_or(0, |above| above.coded.len() - across);
    if let Some(above) = above {
        let rules = IntraRules::new(None, shot.opening.scale, false, false);
        for (x, coded) in above.coded[first_row..].iter().enumerate() {
            if coded.kind == Kind::Intra {
                let number = (row - 1) * across + x;
                around.start(number, x, 0);
                for (block, levels) in above.levels[coded.at as usize].iter().enumerate() {
                    rules.keep(&mut around, block, levels);
                }
                around.finish(number, shot.opening.scale);
            }
        }
    }
    // The vectors of the row above and of this one, or nothing in a B picture.
    let mut motion = Vec::with_capacity(across + band.motion().len());
    match above {
        Some(above) => motion.extend_from_slice(&above.motion()[above.motion().len().saturating_sub(across)..]),
        None => motion.resize(across, Motion::default()),
    }
    motion.extend_from_slice(band.motion());
    let mut writing = Writing {
        shot,
        band,
        out: Writer::default(),
        around,
        motion,
        near: [[0; 2]; 2],
        trials: Default::default(),
    };
    for (i, coded) in band.coded.iter().enumerate() {
        let x = i % across;
        let place = Place { x, number: row * across + i, local: across + i, first: if row == 0 { across } else { 0 } };
        match shot.opening.kind {
            PictureKind::Intra => writing.intra(coded, &place),
            PictureKind::Bidirectional => writing.bidirectional(coded, &place),
            _ => writing.predicted(coded, &place),
        }
    }
    writing.out
}

/// Which macroblock it is.
struct Place {
    x: usize,
    number: usize,
    /// Its place in [`Writing::motion`], and the first one there that counts.
    local: usize,
    first: usize,
}

struct Writing<'a> {
    shot: &'a Shot,
    band: &'a Band,
    out: Writer,
    around: IntraAround,
    motion: Vec<Motion>,
    /// The last vectors in each direction, in a B picture.
    near: [Vector; 2],
    /// An intra macroblock without and with prediction.
    trials: [Trial; 2],
}

impl Writing<'_> {
    fn predicted(&mut self, coded: &Coded, place: &Place) {
        self.out.flag(coded.kind == Kind::Skipped);
        let kind = match coded.kind {
            Kind::Skipped => return,
            Kind::Intra => return self.intra(coded, place),
            Kind::Four => kind::INTER_FOUR,
            _ => kind::INTER,
        };
        self.out.code(TYPES_P[usize::from(kind << 2 | coded.pattern & 3)]);
        // The pattern of luma is the other way round if it is not intra.
        self.out.code(LUMA_PATTERNS[usize::from(!coded.pattern >> 2 & 15)]);
        let motion = self.motion[place.local];
        let count = if motion.mode == Mode::Four { 4 } else { 1 };
        for block in 0..count {
            let around = Around {
                motion: &self.motion,
                number: place.local,
                x: place.x,
                across: self.shot.size.0,
                first: place.first,
            };
            let near = around.predicted(block, &motion.vectors);
            self.vector(motion.vectors[block], near, 0);
        }
        self.events(coded);
    }

    fn vector(&mut self, vector: Vector, near: Vector, direction: usize) {
        for (part, near) in vector.into_iter().zip(near) {
            let f_code = self.shot.opening.f_code[direction];
            self.out.motion(i32::from(part) - i32::from(near), f_code);
        }
    }

    /// The levels of all blocks that have any.
    fn events(&mut self, coded: &Coded) {
        let mut left = coded.pattern.count_ones();
        for &event in &self.band.events[coded.at as usize..] {
            if left == 0 {
                break;
            }
            self.out.event(&OTHER_EVENTS, event);
            left -= u32::from(event.is_last());
        }
    }

    fn bidirectional(&mut self, coded: &Coded, place: &Place) {
        if place.x == 0 {
            self.near = Default::default();
        }
        let is_there = |after: &super::shot::Anchor| after.motion[place.number].mode == Mode::Skipped;
        if self.shot.after.as_deref().is_some_and(is_there) {
            // Then this one is skipped as well, and nothing says so.
            debug_assert_eq!(coded.kind, Kind::Skipped);
            return;
        }
        if coded.kind == Kind::Direct && coded.pattern == 0 {
            return self.out.flag(true);
        }
        self.out.put(u32::from(coded.pattern == 0), 2);
        let (length, directions) = match coded.kind {
            Kind::Direct => (1, [false, false]),
            Kind::Both => (2, [true, true]),
            Kind::Backward => (3, [false, true]),
            _ => (4, [true, false]),
        };
        self.out.put(1, length);
        if coded.pattern != 0 {
            self.out.put(coded.pattern.into(), 6);
            if coded.kind != Kind::Direct {
                // The scale stays as it is.
                self.out.flag(false);
            }
        }
        if coded.kind == Kind::Direct {
            self.vector([0; 2], [0; 2], 0);
        }
        for (direction, is_there) in directions.into_iter().enumerate() {
            if is_there {
                let vector = coded.vectors[direction];
                self.vector(vector, self.near[direction], direction);
                self.near[direction] = vector;
            }
        }
        self.events(coded);
    }

    fn intra(&mut self, coded: &Coded, place: &Place) {
        let scale = self.shot.opening.scale;
        let rules = IntraRules::new(None, scale, false, false);
        let all = &self.band.levels[coded.at as usize];
        self.around.start(place.number, place.x, 0);
        let [plain, predicted] = &mut self.trials;
        plain.begin();
        predicted.begin();
        let mut differences = [0; 6];
        let mut can_predict = true;
        for (block, levels) in all.iter().enumerate() {
            let (is_from_above, _) = self.around.nearest(block);
            let mut rest = *levels;
            self.around.for_each_predicted(block, is_from_above, scale, |at, level| {
                rest[at] = (i32::from(rest[at]) - level) as i16;
            });
            // Without other levels, decoders may round a sample that is halfway
            // between two one way if none are sent, and the other way if some are
            // that only undo the prediction. The first pass did not know of those.
            let dc = i32::from(levels[0]) * dc_scale(scale)[usize::from(block > 3)];
            if dc % 8 == 4 && levels[1..] == [0; 63] && rest[1..] != [0; 63] {
                can_predict = false;
            }
            differences[block] = rules.keep(&mut self.around, block, levels);
            plain.add(block, levels, &ZIGZAG);
            predicted.add(block, &rest, if is_from_above { &HORIZONTAL } else { &VERTICAL });
        }
        self.around.finish(place.number, scale);
        let has_prediction = can_predict && predicted.bits() < plain.bits();
        let trial = if has_prediction { predicted } else { plain };
        let chroma = trial.pattern & 3;
        if self.shot.opening.kind == PictureKind::Intra {
            self.out.code(TYPES_I[usize::from(kind::INTRA << 2 | chroma)]);
        } else {
            self.out.code(TYPES_P[usize::from(kind::INTRA << 2 | chroma)]);
        }
        self.out.flag(has_prediction);
        self.out.code(LUMA_PATTERNS[usize::from(trial.pattern >> 2)]);
        let mut events = trial.events.iter();
        for (block, difference) in differences.into_iter().enumerate() {
            self.out.dc(difference, block > 3);
            if trial.pattern >> (5 - block) & 1 != 0 {
                for &event in events.by_ref() {
                    self.out.event(&INTRA_EVENTS, event);
                    if event.is_last() {
                        break;
                    }
                }
            }
        }
    }
}

/// The order that the levels of a block are sent in.
struct Order {
    places: &'static [u8; 64],
    /// The number of each level by its bit from [`which`].
    numbers: [u8; 64],
}

static ZIGZAG: Order = Order::new(&SCANS.zigzag);
static HORIZONTAL: Order = Order::new(&SCANS.horizontal);
static VERTICAL: Order = Order::new(&SCANS.vertical);

impl Order {
    const fn new(places: &'static [u8; 64]) -> Self {
        let mut numbers = [0; 64];
        let mut i = 0;
        while i < 64 {
            let place = places[i] as usize;
            numbers[8 * (place % 8) + place / 8] = i as u8;
            i += 1;
        }
        Self { places, numbers }
    }
}

/// Which levels are not 0: bit `8 * i + j` is for the one at `8 * j + i`.
#[inline(always)]
fn which(levels: &Coefficients) -> u64 {
    let mut bits = [0i16; 8];
    for (j, line) in levels.as_chunks::<8>().0.iter().enumerate() {
        for i in 0..8 {
            bits[i] |= if line[i] != 0 { 1 << j } else { 0 };
        }
    }
    u64::from_le_bytes(bits.map(|bits| bits as u8))
}

/// The levels of an intra macroblock, coded one way.
#[derive(Default)]
struct Trial {
    events: Vec<Event>,
    pattern: u8,
    /// How many bits the events take.
    length: u32,
}

impl Trial {
    fn begin(&mut self) {
        self.events.clear();
        (self.pattern, self.length) = (0, 0);
    }

    /// Adds the levels of a block but for the DC.
    #[inline(always)]
    fn add(&mut self, block: usize, levels: &Coefficients, order: &Order) {
        let mut left = which(levels) & !1;
        if left == 0 {
            return;
        }
        let mut numbers = 0u64;
        while left != 0 {
            numbers |= 1 << order.numbers[left.trailing_zeros() as usize];
            left &= left - 1;
        }
        let mut next = 1;
        while numbers != 0 {
            let number = numbers.trailing_zeros() as usize;
            numbers &= numbers - 1;
            let (is_last, run) = (numbers == 0, number - next);
            let level = levels[usize::from(order.places[number])];
            self.events.push(Event::new(is_last, run, level.into()));
            let size = usize::from(level.unsigned_abs()).min(63);
            self.length += u32::from(INTRA_LENGTHS[run & 63][size][usize::from(is_last)]);
            next = number + 1;
        }
        self.pattern |= 32 >> block;
    }

    fn bits(&self) -> u32 {
        self.length + LUMA_PATTERNS[usize::from(self.pattern >> 2)].length()
    }
}
