//! Vorbis streams made by hand, or rather by dice: setups with everything that
//! the format has and that encoders don't use any more, and packets of random
//! bits. Any bits can be decoded.

#![allow(dead_code)] // Not every test file uses all of it.

use std::f64::consts::PI;

use lite_encoder::codec::vorbis::join_headers;
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::OggMuxer;

/// A generator of numbers that look random, the same for each seed.
pub struct Dice(u64);

impl Dice {
    pub fn new(seed: u64) -> Self {
        Dice(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    /// From 0 to `limit` - 1.
    pub fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as usize % limit
    }

    pub fn from(&mut self, range: std::ops::RangeInclusive<usize>) -> usize {
        range.start() + self.below(range.end() - range.start() + 1)
    }

    /// True in one of `n` cases.
    pub fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }
}

/// Puts numbers together the way Vorbis does, the lowest bit first.
#[derive(Default)]
pub struct Bits {
    pub bytes: Vec<u8>,
    used: usize,
}

impl Bits {
    pub fn put(&mut self, value: usize, count: usize) -> &mut Self {
        for n in 0..count {
            if self.used.is_multiple_of(8) {
                self.bytes.push(0);
            }
            *self.bytes.last_mut().unwrap() |= ((value >> n & 1) as u8) << (self.used % 8);
            self.used += 1;
        }
        self
    }
}

/// How many bits `value` takes: the specification's `ilog`.
fn bit_length(value: usize) -> usize {
    (usize::BITS - value.leading_zeros()) as usize
}

/// The specification's 32-bit floats: a mantissa of 21 bits.
fn float(mantissa: i32, exponent: i32) -> usize {
    let sign = usize::from(mantissa < 0) << 31;
    sign | ((exponent + 788) as usize) << 21 | mantissa.unsigned_abs() as usize
}

struct Book {
    dimensions: usize,
    has_values: bool,
    /// How many classes of parts its codewords can tell, all of them in use.
    classes: usize,
}

/// Codeword lengths that use up all codewords, for `count` entries.
fn lengths(dice: &mut Dice, count: usize) -> Vec<usize> {
    let mut lengths = vec![0];
    while lengths.len() < count {
        // Mostly the shortest, or some words would get far too long.
        let mut place = dice.below(lengths.len());
        if lengths[place] > 14 {
            place = (0..lengths.len()).min_by_key(|&i| lengths[i]).unwrap();
        }
        lengths[place] += 1;
        lengths.insert(place, lengths[place]);
    }
    if count == 1 {
        lengths[0] = 1;
    }
    lengths
}

fn put_book(bits: &mut Bits, dice: &mut Dice, dimensions: usize, used: usize, kind: usize) -> Book {
    let mut lengths = if kind == ANGLES { vec![4; 16] } else { lengths(dice, used) };
    let is_ordered = dice.one_in(4);
    let is_sparse = !is_ordered && kind != ANGLES && dice.one_in(3);
    if is_ordered {
        lengths.sort();
    }
    if is_sparse {
        for _ in 0..dice.from(1..=5) {
            lengths.insert(dice.below(lengths.len() + 1), 0);
        }
    }
    let entries = lengths.len();
    bits.put(0x564342, 24).put(dimensions, 16).put(entries, 24).put(is_ordered.into(), 1);
    if is_ordered {
        bits.put(lengths[0] - 1, 5);
        let mut done = 0;
        for length in lengths[0]..=lengths[entries - 1] {
            let count = lengths.iter().filter(|&&other| other == length).count();
            bits.put(count, bit_length(entries - done));
            done += count;
        }
    } else {
        bits.put(is_sparse.into(), 1);
        for length in lengths {
            if is_sparse {
                bits.put(usize::from(length > 0), 1);
            }
            if length > 0 {
                bits.put(length - 1, 5);
            }
        }
    }
    bits.put(kind.min(2), 4);
    if kind > 0 {
        let count = match kind {
            // Every value has as many factors as fit.
            1 => (1..).take_while(|n: &usize| n.pow(dimensions as u32) <= entries).last().unwrap(),
            _ => entries * dimensions,
        };
        let width = if kind == ANGLES { 2 } else { dice.from(2..=6) };
        let [lowest, step] = match kind {
            // From 85 to 101 % of an even step.
            ANGLES => [0.85, 0.85 / 16.0].map(|part| {
                float((part * PI / (ORDER as f64 + 1.0) * 65536.0) as i32, -16)
            }),
            _ => [float(-1 << (width - 1), -2), float(1, -2)],
        };
        bits.put(lowest, 32).put(step, 32);
        // Whether each value adds to the one before.
        bits.put(width - 1, 4).put((kind == ANGLES || dice.one_in(3)).into(), 1);
        for _ in 0..count {
            bits.put(dice.below(1 << width), width);
        }
    }
    Book { dimensions, has_values: kind > 0, classes: 0 }
}

/// The kind of a codebook for the angles that describe a curve in floors of
/// type 0: they grow all the time, with much the same steps. Others give curves
/// that go to places where no two decoders agree. It has a list of values, and
/// all its codewords have 4 bits.
const ANGLES: usize = 3;

/// How many angles a floor of type 0 has.
const ORDER: usize = 11;

/// The first codebooks, which tell the classes of the parts of residues.
const CLASS_BOOKS: usize = 3;

/// A floor of type 0. Its codebooks are all the same one, for angles.
struct Curve {
    amplitude_bits: usize,
    books: usize,
    words: usize,
}

impl Curve {
    fn put_setup(bits: &mut Bits, dice: &mut Dice, angles: &Book) -> Self {
        let curve = Curve {
            amplitude_bits: dice.from(4..=8),
            books: dice.from(1..=3),
            words: ORDER.div_ceil(angles.dimensions),
        };
        bits.put(0, 16).put(ORDER, 8).put(44_100, 16).put(dice.from(40..=256), 16);
        bits.put(curve.amplitude_bits, 6).put(dice.from(30..=60), 8).put(curve.books - 1, 4);
        for _ in 0..curve.books {
            bits.put(CLASS_BOOKS, 8);
        }
        curve
    }

    /// One channel's part of a packet. This one can't be random, for not every
    /// number is that of a codebook.
    fn put(&self, bits: &mut Bits, dice: &mut Dice) {
        let amplitude = dice.below(1 << self.amplitude_bits);
        bits.put(amplitude, self.amplitude_bits);
        if amplitude > 0 {
            bits.put(dice.below(self.books), bit_length(self.books));
            for _ in 0..self.words {
                bits.put(dice.below(16), 4);
            }
        }
    }
}

/// A floor of type 1.
fn put_floor_1(bits: &mut Bits, dice: &mut Dice, books: usize, lines: usize) {
    let classes = dice.from(1..=4);
    // At most 8 points each, and all of them in different places.
    let most = 7.min(lines / 9);
    let parts: Vec<usize> = (0..dice.from(0..=most)).map(|_| dice.below(classes)).collect();
    bits.put(1, 16).put(parts.len(), 5);
    for &class in &parts {
        bits.put(class, 4);
    }
    let sizes: Vec<usize> = (0..classes).map(|_| dice.from(1..=8)).collect();
    for size in &sizes[..parts.iter().max().map_or(0, |most| most + 1)] {
        let depth = dice.below(4);
        bits.put(size - 1, 3).put(depth, 2);
        if depth > 0 {
            bits.put(dice.below(books), 8);
        }
        for _ in 0..1 << depth {
            // 0 stands for no book.
            bits.put(if dice.one_in(4) { 0 } else { dice.below(books) + 1 }, 8);
        }
    }
    let width = bit_length(lines - 1);
    // With 3 the first two values, 7 random bits each, could be too large.
    bits.put([0, 1, 3][dice.below(3)], 2).put(width, 4);
    let mut taken = vec![0];
    for _ in 0..parts.iter().map(|&class| sizes[class]).sum() {
        let place = loop {
            let place = dice.below(1 << width);
            if !taken.contains(&place) {
                break place;
            }
        };
        taken.push(place);
        bits.put(place, width);
    }
}

/// The floors below this number are of type 1.
const LINE_FLOORS: usize = 4;

/// The residues below this number are of type 0 or 1.
const PLAIN_RESIDUES: usize = 4;

fn put_residue(bits: &mut Bits, dice: &mut Dice, books: &[Book], lines: usize, channels: usize) {
    let kind = if channels > 0 { 2 } else { dice.below(2) };
    // For type 2, all channels take turns in one vector. The parts begin and
    // end with whole turns, for libvorbis can't read any others.
    let turn = channels.max(1);
    let lines = lines * turn;
    let part = [8, 16, 24, 32][dice.below(4)] * turn;
    let begin = dice.below(lines / 4) / turn * turn;
    let class_book = dice.below(CLASS_BOOKS);
    let classes = books[class_book].classes;
    bits.put(kind, 16).put(begin, 24).put(dice.from(begin..=lines), 24).put(part - 1, 24);
    bits.put(classes - 1, 6).put(class_book, 8);
    let uses: Vec<usize> = (0..classes).map(|_| dice.below(256) & dice.below(256)).collect();
    for used in &uses {
        bits.put(used & 7, 3).put(usize::from(used >> 3 > 0), 1);
        if used >> 3 > 0 {
            bits.put(used >> 3, 5);
        }
    }
    let fitting: Vec<usize> = (0..books.len())
        .filter(|&n| books[n].has_values && part.is_multiple_of(books[n].dimensions))
        .collect();
    for _ in 0..uses.iter().map(|used| used.count_ones()).sum() {
        bits.put(fitting[dice.below(fitting.len())], 8);
    }
}

/// A made stream: its setup data and its packets.
pub struct Made {
    pub track: Track,
    pub packets: Vec<Vec<u8>>,
}

pub fn made(seed: u64, count: usize) -> Made {
    let dice = &mut Dice::new(seed);
    let channels = dice.from(1..=8);
    let short = dice.from(6..=10);
    let long = dice.from(short..=short.max(11));
    let rate = 44_100;

    let mut first = Bits::default();
    for byte in b"\x01vorbis" {
        first.put(usize::from(*byte), 8);
    }
    first.put(0, 32).put(channels, 8).put(rate, 32).put(0, 32).put(0, 32).put(0, 32);
    first.put(short, 4).put(long, 4).put(1, 1);
    let comments = b"\x03vorbis\x04\0\0\0dice\0\0\0\0\x01".to_vec();

    let mut setup = Bits::default();
    for byte in b"\x05vorbis" {
        setup.put(usize::from(*byte), 8);
    }
    let mut books = Vec::new();
    let number = CLASS_BOOKS + dice.from(5..=10);
    setup.put(number - 1, 8);
    for n in 0..number {
        if n < CLASS_BOOKS {
            let (dimensions, classes) = (dice.from(1..=2), dice.from(1..=7));
            let used = classes.pow(dimensions as u32);
            books.push(put_book(&mut setup, dice, dimensions, used, 0));
            books[n].classes = classes;
            continue;
        }
        // The first of the others is for floors of type 0, and the next two are
        // of use for all parts of residues.
        let n = n - CLASS_BOOKS;
        if n == 0 {
            let dimensions = dice.from(1..=8);
            books.push(put_book(&mut setup, dice, dimensions, 16, ANGLES));
            books[CLASS_BOOKS].has_values = false;
            continue;
        }
        let n = n - 1;
        let kind = if n < 2 { n + 1 } else { dice.below(3) };
        let dimensions = if n < 2 { 1 << dice.below(3) } else { [1, 2, 3, 4, 8][dice.below(5)] };
        // A floor can't have a value above 63 in all cases.
        let used = if dice.one_in(9) && n > 0 { 1 } else { dice.from(2..=59) };
        books.push(put_book(&mut setup, dice, dimensions, used, kind));
    }
    setup.put(0, 6).put(0, 16);
    // A floor and a residue only fit one size of blocks.
    let lines_of = |n: usize| 1 << (if n.is_multiple_of(2) { short } else { long } - 1);
    let floors = 6;
    setup.put(floors - 1, 6);
    for n in 0..LINE_FLOORS {
        put_floor_1(&mut setup, dice, books.len(), lines_of(n));
    }
    let curves: Vec<Curve> = (LINE_FLOORS..floors)
        .map(|_| Curve::put_setup(&mut setup, dice, &books[CLASS_BOOKS]))
        .collect();
    let residues = PLAIN_RESIDUES + 2;
    setup.put(residues - 1, 6);
    for n in 0..residues {
        let in_turns = if n < PLAIN_RESIDUES { 0 } else { channels };
        put_residue(&mut setup, dice, &books, lines_of(n), in_turns);
    }
    // For each mode, if its blocks are long and if its floors are of type 0.
    let modes: Vec<(bool, bool)> =
        (0..dice.from(1..=5)).map(|n| (n == 1 || dice.one_in(2), dice.one_in(3))).collect();
    setup.put(modes.len() - 1, 6);
    for &(is_long, has_curves) in &modes {
        setup.put(0, 16);
        let groups = dice.from(1..=channels.min(4));
        setup.put(usize::from(groups > 1), 1);
        if groups > 1 {
            setup.put(groups - 1, 4);
        }
        let couplings = if channels > 1 { dice.below(4) } else { 0 };
        setup.put(usize::from(couplings > 0), 1);
        if couplings > 0 {
            setup.put(couplings - 1, 8);
            for _ in 0..couplings {
                let magnitude = dice.below(channels);
                let angle = (magnitude + dice.from(1..=channels - 1)) % channels;
                let width = bit_length(channels - 1);
                setup.put(magnitude, width).put(angle, width);
            }
        }
        setup.put(0, 2);
        if groups > 1 {
            for _ in 0..channels {
                setup.put(dice.below(groups), 4);
            }
        }
        for _ in 0..groups {
            // Type 2 is for all channels together.
            let choices = if groups > 1 { PLAIN_RESIDUES } else { residues };
            let residue = 2 * dice.below(choices / 2);
            let floor = if has_curves { LINE_FLOORS } else { 2 * dice.below(LINE_FLOORS / 2) };
            let of_size = usize::from(is_long);
            setup.put(0, 8).put(floor + of_size, 8).put(residue + of_size, 8);
        }
    }
    setup.put(modes.len() - 1, 6);
    for (n, &(is_long, _)) in modes.iter().enumerate() {
        setup.put(is_long.into(), 1).put(0, 32).put(n, 8);
    }
    setup.put(1, 1);

    let choices: Vec<usize> = (0..count + 2).map(|_| dice.below(modes.len())).collect();
    let packets = (1..=count)
        .map(|n| {
            let mut bits = Bits::default();
            bits.put(0, 1).put(choices[n], bit_length(modes.len() - 1));
            let (is_long, has_curves) = modes[choices[n]];
            if is_long {
                bits.put(modes[choices[n - 1]].0.into(), 1);
                bits.put(modes[choices[n + 1]].0.into(), 1);
            }
            if has_curves {
                for _ in 0..channels {
                    curves[usize::from(is_long)].put(&mut bits, dice);
                }
            }
            for _ in 0..dice.from(4..=300) {
                bits.put(dice.below(256), 8);
            }
            bits.bytes
        })
        .collect();
    Made {
        track: Track {
            id: TrackId(1),
            codec: Codec::Vorbis,
            kind: TrackKind::Audio { sample_rate: rate as u32, channels: channels as u8 },
            extra_data: join_headers([&first.bytes, &comments, &setup.bytes]),
        },
        packets,
    }
}

/// The stream as an Ogg file.
pub fn made_file(seed: u64, count: usize) -> Vec<u8> {
    let made = made(seed, count);
    let mut out = Vec::new();
    let mut muxer = OggMuxer::new(&mut out, vec![made.track]).unwrap();
    for data in made.packets {
        let pts = std::time::Duration::ZERO;
        let data = data.into();
        muxer.write_packet(&Packet { track: TrackId(1), pts, keyframe: true, data }).unwrap();
    }
    muxer.finalize().unwrap();
    out
}
