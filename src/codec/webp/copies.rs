//! Finding what a picture repeats, and choosing between copies, colours of the
//! cache and single pixels by the bits that each takes.

use super::encode::class_of;
use super::groups::{Counts, FIRST_CACHED, FIRST_LENGTH};
use super::lossless::{cache_place, NEAR, NEAR_PLACES};
use crate::codec::deflate::Effort;

/// A copy is never longer (section 3.6.2.2).
pub const MOST_LENGTH: usize = 4096;
/// Nor from further away: 40 classes of distances go up to 2^20.
const MOST_DISTANCE: usize = (1 << 20) - NEAR;

/// The largest cache that is tried, in bits. One of 11 bits hardly ever pays for
/// its longer codes.
const MOST_CACHE_BITS: u32 = 10;

/// How many pixels are dealt with at once. This bounds the memory.
const PIECE: usize = 1 << 18;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Token {
    Pixel(u32),
    /// The colour at this place in the cache.
    Cached(u16),
    /// `code` stands for the distance.
    Copy { length: u32, code: u32 },
}

/// A picture as tokens.
pub struct Found {
    pub tokens: Vec<Token>,
    /// 0 without a cache.
    pub cache_bits: u32,
}

/// The codes of distances: those of places close by are short.
struct Distances {
    /// For each distance up to a few rows, its code if it has a short one.
    near: Vec<u8>,
}

impl Distances {
    fn new(width: usize) -> Self {
        let mut near = vec![0; 7 * width + 9];
        for (&(left, up), code) in NEAR_PLACES.iter().zip(1..) {
            let distance = isize::from(up) * width as isize + isize::from(left);
            // In narrow pictures more than one place has the same distance.
            if let Some(place @ 0) = near.get_mut(distance.max(1) as usize) {
                *place = code;
            }
        }
        Distances { near }
    }

    #[inline(always)]
    fn code(&self, distance: usize) -> u32 {
        match self.near.get(distance) {
            Some(&code) if code > 0 => code.into(),
            _ => (distance + NEAR) as u32,
        }
    }
}

/// How hard to look.
struct Search {
    /// Earlier places to try for each pixel.
    chain: u32,
    /// A copy this long is good enough.
    nice: u32,
    /// How often the choice is made again, with what the last one taught.
    rounds: u32,
}

impl Search {
    fn new(effort: Effort) -> Self {
        match effort {
            Effort::Fast => Search { chain: 8, nice: 32, rounds: 1 },
            Effort::Normal => Search { chain: 40, nice: 128, rounds: 2 },
            Effort::Slow => Search { chain: 400, nice: 1024, rounds: 3 },
        }
    }
}

/// The longest copy from each pixel of a piece on.
#[derive(Clone, Copy, Default)]
struct Copy {
    length: u32,
    distance: u32,
}

/// Finds copies. Pixels with the same hash of themselves and the next two form a
/// chain, the latest first.
struct Finder<'a> {
    pixels: &'a [u32],
    width: usize,
    latest: Vec<u32>,
    /// The one before with the same hash, plus 1.
    before: Vec<u32>,
    shift: u32,
}

impl<'a> Finder<'a> {
    fn new(pixels: &'a [u32], width: usize) -> Self {
        let bits = (usize::BITS - pixels.len().leading_zeros()).clamp(8, 20);
        Finder {
            pixels,
            width,
            latest: vec![0; 1 << bits],
            before: vec![0; pixels.len()],
            shift: 64 - bits,
        }
    }

    fn hash(&self, at: usize) -> Option<usize> {
        let &[a, b, c] = self.pixels[at..].first_chunk()?;
        let two = u64::from(a) << 32 | u64::from(b);
        // Both are odd numbers without a pattern, the first near 2^64 divided by the
        // golden ratio.
        let sum = two.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(c).wrapping_mul(0xd6e8_feb8_6659_fd93);
        Some((sum.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> self.shift) as usize)
    }

    /// How long the pixels from `at` on are those from `from` on.
    #[inline(always)]
    fn length(&self, from: usize, at: usize, end: usize) -> usize {
        let here = &self.pixels[at..end.min(at + MOST_LENGTH)];
        let there = &self.pixels[from..from + here.len()];
        let mut length = 0;
        for (a, b) in here.as_chunks::<8>().0.iter().zip(there.as_chunks::<8>().0) {
            if a != b {
                break;
            }
            length += 8;
        }
        length + here[length..].iter().zip(&there[length..]).take_while(|(a, b)| a == b).count()
    }

    /// Add the longest copies for the pixels from `start` to before `end`.
    fn find(&mut self, start: usize, end: usize, search: &Search, found: &mut Vec<Copy>) {
        let mut last = Copy::default();
        for at in start..end {
            // One pixel later it is one shorter.
            let mut best = Copy { length: last.length.saturating_sub(1), ..last };
            let hash = self.hash(at);
            let first = hash.map_or(0, |hash| self.latest[hash]);
            if best.length < search.nice {
                // Those around it, whose distances have the shortest codes.
                for distance in [self.width, 1, self.width + 1, self.width - 1] {
                    if at >= distance && distance > 0 && self.pixels[at - distance] == self.pixels[at] {
                        let length = self.length(at - distance, at, end) as u32;
                        if length > best.length {
                            best = Copy { length, distance: distance as u32 };
                        }
                    }
                }
                let mut other = first;
                let mut left = search.chain;
                while other > 0 && left > 0 && best.length < search.nice {
                    let from = other as usize - 1;
                    if at - from > MOST_DISTANCE {
                        break;
                    }
                    let wanted = at + best.length as usize;
                    if wanted < end && self.pixels[from + best.length as usize] == self.pixels[wanted] {
                        let length = self.length(from, at, end) as u32;
                        if length > best.length {
                            best = Copy { length, distance: (at - from) as u32 };
                        }
                    }
                    other = self.before[from];
                    left -= 1;
                }
            }
            if let Some(hash) = hash {
                self.before[at] = first;
                self.latest[hash] = at as u32 + 1;
            }
            found.push(best);
            last = best;
        }
    }
}

/// Bits that each symbol takes, about.
struct Prices {
    symbols: Vec<f32>,
    starts: [usize; 5],
}

impl Prices {
    fn new(counts: &Counts) -> Self {
        Prices { symbols: counts.prices(), starts: counts.starts() }
    }

    #[inline(always)]
    fn pixel(&self, pixel: u32) -> f32 {
        let [green, red, blue, alpha, _] = self.starts;
        self.symbols[green + (pixel >> 8 & 0xff) as usize]
            + self.symbols[red + (pixel >> 16 & 0xff) as usize]
            + self.symbols[blue + (pixel & 0xff) as usize]
            + self.symbols[alpha + (pixel >> 24) as usize]
    }

    fn length(&self, length: u32) -> f32 {
        let (class, _, bits) = class_of(length);
        self.symbols[FIRST_LENGTH + class as usize] + bits as f32
    }

    #[inline(always)]
    fn distance(&self, code: u32) -> f32 {
        let (class, _, bits) = class_of(code);
        self.symbols[self.starts[4] + class as usize] + bits as f32
    }
}

/// The largest length of each class.
const CLASS_ENDS: [u32; 24] = {
    let mut ends = [0; 24];
    let mut class = 0;
    while class < 24 {
        ends[class] = if class < 4 {
            class as u32 + 1
        } else {
            let bits = (class as u32 - 2) >> 1;
            ((2 + (class as u32 & 1)) << bits) + (1 << bits)
        };
        class += 1;
    }
    ends
};

/// A cache of colours while it is being filled. What is in it depends on the
/// pixels alone, not on how they are written.
struct Cache {
    colours: Vec<u32>,
    shift: u32,
}

impl Cache {
    fn new(bits: u32) -> Self {
        Cache { colours: vec![0; 1 << bits], shift: 32 - bits }
    }

    /// The place of a colour if it is there. It is afterwards.
    #[inline(always)]
    fn see(&mut self, pixel: u32) -> Option<u16> {
        let place = cache_place(pixel, self.shift);
        let is_there = self.colours[place] == pixel;
        self.colours[place] = pixel;
        is_there.then_some(place as u16)
    }
}

/// Choose tokens for all pixels.
pub fn find(pixels: &[u32], width: usize, is_main: bool, effort: Effort) -> Found {
    let search = Search::new(effort);
    let distances = Distances::new(width);
    let mut finder = Finder::new(pixels, width);
    let mut longest = Vec::with_capacity(pixels.len());
    for start in (0..pixels.len()).step_by(PIECE) {
        finder.find(start, (start + PIECE).min(pixels.len()), &search, &mut longest);
    }
    drop(finder);

    // A first choice, by simple rules, tells what the symbols cost.
    let first = greedy(pixels, &longest, &distances);
    let cache_bits = if is_main { best_cache(pixels, &first) } else { 0 };
    let mut counts = Counts::new(cache_bits);
    let mut tokens = Vec::new();
    let mut hits = Vec::new();
    if cache_bits > 0 {
        let mut cache = Cache::new(cache_bits);
        hits.extend(pixels.iter().map(|&pixel| cache.see(pixel)));
    }
    let mut at = 0;
    for token in first {
        let token = match token {
            Token::Pixel(_) => match hits.get(at) {
                Some(&Some(place)) => Token::Cached(place),
                _ => token,
            },
            _ => token,
        };
        at += token_length(&token);
        counts.see(&token);
        tokens.push(token);
    }
    let mut memory = Memory::default();
    for _ in 0..search.rounds {
        let prices = Prices::new(&counts);
        counts = Counts::new(cache_bits);
        tokens.clear();
        for start in (0..pixels.len()).step_by(PIECE) {
            let end = (start + PIECE).min(pixels.len());
            let hits = hits.get(start..end).unwrap_or(&[]);
            let piece = Piece { pixels: &pixels[start..end], hits, longest: &longest[start..end], width };
            cheapest(piece, &distances, &prices, &mut memory, |token| {
                counts.see(&token);
                tokens.push(token);
            });
        }
    }
    Found { tokens, cache_bits }
}

fn token_length(token: &Token) -> usize {
    match token {
        Token::Copy { length, .. } => *length as usize,
        _ => 1,
    }
}

/// Take each copy that is long enough for its distance.
fn greedy(pixels: &[u32], longest: &[Copy], distances: &Distances) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut at = 0;
    while at < pixels.len() {
        let Copy { length, distance } = longest[at];
        let code = distances.code(distance as usize);
        let least = if code <= NEAR as u32 { 2 } else { 4 };
        // One pixel later there may be a much longer one.
        let is_beaten = longest.get(at + 1).is_some_and(|next| next.length > length + 1);
        if length >= least && !is_beaten {
            tokens.push(Token::Copy { length, code });
            at += length as usize;
        } else {
            tokens.push(Token::Pixel(pixels[at]));
            at += 1;
        }
    }
    tokens
}

/// The size of a cache, in bits, that makes these tokens smallest, 0 for none.
fn best_cache(pixels: &[u32], tokens: &[Token]) -> u32 {
    let mut best = (f32::MAX, 0);
    for bits in 0..=MOST_CACHE_BITS {
        let mut counts = Counts::new(bits);
        if bits == 0 {
            tokens.iter().for_each(|token| counts.see(token));
        } else {
            let mut cache = Cache::new(bits);
            let mut at = 0;
            for token in tokens {
                let length = token_length(token);
                let mut place = None;
                for &pixel in &pixels[at..at + length] {
                    place = cache.see(pixel);
                }
                at += length;
                match (token, place) {
                    (Token::Pixel(_), Some(place)) => counts.see(&Token::Cached(place)),
                    _ => counts.see(token),
                }
            }
        }
        let bits_taken = counts.cost();
        if bits_taken < best.0 {
            best = (bits_taken, bits);
        } else if bits > best.1 + 3 {
            break;
        }
    }
    best.1
}

/// A part of a picture for which the cheapest tokens are chosen.
struct Piece<'a> {
    pixels: &'a [u32],
    /// The place of each pixel in the cache if its colour is there, or nothing
    /// without a cache.
    hits: &'a [Option<u16>],
    longest: &'a [Copy],
    width: usize,
}

/// Memory of [`cheapest`], to be used again.
#[derive(Default)]
struct Memory {
    costs: Vec<f32>,
    chosen: Vec<Copy>,
}

/// The cheapest way through a piece of the picture, from its end to its start.
fn cheapest(
    piece: Piece,
    distances: &Distances,
    prices: &Prices,
    Memory { costs, chosen }: &mut Memory,
    mut take: impl FnMut(Token),
) {
    let Piece { pixels, hits, longest, width } = piece;
    let count = pixels.len();
    // What all from here on costs, and the copy to start with, if any.
    costs.resize(count + 1, 0.0);
    costs[count] = 0.0;
    chosen.resize(count, Copy::default());
    let lengths: Vec<f32> = CLASS_ENDS.iter().map(|&end| prices.length(end)).collect();
    // How far each pixel goes on as the row above, or as the pixel before.
    let mut above = 0u32;
    let mut left = 0u32;
    let above_price = prices.distance(distances.code(width));
    let left_price = prices.distance(distances.code(1));
    for at in (0..count).rev() {
        let pixel = pixels[at];
        above = if at >= width && pixels[at - width] == pixel { (above + 1).min(MOST_LENGTH as u32) } else { 0 };
        left = if at >= 1 && pixels[at - 1] == pixel { (left + 1).min(MOST_LENGTH as u32) } else { 0 };
        let alone = match hits.get(at) {
            Some(&Some(place)) => prices.symbols[FIRST_CACHED + usize::from(place)],
            _ => prices.pixel(pixel),
        };
        let mut best = alone + costs[at + 1];
        let mut copy = Copy::default();
        let mut attempt = |length: u32, distance: u32, price: f32| {
            // Parts of it too, down to a fraction, since something better may start there.
            let first = (class_of(length).0 as usize).saturating_sub(5);
            for (&end, &length_price) in CLASS_ENDS.iter().zip(&lengths).skip(first) {
                let part = end.min(length);
                let cost = price + length_price + costs[at + part as usize];
                if cost < best {
                    best = cost;
                    copy = Copy { length: part, distance };
                }
                if end >= length {
                    break;
                }
            }
        };
        if above > 0 {
            attempt(above, width as u32, above_price);
        }
        if left > 0 && width != 1 {
            attempt(left, 1, left_price);
        }
        let Copy { length, distance } = longest[at];
        let is_new = distance != 1 && distance as usize != width;
        if length > 1 && (is_new || length > above.max(left)) {
            attempt(length, distance, prices.distance(distances.code(distance as usize)));
        }
        costs[at] = best;
        chosen[at] = copy;
    }
    let mut at = 0;
    while at < count {
        let Copy { length, distance } = chosen[at];
        if length > 0 {
            take(Token::Copy { length, code: distances.code(distance as usize) });
            at += length as usize;
        } else {
            take(match hits.get(at) {
                Some(&Some(place)) => Token::Cached(place),
                _ => Token::Pixel(pixels[at]),
            });
            at += 1;
        }
    }
}
