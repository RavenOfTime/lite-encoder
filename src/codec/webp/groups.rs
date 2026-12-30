//! Which parts of a picture are written with which codes (section 3.7.2.2).
//!
//! Codes that fit a part of the picture save bits there, but have to be written
//! too. So the parts, squares of pixels, are sorted into a few groups, as in the
//! method of Lloyd: each goes where it is cheapest, and the groups then follow
//! what is in them. At the end those are joined that save less than they cost.

use super::copies::{Found, Token};
use super::encode::class_of;
use crate::codec::deflate::Effort;

/// How many symbols each of the five codes has: green, red, blue, alpha and
/// distances. The colours of the cache come behind those of the first.
pub const SIZES: [usize; 5] = [256 + 24, 256, 256, 256, 40];
pub const FIRST_LENGTH: usize = 256;
pub const FIRST_CACHED: usize = 256 + 24;

/// How often each symbol occurs, of all five codes in one row.
#[derive(Clone)]
pub struct Counts {
    pub numbers: Vec<u32>,
}

impl Counts {
    pub fn new(cache_bits: u32) -> Self {
        let cached = if cache_bits > 0 { 1 << cache_bits } else { 0 };
        Counts { numbers: vec![0; SIZES.iter().sum::<usize>() + cached] }
    }

    /// Where the symbols of each code start.
    pub fn starts(&self) -> [usize; 5] {
        let distances = self.numbers.len() - SIZES[4];
        let alpha = distances - SIZES[3];
        let blue = alpha - SIZES[2];
        [0, blue - SIZES[1], blue, alpha, distances]
    }

    pub fn see(&mut self, token: &Token) {
        let [_, red, blue, alpha, distance] = self.starts();
        each_symbol(token, [red, blue, alpha, distance], |symbol| self.numbers[symbol] += 1);
    }

    fn add(&mut self, other: &Counts) {
        self.numbers.iter_mut().zip(&other.numbers).for_each(|(own, other)| *own += other);
    }

    fn codes(&self) -> [&[u32]; 5] {
        let [_, red, blue, alpha, distance] = self.starts();
        let numbers = &self.numbers;
        [&numbers[..red], &numbers[red..blue], &numbers[blue..alpha], &numbers[alpha..distance], &numbers[distance..]]
    }

    /// About how many bits all symbols take, and the codes themselves.
    pub fn cost(&self) -> f32 {
        self.codes().iter().map(|numbers| cost_of(numbers.iter().copied())).sum()
    }

    /// The cost of both together.
    fn cost_with(&self, other: &Counts) -> f32 {
        let pairs = self.codes().into_iter().zip(other.codes());
        pairs.map(|(a, b)| cost_of(a.iter().zip(b).map(|(a, b)| a + b))).sum()
    }

    /// About how many bits each symbol takes. One that never occurs takes a few
    /// more than the rarest.
    pub fn prices(&self) -> Vec<f32> {
        let mut prices = Vec::with_capacity(self.numbers.len());
        for numbers in self.codes() {
            let all: u32 = numbers.iter().sum();
            let used = numbers.iter().filter(|&&number| number > 0).count();
            if used <= 1 {
                prices.extend(numbers.iter().map(|&number| if number > 0 { 0.0 } else { 10.0 }));
                continue;
            }
            let all = (all as f32).log2();
            prices.extend(numbers.iter().map(|&number| match number {
                0 => all + 2.0,
                _ => (all - (number as f32).log2()).max(1.0),
            }));
        }
        prices
    }
}

/// Bits of one code: the entropy of its symbols, and what its lengths take.
fn cost_of(numbers: impl Iterator<Item = u32>) -> f32 {
    /// A length, and a run of zeros between two symbols that occur.
    const LENGTH: f32 = 3.3;
    const GAP: f32 = 4.5;
    let (mut all, mut sum, mut used, mut gaps) = (0u32, 0.0f32, 0u32, 0u32);
    let mut was_used = true;
    for number in numbers {
        if number > 0 {
            all += number;
            sum += times_log(number);
            used += 1;
        }
        gaps += u32::from(was_used && number == 0);
        was_used = number > 0;
    }
    match used {
        0 => 4.0,
        1 => 11.0,
        2 => 19.0 + all as f32,
        _ => times_log(all) - sum + 40.0 + used as f32 * LENGTH + gaps as f32 * GAP,
    }
}

/// `number` times its logarithm.
#[inline(always)]
fn times_log(number: u32) -> f32 {
    static TABLE: std::sync::LazyLock<Vec<f32>> = std::sync::LazyLock::new(|| {
        (0..1024).map(|n: u32| if n == 0 { 0.0 } else { n as f32 * (n as f32).log2() }).collect()
    });
    match TABLE.get(number as usize) {
        Some(&known) => known,
        None => number as f32 * (number as f32).log2(),
    }
}

/// The symbols of a token, by where those of red, blue, alpha and distances
/// start.
#[inline(always)]
fn each_symbol(token: &Token, starts: [usize; 4], mut see: impl FnMut(usize)) {
    let [red, blue, alpha, distance] = starts;
    match *token {
        Token::Pixel(pixel) => {
            see((pixel >> 8 & 0xff) as usize);
            see(red + (pixel >> 16 & 0xff) as usize);
            see(blue + (pixel & 0xff) as usize);
            see(alpha + (pixel >> 24) as usize);
        }
        Token::Cached(place) => see(FIRST_CACHED + usize::from(place)),
        Token::Copy { length, code } => {
            see(FIRST_LENGTH + class_of(length).0 as usize);
            see(distance + class_of(code).0 as usize);
        }
    }
}

pub struct Groups {
    /// The counts of each group.
    pub counts: Vec<Counts>,
    /// The group of each square, in rows of `across`. The sides of a square are
    /// `1 << shift` pixels.
    pub numbers: Vec<u16>,
    pub shift: u32,
    pub across: usize,
}

impl Groups {
    /// All in one.
    pub fn one(found: &Found) -> Self {
        let mut counts = Counts::new(found.cache_bits);
        found.tokens.iter().for_each(|token| counts.see(token));
        Groups { counts: vec![counts], numbers: vec![0], shift: 31, across: 1 }
    }

    #[inline(always)]
    pub fn number(&self, x: usize, y: usize) -> usize {
        self.numbers[(y >> self.shift) * self.across + (x >> self.shift)].into()
    }
}

/// Bits for a square with another number than those next to it.
const NEW_NUMBER: f32 = 4.0;

/// The symbols of a square, each with how often it occurs.
type Symbols = Vec<(u16, u16)>;

/// Sort the squares of a picture of `total` pixels into groups, in the way that
/// takes the fewest bits. `map_cost` says how many the numbers of the squares
/// take, in rows of so many.
pub fn make(
    found: &Found,
    total: usize,
    width: usize,
    effort: Effort,
    map_cost: impl Fn(&[u16], usize) -> usize,
) -> Groups {
    let one = Groups::one(found);
    let shifts = match effort {
        Effort::Fast => 5..6,
        Effort::Normal => 4..5,
        Effort::Slow => 3..6,
    };
    let mut best = (one.counts[0].cost(), None);
    for shift in shifts {
        let Some(groups) = sort(found, total, width, effort, shift, &one.counts[0]) else { break };
        let several: f32 = groups.counts.iter().map(Counts::cost).sum();
        let cost = several + map_cost(&groups.numbers, groups.across) as f32;
        if cost < best.0 {
            best = (cost, Some(groups));
        }
    }
    best.1.unwrap_or(one)
}

/// The same with squares whose sides have `1 << shift` pixels, or more if there
/// would be too many. Nothing if one group is enough.
fn sort(
    found: &Found,
    total: usize,
    width: usize,
    effort: Effort,
    mut shift: u32,
    all: &Counts,
) -> Option<Groups> {
    let height = total / width;
    let (most_groups, rounds) = match effort {
        Effort::Fast => (16, 2),
        Effort::Normal => (64, 4),
        Effort::Slow => (100, 6),
    };
    // Few tokens don't pay for more codes.
    let most_groups = most_groups.min(found.tokens.len() / 600);
    if most_groups < 2 {
        return None;
    }
    let most_squares = match effort {
        Effort::Fast => 2600,
        Effort::Normal => 10_000,
        Effort::Slow => 40_000,
    };
    while width.div_ceil(1 << shift) * height.div_ceil(1 << shift) > most_squares && shift < 9 {
        shift += 1;
    }
    let across = width.div_ceil(1 << shift);
    let squares = symbols_of_squares(found, width, height, shift, all);
    let mut numbers = first_groups(&squares, all, most_groups);
    let mut counts;
    for _ in 0..rounds {
        counts = counts_of(&squares, &numbers, most_groups, all);
        let prices: Vec<Vec<f32>> = counts.iter().map(Counts::prices).collect();
        let mut has_changed = false;
        for (place, symbols) in squares.iter().enumerate() {
            if symbols.is_empty() {
                continue;
            }
            // The number of a square next to it costs less to write.
            let left = place.checked_sub(1).map(|left| numbers[left]);
            let above = place.checked_sub(across).map(|above| numbers[above]);
            let cost = |group: usize| -> f32 {
                let prices = &prices[group];
                let sum: f32 =
                    symbols.iter().map(|&(symbol, count)| prices[usize::from(symbol)] * f32::from(count)).sum();
                let number = Some(group as u16);
                sum + if number == left || number == above { 0.0 } else { NEW_NUMBER }
            };
            let best = (0..counts.len()).map(|group| (cost(group), group)).min_by(|a, b| a.0.total_cmp(&b.0));
            let best = best.map_or(0, |(_, group)| group as u16);
            has_changed |= best != numbers[place];
            numbers[place] = best;
        }
        if !has_changed {
            break;
        }
    }
    let counts = counts_of(&squares, &numbers, most_groups, all);
    let counts = join(counts, &mut numbers);
    // Squares without a token of their own go with the one before.
    let mut last = 0;
    for (symbols, number) in squares.iter().zip(&mut numbers) {
        if symbols.is_empty() {
            *number = last;
        }
        last = *number;
    }
    (counts.len() > 1).then_some(Groups { counts, numbers, shift, across })
}

/// What is in each square. A token belongs to the one where it starts.
fn symbols_of_squares(found: &Found, width: usize, height: usize, shift: u32, all: &Counts) -> Vec<Symbols> {
    let across = width.div_ceil(1 << shift);
    let [_, red, blue, alpha, distance] = all.starts();
    let mut squares: Vec<Symbols> = vec![Vec::new(); across * height.div_ceil(1 << shift)];
    let (mut x, mut y) = (0, 0);
    for token in &found.tokens {
        let square = &mut squares[(y >> shift) * across + (x >> shift)];
        each_symbol(token, [red, blue, alpha, distance], |symbol| square.push((symbol as u16, 1)));
        x += match token {
            Token::Copy { length, .. } => *length as usize,
            _ => 1,
        };
        if x >= width {
            y += x / width;
            x %= width;
        }
    }
    let mut tally = vec![0u16; all.numbers.len()];
    for square in &mut squares {
        // Put equal ones together.
        for &(symbol, _) in square.iter() {
            tally[usize::from(symbol)] = tally[usize::from(symbol)].saturating_add(1);
        }
        square.retain_mut(|(symbol, count)| {
            *count = std::mem::take(&mut tally[usize::from(*symbol)]);
            *count > 0
        });
        square.shrink_to_fit();
    }
    squares
}

/// A start: squares that cost about the same with the codes of the whole picture
/// go together.
fn first_groups(squares: &[Symbols], all: &Counts, groups: usize) -> Vec<u16> {
    let prices = all.prices();
    let mut order: Vec<(f32, usize)> = squares
        .iter()
        .enumerate()
        .map(|(n, symbols)| {
            let cost: f32 =
                symbols.iter().map(|&(symbol, count)| prices[usize::from(symbol)] * f32::from(count)).sum();
            (cost, n)
        })
        .collect();
    order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut numbers = vec![0; squares.len()];
    for (place, (_, n)) in order.into_iter().enumerate() {
        numbers[n] = (place * groups / squares.len()) as u16;
    }
    numbers
}

/// The counts of the groups that have something, whose numbers may change.
fn counts_of(squares: &[Symbols], numbers: &[u16], groups: usize, all: &Counts) -> Vec<Counts> {
    let mut counts = vec![Counts { numbers: vec![0; all.numbers.len()] }; groups];
    for (symbols, &number) in squares.iter().zip(numbers) {
        let counts = &mut counts[usize::from(number)];
        for &(symbol, count) in symbols {
            counts.numbers[usize::from(symbol)] += u32::from(count);
        }
    }
    counts
}

/// Join groups while that saves bits, and give the ones left numbers from 0 on.
fn join(counts: Vec<Counts>, numbers: &mut [u16]) -> Vec<Counts> {
    let mut counts: Vec<Option<(Counts, f32)>> = counts
        .into_iter()
        .map(|counts| {
            let is_used = counts.numbers.iter().any(|&number| number > 0);
            is_used.then(|| { let cost = counts.cost(); (counts, cost) })
        })
        .collect();
    let mut into: Vec<usize> = (0..counts.len()).collect();
    let gain = |counts: &[Option<(Counts, f32)>], a: usize, b: usize| match (&counts[a], &counts[b]) {
        (Some((first, a)), Some((second, b))) => a + b - first.cost_with(second),
        _ => f32::MIN,
    };
    let size = counts.len();
    let mut gains = vec![f32::MIN; size * size];
    for a in 0..size {
        for b in a + 1..size {
            gains[a * size + b] = gain(&counts, a, b);
        }
    }
    while let Some((place, &best)) = gains.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)) {
        if best <= 0.0 {
            break;
        }
        let (a, b) = (place / size, place % size);
        if let (Some((other, _)), Some((own, cost))) = (counts[b].take(), &mut counts[a]) {
            own.add(&other);
            *cost = own.cost();
        }
        into.iter_mut().filter(|to| **to == b).for_each(|to| *to = a);
        for other in 0..size {
            gains[b * size + other] = f32::MIN;
            gains[other * size + b] = f32::MIN;
            let place = other.min(a) * size + other.max(a);
            if other != a {
                gains[place] = gain(&counts, a, other);
            }
        }
    }
    let mut places = vec![0u16; size];
    let mut left = Vec::new();
    for (place, counts) in counts.into_iter().enumerate() {
        if let Some((counts, _)) = counts {
            places[place] = left.len() as u16;
            left.push(counts);
        }
    }
    for number in numbers {
        *number = places[into[usize::from(*number)]];
    }
    left
}
