//! The lines of a spectrum in steps of the floor, as codebook entries (section 8
//! of the specification).
//!
//! The lines of a channel, or of a pair in turns, are cut into parts of
//! [`PART`] values. Each part has a class, which says what codebooks its values
//! are sent with. For every part all classes are tried, and in each of them
//! every value is taken as the whole number below or above it, whichever makes
//! the sum of the error and the bits smallest.

use super::bits::BitWriter;
use super::book::Book;
use crate::avx2::{self, Kernel};
use crate::codec::sound_coding::cost::FAR;

/// Values in a part, and cells of two values that belong together: a line of
/// both channels of a pair, or two lines of a single one.
pub(super) const PART: usize = 32;
const CELLS: usize = PART / 2;
/// Parts whose classes share a codeword.
pub(super) const AT_ONCE: usize = 2;
pub(super) const MOST_CLASSES: usize = 24;

/// The largest number in books of four and of two dimensions.
pub(super) const FOUR: i32 = 2;
pub(super) const TWO: i32 = 8;
/// Large numbers go in digits from -4 to 4 to the base of 9.
pub(super) const DIGIT: i32 = 4;
pub(super) const BASE: i32 = 2 * DIGIT + 1;
/// The largest value there is.
pub(super) const LARGEST: f32 = 1600.0;

/// Sides of the tables of lengths. The number next to the largest is in them
/// too, as one that can't be had.
const FOUR_SIDE: usize = 2 * FOUR as usize + 3;
const TWO_SIDE: usize = 2 * TWO as usize + 3;
/// The tables have room up to a power of two, so that no place is outside.
const FOUR_ROOM: usize = 4096;
const TWO_ROOM: usize = 512;
const DIGITS_ROOM: usize = 128;
/// Most digits.
const MOST_DIGITS: usize = 4;

/// Below this all values of a part are 0 in any case: anything else has a larger
/// error and takes more bits.
const SURELY_ZERO: f32 = 0.5;

/// How the values of a class are sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Way {
    /// All are 0.
    Zero,
    /// Four at once.
    Four,
    /// Two at once.
    Two,
    /// Two at once, one digit after the other, the highest first.
    Digits(usize),
}

impl Way {
    pub(super) fn passes(self) -> usize {
        match self {
            Way::Zero => 0,
            Way::Digits(count) => count,
            _ => 1,
        }
    }

    /// Values in an entry.
    pub(super) fn dimensions(self) -> usize {
        if self == Way::Four { 4 } else { 2 }
    }
}

/// A class and its books, one for each pass.
pub(super) struct Class {
    pub way: Way,
    pub books: Vec<Book>,
    /// Between which sums of their values parts of this class are worth trying.
    pub range: [f32; 2],
    /// Bits by the values themselves, or for digits by the entry, one table for
    /// each pass. What can't be had costs [`FAR`].
    table: Vec<f32>,
}

/// Magnitude and angle for the values of a pair (section 1.3.3): the larger of
/// the two, and how far the other is away, positive if the left is larger.
#[inline(always)]
fn couple([left, right]: [i32; 2]) -> [i32; 2] {
    let distance = (left - right).abs();
    if left.abs() > right.abs() { [left, distance] } else { [right, -distance] }
}

/// The number of an entry in a grid.
#[inline(always)]
fn place(values: &[i32], side: i32) -> usize {
    values.iter().rev().fold(0, |place, value| place * (2 * side + 1) + value + side) as usize
}

/// A number without its lowest digit.
#[inline(always)]
fn higher(value: i32) -> i32 {
    // The quotient is never halfway between two whole numbers.
    let quotient = value as f32 / BASE as f32;
    (quotient + if value < 0 { -0.5 } else { 0.5 }) as i32
}

impl Class {
    pub(super) fn new(way: Way, books: Vec<Book>, range: [f32; 2], paired: bool) -> Class {
        debug_assert_eq!(books.len(), way.passes());
        let sent = |values: [i32; 2]| if paired { couple(values) } else { values };
        let bits = |book: &Book, entry: usize| match book.lengths[entry] {
            0 => FAR,
            length => f32::from(length),
        };
        let mut table = Vec::new();
        match way {
            Way::Zero => {}
            Way::Four => {
                let cells = FOUR_SIDE * FOUR_SIDE;
                let values = |cell: usize| [(cell % FOUR_SIDE) as i32 - FOUR - 1, (cell / FOUR_SIDE) as i32 - FOUR - 1];
                table.extend((0..cells * cells).map(|at| {
                    let ([a, b], [c, d]) = (sent(values(at % cells)), sent(values(at / cells)));
                    let all = [a, b, c, d];
                    if all.iter().all(|v| v.abs() <= FOUR) { bits(&books[0], place(&all, FOUR)) } else { FAR }
                }));
                table.resize(FOUR_ROOM, FAR);
            }
            Way::Two => {
                table.extend((0..TWO_SIDE * TWO_SIDE).map(|at| {
                    let all = sent([(at % TWO_SIDE) as i32 - TWO - 1, (at / TWO_SIDE) as i32 - TWO - 1]);
                    if all.iter().all(|v| v.abs() <= TWO) { bits(&books[0], place(&all, TWO)) } else { FAR }
                }));
                table.resize(TWO_ROOM, FAR);
            }
            Way::Digits(_) => {
                // The lowest digit first.
                for book in books.iter().rev() {
                    table.extend((0..book.lengths.len()).map(|entry| bits(book, entry)));
                    table.resize(table.len().next_multiple_of(DIGITS_ROOM), FAR);
                }
            }
        }
        Class { way, books, range, table }
    }

    /// The entry for some values in a pass.
    fn entry(&self, values: &[i16], pass: usize, paired: bool) -> usize {
        let sent = |cell: usize| {
            let values = [values[2 * cell].into(), values[2 * cell + 1].into()];
            if paired { couple(values) } else { values }
        };
        match self.way {
            Way::Zero => 0,
            Way::Four => {
                let ([a, b], [c, d]) = (sent(0), sent(1));
                place(&[a, b, c, d], FOUR)
            }
            Way::Two => place(&sent(0), TWO),
            Way::Digits(count) => {
                let digits = sent(0).map(|value| {
                    let rest = (pass + 1..count).fold(value, |value, _| higher(value));
                    rest - BASE * higher(rest)
                });
                place(&digits, DIGIT)
            }
        }
    }
}

/// All that is needed to send the residue of a pair or a single channel.
pub(super) struct Coder {
    pub paired: bool,
    pub classes: Vec<Class>,
    /// The books for the classes of [`AT_ONCE`] parts, for short and for long
    /// blocks.
    pub words: [Book; 2],
}

/// What is sent for a pair or a single channel.
#[derive(Default)]
pub(super) struct Sent {
    pub classes: Vec<u8>,
    pub values: Vec<i16>,
}

/// The spectrum of a pair or a single channel, ready to be sent.
#[derive(Default)]
pub(super) struct Lines {
    /// In steps of the floor.
    pub values: Vec<f32>,
    /// What an error of one step costs, in bits, for every value.
    pub weights: Vec<f32>,
    /// What the product of the errors of both values of a cell costs.
    pub cross: Vec<f32>,
}

impl Coder {
    /// Decide what to send.
    pub(super) fn choose(&self, lines: &Lines, long: bool, sent: &mut Sent) {
        sent.classes.clear();
        sent.classes.resize(lines.values.len() / PART, 0);
        sent.values.clear();
        sent.values.resize(lines.values.len(), 0);
        avx2::run(Choose { coder: self, words: &self.words[usize::from(long)], lines, sent });
    }

    pub(super) fn write(&self, sent: &Sent, long: bool, out: &mut BitWriter) {
        let words = &self.words[usize::from(long)];
        let passes = self.classes.iter().map(|class| class.books.len()).max().unwrap_or(0);
        for pass in 0..passes {
            let parts = sent.classes.chunks(AT_ONCE).zip(sent.values.chunks(AT_ONCE * PART));
            for (classes, values) in parts {
                if pass == 0 {
                    words.put(classes.iter().fold(0, |word, &class| word * self.classes.len() + usize::from(class)), out);
                }
                for (&class, values) in classes.iter().zip(values.chunks(PART)) {
                    let class = &self.classes[usize::from(class)];
                    if let Some(book) = class.books.get(pass) {
                        for values in values.chunks_exact(class.way.dimensions()) {
                            book.put(class.entry(values, pass, self.paired), out);
                        }
                    }
                }
            }
        }
    }
}

struct Choose<'a> {
    coder: &'a Coder,
    words: &'a Book,
    lines: &'a Lines,
    sent: &'a mut Sent,
}

/// For each of the four choices of a cell - none of its values, the first, the
/// second or both taken as the higher of two whole numbers - something for all
/// cells of a part.
type Choices<T> = [[T; CELLS]; 4];

/// A part's values between whole numbers.
struct Between {
    /// Both values of each cell, as whole numbers.
    first: Choices<i32>,
    second: Choices<i32>,
    /// What that costs.
    error: Choices<f32>,
    largest: f32,
    sum: f32,
}

/// The places in the tables of digits, the lowest digit first, and in how many
/// of them the rest is gone.
struct Digits {
    places: [Choices<u8>; MOST_DIGITS],
    rests: [Choices<bool>; MOST_DIGITS],
}

impl Between {
    #[inline(always)]
    fn new(values: &[f32; PART], weights: &[f32; PART], cross: &[f32; CELLS]) -> Between {
        let mut low = [[0i32; CELLS]; 2];
        let mut away = [[0i32; CELLS]; 2];
        let mut near = [[0.0f32; CELLS]; 2];
        let mut far = [[0.0f32; CELLS]; 2];
        let mut weight = [[0.0f32; CELLS]; 2];
        for cell in 0..CELLS {
            for i in 0..2 {
                let value = values[2 * cell + i];
                let whole = value as i32;
                let one = if value < 0.0 { -1 } else { 1 };
                low[i][cell] = whole;
                away[i][cell] = whole + one;
                near[i][cell] = value - whole as f32;
                far[i][cell] = near[i][cell] - one as f32;
                weight[i][cell] = weights[2 * cell + i];
            }
        }
        let (mut largest, mut sums) = ([0.0f32; 8], [0.0f32; 8]);
        for eight in values.as_chunks::<8>().0 {
            for i in 0..8 {
                largest[i] = largest[i].max(eight[i].abs());
                sums[i] += eight[i].abs();
            }
        }
        let mut out = Between {
            first: [low[0], away[0], low[0], away[0]],
            second: [low[1], low[1], away[1], away[1]],
            error: [[0.0; CELLS]; 4],
            largest: largest.into_iter().fold(0.0, f32::max),
            sum: sums.iter().sum(),
        };
        for (pick, error) in out.error.iter_mut().enumerate() {
            let first = if pick & 1 == 0 { &near[0] } else { &far[0] };
            let second = if pick & 2 == 0 { &near[1] } else { &far[1] };
            for cell in 0..CELLS {
                let (a, b) = (first[cell], second[cell]);
                error[cell] = weight[0][cell] * a * a + weight[1][cell] * b * b + cross[cell] * a * b;
            }
        }
        out
    }

    /// Where the values are in a table with `side` numbers, `middle` being that
    /// of 0.
    #[inline(always)]
    fn places(&self, side: i32, middle: i32) -> Choices<u16> {
        let mut out = [[0; CELLS]; 4];
        for ((out, first), second) in out.iter_mut().zip(&self.first).zip(&self.second) {
            for ((out, first), second) in out.iter_mut().zip(first).zip(second) {
                *out = (first + middle + side * (second + middle)) as u16;
            }
        }
        out
    }

    #[inline(always)]
    fn digits(&self, paired: bool) -> Digits {
        let mut out = Digits { places: [[[0; CELLS]; 4]; MOST_DIGITS], rests: [[[false; CELLS]; 4]; MOST_DIGITS] };
        for pick in 0..4 {
            let (mut one, mut two) = (self.first[pick], self.second[pick]);
            if paired {
                for (one, two) in one.iter_mut().zip(&mut two) {
                    [*one, *two] = couple([*one, *two]);
                }
            }
            for (places, rests) in out.places.iter_mut().zip(&mut out.rests) {
                let numbers = one.iter_mut().zip(&mut two);
                for ((one, two), (place, rest)) in numbers.zip(places[pick].iter_mut().zip(&mut rests[pick])) {
                    let next = [higher(*one), higher(*two)];
                    let digits = [*one - BASE * next[0], *two - BASE * next[1]];
                    *place = (digits[0] + DIGIT + BASE * (digits[1] + DIGIT)) as u8;
                    *rest = next[0] | next[1] != 0;
                    [*one, *two] = next;
                }
            }
        }
        out
    }
}

/// Two cells at once, by the choices of the first and of the second.
struct Fours {
    places: [[u16; CELLS / 2]; 16],
    error: [[f32; CELLS / 2]; 16],
}

impl Fours {
    #[inline(always)]
    fn new(part: &Between) -> Fours {
        const SIDE: u16 = (FOUR_SIDE * FOUR_SIDE) as u16;
        let places = part.places(FOUR_SIDE as i32, FOUR + 1);
        let mut out = Fours { places: [[0; CELLS / 2]; 16], error: [[0.0; CELLS / 2]; 16] };
        for pick in 0..16 {
            let (one, two) = (pick & 3, pick >> 2);
            for n in 0..CELLS / 2 {
                out.places[pick][n] = places[one][2 * n] + SIDE * places[two][2 * n + 1];
                out.error[pick][n] = part.error[one][2 * n] + part.error[two][2 * n + 1];
            }
        }
        out
    }
}

/// The costs of every choice in a class: `table` has the bits.
#[inline(always)]
fn costs<const N: usize, const ROOM: usize>(table: &[f32], places: &[u16; N], error: &[f32; N]) -> [f32; N] {
    let mut out = [0.0; N];
    let Some(table) = table.first_chunk::<ROOM>() else { return out };
    for i in 0..N {
        out[i] = table[usize::from(places[i]) % ROOM];
    }
    for i in 0..N {
        out[i] += error[i];
    }
    out
}

/// The least costs of each cell or pair of cells, summed up.
#[inline(always)]
fn least<const N: usize, const PICKS: usize>(cost: impl Fn(usize) -> [f32; N]) -> f32 {
    let mut least = cost(0);
    for pick in 1..PICKS {
        let cost = cost(pick);
        for i in 0..N {
            least[i] = if cost[i] < least[i] { cost[i] } else { least[i] };
        }
    }
    least.iter().sum()
}

/// Which choice has them.
#[inline(always)]
fn picks<const N: usize, const PICKS: usize>(cost: impl Fn(usize) -> [f32; N]) -> [usize; N] {
    let mut least = cost(0);
    let mut picks = [0; N];
    for pick in 1..PICKS {
        let cost = cost(pick);
        for i in 0..N {
            if cost[i] < least[i] {
                (least[i], picks[i]) = (cost[i], pick);
            }
        }
    }
    picks
}

/// All that a part's classes are tried with.
struct Tried {
    part: Between,
    fours: Option<Fours>,
    twos: Option<Choices<u16>>,
    digits: Option<Digits>,
    /// The classes worth thinking about and what they cost.
    found: [(usize, f32); MOST_CLASSES],
    count: usize,
}

impl Tried {
    #[inline(always)]
    fn digits(&self, class: &Class, count: usize, pick: usize) -> [f32; CELLS] {
        let mut out = self.part.error[pick];
        let Some(digits) = &self.digits else { return out };
        for (n, table) in class.table.as_chunks::<DIGITS_ROOM>().0.iter().enumerate().take(MOST_DIGITS) {
            let places = digits.places[n][pick].map(u16::from);
            out = costs::<CELLS, DIGITS_ROOM>(table, &places, &out);
        }
        for (out, rest) in out.iter_mut().zip(&digits.rests[count - 1][pick]) {
            *out += if *rest { FAR } else { 0.0 };
        }
        out
    }

    #[inline(always)]
    fn new(coder: &Coder, values: &[f32; PART], weights: &[f32; PART], cross: &[f32; CELLS]) -> Tried {
        let part = Between::new(values, weights, cross);
        let (largest, sum) = (part.largest, part.sum);
        // The first class is the one with nothing.
        let mut nothing = 0.0;
        for cell in 0..CELLS {
            let (a, b) = (values[2 * cell], values[2 * cell + 1]);
            nothing += weights[2 * cell] * a * a + weights[2 * cell + 1] * b * b + cross[cell] * a * b;
        }
        let mut out = Tried { part, fours: None, twos: None, digits: None, found: [(0, nothing); MOST_CLASSES], count: 1 };
        if largest < SURELY_ZERO {
            return out;
        }
        out.fours = (largest < (FOUR + 1) as f32).then(|| Fours::new(&out.part));
        out.twos = (largest < (TWO + 1) as f32).then(|| out.part.places(TWO_SIDE as i32, TWO + 1));
        for all in [false, true] {
            // If the usual ones can't do it, any other may.
            if all && out.count > 1 {
                break;
            }
            for (number, class) in coder.classes.iter().enumerate() {
                if !all && !(class.range[0]..=class.range[1]).contains(&sum) {
                    continue;
                }
                let cost = match (class.way, &out.fours, &out.twos) {
                    (Way::Four, Some(fours), _) => {
                        least::<{ CELLS / 2 }, 16>(|pick| costs::<{ CELLS / 2 }, FOUR_ROOM>(&class.table, &fours.places[pick], &fours.error[pick]))
                    }
                    (Way::Two, _, Some(twos)) => least::<CELLS, 4>(|pick| costs::<CELLS, TWO_ROOM>(&class.table, &twos[pick], &out.part.error[pick])),
                    (Way::Digits(count), ..) => {
                        if out.digits.is_none() {
                            out.digits = Some(out.part.digits(coder.paired));
                        }
                        least::<CELLS, 4>(|pick| out.digits(class, count, pick))
                    }
                    _ => continue,
                };
                if cost < FAR {
                    out.found[out.count] = (number, cost);
                    out.count += 1;
                }
            }
        }
        out
    }

    /// The values that are cheapest in a class.
    #[inline(always)]
    fn settle(&self, class: &Class, out: &mut [i16]) {
        let part = &self.part;
        let picks: [usize; CELLS] = match (class.way, &self.fours, &self.twos) {
            (Way::Four, Some(fours), _) => {
                let both = picks::<{ CELLS / 2 }, 16>(|pick| costs::<{ CELLS / 2 }, FOUR_ROOM>(&class.table, &fours.places[pick], &fours.error[pick]));
                std::array::from_fn(|cell| both[cell / 2] >> (2 * (cell % 2)) & 3)
            }
            (Way::Two, _, Some(twos)) => picks::<CELLS, 4>(|pick| costs::<CELLS, TWO_ROOM>(&class.table, &twos[pick], &part.error[pick])),
            (Way::Digits(count), ..) => picks::<CELLS, 4>(|pick| self.digits(class, count, pick)),
            _ => return,
        };
        for (cell, (out, pick)) in out.as_chunks_mut::<2>().0.iter_mut().zip(picks).enumerate() {
            *out = [part.first[pick][cell] as i16, part.second[pick][cell] as i16];
        }
    }
}

impl Kernel for Choose<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Choose { coder, words, lines, sent } = self;
        let classes = coder.classes.len();
        let parts = lines.values.as_chunks::<PART>().0;
        let weights = lines.weights.as_chunks::<PART>().0;
        let cross = lines.cross.as_chunks::<CELLS>().0;
        for first in (0..parts.len()).step_by(AT_ONCE) {
            let tried: [Tried; AT_ONCE] = std::array::from_fn(|n| Tried::new(coder, &parts[first + n], &weights[first + n], &cross[first + n]));
            // The cheapest classes together.
            let mut best = (f32::INFINITY, [0; AT_ONCE]);
            for &(one, one_cost) in &tried[0].found[..tried[0].count] {
                let row = &words.lengths[one * classes..][..classes];
                for &(two, two_cost) in &tried[1].found[..tried[1].count] {
                    let cost = one_cost + two_cost + f32::from(row[two]);
                    if cost < best.0 {
                        best = (cost, [one, two]);
                    }
                }
            }
            for ((class, tried), at) in best.1.into_iter().zip(&tried).zip(first..) {
                sent.classes[at] = class as u8;
                tried.settle(&coder.classes[class], &mut sent.values[at * PART..][..PART]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::set::Set;
    use super::*;

    /// The values of a pair for magnitude and angle, as the decoder has it.
    fn uncouple([magnitude, angle]: [i32; 2]) -> [i32; 2] {
        let other = if magnitude > 0 { magnitude - angle.abs() } else { magnitude + angle.abs() };
        if angle > 0 { [magnitude, other] } else { [other, magnitude] }
    }

    #[test]
    fn every_pair_of_values_can_be_told_from_magnitude_and_angle() {
        for left in -40..=40 {
            for right in -40..=40 {
                let sent = couple([left, right]);
                assert_eq!(uncouple(sent), [left, right], "{sent:?}");
                assert!(sent[1].abs() <= 2 * sent[0].abs());
            }
        }
    }

    /// Even noise from 0 to 1.
    fn noise(state: &mut u32) -> f32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (*state >> 8) as f32 / (1 << 24) as f32
    }

    /// Two parts of values up to `size`, most of them small.
    fn lines(state: &mut u32, size: f32, weight: f32) -> Lines {
        let count = AT_ONCE * PART;
        let values = (0..count).map(|_| size * noise(state).powi(3) * if noise(state) < 0.5 { -1.0 } else { 1.0 }).collect();
        let weights = (0..count).map(|_| weight * (0.5 + noise(state))).collect();
        let cross = (0..count / 2).map(|_| weight * (noise(state) - 0.5)).collect();
        Lines { values, weights, cross }
    }

    fn cost(coder: &Coder, lines: &Lines, sent: &Sent) -> f32 {
        let mut out = BitWriter::default();
        coder.write(sent, true, &mut out);
        let error = |i: usize| lines.values[i] - f32::from(sent.values[i]);
        let errors: f32 = (0..lines.values.len()).map(|i| lines.weights[i] * error(i) * error(i)).sum();
        let products: f32 = (0..lines.cross.len()).map(|i| lines.cross[i] * error(2 * i) * error(2 * i + 1)).sum();
        out.bit_length() as f32 + errors + products
    }

    /// No value rounded the other way saves anything, by the bits that are
    /// really written.
    #[test]
    fn no_other_rounding_is_cheaper() {
        let mut state = 1;
        for coder in Set::new(true, true).coders {
            let mut used = vec![0; coder.classes.len()];
            for size in [0.8, 1.5, 2.9, 5.0, 8.9, 30.0, 300.0, 1599.0] {
                for weight in [1.0, 4.0, 20.0] {
                    let lines = lines(&mut state, size, weight);
                    let mut sent = Sent::default();
                    coder.choose(&lines, true, &mut sent);
                    let least = cost(&coder, &lines, &sent);
                    for class in &sent.classes {
                        used[usize::from(*class)] += 1;
                    }
                    for i in 0..lines.values.len() {
                        let kept = sent.values[i];
                        let low = lines.values[i] as i16;
                        let away = low + if lines.values[i] < 0.0 { -1 } else { 1 };
                        sent.values[i] = if kept == low { away } else { low };
                        let class = &coder.classes[usize::from(sent.classes[i / PART])];
                        let largest = match class.way {
                            Way::Zero => 0,
                            // The difference of a pair is the larger number.
                            Way::Four => FOUR,
                            Way::Two => TWO,
                            Way::Digits(count) => (BASE.pow(count as u32) - 1) / 2,
                        };
                        let cell = [sent.values[i & !1].into(), sent.values[i | 1].into()];
                        let numbers = if coder.paired { couple(cell) } else { cell };
                        if numbers.iter().all(|number: &i32| number.abs() <= largest) && has_codewords(class, &sent.values[i & !3..][..4], coder.paired) {
                            let other = cost(&coder, &lines, &sent);
                            assert!(other > least - 0.01, "{:?}: {other} instead of {least}", class.way);
                        }
                        sent.values[i] = kept;
                    }
                }
            }
            let kinds = coder.classes.iter().zip(&used).filter(|(_, count)| **count > 0).count();
            assert!(kinds >= 6, "{used:?}");
        }
    }

    /// Whether four values can be sent in a class.
    fn has_codewords(class: &Class, values: &[i16], paired: bool) -> bool {
        class.books.iter().enumerate().all(|(pass, book)| {
            values.chunks_exact(class.way.dimensions()).all(|values| book.lengths[class.entry(values, pass, paired)] > 0)
        })
    }

    #[test]
    fn both_versions_choose_the_same() {
        let mut state = 7;
        for coder in Set::new(true, true).coders {
            for size in [0.8, 1.5, 2.9, 8.9, 300.0, 1599.0] {
                let lines = lines(&mut state, size, 6.0);
                let (mut plain, mut wide) = (Sent::default(), Sent::default());
                coder.choose(&lines, false, &mut wide);
                plain.classes.resize(AT_ONCE, 0);
                plain.values.resize(AT_ONCE * PART, 0);
                Choose { coder: &coder, words: &coder.words[0], lines: &lines, sent: &mut plain }.run();
                assert_eq!((plain.classes, plain.values), (wide.classes, wide.values));
            }
        }
    }
}
