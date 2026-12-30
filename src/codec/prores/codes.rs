//! How coefficients become bits (RDD 36, 7.1.1). All codes are of one family: a
//! number of zeros, a 1, and some more bits. Which one comes next depends on the
//! number before.

/// A code. Up to `last` zeros they count steps of `1 << rice`; more of them say
/// how many bits follow, which are `exp` at least.
#[derive(Debug, Clone, Copy)]
pub struct Book {
    last: u32,
    rice: u32,
    exp: u32,
}

const fn combined(last: u32, rice: u32, exp: u32) -> Book {
    Book { last, rice, exp }
}

/// The exponential codes are the ones without steps.
const fn exponential(order: u32) -> Book {
    combined(0, order, order + 1)
}

const BOOKS: [Book; 10] = [
    exponential(0),
    exponential(1),
    exponential(2),
    exponential(3),
    exponential(5),
    combined(1, 2, 3),
    combined(2, 0, 1),
    combined(1, 0, 1),
    combined(1, 1, 2),
    combined(2, 0, 2),
];

/// The code of the first DC coefficient of a slice, as places in [`BOOKS`] like
/// all that follow.
const FIRST_DC: usize = 4;
/// Of its difference to the next, by the size of the one before (table 9).
const DC: [u8; 4] = [0, 1, 5, 3];
/// Of the zeros in front of a coefficient, by how many the last one had (table 10).
const RUN: [u8; 16] = [6, 6, 7, 7, 0, 8, 8, 8, 8, 1, 1, 1, 1, 1, 1, 2];
/// Of the size of a coefficient less 1, by that of the last one (table 11).
const LEVEL: [u8; 9] = [9, 7, 6, 0, 1, 1, 1, 1, 2];

/// What stands for the numbers before the first ones.
const FIRST_DC_STEP: usize = 3;
const FIRST_RUN: usize = 4;
const FIRST_LEVEL: usize = 1;

impl Book {
    /// The bits for `number`, and how many there are.
    const fn code(self, number: u32) -> (u32, u32) {
        let steps = (self.last + 1) << self.rice;
        if number < steps {
            let zeros = number >> self.rice;
            return (1 << self.rice | (number & ((1 << self.rice) - 1)), zeros + 1 + self.rice);
        }
        let bits = number - steps + (1 << self.exp);
        // As many zeros in front as there are bits above the least.
        let size = bits.ilog2();
        (bits, self.last + 1 + size - self.exp + size + 1)
    }

    /// The number at the beginning of `window`, and the length of its code. The
    /// highest bit is the first one, and there is a 1 among the first 32.
    #[inline(always)]
    fn read(self, window: u64) -> (u32, u32) {
        let zeros = window.leading_zeros();
        let top = |count: u32| (window >> (64 - count)) as u32;
        if zeros <= self.last {
            let length = zeros + 1 + self.rice;
            return ((zeros << self.rice) + top(length) - (1 << self.rice), length);
        }
        let more = zeros - (self.last + 1);
        let length = zeros + 1 + more + self.exp;
        (top(length) - (1 << self.exp) + ((self.last + 1) << self.rice), length)
    }
}

/// The codes of up to so many bits are looked up.
const LOOKED_UP: u32 = 9;

/// For each code what its first bits stand for: the number times 16 and the length,
/// or 0 if the code is longer.
static SHORT: [[u16; 1 << LOOKED_UP]; BOOKS.len()] = short_codes();

const fn short_codes() -> [[u16; 1 << LOOKED_UP]; BOOKS.len()] {
    let mut table = [[0; 1 << LOOKED_UP]; BOOKS.len()];
    let mut book = 0;
    while book < BOOKS.len() {
        let mut number = 0;
        loop {
            let (bits, length) = BOOKS[book].code(number);
            if length > LOOKED_UP {
                break;
            }
            let free = LOOKED_UP - length;
            let mut i = 0;
            while i < 1 << free {
                table[book][((bits << free) + i) as usize] = (number << 4 | length) as u16;
                i += 1;
            }
            number += 1;
        }
        book += 1;
    }
    table
}

/// Reads the bits of one plane of a slice. Behind the end there are zeros.
struct Bits<'a> {
    data: &'a [u8],
    next: usize,
    window: u64,
    /// How many bits of the window are from the data, or would be.
    count: u32,
}

impl Bits<'_> {
    /// Makes sure that there are at least 56 bits. There are never all 64, which
    /// could not be shifted out at once.
    #[inline(always)]
    fn fill(&mut self) {
        let bytes = (63 - self.count) / 8;
        match self.data.get(self.next..self.next + 8) {
            Some(eight) => {
                let eight = u64::from_be_bytes(eight.try_into().expect("eight bytes"));
                self.window |= eight >> self.count;
            }
            None => self.fill_at_the_end(),
        }
        self.next += bytes as usize;
        self.count += 8 * bytes;
    }

    #[inline(never)]
    fn fill_at_the_end(&mut self) {
        let mut eight = [0; 8];
        let rest = self.data.get(self.next..).unwrap_or(&[]);
        eight[..rest.len()].copy_from_slice(rest);
        self.window |= u64::from_be_bytes(eight) >> self.count;
    }

    #[inline(always)]
    fn skip(&mut self, count: u32) {
        self.window <<= count;
        self.count -= count;
    }

    /// Needs 32 bits in the window. `None` for a code that no encoder writes.
    #[inline(always)]
    fn number(&mut self, book: u8) -> Option<u32> {
        let book = usize::from(book);
        let short = SHORT[book][(self.window >> (64 - LOOKED_UP)) as usize];
        if short != 0 {
            self.skip(u32::from(short & 15));
            return Some(u32::from(short >> 4));
        }
        if self.window >> 44 == 0 {
            return None;
        }
        let (number, length) = BOOKS[book].read(self.window);
        self.skip(length);
        self.fill();
        Some(number)
    }

    /// With nothing but zeros in the window: whether they are those that fill
    /// the last bytes.
    fn is_at_end(&self) -> bool {
        let taken = 8 * self.next as i64 - i64::from(self.count);
        8 * self.data.len() as i64 - taken < 32
    }
}

/// Reads a plane of a slice of `1 << log2_blocks` blocks into `out`, block by
/// block, each coefficient at the place that `places` has for it. All of `out` is
/// 0 before.
///
/// Returns how many frequencies there can be coefficients of, or `None` if the
/// data is damaged.
pub fn read_coefficients(
    data: &[u8],
    log2_blocks: u32,
    places: &[u8; 64],
    out: &mut [[i16; 64]],
) -> Option<usize> {
    let blocks = 1usize << log2_blocks;
    let out = &mut out[..blocks];
    let mut bits = Bits { data, next: 0, window: 0, count: 0 };
    bits.fill();
    let sign = |number: u32| (number >> 1) as i32 ^ -((number & 1) as i32);

    let mut dc = sign(bits.number(FIRST_DC as u8)?);
    out[0][0] = dc as i16;
    let (mut before, mut size) = (0, FIRST_DC_STEP);
    for block in &mut out[1..] {
        bits.fill();
        let step = sign(bits.number(DC[size.min(3)])?);
        // The sign is told as whether it is that of the step before.
        let step = (step ^ before) - before;
        before = step >> 31;
        size = step.unsigned_abs() as usize;
        dc = dc.wrapping_add(step);
        block[0] = dc as i16;
    }

    let (mut run, mut level) = (FIRST_RUN, FIRST_LEVEL);
    let mut at = blocks - 1;
    let end = 64 * blocks;
    loop {
        bits.fill();
        if bits.window == 0 {
            if bits.is_at_end() {
                break;
            }
            return None;
        }
        run = bits.number(RUN[run.min(15)])? as usize;
        level = bits.number(LEVEL[level.min(8)])? as usize;
        let minus = (bits.window >> 63) as i32;
        bits.skip(1);
        at += run + 1;
        if at >= end {
            return None;
        }
        let place = usize::from(places[at >> log2_blocks]) & 63;
        out[at & (blocks - 1)][place] = (((level as i32 + 1) ^ -minus) + minus) as i16;
    }
    Some((at >> log2_blocks) + 1)
}

/// Numbers below this have their codes in tables for writing.
const TABLED: usize = 128;

/// The code of so many zeros after each number of them before: the bits times 32
/// and how many there are.
static RUN_CODES: [[u32; TABLED]; 16] = run_codes();

/// The same for a coefficient after one of each size, with its sign: the place is
/// what [`Signed`] is, less 2.
static LEVEL_CODES: [[u32; 2 * TABLED]; 9] = level_codes();

const fn run_codes() -> [[u32; TABLED]; 16] {
    let mut table = [[0; TABLED]; 16];
    let mut i = 0;
    while i < 16 * TABLED {
        let (bits, length) = BOOKS[RUN[i / TABLED] as usize].code((i % TABLED) as u32);
        table[i / TABLED][i % TABLED] = bits << 5 | length;
        i += 1;
    }
    table
}

const fn level_codes() -> [[u32; 2 * TABLED]; 9] {
    let mut table = [[0; 2 * TABLED]; 9];
    let mut i = 0;
    while i < 9 * 2 * TABLED {
        let value = (i % (2 * TABLED)) as u32;
        let (bits, length) = BOOKS[LEVEL[i / (2 * TABLED)] as usize].code(value / 2);
        table[i / (2 * TABLED)][value as usize] = ((bits << 1) | (value % 2)) << 5 | (length + 1);
        i += 1;
    }
    table
}

/// More bytes than a plane of a slice can need: 32 blocks of 64 coefficients of up
/// to 49 bits.
pub const MOST_BYTES: usize = 32 * 64 * 49 / 8;

/// Writes the bits of one plane of a slice.
struct BitWriter<'a> {
    out: &'a mut [u8; MOST_BYTES],
    at: usize,
    /// The bits that don't fill a byte yet, less than 8, at the top.
    window: u64,
    count: u32,
}

impl BitWriter<'_> {
    /// `length` is 1 to 56, and `bits` has no others.
    #[inline(always)]
    fn put(&mut self, bits: u64, length: u32) {
        self.count += length;
        self.window |= bits << (64 - self.count);
        // There is always room for them.
        if let Some(out) = self.out.get_mut(self.at..self.at + 8) {
            out.copy_from_slice(&self.window.to_be_bytes());
        }
        self.at += (self.count / 8) as usize;
        self.window <<= self.count & !7;
        self.count %= 8;
    }
}

/// A coefficient as the encoder has it: its size times 2, and 1 more if it is less
/// than 0.
pub type Signed = u16;

/// Writes a plane of a slice and returns how many bytes it has.
///
/// `dc` has the first coefficient of each block. `others` has the rest in the order
/// of the stream, all blocks for one place and then for the next, with zeros behind
/// them that fill the last 64.
#[inline(always)]
pub fn write_coefficients(dc: &[i16], others: &[[[Signed; 8]; 8]], out: &mut [u8; MOST_BYTES]) -> usize {
    let mut bits = BitWriter { out, at: 0, window: 0, count: 0 };
    let unsigned = |number: i32| ((number << 1) ^ (number >> 31)) as u32;
    let mut put = |book: usize, number: i32| {
        let (code, length) = BOOKS[book].code(unsigned(number));
        bits.put(code.into(), length);
    };
    put(FIRST_DC, dc[0].into());
    let (mut before, mut size) = (0, FIRST_DC_STEP);
    for pair in dc.windows(2) {
        let step = i32::from(pair[1]) - i32::from(pair[0]);
        put(DC[size.min(3)].into(), (step ^ before) - before);
        before = step >> 31;
        size = step.unsigned_abs() as usize;
    }

    let (mut run, mut level) = (FIRST_RUN, FIRST_LEVEL);
    // Behind the last coefficient that was not 0.
    let mut next = 0;
    for (i, group) in others.iter().enumerate() {
        // A bit for each that is not 0. Going from bit to bit is much faster than
        // looking at every coefficient.
        let mut there = 0;
        for (j, eight) in group.iter().enumerate() {
            let bytes = u64::from_le_bytes(eight.map(|value| u8::from(value != 0)));
            // This brings the lowest bits of all bytes together in the highest one.
            there |= (bytes.wrapping_mul(0x0102_0408_1020_4080) >> 56) << (8 * j);
        }
        while there != 0 {
            let place = there.trailing_zeros() as usize;
            there &= there - 1;
            let value = usize::from(group[place / 8][place % 8]) - 2;
            let zeros = 64 * i + place - next;
            next = 64 * i + place + 1;
            let codes = (&RUN_CODES[run.min(15)], &LEVEL_CODES[level.min(8)]);
            let (code, length) = match (codes.0.get(zeros), codes.1.get(value)) {
                (Some(&a), Some(&b)) => {
                    let (length, bits) = (b & 31, u64::from(b >> 5));
                    (u64::from(a >> 5) << length | bits, (a & 31) + length)
                }
                _ => long_code(run, level, zeros, value),
            };
            bits.put(code, length);
            (run, level) = (zeros, value / 2);
        }
    }
    // The bits of the last byte are there already, and zeros behind them.
    bits.at + usize::from(bits.count > 0)
}

#[cold]
fn long_code(run: usize, level: usize, zeros: usize, value: usize) -> (u64, u32) {
    let (a, a_length) = BOOKS[usize::from(RUN[run.min(15)])].code(zeros as u32);
    let (b, b_length) = BOOKS[usize::from(LEVEL[level.min(8)])].code(value as u32 / 2);
    let b = u64::from((b << 1) | (value as u32 % 2));
    (u64::from(a) << (b_length + 1) | b, a_length + b_length + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The words of the standard for its codes, bit by bit.
    fn code(last: u32, rice: u32, exp: u32, number: u32) -> String {
        let binary = |number: u32, count: u32| (0..count).rev().map(move |i| number >> i & 1);
        let digits = |bits: Vec<u32>| bits.iter().map(u32::to_string).collect::<String>();
        let steps = (last + 1) << rice;
        if number < steps {
            let mut bits = vec![0; (number >> rice) as usize];
            bits.push(1);
            bits.extend(binary(number % (1 << rice), rice));
            return digits(bits);
        }
        let sum = number - steps + (1 << exp);
        let more = sum.ilog2() - exp;
        let mut bits = vec![0; (last + 1 + more) as usize];
        bits.extend(binary(sum, more + 1 + exp));
        digits(bits)
    }

    #[test]
    fn codes_are_those_of_the_standard() {
        for (i, book) in BOOKS.iter().enumerate() {
            for number in (0..600).chain([4095, 8191, 20000]) {
                let (bits, length) = book.code(number);
                let expected = code(book.last, book.rice, book.exp, number);
                assert_eq!(format!("{bits:0length$b}", length = length as usize), expected, "{i} {number}");
                // With ones behind it, which must not matter.
                let window = (u64::from(bits) << (64 - length)) | ((1 << (64 - length)) - 1);
                assert_eq!(book.read(window), (number, length));
                let data = window.to_be_bytes();
                let mut bits = Bits { data: &data, next: 0, window: 0, count: 0 };
                bits.fill();
                assert_eq!(bits.number(i as u8), Some(number));
                assert_eq!(8 * bits.next as u32 - bits.count, length);
            }
        }
        // The exponential code of order 0 as the usual examples have it.
        assert_eq!([0, 1, 2, 3].map(|number| BOOKS[0].code(number)), [(1, 1), (2, 3), (3, 3), (4, 5)]);
    }
    #[test]
    fn coefficients_are_read_as_they_were_written() {
        let mut seed = 5_u32;
        let mut random = |most: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 8) % most
        };
        let places: [u8; 64] = std::array::from_fn(|i| i as u8);
        for round in 0..400 {
            let log2_blocks = round % 6;
            let blocks = 1usize << log2_blocks;
            // From nearly none to nearly all, small and as large as they get.
            let gap = [1, 2, 9, 200, 3000][round as usize % 5];
            let most = [2, 5, 80, 4200, 16000, 300, 1][round as usize % 7];
            let dc: Vec<i16> = (0..blocks).map(|_| (random(2 * most) as i32 - most as i32) as i16).collect();
            let mut others = vec![[[0; 8]; 8]; blocks];
            let mut expected = vec![[0; 64]; blocks];
            for (block, dc) in expected.iter_mut().zip(&dc) {
                block[0] = *dc;
            }
            for i in 0..63 * blocks {
                if random(gap) == 0 {
                    let (size, minus) = (1 + random(most) as i16, random(2));
                    others[i / 64][i / 8 % 8][i % 8] = (2 * size as u16) | minus as u16;
                    expected[i % blocks][1 + i / blocks] = if minus == 1 { -size } else { size };
                }
            }
            let mut out = [0xff; MOST_BYTES];
            let length = write_coefficients(&dc, &others, &mut out);
            let mut read = vec![[0; 64]; blocks];
            assert!(read_coefficients(&out[..length], log2_blocks, &places, &mut read).is_some());
            assert!(read == expected, "round {round}");
        }
    }
}
