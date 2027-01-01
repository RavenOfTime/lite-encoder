//! The codings of fax machines, for pages of black and white in TIFF files: ITU-T
//! T.4 with rows on their own (Modified Huffman) or after the row above (Modified
//! READ), and T.6. Only to read.

/// T.4, tables 2/T.4 and 3a/T.4: the codes for runs of white, by their length. Up to
/// 63 they end a run, the multiples of 64 go in front of one of those.
const WHITE: [(u16, &str); 91] = [
    (0, "00110101"), (1, "000111"), (2, "0111"), (3, "1000"), (4, "1011"), (5, "1100"),
    (6, "1110"), (7, "1111"), (8, "10011"), (9, "10100"), (10, "00111"), (11, "01000"),
    (12, "001000"), (13, "000011"), (14, "110100"), (15, "110101"), (16, "101010"),
    (17, "101011"), (18, "0100111"), (19, "0001100"), (20, "0001000"), (21, "0010111"),
    (22, "0000011"), (23, "0000100"), (24, "0101000"), (25, "0101011"), (26, "0010011"),
    (27, "0100100"), (28, "0011000"), (29, "00000010"), (30, "00000011"), (31, "00011010"),
    (32, "00011011"), (33, "00010010"), (34, "00010011"), (35, "00010100"), (36, "00010101"),
    (37, "00010110"), (38, "00010111"), (39, "00101000"), (40, "00101001"), (41, "00101010"),
    (42, "00101011"), (43, "00101100"), (44, "00101101"), (45, "00000100"), (46, "00000101"),
    (47, "00001010"), (48, "00001011"), (49, "01010010"), (50, "01010011"), (51, "01010100"),
    (52, "01010101"), (53, "00100100"), (54, "00100101"), (55, "01011000"), (56, "01011001"),
    (57, "01011010"), (58, "01011011"), (59, "01001010"), (60, "01001011"), (61, "00110010"),
    (62, "00110011"), (63, "00110100"), (64, "11011"), (128, "10010"), (192, "010111"),
    (256, "0110111"), (320, "00110110"), (384, "00110111"), (448, "01100100"),
    (512, "01100101"), (576, "01101000"), (640, "01100111"), (704, "011001100"),
    (768, "011001101"), (832, "011010010"), (896, "011010011"), (960, "011010100"),
    (1024, "011010101"), (1088, "011010110"), (1152, "011010111"), (1216, "011011000"),
    (1280, "011011001"), (1344, "011011010"), (1408, "011011011"), (1472, "010011000"),
    (1536, "010011001"), (1600, "010011010"), (1664, "011000"), (1728, "010011011"),
];

/// The same for black.
const BLACK: [(u16, &str); 91] = [
    (0, "0000110111"), (1, "010"), (2, "11"), (3, "10"), (4, "011"), (5, "0011"), (6, "0010"),
    (7, "00011"), (8, "000101"), (9, "000100"), (10, "0000100"), (11, "0000101"),
    (12, "0000111"), (13, "00000100"), (14, "00000111"), (15, "000011000"),
    (16, "0000010111"), (17, "0000011000"), (18, "0000001000"), (19, "00001100111"),
    (20, "00001101000"), (21, "00001101100"), (22, "00000110111"), (23, "00000101000"),
    (24, "00000010111"), (25, "00000011000"), (26, "000011001010"), (27, "000011001011"),
    (28, "000011001100"), (29, "000011001101"), (30, "000001101000"), (31, "000001101001"),
    (32, "000001101010"), (33, "000001101011"), (34, "000011010010"), (35, "000011010011"),
    (36, "000011010100"), (37, "000011010101"), (38, "000011010110"), (39, "000011010111"),
    (40, "000001101100"), (41, "000001101101"), (42, "000011011010"), (43, "000011011011"),
    (44, "000001010100"), (45, "000001010101"), (46, "000001010110"), (47, "000001010111"),
    (48, "000001100100"), (49, "000001100101"), (50, "000001010010"), (51, "000001010011"),
    (52, "000000100100"), (53, "000000110111"), (54, "000000111000"), (55, "000000100111"),
    (56, "000000101000"), (57, "000001011000"), (58, "000001011001"), (59, "000000101011"),
    (60, "000000101100"), (61, "000001011010"), (62, "000001100110"), (63, "000001100111"),
    (64, "0000001111"), (128, "000011001000"), (192, "000011001001"), (256, "000001011011"),
    (320, "000000110011"), (384, "000000110100"), (448, "000000110101"),
    (512, "0000001101100"), (576, "0000001101101"), (640, "0000001001010"),
    (704, "0000001001011"), (768, "0000001001100"), (832, "0000001001101"),
    (896, "0000001110010"), (960, "0000001110011"), (1024, "0000001110100"),
    (1088, "0000001110101"), (1152, "0000001110110"), (1216, "0000001110111"),
    (1280, "0000001010010"), (1344, "0000001010011"), (1408, "0000001010100"),
    (1472, "0000001010101"), (1536, "0000001011010"), (1600, "0000001011011"),
    (1664, "0000001100100"), (1728, "0000001100101"),
];

/// Table 3b/T.4: longer runs of either colour.
const LONG: [(u16, &str); 13] = [
    (1792, "00000001000"), (1856, "00000001100"), (1920, "00000001101"),
    (1984, "000000010010"), (2048, "000000010011"), (2112, "000000010100"),
    (2176, "000000010101"), (2240, "000000010110"), (2304, "000000010111"),
    (2368, "000000011100"), (2432, "000000011101"), (2496, "000000011110"),
    (2560, "000000011111"),
];

/// The longest code, but for the one at the end of a row.
const LONGEST: u32 = 13;

/// By the next 13 bits: the length of the run, and how long the code is, 0 for none.
type Codes = Vec<(u16, u8)>;

fn codes(colour: &[(u16, &str)]) -> Codes {
    let mut table = vec![(0, 0); 1 << LONGEST];
    for &(run, code) in colour.iter().chain(&LONG) {
        let bits = code.len() as u32;
        let value = usize::from_str_radix(code, 2).unwrap_or(0) << (LONGEST - bits);
        table[value..value + (1 << (LONGEST - bits))].fill((run, bits as u8));
    }
    table
}

/// Reads from the highest bit on, and zeros behind the end.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn peek(&self, count: u32) -> usize {
        let first = self.at / 8;
        let value = (first..first + 4)
            .fold(0_u32, |value, i| value << 8 | u32::from(self.data.get(i).copied().unwrap_or(0)));
        (value << (self.at % 8) >> (32 - count)) as usize
    }

    fn is_at_end(&self) -> bool {
        self.at >= self.data.len() * 8
    }

    fn align(&mut self) {
        self.at = self.at.next_multiple_of(8);
    }

    /// Go behind the mark for the end of a row, eleven zeros or more and a one, if it
    /// comes next.
    fn skip_mark(&mut self) -> bool {
        let start = self.at;
        while !self.is_at_end() && self.peek(1) == 0 {
            self.at += 1;
        }
        let is_mark = self.at - start >= 11 && !self.is_at_end();
        self.at = if is_mark { self.at + 1 } else { start };
        is_mark
    }
}

/// What the rows are coded with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coding {
    /// Each on its own from the start of a byte on, without marks: TIFF's 2.
    Rows,
    /// T.4 with marks between the rows, and with rows that go by the one above if the
    /// flag is set: TIFF's 3.
    T4 { has_two_dimensions: bool },
    /// T.6: TIFF's 4.
    T6,
}

/// Decode so many rows of a page into bytes that are 1 for black. Rows that are
/// damaged or missing are as far as they go, the rest is white.
pub fn decode(data: &[u8], coding: Coding, width: usize, height: usize) -> Vec<u8> {
    let codes = [codes(&WHITE), codes(&BLACK)];
    let mut bits = Bits { data, at: 0 };
    let mut out = vec![0; width * height];
    // Where the colour changes in the row above, which is white before the first.
    let mut above: Vec<usize> = Vec::new();
    let mut row: Vec<usize> = Vec::new();
    for pixels in out.chunks_exact_mut(width.max(1)) {
        row.clear();
        let is_whole = match coding {
            Coding::Rows => {
                bits.align();
                on_its_own(&mut bits, &codes, width, &mut row)
            }
            Coding::T4 { has_two_dimensions } => {
                bits.skip_mark();
                let is_alone = !has_two_dimensions || {
                    let flag = bits.peek(1);
                    bits.at += 1;
                    flag == 1
                };
                let is_whole = if is_alone {
                    on_its_own(&mut bits, &codes, width, &mut row)
                } else {
                    after_another(&mut bits, &codes, width, &above, &mut row)
                };
                // A damaged row costs no more than itself.
                if !is_whole {
                    while !bits.is_at_end() && !bits.skip_mark() {
                        bits.at += 1;
                    }
                }
                true
            }
            Coding::T6 => after_another(&mut bits, &codes, width, &above, &mut row),
        };
        // The changes come in pairs, to black and back.
        for pair in row.chunks(2) {
            let end = pair.get(1).copied().unwrap_or(width).min(width);
            if pair[0] < end {
                pixels[pair[0]..end].fill(1);
            }
        }
        if bits.is_at_end() || !is_whole {
            break;
        }
        // Runs of no length are no changes for the row below.
        above.clear();
        for &change in &row {
            if above.last() == Some(&change) {
                above.pop();
            } else {
                above.push(change);
            }
        }
    }
    out
}

/// The length of a run: any number of the codes for multiples of 64, and one of the
/// others.
fn run(bits: &mut Bits, codes: &Codes) -> Option<usize> {
    let mut sum = 0;
    loop {
        let (run, length) = codes[bits.peek(LONGEST)];
        if length == 0 || bits.is_at_end() || sum > 1 << 16 {
            return None;
        }
        bits.at += usize::from(length);
        sum += usize::from(run);
        if run < 64 {
            return Some(sum);
        }
    }
}

/// A row of runs, white first. Returns whether it is whole.
fn on_its_own(bits: &mut Bits, codes: &[Codes; 2], width: usize, row: &mut Vec<usize>) -> bool {
    let mut at = 0;
    let mut is_black = false;
    while at < width {
        let Some(run) = run(bits, &codes[usize::from(is_black)]) else { return false };
        at += run;
        row.push(at.min(width));
        is_black = !is_black;
    }
    true
}

/// A row that says where its colours change against the row above (T.4, clause 4.2).
fn after_another(
    bits: &mut Bits,
    codes: &[Codes; 2],
    width: usize,
    above: &[usize],
    row: &mut Vec<usize>,
) -> bool {
    // The standard's a0, which starts in front of the first pixel.
    let mut at = 0;
    let mut is_start = true;
    // The first change above that can still be meant.
    let mut from = 0;
    while at < width {
        let is_black = row.len() % 2 == 1;
        // b1: the first change above to the right of a0 to the other colour, and b2,
        // the one behind it. Changes to black have even places.
        while above.get(from).is_some_and(|&change| change < at || (change == at && !is_start)) {
            from += 1;
        }
        let first = from + usize::from((from % 2 == 1) != is_black);
        let change = |i: usize| above.get(first + i).copied().unwrap_or(width);
        let (next, behind) = (change(0), change(1));
        let code = bits.peek(7);
        // How long the code is, and how far the change lies from the one above.
        let (length, step) = match code {
            0b1000000.. => (1, 0),
            0b0110000..=0b0111111 => (3, 1),
            0b0100000..=0b0101111 => (3, -1),
            0b0010000..=0b0011111 => {
                // Two runs as they are.
                bits.at += 3;
                for i in [0, 1] {
                    let Some(run) = run(bits, &codes[usize::from(is_black) ^ i]) else { return false };
                    at = (at + run).min(width);
                    row.push(at);
                }
                is_start = false;
                continue;
            }
            0b0001000..=0b0001111 => {
                // The run goes on below what is above.
                bits.at += 4;
                at = behind;
                is_start = false;
                continue;
            }
            0b0000110 | 0b0000111 => (6, 2),
            0b0000100 | 0b0000101 => (6, -2),
            0b0000011 => (7, 3),
            0b0000010 => (7, -3),
            // The end of the page, or something that isn't there.
            _ => return false,
        };
        let to = next.saturating_add_signed(step).min(width);
        if to < at || bits.is_at_end() {
            return false;
        }
        bits.at += length;
        at = to;
        row.push(at);
        is_start = false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_code_is_the_start_of_another() {
        for colour in [&WHITE, &BLACK] {
            let all: Vec<&str> = colour.iter().chain(&LONG).map(|&(_, code)| code).collect();
            for (i, code) in all.iter().enumerate() {
                let others = all.iter().enumerate().filter(|&(other, _)| other != i);
                assert!(others.clone().all(|(_, other)| !other.starts_with(code)), "{code}");
            }
            // Together with the zeros that start a mark, hardly any are left over.
            let used: f64 = all.iter().map(|code| 0.5_f64.powi(code.len() as i32)).sum();
            assert!(used < 1.0 && used > 0.96, "{used}");
        }
    }

    #[test]
    fn a_row_of_runs() {
        // 3 white, 2 black, 70 white and 5 black.
        let bits = "1000".to_string() + "11" + "11011" + "1110" + "0011";
        let mut data: Vec<u8> = Vec::new();
        for byte in bits.as_bytes().chunks(8) {
            let value = byte.iter().fold(0, |sum, bit| sum << 1 | (bit - b'0'));
            data.push(value << (8 - byte.len()));
        }
        data.push(0);
        let row = decode(&data, Coding::Rows, 80, 1);
        let black: Vec<usize> = (0..80).filter(|&x| row[x] == 1).collect();
        assert_eq!(black, [3, 4, 75, 76, 77, 78, 79]);
    }
}
