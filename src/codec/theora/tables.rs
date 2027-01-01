//! The fixed tables of the format.

/// The place of a coefficient, row by row, by its number in zigzag order (2.6).
pub const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, //
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, //
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, //
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// The same with rows and columns exchanged.
pub const TURNED_ZIGZAG: [u8; 64] = {
    let mut turned = [0; 64];
    let mut i = 0;
    while i < 64 {
        turned[i] = ZIGZAG[i] / 8 + ZIGZAG[i] % 8 * 8;
        i += 1;
    }
    turned
};

/// The order of the blocks in a superblock: column, and row from below (2.3).
pub const BLOCK_ORDER: [(u8, u8); 16] = [
    (0, 0), (1, 0), (1, 1), (0, 1), (0, 2), (0, 3), (1, 3), (1, 2), //
    (2, 2), (2, 3), (3, 3), (3, 2), (3, 1), (2, 1), (2, 0), (3, 0),
];

/// The order of the macroblocks in one (2.4).
pub const MACROBLOCK_ORDER: [(u8, u8); 4] = [(0, 0), (0, 1), (1, 1), (1, 0)];

/// The least that a quantiser can be, for DC and for the rest of the blocks
/// without and with a reference (6.4.3).
pub const LEAST_QUANTISERS: [[u16; 2]; 2] = [[16, 8], [32, 16]];

/// Lengths of runs after so many ones: the least, and the bits that are added
/// (7.2.1).
pub const LONG_RUNS: [(u32, u32); 7] = [(1, 0), (2, 1), (4, 1), (6, 2), (10, 3), (18, 4), (34, 12)];
/// The longest run. The next one can have the same value.
pub const LONGEST_RUN: u32 = 4129;
/// The same for runs in superblocks of which only a part is coded (7.2.2).
pub const SHORT_RUNS: [(u32, u32); 6] = [(1, 1), (3, 1), (5, 1), (7, 2), (11, 2), (15, 4)];

/// How a macroblock is predicted (7.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Mode {
    /// From the same place in the last picture.
    #[default]
    Still,
    Intra,
    /// With a vector of its own.
    Moved,
    /// With the last vector.
    Last,
    /// With the one before that.
    LastButOne,
    /// From the same place in the golden picture.
    Golden,
    GoldenMoved,
    /// Each block of luma has a vector.
    Four,
}

impl Mode {
    /// By their numbers in the format.
    pub const ALL: [Mode; 8] = [
        Mode::Still,
        Mode::Intra,
        Mode::Moved,
        Mode::Last,
        Mode::LastButOne,
        Mode::Golden,
        Mode::GoldenMoved,
        Mode::Four,
    ];
}

/// The modes by the length of their code, for schemes 1 to 6 (7.4).
pub const MODE_SCHEMES: [[Mode; 8]; 6] = {
    use Mode::{Four, Golden, GoldenMoved, Intra, Last, LastButOne, Moved, Still};
    [
        [Last, LastButOne, Moved, Still, Intra, Golden, GoldenMoved, Four],
        [Last, LastButOne, Still, Moved, Intra, Golden, GoldenMoved, Four],
        [Last, Moved, LastButOne, Still, Intra, Golden, GoldenMoved, Four],
        [Last, Moved, Still, LastButOne, Intra, Golden, GoldenMoved, Four],
        [Still, Last, LastButOne, Moved, Intra, Golden, GoldenMoved, Four],
        [Still, Golden, Last, LastButOne, Moved, Intra, GoldenMoved, Four],
    ]
};

/// The code of a part of a vector, -31 to 31: the bits, and how many (7.5.1).
pub const fn vector_code(value: i8) -> (u8, u8) {
    let sign = (value < 0) as u8;
    match value.unsigned_abs() {
        0 => (0b000, 3),
        // The only two whose last bit is not the sign.
        1 => (0b001 + sign, 3),
        2 => (0b0110 | sign, 4),
        3 => (0b1000 | sign, 4),
        size @ 4..8 => (0b10_1000 | (size - 4) << 1 | sign, 6),
        size @ 8..16 => (0b110_0000 | (size - 8) << 1 | sign, 7),
        size => (0b1110_0000 | (size - 16) << 1 | sign, 8),
    }
}

/// A part of a vector by the next eight bits, and the length of its code.
pub static VECTORS: [(i8, u8); 256] = {
    let mut table = [(0, 0); 256];
    let mut value = -31;
    while value < 32 {
        let (code, length) = vector_code(value);
        let mut rest = 0;
        while rest < 1usize << (8 - length) {
            table[((code as usize) << (8 - length)) | rest] = (value, length);
            rest += 1;
        }
        value += 1;
    }
    table
};

/// The first coefficient of each group of code tables (7.7.3).
pub const GROUPS: [usize; 5] = [0, 1, 6, 15, 28];

/// What a token stands for (7.7.1, 7.7.2), before the bits that follow its code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Token {
    /// So many blocks end, and as many more as `bits` say.
    End { least: u32, bits: u32 },
    /// Zeros, one more than `bits` say.
    Zeros { bits: u32 },
    /// Zeros and then a value. The bits are, in this order, a sign if `signed`,
    /// what is added to `size`, and what is added to `zeros`.
    Value { zeros: u32, zero_bits: u32, size: u32, size_bits: u32, signed: bool },
}

pub const TOKENS: [Token; 32] = {
    const fn end(least: u32, bits: u32) -> Token {
        Token::End { least, bits }
    }
    const fn value(size: u32, size_bits: u32) -> Token {
        Token::Value { zeros: 0, zero_bits: 0, size, size_bits, signed: true }
    }
    const fn after(zeros: u32, zero_bits: u32, size: u32, size_bits: u32) -> Token {
        Token::Value { zeros, zero_bits, size, size_bits, signed: true }
    }
    /// 9 to 12 have their sign in the code. That of 10 and 12 is a minus.
    const fn fixed(size: u32) -> Token {
        Token::Value { zeros: 0, zero_bits: 0, size, size_bits: 0, signed: false }
    }
    [
        end(1, 0),
        end(2, 0),
        end(3, 0),
        end(4, 2),
        end(8, 3),
        end(16, 4),
        // 0 stands for all blocks that are left.
        end(0, 12),
        Token::Zeros { bits: 3 },
        Token::Zeros { bits: 6 },
        fixed(1),
        fixed(1),
        fixed(2),
        fixed(2),
        value(3, 0),
        value(4, 0),
        value(5, 0),
        value(6, 0),
        value(7, 1),
        value(9, 2),
        value(13, 3),
        value(21, 4),
        value(37, 5),
        value(69, 9),
        after(1, 0, 1, 0),
        after(2, 0, 1, 0),
        after(3, 0, 1, 0),
        after(4, 0, 1, 0),
        after(5, 0, 1, 0),
        after(6, 2, 1, 0),
        after(10, 3, 1, 0),
        after(1, 0, 2, 1),
        after(2, 1, 2, 1),
    ]
};

/// Whether a token stands for a negative value by itself.
pub const fn is_negative(token: usize) -> bool {
    token == 10 || token == 12
}

impl Token {
    /// How many bits follow the code.
    pub const fn extra_bits(self) -> u32 {
        match self {
            Token::End { bits, .. } | Token::Zeros { bits } => bits,
            Token::Value { zero_bits, size_bits, signed, .. } => zero_bits + size_bits + signed as u32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_orders_are_the_drawings_of_the_specification() {
        // Figures 2.4 and 2.6, from below.
        let drawn = [[0, 1, 14, 15], [3, 2, 13, 12], [4, 7, 8, 11], [5, 6, 9, 10]];
        for (number, &(x, y)) in BLOCK_ORDER.iter().enumerate() {
            assert_eq!(drawn[usize::from(y)][usize::from(x)], number);
        }
        for (number, &(x, y)) in MACROBLOCK_ORDER.iter().enumerate() {
            assert_eq!([[0, 3], [1, 2]][usize::from(y)][usize::from(x)], number);
        }
        // Some numbers of figure 2.8.
        for (number, row, column) in [(5, 0, 2), (20, 5, 0), (24, 3, 3), (42, 1, 7), (57, 7, 4), (58, 7, 5), (62, 7, 6)] {
            assert_eq!(ZIGZAG[number], row * 8 + column);
            assert_eq!(TURNED_ZIGZAG[number], column * 8 + row);
        }
        let mut places = ZIGZAG;
        places.sort_unstable();
        assert!(places.iter().enumerate().all(|(i, &place)| i == usize::from(place)));
    }

    #[test]
    fn the_codes_of_vectors_are_those_of_the_table() {
        for (code, length, value) in [
            (0b000, 3, 0),
            (0b001, 3, 1),
            (0b010, 3, -1),
            (0b0110, 4, 2),
            (0b1001, 4, -3),
            (0b101000, 6, 4),
            (0b101111, 6, -7),
            (0b1100000, 7, 8),
            (0b1101111, 7, -15),
            (0b11100000, 8, 16),
            (0b11111111, 8, -31),
        ] {
            assert_eq!(VECTORS[code << (8 - length)], (value, length as u8), "{code:b}");
        }
        assert!(VECTORS.iter().all(|&(_, length)| length > 0));
    }

    #[test]
    fn tokens_have_the_bits_of_table_7_38() {
        let bits = [
            0, 0, 0, 2, 3, 4, 12, 3, 6, 0, 0, 0, 0, 1, 1, 1, 1, 2, 3, 4, 5, 6, 10, 1, 1, 1, 1, 1, 3, 4, 2, 3,
        ];
        assert_eq!(TOKENS.map(Token::extra_bits), bits);
    }
}
