//! What both directions share: the length and distance codes of RFC 1951,
//! clause 3.2.5, the order of the code length code (clause 3.2.7) and the
//! fixed code lengths (clause 3.2.6).

/// Literals and lengths, 0 to 285. 286 and 287 have places in the fixed code
/// but never occur.
pub(super) const LITERALS: usize = 286;
pub(super) const DISTANCES: usize = 30;
/// Ends a block.
pub(super) const END_OF_BLOCK: usize = 256;
/// The code of length 3, the first after the end of the block.
pub(super) const FIRST_LENGTH: usize = 257;
pub(super) const MIN_MATCH: usize = 3;
pub(super) const MAX_MATCH: usize = 258;
/// The longest distance, and the size of the window.
pub(super) const WINDOW: usize = 32_768;
/// The longest code in bits.
pub(super) const MAX_BITS: usize = 15;
/// The longest code of the code length code.
pub(super) const MAX_LENGTH_BITS: usize = 7;

/// The base length and extra bits of codes 257 to 285.
pub(super) const LENGTH_CODES: [(u16, u8); 29] = [
    (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0), (10, 0),
    (11, 1), (13, 1), (15, 1), (17, 1),
    (19, 2), (23, 2), (27, 2), (31, 2),
    (35, 3), (43, 3), (51, 3), (59, 3),
    (67, 4), (83, 4), (99, 4), (115, 4),
    (131, 5), (163, 5), (195, 5), (227, 5),
    (258, 0),
];

/// The base distance and extra bits of codes 0 to 29.
pub(super) const DISTANCE_CODES: [(u16, u8); DISTANCES] = [
    (1, 0), (2, 0), (3, 0), (4, 0),
    (5, 1), (7, 1), (9, 2), (13, 2),
    (17, 3), (25, 3), (33, 4), (49, 4),
    (65, 5), (97, 5), (129, 6), (193, 6),
    (257, 7), (385, 7), (513, 8), (769, 8),
    (1025, 9), (1537, 9), (2049, 10), (3073, 10),
    (4097, 11), (6145, 11), (8193, 12), (12289, 12),
    (16385, 13), (24577, 13),
];

/// The order in which the lengths of the code length code are stored.
pub(super) const LENGTH_ORDER: [usize; 19] =
    [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/// Code lengths of the fixed literal and length code.
pub(super) const FIXED_LITERALS: [u8; 288] = {
    let mut lengths = [8u8; 288];
    let mut i = 144;
    while i < 280 {
        lengths[i] = if i < 256 { 9 } else { 7 };
        i += 1;
    }
    lengths
};

/// Code lengths of the fixed distance code. Codes 30 and 31 never occur.
pub(super) const FIXED_DISTANCES: [u8; 32] = [5; 32];
