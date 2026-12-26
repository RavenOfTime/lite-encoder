//! DEFLATE and zlib against streams made by zlib itself, against streams put
//! together bit by bit from RFC 1951, and against damage.

use lite_encoder::codec::deflate::{
    adler32, crc32, deflate, inflate, zlib_compress, zlib_expand, Effort,
};

const EFFORTS: [Effort; 3] = [Effort::Fast, Effort::Normal, Effort::Slow];

fn bytes(hex: &str) -> Vec<u8> {
    let digits: Vec<u8> = hex.chars().map(|c| c.to_digit(16).unwrap() as u8).collect();
    digits.chunks(2).map(|pair| pair[0] << 4 | pair[1]).collect()
}

/// What the zlib streams below hold.
fn lines() -> Vec<u8> {
    let line = |i: u32| format!("Six agents, one checkout. {}\n", i * i);
    (0..12).map(line).collect::<String>().into_bytes()
}

/// `lines()` from Python's zlib: at level 9, and with the fixed code.
const MATCHES: &str = "78da0bceac50484c4fcd2b29d651c8cf4b5548ce484dcece2f2dd15330e00ac629678847\
    ce048f9c253e33cdf0481a99e29134c6a7d3049f9d66f81c6b81cf97860678c3c7c8900b00a83072c3";
/// With the strategy Z_HUFFMAN_ONLY, which gives a block with its own codes.
const OWN_CODES: &str = "780105c1d18905210c05d07fabb8054898793b3becabc30a245c5484e4c30896bfe79471\
    501b2d56861ba19d3a7d87e04a651cd4468b95e14668a74edf21b8531907b5d16265b811daa9d377089e54c6416d\
    b458196e8476eaf41d826f2ae3a0365aac0c37423b75fa0ec1fda6320e6aa3c5ca7023b453a7ef107c7e531907b5\
    d16265b811daa9d377087ede54c6416db458196e8476eaf41d82e79bca38a88d162bc38dd04e9dbe43f03ea98c83\
    da68b132dc08edd4e93b047f772ae3a0365aac0c37423b75fa0ec17d5da98c83da68b132dc08edd4e93b04f7e74e\
    ffa83072c3";
/// With Z_SYNC_FLUSH after 40 bytes and Z_FULL_FLUSH at the end, each of which
/// leaves a stored block of length 0.
const FLUSHED: &str = "789c0aceac50484c4fcd2b29d651c8cf4b5548ce484dcece2f2dd15330e00a469203000000\
    ffff429533c423678247ce129f996678248d4cf1481ae3d36982cf4e337c8eb5c0e74b4303bce16364c805000000\
    ffff0300a83072c3";

#[test]
fn streams_from_zlib_expand() {
    for stream in [MATCHES, OWN_CODES, FLUSHED] {
        let mut stream = bytes(stream);
        assert_eq!(zlib_expand(&stream, 10_000).unwrap(), lines());
        // What follows a stream is not its business.
        stream.extend_from_slice(b"more");
        assert_eq!(zlib_expand(&stream, 10_000).unwrap(), lines());
    }
}

/// Puts DEFLATE data together, lowest bit first.
#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    count: usize,
}

impl Bits {
    fn put(&mut self, value: u32, bits: usize) -> &mut Self {
        for i in 0..bits {
            if self.count.is_multiple_of(8) {
                self.bytes.push(0);
            }
            *self.bytes.last_mut().unwrap() |= ((value >> i & 1) as u8) << (self.count % 8);
            self.count += 1;
        }
        self
    }

    /// A Huffman code, which starts with its highest bit.
    fn code(&mut self, code: u32, bits: usize) -> &mut Self {
        self.put(code.reverse_bits() >> (32 - bits), bits)
    }

    fn stored(&mut self, is_last: bool, data: &[u8]) -> &mut Self {
        self.put(u32::from(is_last), 1).put(0, 2);
        self.count = self.count.next_multiple_of(8);
        let length = data.len() as u16;
        self.bytes.extend_from_slice(&length.to_le_bytes());
        self.bytes.extend_from_slice(&(!length).to_le_bytes());
        self.bytes.extend_from_slice(data);
        self.count = 8 * self.bytes.len();
        self
    }

    /// Start a block with the fixed codes.
    fn fixed(&mut self, is_last: bool) -> &mut Self {
        self.put(u32::from(is_last), 1).put(1, 2)
    }

    /// In a block with the fixed codes, 258 bytes from the longest distance
    /// but `closer`.
    fn far_match(&mut self, closer: u32) -> &mut Self {
        self.code(0b1100_0101, 8).code(29, 5).put(8191 - closer, 13)
    }

    fn end(&mut self) -> Vec<u8> {
        self.code(0, 7);
        self.bytes.clone()
    }
}

fn noise(length: usize) -> Vec<u8> {
    let mut state = 7u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 24) as u8
    };
    (0..length).map(|_| next()).collect()
}

#[test]
fn the_longest_distance_reaches_the_first_byte() {
    let window = noise(32_768);
    let stream = |closer| {
        let mut bits = Bits::default();
        bits.stored(false, &window).stored(false, &[]).fixed(true).far_match(closer).end()
    };
    let expanded = inflate(&stream(0), 40_000).unwrap();
    assert!(expanded.data == [&window[..], &window[..258]].concat());
    let expanded = inflate(&stream(3), 40_000).unwrap();
    assert!(expanded.data == [&window[..], &window[3..261]].concat());
    // One byte less in the window, and the distance leads before the start.
    let early = Bits::default().stored(false, &window[1..]).fixed(true).far_match(0).end();
    assert!(inflate(&early, 40_000).is_err());
}

#[test]
fn our_matches_use_the_whole_window() {
    // The second copy can only be found at distance 32,768.
    let data = noise(32_768).repeat(3);
    let packed = deflate(&data, Effort::Normal);
    assert!(packed.len() < 33_500, "{}", packed.len());
    assert!(inflate(&packed, data.len()).unwrap().data == data);
    // One byte further apart there is nothing to find.
    let data = noise(32_769).repeat(2);
    let packed = deflate(&data, Effort::Normal);
    assert!(packed.len() > 65_000, "{}", packed.len());
    assert!(inflate(&packed, data.len()).unwrap().data == data);
}

#[test]
fn every_length_and_many_distances_come_back() {
    for effort in EFFORTS {
        let mut data = noise(300);
        for length in 3..=258 {
            let from = data.len() - 259 - length % 40;
            data.extend_from_within(from..from + length);
            data.extend_from_slice(&noise(length)[length - 2..]);
        }
        let packed = deflate(&data, effort);
        assert!(inflate(&packed, data.len()).unwrap().data == data, "{effort:?}");
    }
}

#[test]
fn incompressible_data_hardly_grows() {
    for length in [0, 1, 65_535, 65_536, 131_071, 300_000] {
        let data = noise(length);
        for effort in EFFORTS {
            let packed = deflate(&data, effort);
            assert!(packed.len() <= length + 5 * (length / 65_535 + 3), "{length} {effort:?}");
            assert!(inflate(&packed, length).unwrap().data == data);
        }
    }
}

#[test]
fn more_effort_gives_less_data() {
    let text: String = (0..9_000u64).map(|i| format!("{} ", i * i * i % 10_007)).collect();
    let sizes = EFFORTS.map(|effort| zlib_compress(text.as_bytes(), effort).len());
    assert!(sizes[0] > sizes[1] && sizes[1] >= sizes[2], "{sizes:?}");
    // Levels 1, 6 and 9 of zlib 1.3 make these of it.
    for (size, zlib) in sizes.into_iter().zip([22_371, 20_910, 20_910]) {
        assert!(size <= zlib + zlib / 100, "{size} against {zlib}");
    }
}

#[test]
fn damage_is_an_error_and_not_a_panic() {
    let whole = bytes(OWN_CODES);
    for length in 0..whole.len() {
        assert!(zlib_expand(&whole[..length], 10_000).is_err(), "{length} bytes");
    }
    for bit in 0..8 * whole.len() {
        let mut damaged = whole.clone();
        damaged[bit / 8] ^= 1 << (bit % 8);
        // The header says how hard zlib tried, which changes nothing, but
        // its checksum covers that.
        assert!(zlib_expand(&damaged, 10_000).is_err(), "bit {bit}");
    }
    let refused = |stream: &[u8]| inflate(stream, 10_000).is_err();
    assert!(refused(&[]));
    assert!(refused(Bits::default().put(0b111, 3).put(0, 32).bytes.as_slice()));
    let mut wrong_length = Bits::default().stored(true, b"abc").bytes.clone();
    wrong_length[3] ^= 1;
    assert!(refused(&wrong_length));
    // Lengths 286 and 287 and distances 30 and 31 have codes, but no meaning.
    for code in [0b1100_0110, 0b1100_0111] {
        assert!(refused(&Bits::default().stored(false, b"ab").fixed(true).code(code, 8).end()));
    }
    for code in [30, 31] {
        let mut bits = Bits::default();
        bits.stored(false, &[1; 9]).fixed(true).code(1, 7).code(code, 5);
        assert!(refused(&bits.put(0, 13).end()));
    }
    // A second code of one bit, but none that ends the block.
    let mut no_end = Bits::default();
    no_end.put(1, 1).put(2, 2).put(0, 5).put(0, 5).put(14, 4);
    for symbol in [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1] {
        no_end.put(u32::from(symbol == 18 || symbol == 1), 3);
    }
    // Lengths of 1 for symbols 0 and 1, then 256 lengths of 0.
    no_end.code(0, 1).code(0, 1).code(1, 1).put(127, 7).code(1, 1).put(106, 7);
    let error = inflate(&no_end.put(0, 32).bytes, 10_000).unwrap_err();
    assert!(error.to_string().contains("no code ends the block"), "{error}");
}

#[test]
fn output_stops_at_the_limit() {
    let data = vec![0u8; 5_000_000];
    let packed = zlib_compress(&data, Effort::Fast);
    assert!(packed.len() < 6_000);
    assert_eq!(zlib_expand(&packed, data.len()).unwrap().len(), data.len());
    for limit in [0, 1, 1000, 70_000, data.len() - 1] {
        assert!(zlib_expand(&packed, limit).is_err());
    }
    let stored = Bits::default().stored(true, &[9; 100]).bytes.clone();
    assert!(inflate(&stored, 99).is_err());
    let expanded = inflate(&stored, 100).unwrap();
    assert_eq!((expanded.data.len(), expanded.consumed), (100, 105));
}

#[test]
fn the_zlib_header_is_checked() {
    let good = zlib_compress(b"data", Effort::Normal);
    assert_eq!(good[0], 0x78);
    let refused = |change: fn(&mut Vec<u8>)| {
        let mut data = good.clone();
        change(&mut data);
        zlib_expand(&data, 100).is_err()
    };
    assert!(refused(|data| data[0] = 0x79));
    // Another method, a larger window and a dictionary, each with a fitting
    // check value.
    assert!(refused(|data| (data[0], data[1]) = (0x77, 0x85)));
    assert!(refused(|data| (data[0], data[1]) = (0x88, 0x1C)));
    assert!(refused(|data| (data[0], data[1]) = (0x78, 0xBB)));
    assert!(refused(|data| *data.last_mut().unwrap() ^= 1));
    assert!(!refused(|data| (data[0], data[1]) = (0x58, 0x85)));
}

#[test]
fn checksums_have_their_published_values() {
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
}
