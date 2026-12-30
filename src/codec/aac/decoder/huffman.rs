//! Huffman decoding of ISO/IEC 14496-3, subpart 4: scale factor differences
//! (`hcod_sf`, section 4.6.2) and spectral codewords (`hcod`, sign bits and
//! `hcod_esc`, sections 4.6.3.1 and 4.6.3.2), using the codebooks of Annex
//! 4.A.

use std::sync::OnceLock;

use super::bits::BitReader;
use super::huffman_tables::{SCALE_FACTOR, SPECTRUM};
use crate::Error;

/// Marks a branch that ends in a symbol. The symbol is in the low bits.
const LEAF: u32 = 1 << 31;

/// A codebook as a binary tree. Node 0 is the root; each node holds the
/// branch for a 0 bit and for a 1 bit. A branch of 0 leads nowhere (no
/// branch points back at the root), anything with [`LEAF`] set is a symbol,
/// and anything else is the index of the next node.
pub(crate) struct Tree {
    nodes: Vec<[u32; 2]>,
}

impl Tree {
    fn build<C: Copy + Into<u32>>(codes: &[(u8, C)]) -> Tree {
        let mut nodes = vec![[0u32; 2]];
        for (symbol, &(length, code)) in codes.iter().enumerate() {
            let code: u32 = code.into();
            let mut node = 0usize;
            for i in (0..u32::from(length)).rev() {
                let bit = ((code >> i) & 1) as usize;
                if i == 0 {
                    debug_assert_eq!(nodes[node][bit], 0, "codebook is not prefix free");
                    nodes[node][bit] = LEAF | symbol as u32;
                } else {
                    if nodes[node][bit] == 0 {
                        nodes.push([0, 0]);
                        nodes[node][bit] = (nodes.len() - 1) as u32;
                    }
                    debug_assert_eq!(nodes[node][bit] & LEAF, 0, "codebook is not prefix free");
                    node = nodes[node][bit] as usize;
                }
            }
        }
        Tree { nodes }
    }

    /// Read one codeword and return its symbol.
    pub(crate) fn decode(&self, r: &mut BitReader<'_>) -> Result<u32, Error> {
        let mut node = 0usize;
        // No codeword is as long as a window.
        let window = r.window();
        for length in 1.. {
            let next = self.nodes[node][(window << (length - 1) >> 63) as usize];
            if next & LEAF != 0 {
                r.skip(length)?;
                return Ok(next & !LEAF);
            }
            if next == 0 {
                return Err(Error::Decode("AAC Huffman codeword not in its codebook".into()));
            }
            node = next as usize;
        }
        unreachable!("every branch ends");
    }
}

/// How many bits are looked up at once. Few codewords are longer.
const LOOK: u32 = 11;

/// What the next [`LOOK`] bits say: the length of the codeword that they start
/// with in the low 4 bits, and above [`SPECIAL`] the place of what it stands
/// for. The length is 0 if they don't hold all of the codeword.
type Places = [u16; 1 << LOOK];

/// Set for codewords that take more than looking them up: long ones, and those
/// with escapes behind them.
const SPECIAL: u16 = 1 << 4;

/// Puts a codeword of `length` bits for the thing at `place` into `places`,
/// if it is short enough.
fn put(places: &mut Places, length: u32, code: u32, place: usize, special: u16) {
    if length <= LOOK {
        let rest = LOOK - length;
        let first = (code << rest) as usize;
        places[first..first + (1 << rest)].fill((place << 5) as u16 | special | length as u16);
    }
}

/// A spectrum codebook with `D` values per codeword, for reading many of them.
struct Book<const D: usize> {
    places: Box<Places>,
    /// The values with their signs. As many as there are places, so that no
    /// place needs to be checked.
    values: Box<[[i32; D]; 1 << 11]>,
}

impl<const D: usize> Book<D> {
    /// Codebook `codebook`, 1 to 11, with the sign bits as part of each
    /// codeword.
    fn new(codebook: u8) -> Self {
        let index = usize::from(codebook) - 1;
        let mut places = Box::new([SPECIAL; 1 << LOOK]);
        let mut values = Box::new([[0; D]; 1 << 11]);
        let mut place = 0;
        for (symbol, &(length, code)) in SPECTRUM[index].iter().enumerate() {
            let mut plain = [0; D];
            unpack(SHAPES[index], symbol as i32, &mut plain);
            let special = if codebook == 11 && plain.contains(&ESCAPED) { SPECIAL } else { 0 };
            let count = if SHAPES[index].unsigned { plain.iter().filter(|&&v| v != 0).count() as u32 } else { 0 };
            for signs in 0..1u32 << count {
                // The first sign bit belongs to the first value that needs one.
                let mut left = count;
                values[place] = plain.map(|value| {
                    if count == 0 || value == 0 {
                        return value;
                    }
                    left -= 1;
                    if signs >> left & 1 == 1 { -value } else { value }
                });
                put(&mut places, u32::from(length) + count, u32::from(code) << count | signs, place, special);
                place += 1;
            }
        }
        Book { places, values }
    }

    /// Fill `lines` with the values of as many codewords as that takes.
    fn read(&self, codebook: u8, r: &mut BitReader<'_>, lines: &mut [i32]) -> Result<(), Error> {
        // As many codewords as a window holds for certain.
        const GROUP: usize = 57 / LOOK as usize;
        for group in lines.as_chunks_mut::<D>().0.chunks_mut(GROUP) {
            let mut window = r.window();
            let mut used = 0;
            for values in group {
                let place = self.places[(window >> (64 - LOOK)) as usize];
                let length = place & (SPECIAL - 1);
                *values = self.values[usize::from(place >> 5)];
                window <<= length;
                used += usize::from(length);
                if place & SPECIAL != 0 {
                    r.skip(used)?;
                    if length == 0 {
                        spectral_values(codebook, r, values)?;
                    } else {
                        read_escapes(r, values)?;
                    }
                    window = r.window();
                    used = 0;
                }
            }
            r.skip(used)?;
        }
        Ok(())
    }
}

/// The scale factor tree and the 11 spectrum trees, built once.
struct Trees {
    scale_factor: Tree,
    /// Places are symbols here.
    scale_factor_places: Box<Places>,
    spectrum: Vec<Tree>,
    /// Codebooks 1 to 4, and 5 to 11.
    fours: [Book<4>; 4],
    pairs: [Book<2>; 7],
}

fn trees() -> &'static Trees {
    static TREES: OnceLock<Trees> = OnceLock::new();
    TREES.get_or_init(|| Trees {
        scale_factor: Tree::build(&SCALE_FACTOR),
        scale_factor_places: {
            let mut places = Box::new([SPECIAL; 1 << LOOK]);
            for (symbol, &(length, code)) in SCALE_FACTOR.iter().enumerate() {
                put(&mut places, u32::from(length), code, symbol, 0);
            }
            places
        },
        spectrum: SPECTRUM.iter().map(|book| Tree::build(book)).collect(),
        fours: std::array::from_fn(|index| Book::new(index as u8 + 1)),
        pairs: std::array::from_fn(|index| Book::new(index as u8 + 5)),
    })
}

/// `hcod_sf`: a scale factor difference, -60 to 60.
pub(crate) fn scale_factor_difference(r: &mut BitReader<'_>) -> Result<i32, Error> {
    let trees = trees();
    let place = trees.scale_factor_places[(r.window() >> (64 - LOOK)) as usize];
    let symbol = if place == SPECIAL {
        trees.scale_factor.decode(r)?
    } else {
        r.skip(usize::from(place & (SPECIAL - 1)))?;
        u32::from(place >> 5)
    };
    Ok(symbol as i32 - 60)
}

/// The escape codebook's largest magnitude: 2^13 - 1.
pub(crate) const MAX_ESCAPE: i32 = 8191;

/// The shape of spectrum codebook 1 to 11 (table 4.152).
#[derive(Clone, Copy)]
struct Shape {
    /// Values per codeword: 4 or 2.
    dimension: usize,
    /// Sign bits follow the codeword instead of being part of it.
    unsigned: bool,
    /// Largest magnitude a codeword holds.
    largest: i32,
}

const SHAPES: [Shape; 11] = [
    Shape { dimension: 4, unsigned: false, largest: 1 },
    Shape { dimension: 4, unsigned: false, largest: 1 },
    Shape { dimension: 4, unsigned: true, largest: 2 },
    Shape { dimension: 4, unsigned: true, largest: 2 },
    Shape { dimension: 2, unsigned: false, largest: 4 },
    Shape { dimension: 2, unsigned: false, largest: 4 },
    Shape { dimension: 2, unsigned: true, largest: 7 },
    Shape { dimension: 2, unsigned: true, largest: 7 },
    Shape { dimension: 2, unsigned: true, largest: 12 },
    Shape { dimension: 2, unsigned: true, largest: 12 },
    Shape { dimension: 2, unsigned: true, largest: 16 },
];

/// The values of `symbol`, which counts in base `modulus`, most significant
/// value first. Without the signs where these are sent on their own.
fn unpack(shape: Shape, symbol: i32, out: &mut [i32]) {
    let (modulus, offset) = if shape.unsigned {
        (shape.largest + 1, 0)
    } else {
        (2 * shape.largest + 1, shape.largest)
    };
    let mut rest = symbol;
    for slot in out[..shape.dimension].iter_mut().rev() {
        *slot = rest % modulus - offset;
        rest /= modulus;
    }
}

/// Fill `lines` with the values of codewords of `codebook` (1 to 11), like
/// [`spectral_values`] for each of them.
pub(crate) fn spectral_lines(codebook: u8, r: &mut BitReader<'_>, lines: &mut [i32]) -> Result<(), Error> {
    let trees = trees();
    match codebook {
        ..5 => trees.fours[usize::from(codebook) - 1].read(codebook, r, lines),
        _ => trees.pairs[usize::from(codebook) - 5].read(codebook, r, lines),
    }
}

/// Read one spectral codeword of `codebook` (1 to 11) with its sign bits and
/// escapes, and write its 4 or 2 quantised values into `out`.
pub(crate) fn spectral_values(
    codebook: u8,
    r: &mut BitReader<'_>,
    out: &mut [i32],
) -> Result<(), Error> {
    let index = usize::from(codebook) - 1;
    let shape = SHAPES[index];
    let symbol = trees().spectrum[index].decode(r)? as i32;
    unpack(shape, symbol, out);

    if shape.unsigned {
        for value in out[..shape.dimension].iter_mut() {
            if *value != 0 && r.read_bit()? {
                *value = -*value;
            }
        }
    }

    if codebook == 11 {
        read_escapes(r, &mut out[..2])?;
    }
    Ok(())
}

/// What stands in codebook 11 for a value that follows on its own.
const ESCAPED: i32 = 16;

fn read_escapes(r: &mut BitReader<'_>, values: &mut [i32]) -> Result<(), Error> {
    for value in values {
        if value.abs() == ESCAPED {
            let magnitude = escape(r)?;
            *value = if *value < 0 { -magnitude } else { magnitude };
        }
    }
    Ok(())
}

/// `hcod_esc`: a run of N one bits ended by a zero, then an N + 4 bit word.
/// The value is 2^(N+4) plus the word. N is at most 8, so the largest value
/// is 8191.
fn escape(r: &mut BitReader<'_>) -> Result<i32, Error> {
    let window = r.window();
    let prefix = window.leading_ones();
    if prefix > 8 {
        return Err(Error::Decode("AAC escape value is longer than 13 bits".into()));
    }
    let width = prefix + 4;
    let word = (window << (prefix + 1)) >> (64 - width);
    r.skip((prefix + 1 + width) as usize)?;
    Ok((1 << width) + word as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pack `(value, bit count)` fields into bytes, most significant first.
    fn pack(fields: &[(u32, u32)]) -> Vec<u8> {
        let mut bits = Vec::new();
        for &(value, count) in fields {
            for i in (0..count).rev() {
                bits.push(((value >> i) & 1) as u8);
            }
        }
        bits.chunks(8)
            .map(|c| c.iter().enumerate().fold(0u8, |b, (i, &bit)| b | bit << (7 - i)))
            .collect()
    }

    #[test]
    fn every_codebook_is_prefix_free_and_complete() {
        // Kraft sum of exactly 1: no codeword is a prefix of another (checked
        // by the tree builder) and no bit pattern is left without a symbol.
        let books: Vec<Vec<(u8, u32)>> = std::iter::once(SCALE_FACTOR.to_vec())
            .chain(
                SPECTRUM
                    .iter()
                    .map(|b| b.iter().map(|&(l, c)| (l, u32::from(c))).collect()),
            )
            .collect();
        for book in &books {
            let kraft: f64 = book.iter().map(|&(l, _)| 0.5f64.powi(i32::from(l))).sum();
            assert!((kraft - 1.0).abs() < 1e-12, "Kraft sum {kraft}");
            let tree = Tree::build(book);
            for (symbol, &(length, code)) in book.iter().enumerate() {
                let bytes = pack(&[(code, u32::from(length))]);
                let mut r = BitReader::new(&bytes);
                assert_eq!(tree.decode(&mut r).unwrap(), symbol as u32);
                assert_eq!(r.position(), usize::from(length));
            }
        }
    }

    /// Bytes that are ones more often than not, for long escapes, or not.
    fn random_bytes(state: &mut u32, length: usize, mostly_ones: bool) -> Vec<u8> {
        let mut next = || {
            *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (*state >> 23) as u8
        };
        (0..length).map(|_| if mostly_ones { next() | next() } else { next() }).collect()
    }

    #[test]
    fn many_codewords_are_read_like_single_ones() {
        let mut state = 5;
        for round in 0..400 {
            let bytes = random_bytes(&mut state, 60 + round % 7, round % 2 == 1);
            for codebook in 1..=11 {
                // Starting anywhere in a byte, up to the end of the data.
                let mut single = BitReader::new(&bytes);
                single.skip(round % 9).unwrap();
                let mut many = BitReader::new(&bytes);
                many.skip(round % 9).unwrap();
                loop {
                    let mut lines = [0; 32];
                    let got = spectral_lines(codebook, &mut many, &mut lines).map_err(|e| e.to_string());
                    let dimension = SHAPES[usize::from(codebook) - 1].dimension;
                    let mut expected = [0; 32];
                    let read = expected.chunks_mut(dimension).try_for_each(|v| spectral_values(codebook, &mut single, v));
                    assert_eq!(got, read.map_err(|e| e.to_string()), "codebook {codebook}");
                    if got.is_err() {
                        break;
                    }
                    assert_eq!(lines, expected, "codebook {codebook}");
                    assert_eq!(many.position(), single.position());
                }
            }
        }
    }

    #[test]
    fn scale_factors_are_read_like_the_tree_does() {
        let mut state = 6;
        for round in 0..200 {
            let bytes = random_bytes(&mut state, 40, round % 2 == 1);
            let (mut quick, mut slow) = (BitReader::new(&bytes), BitReader::new(&bytes));
            while let Ok(symbol) = trees().scale_factor.decode(&mut slow) {
                assert_eq!(scale_factor_difference(&mut quick).unwrap(), symbol as i32 - 60);
                assert_eq!(quick.position(), slow.position());
            }
            assert!(scale_factor_difference(&mut quick).is_err());
        }
    }

    #[test]
    fn scale_factor_zero_difference_is_one_bit() {
        let mut r = BitReader::new(&[0x00]);
        assert_eq!(scale_factor_difference(&mut r).unwrap(), 0);
        assert_eq!(r.position(), 1);
    }

    #[test]
    fn escape_at_its_largest() {
        // Codebook 11, symbol 16 * 17 + 0: y is an escape, z is 0.
        let (length, code) = SPECTRUM[10][16 * 17];
        // Sign bit for y (negative), then eight ones, a zero and 12 bits of ones.
        let bytes = pack(&[
            (u32::from(code), u32::from(length)),
            (1, 1),
            (0xff, 8),
            (0, 1),
            (0xfff, 12),
        ]);
        let mut r = BitReader::new(&bytes);
        let mut out = [0i32; 4];
        spectral_values(11, &mut r, &mut out).unwrap();
        assert_eq!(&out[..2], &[-MAX_ESCAPE, 0]);
        assert_eq!(r.position(), usize::from(length) + 1 + 8 + 1 + 12);

        // Nine ones is too long.
        let bytes = pack(&[
            (u32::from(code), u32::from(length)),
            (0, 1),
            (0x1ff, 9),
            (0, 1),
            (0, 13),
        ]);
        let mut r = BitReader::new(&bytes);
        assert!(spectral_values(11, &mut r, &mut out).is_err());

        // The smallest escape: no ones, then four bits.
        let bytes = pack(&[(u32::from(code), u32::from(length)), (0, 1), (0, 1), (0b0011, 4)]);
        let mut r = BitReader::new(&bytes);
        spectral_values(11, &mut r, &mut out).unwrap();
        assert_eq!(&out[..2], &[19, 0]);
    }

    #[test]
    fn unpacks_signed_and_unsigned_codewords() {
        // Codebook 1, symbol 0: all four values -1, no sign bits.
        let (length, code) = SPECTRUM[0][0];
        let bytes = pack(&[(u32::from(code), u32::from(length))]);
        let mut r = BitReader::new(&bytes);
        let mut out = [0i32; 4];
        spectral_values(1, &mut r, &mut out).unwrap();
        assert_eq!(out, [-1, -1, -1, -1]);

        // Codebook 3, symbol 2 * 27 + 0 * 9 + 1 * 3 + 2: values 2 0 1 2, then a
        // sign bit for each non-zero value.
        let (length, code) = SPECTRUM[2][2 * 27 + 3 + 2];
        let bytes = pack(&[(u32::from(code), u32::from(length)), (0b101, 3)]);
        let mut r = BitReader::new(&bytes);
        spectral_values(3, &mut r, &mut out).unwrap();
        assert_eq!(out, [-2, 0, 1, -2]);
        assert_eq!(r.position(), usize::from(length) + 3);
    }
}
