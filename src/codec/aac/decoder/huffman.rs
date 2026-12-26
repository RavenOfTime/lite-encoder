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
        loop {
            let next = self.nodes[node][usize::from(r.read_bit()?)];
            if next & LEAF != 0 {
                return Ok(next & !LEAF);
            }
            if next == 0 {
                return Err(Error::Decode("AAC Huffman codeword not in its codebook".into()));
            }
            node = next as usize;
        }
    }
}

/// The scale factor tree and the 11 spectrum trees, built once.
struct Trees {
    scale_factor: Tree,
    spectrum: Vec<Tree>,
}

fn trees() -> &'static Trees {
    static TREES: OnceLock<Trees> = OnceLock::new();
    TREES.get_or_init(|| Trees {
        scale_factor: Tree::build(&SCALE_FACTOR),
        spectrum: SPECTRUM.iter().map(|book| Tree::build(book)).collect(),
    })
}

/// `hcod_sf`: a scale factor difference, -60 to 60.
pub(crate) fn scale_factor_difference(r: &mut BitReader<'_>) -> Result<i32, Error> {
    Ok(trees().scale_factor.decode(r)? as i32 - 60)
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

/// Values per codeword in spectrum codebook `codebook` (1 to 11).
pub(crate) fn dimension(codebook: u8) -> usize {
    SHAPES[usize::from(codebook) - 1].dimension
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

    // The symbol counts in base `modulus`, most significant value first.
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

    if shape.unsigned {
        for value in out[..shape.dimension].iter_mut() {
            if *value != 0 && r.read_bit()? {
                *value = -*value;
            }
        }
    }

    if codebook == 11 {
        for value in out[..2].iter_mut() {
            if value.abs() == 16 {
                let magnitude = escape(r)?;
                *value = if *value < 0 { -magnitude } else { magnitude };
            }
        }
    }
    Ok(())
}

/// `hcod_esc`: a run of N one bits ended by a zero, then an N + 4 bit word.
/// The value is 2^(N+4) plus the word. N is at most 8, so the largest value
/// is 8191.
fn escape(r: &mut BitReader<'_>) -> Result<i32, Error> {
    let mut prefix = 0u32;
    while r.read_bit()? {
        prefix += 1;
        if prefix > 8 {
            return Err(Error::Decode("AAC escape value is longer than 13 bits".into()));
        }
    }
    let width = prefix + 4;
    Ok((1 << width) + r.read(width)? as i32)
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
